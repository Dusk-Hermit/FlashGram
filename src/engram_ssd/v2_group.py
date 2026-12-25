"""Two Engram modules, one serialized IO resource, independent retained records.

Host code only enqueues scheduler-known work. No IO result is queried here.
The model calls handoff after enqueueing the existing first-layer collective,
and finish_batch after enqueueing all layers. Neither call synchronizes CPU.
"""

import weakref

_groups = weakref.WeakValueDictionary()


def shutdown_model(model):
    """Called by the worker's normal shutdown before dropping model/context."""
    from .qwen_torch import QwenSsdEmbedding
    from .v2_torch import V2SsdEngramEmbedding

    if model is not None:
        for module in model.modules():
            if isinstance(module, (V2SsdEngramEmbedding, QwenSsdEmbedding)):
                module.close()


def get_group(key, layers):
    group = _groups.get(key)
    if group is None or group.closed:
        group = BatchGroup(tuple(layers))
        _groups[key] = group
    elif group.layers != tuple(layers):
        raise ValueError("inconsistent module group identity")
    return group


class BatchGroup:
    def __init__(self, layers):
        if len(layers) != 2 or layers[0] >= layers[1]:
            raise ValueError("exactly two ordered Engram layers required")
        self.layers, self.members = layers, {}
        self.pending = None
        self.started = False
        self.handoff_seen = False
        self.closed = False

    def bind(self, layer, adapter):
        if self.closed or layer not in self.layers or layer in self.members:
            raise ValueError("invalid/duplicate module registration")
        if layer == self.layers[1]:
            first = self.members.get(self.layers[0])
            if first is None:
                raise ValueError("initialize first module before second")
            if adapter.pipeline is not None and first.pipeline is not None:
                adapter.pipeline.share_staging(first.pipeline)
            adapter.preparation_stream = first.preparation_stream
        self.members[layer] = adapter
        adapter.batch_group, adapter.layer_id = self, layer

    def defer(self, adapter, indices, out):
        if self.pending is not None or adapter.staged_state not in ("idle", "retired"):
            raise RuntimeError("second module already pending or unconsumed")
        self.pending = (adapter, indices, out)
        adapter.staged_state = "deferred"

    def handoff(self, adapter):
        import torch
        if getattr(adapter,'external_gds_graph',False) and torch.cuda.is_current_stream_capturing():
            return
        if adapter.layer_id != self.layers[0]:
            return
        if self.pending is None or self.started or self.handoff_seen:
            raise RuntimeError("first handoff requires one pending second module")
        self.handoff_seen = True
        if getattr(self.pending[0], "prefetch_mode", "overlap") == "on_demand":
            # Keep IO2 at its own consumption boundary in the no-prefetch
            # ablation. Handoff establishes order but must not launch IO2.
            return
        self._launch_pending()

    def launch_on_demand(self, adapter):
        if (not self.handoff_seen or self.started or self.pending is None
                or self.pending[0] is not adapter
                or adapter.prefetch_mode != "on_demand"):
            raise RuntimeError("on-demand second lookup requires first handoff")
        self._launch_pending()

    def _launch_pending(self):
        second, indices, out = self.pending
        self.started = True
        second.staged_state = "idle"
        second.prepare_lookup(indices, out, _launch_deferred=True)
        self.pending = None
        # IO2 is already queued on the shared preparation stream. Maintenance
        # follows it, reusing the IO partition when configured, not CPU callbacks.
        first = self.members[self.layers[0]]
        stream = first.preparation_stream
        if first.pipeline is not None and first.pipeline.pending_commit:
            maintenance = getattr(first.backend, "io_stream", stream.cuda_stream)
            if maintenance != stream.cuda_stream:
                runtime = first.backend.runtime
                runtime.check(
                    runtime.lib.cudaEventRecord(
                        first.backend.request, stream.cuda_stream
                    )
                )
                runtime.check(
                    runtime.lib.cudaStreamWaitEvent(
                        maintenance, first.backend.request, 0
                    )
                )
            first.pipeline.commit_device(stream=maintenance)
            if maintenance != stream.cuda_stream:
                runtime.check(
                    runtime.lib.cudaEventRecord(first.backend.ready, maintenance)
                )
                runtime.check(
                    runtime.lib.cudaStreamWaitEvent(
                        stream.cuda_stream, first.backend.ready, 0
                    )
                )
            if getattr(first.backend, "host_completion_required", False):
                first._record_gds_maintenance()
        first.committed.record(stream)

    def finish_batch(self):
        import torch

        if all(getattr(m,'external_gds_graph',False) for m in self.members.values()) and torch.cuda.is_current_stream_capturing():
            return
        if self.pending is not None or not self.started:
            raise RuntimeError("batch finished before both modules were submitted")
        first = self.members[self.layers[0]]
        for member in self.members.values():
            if getattr(member.backend, "host_completion_required", False):
                member._check_gds_maintenance()
        first.profile_mark("batch_end_need")
        torch.cuda.current_stream(first.device).wait_event(first.committed)
        first.profile_mark("batch_end")
        self.started = False
        self.handoff_seen = False

    def close(self):
        if self.closed:
            return
        if self.pending is not None:
            # Deferred work has never been submitted to CUDA. A model error
            # before handoff must still retire the first module's live IO.
            adapter, _, _ = self.pending
            if adapter.staged_state != "deferred":
                raise RuntimeError("cannot close partially submitted module work")
            adapter.staged_state = "idle"
            self.pending = None
        for layer in reversed(self.layers):
            if layer in self.members:
                self.members[layer]._close_local()
        self.closed = True
