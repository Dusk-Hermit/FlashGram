"""First-Engram V2 adapter: no Python futures, GPU result reads or lease polls."""

import ctypes as c
import hashlib
import json
import os
from pathlib import Path

import torch

from .assets import HeadShard
from .sector_layout import SectorPackedLayout
from .torch_adapter import SsdEngramEmbedding
from .v2 import (
    MODES,
    DevicePipelineV2,
    DeviceRelayIo,
    HotRecordArrays,
    NativeDeviceIo,
    RelayDiskSpec,
    StreamIsolatedIo,
    TableSpec,
)
from .v2_assets import read_header, validate_plan


class V2SsdEngramEmbedding(SsdEngramEmbedding):
    def __init__(
        self,
        pipeline,
        backend,
        shard,
        num_embeddings,
        *,
        tables=(),
        decode_mode="read_write",
        verify_checkpoint=True,
        device=None,
    ):
        torch.nn.Module.__init__(self)
        self.pipeline, self.backend, self.shard = pipeline, backend, shard
        self.device = torch.cuda.current_device() if device is None else device
        self.num_embeddings, self.dim, self.block_size = num_embeddings, 256, 32
        self.n_hash_cols, self.part_n_hash_cols = (
            len(shard.head_sizes),
            shard.local_heads,
        )
        self.head_start = shard.head_start
        self.vocab_start_idx, self.vocab_end_idx = (
            shard.row_start,
            shard.row_start + shard.row_count,
        )
        self.part_num_embeddings, self.tp_size = shard.row_count, shard.tp_size
        self.cpu_offload = False
        self.decode_mode = decode_mode
        if decode_mode not in MODES:
            raise ValueError("invalid V2 decode cache mode")
        self.tables = tuple(tables)
        self.verify_checkpoint = verify_checkpoint
        self.verified_source_parameters = set()
        self.preparation_stream = torch.cuda.Stream(device=self.device)
        self.input_ready = torch.cuda.Event()
        self.ready = torch.cuda.Event()
        self.committed = torch.cuda.Event()
        self.consumed = torch.cuda.Event()
        from .cuda_control import CudaControl

        self.event_runtime = CudaControl(self.device)
        # Model loading may set a CUDA default device; pinned mirrors are CPU-only.
        self.host_status = (
            torch.empty(1, dtype=torch.int32, device="cpu", pin_memory=True)
            if getattr(backend, "host_completion_required", False)
            else None
        )
        self.host_maintenance_status = (
            torch.empty(1, dtype=torch.int32, device="cpu", pin_memory=True)
            if self.host_status is not None else None
        )
        self.maintenance_ready = torch.cuda.Event() if self.host_status is not None else None
        self.maintenance_status_pending = False
        self.event_runtime.lib.cudaEventRecordWithFlags.argtypes = [
            c.c_void_p,
            c.c_void_p,
            c.c_uint,
        ]
        self.has_consumer = False
        self.staged_state = "idle"
        self.staged_consumer_stream = None
        self.last_result = None
        self.phase_counts = None
        self.token_phases = None
        self.request_phase_state = None
        self.closed = False
        self.resource_owner = None
        self.batch_group = None
        self.owns_backend = True
        self.profile_export = None
        self.profile_started = False
        self.external_gds_graph = False
        self.dispatch_recorder = None
        self.startup_seed = None
        self.initialization_report = {}
        self.require_exact_seed = True
        self.prefetch_mode, self.maintenance_mode = "overlap", "deferred"
        self.delayed_lookup = None
        self.critical_ready = torch.cuda.Event()

        self.fused_output = True
        for name in ("weight", "weight_scale_inv"):
            parameter = torch.nn.Parameter(
                torch.empty(0, dtype=torch.uint8, device="cpu"), requires_grad=False
            )

            def verify(_parameter, tensor, tensor_name=name):
                self.load_weights([(tensor_name, tensor)])

            parameter.weight_loader = verify
            self.register_parameter(name, parameter)

    def finalize_startup(self):
        from .initialization import finalize_adapter

        finalize_adapter(self)

    def set_batch_phase(self, num_decode_tokens, num_prefill_tokens):
        """Only scheduler-known initial metadata; never infer decode from T==1."""
        if any(
            type(n) is not int or n < 0 for n in (num_decode_tokens, num_prefill_tokens)
        ):
            raise ValueError("invalid scheduler phase counts")
        self.phase_counts = (num_decode_tokens, num_prefill_tokens)
        self.token_phases = None
        self.request_phase_state = None

    def set_token_phases(self, phases):
        """Optional GPU token mask (0=prefill, nonzero=decode) for other runners."""
        if (
            not phases.is_cuda
            or phases.dtype != torch.int32
            or phases.ndim != 1
            or not phases.is_contiguous()
        ):
            raise ValueError("phase mask must be a contiguous CUDA int32 vector")
        if phases.device.index != self.device:
            raise ValueError("phase mask on wrong GPU")
        self.token_phases = phases
        self.phase_counts = None
        self.request_phase_state = None

    def set_request_phases(self, is_prefilling, token_to_request, valid=None):
        if (
            not is_prefilling.is_cuda
            or is_prefilling.dtype != torch.bool
            or is_prefilling.ndim != 1
            or not token_to_request.is_cuda
            or token_to_request.dtype != torch.int32
            or token_to_request.ndim != 1
            or not is_prefilling.is_contiguous()
            or not token_to_request.is_contiguous()
            or is_prefilling.device.index != self.device
            or token_to_request.device.index != self.device
        ):
            raise ValueError(
                "request phases require contiguous same-GPU bool/int32 metadata"
            )
        if valid is not None and (
            not valid.is_cuda
            or valid.dtype != torch.bool
            or valid.ndim != 1
            or not valid.is_contiguous()
            or valid.device.index != self.device
        ):
            raise ValueError("invalid token validity metadata")
        self.request_phase_state = (is_prefilling, token_to_request, valid)
        self.token_phases = None
        self.phase_counts = None

    @torch.inference_mode()
    def prepare_lookup(self, indices, out, *, _launch_deferred=False):
        if self.external_gds_graph and torch.cuda.is_current_stream_capturing():
            if self.closed or self.staged_state not in ('idle','retired'):
                raise RuntimeError('external GDS capture with live consumer')
            if out.shape != (indices.shape[0],self.part_n_hash_cols,256):
                raise ValueError('external GDS Graph staging shape mismatch')
            # The runner fills the same upstream staging buffers before replay.
            # Capturing only computation must not enqueue a cuFile mailbox wait.
            self.staged_state='prepared'
            return
        if (
            self.batch_group is not None
            and self.layer_id == self.batch_group.layers[1]
            and not _launch_deferred
        ):
            self.batch_group.defer(self, indices, out)
            return
        if self.prefetch_mode == "on_demand" and not _launch_deferred:
            if self.closed or self.staged_state not in ("idle", "retired"):
                raise RuntimeError("on-demand lookup already pending")
            self.delayed_lookup = (indices, out)
            self.staged_state = "delayed"
            return
        if self.closed or self.staged_state in ("prepared", "borrowed"):
            raise RuntimeError("closed adapter or previous rows not retired")
        # eg_v2_begin resets the device error word. Observe the preceding
        # GDS maintenance result before that reset can erase an error.
        self._check_gds_maintenance()
        if (
            not indices.is_cuda
            or not out.is_cuda
            or indices.device != out.device
            or indices.device.index != self.device
            or indices.ndim != 2
            or indices.shape[1] != self.n_hash_cols
            or indices.dtype not in (torch.int32, torch.int64)
            or out.shape != (indices.shape[0], self.part_n_hash_cols, 256)
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
        ):
            raise ValueError("V2 lookup tensor shape/type/device mismatch")
        if torch.cuda.is_current_stream_capturing() and (
            self.backend is not None and not self.backend.graph_safe
        ):
            raise RuntimeError(
                "relay serving capture requires a replay-safe mailbox protocol"
            )
        tokens = indices.shape[0]
        if (
            self.phase_counts is None
            and self.token_phases is None
            and self.request_phase_state is None
            and self.decode_mode != "read_write"
        ):
            raise RuntimeError(
                "decode cache mode requires explicit runner phase metadata"
            )
        if self.phase_counts is not None and sum(self.phase_counts) > tokens:
            raise ValueError("phase counts exceed scheduled tensor")
        if self.token_phases is not None and self.token_phases.shape[0] != tokens:
            raise ValueError("phase mask shape mismatch")
        current = torch.cuda.current_stream(self.device)
        if self.pipeline is not None and not self.profile_started:
            self.pipeline.profile_begin(current.cuda_stream)
        self.profile_started = False
        self.input_ready.record(current)
        phase_inputs = ()
        with torch.cuda.stream(self.preparation_stream):
            self.preparation_stream.wait_event(self.input_ready)
            # Capture starts after runner warmup is quiescent. An event recorded
            # by that earlier eager invocation is uncaptured work and cannot be
            # imported into a new graph. Replays are serialized by the runner;
            # each replay joins IO/maintenance before returning to its stream.
            if self.has_consumer and not torch.cuda.is_current_stream_capturing():
                self.preparation_stream.wait_event(self.consumed)
            stream = self.preparation_stream.cuda_stream
            if self.pipeline is None:
                out.zero_()  # TP rank without owned heads, no backend opened.
            else:
                refs = tokens * self.part_n_hash_cols
                if refs > self.pipeline.capacity:
                    raise ValueError("V2 lookup exceeds preallocated token/head bound")
                phase_pointer = (
                    self.token_phases.data_ptr() if self.token_phases is not None else 0
                )
                if self.request_phase_state is not None and tokens:
                    from .v2_phase import pad_request_metadata

                    flags, token_requests, valid = self.request_phase_state
                    token_requests, valid = pad_request_metadata(
                        token_requests, valid, tokens
                    )
                    phase_inputs = (token_requests, valid)
                    phase_pointer = self.pipeline.request_phases(
                        flags.data_ptr(),
                        token_requests.data_ptr(),
                        requests=flags.numel(),
                        tokens=tokens,
                        valid=valid.data_ptr() if valid is not None else 0,
                        stream=stream,
                    )
                rows, count, modes = self.pipeline.matrix_input(
                    indices.data_ptr(),
                    bits=indices.element_size() * 8,
                    tokens=tokens,
                    heads=self.n_hash_cols,
                    local_heads=self.part_n_hash_cols,
                    head_start=self.head_start,
                    row_stride=indices.stride(0),
                    column_stride=indices.stride(1),
                    phases=phase_pointer,
                    decode_tokens=self.phase_counts[0] if self.phase_counts else 0,
                    active_tokens=sum(self.phase_counts)
                    if self.phase_counts
                    else tokens,
                    decode_mode=self.decode_mode,
                    prefill_mode=getattr(self,"prefill_mode","read_write"),
                    stream=stream,
                )

                self.last_result = self.pipeline.submit_device(
                    rows,
                    count,
                    self.backend,
                    modes=modes,
                    stream=stream,
                    output=out.data_ptr(),
                    references=refs,
                    enqueue_ready=self._enqueue_output_ready,
                    defer_commit=self.batch_group is not None
                    and self.layer_id == self.batch_group.layers[0],
                    fused_output=self.fused_output,
                )
                # Fail closed asynchronously, never publish stale/zero vectors
                # as a successful model result after an IO/policy error.
                if self.host_status is None:
                    self.pipeline.assert_success_device(stream=stream)
                elif not self.pipeline.pending_commit:
                    self._record_gds_maintenance()
                if self.maintenance_mode == "critical":
                    from .ablation import enqueue_commit

                    enqueue_commit(self, self.preparation_stream)
            if self.pipeline is None:
                self.ready.record(self.preparation_stream)
            if self.maintenance_mode == "critical":
                self.critical_ready.record(self.preparation_stream)
            if self.batch_group is None or self.layer_id != self.batch_group.layers[0]:
                self.committed.record(self.preparation_stream)
            indices.record_stream(self.preparation_stream)
            out.record_stream(self.preparation_stream)
            if self.token_phases is not None:
                self.token_phases.record_stream(self.preparation_stream)
            if self.request_phase_state is not None:
                for tensor in (*self.request_phase_state, *phase_inputs):
                    if tensor is not None:
                        tensor.record_stream(self.preparation_stream)
        self.staged_state = "prepared"

    @torch.inference_mode()
    def prefetch_draft_rows(self, indices):
        """Submit immutable candidate rows on the existing serialized IO stream.

        No model consumer borrows this output and no dynamic cache entry is
        admitted. The next actual lookup may reuse exact row matches only.
        """
        if self.closed or self.decode_mode != 'read_only' or self.layer_id != 1:
            raise RuntimeError('draft prefetch requires first readonly adapter')
        if self.staged_state not in ('idle','retired') or self.batch_group is None or self.batch_group.started or self.batch_group.pending is not None:
            raise RuntimeError('draft prefetch before target consumers retired')
        if self.pipeline is None:return
        if indices.ndim != 2 or indices.shape[1] != self.n_hash_cols or indices.device.index != self.device:
            raise ValueError('invalid draft hash geometry')
        tokens=indices.shape[0];refs=tokens*self.part_n_hash_cols
        if refs>self.pipeline.capacity:raise ValueError('draft prefetch exceeds bounded staging capacity')
        if torch.cuda.current_stream(self.device) != self.preparation_stream:
            raise RuntimeError('draft prefetch must use serialized preparation stream')
        self._check_gds_maintenance()
        stream=self.preparation_stream.cuda_stream
        self.pipeline.draft_profile_begin(stream)
        try:
            rows,count,modes=self.pipeline.matrix_input(
                indices.data_ptr(),bits=indices.element_size()*8,tokens=tokens,
                heads=self.n_hash_cols,local_heads=self.part_n_hash_cols,
                head_start=self.head_start,row_stride=indices.stride(0),
                column_stride=indices.stride(1),decode_tokens=tokens,
                active_tokens=tokens,decode_mode='read_only',stream=stream)
            self.last_result=self.pipeline.submit_device(rows,count,self.backend,modes=modes,
                mode='read_only',stream=stream,reference_bound=max(1,refs))
            self.pipeline.publish_draft_stage(stream)
            if self.host_status is None:self.pipeline.assert_success_device(stream=stream)
            else:self._record_gds_maintenance()
            indices.record_stream(self.preparation_stream)
        finally:
            self.pipeline.draft_profile_end()

    def _enqueue_output_ready(self, view, io_stream):
        if self.host_status is not None:
            # GDS already observes completion on CPU. Preserve its error code
            # instead of replacing it with a GPU trap/unspecified launch error.
            # The pinned status copy precedes ready, and wait_prepared rejects
            # the output before any consumer can borrow it.
            self.event_runtime.check(
                self.event_runtime.lib.cudaMemcpyAsync(
                    self.host_status.data_ptr(), view.error, 4, 2, io_stream
                )
            )
        else:
            self.pipeline.assert_success_device(stream=io_stream)
        self.pipeline.profile_mark("ready", io_stream)
        self.ready.record(self.preparation_stream)

    def _record_gds_maintenance(self):
        if self.host_maintenance_status is None or self.pipeline is None:
            return
        if self.maintenance_status_pending:
            raise RuntimeError("previous GDS maintenance status not observed")
        self.event_runtime.check(self.event_runtime.lib.cudaMemcpyAsync(
            self.host_maintenance_status.data_ptr(), self.last_result.view.error,
            4, 2, self.preparation_stream.cuda_stream,
        ))
        self.maintenance_ready.record(self.preparation_stream)
        self.maintenance_status_pending = True

    def _check_gds_maintenance(self):
        if not self.maintenance_status_pending:
            return
        self.maintenance_ready.synchronize()
        code = int(self.host_maintenance_status.item())
        if code:
            # Keep the failure sticky: neither reuse nor close may silently
            # reinterpret a failed cache commit as a successful batch.
            raise RuntimeError(
                f"GDS maintenance error {code}; layer={self.layer_id}"
            )
        self.maintenance_status_pending = False

    def wait_prepared(self):
        if self.staged_state == "deferred" and self.prefetch_mode == "on_demand":
            self.batch_group.launch_on_demand(self)
        if self.staged_state == "delayed":
            indices, out = self.delayed_lookup
            self.delayed_lookup = None
            self.staged_state = "idle"
            self.prepare_lookup(indices, out, _launch_deferred=True)
        if self.staged_state != "prepared":
            raise RuntimeError("V2 rows were not prepared")
        stream = torch.cuda.current_stream(self.device)
        self.profile_mark("need")
        ready = self.critical_ready if self.maintenance_mode == "critical" else self.ready
        if self.external_gds_graph and torch.cuda.is_current_stream_capturing():
            pass  # runner's host completion boundary precedes every replay
        elif getattr(self.backend, "host_completion_required", False):
            # GDS is CPU-controlled and eager-only. Wait on the host at the
            # consumption boundary, leaving the model stream free for cuFile's
            # internal CUDA synchronization. Native remains GPU-only.
            ready.synchronize()
            status = getattr(self, "host_status", None)
            if status is not None and int(status.item()):
                raise RuntimeError(
                    f"GDS pipeline error {int(status.item())}; "
                    f"layer={getattr(self, 'layer_id', None)}; output not borrowed"
                )
            self._check_gds_maintenance()
        else:
            stream.wait_event(ready)
        self.staged_consumer_stream = stream.cuda_stream
        self.staged_state = "borrowed"

    def retire_staged(self):
        stream = torch.cuda.current_stream(self.device)
        if (
            self.staged_state != "borrowed"
            or stream.cuda_stream != self.staged_consumer_stream
        ):
            raise RuntimeError("V2 rows require their sole consumer stream")
        if torch.cuda.is_current_stream_capturing():
            if not self.has_consumer:
                raise RuntimeError("Graph requires an eager warmup before capture")
            # Torch 2.7 has no Event(external=True). Use the CUDA API to keep a
            # real record node, observable by eager reuse and normal teardown.
            self.event_runtime.check(
                self.event_runtime.lib.cudaEventRecordWithFlags(
                    self.consumed.cuda_event, stream.cuda_stream, 1
                )
            )
        else:
            self.consumed.record(stream)
        self.has_consumer = True
        self.staged_state = "retired"

    def lookup(self, indices, out, background=False):
        self.prepare_lookup(indices, out)
        self.wait_prepared()
        # Standalone lookup callers must explicitly retire after their consumer.

    def forward(self, indices):
        if self.tp_size != 1:
            raise RuntimeError("TP gather is owned by upstream Engram")
        out = torch.empty(
            (indices.shape[0], self.part_n_hash_cols, 256),
            dtype=torch.bfloat16,
            device=indices.device,
        )
        self.lookup(indices, out)
        self.retire_staged()  # Fresh output tensor is not overwritten next batch.
        return out

    def load_weights(self, weights):
        for name, tensor in weights:
            width = {"weight": 256, "weight_scale_inv": 8}.get(name)
            if (
                width is None
                or tuple(tensor.shape) != (self.num_embeddings, width)
                or tensor.element_size() != 1
            ):
                raise ValueError("unexpected V2 checkpoint tensor")
            if self.verify_checkpoint:
                if tensor.device.type != "cpu" or not tensor.is_contiguous():
                    raise ValueError(
                        "V2 checkpoint verification requires contiguous lazy CPU tensors"
                    )
                key = "payload_sha256" if name == "weight" else "scale_sha256"
                for table in self.tables:
                    data = (
                        tensor.detach()
                        .narrow(0, table["row_start"], table["row_count"])
                        .view(torch.uint8)
                    )
                    raw = memoryview(data.numpy()).cast("B")
                    digest = hashlib.sha256()
                    for offset in range(0, len(raw), 4 * 1024 * 1024):
                        digest.update(raw[offset : offset + 4 * 1024 * 1024])
                    if digest.hexdigest() != table.get(key):
                        raise ValueError("checkpoint bytes differ from V2 table")
                self.verified_source_parameters.add(name)
        return set()

    def close(self):
        if self.batch_group is not None:
            self.batch_group.close()
        else:
            self._close_local()

    def notify_handoff(self):
        self.profile_mark("handoff")
        if self.batch_group is not None:
            self.batch_group.handoff(self)

    def finish_batch(self):
        if self.batch_group is not None and self.layer_id == self.batch_group.layers[0]:
            self.batch_group.finish_batch()
        elif self.batch_group is None:
            self._check_gds_maintenance()

    def profile_mark(self, stage):
        if self.pipeline is not None:
            self.pipeline.profile_mark(
                stage, torch.cuda.current_stream(self.device).cuda_stream
            )

    def begin_profile(self):
        if self.pipeline is not None and self.pipeline.profile_capacity:
            self.pipeline.profile_begin(
                torch.cuda.current_stream(self.device).cuda_stream
            )
            self.profile_started = True

    def _close_local(self):
        if self.closed:
            return
        self._check_gds_maintenance()
        self.preparation_stream.synchronize()  # Explicit shutdown, not hot path.
        if self.has_consumer:
            self.consumed.synchronize()
        if self.profile_export is not None and self.pipeline is not None:
            from .telemetry import export_profile

            # Explicit normal shutdown only. No CPU reads in forward/replay.
            self.event_runtime.check(self.event_runtime.lib.cudaDeviceSynchronize())
            try:
                options = dict(self.profile_export)
                if self.dispatch_recorder is not None:
                    options["associations"] = self.dispatch_recorder.records
                    options["metadata"] = options["metadata"] | {
                        "dispatch_metadata_dropped": self.dispatch_recorder.dropped,
                        "dispatch_correlation_enabled": self.dispatch_recorder.next_id
                        > 0,
                    }
                export_profile(self.pipeline, **options)
            except (OSError, ValueError) as error:
                import sys

                self.profile_error = str(error)
                # Warnings may be configured as exceptions. A disk quota must
                # not interrupt normal NVMe queue retirement.
                print(f"PROFILE_EXPORT_FAILED: {error}", file=sys.stderr)
        if self.backend and self.owns_backend:
            self.backend.close()
        if self.pipeline:
            self.pipeline.close()
        if self.resource_owner:
            self.resource_owner.close()
        self.closed = True
