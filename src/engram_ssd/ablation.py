"""Whole-mechanism controls; defaults preserve the serving path."""


def configure(adapter, data):
    from .v2 import MODES
    prefill = data.get("prefill_dynamic_cache", "read_write")
    if prefill not in MODES:
        raise ValueError("unknown prefill cache mode")
    adapter.prefill_mode = prefill
    prefetch = data.get("prefetch_mode", "overlap")
    maintenance = data.get("maintenance_mode", "deferred")
    if prefetch not in ("overlap", "on_demand") or maintenance not in (
        "deferred",
        "critical",
    ):
        raise ValueError("unknown prefetch/maintenance ablation mode")
    adapter.prefetch_mode, adapter.maintenance_mode = prefetch, maintenance


def enqueue_commit(adapter, producer):
    pipeline = adapter.pipeline
    if pipeline is None or not pipeline.pending_commit:
        return
    stream = producer.cuda_stream
    maintenance = getattr(adapter.backend, "io_stream", stream)
    if maintenance != stream:
        runtime = adapter.backend.runtime
        runtime.check(runtime.lib.cudaEventRecord(adapter.backend.request, stream))
        runtime.check(
            runtime.lib.cudaStreamWaitEvent(maintenance, adapter.backend.request, 0)
        )
    pipeline.commit_device(stream=maintenance)
    if maintenance != stream:
        runtime.check(runtime.lib.cudaEventRecord(adapter.backend.ready, maintenance))
        runtime.check(runtime.lib.cudaStreamWaitEvent(stream, adapter.backend.ready, 0))
