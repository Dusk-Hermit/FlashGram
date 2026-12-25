"""Restore declared cache/profiler initial state after framework dummy warmups.

Called once before the worker enables its no-host-sync serving guard. Captured
buffer addresses and NVMe/relay queues are unchanged. Never a runtime recovery API.
"""


def finalize_adapter(adapter):
    if getattr(adapter, "startup_finalized", False):
        return
    pipeline = adapter.pipeline
    if pipeline is not None:
        pipeline.reset_startup()
        seed = getattr(adapter, "startup_seed", None)
        if seed is not None:
            report = pipeline.preload_host_arrays(
                seed, require_exact=adapter.require_exact_seed
            )
            adapter.initialization_report.update(report)
        recorder = getattr(adapter, "dispatch_recorder", None)
        if recorder is not None:
            recorder.device_input.zero_()
            recorder.records.clear()
            recorder.next_id, recorder.bytes, recorder.dropped = 0, 0, 0
        adapter.initialization_report["restored_after_framework_warmup"] = True
    adapter.startup_seed = None
    adapter.startup_finalized = True


def finalize_model(model):
    for module in model.modules():
        if getattr(module, "finalize_startup", None) is not None:
            module.finalize_startup()


def retire_graphs(manager, wrappers):
    """Caller first quiesces GPU; graphs must die before borrowed green contexts."""
    import gc

    graphs = getattr(manager, "graphs", {})
    for graph in graphs.values():
        graph.reset()
    graphs.clear()
    for wrapper in wrappers:
        wrapper.clear_all_graphs()
    gc.collect()
