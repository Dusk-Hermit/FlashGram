"""Initial scheduler metadata only; never observes hash/cache/IO GPU results."""

from contextvars import ContextVar
from functools import wraps

_draft_metadata = ContextVar("engram_draft_metadata", default=False)

def install_draft_metadata_scope(runner):
    """Scope only the DSpark drafter metadata builder, never target lookup."""
    spec = getattr(runner, "speculator", None)
    config = runner.vllm_config.speculative_config
    if spec is None or config is None or config.method != "dspark":
        return
    if getattr(spec, "_engram_phase_scoped", False):
        return
    # Runtime proposal and Graph capture construct draft metadata through
    # separate entry points. Capture calls a standalone helper directly, not
    # _build_draft_attn_metadata. Scope the drafter's capture, never runner capture.
    methods = ('_build_draft_attn_metadata', 'capture')
    originals = {name: getattr(spec, name) for name in methods}
    def scoped(original):
        @wraps(original)
        def call(*args, **kwargs):
            token = _draft_metadata.set(True)
            try:
                return original(*args, **kwargs)
            finally:
                _draft_metadata.reset(token)
        return call
    for name, original in originals.items():
        setattr(spec, name, scoped(original))
    spec._engram_phase_scoped = True

import json
import os
from pathlib import Path


def device_pipeline_enabled():
    path = os.environ.get("ENGRAM_SSD_CONFIG")
    return bool(
        path and json.loads(Path(path).read_text()).get("schema_version") in (2, 3)
    )


def pad_request_metadata(token_requests, valid, tokens):
    """Extend attention metadata over runner padding with explicit dead slots.

    Attention's map and slot-validity views can cover fewer tokens than the
    padded model input. Missing entries have no request owner; never read
    beyond either view or reuse a previous batch's phase values.
    """
    if type(tokens) is not int or tokens < 0:
        raise ValueError("invalid padded token count")
    if token_requests.ndim != 1 or (valid is not None and valid.ndim != 1):
        raise ValueError("request metadata must be vectors")
    if token_requests.numel() < tokens:
        extended = token_requests.new_full((tokens,), -1)
        extended[: token_requests.numel()].copy_(token_requests)
        token_requests = extended
    if valid is not None and valid.numel() < tokens:
        extended = valid.new_zeros((tokens,))
        extended[: valid.numel()].copy_(valid)
        valid = extended
    return token_requests, valid


def upload_request_phases(
    source, cpu_buffer, gpu_buffer, requests, *, stable_gpu=False
):
    """Immutable initial-input snapshots, safe under async scheduling.

    Templates bound capacity. A previous step may still own its pinned/GPU
    flags. Allocations here belong to initial scheduler input preparation, not
    to the GPU-owned lookup/IO chain.
    """
    if source is None and _draft_metadata.get():
        # Drafter attention has no target scheduler phase. It must never admit
        # dynamic Engram cache rows, including multi-token draft verification.
        source = cpu_buffer.new_zeros((requests,))
    if (
        source is None
        or source.device.type != "cpu"
        or source.ndim != 1
        or source.numel() != requests
    ):
        raise ValueError("V2 requires scheduler's actual CPU is_prefilling flags")
    if requests > cpu_buffer.numel() or requests > gpu_buffer.numel():
        raise ValueError("request phase metadata exceeds preallocated capacity")
    if source.dtype != cpu_buffer.dtype:
        raise ValueError("scheduler phase flags must be boolean")
    pinned = cpu_buffer.new_empty((requests,), pin_memory=True)
    # Graph runners serialize input copies and graph launches on their execution
    # stream. Keep the capture address/shape fixed, but never reuse pinned source
    # memory before its asynchronous copy completes. Eager async keeps snapshots.
    gpu = gpu_buffer if stable_gpu else gpu_buffer.new_empty((requests,))
    pinned.copy_(source)
    if stable_gpu:
        gpu.zero_()
        gpu[:requests].copy_(pinned, non_blocking=True)
    else:
        gpu.copy_(pinned, non_blocking=True)
    return gpu, pinned


def padded_scheduler_phases(source, actual_requests, padded_requests):
    """Only runner-added request slots get false; real flags must be complete."""
    import torch
    if (type(actual_requests) is not int or type(padded_requests) is not int
            or not 0 <= actual_requests <= padded_requests
            or source.device.type != 'cpu' or source.ndim != 1
            or source.numel() != actual_requests or source.dtype != torch.bool):
        raise ValueError('invalid actual/padded scheduler request phases')
    if actual_requests == padded_requests:
        return source
    result = source.new_zeros((padded_requests,))
    result[:actual_requests].copy_(source)
    return result
