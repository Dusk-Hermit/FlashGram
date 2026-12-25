"""Graph-safe SM80-compatible Qwen row decode primitives, not an SSD backend."""

import torch
import triton
import triton.language as tl


@triton.jit
def _request_phases(
    starts,
    flags,
    output,
    padding,
    HAS_PADDING: tl.constexpr,
    N: tl.constexpr,
    REQUESTS: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    low, high = tl.full((BLOCK,), 0, tl.int32), tl.full((BLOCK,), REQUESTS, tl.int32)
    for _ in range(STEPS):
        middle = (low + high) // 2
        end = tl.load(starts + middle + 1, middle < REQUESTS, other=2147483647)
        right = end <= token
        low = tl.where((low < high) & right, middle + 1, low)
        high = tl.where((low < high) & ~right, middle, high)
    actual = tl.load(starts + REQUESTS)
    valid = token < actual
    if HAS_PADDING:
        valid = valid & ~tl.load(padding + token, token < N, other=True)
    prefilling = tl.load(flags + low, low < REQUESTS, other=0)
    tl.store(
        output + token,
        tl.where(valid, tl.where(prefilling, 0, 1), -1),
        token < N,
    )


def request_phases(starts, prefilling, tokens, padding=None):
    """GPU request-to-token mapping using actual scheduler flags, not query length."""
    if (
        starts.ndim != 1
        or prefilling.ndim != 1
        or starts.numel() != prefilling.numel() + 1
        or starts.dtype != torch.int32
        or prefilling.dtype != torch.bool
        or not starts.is_contiguous()
        or not prefilling.is_contiguous()
        or not starts.is_cuda
        or starts.device != prefilling.device
        or type(tokens) is not int
        or tokens < 0
        or prefilling.numel() < 1
    ):
        raise ValueError("invalid Qwen request phase metadata")
    if padding is not None and (
        padding.dtype != torch.bool
        or padding.ndim != 1
        or padding.numel() < tokens
        or padding.device != starts.device
        or not padding.is_contiguous()
    ):
        raise ValueError("invalid Qwen padding mask")
    out = torch.empty(tokens, dtype=torch.int32, device=starts.device)
    if tokens:
        _request_phases[(triton.cdiv(tokens, 256),)](
            starts,
            prefilling,
            out,
            padding,
            padding is not None,
            tokens,
            prefilling.numel(),
            prefilling.numel().bit_length() + 1,
            256,
        )
    return out


@triton.jit
def _unused_pdl_marker():
    # Test extraction only: SM80/89 never execute PDL branches.
    pass


@triton.jit
def _gather_fp8(
    weight,
    ids,
    scale,
    out,
    ROWS: tl.constexpr,
    DIM: tl.constexpr,
    START: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    original = tl.load(ids + row)
    index = original - START
    valid = (original >= START) & (index >= 0) & (index < ROWS)
    byte = tl.load(weight + index * DIM + col, valid & (col < DIM), other=0).to(
        tl.int32
    )
    exponent = (byte >> 3) & 15
    mantissa = byte & 7
    value = tl.where(
        exponent == 0,
        mantissa * (1.0 / 512),
        (1.0 + mantissa * 0.125) * tl.exp2((exponent - 7).to(tl.float32)),
    )
    value = tl.where((byte & 128) != 0, -value, value)
    value = tl.where((exponent == 15) & (mantissa == 7), float("nan"), value)
    # Upstream first casts both operands to the activation dtype.
    factor = tl.load(scale).to(tl.bfloat16).to(tl.float32)
    value = value.to(tl.bfloat16).to(tl.float32) * factor
    value = tl.where(valid, value, 0.0)
    tl.store(out + row * DIM + col, value, col < DIM)


def gather_global_fp8(weight, ids, scale, *, row_start=0, output=None):
    """Return local contribution only; ETP reduction remains the model's job."""
    if (
        weight.dtype != torch.uint8
        or weight.ndim != 2
        or not weight.is_contiguous()
        or ids.dtype != torch.int64
        or not ids.is_contiguous()
        or scale.dtype not in (torch.bfloat16, torch.float32)
        or scale.numel() != 1
        or not all(
            t.is_cuda and t.device == weight.device for t in (weight, ids, scale)
        )
        or type(row_start) is not int
        or row_start < 0
    ):
        raise ValueError(
            "expected contiguous CUDA uint8 rows, int64 IDs, global BF16/F32 scale"
        )
    if not 1 <= weight.shape[1] <= 4096:
        raise ValueError("unsupported row dimension")
    shape = (*ids.shape, weight.shape[1])
    if output is None:
        output = torch.empty(shape, dtype=torch.bfloat16, device=weight.device)
    if (
        output.shape != shape
        or output.dtype != torch.bfloat16
        or output.device != weight.device
        or not output.is_contiguous()
    ):
        raise ValueError("invalid output tensor")
    if ids.numel():
        _gather_fp8[(ids.numel(),)](
            weight,
            ids,
            scale,
            output,
            weight.shape[0],
            weight.shape[1],
            row_start,
            ids.numel(),
            triton.next_power_of_2(weight.shape[1]),
            num_warps=4,
        )
    return output
