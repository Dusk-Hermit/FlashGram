"""Permute merged READ descriptors on the producer stream before transport."""

import ctypes as c

import torch
import triton
import triton.language as tl

from engram_ssd.v2 import DevicePipelineV2, StreamView
from .developer import alias


@triton.jit
def _mix32(x):
    x = x.to(tl.uint32)
    x = (x ^ (x >> 16)) * 0x7FEB352D
    x = (x ^ (x >> 15)) * 0x846CA68B
    return x ^ (x >> 16)


@triton.jit
def _descriptors(
    N,
    LBA,
    COUNT,
    DISK,
    BEGIN,
    END,
    TMP_LBA,
    TMP,
    stride,
    seed,
    GATHER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    n = tl.load(N)
    start = tl.program_id(0) * BLOCK
    if (start < n) & (n > 1):
        i = start + tl.arange(0, BLOCK)
        valid = i < n
        if GATHER:
            # Each round swaps disjoint pairs on [0,n). Both members hash
            # the same pair ID, making the round bijective for any actual n.
            j = i
            for r in tl.static_range(12):
                round_key = _mix32(
                    seed.to(tl.uint32) + (((r + 1) * 0x9E3779B9) & 0xFFFFFFFF)
                )
                pivot = (round_key % n.to(tl.uint32)).to(tl.int32)
                partner = pivot - j
                partner = tl.where(partner < 0, partner + n, partner)
                coin = _mix32(round_key ^ tl.minimum(j, partner).to(tl.uint32))
                j = tl.where((coin & 1) != 0, partner, j)
            tl.store(TMP_LBA + i, tl.load(LBA + j, valid, 0), valid)
            tl.store(TMP + i, tl.load(COUNT + j, valid, 0), valid)
            tl.store(TMP + stride + i, tl.load(DISK + j, valid, 0), valid)
            tl.store(TMP + 2 * stride + i, tl.load(BEGIN + j, valid, 0), valid)
            tl.store(TMP + 3 * stride + i, tl.load(END + j, valid, 0), valid)
        else:
            tl.store(LBA + i, tl.load(TMP_LBA + i, valid, 0), valid)
            tl.store(COUNT + i, tl.load(TMP + i, valid, 0), valid)
            tl.store(DISK + i, tl.load(TMP + stride + i, valid, 0), valid)
            tl.store(BEGIN + i, tl.load(TMP + 2 * stride + i, valid, 0), valid)
            tl.store(END + i, tl.load(TMP + 3 * stride + i, valid, 0), valid)


class _Dispatch:
    """Per-planner workspace. The adapter retains ownership of the real backend."""

    def __init__(self, backend, pipeline):
        self.backend = backend
        self.args = None
        self.tmp_lba = torch.empty(
            pipeline.capacity, dtype=torch.int64, device=pipeline.device
        )
        self.tmp = torch.empty(
            4 * pipeline.capacity, dtype=torch.int32, device=pipeline.device
        )

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def reorder(self, p, v, stream):
        if v.capacity <= 1:
            return
        if torch.cuda.current_stream(p.device).cuda_stream != stream:
            raise RuntimeError("READ shuffle must run on planner producer stream")
        if self.args is None:
            sv, width = StreamView(), c.c_int()
            fn = p.lib.eg_v3_stream_view
            fn.argtypes = [
                c.c_void_p,
                c.c_uint64,
                c.POINTER(StreamView),
                c.POINTER(c.c_int),
            ]
            p.check(fn(p.handle, p.layer_id, c.byref(sv), c.byref(width)))
            self.args = [
                alias(v.read_count, 1, "<i4", p.device),
                alias(v.lbas, p.capacity, "<i8", p.device),
            ]
            self.args.extend(
                alias(ptr, p.capacity, "<i4", p.device)
                for ptr in (v.sector_counts, v.disks, sv.group_begin, sv.group_end)
            )
        grid = (triton.cdiv(v.capacity, 128),)
        for gather in (True, False):
            _descriptors[grid](
                *self.args, self.tmp_lba, self.tmp, p.capacity, p.read_seed, gather, 128
            )

    def enqueue_pipeline(self, p, v, stream):
        self.reorder(p, v, stream)
        if p.profile_capacity: p.check(p.lib.eg_v2_profile_mark(p.handle,31,stream))
        self.backend.enqueue_pipeline(p, v, stream)

    def enqueue_wave(self, p, v, begin, stream):
        if begin == 0:
            self.reorder(p, v, stream)
        self.backend.enqueue_wave(p, v, begin, stream)


class ShuffledReadPipeline(DevicePipelineV2):
    _dispatch = None

    def submit_device(self, rows, count, backend, **kwargs):
        if self._dispatch is None or self._dispatch.backend is not backend:
            self._dispatch = _Dispatch(backend, self)
        return super().submit_device(rows, count, self._dispatch, **kwargs)
