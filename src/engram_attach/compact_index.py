"""Exact eight-head compact and replica slot lookup (Triton, no SSD access)."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _compact(j, c, meta, directory, low, packed, STEPS: tl.constexpr):
    header = meta + c * 8
    bucket = tl.load(header + 2) + j // 256
    a = tl.load(directory + bucket)
    end = tl.load(directory + bucket + 1)
    b = end
    low_base = tl.load(header + 3)
    for _ in tl.static_range(STEPS):
        mid = (a + b) // 2
        advance = (a < b) & (tl.load(low + low_base + mid, a < b, 0) < (j & 255))
        b = tl.where(advance, b, mid)
        a = tl.where(advance, mid + 1, a)
    picked = (a < end) & (tl.load(low + low_base + a, a < end, 0) == (j & 255))
    width = tl.load(header + 5)
    bit = a.to(tl.uint64) * width
    ptr = packed + tl.load(header + 4) + bit // 32
    shift = (bit % 32).to(tl.uint32)
    other_head = picked & ((c % 8) != 0)
    word = tl.load(ptr, other_head, 0)
    next_word = tl.load(ptr + 1, other_head & (shift + width > 32), 0)
    group = ((word >> shift) | (next_word << ((32 - shift) & 31))) & ((1 << width) - 1)
    group = tl.where(c % 8 == 0, a, group).to(tl.int32)
    front = 8 * (tl.load(header + 6) + group) + c % 8
    tail = tl.load(header + 7) + j - a
    return tl.where(picked, front, tail)


@triton.jit
def _query(
    hashes,
    out,
    meta,
    directory,
    low,
    packed,
    bounds,
    keys,
    n,
    rows,
    ORDERS: tl.constexpr,
    MODE: tl.constexpr,
    STEPS: tl.constexpr,
    KEY_STEPS: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    order = i % ORDERS
    h = tl.load(hashes + i, i < n, 0).to(tl.uint64)
    head = tl.arange(0, 8)
    c = 8 * order[:, None] + head[None, :]
    size = tl.load(meta + 8 * c)
    row = (h[:, None] % size.to(tl.uint64)).to(tl.int32)
    slot = row + tl.load(meta + 8 * c + 1)
    if MODE == "compact":
        slot = _compact(row, c, meta, directory, low, packed, STEPS)
    elif MODE == "replica":
        a = tl.load(bounds + order)
        end = tl.load(bounds + order + 1)
        b = end
        for _ in tl.static_range(KEY_STEPS):
            mid = (a + b) // 2
            advance = (a < b) & (tl.load(keys + mid, a < b, 0).to(tl.uint64) < h)
            b = tl.where(advance, b, mid)
            a = tl.where(advance, mid + 1, a)
        hit = (a < end) & (tl.load(keys + a, a < end, 0).to(tl.uint64) == h)
        slot = tl.where(
            hit[:, None], (((rows + 7) // 8) + a[:, None]) * 8 + head[None, :], slot
        )
    tl.store(out + i[:, None] * 8 + head[None, :], slot, i[:, None] < n)


from .packing import group_words


class Index:
    """Front in head-0 anchor order, tail in global logical row order."""

    def __init__(self, primes, selected, device, *, with_replica=False):
        self.device = device
        self.primes = list(map(int, primes))
        self.orders = len(selected)
        self.rows = sum(self.primes)
        if (
            not self.orders
            or len(self.primes) != 8 * self.orders
            or min(self.primes) <= 0
        ):
            raise ValueError("one positive head-table size per slot required")
        if any(k.ndim != 1 or k.dtype != np.uint64 for k in selected):
            raise ValueError("selected order keys must be uint64 vectors")
        if self.rows + 8 * sum(map(len, selected)) + 7 >= 2**31:
            raise ValueError("physical row slots must fit a signed int32")
        self.bounds = np.r_[0, np.cumsum([len(k) for k in selected])].astype("i4")
        self.key_steps = int(max(np.diff(self.bounds))).bit_length()
        self.prefix = 8 * int(self.bounds[-1])
        header = []
        dirs = []
        lows = []
        words = []
        self.anchor_keys = []
        self.key_array = []
        tail = self.prefix
        start = d_off = l_off = w_off = 0
        largest = 0
        for o, keys in enumerate(selected):
            self.key_array.append(np.sort(keys))
            keys = keys[np.argsort(keys % np.uint64(self.primes[o * 8]))]
            self.anchor_keys.append(keys)
            k = len(keys)
            width = max(1, (k - 1).bit_length())
            for h in range(8):
                n = self.primes[8 * o + h]
                j = (keys % np.uint64(n)).astype("u4")
                perm = np.argsort(j)
                sorted_j = j[perm]
                if np.any(sorted_j[1:] <= sorted_j[:-1]):
                    raise ValueError("selected groups share a head row")
                directories = np.searchsorted(
                    sorted_j, np.arange(0, 256 * ((n + 255) // 256 + 1), 256)
                ).astype("i4")
                largest = max(largest, int(np.diff(directories).max()))
                header.append(
                    [n, start, d_off, l_off, w_off, width, self.bounds[o], tail]
                )
                dirs.append(directories)
                lows.append(sorted_j.astype("u1"))
                if h:
                    w = group_words(perm.astype("u4"), width)
                    words.append(w)
                    w_off += len(w)
                d_off += len(directories)
                l_off += k
                tail += n - k
                start += n
        assert tail == self.rows
        self.steps = largest.bit_length()

        def upload(a):
            return torch.from_numpy(a).to(device)

        self.meta = upload(np.array(header, dtype="i4"))
        self.directory = upload(np.concatenate(dirs))
        self.low = upload(np.concatenate(lows))
        self.packed = upload(np.concatenate(words))
        self.keys = (
            upload(np.concatenate(self.key_array).view("i8")) if with_replica else None
        )
        self.limits = upload(self.bounds) if with_replica else None
        self.compact_bytes = sum(
            t.numel() * t.element_size()
            for t in (self.meta, self.directory, self.low, self.packed)
        )
        self.replica_bytes = int(self.bounds[-1]) * 8 + self.bounds.nbytes

    def query(self, hashed, out, mode):
        if mode not in ("natural", "replica", "compact"):
            raise ValueError(mode)
        if (
            hashed.dtype != torch.int64
            or not hashed.is_contiguous()
            or hashed.ndim == 0
            or hashed.shape[-1] != self.orders
            or out.dtype != torch.int32
            or out.shape != (*hashed.shape, 8)
            or not out.is_contiguous()
            or hashed.device != self.meta.device
            or out.device != hashed.device
        ):
            raise ValueError("invalid hash/output tensor")
        if mode == "replica" and self.keys is None:
            raise ValueError("replica directory was not requested")
        n = hashed.numel()
        if n:
            _query[(triton.cdiv(n, 32),)](
                hashed,
                out,
                self.meta,
                self.directory,
                self.low,
                self.packed,
                self.limits if self.limits is not None else self.meta,
                self.keys if self.keys is not None else self.meta,
                n,
                self.rows,
                self.orders,
                mode,
                self.steps,
                self.key_steps,
                32,
            )

    def lookup_rows(self, logical_rows, out):
        """Translate arbitrary global logical IDs, including de-duplicated cache misses.
        Invalid and padding IDs produce -1. Inputs and output may share storage.
        """
        if (
            logical_rows.dtype != torch.int32
            or out.dtype != torch.int32
            or out.shape != logical_rows.shape
            or not out.is_contiguous()
            or not logical_rows.is_contiguous()
            or logical_rows.device != self.meta.device
            or out.device != logical_rows.device
        ):
            raise ValueError(
                "expected contiguous int32 CUDA rows and matching slot output"
            )
        n = logical_rows.numel()
        if n:
            _logical_rows[(triton.cdiv(n, 128),)](
                logical_rows,
                out,
                n,
                self.rows,
                self.meta,
                self.directory,
                self.low,
                self.packed,
                len(self.primes),
                (len(self.primes) - 1).bit_length(),
                self.steps,
                128,
            )


@triton.jit
def _logical_rows(
    ids,
    out,
    n,
    rows,
    meta,
    directory,
    low,
    packed,
    COLS: tl.constexpr,
    COL_BITS: tl.constexpr,
    STEPS: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    r = tl.load(ids + i, i < n, -1)
    valid = (r >= 0) & (r < rows)
    r = tl.where(valid, r, 0)
    c = tl.full((B,), 0, tl.int32)
    for k in tl.static_range(COL_BITS - 1, -1, -1):
        pivot = tl.minimum(c + (1 << k), COLS - 1)
        c = tl.where(tl.load(meta + 8 * pivot + 1) <= r, pivot, c)
    slot = _compact(
        r - tl.load(meta + 8 * c + 1), c, meta, directory, low, packed, STEPS
    )
    tl.store(out + i, tl.where(valid, slot, -1), i < n)
