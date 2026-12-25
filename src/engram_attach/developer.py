"""Controlled physical READs for sensitivity experiments on synthetic weights."""

import ctypes as c

import torch

from engram_ssd.v2 import PipelineView, StreamView


def candidates(ids, basis):
    """Return at fixed shape, keeping first occurrence order without a CPU count read."""
    n = ids.numel()
    pos = torch.arange(n, device=ids.device)
    if basis == "logical":
        return ids, pos, n
    ordered, perm = ids.sort(stable=True)
    first = torch.ones_like(ids, dtype=torch.bool)
    first[1:] = ordered[1:] != ordered[:-1]
    first_pos = perm[torch.where(first, pos, 0).cummax(0).values]
    flags = torch.empty_like(first).scatter_(0, perm, first)
    prefix = flags.cumsum(0)
    unique = prefix[-1]
    dest = torch.where(flags, prefix - 1, unique + pos - prefix)
    rows = torch.empty_like(ids).scatter_(0, dest, ids)
    inverse = torch.empty_like(ids).scatter_(0, perm, prefix[first_pos] - 1)
    return rows, inverse, unique


def alias(ptr, length, dtype, device):
    class DeviceBuffer:
        __cuda_array_interface__ = dict(
            version=2, typestr=dtype, shape=(length,), data=(ptr, False), strides=None
        )

    tensor = torch.as_tensor(DeviceBuffer(), device=device)
    if tensor.data_ptr() != ptr:
        raise RuntimeError("developer workspace did not alias device allocation")
    return tensor


class ControlledReads:
    def __init__(self, adapter, spec, first_lba):
        self.pipe = p = adapter.pipeline
        self.backend = adapter.backend
        self.stream = adapter.prefetch_stream
        self.device = adapter.raw.device
        self.spec = spec
        self.first_lba = first_lba
        self.dim = spec.dim
        self.ready = torch.cuda.Event()
        self.carry = torch.zeros((), dtype=torch.long, device=self.device)
        self.totals = torch.zeros(3, dtype=torch.long, device=self.device)
        # Initialize the existing extraction/transport workspace once. Timed steps
        # directly supply one-sector commands; the normal planner is bypassed.
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            dummy = torch.zeros(p.capacity, dtype=torch.long, device=self.device)
            count = torch.ones(1, dtype=torch.int, device=self.device)
            v = PipelineView()
            p.check(
                p.lib.eg_v2_begin(
                    p.handle,
                    dummy.data_ptr(),
                    count.data_ptr(),
                    0,
                    0,
                    p.capacity,
                    self.stream.cuda_stream,
                    c.byref(v),
                )
            )
            sv, width = StreamView(), c.c_int()
            p.lib.eg_v3_stream_view.argtypes = [
                c.c_void_p,
                c.c_uint64,
                c.POINTER(StreamView),
                c.POINTER(c.c_int),
            ]
            p.check(
                p.lib.eg_v3_stream_view(
                    p.handle, spec.block, c.byref(sv), c.byref(width)
                )
            )
            if width.value != 2 * self.dim or v.capacity != p.capacity:
                raise RuntimeError("unexpected transport workspace geometry")
            self.view = v

            def buf(ptr, length=None, dtype="<i4"):
                return alias(
                    ptr, p.capacity if length is None else length, dtype, self.device
                )

            ar = torch.arange(p.capacity, device=self.device, dtype=torch.int)
            for ptr in (sv.order, sv.group_begin):
                buf(ptr).copy_(ar)
            buf(sv.group_end).copy_(ar + 1)
            buf(v.sector_counts).fill_(1)
            buf(v.disks).zero_()
            buf(v.error, 1).zero_()
            self.read_count = buf(v.read_count, 1)
            self.unique_count = buf(v.unique_count, 1)
            self.lbas = buf(v.lbas, dtype="<i8")
            self.offsets = buf(sv.payload_offsets)
            self.records = (
                buf(v.records, p.capacity * width.value, "|u1")
                .view(torch.bfloat16)
                .reshape(-1, self.dim)
            )

            self.records.zero_()

    def start(self, ids):
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            ids.record_stream(self.stream)
            flat = ids.reshape(-1)
            n = flat.numel()
            rows, inverse, eligible = candidates(flat, self.spec.developer_basis)
            read_pct = 100 - self.spec.developer_saving
            base = eligible if self.spec.developer_basis == "after_unique" else n
            numerator = base * read_pct + self.carry
            quota = numerator // 100
            self.carry.copy_(numerator % 100)
            k = (
                quota.clamp_max(eligible)
                if isinstance(eligible, int)
                else torch.minimum(quota, eligible)
            )
            self.totals[0].add_(n)
            self.totals[1].add_(eligible)
            self.totals[2].add_(k)
            self.read_count.copy_(k)
            self.unique_count.copy_(k)
            bound = (n * read_pct + 99) // 100
            if bound:
                per_sector = 512 // (2 * self.dim)
                self.lbas[:bound].copy_(self.first_lba + rows[:bound] // per_sector)
                self.offsets[:bound].copy_(
                    rows[:bound].remainder(per_sector) * (2 * self.dim)
                )
                view = PipelineView.from_buffer_copy(self.view)
                view.capacity = bound
                if self.backend.supports_streaming:
                    self.backend.enqueue_pipeline(
                        self.pipe, view, self.stream.cuda_stream
                    )
                else:
                    for begin in range(0, bound, self.pipe.wave_size):
                        self.backend.enqueue_wave(
                            self.pipe, view, begin, self.stream.cuda_stream
                        )
                        self.pipe.check(
                            self.pipe.lib.eg_v2_extract_wave(
                                self.pipe.handle, begin, self.stream.cuda_stream
                            )
                        )
                self.pipe.assert_success_device(stream=self.stream.cuda_stream)
            self.mask = inverse < k
            # Gather into a separate tensor before the next use of the workspace.
            self.values = (
                self.records[inverse.clamp_max(max(0, bound - 1))]
                if bound
                else torch.zeros(
                    (n, self.dim), device=self.device, dtype=torch.bfloat16
                )
            )
            self.shape = (ids.shape[0], ids.shape[1] * self.dim)
            self.ready.record(self.stream)

    def take(self, decode):
        current = torch.cuda.current_stream(self.device)
        current.wait_event(self.ready)
        self.values.record_stream(current)
        self.mask.record_stream(current)
        return torch.where(self.mask[:, None], decode(self.values), 0).reshape(
            self.shape
        )

    def audit(self):
        logical, eligible, issued = self.totals.tolist()
        return dict(
            target_saving_pct=self.spec.developer_saving,
            basis=self.spec.developer_basis,
            logical_rows=logical,
            eligible_rows=eligible,
            planned_commands=issued,
            logical_saving=1 - issued / logical if logical else None,
            eligible_saving=1 - issued / eligible if eligible else None,
        )
