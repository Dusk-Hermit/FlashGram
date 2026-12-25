"""GPU-published requests → native io_uring worker → registered host → async H2D.

Only observe() downloads payloads; the transport hot path never returns Python
bytes. One consumer stream per ticket, explicit release, bounded buffer leases.
"""

import ctypes as c
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DeviceBlocks:
    ticket: int
    pointer: int
    count_pointer: int
    block_stride: int = 1024


class RelayEngine:
    def __init__(self, path, block_count, *, max_blocks=32, slots=2, device=0):
        if type(block_count) is not int or not 0 <= block_count <= (2**63 - 1) // 1024:
            raise ValueError("invalid block count")
        if (
            type(max_blocks) is not int
            or not 1 <= max_blocks <= 32
            or type(slots) is not int
            or not 1 <= slots <= 8
        ):
            raise ValueError("invalid relay pool capacity")
        lib = Path(__file__).resolve().parents[1] / "build/libengram_io.so"
        self.lib = c.CDLL(str(lib))
        p, u64 = c.c_void_p, c.c_uint64
        self.lib.eg_relay_error.restype = c.c_char_p
        self.lib.eg_relay_open.argtypes = [c.c_char_p, u64, c.c_uint, c.c_uint, c.c_int]
        self.lib.eg_relay_open.restype = p
        self.lib.eg_relay_submit_host.argtypes = [
            p,
            c.POINTER(u64),
            c.c_int,
            p,
            c.POINTER(u64),
        ]
        self.lib.eg_relay_submit_device.argtypes = [p, p, p, c.c_int, p, c.POINTER(u64)]
        self.lib.eg_relay_view.argtypes = [p, u64, c.POINTER(p), c.POINTER(p)]
        self.lib.eg_relay_wait.argtypes = [p, u64, p, c.c_uint]
        self.lib.eg_relay_release.argtypes = [p, u64, p]
        self.lib.eg_relay_cancel.argtypes = [p, u64]
        self.lib.eg_relay_query.argtypes = [p, u64, c.POINTER(c.c_int)]
        self.lib.eg_relay_observe.argtypes = [
            p,
            u64,
            p,
            c.c_uint,
            c.c_uint,
            c.POINTER(c.c_uint),
        ]
        self.lib.eg_relay_close.argtypes = [p]
        self.max_blocks, self.block_count = max_blocks, block_count
        self.device = device
        self.slots = slots
        self.handle = self.lib.eg_relay_open(
            str(Path(path)).encode(), block_count, max_blocks, slots, device
        )
        if not self.handle:
            raise RuntimeError(self.lib.eg_relay_error().decode())

    def _check(self, rc):
        if not self.handle:
            raise RuntimeError("relay is closed")
        if rc:
            raise RuntimeError(self.lib.eg_relay_error().decode())

    def _open(self):
        if not self.handle:
            raise RuntimeError("relay is closed")

    def _view(self, ticket):
        output, count = c.c_void_p(), c.c_void_p()
        self._check(
            self.lib.eg_relay_view(self.handle, ticket, c.byref(output), c.byref(count))
        )
        return DeviceBlocks(ticket, output.value, count.value)

    def submit(self, block_ids, *, stream=0):
        self._open()
        ids = tuple(block_ids)
        if (
            len(ids) > self.max_blocks
            or len(set(ids)) != len(ids)
            or any(type(b) is not int or not 0 <= b < self.block_count for b in ids)
        ):
            raise ValueError("invalid or duplicate relay block IDs")
        source = (c.c_uint64 * len(ids))(*ids)
        ticket = c.c_uint64()
        self._check(
            self.lib.eg_relay_submit_host(
                self.handle, source, len(ids), stream, c.byref(ticket)
            )
        )
        return self._view(ticket.value)

    def submit_device(self, blocks_pointer, *, count_pointer=0, upper_bound, stream=0):
        self._open()
        if not blocks_pointer or not 0 <= upper_bound <= self.max_blocks:
            raise ValueError("invalid device block view")
        ticket = c.c_uint64()
        self._check(
            self.lib.eg_relay_submit_device(
                self.handle,
                blocks_pointer,
                count_pointer,
                upper_bound,
                stream,
                c.byref(ticket),
            )
        )
        return self._view(ticket.value)

    def wait_ready(self, view, *, stream=0, timeout_ms=10000):
        self._open()
        self._check(
            self.lib.eg_relay_wait(self.handle, view.ticket, stream, timeout_ms)
        )

    def release_after(self, view, *, stream=0):
        self._open()
        self._check(self.lib.eg_relay_release(self.handle, view.ticket, stream))

    def cancel(self, view):
        self._open()
        self._check(self.lib.eg_relay_cancel(self.handle, view.ticket))

    def phase(self, view):
        self._open()
        phase = c.c_int()
        self._check(self.lib.eg_relay_query(self.handle, view.ticket, c.byref(phase)))
        return ("free", "requested", "reading", "enqueued", "released", "failed")[
            phase.value
        ]

    def observe(self, view, *, timeout_ms=10000):
        self._open()
        output = c.create_string_buffer(self.max_blocks * 1024)
        count = c.c_uint()
        self._check(
            self.lib.eg_relay_observe(
                self.handle,
                view.ticket,
                output,
                len(output),
                timeout_ms,
                c.byref(count),
            )
        )
        return tuple(output.raw[i * 1024 : (i + 1) * 1024] for i in range(count.value))

    def await_retired(self, view, *, timeout=10):
        deadline = time.monotonic() + timeout
        while self.phase(view) != "free":
            if time.monotonic() >= deadline:
                raise TimeoutError("relay lease not retired")
            time.sleep(0.001)

    def close(self):
        if self.handle:
            self._check(self.lib.eg_relay_close(self.handle))
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
