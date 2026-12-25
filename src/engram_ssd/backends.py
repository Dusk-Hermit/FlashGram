"""Explicit adapters: strict GDS and checked GPU-native NVMe, never fallback.

Native v1 checks a 16B result on host before exposing payload. GPU still produces
and submits NVMe commands, and payload never bounces through CPU. This checked
integration is NOT claimed to be CPU-free control or graph capturable.
"""

import struct
from dataclasses import dataclass

from .cuda_control import CudaBuffer, CudaControl


@dataclass(frozen=True)
class BlockLease:
    generation: int
    pointer: int
    count: int
    block_stride: int = 1024


class CheckedTransport:
    """One owner and one lease, official stream synchronization for retirement."""

    max_blocks = 32
    slots = 1

    def __init__(self, provider, block_count, device, runtime=None):
        if type(block_count) is not int or not 0 < block_count < 2**63 // 1024:
            raise ValueError("invalid transport block count")
        self.provider, self.block_count, self.device = provider, block_count, device
        self.runtime = runtime or CudaControl(device)
        self.generation = 0
        self.current = None
        self.state = "idle"
        self.stream = 0
        self.failed = False

    def _check(self, lease):
        if lease is not self.current or self.state in ("idle", "closed"):
            raise RuntimeError("stale transport lease")

    def _ids(self, ids):
        if self.failed or self.state != "idle":
            raise RuntimeError("transport backpressure/failed/closed")
        ids = tuple(ids)
        if (
            not 1 <= len(ids) <= self.max_blocks
            or len(set(ids)) != len(ids)
            or any(type(i) is not int or not 0 <= i < self.block_count for i in ids)
        ):
            raise ValueError("invalid block IDs")
        return ids

    def release_after(self, lease, *, stream=0):
        self._check(lease)
        if self.state != "borrowed" or stream != self.stream:
            raise RuntimeError("release requires sole consumer stream")
        self.provider.release_after(stream=stream)
        self.state = "released"

    def cancel(self, lease):
        self._check(lease)
        if self.state == "borrowed":
            raise RuntimeError("borrowed lease cannot cancel")
        if self.state == "submitted":
            self._wait_dependency(self.stream)
            self.state = "borrowed"
            self.release_after(lease, stream=self.stream)

    def await_retired(self, lease):
        self._check(lease)
        if self.state != "released":
            raise RuntimeError("transport lease has not been released")
        try:
            self.runtime.synchronize(self.stream)
        except BaseException:
            self.failed = True
            raise
        self.state = "idle"

    def close(self):
        if self.state == "closed":
            return
        if self.state != "idle":
            raise RuntimeError("outstanding transport lease")
        self.provider.close()  # Native poison explicitly refuses ordinary close.
        self.state = "closed"

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class GdsTransport(CheckedTransport):
    def __init__(self, reader, *, runtime=None):
        super().__init__(reader, reader.block_count, reader.device, runtime)

    def submit(self, ids, *, stream=0):
        ids = self._ids(ids)
        view = self.provider.read_device(ids, stream=stream)
        self.generation += 1
        self.current = BlockLease(self.generation, view["device_pointer"], len(ids))
        self.state, self.stream = "submitted", stream
        return self.current

    def _wait_dependency(self, stream):
        self.provider.wait_ready(stream=stream)

    def wait_ready(self, lease, *, stream=0):
        self._check(lease)
        if self.state != "submitted":
            raise RuntimeError("GDS output already borrowed/released")
        self._wait_dependency(stream)
        self.state, self.stream = "borrowed", stream


class NativeTransport(CheckedTransport):
    def __init__(self, binding, block_count, *, runtime=None):
        data = binding.authorization
        if block_count > data["lba_count"] // 2:
            raise ValueError("image exceeds authorized native read window")
        super().__init__(binding, block_count, data["gpu_id"], runtime)
        self.ids_buffer = CudaBuffer(self.runtime, self.max_blocks * 8)
        self.result_pointer = None

    def submit(self, ids, *, stream=0):
        ids = self._ids(ids)
        # Metadata only. Blocking upload also owns its temporary source lifetime.
        self.runtime.upload(self.ids_buffer.pointer, struct.pack(f"<{len(ids)}Q", *ids))
        view = self.provider.enqueue_device(
            self.ids_buffer.pointer, len(ids), stream=stream
        )
        self.generation += 1
        self.current = BlockLease(self.generation, view.pointer, len(ids))
        self.result_pointer = view.result_pointer
        self.state, self.stream = "submitted", stream
        return self.current

    def _wait_dependency(self, stream):
        self.provider.wait_io_done(stream=stream)

    def wait_ready(self, lease, *, stream=0):
        self._check(lease)
        if self.state != "submitted":
            raise RuntimeError("native output already borrowed/released")
        self._wait_dependency(stream)
        self.state, self.stream = "borrowed", stream
        try:
            self.runtime.synchronize(stream)
            error, completed, status, reserved = struct.unpack(
                "<4I", self.runtime.download(self.result_pointer, 16)
            )
        except BaseException:
            self.failed = True  # No release/unmap on unknown CUDA completion.
            raise
        if error or completed != lease.count or reserved:
            # No payload consumer was submitted; retire only the issued GPU work.
            self.release_after(lease, stream=stream)
            self.failed = (
                error not in (1, 4) or completed != lease.count or bool(reserved)
            )
            raise RuntimeError(
                f"native NVMe read failed: error={error} completions={completed} status={status}"
            )

    def cancel(self, lease):
        # wait_ready may already retire an error result before propagating it.
        super().cancel(lease)

    def close(self):
        super().close()
        self.ids_buffer.close()

    def quiesce_close(self, *, acknowledge_controller_reset):
        if self.state != "idle":
            raise RuntimeError("native GPU/consumer lease not retired")
        self.provider.quiesce_close(
            acknowledge_controller_reset=acknowledge_controller_reset
        )
        self.ids_buffer.close()
        self.state = "closed"
