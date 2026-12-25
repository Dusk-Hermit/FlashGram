"""GPU-only controller stream fork/join, preserving the parent's SM domain."""

import ctypes as c

from .cuda_control import CudaControl
from .resources import ResourceStream


class ControllerStreams:
    def __init__(self, parent, count, *, device=0):
        self.parent = parent
        self.runtime = CudaControl(device)
        lib, pv = self.runtime.lib, c.c_void_p
        lib.cudaStreamIsCapturing.argtypes = [pv, c.POINTER(c.c_int)]
        capture = c.c_int()
        self.runtime.check(lib.cudaStreamIsCapturing(parent, c.byref(capture)))
        if capture.value:
            raise ValueError(
                "multi-controller IO needs an eager warmup before Graph capture"
            )
        lib.cudaEventCreateWithFlags.argtypes = [c.POINTER(pv), c.c_uint]
        lib.cudaEventRecord.argtypes = [pv, pv]
        lib.cudaStreamWaitEvent.argtypes = [pv, pv, c.c_uint]
        lib.cudaEventDestroy.argtypes = [pv]
        self.streams, self.ready, self.request = [], [], pv()
        self.runtime.check(lib.cudaEventCreateWithFlags(c.byref(self.request), 2))
        try:
            for _ in range(count):
                self.streams.append(ResourceStream(parent))
                event = pv()
                self.runtime.check(lib.cudaEventCreateWithFlags(c.byref(event), 2))
                self.ready.append(event)
        except BaseException:
            self.close()
            raise

    def enqueue(self, operations, parent):
        if parent != self.parent or len(operations) != len(self.streams):
            raise ValueError(
                "controller streams require one stable producer and branch count"
            )
        lib = self.runtime.lib
        self.runtime.check(lib.cudaEventRecord(self.request, parent))
        for branch, ready, operation in zip(self.streams, self.ready, operations):
            self.runtime.check(lib.cudaStreamWaitEvent(branch.stream, self.request, 0))
            operation(branch.stream)
            self.runtime.check(lib.cudaEventRecord(ready, branch.stream))
        for ready in self.ready:
            self.runtime.check(lib.cudaStreamWaitEvent(parent, ready, 0))

    def close(self):
        for branch in reversed(self.streams):
            branch.close()
        for event in self.ready:
            self.runtime.check(self.runtime.lib.cudaEventDestroy(event))
        if self.request:
            self.runtime.check(self.runtime.lib.cudaEventDestroy(self.request))
        self.streams, self.ready, self.request = [], [], None
