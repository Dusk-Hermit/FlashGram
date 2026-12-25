"""CUDA planner frontend: device IDs → GPU sort/dedup → host IO metadata.

The current coordinator still consumes plan metadata on CPU. This avoids moving
raw IDs to CPU just to run the planner, but is NOT zero-D2H device scheduling.
"""

import ctypes as c
import struct

from .cuda import CudaComponents
from .cuda_control import CudaControl
from .planner import BatchPlan


class PlanView(c.Structure):
    _fields_ = [
        (name, c.c_void_p)
        for name in (
            "unique",
            "blocks",
            "inverse",
            "first",
            "hot",
            "offsets",
            "count",
            "error",
        )
    ]


class DevicePlanner:
    def __init__(self, layout, hot_rows=(), *, max_references=4096, device=0):
        self.components = CudaComponents(
            layout, hot_rows, max_references=max_references, cache_sets=1, device=device
        )
        self.runtime = CudaControl(device)
        self.max_references = max_references
        self.lib = self.components.lib
        self.lib.eg_plan_device.argtypes = [
            c.c_void_p,
            c.c_void_p,
            c.c_int,
            c.c_void_p,
            c.POINTER(PlanView),
        ]

    def plan_device(self, pointer, count, *, stream=0):
        if (
            type(count) is not int
            or not 0 <= count <= self.max_references
            or (count and not pointer)
        ):
            raise ValueError("device planner capacity/pointer invalid")
        if not self.components.handle:
            raise RuntimeError("device planner closed")
        view = PlanView()
        self.components._check(
            self.lib.eg_plan_device(
                self.components.handle, pointer, count, stream, c.byref(view)
            )
        )
        self.runtime.synchronize(stream)
        n = struct.unpack("<i", self.runtime.download(view.count, 4))[0]
        error = struct.unpack("<i", self.runtime.download(view.error, 4))[0]
        if error or not 0 <= n <= count:
            raise ValueError("device planner rejected input")

        def values(pointer, length, code):
            size = 8 if code == "q" else 4
            return (
                struct.unpack(
                    f"<{length}{code}", self.runtime.download(pointer, length * size)
                )
                if length
                else ()
            )

        return BatchPlan(
            values(view.unique, n, "q"),
            values(view.inverse, count, "i"),
            values(view.first, n, "i"),
            values(view.hot, n, "i"),
            values(view.blocks, n, "q"),
            values(view.offsets, n, "i"),
        )

    def close(self):
        self.components.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
