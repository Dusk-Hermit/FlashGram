"""Explicit opt-in SM partition resources; never silently replace with full GPU."""

import ctypes as c
from pathlib import Path


class GreenContext:
    def __init__(self, requested_sms=4, *, device=0):
        if type(requested_sms) is not int or not 1 <= requested_sms <= 1024:
            raise ValueError("invalid SM count")
        self.lib = c.CDLL(
            str(Path(__file__).resolve().parents[1] / "build/libengram_components.so")
        )
        p, pu = c.c_void_p, c.POINTER(c.c_uint)
        self.lib.eg_resource_error.restype = c.c_char_p
        self.lib.eg_green_open.argtypes = [c.c_int, c.c_uint, c.POINTER(p), pu]
        self.lib.eg_green_open.restype = p
        self.lib.eg_green_probe.argtypes = [p, pu]
        self.lib.eg_green_close.argtypes = [p]
        stream, assigned = p(), c.c_uint()
        self.handle = self.lib.eg_green_open(
            device, requested_sms, c.byref(stream), c.byref(assigned)
        )
        if not self.handle:
            raise RuntimeError(self.lib.eg_resource_error().decode())
        self.stream, self.assigned_sms, self.device = (
            stream.value,
            assigned.value,
            device,
        )

    def observed_sm_ids(self):
        if not self.handle:
            raise RuntimeError("green context closed")
        values = (c.c_uint * 256)()
        if self.lib.eg_green_probe(self.handle, values):
            raise RuntimeError(self.lib.eg_resource_error().decode())
        return tuple(sorted(set(values)))

    def close(self):
        if self.handle:
            if self.lib.eg_green_close(self.handle):
                raise RuntimeError(self.lib.eg_resource_error().decode())
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class ResourceStream:
    """An extra stream on the parent's exact green/full-device domain."""

    def __init__(self, parent):
        self.lib = c.CDLL(
            str(Path(__file__).resolve().parents[1] / "build/libengram_components.so")
        )
        self.lib.eg_resource_error.restype = c.c_char_p
        self.lib.eg_stream_clone_open.argtypes = [c.c_void_p, c.POINTER(c.c_void_p)]
        self.lib.eg_stream_clone_open.restype = c.c_void_p
        self.lib.eg_stream_clone_close.argtypes = [c.c_void_p]
        output = c.c_void_p()
        self.handle = self.lib.eg_stream_clone_open(parent, c.byref(output))
        if not self.handle:
            raise RuntimeError(self.lib.eg_resource_error().decode())
        self.stream = output.value

    def close(self):
        if self.handle:
            if self.lib.eg_stream_clone_close(self.handle):
                raise RuntimeError(self.lib.eg_resource_error().decode())
            self.handle = None
