"""Small checked CUDA runtime owner for metadata and explicit test observations."""

import ctypes as c


def load_runtime():
    """CUDA 13-only hosts must not require the CUDA 12 runtime soname.

    This selects a GPU runtime, never a CPU fallback. A successfully loaded
    runtime's initialization errors are propagated without trying another ABI.
    """
    failures = []
    for name in ("libcudart.so.13", "libcudart.so.12"):
        try:
            return c.CDLL(name)
        except OSError as error:
            failures.append(f"{name}: {error}")
    raise OSError("No supported CUDA runtime is loadable; " + "; ".join(failures))


class CudaControl:
    def __init__(self, device=0):
        self.lib = load_runtime()
        p = c.c_void_p
        self.lib.cudaGetErrorString.argtypes = [c.c_int]
        self.lib.cudaGetErrorString.restype = c.c_char_p
        self.lib.cudaMalloc.argtypes = [c.POINTER(p), c.c_size_t]
        self.lib.cudaFree.argtypes = [p]
        self.lib.cudaMemcpy.argtypes = [p, p, c.c_size_t, c.c_int]
        self.lib.cudaMemcpyAsync.argtypes = [p, p, c.c_size_t, c.c_int, p]
        self.lib.cudaStreamSynchronize.argtypes = [p]
        self.lib.cudaSetDevice.argtypes = [c.c_int]
        self.device = device
        self.select()

    def check(self, rc):
        if rc:
            raise RuntimeError(self.lib.cudaGetErrorString(rc).decode())

    def select(self):
        self.check(self.lib.cudaSetDevice(self.device))

    def allocate(self, size):
        self.select()
        pointer = c.c_void_p()
        self.check(self.lib.cudaMalloc(c.byref(pointer), size))
        return pointer.value

    def free(self, pointer):
        self.select()
        self.check(self.lib.cudaFree(pointer))

    def upload(self, pointer, data):
        self.select()
        source = c.create_string_buffer(data)
        self.check(self.lib.cudaMemcpy(pointer, source, len(data), 1))

    def download(self, pointer, size):
        self.select()
        output = c.create_string_buffer(size)
        self.check(self.lib.cudaMemcpy(output, pointer, size, 2))
        return output.raw

    def synchronize(self, stream=0):
        self.select()
        self.check(self.lib.cudaStreamSynchronize(stream))


class CudaBuffer:
    def __init__(self, runtime, size):
        self.runtime, self.size = runtime, size
        self.pointer = runtime.allocate(size)

    def close(self):
        if self.pointer:
            self.runtime.free(self.pointer)
            self.pointer = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
