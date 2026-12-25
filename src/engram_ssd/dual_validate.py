from pathlib import Path

def gds_runtime_identity():
    """Check the process's actual cuFile symbol provider, without CUDA calls."""
    import ctypes
    import os

    expected = os.environ.get("ENGRAM_GDS_EXPECTED_CUFILE")
    if not expected:
        return {"library_pin": "not_requested"}

    class Info(ctypes.Structure):
        _fields_ = [("filename", ctypes.c_char_p), ("base", ctypes.c_void_p),
                    ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p)]

    process = ctypes.CDLL(None)
    process.dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(Info)]
    process.dladdr.restype = ctypes.c_int
    info = Info()
    pointer = ctypes.cast(process.cuFileBatchIOGetStatus, ctypes.c_void_p)
    if not process.dladdr(pointer, ctypes.byref(info)) or not info.filename:
        raise RuntimeError("cannot identify the actual cuFile function provider")
    actual = Path(info.filename.decode()).resolve()
    if actual != Path(expected).resolve():
        raise RuntimeError(f"cuFile provider mismatch: actual={actual}; expected={expected}")
    return {"library_pin": "verified", "cufile_function_provider": str(actual)}
