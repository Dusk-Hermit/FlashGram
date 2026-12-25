"""Optional CPU-submitted cuFile backend; direct path still requires hardware validation."""

import ctypes as c
import json
import os
from pathlib import Path


def strict_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    if not isinstance(config, dict) or not isinstance(config.get("properties"), dict):
        raise ValueError("invalid GDS configuration")
    properties = config.get("properties", {})
    if (
        properties.get("allow_compat_mode") is not False
        or properties.get("force_compat_mode") is not False
        or properties.get("rdma_dynamic_routing", False)
    ):
        raise ValueError(
            "GDS requires explicit disabled compatibility/force/dynamic routing"
        )
    if config.get("fs") or config.get("profile"):
        raise ValueError("V1 GDS config cannot contain filesystem/profile overrides")
    return path


class GdsReader:
    def __init__(self, path, block_count, *, config, device=0):
        if (
            type(block_count) is not int
            or block_count <= 0
            or block_count % 4
            or block_count > (2**63 - 1) // 1024
        ):
            raise ValueError("GDS image must contain a multiple of four 1KiB blocks")
        setting = strict_config(config)
        if os.environ.get("CUFILE_ENV_PATH_JSON", str(setting)) != str(setting):
            raise RuntimeError("cuFile config already differs; use an isolated worker")
        os.environ["CUFILE_ENV_PATH_JSON"] = str(setting)
        self.lib = c.CDLL(
            str(Path(__file__).resolve().parents[1] / "build/libengram_gds.so")
        )
        if not hasattr(self.lib, "eg_gds_open"):
            raise RuntimeError("IO library was not built with --gds")
        p = c.c_void_p
        self.lib.eg_gds_error.restype = c.c_char_p
        self.lib.eg_gds_open.argtypes = [c.c_char_p, c.c_uint64, c.c_int]
        self.lib.eg_gds_open.restype = p
        self.lib.eg_gds_read.argtypes = [
            p,
            c.POINTER(c.c_uint64),
            c.c_uint,
            p,
            c.POINTER(p),
            c.POINTER(c.c_uint64),
        ]
        for name in ("eg_gds_wait", "eg_gds_release"):
            getattr(self.lib, name).argtypes = [p, p]
        self.lib.eg_gds_close.argtypes = [p]
        self.block_count = block_count
        self.device = device
        self.handle = self.lib.eg_gds_open(
            str(Path(path)).encode(), block_count, device
        )
        if not self.handle:
            raise RuntimeError(self.lib.eg_gds_error().decode())

    def _check(self, rc):
        if rc:
            raise RuntimeError(self.lib.eg_gds_error().decode())

    def read_device(self, blocks, *, stream=0):
        if not self.handle:
            raise RuntimeError("GDS reader closed")
        ids = tuple(blocks)
        if (
            not 1 <= len(ids) <= 32
            or len(set(ids)) != len(ids)
            or any(type(b) is not int or not 0 <= b < self.block_count for b in ids)
        ):
            raise ValueError("invalid GDS block request")
        source = (c.c_uint64 * len(ids))(*ids)
        output, pages = c.c_void_p(), c.c_uint64()
        self._check(
            self.lib.eg_gds_read(
                self.handle, source, len(ids), stream, c.byref(output), c.byref(pages)
            )
        )
        return {
            "device_pointer": output.value,
            "count": len(ids),
            "block_stride": 1024,
            "cuFile_read_requests": pages.value,
            "requested_bytes": len(ids) * 1024,
            "cuFile_requested_bytes": pages.value * 4096,
            "hardware_path_validated": False,
        }

    def wait_ready(self, *, stream=0):
        if not self.handle:
            raise RuntimeError("GDS reader closed")
        self._check(self.lib.eg_gds_wait(self.handle, stream))

    def release_after(self, *, stream=0):
        if not self.handle:
            raise RuntimeError("GDS reader closed")
        self._check(self.lib.eg_gds_release(self.handle, stream))

    def close(self):
        if self.handle:
            self._check(self.lib.eg_gds_close(self.handle))
            self.handle = None
