"""ctypes component harness; no torch dependency and no silent CPU fallback.

Methods return host snapshots for differential testing and therefore synchronize.
Native eg_plan_device is the separate no-D2H entry for future framework integration.
"""

import ctypes as c
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path

from .layout import BLOCK_BYTES, RECORD_BYTES, PackedLayout, RowAddress, validate_record
from .planner import BatchPlan, CpuPlanner


class CudaComponents:
    def __init__(
        self,
        layout: PackedLayout,
        hot_rows: Sequence[int] = (),
        *,
        max_references: int = 4096,
        cache_sets: int = 4,
        device: int = 0,
        library: Path | None = None,
    ):
        config = CpuPlanner(layout, hot_rows, max_references=max_references)
        self.layout, self.hot_rows = layout, config.hot_rows
        self.max_references = max_references
        self.lock = threading.Lock()
        path = (
            library
            or Path(__file__).resolve().parents[1] / "build/libengram_components.so"
        )
        if not path.is_file():
            raise RuntimeError(
                "CUDA components not built; run .venv/bin/python tools/build_native.py"
            )
        self.lib = c.CDLL(str(path))
        p64, pi, pv = c.POINTER(c.c_int64), c.POINTER(c.c_int), c.c_void_p
        self.lib.eg_last_error.restype = c.c_char_p
        self.lib.eg_create.argtypes = [
            c.c_int,
            c.c_int,
            c.c_int64,
            c.c_int64,
            p64,
            c.c_int,
            c.c_int,
        ]
        self.lib.eg_create.restype = pv
        self.lib.eg_destroy.argtypes = [pv]
        self.lib.eg_plan_host.argtypes = [
            pv,
            p64,
            c.c_int,
            p64,
            pi,
            pi,
            pi,
            p64,
            pi,
            pi,
        ]
        self.lib.eg_dequant_host.argtypes = [pv, pv, c.c_int, pi, c.c_int, pv]
        self.lib.eg_dequant_blocks_host.argtypes = [
            pv,
            pv,
            c.c_int,
            pi,
            pi,
            c.c_int,
            pv,
        ]
        self.lib.eg_cache_query_host.argtypes = [pv, p64, c.c_int, pi, pv]
        self.lib.eg_cache_commit_host.argtypes = [pv, p64, pv, c.c_int]
        hot = (c.c_int64 * len(self.hot_rows))(*self.hot_rows)
        self.handle = self.lib.eg_create(
            device,
            max_references,
            layout.row_start,
            layout.row_count,
            hot,
            len(hot),
            cache_sets,
        )
        if not self.handle:
            raise RuntimeError(self.lib.eg_last_error().decode())

    def _check(self, result: int):
        if result:
            raise RuntimeError(self.lib.eg_last_error().decode())

    def _rows(self, rows: Sequence[int]):
        if not self.handle:
            raise RuntimeError("component handle is closed")
        if len(rows) > self.max_references:
            raise ValueError("batch exceeds component capacity")
        for row in rows:
            self.layout.address(row)
        return (c.c_int64 * len(rows))(*rows)

    def plan(self, row_ids: Sequence[int]) -> BatchPlan:
        with self.lock:
            source = self._rows(row_ids)
            n = len(source)
            unique, blocks = (c.c_int64 * n)(), (c.c_int64 * n)()
            inverse, first, hot, offsets = [(c.c_int * n)() for _ in range(4)]
            count = c.c_int()
            self._check(
                self.lib.eg_plan_host(
                    self.handle,
                    source,
                    n,
                    unique,
                    inverse,
                    first,
                    hot,
                    blocks,
                    offsets,
                    c.byref(count),
                )
            )
            k = count.value
            return BatchPlan(
                tuple(unique[:k]),
                tuple(inverse),
                tuple(first[:k]),
                tuple(hot[:k]),
                tuple(blocks[:k]),
                tuple(offsets[:k]),
            )

    def dequantize(self, records: Sequence[bytes], inverse: Sequence[int]) -> bytes:
        with self.lock:
            if not self.handle:
                raise RuntimeError("component handle is closed")
            if max(len(records), len(inverse)) > self.max_references:
                raise ValueError("batch exceeds component capacity")
            packed = b"".join(validate_record(r) for r in records)
            source = c.create_string_buffer(packed)
            indices = (c.c_int * len(inverse))(*inverse)
            output = (c.c_uint16 * (len(inverse) * 256))()
            self._check(
                self.lib.eg_dequant_host(
                    self.handle, source, len(records), indices, len(inverse), output
                )
            )
            return bytes(output)

    def dequantize_blocks(
        self, blocks: Sequence[bytes], addresses: Sequence[RowAddress]
    ) -> bytes:
        """Copy complete 1KiB blocks to GPU; extract/dequantize/scatter there.

        Address.block indexes this staging batch, not the original namespace.
        Host wait is only for returning the BF16 test observation.
        """
        with self.lock:
            if not self.handle:
                raise RuntimeError("component handle is closed")
            if max(len(blocks), len(addresses)) > self.max_references:
                raise ValueError("batch exceeds component capacity")
            if any(len(block) != BLOCK_BYTES for block in blocks):
                raise ValueError("expected complete 1KiB blocks")
            source = c.create_string_buffer(b"".join(blocks))
            indices = (c.c_int * len(addresses))(*(a.block for a in addresses))
            offsets = (c.c_int * len(addresses))(*(a.offset for a in addresses))
            output = (c.c_uint16 * (len(addresses) * 256))()
            self._check(
                self.lib.eg_dequant_blocks_host(
                    self.handle,
                    source,
                    len(blocks),
                    indices,
                    offsets,
                    len(addresses),
                    output,
                )
            )
            return bytes(output)

    def snapshot(self, rows: Iterable[int]) -> dict[int, bytes]:
        with self.lock:
            values = tuple(rows)
            source = self._rows(values)
            hits = (c.c_int * len(values))()
            output = c.create_string_buffer(len(values) * RECORD_BYTES)
            self._check(
                self.lib.eg_cache_query_host(
                    self.handle, source, len(values), hits, output
                )
            )
            data = output.raw
            return {
                row: data[i * RECORD_BYTES : (i + 1) * RECORD_BYTES]
                for i, row in enumerate(values)
                if hits[i]
            }

    def commit(self, ordered_rows: Iterable[tuple[int, bytes]]) -> None:
        with self.lock:
            items = [(row, validate_record(data)) for row, data in ordered_rows]
            source = self._rows([row for row, _ in items])
            packed = c.create_string_buffer(b"".join(data for _, data in items))
            self._check(
                self.lib.eg_cache_commit_host(self.handle, source, packed, len(items))
            )

    def close(self):
        with self.lock:
            if self.handle:
                self._check(self.lib.eg_destroy(self.handle))
                self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
