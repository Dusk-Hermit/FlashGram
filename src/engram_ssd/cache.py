"""Serialized snapshot/commit cache contracts and deterministic reference policies.

No external cache-library code is copied. Set association/minimum score selection
is inspired by HierarchicalKV and HugeCTR (see docs/SOFTWARE_DESIGN.md).
These Python implementations are oracles, not HBM caches or concurrent IO caches.
"""

from collections import OrderedDict
from collections.abc import Iterable
from typing import Protocol

from .layout import validate_record


def bucket_for(row: int, sets: int) -> int:
    # Shared with CUDA. Mix before modulo; contiguous head ranges must not each
    # monopolize a different accidental low-bit pattern.
    x = row & ((1 << 64) - 1)
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & ((1 << 64) - 1)
    x ^= x >> 33
    return x % sets


class CachePolicy(Protocol):
    def snapshot(self, rows: Iterable[int]) -> dict[int, bytes]: ...
    def commit(self, ordered_rows: Iterable[tuple[int, bytes]]) -> None: ...


class ExactLRU:
    """Whole-batch snapshot; commit ALL non-hot unique rows in first-use order."""

    def __init__(self, capacity: int):
        if capacity < 0:
            raise ValueError("negative capacity")
        self.capacity = capacity
        self.records: OrderedDict[int, bytes] = OrderedDict()

    def snapshot(self, rows: Iterable[int]) -> dict[int, bytes]:
        return {row: self.records[row] for row in rows if row in self.records}

    def commit(self, ordered_rows: Iterable[tuple[int, bytes]]) -> None:
        items = [(row, validate_record(data)) for row, data in ordered_rows]
        if not self.capacity:
            return
        for row, data in items:
            self.records[row] = data
            self.records.move_to_end(row)
            while len(self.records) > self.capacity:
                self.records.popitem(last=False)


class SetAssociativeLRU:
    """Bucket-local LRU, approximate globally; logical scores, not wall-clock.

    Empty/min-score ties pick the lowest way. Commit order is deterministic.
    Full cache row capacity is exactly sets*ways; no claim of global LRU equality.
    """

    def __init__(self, sets: int, ways: int = 32):
        if sets < 1 or ways < 1:
            raise ValueError("sets and ways must be positive")
        self.sets, self.ways = sets, ways
        self.slots: list[list[tuple[int, bytes, int] | None]] = [
            [None] * ways for _ in range(sets)
        ]
        self.clock = 0

    def snapshot(self, rows: Iterable[int]) -> dict[int, bytes]:
        result = {}
        for row in rows:
            for slot in self.slots[bucket_for(row, self.sets)]:
                if slot is not None and slot[0] == row:
                    result[row] = slot[1]
                    break
        return result

    def commit(self, ordered_rows: Iterable[tuple[int, bytes]]) -> None:
        items = [(row, validate_record(data)) for row, data in ordered_rows]
        for row, data in items:
            self.clock += 1
            slots = self.slots[bucket_for(row, self.sets)]
            match = next(
                (i for i, s in enumerate(slots) if s is not None and s[0] == row), None
            )
            if match is None:
                match = min(
                    range(self.ways),
                    key=lambda i: (-1 if slots[i] is None else slots[i][2], i),
                )
            slots[match] = (row, data, self.clock)
