"""Canonical row-ID plan ABI shared by CPU and CUDA implementations.

The upstream tokenizer/hash/history producer is deliberately outside this module.
Sorted unique IDs give a deterministic cross-device representation; first_positions
preserve historical batch LRU update order independently of sort order.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .layout import PackedLayout


@dataclass(frozen=True)
class BatchPlan:
    unique_rows: tuple[int, ...]
    inverse: tuple[int, ...]
    first_positions: tuple[int, ...]
    hot_slots: tuple[int, ...]
    blocks: tuple[int, ...]
    offsets: tuple[int, ...]

    @property
    def update_order(self) -> tuple[int, ...]:
        return tuple(
            sorted(range(len(self.unique_rows)), key=self.first_positions.__getitem__)
        )


class Planner(Protocol):
    layout: PackedLayout
    hot_rows: tuple[int, ...]

    def plan(self, row_ids: Sequence[int]) -> BatchPlan: ...


class CpuPlanner:
    def __init__(
        self,
        layout: PackedLayout,
        hot_rows: Sequence[int] = (),
        *,
        max_references: int = 65536,
    ):
        if max_references < 1:
            raise ValueError("max_references must be positive")
        self.layout = layout
        self.hot_rows = tuple(sorted(hot_rows))
        if len(set(self.hot_rows)) != len(self.hot_rows):
            raise ValueError("duplicate hot row")
        for row in self.hot_rows:
            layout.address(row)
        self.hot_slots = {row: slot for slot, row in enumerate(self.hot_rows)}
        self.max_references = max_references

    def plan(self, row_ids: Sequence[int]) -> BatchPlan:
        if len(row_ids) > self.max_references:
            raise ValueError(
                "batch exceeds planner capacity; split at scheduler boundary"
            )
        first = {}
        for i, row in enumerate(row_ids):
            self.layout.address(row)
            first.setdefault(row, i)
        unique = tuple(sorted(first))
        index = {row: i for i, row in enumerate(unique)}
        addresses = [self.layout.address(row) for row in unique]
        return BatchPlan(
            unique,
            tuple(index[row] for row in row_ids),
            tuple(first[row] for row in unique),
            tuple(self.hot_slots.get(row, -1) for row in unique),
            tuple(a.block for a in addresses),
            tuple(a.offset for a in addresses),
        )

    def validate_plan(self, plan):
        """Validate external planner metadata before it can authorize storage IO."""
        n = len(plan.unique_rows)
        if len(plan.inverse) > self.max_references or any(
            len(field) != n
            for field in (
                plan.hot_slots,
                plan.blocks,
                plan.offsets,
                plan.first_positions,
            )
        ):
            raise ValueError("invalid plan dimensions/capacity")
        if tuple(sorted(set(plan.unique_rows))) != tuple(plan.unique_rows):
            raise ValueError("plan rows must be sorted unique")
        first = {}
        for position, index in enumerate(plan.inverse):
            if type(index) is not int or not 0 <= index < n:
                raise ValueError("invalid plan inverse")
            first.setdefault(index, position)
        if len(first) != n:
            raise ValueError("unreferenced unique plan row")
        for i, row in enumerate(plan.unique_rows):
            address = self.layout.address(row)
            if (
                plan.blocks[i],
                plan.offsets[i],
                plan.hot_slots[i],
                plan.first_positions[i],
            ) != (address.block, address.offset, self.hot_slots.get(row, -1), first[i]):
                raise ValueError("plan address/hot/order mismatch")
