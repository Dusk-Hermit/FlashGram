"""On-disk experiment contract. Block numbers in JSON start at one."""

import json
import math
import os
import hashlib
from dataclasses import dataclass, fields
from functools import cached_property
from pathlib import Path


@dataclass(frozen=True)
class Module:
    block: int
    n: int = 3
    heads: int = 8
    rows_per_head: int = 4099
    dim: int = 80
    storage: str = "hbm"
    fixed_rows_per_head: int = 0
    hash_namespace: int | None = None
    compact_groups_file: str | None = None
    fixed_ids_file: str | None = None
    dynamic_sets_per_rank: int = 0
    prefetch: str = "overlap"
    prefill: str = "read_write"
    decode: str = "read_only"

    developer_saving: int | None = None
    developer_basis: str = "unique"
    read_order: str = "shuffled"

    def __post_init__(self):
        for f in fields(self):
            if (
                f.name
                not in (
                    "storage",
                    "read_order",
                    "prefill",
                    "decode",
                    "prefetch",
                    "fixed_ids_file", "compact_groups_file",
                    "developer_saving", "hash_namespace",
                    "developer_basis",
                )
                and type(getattr(self, f.name)) is not int
            ):
                raise ValueError(f"{f.name} must be an integer")
        if not (
            1 <= self.block
            and 2 <= self.n <= 8
            and 1 <= self.heads <= 256
            and 2 <= self.rows_per_head <= 2**31
            and self.dim in (80, 160)
        ):
            raise ValueError("invalid block or table geometry")
        if (
            self.storage not in ("hbm", "relay", "native", "gds")
            or not 0 <= self.fixed_rows_per_head <= self.rows_per_head
            or self.dynamic_sets_per_rank < 0
        ):
            raise ValueError("invalid placement or cache capacity")
        if self.hash_namespace is not None and (type(self.hash_namespace) is not int or not 0 <= self.hash_namespace < 2**31):
            raise ValueError("invalid hash namespace")
        if self.compact_groups_file is not None and (
            self.heads != 8 or self.developer_saving is not None or
            not isinstance(self.compact_groups_file, str) or not Path(self.compact_groups_file).is_absolute()
        ):
            raise ValueError("compact groups require eight heads, normal IO and an absolute artifact path")
        if self.fixed_ids_file is not None and (
            not isinstance(self.fixed_ids_file, str)
            or not Path(self.fixed_ids_file).is_absolute()
            or self.fixed_rows_per_head
        ):
            raise ValueError("use an absolute fixed_ids_file or fixed_rows_per_head")
        if self.storage == "hbm" and (
            self.fixed_rows_per_head
            or self.dynamic_sets_per_rank
            or self.fixed_ids_file
        ):
            raise ValueError("HBM already contains the whole table")
        if self.developer_basis not in ("unique", "logical", "after_unique"):
            raise ValueError("unknown developer selection basis")
        if self.developer_saving is not None and (
            type(self.developer_saving) is not int
            or not 0 <= self.developer_saving <= 100
            or self.storage == "hbm"
            or self.fixed_rows_per_head
            or self.fixed_ids_file
            or self.dynamic_sets_per_rank
        ):
            raise ValueError(
                "developer mode requires an SSD, zero caches and integer saving 0..100"
            )
        if self.read_order not in ("shuffled", "sorted"):
            raise ValueError("unknown SSD read order")
        if self.prefetch not in ("overlap", "on_demand"):
            raise ValueError("unknown prefetch schedule")
        if {self.prefill, self.decode} - {"bypass", "read_only", "read_write"}:
            raise ValueError("invalid cache policy")

    @cached_property
    def sizes(self):
        # Independent, disjoint prime-sized hash tables in order-major order.
        out = []
        i = self.rows_per_head
        while len(out) < (self.n - 1) * self.heads:
            if all(i % j for j in range(2, math.isqrt(i) + 1)):
                out.append(i)
            i += 1
        return tuple(out)

    def compact_layout(self, seed):
        from .compact import CompactLayout
        return CompactLayout(self, seed)

    def file(self, root, seed):
        suffix = ""
        if self.compact_groups_file:
            with Path(self.compact_groups_file).open("rb") as stream:
                suffix = "-compact-2k-" + hashlib.file_digest(stream, "sha256").hexdigest()
        return (
            Path(root)
            / f"b{self.block}-n{self.n}-h{self.heads}-r{self.rows_per_head}-d{self.dim}-s{seed}{suffix}-v1.bin"
        )


def load_config(path):
    d = json.loads(Path(path).read_text())
    if (
        set(d) != {"seed", "directory", "modules"}
        or type(d["seed"]) is not int
        or not 0 <= d["seed"] < 2**31
    ):
        raise ValueError("expected seed, directory, modules")
    if not Path(d["directory"]).is_absolute():
        raise ValueError("directory must be absolute")
    modules = [Module(**v) for v in d["modules"]]
    if os.environ.get("ENGRAM_ATTACH_REQUIRE_NORMAL") == "1" and any(
        module.developer_saving is not None for module in modules
    ):
        raise ValueError("measurement requires genuine cache misses on every block")
    if len({v.block for v in modules}) != len(modules):
        raise ValueError("duplicate block")
    return d["seed"], Path(d["directory"]), sorted(modules, key=lambda s: s.block)
