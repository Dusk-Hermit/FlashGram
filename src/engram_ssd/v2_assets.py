"""V2 namespace metadata, read-only inspection and validation."""


import argparse
import fcntl
import hashlib
import itertools
import json
import os
import random
import re
import stat
import struct
import uuid
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

from .assets import (
    SafeTensorBytes,
    checkpoint_mapping,
    contained,
    deepseek_tensor_keys,
    first_head_sizes,
    read_json,
)
from .layout import validate_record
from .sector_layout import SectorPackedLayout

HEADER_BYTES = 1024 * 1024
MAGIC = b"ENGRAMV2"
BLKSSZGET = 0x1268
BLKGETSIZE64 = 0x80081272


@dataclass(frozen=True)
class DiskIdentity:
    path: str
    serial: str
    size_bytes: int
    lba_bytes: int
    major: int
    minor: int

    @property
    def acknowledgement(self):
        return f"ERASE:{self.path}:{self.serial}:{self.size_bytes}"


def probe_raw(path):
    path = Path(path).resolve(strict=True)
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISBLK(info.st_mode):
            raise ValueError("raw deployment requires a block device, never a file")
        major, minor = os.major(info.st_rdev), os.minor(info.st_rdev)
        sysfs = Path(f"/sys/dev/block/{major}:{minor}").resolve(strict=True)
        if (sysfs / "partition").exists():
            raise ValueError("select a whole exclusive namespace, not a partition")
        related = [sysfs, *[p for p in sysfs.iterdir() if (p / "partition").exists()]]
        numbers = {p.joinpath("dev").read_text().strip() for p in related}
        for p in related:
            if any((p / "holders").iterdir()):
                raise ValueError(
                    "raw namespace/partition has holders (RAID/LVM/device mapper)"
                )
        mounts = Path("/proc/self/mountinfo").read_text().splitlines()
        if any(line.split()[2] in numbers for line in mounts):
            raise ValueError("raw namespace or a partition is mounted")
        for line in Path("/proc/swaps").read_text().splitlines()[1:]:
            swap = Path(line.split()[0])
            try:
                swap_info = swap.stat()
            except OSError as error:
                raise ValueError("cannot audit active swap") from error
            if (
                stat.S_ISBLK(swap_info.st_mode)
                and f"{os.major(swap_info.st_rdev)}:{os.minor(swap_info.st_rdev)}"
                in numbers
            ):
                raise ValueError("raw target contains active swap")
        size = struct.unpack("<Q", fcntl.ioctl(fd, BLKGETSIZE64, bytes(8)))[0]
        lba = struct.unpack("<I", fcntl.ioctl(fd, BLKSSZGET, bytes(4)))[0]
        serial = (sysfs / "device/serial").read_text().strip()
        if lba != 512 or not serial or size % 512:
            raise ValueError("V2 requires identifiable 512B logical sectors")
        return DiskIdentity(str(path), serial, size, lba, major, minor)
    finally:
        os.close(fd)


def plan_layout(
    head_sizes,
    *,
    disks=1,
    group_sectors=2,
    placement=None,
    checkpoint_id="synthetic",
    tokenizer_id="synthetic",
    hash_id="synthetic",
    disk_windows=(),
):
    sizes = tuple(head_sizes)
    if (
        not sizes
        or any(type(n) is not int or n < 1 for n in sizes)
        or type(disks) is not int
        or not 1 <= disks <= 16
        or not all(
            isinstance(s, str) and s for s in (checkpoint_id, tokenizer_id, hash_id)
        )
    ):
        raise ValueError("invalid V2 deployment identity/table configuration")
    # Contiguous, balanced table groups by default (24 heads / two disks = 12+12).
    placement = (
        tuple(placement)
        if placement is not None
        else tuple(min(disks - 1, i * disks // len(sizes)) for i in range(len(sizes)))
    )
    if len(placement) != len(sizes) or any(
        type(d) is not int or not 0 <= d < disks for d in placement
    ):
        raise ValueError("invalid table-to-disk placement")
    windows = tuple(tuple(w) for w in disk_windows)
    if windows and (
        len(windows) != disks
        or any(
            len(w) != 2
            or any(type(n) is not int for n in w)
            or w[0] < 0
            or w[0] % 8
            or w[1] < HEADER_BYTES // 512
            or w[0] + w[1] > (2**63 - 1) // 512
            for w in windows
        )
    ):
        raise ValueError("invalid 4KiB-aligned LBA windows")
    starts = [w[0] for w in windows] if windows else [0] * disks
    cursors = [first + HEADER_BYTES // 512 for first in starts]
    tables = []
    row = 0
    for table_id, (count, disk) in enumerate(zip(sizes, placement)):
        layout = SectorPackedLayout(count, row, group_sectors)
        base = (cursors[disk] + 7) // 8 * 8
        tables.append(
            {
                "id": table_id,
                "row_start": row,
                "row_count": count,
                "group_sectors": group_sectors,
                "format": layout.format,
                "disk": disk,
                "base_lba": base,
                "sector_count": layout.sector_count,
            }
        )
        cursors[disk] = base + layout.sector_count
        row += count
    if windows and any(
        (n + 7) // 8 * 8 > first + count for n, (first, count) in zip(cursors, windows)
    ):
        raise ValueError("tables exceed authorized LBA window")
    return {
        "schema_version": 2,
        "layer_id": 1,
        "deployment_id": str(uuid.uuid4()),
        "checkpoint_id": checkpoint_id,
        "tokenizer_id": tokenizer_id,
        "hash_id": hash_id,
        "head_sizes": list(sizes),
        "tables": tables,
        "disk_bytes": [(n + 7) // 8 * 4096 for n in cursors],
        "state": "planned",
        **({"disk_windows": [list(w) for w in windows]} if windows else {}),
    }


def validate_plan(plan):
    if (
        not isinstance(plan, dict)
        or plan.get("schema_version") != 2
        or plan.get("layer_id") != 1
        or plan.get("state") not in ("planned", "complete")
    ):
        raise ValueError("invalid V2 deployment manifest")
    # Recompute placement and all arithmetic; serialized offsets never authorize
    # arbitrary writes. Deployment UUID is identity, not part of the layout.
    tables = plan["tables"]
    sizes = plan["head_sizes"]
    if not tables:
        raise ValueError("empty V2 directory")
    expected = plan_layout(
        sizes,
        disks=len(plan["disk_bytes"]),
        group_sectors=tables[0]["group_sectors"],
        placement=[t["disk"] for t in tables],
        disk_windows=plan.get("disk_windows", ()),
        **{k: plan[k] for k in ("checkpoint_id", "tokenizer_id", "hash_id")},
    )
    if expected["disk_bytes"] != plan["disk_bytes"] or len(tables) != len(
        expected["tables"]
    ):
        raise ValueError("V2 directory capacity mismatch")
    for actual, want in zip(tables, expected["tables"]):
        if any(actual.get(k) != v for k, v in want.items()):
            raise ValueError("V2 directory offset/codec/row mismatch")
        if plan["state"] == "complete" and any(
            not re.fullmatch("[0-9a-f]{64}", actual.get(k, ""))
            for k in ("sha256", "payload_sha256", "scale_sha256")
        ):
            raise ValueError("V2 complete table missing checksum")
    uuid.UUID(plan["deployment_id"])
    return plan


def header_bytes(manifest):
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    if len(raw) > HEADER_BYTES - 16:
        raise ValueError("V2 metadata exceeds reserved header")
    return (struct.pack("<8sII", MAGIC, len(raw), zlib.crc32(raw)) + raw).ljust(
        HEADER_BYTES, b"\0"
    )


def read_header(path, first_lba=0):
    if (
        type(first_lba) is not int
        or first_lba < 0
        or first_lba > (2**63 - HEADER_BYTES) // 512
    ):
        raise ValueError("invalid header LBA")
    fd = os.open(Path(path).resolve(), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        prefix = os.pread(fd, 16, first_lba * 512)
        if len(prefix) != 16:
            raise ValueError("truncated V2 header")
        magic, size, crc = struct.unpack("<8sII", prefix)
        if magic != MAGIC or not 0 < size <= HEADER_BYTES - 16:
            raise ValueError("unknown V2 metadata header")
        raw = os.pread(fd, size, first_lba * 512 + 16)
        if len(raw) != size or zlib.crc32(raw) != crc:
            raise ValueError("V2 metadata checksum mismatch")
        plan = json.loads(raw)
        validate_plan(plan)
        if plan["state"] != "complete":
            raise ValueError("V2 deployment is incomplete")
        return plan
    finally:
        os.close(fd)
