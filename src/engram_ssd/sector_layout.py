"""V2 disk codec and CPU read-set oracle, NOT a production host planner.

Each unit has B sectors, 2B-1 payloads and a central sector containing all scales.
Keep the V1 interleaved ABI untouched. GPU kernels will be checked against this
independent, bounded reference before the new format enters deployment.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .layout import validate_record

FORMAT = "engram-fp8e4m3-ue8m0-3payload-3scale-1k-v2"
SECTOR_BYTES = 512
GROUP_BYTES = 1024
ROWS_PER_GROUP = 3
MAX_GROUP_SECTORS = 16  # (2B-1)*8 scale bytes must fit beside the 256B payload.
CENTER_FORMAT = "engram-fp8e4m3-ue8m0-center-scale-v2"


@dataclass(frozen=True)
class SectorRowAddress:
    group: int
    slot: int
    payload_sector: int
    payload_offset: int
    scale_sector: int
    scale_offset: int

    @property
    def sectors(self) -> tuple[int, ...]:
        return tuple(
            range(
                min(self.payload_sector, self.scale_sector),
                max(self.payload_sector, self.scale_sector) + 1,
            )
        )


@dataclass(frozen=True)
class SectorRead:
    """Table-relative LBA and positive count, never the zero-based wire NLB."""

    sector: int
    sector_count: int

    def __post_init__(self):
        if (
            type(self.sector) is not int
            or type(self.sector_count) is not int
            or self.sector < 0
            or not 1 <= self.sector_count <= MAX_GROUP_SECTORS
            or self.sector + self.sector_count > 2**64
        ):
            raise ValueError("invalid V2 table-relative read")

    @property
    def byte_count(self) -> int:
        return self.sector_count * SECTOR_BYTES

    @property
    def nvme_nlb(self) -> int:
        return self.sector_count - 1


@dataclass(frozen=True)
class SectorPackedLayout:
    row_count: int
    row_start: int = 0
    group_sectors: int = 2

    def __post_init__(self):
        if (
            type(self.group_sectors) is not int
            or not 2 <= self.group_sectors <= MAX_GROUP_SECTORS
        ):
            raise ValueError("V2 unit must contain 2..16 sectors")
        if (
            type(self.row_count) is not int
            or type(self.row_start) is not int
            or self.row_count < 0
            or not 0 <= self.row_start < 2**63
            or self.row_start + self.row_count >= 2**63
            or self.disk_bytes > 2**63 - 1
        ):
            raise ValueError("invalid V2 table bounds")

    @property
    def rows_per_group(self) -> int:
        return 2 * self.group_sectors - 1

    @property
    def center_sector(self) -> int:
        # Right-middle for even B: B=2 preserves the original byte layout.
        return self.group_sectors // 2

    @property
    def group_bytes(self) -> int:
        return self.group_sectors * SECTOR_BYTES

    @property
    def format(self) -> str:
        return FORMAT if self.group_sectors == 2 else CENTER_FORMAT

    @property
    def group_count(self) -> int:
        return (self.row_count + self.rows_per_group - 1) // self.rows_per_group

    @property
    def sector_count(self) -> int:
        return self.group_count * self.group_sectors

    @property
    def disk_bytes(self) -> int:
        return self.group_count * self.group_bytes

    def address(self, row: int) -> SectorRowAddress:
        if (
            type(row) is not int
            or not self.row_start <= row < self.row_start + self.row_count
        ):
            raise ValueError("row outside V2 table")
        group, slot = divmod(row - self.row_start, self.rows_per_group)
        center_slot = self.center_sector * 2
        if slot < center_slot:
            payload_sector, offset = divmod(slot, 2)
        elif slot == center_slot:
            payload_sector, offset = self.center_sector, 0
        else:
            sector, offset = divmod(slot - center_slot - 1, 2)
            payload_sector = self.center_sector + 1 + sector
        return SectorRowAddress(
            group,
            slot,
            group * self.group_sectors + payload_sector,
            offset * 256,
            group * self.group_sectors + self.center_sector,
            256 + slot * 8,
        )

    def pack_group(self, group: int, records: Sequence[bytes]) -> bytes:
        if type(group) is not int or not 0 <= group < self.group_count:
            raise ValueError("group outside V2 table")
        expected = min(
            self.rows_per_group, self.row_count - group * self.rows_per_group
        )
        if len(records) != expected:
            raise ValueError("V2 group row count differs from table tail")
        checked = [validate_record(record) for record in records]
        result = bytearray(self.group_bytes)
        for slot, record in enumerate(checked):
            address = self.address(self.row_start + group * self.rows_per_group + slot)
            payload = (
                address.payload_sector % self.group_sectors
            ) * 512 + address.payload_offset
            scale = self.center_sector * 512 + address.scale_offset
            result[payload : payload + 256] = record[:256]
            result[scale : scale + 8] = record[256:]
        return bytes(result)

    def extract(self, row: int, sectors: Mapping[int, bytes]) -> bytes:
        address = self.address(row)
        for sector in address.sectors:
            if sector not in sectors:
                raise ValueError("missing V2 payload/scale sector")
            if (
                not isinstance(sectors[sector], bytes)
                or len(sectors[sector]) != SECTOR_BYTES
            ):
                raise ValueError("V2 sector must be exactly 512 immutable bytes")
        payload = sectors[address.payload_sector]
        scales = sectors[address.scale_sector]
        return (
            payload[address.payload_offset : address.payload_offset + 256]
            + scales[address.scale_offset : address.scale_offset + 8]
        )

    def plan_reads(self, miss_rows: Sequence[int]) -> tuple[SectorRead, ...]:
        """Oracle only: callers supply already-classified misses, not all rows.

        All row intervals share the center, so their union is one exact interval.
        A single row reads at most floor(B/2)+1 sectors; multiple rows can read B.
        Does not merge adjacent groups, touch caches or authorize raw devices.
        """
        intervals = {}
        for row in miss_rows:
            address = self.address(row)
            lo, hi = address.sectors[0], address.sectors[-1]
            old_lo, old_hi = intervals.get(address.group, (lo, hi))
            intervals[address.group] = (min(lo, old_lo), max(hi, old_hi))
        return tuple(
            SectorRead(lo, hi - lo + 1) for _, (lo, hi) in sorted(intervals.items())
        )
