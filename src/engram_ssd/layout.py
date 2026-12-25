"""V1 disk ABI: three interleaved FP8+scale records per 1024-byte block."""

from dataclasses import dataclass

PAYLOAD_BYTES = 256
SCALE_BYTES = 8
RECORD_BYTES = PAYLOAD_BYTES + SCALE_BYTES
BLOCK_BYTES = 1024
ROWS_PER_BLOCK = 3
FORMAT = "engram-fp8e4m3-ue8m0-3x264-1k-v1"


@dataclass(frozen=True)
class RowAddress:
    block: int
    offset: int


@dataclass(frozen=True)
class PackedLayout:
    row_count: int
    row_start: int = 0

    def __post_init__(self):
        if type(self.row_count) is not int or type(self.row_start) is not int:
            raise ValueError("table row bounds must be integers")
        if not 0 <= self.row_start < 2**63:
            raise ValueError("invalid row_start")
        if self.row_count < 0 or self.row_start + self.row_count >= 2**63:
            raise ValueError("invalid row_count")

    @property
    def block_count(self) -> int:
        return (self.row_count + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK

    @property
    def disk_bytes(self) -> int:
        return self.block_count * BLOCK_BYTES

    def address(self, row: int) -> RowAddress:
        if type(row) is not int:
            raise ValueError("row ID must be an integer")
        if not self.row_start <= row < self.row_start + self.row_count:
            raise ValueError(f"row {row} is outside this table/shard")
        block, slot = divmod(row - self.row_start, ROWS_PER_BLOCK)
        return RowAddress(block, slot * RECORD_BYTES)

    def extract(self, block: bytes, address: RowAddress) -> bytes:
        if len(block) != BLOCK_BYTES or address.offset not in (0, 264, 528):
            raise ValueError("invalid block or row offset")
        return block[address.offset : address.offset + RECORD_BYTES]


def validate_record(record: bytes) -> bytes:
    if not isinstance(record, bytes) or len(record) != RECORD_BYTES:
        raise ValueError(
            "record must be immutable bytes: 256 FP8 bytes + 8 scale bytes"
        )
    return record
