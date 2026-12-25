"""Streaming, exclusive-create synthetic/export image support; never writes raw disks."""

import hashlib
import json
import os
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from .layout import BLOCK_BYTES, FORMAT, PackedLayout, validate_record


@dataclass(frozen=True)
class Manifest:
    row_count: int
    checkpoint_id: str
    tokenizer_id: str
    hash_id: str
    row_start: int = 0
    layer_id: int = 1
    format: str = FORMAT
    data_sha256: str = ""

    def __post_init__(self):
        if (
            self.format != FORMAT
            or type(self.layer_id) is not int
            or self.layer_id != 1
        ):
            raise ValueError("V1 only supports the first Engram and packed-1k format")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (self.checkpoint_id, self.tokenizer_id, self.hash_id)
        ):
            raise ValueError("checkpoint/tokenizer/hash identities are required")
        PackedLayout(self.row_count, self.row_start)
        if not isinstance(self.data_sha256, str) or (
            self.data_sha256 and not re.fullmatch("[0-9a-f]{64}", self.data_sha256)
        ):
            raise ValueError("invalid data checksum")

    @property
    def layout(self) -> PackedLayout:
        return PackedLayout(self.row_count, self.row_start)


def create_table(
    directory: Path, rows: Iterable[bytes], manifest: Manifest
) -> Manifest:
    """Create a NEW directory; an interrupted export has no valid manifest.

    Stream at most one packed block at a time. Refuse to overwrite existing data.
    This is a record exporter, not yet a safetensors checkpoint loader.
    """
    directory = Path(directory)
    directory.mkdir(parents=False, exist_ok=False)
    digest = hashlib.sha256()
    count = 0
    block = bytearray()
    with (directory / "table.bin").open("xb") as output:
        for record in rows:
            if count >= manifest.row_count:
                raise ValueError("more records than manifest row_count")
            block.extend(validate_record(record))
            count += 1
            if count % 3 == 0:
                packed = bytes(block).ljust(BLOCK_BYTES, b"\0")
                output.write(packed)
                digest.update(packed)
                block.clear()
        if count != manifest.row_count:
            raise ValueError("fewer records than manifest row_count")
        if block:
            packed = bytes(block).ljust(BLOCK_BYTES, b"\0")
            output.write(packed)
            digest.update(packed)
        output.flush()
        os.fsync(output.fileno())
    result = Manifest(**{**asdict(manifest), "data_sha256": digest.hexdigest()})
    with (directory / "manifest.json").open("x") as output:
        json.dump(asdict(result), output, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    return result


def load_manifest(directory: Path, *, verify_checksum: bool = False) -> Manifest:
    directory = Path(directory)
    manifest = Manifest(**json.loads((directory / "manifest.json").read_text()))
    path = directory / "table.bin"
    if path.stat().st_size != manifest.layout.disk_bytes:
        raise ValueError("table file size does not match manifest")
    if len(manifest.data_sha256) != 64:
        raise ValueError("missing data checksum")
    if verify_checksum:
        with path.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != manifest.data_sha256:
            raise ValueError("table checksum mismatch")
    return manifest
