"""Independent scalar Qwen PLE hash/codec oracles; no vLLM import or weights."""

import math
import struct

from .model_spec import describe, positive
from .numeric import bf16_bits, fp8_e4m3

MASK = (1 << 64) - 1


def signed64(n):
    n &= MASK
    return n if n < 1 << 63 else n - (1 << 64)


def splitmix64(n):
    n = (n + 0x9E3779B97F4A7C15) & MASK
    n = ((n ^ (n >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    n = ((n ^ (n >> 27)) * 0x94D049BB133111EB) & MASK
    return (n ^ (n >> 31)) & MASK


def multipliers(config, module=0):
    text = config.get("text_config", config)
    spec = describe(config, module)
    bound = max(1, (((1 << 63) - 1) // positive(text["vocab_size"], "vocab_size")) // 2)
    seed = int(text.get("seed", 1234)) + 10007 * module
    return tuple(
        2 * (splitmix64(seed + 0x9E3779B97F4A7C15 * (i + 1)) % bound) + 1
        for i in range(spec.ngram_size)
    )


def hash_rows(tokens, *, context, sizes, multipliers, eos, heads_per_ngram):
    """One request/chunk; context ordered oldest to newest, EOS resets history."""
    if (
        len(context) != len(multipliers) - 1
        or len(sizes) != len(context) * heads_per_ngram
    ):
        raise ValueError("hash geometry mismatch")
    if any(type(n) is not int or n < 0 for n in (*tokens, *context, eos)):
        raise ValueError("token IDs must be nonnegative integers")
    if any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError("invalid head sizes")
    history, result = list(context), []
    offsets, offset = [], 0
    for size in sizes:
        offsets.append(offset)
        offset += size
    for token in tokens:
        shifted, crossed = [token], False
        for candidate in reversed(history[-len(context) :]):
            candidate = eos if crossed else candidate
            shifted.append(candidate)
            crossed = crossed or candidate == eos
        row = []
        mixed = signed64(token * multipliers[0])
        for order in range(2, len(multipliers) + 1):
            mixed = signed64(
                mixed ^ signed64(shifted[order - 1] * multipliers[order - 1])
            )
            for head in range(heads_per_ngram):
                h = (order - 2) * heads_per_ngram + head
                row.append(mixed % sizes[h] + offsets[h])
        result.append(row)
        history.append(token)
    return result


def decode_global_fp8(payload, scale):
    """Match upstream cast-to-BF16, cast-scale-to-BF16, then multiply semantics."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid scale")
    rounded = struct.unpack("<f", struct.pack("<I", bf16_bits(scale) << 16))[0]
    return b"".join(
        struct.pack("<H", bf16_bits(fp8_e4m3(byte) * rounded)) for byte in payload
    )


class QwenSectorLayout:
    """Independent 512B packed-row codec. Global scale is a separate scalar asset."""

    def __init__(self, rows, row_bytes=160, *, row_start=0):
        if (
            type(rows) is not int
            or rows < 0
            or row_bytes not in (160, 320)
            or type(row_start) is not int
            or row_start < 0
            or row_start + rows >= 2**63
        ):
            raise ValueError("supported Qwen records are 160B FP8 or 320B BF16")
        self.rows, self.row_bytes = rows, row_bytes
        self.per_sector = 512 // row_bytes
        self.row_start, self.row_count = row_start, rows
        self.group_sectors = 1
        self.sector_count = (rows + self.per_sector - 1) // self.per_sector

    def address(self, row):
        if type(row) is not int or not 0 <= row < self.rows:
            raise ValueError("Qwen row out of range")
        block, slot = divmod(row, self.per_sector)
        return block, slot * self.row_bytes

    def pack(self, records):
        if len(records) != self.rows or any(len(r) != self.row_bytes for r in records):
            raise ValueError("record count/width mismatch")
        output = bytearray(((self.rows + self.per_sector - 1) // self.per_sector) * 512)
        for row, record in enumerate(records):
            sector, offset = self.address(row)
            start = sector * 512 + offset
            output[start : start + self.row_bytes] = record
        return bytes(output)

    def plan_reads(self, rows):
        return tuple(sorted({self.address(row)[0] for row in rows}))
