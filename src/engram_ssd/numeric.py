"""Independent scalar oracle for current upstream byte decode -> BF16 semantics."""

import math
import struct

from .layout import validate_record


def fp8_e4m3(byte: int) -> float:
    sign = -1.0 if byte & 128 else 1.0
    exponent, mantissa = (byte >> 3) & 15, byte & 7
    if exponent == 15 and mantissa == 7:
        return math.nan
    if exponent == 0:
        return sign * math.ldexp(mantissa, -9)
    return sign * math.ldexp(1 + mantissa / 8, exponent - 7)


def bf16_bits(value: float) -> int:
    if math.isnan(value):
        return 0x7FC0  # canonical NaN; comparison tests allow NaN payload variation
    try:
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:
        bits = 0xFF800000 if value < 0 else 0x7F800000
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def dequantize_bf16(record: bytes) -> bytes:
    validate_record(record)
    result = bytearray()
    for i, value in enumerate(record[:256]):
        # Matches upstream (uint32(scale) << 23).bitcast<float>, including 0/255.
        scale = struct.unpack("<f", struct.pack("<I", record[256 + i // 32] << 23))[0]
        result.extend(struct.pack("<H", bf16_bits(fp8_e4m3(value) * scale)))
    return bytes(result)


def equal_bf16_bytes(actual, expected):
    """Exact finite bits; distinct NaN payloads compare equal."""
    if len(actual) != len(expected) or len(actual) % 2:
        return False
    for (a,), (b,) in zip(
        struct.iter_unpack("<H", actual), struct.iter_unpack("<H", expected)
    ):
        if a != b and not (
            (a & 0x7F80) == 0x7F80 and a & 0x7F and (b & 0x7F80) == 0x7F80 and b & 0x7F
        ):
            return False
    return True
