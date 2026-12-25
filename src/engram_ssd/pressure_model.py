import torch

def finite_values(raw):
    # Arbitrary existing SSD bytes need not be valid BF16. Preserve a mantissa and
    # sign, force a small finite exponent. SAME operation after HBM/SSD lookup.
    bits = (raw.contiguous().view(torch.int16).to(torch.int32) & 0x807f) | (121 << 7)
    return bits.to(torch.int16).view(torch.bfloat16)
