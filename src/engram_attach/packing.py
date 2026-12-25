"""Bit packing shared by the CPU layout builder and the Triton adapter."""
import numpy as np

def group_words(groups, width):
    bits = np.arange(len(groups), dtype=np.uint64) * width
    words = np.zeros((len(groups) * width + 31) // 32 + 1, dtype=np.uint32)
    idx = (bits // 32).astype(np.intp)
    shift = (bits % 32).astype(np.uint32)
    np.bitwise_or.at(words, idx, groups << shift)
    cross = shift + width > 32
    np.bitwise_or.at(words, idx[cross] + 1, groups[cross] >> (32 - shift[cross]))
    return words
