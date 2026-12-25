"""Order-major row IDs shared by the model adapter and the isolated IO benchmark."""

import torch

from engram_ssd.qwen_reference import splitmix64


def multipliers(seed, spec):
    namespace = spec.block if spec.hash_namespace is None else spec.hash_namespace
    return [
        1 + 2 * (splitmix64(seed + namespace * 10007 + i) % (2**39))
        for i in range(spec.n)
    ]


def lookup_rows(windows, mult, orders, sizes, offsets):
    rolling = windows[0] * mult[0]
    hashes = {}
    for i in range(1, len(mult)):
        rolling = rolling ^ (windows[i] * mult[i])
        hashes[i + 1] = rolling
    keys = torch.stack([hashes[order] for order in orders], dim=1)
    return keys.remainder(sizes) + offsets
