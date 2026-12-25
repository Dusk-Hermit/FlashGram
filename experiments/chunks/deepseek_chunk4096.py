"""Measure chunked-prefill cost on the project's TP8 DeepSeek HBM runtime."""
import argparse
import hashlib
import json
import random
import math
import sys
import time
from pathlib import Path


def summarize_ranks(records, budget):
    if sorted(r['rank'] for r in records) != list(range(8)):
        raise ValueError('missing TP ranks')
    if len({r['request'] for r in records}) != 1 or not records[0]['request']:
        raise ValueError('profile ranks did not see the same probe request')
    summaries = []
    reference = None
    for record in records:
        steps = record['steps']
        cursor = 0
        for pos, n, active, ms in steps:
            if pos != cursor or active != 1 or not 0 < n <= budget or not math.isfinite(ms) or ms <= 0:
                raise ValueError(f"rank {record['rank']} invalid chunk {pos,n,active,ms}, expected offset {cursor}")
            cursor += n
        sizes = [row[1] for row in steps]
        if cursor != 4096 or (reference is not None and sizes != reference):
            raise ValueError(f"rank {record['rank']} chunk sizes {sizes}, expected 4096 tokens")
        reference = sizes
        summaries.append(dict(rank=record['rank'],blocks=len(steps),chunk_sizes=sizes,
                              forward_ms=sum(row[3] for row in steps)))
    return summaries
