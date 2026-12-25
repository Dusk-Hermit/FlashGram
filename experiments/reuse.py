"""Input rows are 24 global IDs per token. Segment flags are 0 for prefill
and 1 for decode. Each row's rank mask has bit 0 for top 100k and bit 2
for top 1M. Update history only after both phases of a turn.
"""
import numpy as np

def measure(rows, seg, ranks):
    assert seg[0] == 0 and np.all((seg == 0) | (seg == 1))
    starts = np.r_[0, np.flatnonzero((seg[1:] == 0) & (seg[:-1] == 1)) + 1, len(seg)]
    # Hash continuously across token/phase/turn boundaries. Compact the ID space
    # per session only. Retain every occurrence of each row in the inverse map.
    rows = np.asarray(rows).reshape(-1)
    unique, inv = np.unique(rows, return_inverse=True)
    idx = inv.reshape(len(seg), 24)
    tier = ranks[unique]
    last = np.full((2, len(unique)), -2, 'i4')
    count = np.zeros((3, 3, 3), 'i8')
    for turn, (lo, hi) in enumerate(zip(starts, starts[1:])):
        mid = lo + np.count_nonzero(seg[lo:hi] == 0)
        pre, dec = idx[lo:mid].reshape(-1), idx[mid:hi].reshape(-1)
        for mode, ids in enumerate((pre, pre, dec)):
            prior = last[int(mode != 0), ids]
            bits = tier[ids]
            seen = prior >= 0
            recent = prior == turn - 1
            count[mode, 0] += (ids.size, np.count_nonzero(seen), np.count_nonzero(recent))
            for col, bit in [(1,1), (2,4)]:
                outside = (bits & bit) == 0
                count[mode, col] += (np.count_nonzero(outside), np.count_nonzero(outside & seen),
                               np.count_nonzero(outside & recent))
        last[0, pre] = turn
        last[1, idx[lo:hi]] = turn
    return count, len(starts)-1
