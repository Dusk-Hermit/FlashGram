import numpy as np

def top_rows(scores, limit):
    """Same order as lexsort((row_id, -scores))[:limit], with bounded sort."""
    scores = np.asarray(scores)
    if scores.ndim != 1 or not 0 <= limit <= len(scores):
        raise ValueError('invalid top-K geometry')
    if not np.isfinite(scores).all():
        raise ValueError('nonfinite ranking score')
    if not limit:
        return np.empty(0, dtype=np.int64)
    cutoff = np.partition(scores, len(scores)-limit)[len(scores)-limit]
    higher = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)[:limit-len(higher)]
    selected = np.concatenate((higher, tied))
    return selected[np.lexsort((selected, -scores[selected]))]
