"""Deterministic BF16 row generation for injected modules."""
def random_records(first,count,width=80):
    """Counter-based finite BF16; independent of chunk size, no NaN/Inf disk bytes."""
    import numpy as np
    row=np.arange(first,first+count,dtype=np.uint64)[:,None]
    col=np.arange(width,dtype=np.uint64)[None,:]
    x=(row*np.uint64(6364136223846793005)+col*np.uint64(1442695040888963407)+np.uint64(711))
    x^=x>>np.uint64(29); x*=np.uint64(0xbf58476d1ce4e5b9); x^=x>>np.uint64(32)
    # [1/64,1/32), random sign and mantissa, exactly representable BF16.
    return ((x & 127) | ((x>>8 & 1)<<15) | (121<<7)).astype('<u2')
