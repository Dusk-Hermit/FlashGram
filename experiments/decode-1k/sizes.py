"""Graph candidates. The scheduler, not the size estimate, decides whether B fits."""
H=1024
CAP=H+2
BUDGET=4096
N=3
LIMITS={'small':4096,'flash':1024}

def grid(family):
    limit=LIMITS[family]
    return sorted({2**i for i in range(limit.bit_length())} |
                  set(range(limit//4,limit+1,limit//16)))

def estimated_edges(family,blocks,groups):
    # After profiling, capture extra exact shapes for likely boundary sizes.
    # Full attention must store position H; an APC state group may use
    # one, two or three blocks. Never use these guesses for admission.
    full=states=ring=0
    for g in groups:
        if g.manager_cls.__name__=='FullAttentionManager':
            full+=H//g.block_size + 1
        elif g.manager_cls.__name__=='MambaManager':states+=1
        elif g.manager_cls.__name__=='CircularBufferManager':ring+=1
        else:return []
    if not full:return []
    return sorted({(blocks-1)//(full+ring+m*states) for m in (1,2,3)
                   if 1<=(blocks-1)//(full+ring+m*states)<=LIMITS[family]})

def scan(limit,graph_sizes,trial,guess):
    """Find adjacent fit/no-fit batches. Failed runs must raise on non-KV errors."""
    tested={}
    def run(b):
        if b not in tested:
            tested[b]=trial(b,b in graph_sizes)
        return tested[b]
    lo,hi=0,limit+1
    for b in sorted(set(graph_sizes)):
        if b>limit:break
        if not run(b):
            hi=b
            break
        lo=b
        if b>=128 and b<limit and guess()==b:
            if not run(b+1):
                hi=b+1
                break
            lo=b+1
    while hi-lo>1:
        b=(lo+hi)//2
        if run(b):lo=b
        else:hi=b
    if not lo:raise RuntimeError('no batch fits, including B1')
    return dict(largest_verified=lo,first_not_fit=hi if hi<=limit else None,
                bounded_by='kv' if hi<=limit else 'configured_max_num_seqs',
                exact_graph_at_limit=lo in graph_sizes)
