"""Exact out-of-core frequency training, one layer and n-gram order at a time."""
import json
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
WORKERS = 36
from pathlib import Path

import numpy as np
from layout import encode, hashes

PAIR = np.dtype([('key','<i8'), ('count','<i8')])
CHUNK = 4_000_000


def merged(runs, work, binary, mode, *, final):
    level = 0
    while len(runs) > (1 if final else 64):
        next_runs = []
        for i in range(0, len(runs), 64):
            part = runs[i:i+64]
            if len(part) == 1:
                next_runs.extend(part)
                continue
            out = work/f'{mode}-{level}-{i}'
            subprocess.run([binary, mode, out, *part], check=True)
            next_runs.append(out)
            for path in part:
                path.unlink()
        runs = next_runs
        level += 1
    return runs


def prompts(files):
    for path in files:
        if not path.stat().st_size:
            continue
        words = np.memmap(path, dtype='<u4', mode='r')
        i = 0
        while i < words.size:
            n = int(words[i])
            if n == 0 or i+1+n > words.size:
                raise ValueError(f'invalid prompt boundary in {path} at {i}')
            yield words[i+1:i+1+n]
            i += n+1


def train_order(work, binary, prompt_files, multipliers, pad, eos, sizes, limit, percent, tokens, chunk):
    from engram_ssd.corpus_preparation import top_rows
    # Independent runs can be sorted concurrently. The subsequent k-way merge
    # still defines a unique global ranking, including all frequency ties.
    def hash_chunks():
        buffer = np.empty(chunk+262144,dtype='i8')
        filled = 0
        for ids in prompts(prompt_files):
            for _, values in hashes(ids,multipliers,pad,eos):
                pass
            buffer[filled:filled+len(values)] = values
            filled += len(values)
            if filled >= chunk:
                yield buffer[:filled]
                buffer = np.empty(chunk+262144,dtype='i8')
                filled = 0
        if filled:
            yield buffer[:filled]

    def count_run(number, values):
        keys,n = np.unique(values,return_counts=True)
        records = np.empty(len(keys),dtype=PAIR)
        records['key'],records['count'] = keys,n
        path = work/f'counts-{number}'
        records.tofile(path)
        return path

    def rank_run(number, records):
        order = np.lexsort((records['key'],-records['count']))
        out = work/f'ranked-{number}'
        records[order].tofile(out)
        return out

    def sort_runs(fn, chunks):
        print('SORT',fn.__name__,'CPU threads',WORKERS,flush=True)
        paths=[]
        pending=deque()
        with ThreadPoolExecutor(WORKERS) as executor:
            for i,values in enumerate(chunks):
                pending.append(executor.submit(fn,i,values))
                if len(pending)>=WORKERS:
                    paths.append(pending.popleft().result())
                if (i+1)%32==0:
                    print('SORT',fn.__name__,i+1,'chunks',flush=True)
            paths.extend(f.result() for f in pending)
        return paths

    counts=sort_runs(count_run,hash_chunks())
    if not counts:
        raise ValueError('empty training corpus')
    path, = merged(counts,work,binary,'countmerge',final=True)
    with path.open('rb') as src:
        def count_chunks():
            while len(a := np.fromfile(src,dtype=PAIR,count=chunk)):
                yield a
        ranked=sort_runs(rank_run,count_chunks())
    path.unlink()
    ranked = merged(ranked, work, binary, 'rankmerge', final=False)
    goal = sum(sizes)*percent//800
    selected = work/'selected'
    result = subprocess.check_output([binary,'select',selected,str(goal),*map(str,sizes),*ranked],text=True)
    unique, groups, conflicts, remaining, observed = map(int,result.split())
    keys = np.fromfile(selected,dtype='i8')
    if len(keys)!=groups or observed!=tokens or unique!=groups+conflicts+remaining:
        raise ValueError('external count or selection conservation failed')
    hist = np.memmap(str(selected)+'.hist',dtype='<u4',mode='r',shape=(sum(sizes),))
    hot_ids = np.empty(0,'i8')
    hot_counts = np.empty(0,'i8')
    offset = 0
    for size in sizes:
        head = hist[offset:offset+size]
        if int(head.sum(dtype='u8'))!=tokens:
            raise ValueError('head counts do not match training exposure')
        ids = top_rows(head, min(limit,size))
        ids = ids[head[ids]>0]
        hot_ids = np.r_[hot_ids,ids+offset]
        hot_counts = np.r_[hot_counts,head[ids].astype('i8')]
        best = np.lexsort((hot_ids,-hot_counts))[:limit]
        hot_ids, hot_counts = hot_ids[best], hot_counts[best]
        offset += size
    stats = dict(candidates=unique, groups=groups, target_groups=goal,
                 conflict_rejections=conflicts, unexamined_after_target=remaining)
    return keys, hot_ids, hot_counts, stats


def train_layer(dest, binary, files, layer, limit, percent, tokens, chunk=CHUNK):
    block, sizes, mult, pad, eos = layer
    groups, ids, scores, stats = [], [], [], []
    offset = 0
    for order in range(len(sizes)//8):
        head_sizes = sizes[order*8:order*8+8]
        checkpoint = dest/f'block-{block}-order-{order+2}.npz'
        if not checkpoint.is_file():
            print('TRAIN block',block,'ngram',order+2,'tokens',tokens,flush=True)
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                keys, hot, n, info = train_order(Path(tmp),binary,files,mult[:order+2],pad,eos,
                                                 head_sizes,limit,percent,tokens,chunk)
                part = Path(tmp)/'done.npz'
                np.savez(part, keys=keys, ids=hot, scores=n, info=json.dumps(info))
                part.replace(checkpoint)
        with np.load(checkpoint) as a:
            groups.append(a['keys'])
            ids.append(a['ids']+offset)
            scores.append(a['scores'])
            stats.append(json.loads(str(a['info'])))
        offset += sum(head_sizes)
    hot_ids, freq = np.concatenate(ids), np.concatenate(scores)
    hot = hot_ids[np.lexsort((hot_ids,-freq))[:limit]]
    index = encode(sizes,groups)
    path = dest/f'block-{block}.npz'
    part = dest/f'block-{block}.tmp.npz'
    np.savez(part, **index, hot=hot)
    part.replace(path)
    group_count = int(index['groups'])
    return dict(path=str(path),sizes=sizes,groups=group_count,fraction=8*group_count/sum(sizes),
                tokens=tokens,bytes=sum(index[k].nbytes for k in ('meta','directory','low','packed')),
                orders=stats,target_reached=all(s['groups']==s['target_groups'] for s in stats))
