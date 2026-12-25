"""Plan one read-only, 2 KiB aligned extent per native module, before driver handoff."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from layout import locate


def ranges(first_lba, capacity_lbas, geometry, width, front):
    first=(first_lba+7)//8*8
    blocks={}
    for key,item in geometry.items():
        rows=sum(item['sizes'])
        groups=item['groups'] if front else 0
        units=groups+(rows-groups*8+2048//width-1)//(2048//width)
        span=(4*units+7)//8*8
        end=first+span
        if end>capacity_lbas:
            raise ValueError(f'block {key} exceeds NSID 1: end {end}, capacity {capacity_lbas}')
        blocks[key]=dict(first=first,count=4*units,read_span=span,width=width,rows=rows,groups=groups)
        first=end
    return blocks

def file_plan(path,family,base,geometry,width,front,work,hot_limit):
    """Read a regular file to build CPU oracle samples and per-module cache plans."""
    import stat
    ns=Path(path).resolve(strict=True)
    size=ns.stat().st_size
    if not stat.S_ISREG(ns.stat().st_mode) or size%512 or base<0:
        raise ValueError('require a sector-aligned regular file')
    work.mkdir(parents=True,exist_ok=True)
    blocks=ranges(base,size//512,geometry,width,front)
    first=min(b['first'] for b in blocks.values())
    last=max(b['first']+b['read_span'] for b in blocks.values())
    info=dict(family=family,front=front,path=str(ns),size_bytes=size,first_lba=first,lba_count=last-first,
              raw_device_writes=False,source_kind='regular-file')
    fd=os.open(ns,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
    try:
        for key,b in blocks.items():
            g=geometry[key]
            with np.load(g['path']) as arc:
                index={k:arc[k] for k in ('sizes','groups','meta','directory','low','packed')} if front else None
                ids=np.sort(arc['hot'][:hot_limit])
                starts=np.r_[0,np.cumsum(g['sizes'])[:-1]]
                samples=np.unique(np.r_[starts,starts+np.asarray(g['sizes'])-1,arc['hot'][:32]])
                if index:
                    for n,start,d,l,*_ in index['meta']:
                        directory=index['directory'][d:d+(int(n)+255)//256+1]
                        present=np.flatnonzero(np.diff(directory))
                        if len(present):
                            bucket=int(present[0])
                            samples=np.append(samples,int(start)+256*bucket+int(index['low'][l+directory[bucket]]))
                        # Include a guaranteed tail row per head, even if its first
                        # and last logical rows both moved to the front.
                        for bucket,(lo,hi) in enumerate(zip(directory[:-1],directory[1:])):
                            width_in_bucket=min(256,int(n)-256*bucket)
                            if hi-lo < width_in_bucket:
                                present=index['low'][l+lo:l+hi]
                                missing=np.setdiff1d(np.arange(width_in_bucket),present)[0]
                                samples=np.append(samples,int(start)+256*bucket+int(missing))
                                break
                combined=np.r_[ids,samples].astype('i8')
                unit,off=locate(combined,index,width)
                vals=np.empty((len(combined),width),'u1')
                for i in np.argsort(unit):
                    raw=os.pread(fd,width,b['first']*512+int(unit[i])*2048+int(off[i]))
                    if len(raw)!=width: raise IOError('short SSD startup reference read')
                    vals[i]=np.frombuffer(raw,'u1')
                hot=work/f'hot-{key}.npz'
                np.savez(hot,ids=ids,values=vals[:len(ids)],samples=samples,expected=vals[len(ids):],sample_front=unit[len(ids):]<b['groups'])
                b.update(hot=str(hot), index=g['path'] if front else None,sizes=g['sizes'])
    finally:
        os.close(fd)
    return dict(source=info,blocks=blocks)
