"""Read the pinned SSD image into ordinary logical-order HBM weights at startup only."""
import hashlib,os,json
from pathlib import Path
import numpy as np

def positions(idx,h):
    n,start,d,l,w,bits,base,tail=map(int,idx['meta'][h])
    dr=idx['directory'][d:d+(n+255)//256+1]
    ids=np.repeat(np.arange(len(dr)-1,dtype='i4'),np.diff(dr))*256+idx['low'][l:l+int(dr[-1])]
    if len(ids) and (ids[-1]>=n or np.any(np.diff(ids)<=0)):raise ValueError('invalid row directory')
    groups=np.arange(len(ids),dtype='i8')
    if h%8 and len(ids):
        bit=groups*bits
        at=w+bit//32
        words=idx['packed']
        groups=(((words[at].astype('u8') | (words[at+1].astype('u8')<<32)) >> (bit%32).astype('u8'))&((1<<bits)-1)).astype('i8')
        if not np.array_equal(np.sort(groups),np.arange(len(ids))):raise ValueError('bad group permutation')
    return start+ids,base+groups

def chunks(units,idx,lo,hi,width,step=65536):
    # Only selected rows need the packed group IDs. Rear rows are a dense stream.
    per=2048//width
    g=int(idx['groups'])
    if units.shape!=(g+(sum(map(int,idx['sizes']))-8*g+per-1)//per,2048):raise ValueError('invalid image span')
    for h,header in enumerate(idx['meta']):
        n,start,d,l,w,bits,base,tail=map(int,header)
        left=max(start,lo)
        right=min(start+n,hi)
        if left>=right:continue
        selected,groups=positions(idx,h)
        if np.any(groups>=g):raise ValueError('invalid front address')
        for a in range(left,right,step):
            b=min(right,a+step)
            i,j=np.searchsorted(selected,[a,b])
            row=selected[i:j]-a
            z=np.empty((b-a,width),'u1')
            rear=np.ones(len(z),bool)
            rear[row]=False
            off=(h%8)*width
            z[row]=units[groups[i:j],off:off+width]
            first=tail-8*g+a-start-int(i)
            last=first+len(z)-len(row)
            if first<0:raise ValueError('negative rear offset')
            if last>first:
                block=units[g+first//per:g+(last+per-1)//per,:per*width].reshape(-1,width)
                z[rear]=block[first%per:first%per+last-first]

            yield a,z

