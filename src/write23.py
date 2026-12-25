"""Logical weights, two physical layouts. Regular-file fixtures only."""
import hashlib,json,os,mmap,stat,subprocess
from pathlib import Path
import numpy as np
from prepare import digest,read,write
from media import ranges
from unpack23 import positions
def weights(rec,n,w):
    step=131072
    if 'parts' not in rec:
        from engram_ssd.records import random_records
        from engram_ssd.qwen_reference import splitmix64
        offset=splitmix64(rec['seed']+rec['block'])%(2**45)
        if w!=160:raise ValueError('wrong injected table width')
        for i in range(0,n,step):yield random_records(offset+i,min(n-i,step),80).view('u1')
        return
    total=0
    for part in rec['parts']:
        if total>=n:break
        if part['row_start']!=total:raise ValueError('checkpoint shard gap')
        length=min(n-total,part['rows'])
        x=np.memmap(Path(rec['root'])/part['file'],mode='r',offset=part['byte_offset'],shape=(length,w),dtype='u1')
        for i in range(0,length,step):
            v=x[i:i+step]
            if np.any((v&127)==127):raise ValueError('nonfinite FP8 checkpoint')
            yield v
        total+=length
    if total!=n:raise ValueError('short weights')

def spans(idx):
    for h,(n,start,*_) in enumerate(idx['meta']):
        rows,groups=positions(idx,h)
        yield int(start),int(start+n),rows,groups,h%8

class Stream:
    def __init__(self,fd,b,skip):
        if not stat.S_ISREG(os.fstat(fd).st_mode):raise ValueError("regular files only")
        self.fd=fd
        self.start=b['first']*512
        self.ptr=self.start+skip*2048
        self.end=self.start+b['read_span']*512
        self.per=2048//b['width']
        self.tail=np.empty((0,b['width']),'u1')
        self.hash=hashlib.sha256()
    def put(self,a):
        if len(self.tail):a=np.concatenate([self.tail,a])
        n=len(a)//self.per
        buf=np.zeros((n,2048),'u1')
        buf[:,:self.per*a.shape[1]]=a[:n*self.per].reshape(n,self.per*a.shape[1])
        self.tail=a[n*self.per:].copy()
        self.emit(buf)
    def emit(self,buf):
        if not buf.nbytes:return
        if self.ptr+buf.nbytes>self.end or os.pwrite(self.fd,buf,self.ptr)!=buf.nbytes:raise IOError('extent write')
        self.hash.update(buf)
        self.ptr+=buf.nbytes
    def close(self):
        n=self.end-self.ptr
        if n not in (0,2048,4096) or (len(self.tail) and not n):raise ValueError('incomplete extent')
        buf=np.zeros(n,'u1')
        buf[:self.tail.nbytes]=self.tail.ravel()
        self.emit(buf)

def fill(fd,b,r,idx,src):
    if not stat.S_ISREG(os.fstat(fd).st_mode): raise ValueError("regular files only")
    w=b['width']
    plain=Stream(fd,b,0)
    rear=Stream(fd,r,r['groups'])
    front=np.zeros((r['groups'],2048),'u1')
    spans_it=iter(spans(idx))
    done=0;end=0;selected=0
    logical=hashlib.sha256()
    for x in src:
        logical.update(x)
        plain.put(x)
        mask=np.ones(len(x),bool)
        a=done
        while a<done+len(x):
            if a==end:start,end,rows,groups,h=next(spans_it)
            limit=min(end,done+len(x))
            i,j=np.searchsorted(rows,[a,limit])
            ids=rows[i:j]-done
            front[groups[i:j],h*w:(h+1)*w]=x[ids]
            mask[ids]=False
            selected+=j-i
            a=limit
        rear.put(x[mask])
        done+=len(x)
    if done!=b['rows'] or selected!=r['groups']*8:raise ValueError('incomplete image')
    plain.close();rear.close()
    pos=r['first']*512
    for i in range(0,len(front),8192):
        part=front[i:i+8192]
        if os.pwrite(fd,part,pos)!=part.nbytes:raise IOError('short front')
        pos+=part.nbytes
    os.fsync(fd)
    return dict(logical=logical.hexdigest(),plain=plain.hash.hexdigest(),front=hashlib.sha256(front).hexdigest(),rear=rear.hash.hexdigest())
