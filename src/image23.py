"""Logical weights, two physical layouts. Regular-file fixtures only."""
import hashlib,json,os,mmap,stat,subprocess
from pathlib import Path
import numpy as np
from prepare import digest,read,write
from media import ranges
from unpack23 import positions
def describe_weights(m,f,k,g):
    if f=='generic':return dict(kind='BF16 random_records',block=int(k),seed=711)
    from engram_ssd.model_spec import inspect_checkpoint,checkpoint_mapping,SafeTensorBytes,tensor_info
    path=m.ASSETS/'models'/m.NAMES[f]
    x=inspect_checkpoint(path,module=int(k=='15'),tp=8)
    if x['codec']!=dict(qwen='qwen_fp8_global',deepseek='ds_fp8_block32_ue8m0')[f]:raise ValueError('unexpected checkpoint format')
    if list(x['descriptor']['head_sizes'])!=g['sizes']:raise ValueError('wrong table geometry')
    rec=dict(kind=x['codec'],root=str(path),parts=x['weight_parts'],scalar=x['global_scale'],key=x['weight_key'])
    if f=='deepseek':
        key=x['scale_key']
        p=path/checkpoint_mapping(path)[key]
        with SafeTensorBytes(p) as reader:
            info,offset=tensor_info(reader,key)
            rec['scale']=dict(path=str(p),offset=offset,rows=sum(g['sizes']),key=key)
    else:
        rec['multipliers']=x['hash_buffers']['layer_multipliers']['values']
        if rec['multipliers']!=g['hash_parameters'][0]:raise ValueError('Qwen checkpoint hash mismatch')
    return rec

def load_index(g):
    with np.load(g['path']) as a:return {k:a[k] for k in a.files if k!='hot'}

def check(fd,b,r,idx,expected,invert=True):
    # fd uses O_DIRECT on the server. Reconstruct all logical rows from the verified
    # front and the sequential rear, including head and chunk boundaries.
    front_bytes=r['groups']*2048
    step=32<<20
    with mmap.mmap(-1,step) as buf:
        def verify(pos,n,name):
            sha=hashlib.sha256()
            for i in range(0,n,step):
                size=min(n-i,step)
                view=memoryview(buf)[:size]
                try:
                    if os.preadv(fd,[view],pos+i)!=size:raise IOError('short readback')
                    sha.update(view)
                finally:view.release()
            if sha.hexdigest()!=expected[name]:raise ValueError('SSD checksum '+name)
        verify(b['first']*512,b['read_span']*512,'plain')
        base=r['first']*512
        verify(base,front_bytes,'front')
        verify(base+front_bytes,r['read_span']*512-front_bytes,'rear')
    if not invert:return
    # Read-only mapping via a separate file description for buffered access.
    from unpack23 import chunks
    raw=np.memmap('/proc/self/fd/'+str(fd),mode='r',offset=base,dtype='u1',shape=(r['count']//4,2048))
    h=hashlib.sha256();n=0
    for i,part in chunks(raw,idx,0,r['rows'],r['width']):
        if i!=n:raise ValueError('inverse gap')
        n+=len(part);h.update(part)
    if n!=r['rows'] or h.hexdigest()!=expected['logical']:raise ValueError('logical table mismatch')

def scale_hash(rec):
    if 'scale' in rec:
        s=rec['scale']
        return hashlib.sha256(np.memmap(s['path'],offset=s['offset'],dtype='u1',mode='r',shape=(s['rows'],8))).hexdigest()
    return rec.get('scalar')
