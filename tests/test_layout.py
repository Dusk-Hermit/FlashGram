"""Exercise ranking, address resolution, writing and full readback on synthetic tables."""
import os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
src=Path(__file__).resolve().parents[1]/'src'
sys.path.insert(0,str(src))
import train23, image23, write23, media, layout
with tempfile.TemporaryDirectory() as tmp:
    temp=Path(tmp)
    subprocess.run(['c++','-std=c++17','-O3','-fopenmp',src/'rank.cpp','-o',temp/'rank'],check=True)
    ids=np.random.default_rng(2).integers(0,8000,5001,dtype='<u4')
    ids[20]=2
    for size,w in [(16,160),(24,256)]:
        p=temp/'spool'
        with p.open('wb') as f:
            for i in range(20):
                f.write(len(ids).to_bytes(4,'little'))
                f.write(ids.tobytes())
        params=([11,23,717,17][:size//8+1],2,2)
        sizes=[2003+2*j for j in range(size)]
        keys,info=train23.select(temp/'rank',temp,[p],params,len(ids)*20,sizes)
        for j,values in layout.hashes(ids,*params):
            assert set(keys[j])<=set(values)
        idx=layout.encode(sizes,keys)
        geo={'2':dict(groups=info['groups'],sizes=sizes)}
        plain,front=[media.ranges(i,500000,geo,w,i>8)['2'] for i in [8,50000]]
        a=np.random.default_rng(42).integers(0,255,(sum(sizes),w),dtype='u1')
        def pieces():
            for x in range(0,len(a),789):yield a[x:x+789]
        with (temp/'disk').open('w+b') as f:
            hashes=write23.fill(f.fileno(),plain,front,idx,pieces())
            image23.check(f.fileno(),plain,front,idx,hashes)
            geo['2']['path']=str(temp/'index.npz')
            np.savez(temp/'index.npz',hot=np.arange(80),**idx)
            plans=[media.file_plan(temp/'disk','test',b['first'],geo,w,active,temp/str(active),80)
                   for b,active in [(plain,False),(front,True)]]
            for plan in plans:
                with np.load(plan['blocks']['2']['hot']) as data:
                    assert np.array_equal(data['values'],a[data['ids']])
                    assert np.array_equal(data['expected'],a[data['samples']])
            x,y=layout.locate(np.arange(len(a)),idx,w)
            mat=np.memmap(temp/'disk',offset=front['first']*512,shape=(front['count']//4,2048),mode='r',dtype='u1')
            assert np.array_equal(mat[x[:,None],y[:,None]+np.arange(w)],a)
        print("PASS",size,"tables,",w,"bytes per row,",len(a),"logical rows verified")
