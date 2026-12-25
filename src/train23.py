from pathlib import Path
import json,os,subprocess,tempfile
import numpy as np
from prepare import digest,read,write
from layout import SOURCES,encode

def select(binary,work,paths,params,tokens,sizes):
    mult,pad,eos=params
    for bound in [16,2,1]:
        (work/'params').write_text(' '.join(map(str,[len(mult),pad,-1 if eos is None else eos,tokens,bound,*mult,*sizes])))
        p=subprocess.run([binary,'params',*paths],cwd=work,stdout=subprocess.PIPE,text=True,
                          env=dict(os.environ,OMP_NUM_THREADS='24'))
        if p.returncode==3:continue
        p.check_returncode()
        n,examined,last=map(int,p.stdout.split())
        keys=[np.fromfile(work/f'{j}.keys','<i8') for j in range(len(mult)-1)]
        if sum(map(len,keys))!=n or n!=sum(sizes)//160 or last<bound:raise ValueError('budget')
        return keys,dict(groups=n,by_order=list(map(len,keys)),examined=examined,last_frequency=last,fraction=n*8/sum(sizes))
    raise ValueError('insufficient eligible groups')
