"""Offline checks for the standalone tools and the short profiling probe."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
import plan
from prepare import write, read

def tool(*args):
    return json.loads(subprocess.check_output([sys.executable,root/'tools/diagnostics',*args]))

with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)
    write(d/'streams.json',dict(rank0=[1,2,4]))
    a=tool('address-spacing',d/'streams.json','--qd','2')
    assert a['gap']['mean_bytes']==768 and a['span']['2']['max_bytes']==1536
    w=tool('window',*'--layers 36 --blocks 2 15 --n 3 --heads 8 --dp 1 --tokens 128 --forward-ms 20 --miops 2 --saving 80'.split())
    assert w['raw_rows_per_module']==2048 and abs(w['io_ms_per_module']-.2048)<1e-8
    write(d/'open-swe.json',[])
    write(d/'fixed.json',list(range(36864)))
    write(d/'checkpoint/config.json',{})
    for model,h,width,keys in [('Qwen3-4B',None,160,['2','15']),('Qwen3.8-Flash-Next',8064,160,['2']),('DeepSeek-V4.1-Flash',8192,256,['2','15'])]:
        point=next(i for i,row in plan.cases().items() if row['model']==model and i.startswith('C' if h else 'A'))
        job=d/point
        blocks={k:dict(width=width,rows=1,sizes=[1],groups=1,index='toy') for k in keys}
        write(d/'ref.json',dict(blocks=blocks))
        write(d/'media.json',dict(source=dict(raw_device_writes=False),blocks=blocks))
        spec=dict(input_dir=d,reference=d/'ref.json',params={k:{} for k in keys},media=d/'media.json',checkpoint=d/'checkpoint')
        t=plan.stage([point],spec,job,True)
        if h:
            assert read(job/'shape.json')==dict(base=h,shape=['prefill',1,512,h,h])
            assert len(read(Path(t['samples']))[0]['prompt'])==h+512
        else:
            c=tool('config',job/'engram.json','--layers','36','--tp','8')
            assert [x['block'] for x in c]==[2,15] and c[0]['head_slices'][-1]==[14,16]
print('PASS standalone diagnostics and short profiling inputs')
