"""Map the published experiment IDs to the tested per-service options."""
from pathlib import Path
import argparse, csv, json, time
from prepare import read,write
from protocol import write as write_config
from engram_attach.config import load_config

HERE=Path(__file__).resolve().parent
FAMILIES={'Qwen3-4B':'generic','Qwen3-30B-A3B':'generic',
          'Qwen3.8-Flash-Next':'qwen','DeepSeek-V4.1-Flash':'deepseek'}

def cases():
    with (HERE.parent/'results/matrix.csv').open() as fp:
        return {x['id']:x for x in csv.DictReader(fp)}

def options(row):
    family=FAMILIES[row['model']]
    method=row['path'].removesuffix('-local')
    backend=method.split('-')[0]
    if (backend=='relay')!=row['path'].endswith('-local'):
        raise ValueError('expected rank-local host relay')
    profile=row['id'].startswith('C')
    cache=method.endswith(('-cache','-full'))
    contract=dict(queues_per_gpu=2,qd_per_queue=128)
    if backend=='gds':
        contract=dict(control='cpu',wave_size=32,pools=1,logical_bytes=2048,alignment=4096)
    t=dict(family=family,method=method,backend=backend,blocks=[2] if family=='qwen' else [2,15],
           context=32768 if family=='generic' else 262144,common=1,gate=False,
           stages=['profile'] if profile else ['scan'],profile=profile,seconds=int(row['seconds'] or 120),
           dynamic=100000 if cache else 0,shuffle=True,engine_contract=contract,
           scan_concurrencies=[16,32,64,128,256,512],prefetch='overlap',
           todo=[row['source']+'/'+row['load']],history=32256 if family=='qwen' else 32768)
    if backend=='gds':t['gds_config']=str(HERE/'cufile.strict.json')
    return t

def stage(ids,spec,job,verify=False):
    matrix=cases()
    if not ids or len(ids)!=len(set(ids)):raise ValueError('expected distinct point IDs')
    row=matrix[ids[0]]
    t=options(row)
    for key in ids[1:]:
        other=matrix[key]
        if (key[0],other['model'],other['path'])!=(ids[0][0],row['model'],row['path']):
            raise ValueError('one experiment, model and path per process')
        t['todo'].extend(options(other)['todo'])
    job=job.resolve()
    if job.is_relative_to(HERE.parent):
        raise ValueError('keep machine-specific job files outside the artifact')
    job.mkdir(parents=True,exist_ok=False)
    ck=Path(spec['checkpoint']).resolve() if t['family']!='generic' else job/'model'
    if t['family']=='generic':
        cfg=read(HERE/('qwen4b.json' if row['model']=='Qwen3-4B' else 'qwen30.json'))
        ck.mkdir()
        write_config(ck/'config.json',cfg.get('config',cfg))
        write_config(job/'engram.json',dict(directory=str(job),seed=711,modules=[
            dict(block=b,storage=t['backend'],n=3,heads=8,dim=80,rows_per_head=7239691,
                 hash_namespace=1,decode='read_write',prefetch='overlap') for b in t['blocks']]))
        _,_,mods=load_config(job/'engram.json')
        if any(list(m.sizes)!=read(HERE/'40b.json')['primes'] for m in mods):
            raise ValueError('wrong injected geometry')
    elif t['family']=='qwen':
        wrapper=read(ck/'config.json')
        cfg=wrapper.get('text_config',wrapper)
        if cfg.get('ple_embedding_dtype') not in (None,'float8_e4m3fn'):raise ValueError('unexpected PLE dtype')
        cfg['ple_embedding_dtype']='float8_e4m3fn'
        out=job/'model'
        out.mkdir()
        write_config(out/'config.json',wrapper)
        for p in ck.iterdir():
            if p.name!='config.json' and p.is_file() and p.suffix in ('.model','.jinja','.txt','.json','.py'):
                (out/p.name).symlink_to(p.resolve())
        ck=out
    if not (ck/'config.json').is_file():raise ValueError('missing model config')
    ref=Path(spec['reference']).resolve(strict=True)
    blocks=set(map(str,t['blocks']))
    if set(read(ref)['blocks'])!=blocks or set(spec['params'])!=blocks:
        raise ValueError('module mismatch')
    media=None
    if t['backend']!='hbm':
        media=read(Path(spec['media']))
        if media['source']['raw_device_writes'] is not False or set(media['blocks'])!=blocks:
            raise ValueError('read-only media manifest with matching blocks required')
        front=t['method'].endswith(('-front','-full'))
        if any(bool(b['groups'])!=front or bool(b['index'])!=front for b in media['blocks'].values()):
            raise ValueError('wrong front layout')
        width=256 if t['family']=='deepseek' else 160
        if any(b['width']!=width or b['rows']!=sum(b['sizes']) for b in media['blocks'].values()):
            raise ValueError('wrong table geometry')
        write(job/'media.json',media)
    if t['profile']:
        if verify:
            t['history']=8064 if t['family']=='qwen' else 8192
        h=t['history']
        write(job/'shape.json',dict(base=h,shape=['prefill',1,512,h,h] if verify else []))
    if verify:
        source=row['source']
        if t['profile']:
            seq=read(Path(spec['input_dir'])/'fixed.json')
            if len(seq)!=36864:raise ValueError('expected fixed token bank')
            sample=job/'fixed-input.json'
            write(sample,[dict(prompt=seq[32768-t['history']:33280],reply=seq[33280:33282],
                               source=source,id='fixed-512',fixed=True)])
        else:
            sample=Path(spec['input_dir'])/(source+'.json')
        t['samples']=str(sample.resolve(strict=True))
    t.update(validation_only=verify,checkpoint=str(ck),reference=str(ref),params=spec['params'],media=media,root=str(job),
             input_dir=str(Path(spec['input_dir']).resolve(strict=True)),checks=None if verify else read(Path(spec['checks'])),
             deadline=time.time()+(6100 if t['profile'] else 1600+t['seconds']*len(ids)))
    write(job/'case.json',dict(queues_per_gpu=2,native_depth=256,native_batch=8,transport_profile=True))
    write(job/'load-task.json',t)
    return t

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ids',nargs='+')
    p.add_argument('--assets',type=Path)
    p.add_argument('--job',type=Path)
    p.add_argument('--verify',action='store_true',help='stage a short validation job only')
    a=p.parse_args()
    if a.verify and not a.job:p.error('validation needs --assets and --job')
    if bool(a.assets)!=bool(a.job):p.error('supply both --assets and --job to stage one service')
    if a.job:stage(a.ids,read(a.assets),a.job,a.verify)
    else:
        for i in a.ids:print(json.dumps(options(cases()[i]),indent=2))
