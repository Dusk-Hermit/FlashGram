"""Check the actual first-layer time line, separately from steady-state serving."""
import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture

armed=False
shape=None
history=None
events=[]
dispatch=[]
graphs=[]

def schedule(phase,batch):
    global shape
    if armed:
        n=int(batch.num_reqs)
        lengths=batch.num_computed_tokens_np[:n]
        shape=(phase,n,int(batch.num_tokens),int(min(lengths)),int(max(lengths)))

def graph():
    if target():graphs.append(shape)

def mark():
    if armed:dispatch.append(shape)

def attach(worker):
    model=worker.model_runner.get_model()
    depth=worker.vllm_config.model_config.hf_text_config.num_hidden_layers
    matches=[body[0] for name,body in model.named_modules() if name.split('.')[-1]=='layers'
             and isinstance(body,torch.nn.ModuleList) and len(body)==depth]
    if len(matches)!=1:raise ValueError('ambiguous first layer')
    @eager_break_during_capture
    def start():
        if target():
            e=torch.cuda.Event(enable_timing=True)
            e.record()
            events.append([shape,e,None])
    @eager_break_during_capture
    def finish():
        if target():
            e=torch.cuda.Event(enable_timing=True)
            e.record()
            events[-1][2]=e
    matches[0].register_forward_pre_hook(lambda module,args:start())
    matches[0].register_forward_hook(lambda module,args,out:finish())

# This extension is loaded only in the fixed-shape jobs. Reuse R3 CUDA events and stage counters.
import json,os,copy
from pathlib import Path

def control():
    return json.loads((Path(os.environ['CH6_TASK']).parent/'shape.json').read_bytes())

def target():
    return armed and shape==desired

def capacity(worker):
    cfg=copy.copy(worker.vllm_config)
    cfg.model_config=copy.copy(cfg.model_config)
    cfg.model_config.max_model_len=control()['base']+3
    kv=worker.model_runner.kv_cache_config
    groups=[(type(g.manager_cls).__name__ if not hasattr(g.manager_cls,'__name__') else g.manager_cls.__name__,
             g.block_size,g.max_allocated_blocks_per_request(cfg)) for g in kv.kv_cache_groups if not g.host_resident]
    return dict(pool=kv.num_blocks,groups=groups,per_request=sum(int(x[2]) for x in groups))

def collect(data,reset,base):
    global armed,shape,desired
    if reset:
        events.clear();graphs.clear();dispatch.clear()
        shape=None
        desired=tuple(control()['shape'])
        armed=bool(desired)
        return
    armed=False
    results=[]
    for unit in data['units']:
        snap=unit['timeline']
        if snap['dropped'] or len(snap['records'])!=len(dispatch):
            raise ValueError(f'unmatched records {len(dispatch)} / {len(snap["records"])}')
    snap=next(u['timeline'] for u in data['units'] if u['block']==2)
    if len(events)==1:
        s,on,off=events[0]
        if s not in graphs or off is None or on.elapsed_time(off)<=0:raise ValueError('incomplete timed graph')
        idx=dispatch.index(s)
        rec=snap['records'][idx]
        ns=rec['timestamps_ns']
        names=('prefetch','hashed','dedup_done','cache_done','lookup_done','planned','submitted','io_done','ready')
        if rec['phase']!=s[0] or rec['counters']['planning_error'] or not ns.get('need') or any(ns[k]>ns[j] for k,j in zip(names,names[1:])):
            raise ValueError(f'invalid timed event {rec}')
        results.append(dict(shape=s,ns=ns,layer_ms=on.elapsed_time(off),counts=rec['counters'],
               wait_ns=max(0,ns['ready']-ns['need']),before_need_ns=ns['need']-ns['prefetch']))
    data['timing']=results
    data['dispatch']=dispatch
