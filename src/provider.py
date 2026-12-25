"""Vendor lookup boundary for the A100 backport. The backbone keeps hash, projection and collectives."""
import ctypes as ct
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from engram_ssd.v2 import DevicePipelineV2,DeviceRelayIo,HotRecordArrays,RelayDiskSpec,TableSpec
from engram_ssd.qwen_torch import QwenSsdEmbedding
from engram_ssd.v2_torch import V2SsdEngramEmbedding
from engram_ssd.assets import HeadShard
from engram_attach.submission import ShuffledReadPipeline
from engram_attach.raw import open_shared

_shared=None
_shared_layouts={}


class Geometry:
    group_sectors=1
    unit_sectors=4
    row_start=0

    def __init__(self,b,device):
        self.row_count,self.row_bytes,self.sector_count=b['rows'],b['width'],b['count']
        groups=b['groups']
        if b['index']:
            with np.load(b['index']) as arc:
                arrays={k:arc[k] for k in ('meta','directory','low','packed')}
                self.reference_sizes=tuple(map(int,arc['sizes']))
        else:
            # Zero selected rows. The natural path needs only a constant-size header.
            arrays=dict(meta=np.zeros((1,8),'i4'),directory=np.zeros(1,'i4'),
                        low=np.zeros(1,'u1'),packed=np.zeros(1,'u4'))
            self.reference_sizes=(self.row_count,)
        self.index=SimpleNamespace(**{k:torch.from_numpy(v).to(device) for k,v in arrays.items()},
                                   primes=self.reference_sizes,prefix=groups*8,natural=not groups)
        self.index_bytes=sum(v.nbytes for v in arrays.values())

    def device_meta(self,index):
        return index.meta


def setup(block,start,end,rank,tp,capacity,fmt):
    global _shared
    task=json.loads(Path(os.environ['CH6_TASK']).read_text())
    b=task['media']['blocks'][str(block)]
    device=torch.cuda.current_device()
    key=(device,b['index'],b['width'],b['rows'],b['count'])
    if key not in _shared_layouts:
        _shared_layouts[key]=Geometry(b,device)
    layout=_shared_layouts[key]
    with np.load(b['hot']) as f:
        keys,vals=f['ids'],f['values']
        owned=(keys>=start)&(keys<end)
        keys,vals=np.ascontiguousarray(keys[owned],dtype='i8'),np.ascontiguousarray(vals[owned])
        oracle_rows=f['samples']; owned=(oracle_rows>=start)&(oracle_rows<end)
        oracle=(oracle_rows[owned],f['expected'][owned])
        zones=f['sample_front'][owned] if 'sample_front' in f else None
    hot=HotRecordArrays(keys.ctypes.data,vals.ctypes.data,len(keys),(keys,vals)) if len(keys) else {}
    # Split complete 16-way sets across ranks, preserving the replica budget.
    ways=16
    sets,extra=divmod(task['dynamic']//ways,tp)
    sets+=rank<extra
    cls=ShuffledReadPipeline if task['shuffle'] else DevicePipelineV2
    table=TableSpec(layout,base_lba=b['first'],window_first=b['first'],window_count=b['count'])
    def pipeline(cap,cache):
        pipe=cls([table],hot if cache else {},capacity=cap,device=device,cache_sets=sets if cache else 0,
                 cache_ways=ways,cache_enabled=cache and bool(len(keys) or sets),record_format=fmt,
                 hot_index='hash',compact_index=layout.index)
        pipe.layer_id=block
        pipe.read_seed=711+rank*100003+block
        pipe.totals=torch.zeros(9,dtype=torch.int64,device=device)
        return pipe
    # Relay handles are bound to the first CUDA stream that submits work.
    # The cold-row oracle ends before the model's own prefetch stream exists.
    sample,expected=oracle
    if not len(sample): raise ValueError('no startup oracle for TP shard')
    if task['backend'] not in ('relay','gds','native'):
        raise ValueError('unsupported lookup transport')
    relay = task['backend'] in ('relay','gds')
    def host_backend(limit):
        if task['backend']=='gds':
            from engram_ssd.gds_plugin import open_gds
            import local_route
            local_route.check(rank,device)
            return open_gds(task,b,device,limit)
        return DeviceRelayIo(disks,device=device,capacity=limit,wave_size=32,pipeline_slots=4)
    if relay:
        disks=[RelayDiskSpec(Path(task['media']['source']['path']),b['first'],b['count'],allow_raw=True)]
        backend=host_backend(len(sample))
    else:
        os.environ['ENGRAM_IO_RANK']=str(rank)
        if _shared is None:
            _shared=open_shared(os.environ['ENGRAM_ATTACH_OWNER'],device)
        backend=_shared
    try:
        with pipeline(len(sample),False) as probe:
            stream=torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            try:
                with torch.cuda.stream(stream):
                    ids=torch.tensor(sample,device=device,dtype=torch.int64)
                    count=torch.tensor([len(ids)],dtype=torch.int32,device=device)
                    raw=torch.empty((len(ids),b['width']),dtype=torch.uint8,device=device)
                    probe.submit_device(ids.data_ptr(),count.data_ptr(),backend,stream=stream.cuda_stream,
                                        output=raw.data_ptr(),references=len(ids),raw_output=True)
                    probe.assert_success_device(stream=stream.cuda_stream)
            finally:
                stream.synchronize()
            if not np.array_equal(raw.cpu().numpy(),expected): raise ValueError('SSD row oracle mismatch')
    finally:
        if relay: backend.close()
    pipe=pipeline(capacity,True)
    if relay:
        try:
            backend=host_backend(capacity)
        except BaseException:
            pipe.close()
            raise
    if task['profile']: pipe.enable_profile(512)
    meta=dict(index_bytes=layout.index_bytes,fixed_rows=len(keys),dynamic_rows=sets*ways,
              sample_rows=len(sample),first_lba=b['first'],lba_count=b['count'])
    if zones is not None:
        meta['oracle_zones']=dict(front=int(zones.sum()),tail=int((~zones).sum()))
    if task['backend']=='gds':
        meta['gds']=dict(backend.identity(),runtime=backend.gds_runtime,read_span=b['read_span'],
                         logical_bytes=2048,alignment=4096,pools=1,wave_size=32)
    if task['backend']=='native':
        binding=backend.backend.bindings[0]
        auth=binding.authorization
        applied=dict(queues_per_gpu=len(backend.backend.bindings),queue_entries=auth['queue_entries'],
                     qd_per_queue=auth['queue_depth'],submit_burst=auth['completion_batch'],
                     completion_batch=auth['completion_batch'],green_sms=backend.green_resource.assigned_sms,
                     warp_threads=32,unit_bytes=2048)
        expected=dict(queues_per_gpu=2,queue_entries=1024,qd_per_queue=128,submit_burst=8,completion_batch=8,green_sms=2,warp_threads=32,unit_bytes=2048)
        if task['engine_contract']!=dict(queues_per_gpu=2,qd_per_queue=128):raise ValueError('unexpected topology')
        if applied!=expected:
            raise RuntimeError('native engine differs from the service configuration: '+str(applied))
        meta['native_engine']=applied
    return pipe,backend,meta,task


def qwen(path,*,config,module,embedding_method,tp_size,rank,parallel_group,max_tokens,model_id,**kw):
    from engram_ssd.model_spec import describe
    d=describe(config,module)
    per=d.padded_rows//tp_size
    start,end=rank*per,min((rank+1)*per,d.rows)
    pipe,backend,meta,t=setup(d.layer+1,start,end,rank,tp_size,max_tokens*len(d.head_sizes),'qwen_fp8')
    a=QwenSsdEmbedding(pipe,backend,heads=len(d.head_sizes),row_start=start,row_end=end,tp_size=tp_size,
        parallel_group=parallel_group,decode_mode='read_write',owns_backend=t['backend']!='native')
    a.org_vocab_size=a.num_embeddings=d.padded_rows
    a.embedding_method=embedding_method
    a.register_parameter('weight',torch.nn.Parameter(torch.empty(0,dtype=torch.float8_e4m3fn,device='cpu'),False))
    a.weight.weight_loader=lambda param,weight,*args,**kw: None
    a.register_parameter('weight_scale',torch.nn.Parameter(torch.ones(1,dtype=torch.bfloat16,device=pipe.device),False))
    def scale(p,w,**kw): p.data.copy_(w.reshape_as(p))
    a.weight_scale.weight_loader=scale
    # Random read-only media may contain FP8 NaNs. Sanitize after conversion,
    # so they cannot propagate into routing; the cold raw-byte oracle is unchanged.
    dequantize=a.dequantize
    a.dequantize=lambda embeddings,output_dtype: torch.nan_to_num(dequantize(embeddings,output_dtype),nan=0.)
    a.prefetch_mode=t['prefetch']
    a.initialization_report=meta
    return a


def deep(path,*,layer_id,num_embeddings,dim,head_sizes,tp_size,rank,**kw):
    shard=HeadShard(tuple(head_sizes),tp_size,rank)
    start,end=shard.row_start,shard.row_start+shard.row_count
    pipe,backend,meta,t=setup(layer_id+1,start,end,rank,tp_size,8192*shard.local_heads,'deepseek_fp8_external')
    a=V2SsdEngramEmbedding(pipe,backend,shard,num_embeddings,verify_checkpoint=False,decode_mode='read_write')
    a.owns_backend=t['backend']!='native'
    a.layer_id=layer_id
    a.prefetch_mode=t['prefetch']
    a.initialization_report=meta
    a.scales=torch.empty((end-start,8),device=pipe.device,dtype=torch.uint8)
    def scale(p,w,*args,**kwargs):
        if tuple(w.shape)!=(num_embeddings,8): raise ValueError('scale tensor geometry mismatch')
        a.scales.copy_(w[start:end].view(torch.uint8))
        a.verified_source_parameters.add('weight_scale_inv')
    a.weight_scale_inv.weight_loader=scale
    # Upstream Engram's custom loader can call load_weights directly.
    def load(weights):
        for name,w in weights:
            if name=='weight_scale_inv': scale(None,w)
            elif name=='weight' and tuple(w.shape)==(num_embeddings,256): a.verified_source_parameters.add('weight')
            else: raise ValueError('unexpected DeepSeek Engram tensor '+name)
        return set()
    a.load_weights=load
    fn=pipe.lib.eg_ch6_external_scales
    fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int64,ct.c_int64]
    pipe.check(fn(pipe.handle,a.scales.data_ptr(),start,end))
    from engram_ssd.v2_group import get_group
    get_group(str(path),(1,14)).bind(layer_id,a)
    return a
