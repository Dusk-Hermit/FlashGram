"""Test the real FlashGram metering methods with stand-in model layers and CUDA events."""
import os
from types import SimpleNamespace as S
from unittest.mock import patch
import torch
import sweep
import decode_meter as dm
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

class Event:
    counter=0
    def __init__(self,enable_timing,external=False):
        assert enable_timing
        self.external=external
    def record(self):
        Event.counter+=1
        self.t=Event.counter
    def elapsed_time(self,other):
        return (other.t-self.t)*0.1

class Qwen4ExpPLEDeviceEmbedding(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('weight',torch.empty(4,160,dtype=torch.uint8))

def run(fam):
    os.environ['FG_MODEL']=fam
    batches=sweep.grid(fam)
    depth=36 if fam=='small' else 48
    cfg=S(speculative_config=None,cache_config=S(enable_prefix_caching=True),
          load_config=S(load_format='dummy'),model_config=S(hf_text_config=S(num_hidden_layers=depth),max_model_len=sweep.CAP),
          scheduler_config=S(max_num_batched_tokens=sweep.BUDGET),compilation_config=S(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY))
    workers=[]
    for rank in range(8):
        worker=object.__new__(dm.MeterWorker)
        worker.vllm_config=cfg
        worker.rank=rank
        runner=object.__new__(dm.MeterRunner)
        worker.model_runner=runner
        model=runner.model=torch.nn.Module()
        model.layers=torch.nn.ModuleList(torch.nn.Identity() for _ in range(depth))
        if fam=='flash':model.table=Qwen4ExpPLEDeviceEmbedding()
        worker.load_model()
        cfg.compilation_config.decode_cudagraph_capture_request_sizes=list(batches)
        groups=[S(manager_cls=type("FullAttentionManager",(),{}),block_size=64)]
        with patch.object(dm.Worker,"initialize_from_config",lambda self,config:None):
            worker.initialize_from_config(S(num_blocks=1701,kv_cache_groups=groups))
        assert 100 in cfg.compilation_config.decode_cudagraph_capture_request_sizes
        descriptors={b:BatchExecutionDescriptor(CUDAGraphMode.FULL,b,b,1) for b in batches}
        runner.kv_cache_config=S(num_blocks=1000)
        kv=torch.empty(1000,4,dtype=torch.uint8)
        runner.kv_caches=[kv,kv.view(-1)]
        runner.cudagraph_manager=S(graphs={v:None for v in descriptors.values()},run_fullgraph=lambda d,m=model:m.layers[0](d))
        info=worker.meter_init()
        assert info['graph_sizes']==batches and info['kv_bytes']==4000 and bool(info['ple'])==(fam=='flash')
        workers.append(worker)
    for b,desc in descriptors.items():
        for rep in range(4):
            rows=[]
            for w in workers:
                r=w.model_runner
                w.meter_begin(b,sweep.H)
                data=S(num_reqs=b,num_tokens=b,num_tokens_after_padding=b,num_reqs_after_padding=b,
                       has_prefill=False,num_draft_tokens=0,num_scheduled_tokens=[1]*b,num_computed_tokens_np=[sweep.H]*b)
                assert r.prepare_inputs(data) is data
                assert r.cudagraph_manager.run_fullgraph(desc) is desc
                rows.append(w.meter_end())
            obs=sweep.collect(rows,b,sweep.H,8)
            assert obs['block0_ms']==0.1 and obs['forward_ms']>0.29
    print(fam,depth,'load/model/KV/hooks/prepare/graph callback/collect passed',batches)
with patch.object(dm.Worker,'load_model',lambda self:None),patch.object(dm.GPUModelRunner,'prepare_inputs',lambda self,x:x),patch.object(torch.cuda,'Event',Event),patch.object(torch.cuda,'synchronize',lambda:None),patch.object(torch.cuda,'get_device_name',lambda:'stub'),patch.object(torch.cuda,'mem_get_info',lambda:(100,200)),patch.object(torch.Tensor,'is_cuda',property(lambda self:True)):
    run('small')
    run('flash')
