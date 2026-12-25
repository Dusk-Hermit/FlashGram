"""Per-rank CUDA measurement for vLLM 0.35.0rc2. No disk or host offload."""
import os
import torch
from sizes import estimated_edges
from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

class MeterWorker(Worker):
    def _make_model_runner(self):
        return MeterRunner(self.vllm_config, self.device)

    def load_model(self,*args,**kwargs):
        result=super().load_model(*args,**kwargs)
        cfg=self.vllm_config
        assert cfg.speculative_config is None and cfg.cache_config.enable_prefix_caching
        assert cfg.load_config.load_format=='dummy'
        model=self.model_runner.get_model()
        depth=int(cfg.model_config.hf_text_config.num_hidden_layers)
        layers=[(name,m) for name,m in model.named_modules()
                if name.split('.')[-1]=='layers' and isinstance(m,torch.nn.ModuleList) and len(m)==depth]
        if len(layers)!=1:
            raise RuntimeError(f'Expected one decoder of depth {depth}, got {[n for n,_ in layers]}')
        name,blocks=layers[0]
        tables=[m.weight for m in model.modules() if type(m).__name__=='Qwen4ExpPLEDeviceEmbedding']
        if os.environ['FG_MODEL']=='flash':
            assert len(tables)==1 and tables[0].is_cuda and tables[0].numel()>0
            assert tables[0].element_size()==1 and tables[0].shape[-1]==160
        other=[n for n,p in model.named_parameters() if p.numel() and p.device.type=='cpu']
        if other: raise RuntimeError(f'Unexpected CPU parameters: {other}')
        self.info=dict(rank=int(self.rank),device=torch.cuda.get_device_name(),layers=depth,
                       decoder=name,model=type(model).__name__,
                       cuda_parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters() if p.is_cuda),
                       ple=[dict(shape=list(t.shape),dtype=str(t.dtype),bytes=t.numel()*t.element_size()) for t in tables],
                       max_model_len=cfg.model_config.max_model_len,
                       budget=cfg.scheduler_config.max_num_batched_tokens,
                       graph=str(cfg.compilation_config.cudagraph_mode))
        # These external events are captured in the graphs, not Python calls at replay.
        self.block=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(2)]
        for e in self.block:e.record()
        def begin(*_): self.block[0].record()
        def finish(*_): self.block[1].record()
        blocks[0].register_forward_pre_hook(begin)
        blocks[0].register_forward_hook(finish)
        return result

    def initialize_from_config(self,kv_cache_config):
        cfg=self.vllm_config.compilation_config
        extra=estimated_edges(os.environ['FG_MODEL'],kv_cache_config.num_blocks,
                              kv_cache_config.kv_cache_groups)
        cfg.decode_cudagraph_capture_request_sizes=sorted(
            set(cfg.decode_cudagraph_capture_request_sizes or []) | set(extra))
        self.info['predicted_edges']=extra
        return super().initialize_from_config(kv_cache_config)

    def meter_init(self):
        r=self.model_runner
        from torch.utils._pytree import tree_leaves
        stores={}
        for t in tree_leaves(r.kv_caches):
            if torch.is_tensor(t) and t.is_cuda:
                s=t.untyped_storage()
                stores[s.data_ptr()]=s.nbytes()
        manager=r.cudagraph_manager
        self.info.update(kv_bytes=sum(stores.values()),blocks=r.kv_cache_config.num_blocks,
                         free_bytes=torch.cuda.mem_get_info()[0],
                         graph_sizes=sorted({int(d.num_tokens) for d in manager.graphs}))
        if not self.info['kv_bytes'] or not self.info['graph_sizes']:
            raise RuntimeError(f'no KV allocation or full graph: {self.info}')
        self.pair=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for e in self.pair:e.record()
        replay=manager.run_fullgraph
        def timed(desc):
            if r.target is None:return replay(desc)
            r.calls.append([int(desc.num_tokens),int(desc.num_reqs or 0),int(desc.num_ubatches)])
            self.pair[0].record()
            val=replay(desc)
            self.pair[1].record()
            return val
        manager.run_fullgraph=timed
        torch.cuda.synchronize()
        return self.info

    def meter_begin(self,b,h):
        r=self.model_runner
        if r.target is not None:raise RuntimeError('meter already armed')
        self.block[1].record()
        self.block[0].record()
        torch.cuda.synchronize()
        r.shapes=[]
        r.calls=[]
        r.target=(b,h)

    def meter_end(self):
        r=self.model_runner
        r.target=None
        torch.cuda.synchronize()
        return dict(rank=int(self.rank),shapes=r.shapes,graphs=r.calls,
                    block0_ms=self.block[0].elapsed_time(self.block[1]),
                    forward_ms=self.pair[0].elapsed_time(self.pair[1]))

class MeterRunner(GPUModelRunner):
    target=None

    def prepare_inputs(self,*args,**kwargs):
        data=super().prepare_inputs(*args,**kwargs)
        if self.target is not None:
            self.shapes.append(dict(batch=int(data.num_reqs),tokens=int(data.num_tokens),
                padded=int(data.num_tokens_after_padding),padded_reqs=int(data.num_reqs_after_padding),prefill=bool(data.has_prefill),
                drafts=int(data.num_draft_tokens),per_request=sorted(set(map(int,data.num_scheduled_tokens))),
                history=sorted(set(map(int,data.num_computed_tokens_np)))))
        return data
