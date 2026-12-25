"""Graph-safe in-place lookup boundaries for the four text backbones."""
import os
from collections import Counter
import torch
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture,eager_break_during_capture
from vllm.distributed import get_tp_group
from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
import timing5
import provider, ssd_worker as smoke
from ssd_rows import Rows,stores,task
from functools import lru_cache
task=lru_cache(maxsize=1)(task)
from engram_attach import runtime
from engram_attach.storage import Store as ResidentStore

phase='warmup'
actual_tokens=None
graphs=Counter()
phase_samples={}
original_replay=BreakableCUDAGraphCapture.replay


def replay(self):
    if self.num_graphs:
        graphs[phase]+=1
        timing5.graph()
    return original_replay(self)


class TimedRunner(GPUModelRunner):
    def prepare_inputs(self,*args,**kwargs):
        global phase,actual_tokens
        batch=super().prepare_inputs(*args,**kwargs)
        import numpy as np
        lengths=self.req_states.prompt_len.np[batch.idx_mapping_np[:batch.num_reqs]]
        pre=np.minimum(batch.num_scheduled_tokens,np.maximum(0,lengths-batch.num_computed_tokens_np))
        actual_tokens=batch.num_tokens
        n=int(pre.sum())
        phase='prefill' if n==batch.num_tokens else ('mixed' if n else 'decode')
        timing5.schedule(phase,batch)
        return batch


class AttachedRunner(smoke.InjectRunner,TimedRunner):
    def load_model(self,*args,**kwargs):
        result=GPUModelRunner.load_model(self,*args,**kwargs)
        runtime.Store=ResidentStore if task()['backend']=='hbm' else StagedGenericStore
        self.controller=runtime.Controller(self.get_model().model,smoke.load_config(os.environ['ENGRAM_ATTACH_CONFIG']),
                                          self,get_tp_group())
        return result


class StagedRows(Rows):
    def __init__(self,b,lo,hi,fmt,capacity):
        super().__init__(b,lo,hi,fmt,capacity)
        self.block=b
        self.raw=torch.empty((capacity,self.p.record_bytes),device=self.p.device,dtype=torch.uint8)
        self.consumed=torch.cuda.Event()
        self.done=torch.cuda.Event()
        self.began=torch.cuda.Event()
        self.request=None
        self.started=False
        self.successor=None
        self.defer=task()['prefetch']=='on_demand'

    def post(self,ids):
        if self.request is not None:raise RuntimeError('unconsumed Engram prefetch')
        self.request=ids
        if not self.defer:self.launch()

    def launch(self):
        if getattr(self.io,'host_completion_required',False) and torch.cuda.is_current_stream_capturing():
            raise RuntimeError('cuFile must execute outside CUDA Graph capture')
        ids=self.request
        n=ids.numel()
        if n>len(self.raw):raise ValueError('planner capacity exceeded')
        self.stream.wait_stream(torch.cuda.current_stream())
        self.stream.wait_event(self.consumed)
        with torch.cuda.stream(self.stream):
            stream=self.stream.cuda_stream
            p=self.p
            if getattr(self,'phase_bank',None) and phase in self.phase_bank:
                p.totals,p.front_reads=self.phase_bank[phase]
                self.steps[phase]+=1
            gds_track=getattr(self,'cufile_phase',None) is not None and getattr(self.io,'host_completion_required',False)
            if gds_track:
                initial=self.io.stats()[0]
            if p.profile_capacity:
                p.profile_begin(stream)
                p.profile_mark('hashed',stream)
                self.began.record(self.stream)
                if self.block==2:timing5.mark()
                phases=phase_samples.setdefault(self.block,[])
                if len(phases)<p.profile_capacity:phases.append(phase)
            rows=ids.long().reshape(-1).contiguous().clone()
            if actual_tokens is not None and ids.shape[0]>actual_tokens:
                rows.view_as(ids)[actual_tokens:].fill_(-1)
            p.mask_ownership(rows.data_ptr(),n,self.lo,self.hi,stream=stream)
            count=torch.full((1,),n,dtype=torch.int32,device=ids.device)
            p.submit_device(rows.data_ptr(),count.data_ptr(),self.io,stream=stream,output=self.raw.data_ptr(),
                            references=n,raw_output=True)
            p.assert_success_device(stream=stream)
            p.profile_mark('ready',stream)
            self.done.record(self.stream)
            if gds_track:
                final=self.io.stats()[0]
                delta=[final[name]-initial[name] for name in ('commands','bytes','batches')]
                acc=self.cufile_phase.setdefault(phase,[0,0,0])
                for i,val in enumerate(delta):acc[i]+=val
                if p.profile_capacity and self.block==2 and timing5.target():self.cufile_step=delta
            ids.record_stream(self.stream)
        self.started=True

    @eager_break_during_capture
    def finish(self,out):
        if self.request is None:raise RuntimeError('missing prefetched IDs')
        if not self.started:self.launch()
        current=torch.cuda.current_stream()
        if self.p.profile_capacity:current.wait_event(self.began)
        self.p.profile_mark('need',current.cuda_stream)
        sample=False
        if hasattr(self,'wait_samples') and phase in self.phase_bank:
            self.issued+=1
            sample=self.issued%32==1 and len(self.wait_samples)<1024
        if sample:
            start=torch.cuda.Event(enable_timing=True)
            end=torch.cuda.Event(enable_timing=True)
            start.record(current)
        current.wait_event(self.done)
        if sample:
            end.record(current)
            self.wait_samples.append((phase,start,end))
        out.copy_(self.raw[:self.request.numel()].view_as(out))
        self.consumed.record(current)
        self.request=None
        self.started=False
        if self.successor is not None:
            self.successor()
            self.successor=None

    def read(self,ids):
        out=torch.empty((*ids.shape,self.p.record_bytes),dtype=torch.uint8,device=ids.device)
        self.finish(out)
        return out


class StagedGenericStore(smoke.GenericStore):
    def start(self,ids,phases):
        self.ids=ids
        self.rows.post(ids)
    def take(self):
        raw=self.rows.read(self.ids)
        return smoke.bf16_values(raw).flatten(1)
    def close(self):
        if task()['backend'] in ('relay','gds'):self.rows.io.close()
        super().close()


def attach_prefetch(f):
    if f=='qwen':
        from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpPLEDeviceEmbedding as E
        E.supports_prefetch=True
        @eager_break_during_capture
        def start(self,ids):
            self.flashgram_rows.post(ids[:,self.begin_head:self.end_head])
        def finish(self,total_tokens):
            r=self.flashgram_rows
            heads=len(task()['media']['blocks']['2']['sizes'])
            out=torch.empty((total_tokens,heads,160),device=r.raw.device,dtype=torch.uint8)
            if self.end_head-self.begin_head!=heads:out.zero_()
            r.finish(out[:,self.begin_head:self.end_head])
            out.masked_fill_((out & 127)==127,0)
            values=out.view(torch.float8_e4m3fn)
            if self.reduce_results:values=self._reduce_etp_embeddings(values)
            return values.flatten(-2)
        E.start_prefetch=start
        E.finalize_prefetch=finish
    if f=='deepseek':
        from vllm.models.deepseek_v41.common.engram import Engram
        ready=Engram._ready_rows
        @eager_break_during_capture
        def post(self,ids):
            r=self.embed_tokens.flashgram_rows
            local=self.embed_tokens
            self.flashgram_hashes=ids
            if self.layer_hash_index==0:r.post(ids[:,local.head_start:local.head_start+local.part_n_hash_cols])
            else:
                prev=stores[task()['blocks'][self.layer_hash_index-1]]
                prev.successor=lambda:r.post(ids[:,local.head_start:local.head_start+local.part_n_hash_cols])
        @eager_break_during_capture
        def fill(self,out):
            self.embed_tokens.lookup(self.flashgram_hashes,out)
        def consume(self,num_tokens):
            fill(self,self.staged_rows[:num_tokens])
            return ready(self,num_tokens)
        Engram.prepare_embeddings=post
        Engram._ready_rows=consume
    if f=='hy':
        from vllm.models.hy_v4_flash.common.engram import FlashNgramHashState
        orig=FlashNgramHashState.prepare_hashes_with_output
        @eager_break_during_capture
        def post(self,input_ids,lookback,layer_name,output):
            orig(self,input_ids,lookback,layer_name,output)
            blocks=task()['blocks']
            for i,b in enumerate(blocks):
                r=stores[b]
                from vllm.models.hy_v4_flash.common.engram import head_range
                sizes=[n for order in self.layout.primes[i] for n in order]
                h0,h1=head_range(sizes,get_tp_group().world_size,get_tp_group().rank_in_group)
                ids=output[i,:,h0:h1]
                if i==0:r.post(ids)
                else:stores[blocks[i-1]].successor=lambda r=r,ids=ids:r.post(ids)
        FlashNgramHashState.prepare_hashes_with_output=post


class FormalWorker(smoke.SSDWorker):
    def __init__(self,*args,**kwargs):
        if task()['backend']=='gds':
            import local_route
            local_route.bind(kwargs['rank'],kwargs['local_rank'])
        super().__init__(*args,**kwargs)

    def _make_model_runner(self):
        cls=AttachedRunner if task()['family']=='generic' and task()['blocks'] else TimedRunner
        return cls(self.vllm_config,self.device)

    def load_model(self,*a,**kw):
        import vllm
        t=task()
        assert vllm.__version__=='0.35.0rc2' and self.vllm_config.speculative_config is None
        assert self.vllm_config.scheduler_config.max_num_seqs == max(t['scan_concurrencies'])
        assert self.vllm_config.cache_config.enable_prefix_caching is True
        assert self.vllm_config.model_config.enable_trace_replay and not self.vllm_config.model_config.enforce_eager
        os.environ['ENGRAM_IO_RANK']=str(get_tp_group().rank_in_group)
        BreakableCUDAGraphCapture.replay=replay
        smoke.Rows=StagedRows
        if t['backend']!='hbm' and t['family']!='generic':
            {'qwen':smoke.install_qwen,'deepseek':smoke.install_deep,'hy':smoke.install_hy}[t['family']](
                self.vllm_config.scheduler_config.max_num_batched_tokens)
            attach_prefetch(t['family'])
        result=Worker.load_model(self,*a,**kw)
        import worker23
        with torch.inference_mode():
            self.weight_checks=worker23.check(self,t)
        if t["profile"]:timing5.attach(self)
        return result

    def gate_state(self,reset=False):
        from protocol import stage_summary
        data=self.chapter_state(reset)
        if task()["profile"]:timing5.collect(data,reset,task()["history"])
        for unit in data['units']:
            if 'timeline' in unit:
                stats=stage_summary([dict(rank=data['rank'],units=[unit])])[0]['milliseconds']
                unit['measured_phases']=[k for k,v in stats.items() if v.get('prefetch..ready',{}).get('n',0)>0]
                del unit['timeline']
        if task()['profile']:data['capacity']=timing5.capacity(self)
        return data

    def chapter_state(self,reset=False):
        t=task()
        torch.cuda.synchronize()
        units=[]
        if reset:
            graphs.clear()
            phase_samples.clear()
            if t['family']=='generic' and t['blocks']:self.model_runner.controller.reset_window()
        if t['backend']=='hbm':
            if t['family']=='generic':
                tables=[(b,u.store.table) for b,u in self.model_runner.controller.modules.items()] if t["blocks"] else []
            else:
                tables=[]
                for m in self.model_runner.get_model().modules():
                    if type(m).__name__ in ('Qwen4ExpPLEDeviceEmbedding','ParallelEngramEmbedding','FlashEmbedding'):
                        w=m.embedding.weight if type(m).__name__=='FlashEmbedding' else m.weight
                        tables.append((t['blocks'][len(tables)],w))
            for b,w in tables:
                if not w.is_cuda or w.numel()==0:raise RuntimeError('HBM baseline missing resident weights')
                units.append(dict(block=b,weight_bytes=w.numel()*w.element_size(),weight_ptr=w.data_ptr()))
        else:
            for b,r in stores.items():
                p=r.p
                if reset:
                    p.reset_startup();p.totals.zero_();p.front_reads.zero_()
                    if t['dynamic'] and p.cache_fingerprint()['resident_rows']:
                        raise ValueError('dynamic cache survived quiescent reset')
                    if p.profile_capacity:p.reset_profile()
                if not t['profile']:
                    if reset or not hasattr(r,'phase_bank'):
                        r.phase_bank={k:(torch.zeros_like(p.totals),torch.zeros_like(p.front_reads)) for k in ('prefill','decode','mixed')}
                        r.steps=Counter()
                        r.wait_samples=[]
                        r.issued=0
                    p.totals=sum(pair[0] for pair in r.phase_bank.values())
                    p.front_reads=sum(pair[1] for pair in r.phase_bank.values())
                unit=dict(block=b,scratch_ptr=r.raw.data_ptr(),counts=p.totals.tolist(),rank_allocation=p.memory_report(),layout=r.meta,
                          front_commands=p.front_reads.item(),index_ptr=p.compact_index.meta.data_ptr())
                if not t['profile']:
                    unit['phases']={k:[r.steps[k],*pair[0].tolist(),pair[1].item()] for k,pair in r.phase_bank.items()}
                    unit['wait_us']=[(stage,start.elapsed_time(end)*1000) for stage,start,end in r.wait_samples]
                if p.profile_capacity and not reset:
                    snap=p.profile_snapshot()
                    for row,label in zip(snap['records'],phase_samples.get(b,[]),strict=True):row['phase']=label
                    unit['timeline']=snap
                if t['backend']=='gds':
                    unit['cufile']=r.io.stats()[0]
                    if reset:
                        r.cufile_phase={}
                        r.cufile_step=None
                    else:
                        unit['cufile_phase']=r.cufile_phase
                        unit['cufile_step']=r.cufile_step
                units.append(unit)
        io=None
        if t['backend']=='native':
            if reset:provider._shared.reset_stream_profile()
            counters=[x.stream_snapshot()['totals'] for x in provider._shared.backend.bindings]
            io=dict(totals={k:sum(v[k] for v in counters) for k in counters[0]})
        if sorted(u['block'] for u in units)!=t['blocks']:raise ValueError('module coverage mismatch')
        if t['family']=='generic' and t['backend']!='hbm' and len({u['index_ptr'] for u in units})!=1:
            raise RuntimeError('injected blocks do not share the layout')
        kv=self.model_runner.kv_cache_config
        # In rc2 the device tensors describe views of one backing allocation.
        device_sizes = {tensor.size for tensor in kv.kv_cache_tensors if not tensor.host_resident}
        if len(device_sizes) > 1:
            raise ValueError(f'unexpected device KV backing sizes: {sorted(device_sizes)}')
        import local_route
        rank=get_tp_group().rank_in_group
        return dict(rank=rank,weight_checks=self.weight_checks,
                    local_route=local_route.evidence(rank,torch.cuda.current_device()) if t['backend']=='gds' else None,units=units,graph_replays=dict(graphs),native_transport=io,
                    kv_blocks=kv.num_blocks,kv_pool_bytes=next(iter(device_sizes), 0),
                    kv_group_block_tokens=[g.block_size for g in kv.kv_cache_groups],
                    allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())

    def _close_ssd(self):
        if task()['family']=='generic' and task()['backend']=='hbm':
            if getattr(self.model_runner,'controller',None):self.model_runner.controller.close()
            return
        if task()['backend'] in ('relay','gds') and task()['family']!='generic':
            torch.cuda.synchronize()
            for r in stores.values():r.io.close()
        super()._close_ssd()
