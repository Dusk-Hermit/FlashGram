"""FlashGram's native 2 KiB reader at four model lookup boundaries, for eager acceptance."""
import os

import torch
from vllm.distributed import get_tp_group
from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

import provider
from engram_attach.runtime import Controller
from engram_attach.config import load_config

from ssd_rows import Rows, bf16_values, stores, task


def install_hy(cap):
    from vllm.models.hy_v4_flash.common import engram as hy
    init = hy.FlashEngram.__init__
    alloc, norm = hy.FlashEmbedding.__init__, hy.lookup_norm

    def allocate(self, sizes, dim, dtype, cpu_offload):
        if cpu_offload or dtype != torch.bfloat16 or dim != 96:
            raise ValueError('expected HY BF16 dummy GPU configuration')
        alloc(self, sizes, dim, None, False)  # upstream zero-element table placeholder

    def attach(self, vllm_config, layout, layer_id, prefix):
        init(self, vllm_config, layout, layer_id, prefix)
        local = self.multi_head_embedding
        sizes = [n for order in layout.primes[layout.layer_ids.index(layer_id)] for n in order]
        check_sizes(layer_id, sizes)
        if local.embedding.weight.numel():
            raise ValueError('HY table remained resident')
        local.embedding.weight.flashgram_rows = Rows(layer_id, local.vocab_start, local.vocab_end,
                                                    'hy_bf16_96', cap*(local.head_end-local.head_start))

    def lookup(table, scales, ids, start, end, gamma, dtype):
        reader = table.flashgram_rows
        if (start,end) != (reader.lo,reader.hi) or scales is not None:
            raise ValueError('invalid HY lookup range or codec')
        data = bf16_values(reader.read(ids)).view(-1,96)
        slots = torch.arange(ids.numel(), device=ids.device, dtype=torch.int32).view_as(ids)
        return norm(data,None,slots,0,ids.numel(),gamma,dtype)

    hy.FlashEmbedding.__init__ = allocate
    hy.FlashEngram.__init__ = attach
    hy.lookup_norm = lookup


def check_sizes(block, sizes):
    if list(sizes) != task()['media']['blocks'][str(block)]['sizes']:
        raise ValueError(f'layout differs from model head geometry in block {block}')


def install_qwen(cap):
    from vllm.models.qwen4_exp.nvidia import ngram_embedding as q
    dev = q.Qwen4ExpPLEDeviceEmbedding
    original = q.Qwen4ExpNGramEmbedding.__init__

    def alloc(self, num_embeddings, embedding_dim, dtype):
        if dtype != torch.float8_e4m3fn or embedding_dim != 160:
            raise ValueError('expected FP8 PLE checkpoint')
        return torch.empty((0,embedding_dim),dtype=dtype)

    def attach(self,*args,**kwargs):
        original(self,*args,**kwargs)
        local = self.ngram_embedding
        if local.weight.numel() or local.etp_data_parallel_size != 1:
            raise ValueError('unexpected Qwen resident table or ETP')
        check_sizes(2,self.ngram_heads_vocab_sizes.tolist())
        part = local.shard_indices
        end = min(part.org_vocab_end_index, sum(task()['media']['blocks']['2']['sizes']))
        local.begin_head,local.end_head=0,self.ngram_heads
        if task()['backend']=='relay':
            import numpy as np
            from local23 import qwen
            ends=np.cumsum(task()['media']['blocks']['2']['sizes'])
            local.begin_head=int(np.searchsorted(ends,part.org_vocab_start_index,side='right'))
            local.end_head=int(np.searchsorted(ends,end,side='left'))+1
            q.ple_ngram_ids=qwen(local.begin_head,local.end_head)
        local.flashgram_rows = Rows(2,part.org_vocab_start_index,end,'qwen_fp8',cap*(local.end_head-local.begin_head))

    def forward(self, ids):
        raw = self.flashgram_rows.read(ids[:,self.begin_head:self.end_head])
        if self.end_head-self.begin_head!=ids.shape[1]:
            complete=raw.new_zeros((*ids.shape,160))
            complete[:,self.begin_head:self.end_head]=raw
            raw=complete
        # Convert E4M3 NaN encodings in the read-only timing image to zero.
        raw.masked_fill_((raw & 127)==127,0)
        x = raw.view(torch.float8_e4m3fn)
        return self._reduce_etp_embeddings(x) if self.reduce_results else x

    dev.allocate_embedding_weight = alloc
    dev.forward = forward
    q.Qwen4ExpNGramEmbedding.__init__ = attach


def install_deep(cap):
    from vllm.models.deepseek_v41.common import engram as ds
    if task()['backend']=='relay':
        from local23 import deep
        ds._hash_ids_kernel=deep(get_tp_group().rank_in_group)
    orig = ds.Engram._create_embedding
    def allocate(self):
        if self.packed_fp4 or self.cpu_offload or self.dim!=256 or self.block_size!=32:
            raise ValueError('expected FP8 DeepSeek Engram with eight external scales')
        return (torch.empty((0,256),dtype=torch.float8_e4m3fn),
                torch.full((self.part_num_embeddings,8),127,dtype=torch.uint8))

    def attach(self,layout,layer_hash_index):
        b=layout.layer_ids[layer_hash_index]+1
        check_sizes(b,[n for order in layout.primes[layer_hash_index] for n in order])
        local=orig(self,layout,layer_hash_index)
        local.weight_scale_inv.dummy_weight_value=127
        local.flashgram_rows=Rows(b,local.vocab_start_idx,local.vocab_end_idx,
                                  'deepseek_fp8_external',cap*(local.part_n_hash_cols))
        return local

    def lookup(self,indices,out,background=False):
        ids=indices[:,self.head_start:self.head_start+self.part_n_hash_cols]
        raw=self.flashgram_rows.read(ids)
        raw.masked_fill_((raw & 127)==127,0)
        start=self.vocab_start_idx
        scales=self.weight_scale_inv[(ids-start).clamp(0,self.part_num_embeddings-1).long()]
        if out.dtype==torch.uint8:
            out[...,:256].copy_(raw)
            out[...,256:].copy_(scales)
        else:
            f=(scales.to(torch.int32)<<23).view(torch.float32)
            out.copy_((raw.view(torch.float8_e4m3fn).float().reshape(*ids.shape,8,32)*f.unsqueeze(-1)).flatten(-2))

    ds.ParallelEngramEmbedding._allocate_weights=allocate
    ds.Engram._create_embedding=attach
    ds.ParallelEngramEmbedding.lookup=lookup


class GenericStore:
    adapter = developer = table = None
    def __init__(self,spec,directory,seed,rank,tp,max_tokens,device,media,shared,layouts):
        import numpy as np
        provider._shared=shared
        self.h0,self.h1=rank*len(spec.sizes)//tp,(rank+1)*len(spec.sizes)//tp
        bounds=np.cumsum((0,)+spec.sizes)
        check_sizes(spec.block,spec.sizes)
        self.rows=Rows(spec.block,int(bounds[self.h0]),int(bounds[self.h1]),'engram_bf16_80',
                       max_tokens*(self.h1-self.h0))
    def start(self,ids,phases):
        self.data=bf16_values(self.rows.read(ids)).flatten(1)
    def take(self):
        value,self.data=self.data,None
        return value
    def close(self):
        self.rows.p.close()


class InjectRunner(GPUModelRunner):
    controller=None
    def load_model(self,*args,**kw):
        from engram_attach import runtime
        runtime.Store=GenericStore
        result=super().load_model(*args,**kw)
        settings=load_config(os.environ['ENGRAM_ATTACH_CONFIG'])
        self.controller=Controller(self.get_model().model,settings,self,get_tp_group())
        return result
    def prepare_inputs(self,scheduler_output,*args,**kw):
        batch=super().prepare_inputs(scheduler_output,*args,**kw)
        self.controller.prepare(batch,self.req_states,scheduler_output)
        return batch
    def execute_model(self,*args,**kw):
        try:
            result=super().execute_model(*args,**kw)
            self.controller.complete()
            return result
        finally:
            self.controller.step=None


class SSDWorker(Worker):
    def _make_model_runner(self):
        if task()['family']=='generic':
            return InjectRunner(self.vllm_config,self.device)
        return super()._make_model_runner()

    def load_model(self,*args,**kw):
        import vllm
        if vllm.__version__!='0.35.0rc2' or self.vllm_config.speculative_config is not None:
            raise RuntimeError('unexpected framework version or speculation')
        family=task()['family']
        os.environ['ENGRAM_IO_RANK']=str(get_tp_group().rank_in_group)
        if family!='generic':
            {'hy':install_hy,'deepseek':install_deep,'qwen':install_qwen}[family](
                self.vllm_config.scheduler_config.max_num_batched_tokens)
        try:
            return super().load_model(*args,**kw)
        except BaseException:
            self._close_ssd()
            raise

    def compile_or_warm_up_model(self):
        if task()['family']=='generic' and task()['blocks']:
            with self.model_runner.controller.framework_warmup():
                return super().compile_or_warm_up_model()
        return super().compile_or_warm_up_model()

    def ssd_proof(self,reset=False):
        torch.cuda.synchronize()
        rows={}
        for b,s in stores.items():
            if reset:
                s.p.reset_startup()
                s.p.totals.zero_()
                s.p.front_reads.zero_()
            counts=list(map(int,s.p.totals.tolist()))
            front=int(s.p.front_reads.item())
            rows[str(b)]=dict(counts=counts,front=front,tail=counts[2]-front,oracle=s.meta['sample_rows'],
                              oracle_zones=s.meta['oracle_zones'],engine=s.meta['native_engine'],
                              index_ptr=s.p.compact_index.meta.data_ptr())
        tables=[]
        for name,m in self.model_runner.get_model().named_modules():
            if hasattr(m,'flashgram_rows') and isinstance(getattr(m,'weight',None),torch.Tensor):
                tables.append((name,m.weight.numel()))
            elif type(m).__name__=='FlashEmbedding':
                tables.append((name,m.embedding.weight.numel()))
        expected=0 if task()['family']=='generic' else len(stores)
        if len(tables)!=expected or any(n for _,n in tables):
            raise RuntimeError(f'SSD lookup left resident table parameters: {tables}')
        if reset:
            provider._shared.reset_stream_profile()
            io={}
        else:
            records=provider._shared.stream_snapshot()['records']
            io=dict(submitted=sum(r['submitted'] for r in records),completed=sum(r['completed'] for r in records),
                    distinct_sms=any(len({q['smid'] for q in r['queues'] if q['submitted']})==2 for r in records))
        return dict(rank=get_tp_group().rank_in_group,blocks=rows,transport=io,resident_table_elements=sum(n for _,n in tables))

    def _close_ssd(self):
        if not stores and provider._shared is None:
            return
        torch.cuda.synchronize()
        controller=getattr(self.model_runner,'controller',None)
        if controller is not None:
            controller.close()
        else:
            for s in stores.values():
                s.p.close()
            if provider._shared is not None:
                provider._shared.close()
                provider._shared.green_resource.close()
        provider._shared=None
        provider._shared_layouts.clear()
        stores.clear()

    def shutdown(self):
        try:
            self._close_ssd()
        finally:
            super().shutdown()
