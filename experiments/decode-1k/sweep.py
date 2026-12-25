from pathlib import Path
import hashlib, json, math, os, random, statistics, sys, time, traceback

HERE=Path(__file__).resolve().parent
from sizes import grid,LIMITS,H,CAP,N,BUDGET,scan

def save(path,obj):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def model_config(job,family,cap):
    dest=job/'model'
    dest.mkdir()
    if family=='small':
        base=json.loads((HERE/'qwen4b.json').read_text())
        cfg=base['config']
        source=base['model']+'@'+base['revision']
        native=32768
    else:
        ck=Path(os.environ['ENGRAM_ASSETS'])/'models'/'Qwen3.8-Flash-Next-BF16-FP8PLE'
        cfg=json.loads((ck/'config.json').read_bytes())
        source=str(ck)
        native=262144
        for p in ck.iterdir():
            if p.is_file() and p.name!='config.json' and p.suffix in ('.model','.jinja','.txt','.json','.py'):
                (dest/p.name).symlink_to(p.resolve())
    text=cfg.get('text_config',cfg)
    limit=text['max_position_embeddings']
    if family=='small':
        # A single frozen position encoding throughout the sweep. Only extend
        # the position-cache bound for synthetic timing, never modify the checkpoint.
        text['max_position_embeddings']=max(limit,cap)
    else:
        assert limit>=cap and text.get('ple_embedding_dtype') in (None,'float8_e4m3fn')
        text['ple_embedding_dtype']='float8_e4m3fn'
    save(dest/'config.json',cfg)
    return dict(source=source,native=native,original_position_limit=limit,
                config_sha256=hashlib.sha256((dest/'config.json').read_bytes()).hexdigest(),
                position_limit=text['max_position_embeddings'],depth=text['num_hidden_layers'],
                extension='synthetic position bound only, RoPE unchanged' if limit<cap else None)

def engine_options(job,family):
    BATCHES=grid(family)
    opts=dict(model=str(job/'model'),load_format='dummy',dtype='bfloat16',skip_tokenizer_init=True,
        seed=17,language_model_only=True,worker_cls='decode_meter.MeterWorker',
        # rc2 decides on parallel spawn before resolving automatic NUMA binding.
        # Prevent worker threads from swapping the shared Python executable.
        distributed_executor_backend='mp',tensor_parallel_size=8,numa_bind=False,
        enable_chunked_prefill=True,max_num_batched_tokens=BUDGET,max_num_seqs=max(BATCHES),
        max_model_len=CAP,gpu_memory_utilization=.96,enable_prefix_caching=True,
        async_scheduling=False,speculative_config=None,generation_config='vllm',disable_log_stats=True,
        compilation_config=dict(mode=0,cudagraph_mode='FULL_DECODE_ONLY',
            decode_cudagraph_capture_request_sizes=list(BATCHES),
            max_decode_cudagraph_capture_tokens=max(BATCHES)))
    if family=='flash':
        opts['engram_config']=dict(cpu_offload=False,disk_offload=False,
            dp_shared_memory=False,embedding_across_dp=False)
    return opts

def pool_info(cfg,sch):
    groups=[]
    for group in sch.kv_cache_config.kv_cache_groups:
        cls=group.manager_cls
        n=cls.max_allocated_blocks_per_request(group.manager_config,group.block_size,group.dcp_sharded,cfg)
        groups.append(dict(kind=cls.__name__,layers=len(group.layer_names),block_tokens=group.block_size,
                           per_request=int(n),page_size=group.page_size_bytes))
    mgr=sch.kv_cache_manager
    free=mgr.block_pool.get_num_free_blocks()
    reserve=mgr.watermark_blocks
    per=sum(x['per_request'] for x in groups)
    return dict(groups=groups,total=sch.kv_cache_config.num_blocks,free=free,reserve=reserve,
                per_request=per,conservative_estimate=(free-reserve)//per)

def private_blocks(mgr,keys):
    seen=set()
    null=mgr.block_pool.null_block.block_id
    for k in keys:
        actual={b for group in mgr.get_block_ids(k) for b in group if b!=null}
        if not actual or seen.intersection(actual):
            raise RuntimeError('empty KV or shared live block between independent histories')
        seen.update(actual)
    return len(seen)

def validate_step(out,keys,h):
    jobs=out.num_scheduled_tokens
    cached=out.scheduled_cached_reqs
    b=len(keys)
    if (out.scheduled_new_reqs or set(jobs)!=set(keys) or set(jobs.values())!={1}
            or out.total_num_scheduled_tokens!=b or set(cached.req_ids)!=set(keys)
            or len(cached.req_ids)!=b or len(cached.num_computed_tokens)!=b
            or set(cached.num_computed_tokens)!={h}):
        raise RuntimeError(f'Not an exact B{b} decode at H{h}: new={len(out.scheduled_new_reqs)}, '
                           f'cached={len(cached.req_ids)}, tokens={out.total_num_scheduled_tokens}, '
                           f'history={sorted(set(cached.num_computed_tokens))}')

def collect(rows,b,h,tp):
    rows=sorted(rows,key=lambda x:x['rank'])
    if [r['rank'] for r in rows]!=list(range(tp)):raise ValueError('incomplete TP group')
    want=dict(batch=b,tokens=b,padded=b,padded_reqs=b,prefill=False,drafts=0,per_request=[1],history=[h])
    for r in rows:
        if (r['shapes']!=[want] or r['graphs']!=[[b,b,1]] or
            not (0<r['block0_ms']<=r['forward_ms']<math.inf)):
            raise ValueError(f'not exact full-graph Layer 0 timing: {r}')
    return dict(shape=want,graph=rows[0]['graphs'][0],
                **{k:max(r[k] for r in rows) for k in ['block0_ms','forward_ms']},
                **{k+'_ranks':[r[k] for r in rows] for k in ['block0_ms','forward_ms']})

def histories(n):
    from array import array
    rng=random.Random(20261215)
    initial=rng.sample(range(1000,32000),n)
    prompts=[]
    digest=hashlib.sha256()
    for i in range(n):
        ids=rng.choices(range(1000,32000),k=H)
        ids[0]=initial[i]
        digest.update(array('I',ids).tobytes())
        prompts.append(ids)
    return prompts,digest.hexdigest()

class Capacity(Exception):
    """Only an observed KV allocation refusal can produce this result."""

def exercise(engine,sch,prompts,b,label,seed_only=False,tick=lambda *_:None,exact=True):
    from vllm import SamplingParams
    if engine.has_unfinished_requests() or sch.requests:raise RuntimeError('previous batch still live')
    params=SamplingParams(temperature=0,max_tokens=1 if seed_only else 2,detokenize=False,ignore_eos=True)
    start=time.monotonic()
    keys=[engine.add_request(label+'-'+str(i),{'type':'token','prompt_token_ids':prompts[i]},params)
          for i in range(b)]
    if len(set(keys))!=b:raise ValueError('duplicated ids')
    # Observe actual prefix hits at admission, without changing scheduler decisions.
    schedule=sch.schedule
    hits={}
    scheduled=0
    done=0
    steps=0
    def track(*args,**kw):
        nonlocal scheduled
        output=schedule(*args,**kw)
        for req in output.scheduled_new_reqs:
            if req.req_id in hits:raise RuntimeError('readmitted during preparation')
            hits[req.req_id]=int(req.num_computed_tokens)
        scheduled+=output.total_num_scheduled_tokens
        return output
    mgr=sch.kv_cache_manager
    refused=[]
    allocate=mgr.allocate_slots
    def observe(*args,**kwargs):
        result=allocate(*args,**kwargs)
        if result is None:
            refused.append(mgr.block_pool.get_num_free_blocks())
        return result
    def reject(reason):
        if not refused:
            raise RuntimeError(f'{reason} without KV refusal at B{b}')
        raise Capacity(dict(stage=reason,ready=done,requested=b,refusals=len(refused),
                            free_at_refusal=refused[-1]))
    mgr.allocate_slots=observe
    sch.schedule=track
    held={}
    try:
        while done<b:
            prev=scheduled
            outs=engine.step()
            steps+=1
            if not seed_only and any(req.num_preemptions for req in sch.requests.values()):
                reject('preempted_during_prep')
            if scheduled==prev and not seed_only:
                reject('kv_admission_stalled')
            if seed_only:
                done+=sum(int(x.finished) for x in outs)
            else:
                # Hold only the requests already past prefill, leaving KV live.
                for key in keys:
                    s=sch.requests.get(key)
                    if s is None or s.num_preemptions:raise RuntimeError('request lost or preempted')
                    if s.num_output_tokens:
                        if s.num_output_tokens!=1 or s.num_computed_tokens!=H:
                            raise RuntimeError(f'unexpected prefill boundary {s.num_computed_tokens}')
                        if key not in held:
                            held[key]=s.next_decode_eligible_step
                            s.next_decode_eligible_step=sys.maxsize
                done=len(held)
            if scheduled<=prev or scheduled>b*H:raise RuntimeError(f'KV preparation stalled at {done}/{b}')
            if steps%16==0 or done==b:tick(done,b,steps)
    finally:
        mgr.allocate_slots=allocate
        sch.schedule=schedule
        for key,v in held.items():
            if key in sch.requests:sch.requests[key].next_decode_eligible_step=v
    if set(hits)!=set(keys) or scheduled+sum(hits.values())!=b*H:
        raise ValueError(f'prefill accounting: {len(hits)} admissions, {scheduled} new, {sum(hits.values())} cached')
    info=dict(prep_s=round(time.monotonic()-start,4),steps=steps,cached_tokens=sum(hits.values()),
              min_cached=min(hits.values()),max_cached=max(hits.values()),prefill_tokens=scheduled)
    if seed_only:return info
    mgr=sch.kv_cache_manager
    info.update(private_blocks=private_blocks(mgr,keys),free_blocks=mgr.block_pool.get_num_free_blocks())
    observed=[]
    refused.clear()
    def check(*args,**kw):
        out=schedule(*args,**kw)
        observed.append(out)
        info['free_at_decode']=mgr.block_pool.get_num_free_blocks()
        return out
    engine.collective_rpc('meter_begin',args=(b,H))
    mgr.allocate_slots=observe
    sch.schedule=check
    try:
        t=time.perf_counter_ns()
        outs=engine.step()
        info['step_ms']=(time.perf_counter_ns()-t)/1e6
    finally:
        sch.schedule=schedule
        mgr.allocate_slots=allocate
    rows=engine.collective_rpc('meter_end')
    if len(observed)!=1:raise RuntimeError('decode split over scheduler steps')
    if observed[0].total_num_scheduled_tokens!=b and refused:
        reject('kv_preemption_at_decode')
    validate_step(observed[0],keys,H)
    if (len(outs)!=b or any(not o.finished or len(o.outputs[0].token_ids)!=2 for o in outs)
            or engine.has_unfinished_requests() or sch.requests):
        raise RuntimeError('unexpected output after one decode')
    if exact:
        info.update(collect(rows,b,H,8))
    else:
        # The logical batch is exact, but a larger captured graph may be
        # used for the boundary search. Never publish it as a timing point.
        if sorted(r['rank'] for r in rows)!=list(range(8)):
            raise RuntimeError('incomplete boundary TP group')
        for r in rows:
            if len(r['shapes'])!=1:raise RuntimeError('unexpected boundary forward count')
            shape=r['shapes'][0]
            if (shape['batch']!=b or shape['tokens']!=b or shape['history']!=[H] or
                shape['per_request']!=[1] or shape['prefill'] or shape['drafts']):
                raise RuntimeError(f'invalid boundary shape: {shape}')
        info.pop('step_ms')
        info['shape']=rows[0]['shapes'][0]
        info['graph']=rows[0]['graphs']
    return info

def measure(job,family):
    out=job/'result.json'
    os.environ['FG_MODEL']=family
    report=dict(family=family,status='starting',cases=[],history=H,tp=8)
    save(out,report)
    engine=None
    try:
        import vllm,torch,transformers
        from vllm import EngineArgs
        from vllm.v1.engine.llm_engine import LLMEngine
        from vllm._version import __commit_id__
        report['runtime']=dict(python=sys.executable,vllm=vllm.__version__,commit=__commit_id__,
            module=vllm.__file__,torch=str(torch.__version__),transformers=transformers.__version__,
            meter=str(HERE/'decode_meter.py'))
        if (vllm.__version__!='0.35.0rc2' or not __commit_id__.lstrip('g').startswith('c16520179')
                or not Path(vllm.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())):
            raise RuntimeError('unexpected vLLM build')
        model=model_config(job,family,CAP)
        opts=engine_options(job,family)
        report.update(model=model,engine=opts)
        save(out,report)
        engine=LLMEngine.from_engine_args(EngineArgs(**opts))
        cfg=engine.vllm_config
        report['numa_bind_effective']=cfg.parallel_config.numa_bind
        if cfg.parallel_config.numa_bind is not False:
            raise RuntimeError('Expected NUMA wrapper disabled for concurrent TP worker spawn')
        core=engine.engine_core.engine_core
        sch=core.scheduler
        if (core.batch_queue_size!=1 or not cfg.cache_config.enable_prefix_caching or
            cfg.speculative_config is not None or cfg.scheduler_config.async_scheduling):
            raise RuntimeError('expected synchronous scheduler, prefix caching on, no speculation')
        workers=sorted(engine.collective_rpc('meter_init'),key=lambda x:x['rank'])
        report['workers']=workers
        pool=pool_info(cfg,sch)
        report['pool']=pool
        if ([w['rank'] for w in workers]!=list(range(8)) or
            any(w['layers']!=model['depth'] or w['blocks']!=pool['total'] or
                w['max_model_len']!=CAP or w['budget']!=BUDGET for w in workers)):
            raise RuntimeError('worker configuration mismatch')
        limit=LIMITS[family]
        graphs=sorted(set.intersection(*(set(w['graph_sizes']) for w in workers)))
        if not set(grid(family))<=set(graphs):
            raise RuntimeError(f'missing exact CUDA graphs: {set(grid(family))-set(graphs)}')
        # Prepare independent histories in advance. Eviction is allowed between
        # trials; no prefill work is included in the measured decode step.
        count=limit
        prompts,digest=histories(count)
        report.update(status='running',progress='prepare',bank_size=count,bank_digest=digest,
                      bank_seed=20261215,unique_first_tokens=len(set(p[0] for p in prompts)),
                      exact_graph_sizes=graphs,capacity_probes=[])
        save(out,report)
        def tick(done,b,steps):
            report['prep_progress']=[done,b,steps]
            save(out,report)
        report['bank']=exercise(engine,sch,prompts[::-1],count,'bank',True,tick)
        report['bank']['reverse_admission']=True
        def guess():
            return report.get('estimated_from_last_observation')
        def trial(b,exact):
            case=dict(batch=b,status='running',samples=[],exact_graph=exact)
            report['cases' if exact else 'capacity_probes'].append(case)
            for rep in range(N+1 if exact else 1):
                report['progress']=f'B{b} '+('capacity only' if not exact else 'warmup' if not rep else f'{rep}/{N}')
                report.pop('prep_progress',None)
                save(out,report)
                reverse=family=='flash' and rep%2==1
                cohort=prompts[:b][::-1] if reverse else prompts[:b]
                try:
                    result=exercise(engine,sch,cohort,b,f'b{b}-r{rep}',tick=tick,exact=exact)
                except Capacity as e:
                    active=list(sch.requests)
                    if active:engine.abort_request(active,internal=True)
                    if engine.has_unfinished_requests() or sch.requests or sch.kv_cache_manager.block_pool.get_num_free_blocks()!=pool['free']:
                        raise RuntimeError('failed to release trial requests')
                    case.update(status='kv_not_fit',capacity=e.args[0],failed_rep=rep)
                    save(out,report)
                    return False
                result['reverse_admission']=reverse
                if not exact:
                    case.update(status='capacity_pass',observation=result)
                    save(out,report)
                    return True
                if rep:case['samples'].append(result)
                else:case['warmup']=result
                save(out,report)
            means={k:statistics.mean(t[k] for t in case['samples']) for k in
                   ('step_ms','forward_ms','block0_ms','cached_tokens','prefill_tokens')}
            means.update(raw_miops=16*b/(1000*means['block0_ms']),apc_fraction=means['cached_tokens']/(H*b))
            live=max(pool['free']-min(t['free_at_decode'],t['free_blocks']) for t in case['samples'])
            report['estimated_from_last_observation']=pool['free']*b//max(1,live)
            case.update(status='pass',mean=means,peak_live_blocks=live)
            save(out,report)
            return True
        boundary=scan(limit,graphs,trial,guess)
        boundary['largest_timed']=max(c['batch'] for c in report['cases'] if c['status']=='pass')
        report.update(progress='complete',boundary=boundary,
                      status='capacity_limited' if boundary['first_not_fit'] else 'pass')
    except BaseException:
        report.update(status='failed',error=traceback.format_exc())
        for c in report['cases']+report.get('capacity_probes',[]):
            if c['status']=='running':c['status']='failed'
        raise
    finally:
        save(out,report)
        if engine is not None:engine.engine_core.shutdown()

if __name__=='__main__':measure(Path(sys.argv[1]),sys.argv[2])
