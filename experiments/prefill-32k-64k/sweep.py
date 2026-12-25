from pathlib import Path
import hashlib, json, math, os, random, statistics, sys, time, traceback

HERE=Path(__file__).resolve().parent
LENGTHS=[1<<i for i in range(7,17)]
BUDGETS=(32768,65536)
CAP=65537
N=4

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

def collect(rows,tp,length,depth,elapsed,budget):
    rows=sorted(rows,key=lambda row:row['rank'])
    if [x['rank'] for x in rows]!=list(range(tp)):raise ValueError('incomplete TP group')
    steps=rows[0]['steps']
    shape=[(s['start'],s['n']) for s in steps]
    want=[(i,min(length-i,budget)) for i in range(0,length,budget)]
    if shape!=want:raise ValueError(f'Expected {want}, observed {shape}')
    if not (elapsed>0 and math.isfinite(elapsed)):raise ValueError('bad wall time')
    for row in rows:
        if [(s['start'],s['n']) for s in row['steps']]!=want:raise ValueError('TP mismatch')
        for s in row['steps']:
            if not (s['padded']==s['n'] and s['segments']>0 and s.get('pw') and s.get('forward_ms',0)>0):
                raise ValueError(f'not exact piecewise graph: {s}')
    chunks=[max(x['steps'][i]['forward_ms'] for x in rows) for i in range(len(steps))]
    block0=None
    if len(steps)==1:
        for x in rows:
            if not 0<x['block0_ms']<=x['steps'][0]['forward_ms']:raise ValueError('invalid block0 events')
        block0=max(x['block0_ms'] for x in rows)
    return dict(e2e_ms=elapsed,forward_ms=sum(chunks),layer_ms=block0 if block0 is not None else elapsed/depth,
                block0_ms=block0,e2e_div_depth_ms=elapsed/depth,forward_div_depth_ms=sum(chunks)/depth,
                peak_allocated_bytes_by_rank=[x['peak_allocated_bytes'] for x in rows],
                peak_reserved_bytes_by_rank=[x['peak_reserved_bytes'] for x in rows],
                chunk_tokens=[s['n'] for s in steps],chunk_forward_ms=chunks,
                segments_by_rank=[[s['segments'] for s in x['steps']] for x in rows],
                block0_by_rank_ms=[x['block0_ms'] for x in rows],
                forward_by_rank_ms=[[s['forward_ms'] for s in x['steps']] for x in rows])

def measure(job,family,tp=8,lengths=LENGTHS,budget=BUDGETS[0],cap=CAP,reps=N,mem=.90):
    os.environ['FG_MODEL']=family
    out=job/'result.json'
    report=dict(family=family,budget=budget,status='starting',cases=[],tp=tp)
    assert budget in BUDGETS
    save(out,report)
    engine=None
    try:
        import vllm,torch,transformers
        from vllm import EngineArgs,SamplingParams
        from vllm.v1.engine.llm_engine import LLMEngine
        from vllm._version import __commit_id__
        report.update(runtime=dict(python=sys.executable,vllm=vllm.__version__,commit=__commit_id__,module=vllm.__file__,
                        torch=str(torch.__version__),transformers=transformers.__version__,meter=str(HERE/'prefill_meter.py')))
        assert vllm.__version__=='0.35.0rc2' and __commit_id__.lstrip('g').startswith('c16520179')
        cfg=model_config(job,family,cap)
        graph=dict(mode=3,backend='inductor',cudagraph_mode='PIECEWISE',use_breakable_cudagraph=True,
                   prefill_cudagraph_capture_token_sizes=sorted({min(n,budget) for n in lengths}))
        opts=dict(model=str(job/'model'),load_format='dummy',dtype='bfloat16',skip_tokenizer_init=True,
                  seed=17,language_model_only=True,worker_cls='prefill_meter.MeterWorker',
                  tensor_parallel_size=tp,distributed_executor_backend='mp',
                  enable_chunked_prefill=True,max_num_batched_tokens=budget,max_num_seqs=1,
                  max_model_len=cap,gpu_memory_utilization=mem,enable_prefix_caching=False,
                  async_scheduling=False,speculative_config=None,compilation_config=graph,
                  generation_config='vllm',disable_log_stats=True)
        if family=='flash':opts['engram_config']=dict(cpu_offload=False,disk_offload=False,
                dp_shared_memory=False,embedding_across_dp=False)
        report.update(model=cfg,engine=opts)
        save(out,report)
        engine=LLMEngine.from_engine_args(EngineArgs(**opts))
        report['workers']=engine.collective_rpc('meter_init')
        assert len(report['workers'])==tp and all(x['layers']==cfg['depth'] and x['budget']==budget
                       and x['max_model_len']==cap for x in report['workers'])
        report['status']='running'
        save(out,report)
        print('READY',family,flush=True)
        def request(case,rep,seed,mode):
            length=case['tokens']
            ids=random.Random(seed).choices(range(1000,32000),k=length)
            prompt={'type':'token','prompt_token_ids':ids}
            params=SamplingParams(temperature=0,max_tokens=1,detokenize=False,ignore_eos=True)
            key=f'{mode}-{length}-{rep}'
            assert not engine.has_unfinished_requests()
            engine.collective_rpc('meter_begin',args=(mode=='probe',))
            start=time.perf_counter_ns()
            engine.add_request(key,prompt,params)
            done=[]
            while engine.has_unfinished_requests():
                done.extend(x for x in engine.step() if x.finished)
            elapsed=(time.perf_counter_ns()-start)/1e6
            rows=engine.collective_rpc('meter_end')
            if len(done)!=1 or len(done[0].outputs[0].token_ids)!=1:
                raise ValueError('expected one first token')
            try:obs=collect(rows,tp,length,cfg['depth'],elapsed,budget)
            except Exception:
                case.update(unexpected_workers=rows,failed_rep=rep)
                raise
            if mode=='probe':
                chunks=[]
                for j in range(len(obs['chunk_tokens'])):
                    values=[]
                    for row in rows:
                        t=row['steps'][j]
                        if not 0 < t['layer0_ms'] <= t['forward_ms']:
                            raise ValueError(f'invalid layer event pair for chunk {j}: {t}')
                        values.append(t['layer0_ms'])
                    chunks.append(max(values))
                return dict(seed=seed,chunk_layer0_ms=chunks,layer0_sum_ms=sum(chunks))
            obs['seed']=seed
            return obs

        report['phase']='primary'
        for length in lengths:
            case=dict(tokens=length,status='running',samples=[],outside_native=length>cfg['native'],
                      layer_source='measured_block0_cuda' if length<=budget else 'estimated_e2e_div_depth')
            report['cases'].append(case)
            save(out,report)
            print('START',family,length,flush=True)
            for rep in range(reps+1):
                seed=71100000+length*10+rep
                obs=request(case,rep,seed,'primary')
                if rep==0:case['warmup_chunks']=obs['chunk_tokens']
                else:case['samples'].append(obs)
                save(out,report)
            case['mean']={k:statistics.mean(x[k] for x in case['samples'])
                          for k in ['e2e_ms','forward_ms','layer_ms','e2e_div_depth_ms','forward_div_depth_ms']}
            case['mean']['e2e_us_per_token']=case['mean']['e2e_ms']*1000/length
            case['mean']['layer_us_per_token']=case['mean']['layer_ms']*1000/length
            case['peak_allocated_bytes']=max(max(x['peak_allocated_bytes_by_rank']) for x in case['samples'])
            case['peak_reserved_bytes']=max(max(x['peak_reserved_bytes_by_rank']) for x in case['samples'])
            case['status']='pass'
            save(out,report)
            print('PASS',family,length,'chunks',case['warmup_chunks'],'e2e %.4f ms, layer %.4f ms'%(
                  case['mean']['e2e_ms'],case['mean']['layer_ms']),flush=True)
        # Complete all original timings before performing synchronized
        # diagnostics, so that a probe failure cannot invalidate saved data.
        report['phase']='layer-probe'
        for case in report['cases']:
            if case['tokens']<=budget:continue
            report['probe_tokens']=case['tokens']
            case['layer_probes']=[]
            save(out,report)
            for rep,sample in enumerate(case['samples'],1):
                diag=request(case,rep,sample['seed'],'probe')
                case['layer_probes'].append(diag)
                save(out,report)
            case['mean_chunk_layer0_ms']=[statistics.mean(v) for v in zip(*(
                a['chunk_layer0_ms'] for a in case['layer_probes']))]
            case['mean_layer0_sum_ms']=sum(case['mean_chunk_layer0_ms'])
        report.pop('probe_tokens',None)
        report['phase']='complete'
        report['status']='pass'
    except BaseException:
        report.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        save(out,report)
        if engine is not None:engine.engine_core.shutdown()

if __name__=='__main__':
    measure(Path(sys.argv[1]),sys.argv[2],budget=int(sys.argv[3]))
