"""One service per deployment. Persist every window and every fixed shape independently."""
import asyncio,json,os,time,traceback,statistics,hashlib,urllib.request
from pathlib import Path
import numpy as np
from engram_ssd.service import request
from engram_ssd.gds_plugin import window_stats
from prefix_boundary import clear_prefix_cache
from load_window import metrics,window,quantile
from prepare import read,write

def io_summary(t,before,after):
    from reuse531 import signatures
    checks=signatures(after,t)
    if checks!=t['checks'] or checks!=signatures(before,t):raise ValueError('logical signatures changed')
    data={'graphs':[r['graph_replays'] for r in after],'kv_blocks':[r['kv_blocks'] for r in after],
          'kv_bytes':[r['kv_pool_bytes'] for r in after],'kv_tokens_per_group':after[0]['kv_group_block_tokens'],'units':{}}
    if any(sum(r['graph_replays'].values())<=0 for r in after):raise ValueError('missing graph replay')
    for b in t['blocks']:
        units=[u for r in after for u in r['units'] if u['block']==b]
        if len(units)!=8:raise ValueError('module not covered')
        if t['backend']=='hbm':
            data['units'][b]=dict(hbm=[u['weight_bytes'] for u in units])
            continue
        counts=[sum(u['counts'][i] for u in units) for i in range(9)]
        if counts[8] or counts[3]!=counts[2]*2048:raise ValueError('invalid 2 KiB transfer counters')
        item=data['units'][b]=dict(counts=counts,front=sum(u['front_commands'] for u in units),
             index=[u['layout']['index_bytes'] for u in units],rows=[sum(u['layout'][k] for u in units) for k in ('fixed_rows','dynamic_rows')])
        if item['rows']!=[t['dynamic']]*2:raise ValueError('cache capacity mismatch')
        if t['backend']=='gds':
            item['cufile_by_phase']={ph:list(map(sum,zip(*(u['cufile_phase'].get(ph,[0,0,0]) for u in units)))) for ph in ('prefill','decode','mixed')}
            if t['profile'] and b==2:
                item['target_step_cufile']=[u['cufile_step'] for u in units]
                if any(x is None for x in item['target_step_cufile']):raise ValueError('missing target cuFile samples')
        if not t['profile']:
            item['phases']={}
            for ph in ('prefill','decode','mixed'):
                records=[u['phases'][ph] for u in units]
                if len({r[0] for r in records})!=1:raise ValueError('phase mismatch across TP')
                waits=[v for u in units for p,v in u['wait_us'] if p==ph]
                item['phases'][ph]=dict(steps=records[0][0],counts=list(map(sum,zip(*(x[1:] for x in records)))),
                       wait_samples=len(waits),wait_mean_us=statistics.mean(waits) if waits else None,wait_p95_us=quantile(waits,.95))
    if t['backend']=='gds':
        from local_route import routes
        data['gds']=window_stats(before,after)
        data['routes']=routes(after)
        if data['routes']!=routes(before):raise ValueError('worker changed during measurement')
    if t['backend']=='native':
        def total(r,k):return r['native_transport']['totals'][k]
        delta={k:sum(total(r,k) for r in after)-sum(total(r,k) for r in before) for k in ('submitted','completed','bytes')}
        reads=sum(v['counts'][2] for v in data['units'].values())
        if delta!={'submitted':reads,'completed':reads,'bytes':2048*reads} or any(total(r,'error') for r in after):
            raise ValueError(f'native count mismatch {delta} vs {reads}')
        data['native']=delta
    return data

class Service:
    def __init__(self,t,job,port,model):
        self.t=t;self.job=job;self.port=port;self.model=model
        self.url=f'http://127.0.0.1:{port}'
        self.base=t['history'] if t['profile'] else None
    def drain(self):
        until=time.monotonic()+120
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while time.monotonic()<until:
            with opener.open(self.url+'/metrics',timeout=15) as f:s=metrics(f.read().decode())
            if s.get('vllm:num_requests_running')==s.get('vllm:num_requests_waiting')==0:return
            time.sleep(.5)
        raise TimeoutError('requests remained after drain')
    def state(self,reset,shape=None):
        if reset and self.t['profile']:
            write(self.job/'shape.json',dict(shape=shape or [],base=self.base))
        body=dict(method='gate_state' if self.t['profile'] else 'chapter_state',kwargs=dict(reset=reset),timeout=100)
        ranks=request('127.0.0.1',self.port,'/collective_rpc',body,timeout=120,max_response_bytes=64*1024**2)['results']
        ranks.sort(key=lambda r:r['rank'])
        if [r['rank'] for r in ranks]!=list(range(8)):raise ValueError('missing ranks')
        if reset and any(any(u.get('counts',[])) for r in ranks for u in r['units']):raise ValueError('dirty initial counts')
        return ranks

    def replay(self,source,c):
        t=self.t
        rows=[(source,e) for e in read(Path(t['input_dir'])/(source+'-replay.json'))]
        self.drain()
        reset=clear_prefix_cache(self.port)
        before=self.state(True)
        data=asyncio.run(window(self.url,self.model,rows,c,t['seconds'],1,context_limit=t['context']))
        self.drain()
        after=self.state(False)
        raw=data.pop('rows')
        tpots=[(r['last_s']-r['ttft'])/(r['output']-1) for r in raw if r['done'] and r['output']>1]
        seen=[r for r in raw if 'ttft' in r]
        data.update(source=source,kv_reset=reset,completed=sum(r['done'] for r in raw),
            tpot_n=len(tpots),tpot_mean=statistics.mean(tpots) if tpots else None,
            ttft_observed_p95=quantile([r['ttft'] for r in seen],.95),
            new_input_tps=sum(r['new_input'] for r in seen)/t['seconds'],
            ttft_observed_mean=statistics.mean(r['ttft'] for r in seen) if seen else None,
            tpot_p50=quantile(tpots,.5),tpot_p95=quantile(tpots,.95),tpot_p99=quantile(tpots,.99))
        stem=self.job/(source+'-'+str(c)+'-raw.json')
        write(stem,dict(requests=raw,before=before,after=after,metrics=data),compact=True)
        fields=['session','turn','lane','prompt','new_input','sent','ttft','output','last_s','done']
        sample=[[raw[i].get(k) for k in fields] for i in np.linspace(0,len(raw)-1,min(64,len(raw)),dtype=int)]
        data.update(raw=str(stem),sample_fields=fields,request_sample=sample,io=io_summary(t,before,after))
        if not data['first_tokens']:data['status']='no_first_token'
        if t['backend']!='hbm' and not sum(x['counts'][2] for x in data['io']['units'].values()):data['status']='no_io'
        return data

    def complete(self,prompts,reply):
        payload=dict(model=self.model,prompt=prompts,temperature=0,max_tokens=len(reply),ignore_eos=True,
                   return_token_ids=True,vllm_xargs={'recorded_trace':reply})
        obj=request('127.0.0.1',self.port,'/v1/completions',payload,timeout=1200,max_response_bytes=64*1024**2)
        if len(obj['choices'])!=len(prompts) or any(c['token_ids']!=reply for c in obj['choices']):
            raise ValueError('batch output count or replay IDs differ')
        return (obj.get('usage',{}).get('prompt_tokens_details') or {}).get('cached_tokens')

    def fixed(self,key,path):
        phase,b,q=key.split('-');b=int(b);q=int(q)
        t=self.t
        bank=np.memmap(Path(t['input_dir'])/'bank.u32',dtype='<u4',mode='r',shape=(128,36864))
        h=self.base
        self.drain()
        clear_prefix_cache(self.port)
        ranks=self.state(True)
        cap=[r['capacity'] for r in ranks]
        result=dict(status='measuring',shape=key,capacity=cap,samples=[])
        seq=bank[:b,:h]
        if b>1:
            if any(c['per_request']*b>c['pool']-1 for c in cap):
                return dict(result,status='capacity_limit',reason='vLLM group block budget for independent histories')
            # Prime one disjoint history per sequence. Extra token makes the last full page cacheable.
            if len({row[:448].tobytes() for row in seq})!=b:raise ValueError('shared initial KV pages')
            for start in range(0,b,8):
                if should_stop(t,90):return dict(result,status='interrupted')
                self.complete([row.tolist()+[int(bank[start+i,h])] for i,row in enumerate(seq[start:start+8])],[101])
            self.drain()
        for j in range(11):
            if should_stop(t,60):return dict(result,status='interrupted')
            if phase=='prefill':
                prompt=bank[j,32768-h:32768+q]
                prompts=[prompt.tolist()]
                reply=[101]
                expected=['prefill',1,q,h,h]
            elif b==1:
                prompts=[bank[j,:h].tolist()]
                reply=[101,102]
                expected=['decode',1,1,h,h]
            else:
                prompts=[row.tolist()+[int(bank[i,h+1+j])] for i,row in enumerate(seq)]
                reply=[101,102]
                expected=['decode',b,b,h+1,h+1]
            if b==1:clear_prefix_cache(self.port)
            before=self.state(True,expected)
            cached=self.complete(prompts,reply)
            after=self.state(False)
            for r in after:
                if len(r['timing'])!=1 or r['timing'][0]['shape']!=expected:
                    write(self.job/(key+'-bad-shapes.json'),[v['dispatch'] for v in after])
                    raise ValueError(f'expected {expected}, rank {r["rank"]} saw {r["dispatch"]}')
            if b==1 and cached:raise ValueError('unintended prefix hit')
            sample=dict(repeat=j,history=expected[3],cached=cached,rank_times=[r['timing'][0] for r in after],
                        input_digest=hashlib.sha256(np.asarray(prompts,dtype='<u4').tobytes()).hexdigest(),
                        request_io=io_summary(t,before,after),steps=len(after[0]['dispatch']))
            if j==0:result['warmup']=sample
            else:result['samples'].append(sample)
            write(path,result,compact=True)
            print(key,j,'/10',flush=True)
        result.update(status='pass')
        return result

def should_stop(t,allow):
    return (Path(t['root'])/'stop-after-window').exists() or time.time()+allow+150>=t['deadline']

def execute_formal(t,job,port,model):
    service=Service(t,job,port,model)
    for name in t['todo']:
        if should_stop(t,80 if t['profile'] else t['seconds']+15):break
        path=job/(name.replace('/','-')+'.json')
        print('BEGIN',name,flush=True)
        try:
            source,point=name.split('/')
            data=service.fixed(point,path) if t['profile'] else service.replay(source,int(point))
        except Exception:
            data=dict(status='failed',error=traceback.format_exc(),partial=read(path) if path.exists() else None)
            traceback.print_exc()
        write(path,data,compact=True)
        print('END',name,data['status'],flush=True)
        if data['status']=='interrupted':break
    write(job/'stages.json',dict(status='returned'))
