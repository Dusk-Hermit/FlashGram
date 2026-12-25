"""Short real-traffic check using the same deployment, oracle, counters and teardown as formal runs."""
import asyncio
import json
import os
import signal
import threading
import time
from pathlib import Path

from protocol import write


def install_ready_clock():
    import logging
    path=os.environ.get('FG_READY_CLOCK')
    if not path:return
    factory=logging.getLogRecordFactory()
    def record(*args,**kw):
        r=factory(*args,**kw)
        if r.name.startswith('uvicorn') and r.getMessage()=='Application startup complete.':
            write(Path(path),dict(monotonic=time.monotonic(),message=r.getMessage(),pid=os.getpid()))
        return r
    logging.setLogRecordFactory(record)


class ReadyLimit(Exception):pass


class Clock:
    def __init__(self,job):
        self.path=job/'server-ready.json'
        self.closed=threading.Event()
    def start(self):
        def expired(*_):raise ReadyLimit('five seconds elapsed after server readiness')
        signal.signal(signal.SIGUSR1,expired)
        def watch():
            while not self.closed.wait(.01):
                if self.path.is_file():
                    end=self.end()
                    if not self.closed.wait(max(0,end-time.monotonic())):
                        os.kill(os.getpid(),signal.SIGUSR1)
                    return
        self.thread=threading.Thread(target=watch,daemon=True)
        self.thread.start()
    def end(self):
        return json.loads(self.path.read_text())['monotonic']+5
    def stop(self):
        self.closed.set()
        signal.signal(signal.SIGUSR1,signal.SIG_IGN)


def samples(t):
    return json.loads(Path(t['samples']).read_text())


async def traffic(port,model,items):
    import aiohttp
    async with aiohttp.ClientSession() as http:
        async def one(x,stream):
            payload=dict(model=model,prompt=x['prompt'],max_tokens=2,temperature=0,ignore_eos=True,
                         return_token_ids=True,vllm_xargs={'recorded_trace':x['reply']})
            if stream:
                payload.update(stream=True,stream_options={'include_usage':True})
            async with http.post(f'http://127.0.0.1:{port}/v1/completions',json=payload) as r:
                r.raise_for_status()
                if not stream:
                    reply=await r.json()
                    if reply['choices'][0]['token_ids']!=x['reply']:raise ValueError('forced prefix follow-up differs')
                    return reply['usage']['prompt_tokens_details']['cached_tokens']
                ids=[]
                async for line in r.content:
                    if not line.startswith(b'data:'):continue
                    body=line[5:].strip()
                    if body==b'[DONE]':break
                    data=json.loads(body)
                    if 'error' in data:raise RuntimeError(str(data['error']))
                    for choice in data['choices']:ids.extend(choice.get('token_ids') or [])
                if ids!=x['reply']:raise ValueError('forced streaming response differs')
        await asyncio.gather(*(one(x,True) for x in items))
        if items[0].get('fixed'):return None
        warm=await one(items[0],False)
        if warm<=0:raise ValueError('no warm prefix hit')
        return warm


def check(t,job,port,model,items):
    from engram_ssd.service import request
    from prefix_boundary import clear_prefix_cache
    def state(reset):
        rows=request('127.0.0.1',port,'/collective_rpc',dict(method='gate_state',kwargs=dict(reset=reset)),
                     timeout=5,max_response_bytes=2**22)['results']
        if sorted(r['rank'] for r in rows)!=list(range(8)):raise ValueError('incomplete rank coverage')
        return rows
    clear_prefix_cache(port)
    before=state(True)
    warm=asyncio.run(traffic(port,model,items))
    after=state(False)
    if any(sum(r['graph_replays'].values())<=0 for r in after):raise ValueError('no CUDA graph replay')
    for r in after:
        if t['backend']=='hbm':
            ptr=[u['weight_ptr'] for u in r['units']]
        else:
            ptr=[u['scratch_ptr'] for u in r['units']]
        if len(set(ptr))!=len(ptr):raise ValueError('distinct module buffers expected')
    units=[u for r in after for u in r['units']]
    if t['backend']!='hbm':
        for b in t['blocks']:
            part=[u for u in units if u['block']==b]
            if len(part)!=8:raise ValueError('incomplete TP group')
            for key in ('fixed_rows','dynamic_rows'):
                total=sum(u['layout'][key] for u in part)
                if total!=t['dynamic']:raise ValueError(f'block {b} {key} = {total}')
        reads=sum(u['counts'][2] for u in units)
        byte_count=sum(u['counts'][3] for u in units)
        if reads<=0 or byte_count!=2048*reads or any(u['counts'][8] for u in units):
            raise ValueError('no valid 2 KiB SSD traffic')
        if all(b['index'] for b in t['media']['blocks'].values()):
            for rank in after:
                unique=len({u['index_ptr'] for u in rank['units']})
                expected=1 if t['family']=='generic' else len(t['blocks'])
                if unique!=expected:raise ValueError('unexpected per-device index sharing')
            for block in t['blocks']:
                block_units=[u for u in units if u['block']==block]
                front=sum(u['front_commands'] for u in block_units)
                if not 0<front<sum(u['counts'][2] for u in block_units):
                    raise ValueError('front/rear traffic missing for block '+str(block))
        if t['backend']=='native':
            for k,wanted in [('submitted',reads),('completed',reads),('bytes',byte_count)]:
                delta=sum(r['native_transport']['totals'][k] for r in after)-sum(r['native_transport']['totals'][k] for r in before)
                if delta!=wanted:raise ValueError('native device counter mismatch: '+k)
            if any(r['native_transport']['totals']['error'] for r in after):raise ValueError('native device error')
        if t['profile'] and not all({'prefill','decode'}<=set(u['measured_phases']) for u in units):
            raise ValueError('missing prefill or decode profile intervals')
    if t['method']=='native-equal':
        budget=json.loads((job/'budget.json').read_bytes())
        cost=sum(u['rank_allocation']['cache']+u['rank_allocation']['hot']+u['layout']['index_bytes'] for u in units)
        if cost!=budget['expected'] or cost>budget['target']:raise ValueError(f'equal budget mismatch: {cost} {budget}')
    totals=None
    if t['backend']=='gds':
        from engram_ssd.gds_plugin import window_stats
        totals=window_stats(before,after)
    clear_prefix_cache(port)
    final=state(True)
    if any(any(u.get('counts',[])) for r in final for u in r['units']):raise ValueError('counter reset failed')
    return dict(cufile=totals,status='pass',seconds=5,concurrency=len(items),follow_up_cached=warm,
                trace_ids=[x['id'] for x in items],after=after)
