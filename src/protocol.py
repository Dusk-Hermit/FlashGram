import json
from pathlib import Path

def write(path,data):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,default=str))
    tmp.replace(path)


def stage_summary(workers):
    from load_window import quantile
    pairs=(('hashed','dedup_done'),('dedup_done','cache_done'),('cache_done','lookup_done'),
           ('lookup_done','planned'),('planned','submitted'),('submitted','io_done'),('io_done','ready'),('prefetch','ready'))
    result=[]
    for worker in workers:
        for unit in worker['units']:
            records=unit.get('timeline',{}).get('records',[])
            groups={}
            for record in records:
                t=record['timestamps_ns']
                times=groups.setdefault(record['phase'],{})
                for start,end in pairs:
                    if start in t and end in t and t[end]>=t[start]:
                        times.setdefault(start+'..'+end,[]).append((t[end]-t[start])/1e6)
                if 'ready' in t and 'need' in t:
                    times.setdefault('exposed_wait',[]).append(max(0,t['ready']-t['need'])/1e6)
            result.append(dict(rank=worker['rank'],block=unit['block'],milliseconds={
                phase:{k:dict(n=len(v),p50=quantile(v,.5),p95=quantile(v,.95)) for k,v in stats.items()}
                for phase,stats in groups.items()}))
    return result


class StopAfterWindow(Exception): pass
