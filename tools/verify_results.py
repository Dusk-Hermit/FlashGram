"""Independent CPU checks on aggregate data and time samples."""
from pathlib import Path
from collections import defaultdict, Counter
import csv, math, re, statistics, sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
R = ROOT/'results'
sys.path.insert(0,str(R))
import check_results

def read(name):
    with (R/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

def close(a,b,tol=1e-7):
    if not math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=tol):
        raise ValueError((a,b))

def main():
    if not __debug__: raise RuntimeError('Do not disable assertions')
    check_results.run()
    M = read('matrix')
    assert len({r['id'] for r in M})==len(M)==179
    pts={}
    for name,kind in zip(('serving','ablation','fetch'),'ABC'):
        rows=read(name)
        for a,b in zip([x for x in M if x['id'][0]==kind],rows,strict=True):
            for k in ('model','path','source','load','seconds','history'):
                assert a[k]==b.get(k,''),(k,a,b)
            assert a['figure']==b['fig']
            if b['path'].startswith('relay'): assert b['path'].endswith('-local')
            pts[a['id']]=b
    assert Counter(x['id'][0] for x in M if x['path'].startswith('relay'))==dict(A=32,B=8,C=9)
    assert all(int(x['seconds'])==(120 if x['id'][0]=='A' else 240) for x in M if x['id'][0]!='C')
    assert all(int(x['repetitions'])==(10 if x['id'][0]=='C' else 1) for x in M)
    ws=read('windows')
    assert len({x['id'] for x in ws})==len(ws)==152
    for x in ws:
        assert x['id'][0] in 'AB' and x['id'] in pts
        assert int(x['first_tokens'])+int(x['no_first'])==int(x['requests'])
        assert int(x['tpot_n'])<=int(x['completed'])<=int(x['first_tokens'])
    timing=defaultdict(list)
    for x in read('fetch_samples'):timing[x['id']].append(x)
    assert set(timing)=={k for k in pts if k.startswith('C')}
    for k,items in timing.items():
        assert {(int(x['repeat']),int(x['rank'])) for x in items}=={(n,t) for n in range(1,11) for t in range(8)}
        assert len(items)==80
        for col in ('dedup','cache','lookup','merge','submit','io','restore','layer'):
            close(pts[k][col+'_ms'],statistics.mean(float(x[col+'_ms']) for x in items))
        close(pts[k]['reads'],sum(int(x['reads']) for x in items)/10)
    print('Verified the serving matrix, request counts and 2,160 rank samples.')
    spans=defaultdict(list)
    peaks=defaultdict(list)
    for x in read('dispatch'):
        key=x['transport'],x['thread_limit']
        assert (int(x['commands']),int(x['bytes_per_command']))==(32,4096)
        spans[key].append(float(x['issue_span_us']))
        peaks[key].append(int(x['peak_inflight']))
    assert set(spans)=={('host',''),('gds','32'),('gds','128')}
    for key,expected in [(('host',''),5),(('gds','32'),112),(('gds','128'),110.5)]:
        assert len(spans[key])==16
        close(statistics.median(spans[key]),expected)
        if key[0]=='gds':close(statistics.median(peaks[key]),20.5)
    print('Block-layer dispatch spans and peak depths verified for 48 batches.')
    trials=defaultdict(list)
    for x in read('fig04/trials'):trials[int(x['C'])].append(float(x['slowest_us']))
    rows=read('fig04/batch')
    assert len(rows)==len(trials)==512
    for x in rows:
        v=trials[int(x['C'])]
        close(len(v),x['rounds'])
        close(statistics.median(v),x['pooled_median_us'])
    c=np.array([int(x['C']) for x in rows])
    obs=np.array([float(x['pooled_median_us']) for x in rows])
    from scipy.optimize import least_squares
    def predict(p):
        b,a,d,n=p
        return b+a*c+d*np.log1p(c/n)
    result=least_squares(lambda p:predict(p)-obs,[75,.46,120,130],
                         bounds=(1e-10,np.inf),x_scale='jac',max_nfev=5000)
    assert result.success
    a,b,d,lo=result.x
    pred=predict(result.x)
    print(f'Batch latency fit (us) = {a:.2f} + {b:.4f} C + {d:.2f} ln(1+C/{lo:.2f})')
    for y,r in zip(pred,rows):close(y,r['log_pred_us'],.015)
    demand=read('fig05/demand')
    curves=defaultdict(list)
    for x in demand:
        q=int(x['new_tokens'])
        v=[float(x[f'trial{i}_ms']) for i in range(1,5) if x[f'trial{i}_ms']]
        assert len(v)==(3 if x['phase']=='decode' else 4)
        close(statistics.mean(v),x['layer0_ms'])
        close(16*q/1000/statistics.mean(v),x['raw_miops'])
        curves[x['model'],x['phase'],x['history']].append((math.log2(q),round(float(x['raw_miops']),8)))
    tex=(ROOT/'figures/fig05.tex').read_text()
    coord=re.findall(r'coordinates \{([^}]+)\}',tex)
    assert sorted(sorted(v) for v in curves.values())==sorted([tuple(map(float,p)) for p in re.findall(r'\((\d+),([\d.]+)\)',s)] for s in coord)
    seg=Counter()
    for x in read('fig06/segments'):
        seg[x['dataset']]+=int(x['count'])
        close(int(x['initial_count'])+int(x['append_count']),x['count'])
        close(seg[x['dataset']],x['cumulative_count'])
        close(100*seg[x['dataset']]/int(x['segments']),x['cdf_pct'])
    chunks=read('fig06/chunks')
    for x in chunks:close(float(x['forward_ms'])/float(chunks[0]['forward_ms']),x['relative_to_whole'])
    for mode in (0,1):
        v=read('fig07/'+str(mode)+'.curves')
        assert {x['quartile'] for x in v if x['min_support']=='1'}==set('1234')
        assert all(0<=float(x['probability'])<=1 for x in v)
    raw=defaultdict(list)
    for g in ['40b','v41']:
        with (R/f'fig13/{g}-replay.csv').open() as f:
            for row in csv.reader(f):
                t,p,s,fix,dyn,refs,hf,hd,miss,unique,cmd,fd,dd,md=map(int,row)
                assert t==fix+dyn and dyn*100==p*t and refs==hf+hd+miss and cmd<=unique<=miss
                raw[g,t,p].append((s,refs,miss,cmd))
    for x in read('fig13/summary'):
        v=raw.pop((x['geometry'],int(x['total_rows']),int(x['dynamic_pct'])))
        assert sorted(r[0] for r in v)==[2511,2512]
        for j,col in [(2,'cache_hit_pct'),(3,'read_savings_pct')]:
            close(100*(1-sum(r[j] for r in v)/sum(r[1] for r in v)),x[col])
    assert not raw
    for x in read('fig14/curves'):
        n=int(x['input_tokens'])+int(x['output_tokens'])
        close(100*(1-float(x['mean_commands'])/(24*n)),x['read_savings_pct'])
    for x in read('fig15/grid'):
        if x['feasible']=='0':
            assert not x['savings_pct']
            continue
        n=int(x['refs_per_module_per_seed'])
        close(100*(1-(int(x['reads_2511'])+int(x['reads_2512']))/(2*n)),x['savings_pct'])
    print('Offline data checks passed.')
if __name__=='__main__':main()
