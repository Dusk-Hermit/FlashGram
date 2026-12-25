"""Regenerate data plots from the CSVs, independently of the frozen TeX figures."""
import csv, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
root=Path(__file__).resolve().parents[1]
dest=root/'build'/'plots'
dest.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
    'axes.grid':True,'axes.grid.axis':'y','grid.alpha':.25,'axes.axisbelow':True,
    'axes.prop_cycle':plt.cycler(color=['#236477','#c17545','#6b627f','#438f7f','#ae526e','#8a783c','#5784b0','#74514a'])})
def read(name):
    with (root/'results'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def save(n,fig):
    path=dest/f'fig{n:02}.pdf'
    fig.savefig(path,bbox_inches='tight',metadata={'Creator':'FlashGram','CreationDate':None})
    plt.close(fig)
    print(path.name)
def panels(r=1,c=2,w=4,h=2.9):
    return plt.subplots(r,c,figsize=(w*c,h*r),layout='constrained')
def line(ax,rows,x,y,label,**kw):
    v=sorted((float(a[x]),float(a[y] or 'nan')) for a in rows)
    if not v:raise ValueError(label)
    ax.plot(*zip(*v),label=label,**kw)
def pick(rows,**kw):
    return [v for v in rows if all(v[k]==str(x) for k,x in kw.items())]
def legend(ax,cols=1):
    ax.legend(ncols=cols,frameon=False,fontsize=7)
models=['Qwen3-4B','Qwen3-30B-A3B','Qwen3.8-Flash-Next','DeepSeek-V4.1-Flash']
fetch=read('fetch')
paths=['native-full','relay-full-local','gds-full']
labels=['FlashGram','Host relay','GDS']
fig,ax=panels(1,1)
for p,n in zip(paths,labels):
    a=sorted([v for v in pick(fetch,model=models[2],path=p) if v['load'].startswith('prefill')],key=lambda v:int(v['load'].split('-')[-1]))
    ax.plot([v['load'].split('-')[-1] for v in a],[float(v['ratio']) for v in a],'-o',label=n)
ax.set(xlabel='New prefill tokens',ylabel='Fetch / FlashGram Layer 0 time')
legend(ax);save(1,fig)
fig,(l,r)=panels()
for p in ['CPU io_uring','GPU NVMe']:line(l,pick(read('fig04/random_reads'),path=p),'payload_KiB','miops',p,marker='.')
l.set(xlabel='Payload (KiB)',ylabel='MIOPS');legend(l)
for k,n in [('pooled_median_us','Median'),('log_pred_us','Fit')]:
    line(r,read('fig04/batch'),'C',k,n,lw=1)
r.set(xlabel='Commands per batch',ylabel='Latency (µs)');legend(r);save(4,fig)
fig,axes=panels()
for ax,m in zip(axes,models[::2]):
    for h in [0,65536,1024,8192]:
        line(ax,pick(read('fig05/demand'),model=m,history=h),'new_tokens','raw_miops',
             ('Prefill' if h in (0,65536) else 'Decode')+f' · {h//1024}K',marker='.',ls='-' if h in (0,65536) else '--')
    ax.set(title=m,xlabel='New tokens',ylabel='Raw demand (MIOPS)',yscale='log')
    ax.set_xscale('log',base=2);legend(ax)
save(5,fig)
fig,(l,r)=panels(w=4.7)
a=read('fig06/segments')
for d in sorted(set(x['dataset'] for x in a)):
    line(l,pick(a,dataset=d),'length_tokens','cdf_pct',d)
l.set(xlabel='Segment tokens',ylabel='CDF (%)',xscale='log');legend(l)
a=read('fig06/chunks')
r.bar([v['chunks'] for v in a],[float(v['forward_ms']) for v in a])
r.set(xlabel='Chunks per 4,096 tokens',ylabel='Forward time (ms)');save(6,fig)
fig,axes=panels()
for i,ax in enumerate(axes):
    a=read(f'fig07/{i}.curves')
    for q in range(1,5):
        line(ax,pick(a,quartile=q,min_support=1),'rank','probability',f'{25*(q-1)}–{25*q}%')
    ax.set(title=['All rows','Cache misses'][i],xlabel='Partner rank',ylabel='Co-access probability',xscale='log')
    legend(ax)
save(7,fig)
data=read('serving')
serving=[('hbm','HBM'),('native-full','FlashGram'),('relay-base-local','Host relay'),('gds-base','GDS')]
metrics=[('ttft_ms','Mean TTFT (ms)'),('tpot_ms','Mean TPOT (ms)'),('output_tps','Output tokens/s')]
fig,axes=panels(3,3,3.5,2.6)
for j,d in enumerate(['open-swe','openresearcher','toucan']):
    for i,(key,unit) in enumerate(metrics):
        ax=axes[i,j]
        for t,(path,name) in enumerate(serving):
            values=[float(pick(data,source=d,model=m,path=path,load=128)[0][key]) for m in models]
            ax.bar(np.arange(4)+.2*(t-1.5),values,.19,label=name)
        ax.set_xticks(range(4),['4B','30B','Qwen3.8','DeepSeek'],fontsize=8)
        ax.set_ylabel(unit)
        if i==0:ax.set_title(d)
axes[0,0].legend(loc='lower left',bbox_to_anchor=(0,1.16),ncols=4,frameon=False)
save(10,fig)
fig,axes=panels(2,4,3.2,2.5)
for j,m in enumerate(models):
    for i,(key,unit) in enumerate(metrics[:2]):
        ax=axes[i,j]
        for path,name in serving:
            line(ax,pick(data,source='open-swe',model=m,path=path),'load',key,name,marker='.')
        ax.set_xscale('log',base=2)
        ax.set_xticks([16,32,64,128,256,512],['16','32','64','128','256','512'])
        ax.set(ylabel=unit,xlabel='Sessions')
        if i==0:ax.set_title(m)
axes[0,0].legend(loc='lower left',bbox_to_anchor=(0,1.16),ncols=4,frameon=False)
save(11,fig)
fig,axes=panels(2,3,3.1,2.6)
for i,m in enumerate(models[2:]):
    for j,shape in enumerate(['prefill-1-4096','decode-1-1','decode-32-1']):
        ax=axes[i,j]
        a=[pick(fetch,model=m,path=p,load=shape)[0] for p in paths]
        bottom=np.zeros(3)
        ax.bar([0],float(a[0]['reference_ms']),label='Layer 0')
        for stage in ['dedup','cache','lookup','merge','submit','io','restore']:
            height=np.array([float(v[stage+'_ms']) for v in a])
            ax.bar([1,2,3],height,bottom=bottom,label=stage)
            bottom+=height
        ax.set_xticks(range(4),['Layer 0','FlashGram','Relay','GDS'],fontsize=8)
        ax.set(ylabel='Time (ms)',title=m+'\n'+shape)
axes[0,0].legend(loc='lower left',bbox_to_anchor=(0,1.24),ncols=8,frameon=False,fontsize=7)
save(12,fig)
fig,axes=panels()
for ax,g in zip(axes,['40b','v41']):
    a=pick(read('fig13/summary'),geometry=g)
    for k in sorted({int(x['total_rows']) for x in a}):
        line(ax,pick(a,total_rows=k),'dynamic_pct','cache_hit_pct',f'{k//1000}K')
    ax.set(title={'40b':'Engram-40B','v41':'DeepSeek'}[g],xlabel='Dynamic share (%)',ylabel='Hit rate (%)')
    legend(ax,2)
save(13,fig)
fig,axes=panels(w=4.8)
for ax,n in zip(axes,[0,200000]):
    a=pick(read('fig14/curves'),cache_rows=n)
    for s in sorted({x['source'] for x in a}):
        line(ax,pick(a,source=s),'groups','read_savings_pct',s,marker='.')
    ax.set(title=f'{n:,} cache rows',xlabel='Selected groups',ylabel='Read savings (%)')
axes[0].legend(loc='lower left',bbox_to_anchor=(0,1.14),ncols=3,fontsize=8,frameon=False)
save(14,fig)
fig,axes=panels(2,2)
for i,shared in enumerate([1,0]):
    for j,n in enumerate([4,8]):
        ax=axes[i,j]
        for t in [1,2,4,8]:
            a=pick(read('fig15/grid'),shared=shared,modules=n,tp=t)
            line(ax,a,'cache_pct','savings_pct',f'TP{t}',marker='.')
        ax.set(title=f'{n} modules · '+('shared' if shared else 'separate'),xlabel='Cache share (%)',ylabel='Read savings (%)')
        legend(ax,2)
save(15,fig)
