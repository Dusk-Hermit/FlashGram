import numpy as np,hashlib,json,os
from pathlib import Path

def copy_plain(weight,lo,hi,b,src):
    import torch
    w=b['width'];per=2048//w
    raw=weight.detach().view(torch.uint8)
    if b['groups'] or b['index'] or raw.shape[0]<hi-lo or raw.shape[1]!=w:raise ValueError('resident geometry')
    data=np.memmap(src['path'],mode='r',dtype='u1',offset=b['first']*512,shape=(b['count']//4,2048))
    for a in range(lo,hi,65536):
        n=min(hi-a,65536)
        z=data[a//per:(a+n+per-1)//per,:per*w].reshape(-1,w)[a%per:a%per+n].copy()
        raw[a-lo:a-lo+n].copy_(torch.from_numpy(z))
        if not np.array_equal(raw[a-lo:a-lo+n].cpu().numpy(),z):raise ValueError('HBM load mismatch')
    raw[hi-lo:].zero_()

def check(worker,t):
    import torch
    from vllm.distributed import get_tp_group
    rank=get_tp_group().rank_in_group
    runner=worker.model_runner
    f=t['family'];hbm=t['backend']=='hbm'
    net=runner.get_model()
    plan=json.loads(Path(t['reference']).read_bytes())
    if f=='deepseek':
        tables=[m for m in net.modules() if type(m).__name__=='ParallelEngramEmbedding']
        if len(tables)!=2:raise ValueError('expected two native tables')
    result={}
    for i,num in enumerate(t['blocks']):
        key=str(num)
        b=plan['blocks'][key];rec=t['params'][key]
        size=len(b['sizes'])//8
        lo,hi=[sum(b['sizes'][:size*j]) for j in (rank,rank+1)]
        if f=='generic':
            st=runner.controller.modules[num].store
            if (st.h0,st.h1)!=(2*rank,2*rank+2):raise ValueError('generic TP bounds')
            if hbm:weight=st.table
            else:reader=st.rows
        elif f=='qwen':
            blocks,=[m for name,m in net.named_modules() if name.split('.')[-1]=='layers' and isinstance(m,torch.nn.ModuleList) and len(m)==48]
            ple=blocks[1].ple.ple_embedding
            emb=ple.ngram_embedding
            lo=int(emb.shard_indices.org_vocab_start_index)
            hi=min(int(emb.shard_indices.org_vocab_end_index),b['rows'])
            emb.weight_scale.fill_(rec['scalar'])
            ple.layer_multipliers.copy_(torch.as_tensor(rec['multipliers'],dtype=torch.long,device=ple.layer_multipliers.device))
            if hbm:weight=emb.weight
            else:reader=emb.flashgram_rows
        else:
            emb=tables[i]
            if (lo,hi)!=(emb.vocab_start_idx,emb.vocab_end_idx):raise ValueError('bad DeepSeek TP bounds')
            s=rec['scale']
            scales=np.memmap(s['path'],mode='r',offset=s['offset']+8*lo,dtype='u1',shape=(hi-lo,8))
            if emb.weight_scale_inv.dtype!=torch.uint8:raise ValueError('wrong UE8M0 type')
            emb.weight_scale_inv.copy_(torch.from_numpy(scales.copy()))
            if not np.array_equal(emb.weight_scale_inv.cpu().numpy(),scales):raise ValueError('scale mismatch')
            if hbm:weight=emb.weight
            else:reader=emb.flashgram_rows
        with np.load(b['hot']) as data:
            ids=np.r_[data['ids'],data['samples']].astype('i8')
            expected=np.concatenate((data['values'],data['expected']))
            mask=(ids>=lo)&(ids<hi)
            ids=ids[mask];expected=expected[mask]
        if hbm:
            if t['media'] or t['dynamic']:raise ValueError('HBM layout leak')
            copy_plain(weight,lo,hi,b,plan['source'])
            actual=weight.view(torch.uint8).index_select(0,torch.as_tensor(ids-lo,device=weight.device)).cpu().numpy()
        else:
            if (reader.lo,reader.hi)!=(lo,hi):raise ValueError('wrong SSD bounds')
            parts=[]
            for j in range(0,len(ids),4096):
                x=torch.as_tensor(ids[j:j+4096],device=reader.raw.device)
                reader.post(x)
                parts.append(reader.read(x).cpu().numpy())
            actual=np.vstack(parts)
            reader.p.reset_startup()
            reader.p.totals.zero_()
            reader.p.front_reads.zero_()
            if reader.p.profile_capacity:reader.p.reset_profile()
        if not np.array_equal(actual,expected):raise ValueError('logical row mismatch '+key)
        h=hashlib.sha256(ids);h.update(actual)
        result[key]=dict(sha=h.hexdigest(),samples=len(ids),lo=lo,hi=hi)
    torch.cuda.synchronize()
    return result
