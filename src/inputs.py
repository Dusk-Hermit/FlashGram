"""Select held-out, tokenized sessions and construct the fixed input bank."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from prepare import digest, read, write, split
from load_window import cohort, unpack
from engram_ssd.agent_replay_client import turn_prompt
ACTIVE={'open-swe':[16,32,64,128,256,512],'openresearcher':[32,128],'toucan':[32,128]}

def prepare_inputs(root,f,co,report):
    from load_window import cohort,unpack
    from engram_ssd.agent_replay_client import turn_prompt
    dest=root/'inputs'/f
    dest.mkdir(exist_ok=True,parents=True)
    ctx=32768 if f=='generic' else 262144
    inventory=report.setdefault('sources',{})
    for s in ACTIVE:
        items=[];long=[];seen=set()
        rows=cohort(Path(co['archive']),f,[s],'validation',711)
        inventory[s]=dict(validation=len(rows),test=len(cohort(Path(co['archive']),f,[s],'test',711)))
        for src,entry in rows:
            sess=unpack(entry,ctx)
            if not sess['turns'] or sess['id'] in seen:continue
            if sess.get('source',s)!=s:raise ValueError('mixed validation source')
            seen.add(sess['id'])
            turn=sess['turns'][0]
            tok=list(turn_prompt(sess['prompt'],turn))
            if s=='open-swe' and len(long)<36864:long.extend(tok[:36864-len(long)])
            if len(tok)>=128 and len(turn['trace'])>=2:
                items.append(dict(prompt=tok[:1536],reply=turn['trace'][:2],source=s,id=sess['id']))
            if len(items)>=32 and max(len(x['prompt']) for x in items)>=1024 and (s!='open-swe' or len(long)>=36864):break
        if len(items)<32:raise ValueError(f'{f} {s} fewer than 32 eligible sessions')
        items.sort(key=lambda x:-len(x['prompt']))
        items=items[:32]
        if len(items[0]['prompt'])<512:raise ValueError('no prefix probe '+s)
        for x in items[1:]:x['prompt']=x['prompt'][:160]
        path=dest/(s+'.json')
        write(path,items,compact=True)
        inventory[s].update(sample_sha256=digest(path),eligible_sample=len(items))
        if s=='open-swe':
            if len(long)!=36864:raise ValueError('insufficient real tokens')
            write(dest/'fixed.json',long,compact=True)
            inventory[s]['fixed_sha256']=digest(dest/'fixed.json')
    return dest

def prepare(root,f,co,report):
    dest=prepare_inputs(root,f,co,report)
    ctx=32768 if f=='generic' else 262144
    pool=Path(co['archive'])
    for src in ACTIVE:
        # Exclude the entire prefix of validation used to assemble the validation samples.
        used={v['id'] for v in read(dest/(src+'.json'))}
        held=cohort(pool,f,[src],'validation',711)
        skip=set()
        length=0
        for _,entry in held:
            skip.add(entry['group_id'])
            s=unpack(entry,ctx)
            if not s['turns']:continue
            length+=len(turn_prompt(s['prompt'],s['turns'][0]))
            used.discard(entry['id'])
            if not used and (src!='open-swe' or length>=36864):break
        test=cohort(pool,f,[src],'test',711)
        seen=set()
        def eligible(e):
            s=unpack(e,ctx)
            return bool(s['turns']) and all(t['trace'] for t in s['turns'])
        entries=[]
        for part,rows in [('test',test),('validation',held)]:
            for _,e in rows:
                if split(src,e['group_id'])!=part:raise ValueError('split drift')
                if e['group_id'] not in skip and e['id'] not in seen:
                    entries.append(e)
                    seen.add(e['id'])
        with ThreadPoolExecutor(36) as ex:entries=[x for x,yes in zip(entries,ex.map(eligible,entries)) if yes]
        if len(entries)<max(ACTIVE[src]):raise ValueError(f'not enough held-out {src} sessions')
        p=dest/(src+'-replay.json')
        write(p,entries,compact=True)
        report['sources'][src].update(eligible_replay=len(entries),replay_sha=digest(p),excluded_groups=len(skip))
        print('Held out',f,src,len(entries),flush=True)
        if src=='open-swe' and f!='generic':
            def stream():
                for e in entries:
                    s=unpack(e,ctx)
                    h=s['prompt']
                    for n,t in enumerate(s['turns']):
                        prompt=turn_prompt(h,t)
                        yield from (prompt if 'prompt_tokens' in t else prompt[len(h):] if n else prompt)
                        yield from t['trace']
                        h=prompt+t['trace']
            n=128*36864
            from itertools import islice
            ids=np.fromiter(islice(stream(),n),dtype='<u4')
            if len(ids)!=n:raise ValueError('insufficient Open-SWE tokens for 128 distinct histories')
            ids.tofile(dest/'bank.u32')
            report['sources'][src]['fixed_bank']=digest(dest/'bank.u32')
    return dest
