"""Build one private token archive per source from locally acquired records."""
import argparse
from collections import Counter
from pathlib import Path
import json
from agent_corpus_adapter import normalize, Reject, rows
from prepare import split, write, digest
from layout import SOURCES
import render

def compile_records(files, family, source, archive):
    dest=archive/family/source
    dest.mkdir(exist_ok=False,parents=True)
    by_split={'train':[],'validation':[],'test':[]}
    rejected=Counter()
    for i,path in enumerate(files):
        for j,row in rows(path,2**63-1):
            try:
                record=normalize(source,row,dict(file=i,row=j))
            except Reject as exc:
                rejected[str(exc).split(':')[0]]+=1
                continue
            status,item=render.compile_item(json.dumps(record),source,32768 if family=='generic' else 262144)
            if status!='ok':
                rejected[item]+=1
                continue
            file=dest/(item['id']+'.json')
            write(file,item,compact=True)
            by_split[split(source,item['group_id'])].append(dict(
                id=item['id'],group_id=item['group_id'],file=str(file.resolve()),sha256=digest(file)))
    write(dest/'cohorts.json',by_split,compact=True)
    return dict(accepted={s:len(v) for s,v in by_split.items()},rejected=dict(rejected))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('family',choices=['generic','qwen','deepseek'])
    p.add_argument('source',choices=SOURCES)
    p.add_argument('tokenizer',type=Path)
    p.add_argument('archive',type=Path)
    p.add_argument('files',nargs='+',type=Path)
    a=p.parse_args()
    if len(set(f.resolve(strict=True) for f in a.files))!=len(a.files):
        p.error('duplicate input file')
    render.init_renderer(a.family,a.tokenizer)
    print(json.dumps(compile_records(a.files,a.family,a.source,a.archive)))
