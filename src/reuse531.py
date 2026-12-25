import hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
from prepare import read,write,digest

def signatures(rows,t):
    if sorted(r['rank'] for r in rows)!=list(range(8)):raise ValueError('TP coverage')
    out=[r['weight_checks'] for r in sorted(rows,key=lambda x:x['rank'])]
    for k in map(str,t['blocks']):
        if sum(r[k]['samples'] for r in out)<100000:raise ValueError('logical probes missing')
    return out
