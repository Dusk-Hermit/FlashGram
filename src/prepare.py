from pathlib import Path
import json,hashlib,os

def read(path):
    return json.loads(path.read_bytes())


def write(path, data, *, compact=False):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=None if compact else 2,separators=(',',':') if compact else None))
    tmp.replace(path)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def split(source, group):
    bucket = int(hashlib.sha256(f'{source}:{group}'.encode()).hexdigest()[:8],16)%100
    return 'train' if bucket<70 else 'validation' if bucket<80 else 'test'
