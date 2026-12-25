"""Inspect the distributable tree. Ignore only local builds and interpreter caches."""
import ast, hashlib, re, sys, json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
bad=re.compile(r'(?i)(?:/(?:home|Users|data\d*|mnt|root)/|GPU-[a-f0-9]{8}-|(?:[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])|(?:gh[pousr]|hf)_[A-Za-z0-9]{22,}|github_pat_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY|AKIA[A-Z0-9]{16}|(?:ssh-rsa|ssh-ed25519) AAAA|/dev/nvme[0-9]|/dev/libnvm[0-9])')
email=re.compile(r'(?i)[\w][\w.+-]*@[\w.-]+\.[a-z]{2,}')
private=re.compile(r'(?i)(?:\b(?:10|127)\.\d+\.\d+\.\d+|\b192\.168\.\d+\.\d+|\b172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+|[A-Z]:\\Users\\|/run/user/\d+/|\bGPU-[\da-f]{8}-)')
files=[]
for file in sorted(root.rglob('*')):
    p=file.relative_to(root)
    if 'build' in p.parts or '__pycache__' in p.parts or '.git' in p.parts:continue
    if file.is_symlink(): raise ValueError(f'unexpected link {p}')
    if file.is_dir():continue
    if p.as_posix() == 'FlashGram.pdf':
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if digest != '50e407270ad28cfed879f79e72ae5f292c1d93aa9496abd264db731d7f86c40b':
            raise ValueError('Unexpected manuscript. Review the public PDF before updating the pinned digest.')
        files.append(digest + '  FlashGram.pdf\n')
        continue
    if file.name not in ('LICENSE','LICENSE.vllm','CITATION.cff','.gitignore','SHA256SUMS') and file.suffix not in {'.py','.cpp','.c','.hpp','.h','.cu','.cuh','.csv','.tex','.sh','.json','.md','.patch','.txt'}:
        raise ValueError(f'review extension of {p}')
    s=file.read_text('utf-8')
    if '\x00' in s or bad.search(s):raise ValueError(f'nontext data or possible local identifier in {p}')
    if any(x!='127.0.0.1' for x in private.findall(s)):
        raise ValueError(f'possible machine address in {p}')
    for address in email.findall(s) if '@' in s else ():
        if not (str(p)=='src/third_party/libnvm/LICENSE' and address.endswith('@'+'ifi.uio.no')):
            raise ValueError(f'possible private email in {p}')
    if file.suffix=='.py' :ast.parse(s,filename=str(p))
    if file.suffix=='.json':json.loads(s)
    if file.name!='SHA256SUMS':
        files.append(hashlib.sha256(file.read_bytes()).hexdigest()+'  '+str(p)+'\n')
target=root/'SHA256SUMS'
if sys.argv[1:]==['--record']:target.write_text(''.join(files))
elif target.read_text()!=''.join(files):raise ValueError('Files differ from SHA256SUMS')
print(f'Checked {len(files)} files.')
