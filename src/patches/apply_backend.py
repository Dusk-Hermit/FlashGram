"""Install the tested-file-set overlay only into the dedicated probe environment."""
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import subprocess
import sys

pkg = Path(__file__).resolve().parent
root = Path(md.distribution("vllm").locate_file("")).resolve()
if md.version("vllm") != "0.35.0rc2" or not root.is_relative_to(Path(sys.prefix).resolve()):
    raise RuntimeError("expected the isolated vLLM 0.35.0rc2 installation")
def install(patch, manifest):
    files = json.loads((pkg/manifest).read_text())
    def hashes():
        return {p: hashlib.sha256((root/p).read_bytes()).hexdigest() if (root/p).is_file() else None for p in files}
    after = {p:v[1] for p,v in files.items()}
    if hashes() == after:
        return
    if hashes() != {p:v[0] for p,v in files.items()}:
        raise RuntimeError(f"installed vLLM source differs from pinned input for {patch}")
    args = ["patch","--batch","--forward","--fuzz=0","-p1","-i",str(pkg/patch)]
    subprocess.run(args+["--dry-run"],cwd=root,check=True)
    subprocess.run(args,cwd=root,check=True)
    if hashes()!=after:
        raise RuntimeError(f"overlay hash mismatch after {patch}")

install("hy-sm80.patch", "file-hashes.json")
install("ihc.patch", "ihc-hashes.json")
print("Verified 0.35.0rc2 SM80 sparse attention and iHC dispatch", flush=True)
