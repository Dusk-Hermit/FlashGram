"""Check the imported serving runtime before starting a service."""
from pathlib import Path
import sys
from prepare import write, digest, read

def check_runtime(job):
    import vllm, torch
    from vllm._version import __commit_id__
    import importlib.util
    plugin = Path(importlib.util.find_spec('formal_worker').origin).resolve()
    here = Path(__file__).resolve().parent
    write(job/'runtime.json', dict(python=sys.executable, module=vllm.__file__,
          vllm=vllm.__version__, commit=__commit_id__, torch=torch.__version__,
          plugin=str(plugin), plugin_sha256=digest(plugin),
          config_sha256=digest(Path(read(job/'load-task.json')['checkpoint'])/'config.json')))
    if not (vllm.__version__ == '0.35.0rc2' and
            str(__commit_id__).lstrip('g').startswith('c16520179') and
            str(torch.__version__) == '2.14.0+cu130' and plugin == here/'formal_worker.py'):
        raise RuntimeError('Unexpected vLLM build, PyTorch or worker. See runtime.json.')
    package=Path(vllm.__file__).resolve().parent.parent
    if not package.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError('vLLM must come from the selected environment')
    for name in ('file-hashes.json','ihc-hashes.json'):
        for rel,(_,expected) in read(here/'patches'/name).items():
            if digest(package/rel)!=expected:raise RuntimeError('unexpected vLLM module '+rel)
