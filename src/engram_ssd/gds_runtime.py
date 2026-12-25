"""Pin cuFile before Torch import and check configuration before model startup."""
import ctypes as c
import json
from pathlib import Path


def pinned_environment(env, config, cuda=Path('/usr/local/cuda-13.3')):
    result = dict(env)
    library = (Path(cuda)/'targets/x86_64-linux/lib/libcufile.so.0').resolve(strict=True)
    # ELF preload takes effect before Torch can load its bundled older cuFile.
    result['ENGRAM_GDS_EXPECTED_CUFILE'] = str(library)
    result['CUFILE_ENV_PATH_JSON'] = str(Path(config).resolve(strict=True))
    previous = result.get('LD_PRELOAD', '')
    result['LD_PRELOAD'] = str(library) + (':' + previous if previous else '')
    result['LD_LIBRARY_PATH'] = str(library.parent) + ':' + result.get('LD_LIBRARY_PATH', '')
    return result


def probe(config, backend_library):
    import torch  # Reproduce the real service import order deliberately.
    from .dual_validate import gds_runtime_identity
    from .gds_v2 import expected_slab_kib
    identity = gds_runtime_identity()
    if identity['library_pin'] != 'verified':
        raise RuntimeError('cuFile pin required for slab preflight')
    props = json.loads(Path(config).read_text())['properties']
    expected = expected_slab_kib(props)
    if expected is None:
        raise ValueError('slab configuration required')
    lib = c.CDLL(identity['cufile_function_provider'])
    class Error(c.Structure):
        _fields_ = [('err', c.c_int), ('cu_err', c.c_int)]
    lib.cuFileDriverOpen.restype = Error
    lib.cuFileDriverClose_v2.restype = Error
    slab = lib.cuFileGetParameterGpuBounceBufferSlabArray
    slab.argtypes = [c.POINTER(c.c_size_t), c.POINTER(c.c_size_t), c.c_int]
    slab.restype = Error
    rc = lib.cuFileDriverOpen()
    if rc.err:
        raise RuntimeError(f'cuFile open err={rc.err} cuda={rc.cu_err}')
    result = dict(identity, torch_version=torch.__version__, requested_kib=expected)
    try:
        count = len(props['gpu_bounce_buffer_slab_config']['slab_size_kb'])
        sizes, counts = (c.c_size_t*count)(), (c.c_size_t*count)()
        rc = slab(sizes, counts, count)
        result.update(slab_error=rc.err, slab_cuda_error=rc.cu_err,
                      slab_size_kb=list(sizes), slab_count=list(counts))
        backend = c.CDLL(str(backend_library))
        fn = backend.eg_gds_cache_limits
        fn.argtypes = [c.POINTER(c.c_uint64)]; fn.restype = c.c_int
        values = (c.c_uint64*2)()
        status = fn(values)
        result.update(readback_status=status, cache_kib=int(values[0]), buffer_kib=int(values[1]))
        print('GDS_PREFLIGHT_READBACK '+json.dumps(result), flush=True)
        wanted = props['gpu_bounce_buffer_slab_config']
        if rc.err or list(sizes)!=wanted['slab_size_kb'] or list(counts)!=wanted['slab_count'] or status or values[0]!=expected:
            raise RuntimeError('cuFile slab preflight mismatch: '+json.dumps(result))
    finally:
        closed = lib.cuFileDriverClose_v2()
        print(f'GDS_PREFLIGHT_CLOSE err={closed.err} cuda={closed.cu_err}', flush=True)
        if closed.err:raise RuntimeError('cuFile preflight close failed')
    return result
