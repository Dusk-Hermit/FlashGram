"""One cuFile target per worker. Do not restrict CUDA or TP communication."""
import os
import ctypes
from pathlib import Path

ALL = '0,1,2,3,4,5,6,7'
BDFS = os.environ.get('FLASHGRAM_GPU_BDFS','').lower().split(',')
LIB = '/usr/local/cuda-13.3/targets/x86_64-linux/lib/libcufile.so.1.18.0'

def bind(rank,local):
    if (rank!=local or rank not in range(8) or os.getenv('CUDA_VISIBLE_DEVICES')!=ALL
            or os.getenv('CUDA_DEVICE_ORDER')!='PCI_BUS_ID'):
        raise RuntimeError(f'expected single-node TP8 with PCI ordering: {rank}, {local}')
    if 'CUFILE_VISIBLE_DEVICES' in os.environ:
        raise RuntimeError('unexpected inherited cuFile mask')
    os.environ['CUFILE_VISIBLE_DEVICES']=str(local)

def check(rank,device):
    if (rank!=device or os.getenv('CUFILE_VISIBLE_DEVICES')!=str(device)
            or os.getenv('CUDA_VISIBLE_DEVICES')!=ALL):
        raise RuntimeError(f'worker/GDS device mismatch: rank {rank}, CUDA {device}')
    if Path(os.environ['ENGRAM_GDS_EXPECTED_CUFILE']).resolve()!=Path(LIB).resolve():
        raise RuntimeError('expected cuFile 1.18.0')

def evidence(rank,device):
    check(rank,device)
    if len(BDFS)!=8: raise ValueError("Specify eight PCI addresses in FLASHGRAM_GPU_BDFS")
    buf=ctypes.create_string_buffer(32)
    driver=ctypes.CDLL('libcuda.so.1')
    if driver.cuDeviceGetPCIBusId(buf,len(buf),device) or buf.value.decode().lower()!=BDFS[rank]:
        raise RuntimeError('CUDA device does not match the verified PCI address')
    from engram_ssd.dual_validate import gds_runtime_identity
    lib=gds_runtime_identity()
    if lib['library_pin']!='verified':
        raise RuntimeError('cuFile library pin missing')
    class Error(ctypes.Structure):
        _fields_=[('err',ctypes.c_int),('cu_err',ctypes.c_int)]
    value=ctypes.c_size_t()
    query=ctypes.CDLL(lib['cufile_function_provider']).cuFileGetParameterSizeT
    query.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_size_t)]
    query.restype=Error
    # CUFILE_PARAM_EXECUTION_MAX_IO_THREADS in the pinned 1.18.0 header
    rc=query(2,ctypes.byref(value))
    if rc.err or rc.cu_err or value.value!=32:
        raise RuntimeError(f'cuFile worker limit {value.value}, error {rc.err}/{rc.cu_err}')
    return dict(rank=rank,threads=value.value,pid=os.getpid(),device=device,bdf=BDFS[rank],
                cufile=os.environ['CUFILE_VISIBLE_DEVICES'],cuda=os.environ['CUDA_VISIBLE_DEVICES'],
                provider=lib['cufile_function_provider'])

def routes(rows):
    result=[r['local_route'] for r in sorted(rows,key=lambda r:r['rank'])]
    if (sorted(r['rank'] for r in rows)!=list(range(8)) or len({v['pid'] for v in result})!=8
            or any(v['threads']!=32 or (v['rank'],v['device'],v['bdf'],v['cufile'],v['cuda'],v['provider'])
                   !=(i,i,BDFS[i],str(i),ALL,LIB) for i,v in enumerate(result))):
        raise ValueError('incomplete or inconsistent cuFile worker binding')
    return result
