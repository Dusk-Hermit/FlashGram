"""CPU-controlled batch cuFile, common GPU planner; no host payload fallback."""

import os
import json
import ctypes as c
from pathlib import Path

from .gds import strict_config
from .v2 import DeviceRelayIo


def envelope(lba, sectors, *, first, count):
    if any(type(value) is not int for value in (lba, sectors, first, count)):
        raise ValueError("integer sector geometry required")
    if first < 0 or count < 1 or first % 8 or count % 8 or not 1 <= sectors <= 16:
        raise ValueError("GDS requires a 4KiB-aligned authorized window")
    begin, end = lba // 8 * 8, (lba + sectors + 7) // 8 * 8
    if begin < first or end > first + count:
        raise ValueError("GDS envelope leaves authorized window")
    return {
        "first_lba": begin,
        "sector_count": end - begin,
        "bias": (lba - begin) * 512,
    }


def expected_slab_kib(props):
    slabs=props.get('gpu_bounce_buffer_slab_config')
    if slabs is None:return None
    sizes=slabs.get('slab_size_kb',[]);counts=slabs.get('slab_count',[])
    if not sizes or len(sizes)!=len(counts) or any(type(v) is not int or v<=0 for v in sizes+counts):
        raise ValueError('invalid GDS slab geometry')
    if any(v%4 for v in sizes) or any(a>=b for a,b in zip(sizes,sizes[1:])):
        raise ValueError('unaligned or unordered GDS slabs')
    if any(k in props for k in ('max_device_cache_size_kb','max_direct_io_size_kb','per_buffer_cache_size_kb')):
        raise ValueError('legacy and slab GDS limits must not be mixed')
    return sum(a*b for a,b in zip(sizes,counts))


class DeviceGdsIo(DeviceRelayIo):
    """Mailbox control is CPU-mediated; payload is registered CUDA memory.

    Stats count cuFile envelope requests/bytes, not physical NAND operations.
    Graph safety refers to the device mailbox graph, not a GPU-native cuFile API.
    """

    graph_safe = (
        False  # cuFile worker capture compatibility needs target SDK acceptance.
    )
    # cuFile completion may synchronize a CUDA stream internally. Do not put
    # a consumer-stream wait ahead of that completion: a default-stream copy
    # inside cuFile could then depend on the very consumer waiting for it.
    host_completion_required = True

    def __init__(self, disks, *, config, **kwargs):
        # Restore pre-multipool GDS execution. A Host relay tuning environment
        # must not create more cuFile pools or switch GDS to lookahead dispatch.
        kwargs["pipeline_slots"] = 1
        config = strict_config(config)
        current = os.environ.get("CUFILE_ENV_PATH_JSON")
        if current is not None and current != str(config):
            raise ValueError("GDS configuration differs; use an isolated worker")
        disks = tuple(disks)
        for disk in disks:
            if disk.first_lba % 8 or disk.lba_count % 8:
                raise ValueError("GDS windows need explicit 4KiB padding/alignment")
            if not disk.allow_raw and (
                not Path(disk.path).is_file()
                or Path(disk.path).stat().st_size
                < (disk.first_lba + disk.lba_count) * 512
            ):
                raise ValueError("GDS image does not cover padded authorized window")
        os.environ["CUFILE_ENV_PATH_JSON"] = str(config)
        if os.environ.get('ENGRAM_GDS_EXPECTED_CUFILE'):
            from .dual_validate import gds_runtime_identity
            self.gds_runtime = gds_runtime_identity()
            print('ENGRAM_GDS_RUNTIME '+json.dumps(self.gds_runtime),flush=True)
        super().__init__(disks, _library="libengram_v2_gds.so", **kwargs)
        self.cache_limits = None
        props=json.loads(config.read_text())['properties']
        expected=expected_slab_kib(props)
        if expected is not None:
            fn=self.lib.eg_gds_cache_limits
            fn.argtypes=[c.POINTER(c.c_uint64)];fn.restype=c.c_int
            values=(c.c_uint64*2)()
            status=fn(values)
            if status!=0 or values[0]!=expected:
                raise RuntimeError(f'cuFile effective bounce cache limit differs from requested slab budget: rc={status}, cache_kib={values[0]}, buffer_kib={values[1]}, requested_kib={expected}')
            self.cache_limits={'cache_kib':int(values[0]),'buffer_kib':int(values[1]),'requested_kib':expected}
            print('ENGRAM_GDS_CACHE_LIMITS '+json.dumps(self.cache_limits),flush=True)

    def identity(self):
        return {
            "transport": "gds",
            "control": "cpu_batched_cufile_via_gpu_mailbox",
            "payload": "registered_gpu_buffer_then_gpu_staging_copy",
            "compatibility_fallback": False,
            "request_granularity": "4KiB_envelopes_identical_envelopes_coalesced",
            "hardware_path_validated": False,
        }
