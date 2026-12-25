"""Opt-in cuFile transport for the 0.35 FlashGram 2 KiB planner."""
from pathlib import Path
import os

from .gds_v2 import DeviceGdsIo
from .v2 import RelayDiskSpec


def read_window(source, block):
    """Never round a live device range outward. Padding belongs to the plan."""
    first, logical, span = (block[k] for k in ('first', 'count', 'read_span'))
    base, length, size = (source[k] for k in ('first_lba', 'lba_count', 'size_bytes'))
    if (any(type(v) is not int for v in (first, logical, span, base, length, size))
            or source.get('raw_device_writes') is not False
            or source.get('source_kind') != 'chapter6-readonly'
            or first % 8 or logical <= 0 or logical % 4 or span != (logical + 7)//8*8
            or not (0 <= base <= first < first + span <= base + length <= size//512)):
        raise ValueError('invalid or unapproved GDS read envelope')
    return RelayDiskSpec(Path(source['path']), first, span, allow_raw=True)


def open_gds(task, block, device, capacity):
    if task['backend'] != 'gds' or not os.environ.get('ENGRAM_GDS_EXPECTED_CUFILE'):
        raise RuntimeError('missing isolated GDS launch or cuFile provider pin')
    return DeviceGdsIo([read_window(task['media']['source'], block)],
                       config=task['gds_config'], device=device,
                       capacity=capacity, wave_size=32)


def window_stats(before, after):
    """Logical 2 KiB reads vs. actual completed bytes reported by cuFile."""
    def index(rows):
        d = {}
        for rank in rows:
            for u in rank['units']:
                key = (rank['rank'], u['block'])
                if key in d:
                    raise ValueError('duplicate GDS rank/block')
                d[key] = u
        return d

    initial, final = index(before), index(after)
    if not initial or initial.keys() != final.keys():
        raise ValueError('GDS rank/block coverage changed')
    logical = commands = payload = batches = 0
    for k, unit in final.items():
        prev, curr = initial[k]['cufile'], unit['cufile']
        n, size, calls = (curr[x] - prev[x] for x in ('commands', 'bytes', 'batches'))
        reads = unit['counts'][2]
        if (not 0 <= calls <= n <= reads or n > 32*calls
                or size != n*4096 or unit['counts'][3] != reads*2048
                or (reads and not n) or unit['counts'][8]):
            raise ValueError(f'inconsistent cuFile completion counters at {k}')
        logical += reads
        commands += n
        payload += size
        batches += calls
    if not logical:
        raise ValueError('no GDS traffic')
    return dict(logical_reads=logical, logical_bytes=logical*2048,
                cufile_commands=commands, cufile_bytes=payload, batches=batches,
                byte_ratio=payload/(logical*2048))
