"""Read-only paired media. One disjoint extent per block, independent of placement."""

import hashlib
import json
import os
from pathlib import Path

from .queue_ids import queue_assignment
from engram_ssd.qwen_reference import QwenSectorLayout


def artifact_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def count(spec):
    if spec.compact_groups_file:
        import numpy as np
        with np.load(spec.compact_groups_file, allow_pickle=False) as artifact:
            seed = int(artifact["seed"])
        return spec.compact_layout(seed).sector_count
    return QwenSectorLayout(sum(spec.sizes), 2 * spec.dim).sector_count


def _extents(specs, sizes, first):
    for spec, sectors in zip(specs, sizes, strict=True):
        if spec.compact_groups_file:
            first += (-first) % 4
        yield first, sectors
        first += sectors


def media_window(specs, resolve):
    sizes = [count(spec) for spec in specs]
    source = resolve(sum(sizes))
    base = source["first_lba"]
    if not sizes:
        return source
    last, length = list(_extents(specs, sizes, base))[-1]
    needed = last + length - base
    if needed != source["lba_count"]:
        source = resolve(needed)
        if source["first_lba"] != base:
            raise ValueError("verified window moved while aligning compact extents")
    return source


def mirror(specs, source, target):
    base = source["first_lba"]
    extents = list(_extents(specs, map(count, specs), base))
    end = base if not extents else sum(extents[-1])
    if (
        end - base != source["lba_count"]
        or source["raw_device_writes"] is not False
    ):
        raise ValueError("geometry does not match verified read-only window")
    target.mkdir(parents=True, exist_ok=False)
    blocks = {}
    fd = os.open(source["path"], os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        for spec, (first, sectors) in zip(specs, extents, strict=True):
            path = target / f"block-{spec.block}.bin"
            digest = hashlib.sha256()
            with path.open("xb") as out:
                for offset in range(0, sectors, 8192):
                    n = min(8192, sectors - offset) * 512
                    data = os.pread(fd, n, (first + offset) * 512)
                    if len(data) != n:
                        raise IOError("short reference read")
                    out.write(data)
                    digest.update(data)
            blocks[str(spec.block)] = dict(
                first=first,
                count=sectors,
                file=str(path),
                sha256=digest.hexdigest(),
                compact_unit_bytes=2048 if spec.compact_groups_file else None,
                compact_sha256=(artifact_digest(spec.compact_groups_file)
                                if spec.compact_groups_file else None),
                sizes=list(spec.sizes),
                dim=spec.dim,
            )
    finally:
        os.close(fd)
    return dict(source=source, blocks=blocks)


def extent(media, spec, compact=None):
    b = media["blocks"][str(spec.block)]
    source = media["source"]
    if (
        b.get("compact_sha256") != (compact.digest if compact else artifact_digest(spec.compact_groups_file)
                                     if spec.compact_groups_file else None)
        or (spec.compact_groups_file and (b.get("compact_unit_bytes") != 2048 or b["first"] % 4))
        or b["count"] != (compact.sector_count if compact else count(spec))
        or list(spec.sizes) != b["sizes"]
        or spec.dim != b["dim"]
        or b["first"] < source["first_lba"]
        or b["first"] + b["count"] > source["first_lba"] + source["lba_count"]
    ):
        raise ValueError("extent/geometry mismatch")
    return b


def raw_rows(image, ids, dim):
    import numpy as np

    per_sector = 512 // (2 * dim)
    return np.ascontiguousarray(
        image[
            (ids // per_sector)[:, None],
            (ids % per_sector)[:, None] * dim + np.arange(dim),
        ]
    )


def open_shared(owner_file, device):
    import torch
    from engram_ssd.v2 import NativeDeviceIo, StreamIsolatedIo

    owner = json.loads(Path(owner_file).read_text())
    rank = int(os.environ.get("ENGRAM_IO_RANK") or os.environ["RANK"])
    (c,) = owner["controllers"]
    topology = owner.get("queues_per_gpu")
    queues = topology or 1
    if c["clients"] != queue_assignment(queues, owner.get("swap_qids", False)):
        raise ValueError("unexpected global queue assignment")
    if topology:
        from .multi_queue import TopologyIo

        binding = TopologyIo(c["authorization"], device, owner["socket"], rank, queues, c["clients"])
    else:
        binding = NativeDeviceIo(
            [c["authorization"]], device=device, owner_socket=owner["socket"], rank=rank
        )
    green = None
    try:
        sms = int(os.environ.get("ENGRAM_ATTACH_NATIVE_SMS", "0"))
        if queues == 2 and sms != 2:
            raise ValueError("dual queue placement requires a two-SM Green Context")
        if sms:
            from engram_ssd.resources import GreenContext

            green = GreenContext(sms, device=device)
            if queues == 2 and green.assigned_sms != 2:
                raise RuntimeError(f"Green Context was assigned {green.assigned_sms} SMs")
            stream = None
            handle = green.stream
        else:
            stream = torch.cuda.Stream(device=device)
            handle = stream.cuda_stream
        wrapper = StreamIsolatedIo(binding, handle, device=device)
        wrapper.stream_owner = stream
        wrapper.green_resource = green
        return wrapper
    except BaseException:
        binding.close()
        if green:
            green.close()
        raise
