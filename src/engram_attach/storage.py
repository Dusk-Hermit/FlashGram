"""Deterministic random BF16 records. SSD paths are regular files opened for reads."""

import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from .raw import extent, raw_rows
from engram_ssd.records import random_records
from engram_ssd.qwen_reference import QwenSectorLayout, splitmix64
from engram_ssd.qwen_torch import QwenSsdEmbedding
from engram_ssd.v2 import (
    DevicePipelineV2,
    DeviceRelayIo,
    HotRecordArrays,
    RelayDiskSpec,
    TableSpec,
)


def records(spec, seed, start, count):
    offset = splitmix64(seed + spec.block) % (2**45)
    return random_records(offset + start, count, spec.dim)


def prepare_file(spec, directory, seed):
    path = spec.file(directory, seed)
    rows = sum(spec.sizes)
    layout = spec.compact_layout(seed) if spec.compact_groups_file else QwenSectorLayout(rows, 2 * spec.dim)
    if path.exists():
        if (
            not path.is_file()
            or path.is_symlink()
            or path.stat().st_size != 512 * layout.sector_count
        ):
            raise ValueError(f"invalid generated table: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            if spec.compact_groups_file:
                out.truncate(512 * layout.sector_count)
                image = np.memmap(out.name, mode="r+", dtype="<u2", shape=(layout.sector_count*256,))
                for start in range(0, rows, 32768):
                    count = min(rows-start, 32768)
                    sector, offset = layout.locate(np.arange(start, start+count))
                    dst = sector*256 + offset//2
                    image[dst[:, None] + np.arange(spec.dim)] = records(spec, seed, start, count)
                image.flush()
                del image
            else:
                chunk = layout.per_sector * 4096
                for start in range(0, rows, chunk):
                    count = min(chunk, rows - start)
                    packed = np.zeros(
                        ((count + layout.per_sector - 1) // layout.per_sector, 256),
                        dtype="<u2",
                    )
                    buf = np.zeros((len(packed) * layout.per_sector, spec.dim), dtype="<u2")
                    buf[:count] = records(spec, seed, start, count)
                    packed[:, : layout.per_sector * spec.dim] = buf.reshape(len(packed), -1)
                    out.write(packed.tobytes())
            out.flush()
            os.fsync(out.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError:
                if path.stat().st_size != layout.sector_count * 512:
                    raise
        finally:
            tmp.unlink(missing_ok=True)


def check_media_rows(
    table,
    backend,
    fmt,
    device,
    first,
    end,
    samples,
    image,
    spec,
    io_stream,
    wave_size=32,
    pipeline_type=DevicePipelineV2,
    read_seed=0,
    compact_index=None,
):
    # A separate cold planner keeps the configured fixed and dynamic caches pristine.
    heads = samples.shape[1]
    pipe = pipeline_type(
        [table],
        {},
        capacity=heads,
        wave_size=wave_size,
        device=device,
        cache_enabled=False,
        record_format=fmt,
        compact_index=compact_index,
    )
    pipe.layer_id = spec.block
    pipe.read_seed = read_seed
    adapter = None
    try:
        adapter = QwenSsdEmbedding(
            pipe, backend, heads=heads, row_start=first, row_end=end, owns_backend=False
        )
        adapter.prefetch_stream = io_stream
        before = sum(r["commands"] for r in backend.stats())
        for rows in samples:
            ids = torch.as_tensor(rows, device=device).reshape(1, -1)
            adapter.start_prefetch(ids, ids)
            returned = adapter(ids).view(torch.int16).cpu().numpy().view(np.uint16)
            adapter.finish_batch()
            if not np.array_equal(
                returned.reshape(heads, -1), (table.layout.read_rows(image, rows) if compact_index is not None else raw_rows(image, rows, spec.dim))
            ):
                raise ValueError(f"raw oracle mismatch at block {spec.block}")
        torch.cuda.synchronize(device)
        commands = sum(r["commands"] for r in backend.stats()) - before
        if commands <= 0:
            raise ValueError("cold raw oracle observed zero commands")
        return commands
    finally:
        if adapter:
            adapter.close()
        else:
            pipe.close()


class Store:
    def __init__(
        self, spec, directory, seed, rank, tp, capacity, device, media=None, shared=None, layouts=None
    ):
        if spec.storage == 'gds':
            raise ValueError('GDS requires the 0.35 staged provider with a validated 4 KiB window')
        self.spec = spec
        total_heads = len(spec.sizes)
        h0, h1 = total_heads * rank // tp, total_heads * (rank + 1) // tp
        if h1 == h0:
            raise ValueError("each TP rank needs at least one Engram lookup head")
        self.h0, self.h1 = h0, h1
        self.first = sum(spec.sizes[:h0])
        end = sum(spec.sizes[:h1])
        self.adapter = None
        self.developer = None
        self.table = None
        self.stream = torch.cuda.Stream(device=device)
        self.end = end
        layouts = {} if layouts is None else layouts
        compact = gpu_index = None
        if spec.compact_groups_file:
            key = (Path(spec.compact_groups_file).resolve(), tuple(spec.sizes), seed, spec.dim, device)
            if key not in layouts:
                layouts[key] = spec.compact_layout(seed)
            compact = layouts[key]
            if spec.storage != "hbm":
                gpu_key = ("gpu-index", compact.digest, device)
                if gpu_key not in layouts:
                    layouts[gpu_key] = compact.device_index(device)
                gpu_index = layouts[gpu_key]
        self.extent = extent(media, spec, compact) if media else None
        self.raw = media is not None
        first_lba = self.extent["first"] if media else 0
        layout = compact or QwenSectorLayout(sum(spec.sizes), 2 * spec.dim)
        path = Path(self.extent["file"]) if media else spec.file(directory, seed)
        image = (
            np.memmap(path, mode="r", dtype="<u2", shape=(layout.sector_count, 256))
            if media
            else None
        )

        def row_range(start, n):
            return (
                (layout.read_rows(image, np.arange(start, start + n)) if compact else raw_rows(image, np.arange(start, start + n), spec.dim))
                if media
                else records(spec, seed, start, n)
            )

        if spec.storage == "native" and (shared is None or not media):
            raise ValueError("native requires managed queue and verified media")
        if spec.storage == "hbm":
            self.table = torch.empty(
                (end - self.first, spec.dim), dtype=torch.bfloat16, device=device
            )
            for i in range(self.first, end, 32768):
                x = row_range(i, min(32768, end - i))
                self.table[i - self.first : i - self.first + len(x)].copy_(
                    torch.from_numpy(x).view(torch.bfloat16)
                )
            return
        if (
            not path.is_file()
            or path.is_symlink()
            or path.stat().st_size != layout.sector_count * 512
        ):
            raise ValueError(f"missing or invalid SSD table {path}")
        hot = {}
        if spec.fixed_ids_file:
            selected = np.load(spec.fixed_ids_file, mmap_mode="r", allow_pickle=False)
            if (
                selected.ndim != 1
                or selected.dtype not in (np.dtype("int32"), np.dtype("int64"))
                or (
                    len(selected)
                    and (selected[0] < 0 or selected[-1] >= sum(spec.sizes))
                )
                or np.any(selected[1:] <= selected[:-1])
            ):
                raise ValueError(
                    "fixed_ids_file must contain sorted unique global row IDs from this module"
                )
            lo, hi = selected.searchsorted([self.first, end])
            if lo < hi:
                keys = np.ascontiguousarray(selected[lo:hi], dtype=np.int64)
                image = np.memmap(
                    path, mode="r", dtype="<u2", shape=(layout.sector_count, 256)
                )
                values = np.empty((len(keys), spec.dim), dtype="<u2")
                for i in range(0, len(keys), 32768):
                    rows = keys[i : i + 32768]
                    values[i : i + len(rows)] = (compact.read_rows(image, rows) if compact
                                                  else raw_rows(image, rows, spec.dim))
                hot = HotRecordArrays(
                    keys.ctypes.data, values.ctypes.data, len(keys), (keys, values)
                )
        elif spec.fixed_rows_per_head:
            ids, vals, start = [], [], self.first
            for size in spec.sizes[h0:h1]:
                count = spec.fixed_rows_per_head
                ids.append(np.arange(start, start + count, dtype=np.int64))
                vals.append(row_range(start, count))
                start += size
            keys, values = np.concatenate(ids), np.concatenate(vals)
            hot = HotRecordArrays(
                keys.ctypes.data, values.ctypes.data, len(keys), (keys, values)
            )
        cap = capacity * (h1 - h0)
        wave = (
            int(os.environ.get("ENGRAM_ATTACH_RELAY_WAVE", "32"))
            if spec.storage == "relay"
            else 32
        )
        pipeline_type = DevicePipelineV2
        if spec.read_order == "shuffled" and spec.developer_saving is None:
            from .submission import ShuffledReadPipeline

            pipeline_type = ShuffledReadPipeline
        pipe = pipeline_type(
            [
                TableSpec(
                    layout,
                    base_lba=first_lba,
                    window_first=first_lba,
                    window_count=layout.sector_count,
                )
            ],
            hot,
            capacity=cap,
            wave_size=wave,
            device=device,
            cache_sets=spec.dynamic_sets_per_rank,
            cache_ways=32,
            cache_enabled=bool(hot or spec.dynamic_sets_per_rank),
            record_format="engram_bf16_80" if spec.dim == 80 else "qwen_bf16",
            hot_index="hash",
            compact_index=gpu_index,
        )
        backend = None
        try:
            pipe.layer_id = spec.block
            rank_env = os.environ.get("ENGRAM_IO_RANK", os.environ.get("RANK"))
            global_rank = int(rank_env) if rank_env is not None else (
                torch.distributed.get_rank() if torch.distributed.is_initialized() else rank
            )
            pipe.read_seed = splitmix64(seed + (global_rank << 32) + spec.block) & 0x7fffffff
            if os.environ.get("ENGRAM_ATTACH_TRACE") == "1":
                pipe.enable_profile(512)
            if spec.storage == "native":
                shared.validate(pipe)
                backend = shared
            else:
                target = Path(media["source"]["path"]) if media else path
                backend = DeviceRelayIo(
                    [
                        RelayDiskSpec(
                            target, first_lba, layout.sector_count, allow_raw=self.raw
                        )
                    ],
                    capacity=cap,
                    wave_size=wave,
                    device=device,
                )
            self.adapter = QwenSsdEmbedding(
                pipe,
                backend,
                heads=h1 - h0,
                row_start=self.first,
                row_end=end,
                decode_mode=spec.decode,
                owns_backend=backend is not shared,
            )
            self.adapter.prefill_mode = spec.prefill
            self.oracle = None
            if media:
                bounds = np.cumsum((0,) + spec.sizes)
                samples = np.stack(
                    [
                        bounds[h0:h1],
                        (bounds[h0:h1] + bounds[h0 + 1 : h1 + 1]) // 2,
                        bounds[h0 + 1 : h1 + 1] - 1,
                    ]
                )
                if compact:
                    # Include front groups (possibly split across ranks/orders) as well as tail rows.
                    front = samples[0].copy()
                    for col in range(h0, h1):
                        keys = compact.selected[col // 8]
                        if len(keys):
                            front[col-h0] = bounds[col] + int(keys[0]) % compact.reference_sizes[col]
                    samples = np.vstack((samples,front))
                self.oracle = check_media_rows(
                    pipe.tables[0],
                    backend,
                    pipe.record_format,
                    device,
                    self.first,
                    end,
                    samples,
                    image,
                    spec,
                    self.adapter.prefetch_stream,
                    wave_size=wave,
                    pipeline_type=pipeline_type,
                    read_seed=pipe.read_seed,
                    compact_index=pipe.compact_index,
                )
            if spec.developer_saving is not None:
                from .developer import ControlledReads

                self.developer = ControlledReads(self.adapter, spec, first_lba)
        except BaseException:
            if self.adapter is not None:
                self.adapter.close()
            else:
                if backend and backend is not shared:
                    backend.close()
                pipe.close()
            raise

    def start(self, ids, phases):
        self.ids = ids
        if self.developer is not None:
            self.developer.start(ids)
        elif self.adapter is not None:
            self.adapter.set_token_phases(phases)
            self.adapter.start_prefetch(ids, ids)
        else:
            self.stream.wait_stream(torch.cuda.current_stream(ids.device))
            with torch.cuda.stream(self.stream):
                self.values = self.table[ids - self.first].flatten(1)
                ids.record_stream(self.stream)

    def take(self):
        if self.developer is not None:
            return self.developer.take(self.decode_values)
        if self.adapter is not None:
            values = self.adapter(self.ids)
            return self.decode_values(values)
        current = torch.cuda.current_stream(self.table.device)
        current.wait_stream(self.stream)
        self.values.record_stream(current)
        return self.decode_values(self.values)

    def decode_values(self, values):
        if self.raw:
            from engram_ssd.pressure_model import finite_values

            return finite_values(values)
        return values

    def close(self):
        if self.adapter is not None:
            self.adapter.close()
            self.adapter = None
        self.developer = None
        self.table = None
        self.values = None
        self.ids = None
