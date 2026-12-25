"""GPU-owned V2 coordinator. Serving methods never observe device results.

Static upper bounds determine the enqueued DAG, not GPU-derived IO counts.
One serialized producer stream per instance. The caller must order output
consumption before reuse (the Torch adapter supplies CUDA events).
"""

import ctypes as c
import math
import os
from dataclasses import dataclass
from pathlib import Path

from .layout import validate_record
from .policies import POLICIES
from .sector_layout import SectorPackedLayout

ROOT = Path(__file__).resolve().parents[1]
MODES = {"bypass": 0, "read_only": 1, "read_write": 2}
RECORD_FORMATS = {
    "deepseek_fp8": (0, 264, 256),
    "deepseek_fp8_external": (4, 256, 256),
    "qwen_fp8": (1, 160, 160),
    "qwen_bf16": (2, 320, 160),
    "hy_bf16_96": (5, 192, 96),
    "engram_bf16_80": (3, 160, 80),
}
PROFILE_STAGES = (
    "prefetch",
    "planned",
    "ready",
    "need",
    "handoff",
    "commit_start",
    "commit_end",
    "block_start",
    "block_end",
    "batch_end_need",
    "batch_end",
    "hashed",
    "dedup_done",
    "lookup_done",
)
PROFILE_WIDTH = 33


class TableABI(c.Structure):
    _fields_ = (
        [(n, c.c_int64) for n in ("row_start", "row_count", "group_base")]
        + [(n, c.c_uint64) for n in ("base_lba", "window_first", "window_count")]
        + [("sectors", c.c_int), ("disk", c.c_int)]
    )


@dataclass(frozen=True)
class TableSpec:
    layout: SectorPackedLayout
    base_lba: int = 0
    disk: int = 0
    window_first: int = 0
    window_count: int | None = None

    def native(self):
        count = (
            self.window_count
            if self.window_count is not None
            else max(1, self.layout.sector_count)
        )
        for value in (self.base_lba, self.disk, self.window_first, count):
            if type(value) is not int:
                raise ValueError("table fields must be exact integers")
        if (
            not 0 <= self.disk < 256
            or self.window_first < 0
            or count < 1
            or self.window_first + count >= 2**64
            or self.base_lba < self.window_first
            or self.base_lba + self.layout.sector_count > self.window_first + count
        ):
            raise ValueError("table outside authorized window")
        return TableABI(
            self.layout.row_start,
            self.layout.row_count,
            0,
            self.base_lba,
            self.window_first,
            count,
            self.layout.group_sectors,
            self.disk,
        )


class PipelineView(c.Structure):
    _fields_ = [
        (n, c.c_void_p)
        for n in (
            "unique_rows",
            "unique_count",
            "inverse",
            "mode_bits",
            "sources",
            "lbas",
            "sector_counts",
            "disks",
            "read_count",
            "error",
            "staging",
            "records",
            "output",
        )
    ] + [(n, c.c_int) for n in ("capacity", "wave_size", "staging_stride")]


class StreamView(c.Structure):
    _fields_ = [("view",PipelineView)] + [(n,c.c_void_p) for n in
        ("group_begin","group_end","order","payload_offsets","scale_offsets","dispatch")] + [("layer",c.c_uint64)]


@dataclass(frozen=True)
class DeviceTicket:
    generation: int
    view: PipelineView


@dataclass(frozen=True)
class HotRecordArrays:
    """Contiguous initialized host arrays, for multi-GB startup assets only."""

    keys_pointer: int
    records_pointer: int
    count: int
    owner: object


class DevicePipelineV2:
    def __init__(
        self,
        tables,
        hot_records=None,
        *,
        capacity=4096,
        cache_sets=4,
        cache_ways=32,
        cache_policy="set_lru",
        wave_size=32,
        device=0,
        warp_lru=True,
        small_batch_fastpath=True,
        cache_enabled=True,
        hot_index="binary",
        record_format="deepseek_fp8",
        global_scale=1.0,
        compact_index=None,
    ):
        if (
            type(capacity) is not int
            or not 1 <= capacity <= 2**24
            or type(wave_size) is not int
            or not 1 <= wave_size <= 32
            or cache_policy not in POLICIES
            or type(cache_enabled) is not bool
            or hot_index not in ("binary", "hash")
            or record_format not in RECORD_FORMATS
            or isinstance(global_scale, bool)
            or not isinstance(global_scale, (int, float))
            or not math.isfinite(global_scale)
            or global_scale <= 0
        ):
            raise ValueError("invalid V2 capacity/wave/policy")
        self.tables = tuple(tables)
        self.record_format = record_format
        format_id, self.record_bytes, self.dimensions = RECORD_FORMATS[record_format]
        for table in self.tables:
            if format_id and (
                table.layout.group_sectors != 1
                or getattr(table.layout, "row_bytes", None) != self.record_bytes
            ):
                raise ValueError(
                    "Qwen pipeline requires matching sector-packed records"
                )
            if not format_id and table.layout.group_sectors == 1:
                raise ValueError("DeepSeek pipeline requires center-scale layout")
        self.cache_enabled = cache_enabled
        if not cache_enabled:
            cache_sets = 0
        self.capacity, self.wave_size, self.device = capacity, wave_size, device
        self.cache_sets, self.cache_ways = cache_sets, cache_ways
        native = (TableABI * len(self.tables))(*(t.native() for t in self.tables))
        if isinstance(hot_records, HotRecordArrays):
            if (
                type(hot_records.count) is not int
                or not 0 <= hot_records.count < 2**31
                or (
                    hot_records.count
                    and not (hot_records.keys_pointer and hot_records.records_pointer)
                )
            ):
                raise ValueError("invalid hot host arrays")
            hot_count = hot_records.count
            hot_keys = c.c_void_p(hot_records.keys_pointer)
            hot_data = c.c_void_p(hot_records.records_pointer)
        else:
            hot = hot_records or {}
            hot_rows = sorted(hot)
            if any(type(r) is not int or not 0 <= r < 2**63 - 1 for r in hot_rows):
                raise ValueError("invalid V2 hot keys")
            if format_id:
                if any(
                    not isinstance(hot[r], bytes) or len(hot[r]) != self.record_bytes
                    for r in hot_rows
                ):
                    raise ValueError("hot record width differs from model codec")
                packed = b"".join(hot[r] for r in hot_rows)
            else:
                packed = b"".join(validate_record(hot[r]) for r in hot_rows)
            hot_keys = (c.c_int64 * len(hot_rows))(*hot_rows)
            hot_data = c.c_char_p(packed)
            hot_count = len(hot_rows)
        if not cache_enabled and hot_count:
            raise ValueError("uncached pipeline cannot contain hot records")
        self.lib = c.CDLL(str(ROOT / "build/libengram_components.so"))
        pv = c.c_void_p
        self.lib.eg_last_error.restype = c.c_char_p
        self.lib.eg_v2_open.argtypes = [
            c.c_int,
            c.c_int,
            c.POINTER(TableABI),
            c.c_int,
            pv,
            pv,
            c.c_int,
            c.c_int,
            c.c_int,
            c.c_int,
            c.c_int,
        ]
        self.lib.eg_v2_open.restype = pv
        self.lib.eg_v3_open.argtypes = self.lib.eg_v2_open.argtypes + [
            c.c_int,
            c.c_float,
        ]
        self.lib.eg_v3_open.restype = pv
        self.lib.eg_v3_publish_raw.argtypes = [pv, pv, c.c_int, pv]
        self.lib.eg_v3_mask_rows.argtypes = [pv, pv, c.c_int, c.c_int64, c.c_int64, pv]
        self.lib.eg_v3_preload.argtypes = [pv, pv, pv, c.c_int]
        self.lib.eg_v3_preload_resident.argtypes = [pv, c.POINTER(c.c_uint64)]
        self.lib.eg_v3_reset_startup.argtypes = [pv]
        self.lib.eg_v3_io_totals.argtypes = [pv, pv, pv]
        self.lib.eg_v3_draft_stage_enable.argtypes = [pv]
        self.lib.eg_v3_draft_stats.argtypes = [pv,c.POINTER(c.c_uint64)]
        self.lib.eg_v3_draft_profile_begin.argtypes = [pv, pv]
        self.lib.eg_v3_draft_profile_end.argtypes = [pv]
        self.lib.eg_v3_draft_profile_view.argtypes = [pv, c.POINTER(pv), c.POINTER(pv), c.POINTER(c.c_int)]
        self.lib.eg_v3_draft_stage_publish.argtypes = [pv, pv]
        self.lib.eg_v3_draft_stage_clear.argtypes = [pv, pv]
        self.lib.eg_v3_cache_fingerprint.argtypes = [pv, c.POINTER(c.c_uint64)]
        self.lib.eg_v2_begin.argtypes = [
            pv,
            pv,
            pv,
            pv,
            c.c_int,
            c.c_int,
            pv,
            c.POINTER(PipelineView),
        ]
        self.lib.eg_v2_mock_wave.argtypes = [
            pv,
            c.c_int,
            pv,
            c.c_uint64,
            c.c_uint64,
            c.c_int,
            c.c_int,
            pv,
        ]
        self.lib.eg_v2_extract_wave.argtypes = [pv, c.c_int, pv]
        self.lib.eg_v2_finish.argtypes = [pv, pv]
        self.lib.eg_v2_publish.argtypes = [pv, pv]
        self.lib.eg_v2_publish_to.argtypes = [pv, pv, c.c_int, pv]
        self.lib.eg_v2_commit.argtypes = [pv, pv]
        self.lib.eg_v2_copy_output.argtypes = [pv, pv, c.c_int, pv]
        self.lib.eg_v2_matrix_input.argtypes = [
            pv,
            pv,
            c.c_int,
            c.c_int,
            c.c_int,
            c.c_int,
            c.c_int,
            c.c_int64,
            c.c_int64,
            pv,
            c.c_int,
            c.c_int,
            c.c_int,
            pv,
            c.POINTER(pv),
            c.POINTER(pv),
            c.POINTER(pv),
        ]
        self.lib.eg_v2_cache_view.argtypes = [pv, c.POINTER(pv), c.POINTER(c.c_uint64)]
        self.lib.eg_v2_memory.argtypes = [pv, c.POINTER(c.c_uint64)]
        self.lib.eg_v2_close.argtypes = [pv]
        self.lib.eg_v2_assert_success.argtypes = [pv, pv]
        self.lib.eg_v2_kernel_options.argtypes = [pv, c.c_int, c.c_int]
        self.lib.eg_v2_hot_index.argtypes = [pv, c.c_int]
        self.lib.eg_v2_share_staging.argtypes = [pv, pv]
        self.lib.eg_v2_profile_enable.argtypes = [pv, c.c_int]
        self.lib.eg_v2_profile_begin.argtypes = [pv, pv]
        self.lib.eg_v2_profile_mark.argtypes = [pv, c.c_int, pv]
        self.lib.eg_v2_profile_view.argtypes = [
            pv,
            c.POINTER(pv),
            c.POINTER(pv),
            c.POINTER(c.c_int),
        ]
        self.lib.eg_v2_profile_bind_dispatch.argtypes = [pv, pv]
        self.lib.eg_v2_request_phases.argtypes = [
            pv,
            pv,
            pv,
            pv,
            c.c_int,
            c.c_int,
            pv,
            c.POINTER(pv),
        ]
        opener = self.lib.eg_v3_open
        self.compact_index = compact_index
        extra = ()
        if compact_index is not None:
            idx = compact_index
            if (len(self.tables) != 1 or idx.meta.device.index != device
                or tuple(idx.primes) != self.tables[0].layout.reference_sizes or (not idx.prefix and getattr(idx,"natural",False) is not True)):
                raise ValueError("compact index and table geometry/device differ")
            opener = (self.lib.eg_v3_open_compact_2k if getattr(self.tables[0].layout, "unit_sectors", 1) == 4
                      else self.lib.eg_v3_open_compact)
            opener.argtypes = self.lib.eg_v3_open.argtypes + [pv, pv, pv, pv, c.c_int, c.c_int]
            opener.restype = pv
            self.compact_meta = self.tables[0].layout.device_meta(idx)
            extra = (self.compact_meta.data_ptr(), idx.directory.data_ptr(), idx.low.data_ptr(),
                     idx.packed.data_ptr(), len(idx.primes), idx.prefix // 8)
        self.handle = opener(
            device,
            capacity,
            native,
            len(native),
            hot_keys,
            hot_data,
            hot_count,
            cache_sets,
            cache_ways,
            POLICIES[cache_policy],
            wave_size,
            format_id,
            global_scale,
            *extra,
        )
        if not self.handle:
            raise RuntimeError(self.lib.eg_last_error().decode())
        try:
            self.check(self.lib.eg_v2_hot_index(self.handle, hot_index == "hash"))
            if type(warp_lru) is not bool or type(small_batch_fastpath) is not bool:
                raise ValueError("kernel options must be bool")
            self.check(
                self.lib.eg_v2_kernel_options(
                    self.handle, warp_lru, small_batch_fastpath
                )
            )
        except BaseException:
            self.close()
            raise
        self.generation = 0
        self.stream = None
        self.staging_owner = None
        self.staging_borrowers = []
        self.profile_capacity = 0

    def enable_profile(self, capacity=4096):
        if type(capacity) is not int or not 1 <= capacity <= 2**20:
            raise ValueError("profile capacity must be 1..2^20")
        self.lib.eg_v2_profile_width.argtypes=[]
        self.lib.eg_v2_profile_width.restype=c.c_int
        if self.lib.eg_v2_profile_width()!=PROFILE_WIDTH:
            raise ValueError("profile schema differs from loaded CUDA library; rebuild components")
        self.check(self.lib.eg_v2_profile_enable(self.handle, capacity))
        self.profile_capacity = capacity

    def bind_profile_dispatch(self, metadata):
        """Initialization-only device pointer to stable [dispatch_id, execution]."""
        self.check(self.lib.eg_v2_profile_bind_dispatch(self.handle, metadata))

    def preload_host_arrays(self, arrays, *, require_exact=True):
        """Startup-only chronological seed; caller guarantees distinct keys.

        Ranking loaders validate key uniqueness. This method intentionally uses
        host copies/waits; it is never called while serving or during Graph capture.
        On failure destroy the handle rather than using a partially seeded cache.
        """
        if (
            not isinstance(arrays, HotRecordArrays)
            or type(arrays.count) is not int
            or arrays.count < 0
            or type(require_exact) is not bool
        ):
            raise ValueError("contiguous ranked host seed arrays required")
        if arrays.count and not (arrays.keys_pointer and arrays.records_pointer):
            raise ValueError("null seed array")
        for first in range(0, arrays.count, self.capacity):
            n = min(self.capacity, arrays.count - first)
            self.check(
                self.lib.eg_v3_preload(
                    self.handle,
                    arrays.keys_pointer + first * 8,
                    arrays.records_pointer + first * self.record_bytes,
                    n,
                )
            )
        count = c.c_uint64()
        self.check(self.lib.eg_v3_preload_resident(self.handle, c.byref(count)))
        result = {
            "submitted_rows": arrays.count,
            "resident_rows": count.value,
            "exact_initial_residency": arrays.count == count.value,
            "initial_conflict_lost_rows": arrays.count-count.value,
            "initial_conflict_loss_fraction": (arrays.count-count.value)/arrays.count if arrays.count else 0.0,
            "require_exact_initial_residency": require_exact,
            "order": "caller_supplied_chronological",
        }
        if require_exact and not result["exact_initial_residency"]:
            raise ValueError(
                "set conflicts prevent identical initial warm set; not a fair pinning counterfactual"
            )
        return result

    def accumulate_io_totals(self, output, stream=0):
        """Caller owns a zeroed nine-u64 device buffer; no host observation."""
        self.check(self.lib.eg_v3_io_totals(self.handle, output, stream))

    def enable_draft_stage(self):
        """Allocate bounded immutable-row staging before the first submission."""
        self.check(self.lib.eg_v3_draft_stage_enable(self.handle))

    def publish_draft_stage(self, stream=0):
        """After readonly IO completion, snapshot rows without changing cache.

        Caller owns stream ordering and must observe the device error before
        reusing a failed pipeline. This operation is CUDA-Graph capturable.
        """
        if getattr(self, "pending_commit", False):
            raise RuntimeError("draft publish before maintenance retirement")
        self.check(self.lib.eg_v3_draft_stage_publish(self.handle, stream))

    def draft_profile_begin(self, stream=0):
        self.check(self.lib.eg_v3_draft_profile_begin(self.handle, stream))

    def draft_stats(self):
        values=(c.c_uint64*10)()
        self.check(self.lib.eg_v3_draft_stats(self.handle,values))
        return dict(zip(('references','unique','planned_reads','planned_bytes','fixed_hits',
            'dynamic_hits','misses','prior_stage_hits','error','target_stage_hits'),values))

    def draft_profile_end(self):
        self.check(self.lib.eg_v3_draft_profile_end(self.handle))

    def clear_draft_stage(self, stream=0):
        """Retire staging after consumers on the serialized preparation stream."""
        self.check(self.lib.eg_v3_draft_stage_clear(self.handle, stream))

    def cache_fingerprint(self):
        """Quiescent diagnostic only; noncryptographic full metadata/resident-data digest."""
        if getattr(self, "pending_commit", False):
            raise RuntimeError("cache observation before maintenance retirement")
        values = (c.c_uint64 * 5)()
        self.check(self.lib.eg_v3_cache_fingerprint(self.handle, values))
        return {"resident_rows": values[0], "metadata": [values[1], values[2]],
                "resident_payload": [values[3], values[4]],
                "scope": "all policy metadata and resident payload; diagnostic fingerprint, not cryptographic proof"}

    def reset_startup(self):
        """Explicit quiescent startup reset; preserves all captured addresses."""
        if getattr(self, "pending_commit", False):
            raise RuntimeError("startup cannot reset pending cache maintenance")
        self.check(self.lib.eg_v3_reset_startup(self.handle))

    def profile_begin(self, stream=0):
        if self.profile_capacity:
            self.check(self.lib.eg_v2_profile_begin(self.handle, stream))

    def profile_mark(self, stage, stream=0):
        if self.profile_capacity:
            self.check(
                self.lib.eg_v2_profile_mark(
                    self.handle, PROFILE_STAGES.index(stage), stream
                )
            )

    def reset_profile(self):
        """Quiescent RPC only: reset observations, preserving cache and queue state."""
        self.lib.eg_v2_profile_reset.argtypes=[c.c_void_p]
        self.check(self.lib.eg_v2_profile_reset(self.handle))

    def profile_snapshot(self, *, draft=False):
        """Explicit observation AFTER caller quiesces all producers/consumers."""
        import struct

        from .cuda_control import CudaControl

        records, state, capacity = c.c_void_p(), c.c_void_p(), c.c_int()
        self.check(
            (self.lib.eg_v3_draft_profile_view if draft else self.lib.eg_v2_profile_view)(
                self.handle, c.byref(records), c.byref(state), c.byref(capacity)
            )
        )
        if not capacity.value:
            return {"attempted": 0, "dropped": 0, "records": []}
        runtime = CudaControl(self.device)
        attempted = struct.unpack("<Q", runtime.download(state.value, 8))[0]
        count = min(attempted, capacity.value)
        raw = runtime.download(records.value, count * PROFILE_WIDTH * 8)
        rows = []
        for i in range(count):
            values = struct.unpack_from(
                f"<{PROFILE_WIDTH}Q", raw, i * PROFILE_WIDTH * 8
            )
            rows.append(
                {
                    "batch": i,
                    "operation": "speculative_prefetch" if values[25] == 4 else "target_lookup",
                    "dispatch_id": values[24] or None,
                    "execution": {
                        0: "unknown",
                        1: "eager",
                        2: "full_graph",
                        3: "piecewise_graph",
                        4: "draft_prefetch",
                    }.get(values[25], "unknown"),
                    "phase": "mixed"
                    if values[14] and values[15]
                    else "prefill"
                    if values[14]
                    else "decode"
                    if values[15]
                    else "empty",
                    "prefill_tokens": values[14],
                    "decode_tokens": values[15],
                    "timestamps_ns": {
                        name: values[j]
                        for j, name in enumerate(PROFILE_STAGES)
                        if values[j]
                    } | {name:values[i] for i,name in enumerate(("cache_done","submitted","io_done"),30) if values[i]},
                    "counters": dict(
                        zip(
                            (
                                "references",
                                "unique",
                                "reads",
                                "planning_error",
                                "hot_hits",
                                "dynamic_hits",
                                "misses",
                                "sectors",
                            ),
                            values[16:],
                        )
                    ),
                }
            )
        for i,row in enumerate(rows):
            values=struct.unpack_from(f"<{PROFILE_WIDTH}Q",raw,i*PROFILE_WIDTH*8)
            row['reference_hits']=dict(zip(('hot','dynamic','miss','draft'),values[26:30]))
            row['valid_local_references']=sum(values[26:30])
            counters = row['counters']
            counters['draft_stage_hits'] = (counters['unique'] - counters['hot_hits']
                - counters['dynamic_hits'] - counters['misses']) if not counters['planning_error'] else 0
        return {
            "attempted": attempted,
            "dropped": max(0, attempted - count),
            "records": rows,
        }

    def share_staging(self, owner):
        """Initialization-only; serialized IO must protect the shared DMA scratch."""
        if self.staging_owner is not None or not self.handle or not owner.handle:
            raise ValueError("invalid staging owner")
        self.check(self.lib.eg_v2_share_staging(self.handle, owner.handle))
        self.staging_owner = owner
        owner.staging_borrowers.append(self)

    def check(self, code):
        if code:
            raise RuntimeError(self.lib.eg_last_error().decode())

    def matrix_input(
        self,
        indices,
        *,
        bits,
        tokens,
        heads,
        local_heads,
        head_start,
        row_stride,
        column_stride,
        phases=0,
        active_tokens=None,
        decode_tokens=0,
        decode_mode="read_write",
        prefill_mode="read_write",
        stream=0,
    ):
        if not self.handle or decode_mode not in MODES or prefill_mode not in MODES:
            raise ValueError("closed pipeline or invalid decode mode")
        rows, count, modes = c.c_void_p(), c.c_void_p(), c.c_void_p()
        function = self.lib.eg_v2_matrix_input
        extra = []
        if prefill_mode != "read_write":
            function = self.lib.eg_v2_matrix_input_policy
            function.argtypes = self.lib.eg_v2_matrix_input.argtypes[:13] + [c.c_int] + self.lib.eg_v2_matrix_input.argtypes[13:]
            extra = [MODES[prefill_mode]]
        self.check(
            function(
                self.handle,
                indices,
                bits,
                tokens,
                heads,
                local_heads,
                head_start,
                row_stride,
                column_stride,
                phases,
                tokens if active_tokens is None else active_tokens,
                decode_tokens,
                MODES[decode_mode],
                *extra,
                stream,
                c.byref(rows),
                c.byref(count),
                c.byref(modes),
            )
        )
        return rows.value, count.value, modes.value

    def request_phases(
        self, is_prefilling, token_to_request, *, requests, tokens, valid=0, stream=0
    ):
        out = c.c_void_p()
        self.check(
            self.lib.eg_v2_request_phases(
                self.handle,
                is_prefilling,
                token_to_request,
                valid,
                requests,
                tokens,
                stream,
                c.byref(out),
            )
        )
        return out.value

    def submit_device(
        self,
        rows,
        count,
        backend,
        *,
        modes=0,
        mode="read_write",
        stream=0,
        output=0,
        references=None,
        reference_bound=None,
        enqueue_ready=None,
        defer_commit=False,
        fused_output=True,
        raw_output=False,
    ):
        if not self.handle or not rows or not count or mode not in MODES:
            raise ValueError("invalid/closed V2 submission")
        if type(raw_output) is not bool or (
            raw_output and (not output or self.record_format == "deepseek_fp8")
        ):
            raise ValueError("raw output requires an explicit Qwen output buffer")
        if self.stream is not None and self.stream != stream:
            raise ValueError("V2 workspace requires one serialized producer stream")
        if getattr(backend, "requires_nondefault_stream", False) and not stream:
            raise ValueError(
                "relay requires a dedicated nonblocking stream; legacy default-stream waits can deadlock"
            )
        if output and (
            type(references) is not int or not 0 <= references <= self.capacity
        ):
            raise ValueError("invalid output reference bound")
        if enqueue_ready is not None and not callable(enqueue_ready):
            raise ValueError("ready enqueue hook must be callable")
        if type(defer_commit) is not bool:
            raise ValueError("defer_commit must be bool")
        if type(fused_output) is not bool:
            raise ValueError("fused_output must be bool")
        if getattr(self, "pending_commit", False):
            raise RuntimeError("previous maintenance must be enqueued before reuse")
        backend.validate(self)
        bound = (
            reference_bound
            if reference_bound is not None
            else (references if references is not None else self.capacity)
        )
        if type(bound) is not int or not 0 <= bound <= self.capacity:
            raise ValueError("invalid initial reference upper bound")
        bound = max(1, bound)
        self.stream = stream
        view = PipelineView()
        self.check(
            self.lib.eg_v2_begin(
                self.handle,
                rows,
                count,
                modes,
                MODES[mode],
                bound,
                stream,
                c.byref(view),
            )
        )
        if self.profile_capacity:
            self.check(self.lib.eg_v2_profile_mark(self.handle,31,stream))
        if getattr(backend,"supports_streaming",False):
            backend.enqueue_pipeline(self,view,stream)
        else:
            for begin in range(0, bound, self.wave_size):
                backend.enqueue_wave(self, view, begin, stream)
                self.check(self.lib.eg_v2_extract_wave(self.handle, begin, stream))
        if self.profile_capacity:
            self.check(self.lib.eg_v2_profile_mark(self.handle,32,stream))
        if raw_output:
            self.check(
                self.lib.eg_v3_publish_raw(self.handle, output, references, stream)
            )
            view.output = output
        elif output and fused_output:
            self.check(
                self.lib.eg_v2_publish_to(self.handle, output, references, stream)
            )
            view.output = output
        else:
            self.check(self.lib.eg_v2_publish(self.handle, stream))
        if output and not fused_output and not raw_output:
            self.check(
                self.lib.eg_v2_copy_output(self.handle, output, references, stream)
            )
        if hasattr(self, 'front_reads'):
            fn = self.lib.eg_v3_zone_totals
            fn.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_uint64, c.c_void_p]
            self.check(fn(self.handle, self.totals.data_ptr(), self.front_reads.data_ptr(), self.tail_lba, stream))
        elif hasattr(self,'totals'):
            fn=self.lib.eg_ch6_io_totals
            fn.argtypes=[c.c_void_p,c.c_void_p,c.c_void_p]
            self.check(fn(self.handle,self.totals.data_ptr(),stream))
        if enqueue_ready is not None:
            # Called NOW to enqueue a CUDA dependency during initial submission,
            # never invoked later as a host callback when the IO completes.
            enqueue_ready(view, stream)
        self.pending_commit = defer_commit and self.cache_sets > 0
        if not defer_commit:
            self.check(self.lib.eg_v2_commit(self.handle, stream))
        self.generation += 1
        return DeviceTicket(self.generation, view)

    def mask_ownership(self, rows, references, first, end, *, stream=0):
        """Mask nonlocal ETP rows in-place on GPU; directory keeps full table geometry."""
        self.check(
            self.lib.eg_v3_mask_rows(self.handle, rows, references, first, end, stream)
        )

    def commit_device(self, *, stream=None):
        """Enqueue delayed maintenance; caller orders cross-stream dependencies."""
        if not self.handle or not getattr(self, "pending_commit", False):
            raise RuntimeError("no pending cache maintenance")
        if stream is None:
            stream = self.stream
        self.check(self.lib.eg_v2_commit(self.handle, stream))
        self.pending_commit = False

    def cache_view(self):
        pointers, sizes = (c.c_void_p * 9)(), (c.c_uint64 * 9)()
        self.check(self.lib.eg_v2_cache_view(self.handle, pointers, sizes))
        return tuple(zip(pointers, sizes))

    def assert_success_device(self, *, stream=0):
        """Serving fail-stop on IO error, without reading status on CPU."""
        self.check(self.lib.eg_v2_assert_success(self.handle, stream))

    def memory_report(self):
        values = (c.c_uint64 * 5)()
        self.check(self.lib.eg_v2_memory(self.handle, values))
        return dict(zip(("cache", "hot", "staging", "workspace", "total"), values))

    def close(self):
        if self.handle:
            if any(p.handle for p in self.staging_borrowers):
                raise RuntimeError("close staging borrowers before their owner")
            self.check(self.lib.eg_v2_close(self.handle))
            self.handle = None
            if self.staging_owner is not None:
                self.staging_owner.staging_borrowers.remove(self)
                self.staging_owner = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class MockDeviceIo:
    """GPU-resident disk image. Explicit simulation, never physical SSD evidence."""

    graph_safe = True

    def __init__(self, images, *, fail_read=-1):
        # disk -> (device_pointer, image_bytes, image_first_lba)
        self.images, self.fail_read = dict(images), fail_read

    def validate(self, pipeline):
        if any(t.disk not in self.images for t in pipeline.tables):
            raise ValueError("missing mock SSD image")

    def enqueue_wave(self, pipeline, view, begin, stream):
        for disk, (pointer, size, first) in self.images.items():
            pipeline.check(
                pipeline.lib.eg_v2_mock_wave(
                    pipeline.handle,
                    begin,
                    pointer,
                    size,
                    first,
                    disk,
                    self.fail_read,
                    stream,
                )
            )


@dataclass(frozen=True)
class RelayDiskSpec:
    path: Path
    first_lba: int
    lba_count: int
    allow_raw: bool = False


class DeviceRelayIo:
    requires_nondefault_stream = True
    graph_safe = True  # Device generations + fixed completion flag graph nodes.

    def __init__(
        self,
        disks,
        *,
        capacity=4096,
        wave_size=32,
        device=0,
        retries=0,
        _library="libengram_io.so",
        pipeline_slots=None,
    ):
        if pipeline_slots is None:
            pipeline_slots = int(os.environ.get("ENGRAM_RELAY_PIPELINE_SLOTS", "4"))
        if type(pipeline_slots) is not int or not 1 <= pipeline_slots <= 4:
            raise ValueError("relay pipeline_slots must be 1..4")
        self.pipeline_slots = pipeline_slots
        self.supports_streaming = pipeline_slots > 1
        self.handles = []
        self.disks = tuple(disks)
        self.capacity, self.wave_size, self.device = capacity, wave_size, device
        if (
            type(capacity) is not int
            or not 1 <= capacity <= 2**24
            or type(wave_size) is not int
            or not 1 <= wave_size <= 32
            or not 1 <= len(self.disks) <= 16
            or type(retries) is not int
            or not 0 <= retries <= 3
        ):
            raise ValueError("invalid relay capacity/wave/disk count")
        for d in self.disks:
            if (
                type(d.first_lba) is not int
                or type(d.lba_count) is not int
                or d.first_lba < 0
                or d.lba_count < 1
                or d.first_lba + d.lba_count > (2**63 - 1) // 512
                or type(d.allow_raw) is not bool
            ):
                raise ValueError("invalid relay authorized window")
        self.lib = c.CDLL(str(ROOT / "build" / _library))
        pv = c.c_void_p
        self.lib.eg_v2_relay_error.restype = c.c_char_p
        self.lib.eg_v2_relay_open.argtypes = [
            c.c_int,
            c.c_int,
            c.c_int,
            c.c_int,
            c.POINTER(c.c_char_p),
            c.POINTER(c.c_uint64),
            c.POINTER(c.c_uint64),
            c.POINTER(c.c_int),
            c.c_int,
        ]
        self.lib.eg_v2_relay_open.restype = pv
        self.lib.eg_v2_relay_wave.argtypes = [pv, c.POINTER(PipelineView), c.c_int, pv]
        for name in ("eg_v2_relay_publish", "eg_v2_relay_collect"):
            getattr(self.lib, name).argtypes = [pv, c.POINTER(PipelineView), c.c_int, pv]
        self.lib.eg_v2_relay_close.argtypes = [pv]
        self.lib.eg_v2_relay_stats.argtypes = [pv, c.POINTER(c.c_uint64)]
        n = len(self.disks)
        paths = (c.c_char_p * n)(*(str(d.path.resolve()).encode() for d in self.disks))
        first = (c.c_uint64 * n)(*(d.first_lba for d in self.disks))
        sizes = (c.c_uint64 * n)(*(d.lba_count for d in self.disks))
        raw = (c.c_int * n)(*(d.allow_raw for d in self.disks))
        self.handle = None
        try:
            for _ in range(pipeline_slots):
                handle = self.lib.eg_v2_relay_open(
                    device, capacity, wave_size, n, paths, first, sizes, raw, retries
                )
                if not handle:
                    raise RuntimeError(self.lib.eg_v2_relay_error().decode())
                self.handles.append(handle)
            self.handle = self.handles[0]
        except BaseException:
            self.close()
            raise

    def check(self, code):
        if code:
            raise RuntimeError(self.lib.eg_v2_relay_error().decode())

    def validate(self, pipeline):
        if (
            not self.handle
            or pipeline.capacity > self.capacity
            or pipeline.wave_size != self.wave_size
            or pipeline.device != self.device
            or any(t.disk >= len(self.disks) for t in pipeline.tables)
        ):
            raise ValueError("relay/pipeline topology mismatch")
        for t in pipeline.tables:
            disk = self.disks[t.disk]
            if (
                t.base_lba < disk.first_lba
                or t.base_lba + t.layout.sector_count > disk.first_lba + disk.lba_count
            ):
                raise ValueError("table outside relay authorized window")

    def enqueue_wave(self, pipeline, view, begin, stream):
        self.check(self.lib.eg_v2_relay_wave(self.handle, c.byref(view), begin, stream))

    def enqueue_pipeline(self, pipeline, view, stream):
        # Independent bounded pools: never reuse one until its GPU pull and
        # extraction precede the next publish on the same serialized stream.
        begins = range(0, view.capacity, self.wave_size)
        depth = min(self.pipeline_slots, len(begins))
        def publish(index):
            self.check(self.lib.eg_v2_relay_publish(
                self.handles[index % self.pipeline_slots], c.byref(view),
                begins[index], stream))
        for index in range(depth):
            publish(index)
        for index, begin in enumerate(begins):
            self.check(self.lib.eg_v2_relay_collect(
                self.handles[index % self.pipeline_slots], c.byref(view), begin, stream))
            pipeline.check(pipeline.lib.eg_v2_extract_wave(pipeline.handle, begin, stream))
            if index + depth < len(begins):
                publish(index + depth)

    def pipeline_configuration(self):
        gds = getattr(self, "host_completion_required", False)
        return {"pipeline_slots": self.pipeline_slots, "requests_per_pool": self.wave_size,
                "max_requests_per_disk": self.pipeline_slots*self.wave_size,
                "cpu_workers_per_disk": self.pipeline_slots,
                "pool_bytes_per_disk": self.pipeline_slots*self.wave_size*(12288 if gds else 8192),
                "consume_granularity": "completed_microbatch",
                "ordering": "host_cufile_completion" if gds else "GPU_system_acquire",
                "peak_inflight_semantics": "sum_of_pool_high_watermarks_upper_bound"}

    def stats(self):
        totals = [[0]*4 for _ in self.disks]
        for handle in self.handles:
            out = (c.c_uint64 * (4 * len(self.disks)))()
            self.check(self.lib.eg_v2_relay_stats(handle, out))
            for i in range(len(self.disks)):
                for j in range(4):
                    totals[i][j] += out[i*4+j]
        # Sum of pool peaks is an upper bound, not simultaneous occupancy.
        return tuple(dict(zip(("commands", "bytes", "batches", "peak_inflight"), row))
                     for row in totals)

    def close(self):
        while self.handles:
            self.check(self.lib.eg_v2_relay_close(self.handles[-1]))
            self.handles.pop()
        self.handle = None


class NativeDeviceIo:
    """Explicit native binding; hardware/topology preconditions are not emulated.

    Every binding owns one GPU/controller edge; TP shares one initialization
    owner per controller and must never reset a shared controller per worker.
    """

    graph_safe = True

    def __init__(
        self, authorizations, *, device=0, owner_socket=None, rank=None, retries=0
    ):
        from .native_nvme import NativeNvmeBinding, load_authorization

        if type(retries) is not int or not 0 <= retries <= 3:
            raise ValueError("native READ retries must be 0..3")
        self.retries = retries

        paths = tuple(authorizations)
        data = [load_authorization(p) for p in paths]
        if (
            not data
            or (owner_socket is None and any(d["gpu_id"] != device for d in data))
            or len({d["pci_bdf"] for d in data}) != len(data)
        ):
            raise ValueError(
                "native requires distinct authorized controllers on this GPU"
            )
        self.supports_streaming = any(d.get("visibility_protocol")=="gpu_direct_cqe" for d in data)
        if self.supports_streaming and (len(data)!=1 or retries):
            raise ValueError("streaming requires single SSD and retries=0")
        self.device, self.data, self.bindings = device, data, []
        self.controller_streams = None
        try:
            for path in paths:
                binding = (
                    NativeNvmeBinding(
                        path, owner_socket=owner_socket, rank=rank, device=device
                    )
                    if owner_socket
                    else NativeNvmeBinding(path)
                )
                self.bindings.append(binding)
                binding.enable_device_pipeline()
        except BaseException:
            self.close()
            raise

    def validate(self, pipeline):
        if pipeline.device != self.device or any(
            t.disk >= len(self.bindings) for t in pipeline.tables
        ):
            raise ValueError("native/pipeline topology mismatch")
        for t in pipeline.tables:
            d = self.data[t.disk]
            if (
                t.base_lba < d["first_lba"]
                or t.base_lba + t.layout.sector_count > d["first_lba"] + d["lba_count"]
            ):
                raise ValueError("table outside native authorized window")

    def enqueue_pipeline(self, pipeline, view, stream):
        if not self.supports_streaming:
            raise ValueError("streaming not configured")
        self.bindings[0].enqueue_pipeline(pipeline,stream=stream)

    def reset_stream_profile(self):
        return self.bindings[0].reset_stream_profile()

    def stream_snapshot(self):
        return self.bindings[0].stream_snapshot() if self.supports_streaming else None

    def stats(self):
        """Quiescent transport totals, also available with record profiling off.

        Native batches count consumer dispatches (including empty dispatches),
        unlike relay microbatches. Commands count submitted NVMe READs.
        Non-streaming bindings have no equivalent counters; never invent zeros.
        """
        if not self.supports_streaming:
            raise ValueError("native transport statistics require streaming counters")
        rows = []
        for binding in self.bindings:
            totals = binding.stream_snapshot()["totals"]
            if totals["error"] or totals["submitted"] != totals["completed"]:
                raise RuntimeError("native statistics require successful completed IO")
            rows.append(dict(commands=totals["submitted"], bytes=totals["bytes"],
                             batches=totals["calls"], peak_inflight=totals["high_water"]))
        return tuple(rows)

    def enqueue_wave(self, pipeline, view, begin, stream):
        if len(self.bindings) == 1:
            self.bindings[0].enqueue_sector_wave(
                view, begin, 0, stream=stream, retries=self.retries
            )
            return
        if self.controller_streams is None:
            from .stream_fanout import ControllerStreams

            self.controller_streams = ControllerStreams(
                stream, len(self.bindings), device=self.device
            )
        self.controller_streams.enqueue(
            [
                lambda branch_stream, binding=binding, disk=disk: (
                    binding.enqueue_sector_wave(
                        view, begin, disk, stream=branch_stream, retries=self.retries
                    )
                )
                for disk, binding in enumerate(self.bindings)
            ],
            stream,
        )

    def close(self):
        for binding in reversed(self.bindings):
            binding.close()  # Fail-stop on uncertain DMA; caller retains object.
        if self.controller_streams is not None:
            self.controller_streams.close()
            self.controller_streams = None


class StreamIsolatedIo:
    """CUDA-visible dependencies around a small IO stream / green context.

    The planner and assembler stay on the caller's preparation stream; only IO
    publish/wait/pull or native SQ/CQ work uses the selected resource partition.
    Event re-records are consumed by stream waits immediately, never CPU queries.
    """

    def __init__(self, backend, io_stream, *, device=0):
        from .cuda_control import CudaControl

        if not io_stream:
            raise ValueError("isolated IO requires a nondefault stream")
        self.backend, self.io_stream = backend, io_stream
        self.supports_streaming = getattr(backend,"supports_streaming",False)
        self.graph_safe = backend.graph_safe
        self.host_completion_required = getattr(backend, "host_completion_required", False)
        self.requires_nondefault_stream = True
        self.runtime = CudaControl(device)
        self.lib = self.runtime.lib
        pv = c.c_void_p
        self.lib.cudaEventCreateWithFlags.argtypes = [c.POINTER(pv), c.c_uint]
        self.lib.cudaEventRecord.argtypes = [pv, pv]
        self.lib.cudaStreamWaitEvent.argtypes = [pv, pv, c.c_uint]
        self.lib.cudaEventDestroy.argtypes = [pv]
        self.request, self.ready = pv(), pv()
        self.runtime.check(self.lib.cudaEventCreateWithFlags(c.byref(self.request), 2))
        try:
            self.runtime.check(
                self.lib.cudaEventCreateWithFlags(c.byref(self.ready), 2)
            )
        except BaseException:
            self.lib.cudaEventDestroy(self.request)
            raise
        self.closed = False

    def validate(self, pipeline):
        if self.closed:
            raise ValueError("isolated IO is closed")
        self.backend.validate(pipeline)

    def enqueue_pipeline(self, pipeline, view, stream):
        self.runtime.check(self.lib.cudaEventRecord(self.request, stream))
        self.runtime.check(self.lib.cudaStreamWaitEvent(self.io_stream, self.request, 0))
        self.backend.enqueue_pipeline(pipeline,view,self.io_stream)
        self.runtime.check(self.lib.cudaEventRecord(self.ready, self.io_stream))
        self.runtime.check(self.lib.cudaStreamWaitEvent(stream, self.ready, 0))

    def reset_stream_profile(self):
        return self.backend.reset_stream_profile()

    def stream_snapshot(self):
        return self.backend.stream_snapshot()

    def enqueue_wave(self, pipeline, view, begin, stream):
        self.runtime.check(self.lib.cudaEventRecord(self.request, stream))
        self.runtime.check(
            self.lib.cudaStreamWaitEvent(self.io_stream, self.request, 0)
        )
        self.backend.enqueue_wave(pipeline, view, begin, self.io_stream)
        self.runtime.check(self.lib.cudaEventRecord(self.ready, self.io_stream))
        self.runtime.check(self.lib.cudaStreamWaitEvent(stream, self.ready, 0))

    def stats(self):
        return self.backend.stats()

    def close(self):
        if not self.closed:
            self.backend.close()
            self.runtime.check(self.lib.cudaEventDestroy(self.request))
            self.runtime.check(self.lib.cudaEventDestroy(self.ready))
            self.closed = True
