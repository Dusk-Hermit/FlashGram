"""CPU-planned, GPU-resident cache/assembly coordinator (one owner, one batch).

Only hit metadata crosses D2H during prepare. observe() is a test-only payload
download. This is not yet a vLLM adapter, graph-captured or GPU-only scheduler.
"""

import ctypes as c
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .layout import validate_record
from .planner import CpuPlanner
from .policies import POLICIES, describe_policy


class BlockLeaseTransport(Protocol):
    """Successful wait establishes readable payload, not just command completion.

    release enqueues retirement AFTER consumers on the provided stream. A native
    NVMe adapter must guard its device error result before exposing payloads; an
    IO_DONE event alone is deliberately insufficient for this interface.
    """

    max_blocks: int
    block_count: int
    device: int

    def submit(self, blocks, *, stream): ...
    def wait_ready(self, lease, *, stream): ...
    def release_after(self, lease, *, stream): ...
    def cancel(self, lease): ...
    def await_retired(self, lease): ...


@dataclass(frozen=True)
class PreparedEmbedding:
    generation: int
    pointer: int
    references: int
    unique_rows: int
    hot_hits: int
    dynamic_hits: int
    miss_rows: int
    read_blocks: int
    dtype: str = "bfloat16"
    width: int = 256


class EmbeddingPipeline:
    def __init__(
        self,
        layout,
        hot_records,
        transport: BlockLeaseTransport,
        *,
        max_references=4096,
        cache_sets=4,
        cache_ways=32,
        cache_policy="set_lru",
        output_slots=1,
        prefetch_depth=2,
        io_stream=None,
        device=0,
    ):
        self.planner = CpuPlanner(
            layout, tuple(hot_records), max_references=max_references
        )
        records = [validate_record(hot_records[row]) for row in self.planner.hot_rows]
        if transport.block_count != layout.block_count or transport.device != device:
            raise ValueError("transport table/device differs from pipeline")
        if not 1 <= transport.max_blocks <= 32:
            raise ValueError("unsupported transport credit")
        if type(cache_sets) is not int or not 1 <= cache_sets <= 2**24:
            raise ValueError("invalid cache sets")
        self.cache_capabilities = describe_policy(cache_policy, cache_sets, cache_ways)
        if type(output_slots) is not int or not 1 <= output_slots <= 4:
            raise ValueError("invalid output slot count")
        self.output_slots = output_slots
        if type(prefetch_depth) is not int or not 1 <= prefetch_depth <= 8:
            raise ValueError("invalid IO prefetch depth")
        self.io_depth = min(prefetch_depth, getattr(transport, "slots", 1))
        self.pending_transport = []
        self.transport = transport  # Borrowed: caller owns its lifetime.
        self.lib = c.CDLL(
            str(Path(__file__).resolve().parents[1] / "build/libengram_components.so")
        )
        p, pi, p64 = c.c_void_p, c.POINTER(c.c_int), c.POINTER(c.c_int64)
        self.lib.eg_last_error.restype = c.c_char_p
        self.lib.eg_pipeline_open.argtypes = [
            c.c_int,
            c.c_int,
            c.c_int64,
            c.c_int64,
            p64,
            p,
            c.c_int,
            c.c_int,
        ]
        self.lib.eg_pipeline_open.restype = p
        self.lib.eg_pipeline_configure_policy.argtypes = [p, c.c_int, c.c_int]
        self.lib.eg_pipeline_configure_outputs.argtypes = [p, c.c_int]
        self.lib.eg_pipeline_available.argtypes = [p, pi]
        self.lib.eg_pipeline_use_io_stream.argtypes = [p, p]
        self.lib.eg_pipeline_begin.argtypes = [p, p64, c.c_int, pi, pi, c.c_int, pi]
        self.lib.eg_pipeline_stream.argtypes = [p, c.POINTER(p)]
        self.lib.eg_pipeline_stage.argtypes = [
            p,
            p,
            c.c_int,
            c.c_int,
            pi,
            pi,
            pi,
            c.c_int,
        ]
        self.lib.eg_pipeline_finish.argtypes = [p, pi, c.c_int, c.POINTER(p)]
        self.lib.eg_pipeline_wait.argtypes = [p, p]
        self.lib.eg_pipeline_release.argtypes = [p, p]
        self.lib.eg_pipeline_retired.argtypes = [p, pi]
        self.lib.eg_pipeline_abort.argtypes = [p]
        self.lib.eg_pipeline_observe.argtypes = [p, p]
        self.lib.eg_pipeline_close.argtypes = [p]
        self.lib.eg_pipeline_wait_ticket.argtypes = [p, c.c_uint64, p]
        self.lib.eg_pipeline_release_ticket.argtypes = [p, c.c_uint64, p]
        self.lib.eg_pipeline_retired_ticket.argtypes = [p, c.c_uint64, pi]
        self.lib.eg_pipeline_observe_ticket.argtypes = [p, c.c_uint64, p]
        self.lib.eg_pipeline_copy_into.argtypes = [
            p,
            c.c_uint64,
            p,
            pi,
            c.c_int,
            c.c_int,
            p,
        ]
        self.lib.eg_pipeline_memory.argtypes = [p, c.POINTER(c.c_uint64)]
        hot = (c.c_int64 * len(records))(*self.planner.hot_rows)
        data = c.create_string_buffer(b"".join(records))
        self.handle = self.lib.eg_pipeline_open(
            device,
            max_references,
            layout.row_start,
            layout.row_count,
            hot,
            data,
            len(records),
            cache_sets,
        )
        if not self.handle:
            raise RuntimeError(self.lib.eg_last_error().decode())
        try:
            if io_stream is not None:
                self._check(self.lib.eg_pipeline_use_io_stream(self.handle, io_stream))
            self._check(
                self.lib.eg_pipeline_configure_outputs(self.handle, output_slots)
            )
            if cache_policy != "set_lru" or cache_ways != 32:
                self._check(
                    self.lib.eg_pipeline_configure_policy(
                        self.handle, cache_ways, POLICIES[cache_policy]
                    )
                )
        except BaseException:
            self.lib.eg_pipeline_close(self.handle)
            self.handle = None
            raise
        self.generation = 0
        self.current = None
        self.views = {}
        self.borrowed = False
        self.released = False
        self.failed = False
        stream = p()
        self._check(self.lib.eg_pipeline_stream(self.handle, c.byref(stream)))
        self.stream = stream.value
        memory = (c.c_uint64 * 6)()
        self._check(self.lib.eg_pipeline_memory(self.handle, memory))
        self.memory_report = dict(
            zip(
                (
                    "workspace",
                    "hot_records",
                    "dynamic_cache",
                    "assembly_descriptors",
                    "extra_output_and_scatter",
                    "total_hbm_bytes",
                ),
                memory,
            )
        )

    def _check(self, rc):
        if rc:
            raise RuntimeError(self.lib.eg_last_error().decode())

    def _open(self):
        if not self.handle:
            raise RuntimeError("pipeline closed")
        if self.failed:
            raise RuntimeError("pipeline failed; retain resources for diagnosis")

    @staticmethod
    def _ints(values):
        return (c.c_int * len(values))(*values)

    def prepare(self, row_ids):
        return self.prepare_plan(self.planner.plan(row_ids))

    def prepare_plan(self, plan):
        """Accept a canonical trusted plan from CPU or device planner frontends."""
        self._open()
        self.planner.validate_plan(plan)
        self._reap_views()
        # No source descriptors are changed if a previous lease is still live.
        retired = c.c_int()
        self._check(self.lib.eg_pipeline_available(self.handle, c.byref(retired)))
        if not retired.value:
            raise RuntimeError("pipeline backpressure: output lease outstanding")
        self._drain_transport()
        n = len(plan.unique_rows)
        hits = self._ints([0] * n)
        rows = (c.c_int64 * n)(*plan.unique_rows)
        self._check(
            self.lib.eg_pipeline_begin(
                self.handle,
                rows,
                n,
                self._ints(plan.hot_slots),
                self._ints(plan.inverse),
                len(plan.inverse),
                hits,
            )
        )
        groups = {}
        for i in range(n):
            if plan.hot_slots[i] < 0 and not hits[i]:
                groups.setdefault(plan.blocks[i], []).append(i)
        blocks = sorted(groups)
        leases = []
        try:
            chunks = [
                blocks[start : start + self.transport.max_blocks]
                for start in range(0, len(blocks), self.transport.max_blocks)
            ]
            queued, released, cursor = [], [], 0
            while cursor < len(chunks) or queued:
                while cursor < len(chunks) and len(leases) < self.io_depth:
                    chunk = chunks[cursor]
                    active = self.transport.submit(chunk, stream=self.stream)
                    record = [active, "submitted"]
                    leases.append(record)
                    queued.append((record, chunk))
                    cursor += 1
                record, chunk = queued.pop(0)
                active = record[0]
                self.transport.wait_ready(active, stream=self.stream)
                record[1] = "borrowed"
                dest, indices, offsets = [], [], []
                for block_index, block in enumerate(chunk):
                    for i in groups[block]:
                        dest.append(i)
                        indices.append(block_index)
                        offsets.append(plan.offsets[i])
                self._check(
                    self.lib.eg_pipeline_stage(
                        self.handle,
                        active.pointer,
                        len(chunk),
                        active.block_stride,
                        self._ints(dest),
                        self._ints(indices),
                        self._ints(offsets),
                        len(dest),
                    )
                )
                self.transport.release_after(active, stream=self.stream)
                record[1] = "released"
                released.append(record)
                if cursor < len(chunks):
                    oldest = released.pop(0)
                    self.transport.await_retired(oldest[0])
                    leases.remove(oldest)
            order = [i for i in plan.update_order if plan.hot_slots[i] < 0]
            output = c.c_void_p()
            self._check(
                self.lib.eg_pipeline_finish(
                    self.handle, self._ints(order), len(order), c.byref(output)
                )
            )
            # Last chunks retire asynchronously; no per-chunk host wait at tail.
            self.pending_transport.extend(record[0] for record in leases)
        except Exception:
            try:
                for active, state in leases:
                    if state == "borrowed":
                        self.transport.release_after(active, stream=self.stream)
                    elif state == "submitted":
                        self.transport.cancel(active)
                    self.transport.await_retired(active)
                # Abort only pre-commit work. Native poisoned states refuse abort.
                self._check(self.lib.eg_pipeline_abort(self.handle))
            except Exception:
                self.failed = True
                raise  # Fail-stop: never free possibly-live DMA/consumer buffers.
            raise
        self.generation += 1
        self.current = PreparedEmbedding(
            self.generation,
            output.value,
            len(plan.inverse),
            n,
            sum(plan.hot_slots[i] >= 0 for i in plan.inverse),
            sum(plan.hot_slots[i] < 0 and bool(hits[i]) for i in plan.inverse),
            sum(len(group) for group in groups.values()),
            len(blocks),
        )
        self.borrowed = self.released = False
        self.views[self.generation] = [self.current, "ready"]
        return self.current

    def _drain_transport(self):
        for lease in self.pending_transport:
            self.transport.await_retired(lease)
        self.pending_transport.clear()

    def _view(self, view):
        self._open()
        entry = self.views.get(view.generation)
        if entry is None or view is not entry[0] or entry[1] == "released":
            raise RuntimeError("stale/released pipeline lease")
        return entry

    def wait_ready(self, view, *, stream=0):
        entry = self._view(view)
        self._check(
            self.lib.eg_pipeline_wait_ticket(self.handle, view.generation, stream)
        )
        entry[1] = "borrowed"
        self.borrowed = True

    def release_after(self, view, *, stream=0):
        entry = self._view(view)
        self._check(
            self.lib.eg_pipeline_release_ticket(self.handle, view.generation, stream)
        )
        entry[1] = "released"
        self.borrowed = False
        self.released = True

    def _reap_views(self):
        retired = c.c_int()
        for generation, (_, state) in list(self.views.items()):
            if state == "released":
                self._check(
                    self.lib.eg_pipeline_retired_ticket(
                        self.handle, generation, c.byref(retired)
                    )
                )
                if retired.value:
                    del self.views[generation]

    def await_retired(self, view=None, *, timeout=10):
        self._open()
        deadline = time.monotonic() + timeout
        retired = c.c_int()
        while True:
            if view is not None:
                if view.generation not in self.views:
                    return
                self._check(
                    self.lib.eg_pipeline_retired_ticket(
                        self.handle, view.generation, c.byref(retired)
                    )
                )
            else:
                self._check(self.lib.eg_pipeline_retired(self.handle, c.byref(retired)))
            if retired.value:
                self._reap_views()
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("pipeline lease not retired")
            time.sleep(0.001)

    def observe(self, view):
        """Test-only synchronous D2H; does not release or borrow the output."""
        self._view(view)
        output = c.create_string_buffer(view.references * 512)
        self._check(
            self.lib.eg_pipeline_observe_ticket(self.handle, view.generation, output)
        )
        return output.raw

    def copy_into(self, view, output_pointer, positions, total_rows, *, stream=0):
        """Copy into caller-owned BF16 tensor after wait_ready; no host payload."""
        self._view(view)
        self._check(
            self.lib.eg_pipeline_copy_into(
                self.handle,
                view.generation,
                output_pointer,
                self._ints(positions),
                len(positions),
                total_rows,
                stream,
            )
        )

    def close(self):
        if self.handle:
            self._drain_transport()
            self._check(self.lib.eg_pipeline_close(self.handle))
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
