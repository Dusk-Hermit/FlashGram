"""Opt-in first Engram adapter; upstream collective/gating math stays unchanged.

Requires eager model execution. Device planner output still returns IO metadata
to the CPU coordinator. Tensor payload remains GPU resident throughout lookup.
"""

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from .assets import HeadShard, load_hotset
from .backends import GdsTransport
from .device_planner import DevicePlanner
from .gds import GdsReader
from .pipeline import EmbeddingPipeline
from .relay import RelayEngine
from .storage import load_manifest


class SsdEngramEmbedding(torch.nn.Module):
    def __init__(
        self, pipeline, shard, num_embeddings, *, planner="gpu", owns_transport=False
    ):
        super().__init__()
        self.pipeline, self.shard = pipeline, shard
        self.num_embeddings, self.dim, self.block_size = num_embeddings, 256, 32
        self.n_hash_cols, self.part_n_hash_cols = (
            len(shard.head_sizes),
            shard.local_heads,
        )
        self.head_start = shard.head_start
        self.vocab_start_idx, self.vocab_end_idx = (
            shard.row_start,
            shard.row_start + shard.row_count,
        )
        self.part_num_embeddings, self.tp_size = shard.row_count, shard.tp_size
        self.cpu_offload = False
        self.owns_transport = owns_transport
        if planner not in ("cpu", "gpu"):
            raise ValueError("unknown planner backend")
        self.device_planner = (
            DevicePlanner(
                pipeline.planner.layout,
                pipeline.planner.hot_rows,
                max_references=pipeline.planner.max_references,
                device=pipeline.transport.device,
            )
            if planner == "gpu"
            else None
        )
        self.last_result = None
        self.preparation_stream = torch.cuda.Stream(device=pipeline.transport.device)
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="engram-lookup"
        )
        self.pending = None
        self.failed_inputs = []
        self.resource_owner = None
        self.staged_state = "idle"
        self.staged_consumer_stream = None
        self.last_consumer_event = None
        self.failed = False
        self.source_hashes = {}
        self.verified_source_parameters = set()
        # The pinned model has its own flat named_parameters() loader; it does
        # not delegate to this child module's load_weights(). Zero-element CPU
        # descriptors route its two checkpoint tensors into our verifier without
        # allocating either the global table or a local resident table shard.
        for name in ("weight", "weight_scale_inv"):
            parameter = torch.nn.Parameter(
                torch.empty(0, dtype=torch.uint8, device="cpu"), requires_grad=False
            )

            def verify_external(_parameter, tensor, tensor_name=name):
                self.load_weights([(tensor_name, tensor)])

            parameter.weight_loader = verify_external
            self.register_parameter(name, parameter)

    @torch.inference_mode()
    def lookup(self, indices, out, background=False):
        if self.pending is not None:
            raise RuntimeError("asynchronous Engram preparation already active")
        self._lookup(indices, out)

    @torch.inference_mode()
    def _lookup(self, indices, out):
        if not indices.is_cuda or not out.is_cuda or indices.device != out.device:
            raise ValueError("lookup requires same-device CUDA tensors")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "SSD lookup coordinator requires eager execution; graph capture is unsupported"
            )
        if indices.ndim != 2:
            raise ValueError("Engram lookup IDs must be a matrix")
        expected = (indices.shape[0], self.part_n_hash_cols, self.dim)
        if (
            indices.ndim != 2
            or indices.shape[1] != self.n_hash_cols
            or indices.dtype not in (torch.int32, torch.int64)
            or out.shape != expected
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
        ):
            raise ValueError("Engram lookup tensor shape/dtype/stride mismatch")
        if indices.device.index != self.pipeline.transport.device:
            raise ValueError("lookup tensor differs from pipeline device")
        total = indices.shape[0] * self.part_n_hash_cols
        if total > self.pipeline.planner.max_references:
            raise ValueError("lookup exceeds preallocated token/head capacity")
        if not total:
            self.last_result = None
            return
        stream = torch.cuda.current_stream(indices.device).cuda_stream
        real_heads = max(
            0, min(self.part_n_hash_cols, self.n_hash_cols - self.head_start)
        )
        local = indices[:, self.head_start : self.head_start + real_heads].to(
            torch.int64
        )
        # Explicit ownership mask matches the upstream Triton lookup's zero path.
        valid = (local >= self.vocab_start_idx) & (local < self.vocab_end_idx)
        positions = (
            torch.arange(total, device=indices.device)
            .reshape(indices.shape[0], self.part_n_hash_cols)[:, :real_heads][valid]
            .to(torch.int32)
        )
        ids = local[valid].contiguous()
        if self.device_planner:
            plan = self.device_planner.plan_device(
                ids.data_ptr(), ids.numel(), stream=stream
            )
            view = self.pipeline.prepare_plan(plan)
        else:
            view = self.pipeline.prepare(ids.cpu().tolist())
        self.pipeline.wait_ready(view, stream=stream)
        # Metadata only; BF16/FP8 embedding data never takes this CPU route.
        self.pipeline.copy_into(
            view, out.data_ptr(), positions.cpu().tolist(), total, stream=stream
        )
        self.pipeline.release_after(view, stream=stream)
        self.pipeline.await_retired(view)
        self.last_result = view

    def prepare_lookup(self, indices, out):
        """Start IO before decoder layers without waiting on the main stream."""
        if self.failed:
            raise RuntimeError("Engram adapter failed; explicitly rebuild the owner")
        if self.pending is not None or self.staged_state == "borrowed":
            raise RuntimeError("previous Engram preparation has not been consumed")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("SSD prefetch requires eager model execution")
        source_ready = torch.cuda.Event()
        source_ready.record(torch.cuda.current_stream(indices.device))
        previous_consumer = self.last_consumer_event
        self.staged_state = "preparing"

        def prepare():
            try:
                with (
                    torch.cuda.device(indices.device),
                    torch.cuda.stream(self.preparation_stream),
                ):
                    self.preparation_stream.wait_event(source_ready)
                    if previous_consumer is not None:
                        self.preparation_stream.wait_event(previous_consumer)
                    self._lookup(indices, out)
                    ready = torch.cuda.Event()
                    ready.record(self.preparation_stream)
                    return ready
            except BaseException:
                # Unknown CUDA failure must not let input/output storage disappear.
                self.failed_inputs.append((indices, out, source_ready))
                self.failed = True
                self.staged_state = "failed"
                raise

        self.pending = self.executor.submit(prepare)

    def wait_prepared(self):
        """Called just before the first Engram consumes its staged rows."""
        if self.pending is None:
            raise RuntimeError("Engram rows were not prepared")
        future = self.pending
        try:
            ready = future.result()
            stream = torch.cuda.current_stream(self.pipeline.transport.device)
            stream.wait_event(ready)
            self.staged_consumer_stream = stream.cuda_stream
            self.staged_state = "borrowed"
        finally:
            self.pending = None

    def retire_staged(self):
        """Record after WKV/gather consumes staged rows, before future overwrite."""
        stream = torch.cuda.current_stream(self.pipeline.transport.device)
        if (
            self.staged_state != "borrowed"
            or stream.cuda_stream != self.staged_consumer_stream
        ):
            raise RuntimeError("staged rows require their sole consumer stream")
        event = torch.cuda.Event()
        event.record(stream)
        self.last_consumer_event = event
        self.staged_state = "retired"

    def forward(self, indices):
        if self.tp_size != 1:
            raise RuntimeError(
                "TP gather is owned by upstream Engram; call lookup, not standalone forward"
            )
        out = torch.empty(
            (indices.shape[0], self.part_n_hash_cols, 256),
            dtype=torch.bfloat16,
            device=indices.device,
        )
        self.lookup(indices, out)
        return out

    def load_weights(self, weights):
        """Consume only externalized table tensors; never allocate table parameters."""
        for name, tensor in weights:
            width = {"weight": 256, "weight_scale_inv": 8}.get(name)
            if (
                width is None
                or tuple(tensor.shape) != (self.num_embeddings, width)
                or tensor.element_size() != 1
            ):
                raise ValueError(
                    f"unexpected external Engram checkpoint tensor: {name}"
                )
            if name in self.source_hashes:
                if tensor.device.type != "cpu" or not tensor.is_contiguous():
                    raise ValueError(
                        "external table verification requires lazy contiguous CPU checkpoint tensors"
                    )
                digest = hashlib.sha256()
                if self.shard.row_count:
                    shard = (
                        tensor.detach()
                        .narrow(0, self.shard.row_start, self.shard.row_count)
                        .view(torch.uint8)
                    )
                    raw = memoryview(shard.numpy()).cast("B")
                    for offset in range(0, len(raw), 1024 * 1024):
                        digest.update(raw[offset : offset + 1024 * 1024])
                if digest.hexdigest() != self.source_hashes[name]:
                    raise ValueError(
                        f"checkpoint bytes differ from external SSD table: {name}"
                    )
                self.verified_source_parameters.add(name)
        return set()  # No resident parameter is loaded; identity checked at startup.

    def close(self):
        if self.pending is not None:
            try:
                ready = self.pending.result()
                ready.synchronize()
            finally:
                self.pending = None
                self.executor.shutdown(wait=True)
        self.executor.shutdown(wait=True)
        self.preparation_stream.synchronize()
        if self.last_consumer_event:
            self.last_consumer_event.synchronize()
        if self.pipeline.handle:
            self.pipeline.await_retired()
            self.pipeline.close()
        if self.device_planner:
            self.device_planner.close()
        if self.owns_transport:
            self.pipeline.transport.close()
        if self.resource_owner:
            self.resource_owner.close()
