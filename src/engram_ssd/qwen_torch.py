"""Qwen PLE SSD lifecycle with raw ETP reduction and deferred cache maintenance.

No runtime row IDs/counts are observed on CPU. Model-specific hash and short-conv
stay upstream. One serialized batch per instance, DP=1, no DBO or speculative
steps; caller supplies scheduler phases explicitly when decode differs.
"""

import ctypes as c
import hashlib

import torch

from .v2 import MODES


class QwenSsdEmbedding(torch.nn.Module):
    supports_prefetch = True

    def __init__(
        self,
        pipeline,
        backend,
        *,
        heads,
        row_start,
        row_end,
        tp_size=1,
        parallel_group=None,
        decode_mode="read_only",
        owns_backend=True,
    ):
        super().__init__()
        if (
            pipeline.record_format not in ("qwen_fp8", "qwen_bf16", "engram_bf16_80")
            or type(heads) is not int
            or heads < 1
            or pipeline.capacity % heads
            or type(row_start) is not int
            or type(row_end) is not int
            or not 0 <= row_start <= row_end < 2**63
            or type(tp_size) is not int
            or tp_size < 1
            or (tp_size > 1 and parallel_group is None)
            or decode_mode not in MODES
        ):
            raise ValueError("invalid Qwen SSD geometry/group")
        self.pipeline, self.backend = pipeline, backend
        self.heads, self.embedding_dim = heads, pipeline.dimensions
        self.tp_size, self.parallel_group = tp_size, parallel_group
        self.row_start, self.row_end = row_start, row_end
        self.decode_mode, self.owns_backend = decode_mode, owns_backend
        self.device = pipeline.device
        self.dtype = (
            torch.float8_e4m3fn
            if pipeline.record_format == "qwen_fp8"
            else torch.bfloat16
        )
        self.raw = torch.empty(
            (pipeline.capacity // heads, heads, self.embedding_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.prefetch_stream = torch.cuda.Stream(device=self.device)
        self.ready, self.committed, self.consumed = (
            torch.cuda.Event() for _ in range(3)
        )
        self.handoff = torch.cuda.Event()
        self.state, self.tokens, self.has_consumer = "idle", 0, False
        self.token_phases = None
        self.phase_counts = None
        self.request_phase_state = None
        self.last_result = None
        self.closed = False
        self.resource_owner = None
        self.checkpoint_ready = True
        self.profile_export = None
        self.dispatch_recorder = None
        self.startup_seed = None
        self.initialization_report = {}
        self.require_exact_seed = True
        self.external_gds_graph = False
        self.prefetch_mode, self.maintenance_mode = "overlap", "deferred"
        self.delayed_ids = None

        from .cuda_control import CudaControl

        self.event_runtime = CudaControl(self.device)
        self.event_runtime.lib.cudaEventRecordWithFlags.argtypes = [
            c.c_void_p,
            c.c_void_p,
            c.c_uint,
        ]

    def finalize_startup(self):
        from .initialization import finalize_adapter

        finalize_adapter(self)

    def set_batch_phase(self, num_decode_tokens, num_prefill_tokens):
        if any(
            type(n) is not int or n < 0 for n in (num_decode_tokens, num_prefill_tokens)
        ):
            raise ValueError("invalid scheduler phase counts")
        self.phase_counts = (num_decode_tokens, num_prefill_tokens)
        self.token_phases = None
        self.request_phase_state = None

    def set_token_phases(self, phases):
        if (
            not phases.is_cuda
            or phases.device.index != self.device
            or phases.dtype != torch.int32
            or phases.ndim != 1
            or not phases.is_contiguous()
        ):
            raise ValueError("phase mask requires contiguous same-device int32")
        self.token_phases, self.phase_counts = phases, None
        self.request_phase_state = None

    def set_request_phases(self, prefilling, query_start_loc, padding=None):
        self.request_phase_state = (prefilling, query_start_loc, padding)
        self.phase_counts, self.token_phases = None, None

    @torch.inference_mode()
    def start_prefetch(self, hidden_states, ngram_ids, *, _launch_deferred=False):
        if self.external_gds_graph and torch.cuda.is_current_stream_capturing():
            if self.closed or self.state not in ("idle", "retired"):
                raise RuntimeError("external Qwen capture with live consumer")
            if ngram_ids.numel() > self.pipeline.capacity:
                raise ValueError("external Qwen capture exceeds workspace")
            self.tokens = ngram_ids.shape[0]
            self.state = "prepared"
            return
        if torch.cuda.is_current_stream_capturing() and not self.backend.graph_safe:
            raise RuntimeError(
                "backend capture is not validated; use eager GDS comparison"
            )
        if self.prefetch_mode == "on_demand" and not _launch_deferred:
            if self.closed or self.state not in ("idle", "retired"):
                raise RuntimeError("on-demand Qwen lookup already pending")
            self.delayed_ids = ngram_ids
            self.state = "delayed"
            return
        if self.closed or self.state == "prepared":
            raise RuntimeError("closed Qwen adapter or previous lookup not consumed")
        if not self.checkpoint_ready:
            raise RuntimeError("Qwen checkpoint parts/scale have not all been verified")
        if (
            not ngram_ids.is_cuda
            or ngram_ids.device.index != self.device
            or ngram_ids.ndim != 2
            or ngram_ids.shape[1] != self.heads
            or ngram_ids.dtype not in (torch.int32, torch.int64)
            or ngram_ids.numel() > self.pipeline.capacity
            or hidden_states.shape[0] != ngram_ids.shape[0]
        ):
            raise ValueError("Qwen PLE input shape/device exceeds workspace")
        n = ngram_ids.shape[0]
        if self.phase_counts and sum(self.phase_counts) > n:
            raise ValueError("scheduler phases exceed token buffer")
        if (
            self.request_phase_state is None
            and self.token_phases is not None
            and self.token_phases.numel() < n
        ):
            raise ValueError("phase mask shorter than token buffer")
        current = torch.cuda.current_stream(self.device)
        self.prefetch_stream.wait_stream(current)
        if self.has_consumer and not torch.cuda.is_current_stream_capturing():
            self.prefetch_stream.wait_event(self.consumed)
        self.tokens = n
        with torch.cuda.stream(self.prefetch_stream):
            stream = self.prefetch_stream.cuda_stream
            if n:
                if self.request_phase_state is not None:
                    from .qwen_kernels import request_phases

                    flags, starts, padding = self.request_phase_state
                    self.token_phases = request_phases(starts, flags, n, padding)
                    flags.record_stream(self.prefetch_stream)
                    starts.record_stream(self.prefetch_stream)
                    if padding is not None:
                        padding.record_stream(self.prefetch_stream)
                rows, count, modes = self.pipeline.matrix_input(
                    ngram_ids.data_ptr(),
                    bits=ngram_ids.element_size() * 8,
                    tokens=n,
                    heads=self.heads,
                    local_heads=self.heads,
                    head_start=0,
                    row_stride=ngram_ids.stride(0),
                    column_stride=ngram_ids.stride(1),
                    phases=self.token_phases.data_ptr()
                    if self.token_phases is not None
                    else 0,
                    active_tokens=sum(self.phase_counts) if self.phase_counts else n,
                    decode_tokens=self.phase_counts[0] if self.phase_counts else 0,
                    decode_mode=self.decode_mode,
                    prefill_mode=getattr(self,"prefill_mode","read_write"),
                    stream=stream,
                )
                self.pipeline.mask_ownership(
                    rows, n * self.heads, self.row_start, self.row_end, stream=stream
                )
                self.last_result = self.pipeline.submit_device(
                    rows,
                    count,
                    self.backend,
                    modes=modes,
                    stream=stream,
                    reference_bound=n * self.heads,
                    output=self.raw.data_ptr(),
                    references=n * self.heads,
                    raw_output=True,
                    defer_commit=True,
                )
                self.pipeline.assert_success_device(stream=stream)
            self.pipeline.profile_mark("ready", stream)
            if self.maintenance_mode == "critical":
                from .ablation import enqueue_commit

                enqueue_commit(self, self.prefetch_stream)
            self.ready.record(self.prefetch_stream)
            ngram_ids.record_stream(self.prefetch_stream)
            if self.token_phases is not None:
                self.token_phases.record_stream(self.prefetch_stream)
        self.state = "prepared"

    @torch.inference_mode()
    def forward(self, hidden_states):
        if self.state == "delayed":
            ids, self.delayed_ids = self.delayed_ids, None
            self.state = "idle"
            self.start_prefetch(hidden_states, ids, _launch_deferred=True)
        if (
            self.closed
            or self.state != "prepared"
            or hidden_states.shape[0] != self.tokens
        ):
            raise RuntimeError(
                "Qwen lookup must be prepared exactly once before consumption"
            )
        current = torch.cuda.current_stream(self.device)
        external_capture = self.external_gds_graph and torch.cuda.is_current_stream_capturing()
        if not external_capture:
            self.pipeline.profile_mark("need", current.cuda_stream)
        if external_capture:
            pass  # Runner completes lookup into persistent raw storage before replay.
        elif getattr(self.backend, "host_completion_required", False):
            self.ready.synchronize()
        else:
            current.wait_event(self.ready)
        active = self.raw[: self.tokens]
        if self.tp_size > 1:
            if self.dtype == torch.float8_e4m3fn:
                # Each row has exactly one owner; byte addition preserves bits.
                active = self.parallel_group.all_reduce(active.view(torch.int8)).view(
                    self.dtype
                )
            else:
                active = self.parallel_group.all_reduce(active)
        # Fresh graph-owned output, never alias the staging generation.
        result = active.flatten(-2).clone()
        if external_capture:
            self.state = "retired"
            return result
        self.handoff.record(current)
        if torch.cuda.is_current_stream_capturing():
            if not self.has_consumer:
                raise RuntimeError("Graph requires an eager warmup before capture")
            self.event_runtime.check(
                self.event_runtime.lib.cudaEventRecordWithFlags(
                    self.consumed.cuda_event, current.cuda_stream, 1
                )
            )
        else:
            self.consumed.record(current)
        self.has_consumer = True
        self.pipeline.profile_mark("handoff", current.cuda_stream)
        with torch.cuda.stream(self.prefetch_stream):
            self.prefetch_stream.wait_event(self.handoff)
            if self.tokens and getattr(self.pipeline, "pending_commit", False):
                producer = self.prefetch_stream.cuda_stream
                maintenance = getattr(self.backend, "io_stream", producer)
                if maintenance != producer:
                    runtime = self.backend.runtime
                    runtime.check(
                        runtime.lib.cudaEventRecord(self.backend.request, producer)
                    )
                    runtime.check(
                        runtime.lib.cudaStreamWaitEvent(
                            maintenance, self.backend.request, 0
                        )
                    )
                self.pipeline.commit_device(stream=maintenance)
                self.pipeline.assert_success_device(stream=maintenance)
                if maintenance != producer:
                    runtime.check(
                        runtime.lib.cudaEventRecord(self.backend.ready, maintenance)
                    )
                    runtime.check(
                        runtime.lib.cudaStreamWaitEvent(producer, self.backend.ready, 0)
                    )
            self.committed.record(self.prefetch_stream)
        self.state = "retired"
        return result

    def finish_batch(self):
        """GPU-only join, latest at batch end, before workspace/cache reuse."""
        if self.external_gds_graph and torch.cuda.is_current_stream_capturing():
            return
        if self.state == "retired":
            self.profile_mark("batch_end_need")
            torch.cuda.current_stream(self.device).wait_event(self.committed)
            self.profile_mark("batch_end")

    @torch.inference_mode()
    def prepare_external(self, ngram_ids):
        """Complete raw lookup before replay; ETP reduction stays in the Graph."""
        if not self.external_gds_graph or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("external Qwen lookup requires non-capture GDS mode")
        self.start_prefetch(ngram_ids, ngram_ids)
        self.ready.synchronize()
        # No prior Graph consumer may still be using raw; start_prefetch's
        # stream dependency and this completion synchronize the preceding work.
        if getattr(self.pipeline, "pending_commit", False):
            self.pipeline.commit_device(stream=self.prefetch_stream.cuda_stream)
            self.pipeline.assert_success_device(stream=self.prefetch_stream.cuda_stream)
        self.prefetch_stream.synchronize()
        self.state = "retired"

    def begin_profile(self):
        if self.external_gds_graph and torch.cuda.is_current_stream_capturing():
            return
        self.pipeline.profile_begin(torch.cuda.current_stream(self.device).cuda_stream)

    def profile_mark(self, stage):
        if self.external_gds_graph and torch.cuda.is_current_stream_capturing():
            return
        self.pipeline.profile_mark(
            stage, torch.cuda.current_stream(self.device).cuda_stream
        )

    def configure_checkpoint(self, manifest, embedding_method):
        """Zero-size descriptors verify lazy checkpoint parts, never hold the table."""
        if self.state != "idle" or hasattr(self, "weight"):
            raise RuntimeError("checkpoint descriptors are initialization-only")
        descriptor = manifest["source"]["descriptor"]
        if descriptor["head_dim"] != 160 or len(descriptor["head_sizes"]) != self.heads:
            raise ValueError("checkpoint head geometry differs from adapter")
        self.org_vocab_size = descriptor["padded_rows"]
        self.num_embeddings = self.org_vocab_size
        self.embedding_method = embedding_method
        self.expected_hash_buffers = manifest["source"].get("hash_buffers", {})
        self.checkpoint_parts = {
            part["row_start"]: part for part in manifest["checkpoint_parts"]
        }
        if len(self.checkpoint_parts) != len(manifest["checkpoint_parts"]):
            raise ValueError("ambiguous checkpoint part starts")
        self.verified_parts = set()
        self.checkpoint_ready = False
        self.scale_verified = self.dtype != torch.float8_e4m3fn
        weight = torch.nn.Parameter(
            torch.empty(0, dtype=self.dtype, device="cpu"), requires_grad=False
        )

        def load_weight(_parameter, tensor, checkpoint_start=None):
            start = 0 if checkpoint_start is None else checkpoint_start
            part = self.checkpoint_parts.get(start)
            if (
                part is None
                or tuple(tensor.shape) != (part["rows"], 160)
                or tensor.dtype != self.dtype
                or tensor.device.type != "cpu"
                or not tensor.is_contiguous()
            ):
                raise ValueError("unexpected lazy Qwen checkpoint part")
            raw = memoryview(
                tensor.detach()
                .narrow(0, 0, part["logical_rows"])
                .view(torch.uint8)
                .numpy()
            ).cast("B")
            digest = hashlib.sha256()
            for offset in range(0, len(raw), 4 * 1024**2):
                digest.update(raw[offset : offset + 4 * 1024**2])
            if digest.hexdigest() != part["logical_sha256"]:
                raise ValueError(
                    "Qwen checkpoint bytes differ from deployed sector image"
                )
            self.verified_parts.add(start)
            self.checkpoint_ready = self.scale_verified and len(
                self.verified_parts
            ) == len(self.checkpoint_parts)

        weight.weight_loader = load_weight
        self.register_parameter("weight", weight)
        if self.dtype == torch.float8_e4m3fn:
            scale = manifest["global_scale"]
            self.register_parameter(
                "weight_scale",
                torch.nn.Parameter(
                    torch.tensor([scale], dtype=torch.bfloat16, device=self.device),
                    requires_grad=False,
                ),
            )

            def load_scale(parameter, tensor, **kwargs):
                if (
                    tensor.numel() != 1
                    or tensor.dtype not in (torch.bfloat16, torch.float32)
                    or tensor.device.type != "cpu"
                    or float(tensor.reshape(-1)[0]) != scale
                ):
                    raise ValueError("Qwen global scale differs from deployed image")
                self.scale_verified = True
                self.checkpoint_ready = len(self.verified_parts) == len(
                    self.checkpoint_parts
                )

            self.weight_scale.weight_loader = load_scale

    def dequantize(self, embeddings, output_dtype):
        if not hasattr(self, "embedding_method"):
            raise RuntimeError("checkpoint method not configured")
        return self.embedding_method.dequantize(self, embeddings, output_dtype)

    def close(self):
        if self.closed:
            return
        if self.state == "prepared":
            raise RuntimeError("consume prepared lookup before normal shutdown")
        self.prefetch_stream.synchronize()
        if self.has_consumer:
            self.consumed.synchronize()
        if self.profile_export is not None:
            from .telemetry import export_profile

            self.event_runtime.check(self.event_runtime.lib.cudaDeviceSynchronize())
            try:
                options = dict(self.profile_export)
                if self.dispatch_recorder is not None:
                    options["associations"] = self.dispatch_recorder.records
                    options["metadata"] = options["metadata"] | {
                        "dispatch_metadata_dropped": self.dispatch_recorder.dropped,
                        "dispatch_correlation_enabled": self.dispatch_recorder.next_id
                        > 0,
                    }
                export_profile(self.pipeline, **options)
            except (OSError, ValueError) as error:
                import sys

                print(f"PROFILE_EXPORT_FAILED: {error}", file=sys.stderr)
        if self.owns_backend:
            self.backend.close()
        self.pipeline.close()
        if self.resource_owner is not None:
            self.resource_owner.close()
        self.closed = True
