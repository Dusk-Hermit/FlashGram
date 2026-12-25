"""Per-rank CUDA measurement for vLLM 0.35.0rc2. No disk or host offload."""

import os
import torch
from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture


class MeterRunner(GPUModelRunner):
    active = False

    def prepare_inputs(self, *args, **kw):
        batch = super().prepare_inputs(*args, **kw)
        if self.active:
            assert int(batch.num_reqs) == 1
            count = int(batch.num_scheduled_tokens[0])
            assert count == int(batch.num_tokens)
            self.steps.append(
                dict(
                    start=int(batch.num_computed_tokens_np[0]),
                    n=count,
                    padded=int(batch.num_tokens_after_padding),
                    segments=0,
                    prefill=bool(batch.has_prefill),
                    drafts=int(batch.num_draft_tokens),
                )
            )
        return batch


class MeterWorker(Worker):
    def _make_model_runner(self):
        return MeterRunner(self.vllm_config, self.device)

    def load_model(self, *args, **kwargs):
        result = super().load_model(*args, **kwargs)
        r = self.model_runner
        cfg = self.vllm_config
        assert (
            cfg.speculative_config is None
            and not cfg.cache_config.enable_prefix_caching
        )
        assert cfg.load_config.load_format == "dummy"
        model = r.get_model()
        depth = int(cfg.model_config.hf_text_config.num_hidden_layers)
        layers = [
            (name, m)
            for name, m in model.named_modules()
            if name.split(".")[-1] == "layers"
            and isinstance(m, torch.nn.ModuleList)
            and len(m) == depth
        ]
        if len(layers) != 1:
            raise RuntimeError(
                f"Expected one decoder of depth {depth}, got {[n for n, _ in layers]}"
            )
        name, blocks = layers[0]
        tables = [
            m.weight
            for m in model.modules()
            if type(m).__name__ == "Qwen4ExpPLEDeviceEmbedding"
        ]
        if os.environ["FG_MODEL"] == "flash":
            assert len(tables) == 1 and tables[0].is_cuda and tables[0].numel() > 0
            assert tables[0].element_size() == 1 and tables[0].shape[-1] == 160
        other = [
            n
            for n, p in model.named_parameters()
            if p.numel() and p.device.type == "cpu"
        ]
        if other:
            raise RuntimeError(f"Unexpected CPU parameters: {other}")
        self.info = dict(
            rank=int(self.rank),
            device=torch.cuda.get_device_name(),
            layers=depth,
            decoder=name,
            model=type(model).__name__,
            cuda_parameter_bytes=sum(
                p.numel() * p.element_size() for p in model.parameters() if p.is_cuda
            ),
            ple=[
                dict(
                    shape=list(t.shape),
                    dtype=str(t.dtype),
                    bytes=t.numel() * t.element_size(),
                )
                for t in tables
            ],
            max_model_len=cfg.model_config.max_model_len,
            budget=cfg.scheduler_config.max_num_batched_tokens,
            graph=str(cfg.compilation_config.cudagraph_mode),
        )
        # These external events are captured in the graphs, not Python calls at replay.
        self.block = [
            torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)
        ]
        for e in self.block:
            e.record()

        def begin(*_):
            self.block[0].record()

        def finish(*_):
            self.block[1].record()

        blocks[0].register_forward_pre_hook(begin)
        blocks[0].register_forward_hook(finish)
        original = BreakableCUDAGraphCapture.replay

        def track(capture):
            if r.active:
                r.steps[-1]["segments"] += int(capture.num_graphs)
            return original(capture)

        BreakableCUDAGraphCapture.replay = track
        return result

    def meter_init(self):
        r = self.model_runner
        self.info["cuda_allocated_bytes"] = torch.cuda.memory_allocated()
        self.info["cuda_reserved_bytes"] = torch.cuda.memory_reserved()
        self.info["startup_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        self.info["free_after_init_bytes"] = torch.cuda.mem_get_info()[0]
        manager = r.cudagraph_manager
        self.info["breakable"] = bool(manager and manager.use_breakable_cg)
        if not self.info["breakable"]:
            raise RuntimeError(f"breakable graphs not enabled: {self.info}")
        orig = manager.run_pw_graph
        self.events = [
            [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for _ in range((self.info["max_model_len"] - 2) // self.info["budget"] + 1)
        ]
        for pair in self.events:
            for e in pair:
                e.record()

        def timed(*a, **kw):
            if not r.active:
                return orig(*a, **kw)
            index = len(r.steps) - 1
            start, end = self.events[index]
            start.record()
            value = orig(*a, **kw)
            end.record()
            r.steps[index]["pw"] = True
            return value

        manager.run_pw_graph = timed
        torch.cuda.synchronize()
        return self.info

    def meter_begin(self):
        r = self.model_runner
        assert not r.active
        r.steps = []
        # A graph that did not execute the first-layer events must not reuse an old time.
        self.block[1].record()
        self.block[0].record()
        torch.cuda.synchronize()
        # Meter RPCs are outside the measured end-to-end request interval.
        torch.cuda.reset_peak_memory_stats()
        r.active = True

    def meter_end(self):
        r = self.model_runner
        r.active = False
        torch.cuda.synchronize()
        for row, (a, b) in zip(r.steps, self.events):
            if row.get("pw"):
                row["forward_ms"] = a.elapsed_time(b)
        return dict(
            rank=int(self.rank),
            steps=r.steps,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            block0_ms=self.block[0].elapsed_time(self.block[1])
            if len(r.steps) == 1
            else None,
        )
