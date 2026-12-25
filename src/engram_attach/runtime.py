"""Request-aware transport and residual injection for vLLM's decoder-layer ABI."""

from contextlib import contextmanager
import inspect

import numpy as np
import torch
from torch.nn import functional as F

from .table_lookup import lookup_rows, multipliers
from .storage import Store


class Step:
    def __init__(self, batch, states, max_order):
        self.count = batch.num_tokens
        self.ids = batch.input_ids[: self.count].long()
        self.starts = batch.query_start_loc[: batch.num_reqs].long()
        self.ends = batch.query_start_loc[1 : batch.num_reqs + 1].long()
        i = torch.arange(self.count, device=self.ids.device)
        self.req = torch.bucketize(i, self.ends, right=True)
        self.slots = batch.idx_mapping[: batch.num_reqs].long()
        self.local = i - self.starts[self.req]
        first = batch.positions[self.starts]
        self.first = first
        # Only read N-1 boundary tokens per request from the runner's history
        # (can be UVA). The rest come from the actual scheduled token buffer.
        tail_pos = first[:, None] + torch.arange(1 - max_order, 0, device=i.device)
        tails = states.all_token_ids.gpu[self.slots[:, None], tail_pos.clamp_min(0)]
        padded = torch.where(tail_pos >= 0, tails, 2)
        self.windows = [self.ids]
        for lag in range(1, max_order):
            self.windows.append(
                torch.where(
                    self.local >= lag,
                    self.ids[(i - lag).clamp_min(0)],
                    padded[
                        self.req, (self.local - lag).clamp(min=1 - max_order, max=-1)
                    ],
                )
            )
        self.decode = (
            (
                batch.positions[: self.count]
                >= states.prompt_len.gpu[self.slots][self.req]
            )
            .int()
            .contiguous()
        )


class Injection:
    def __init__(
        self,
        spec,
        directory,
        seed,
        tp_rank,
        tp,
        max_tokens,
        max_reqs,
        width,
        device,
        media=None,
        shared=None,
        layouts=None,
    ):
        self.spec = spec
        self.store = Store(
            spec, directory, seed, tp_rank, tp, max_tokens, device, media, shared, layouts
        )
        lo, hi = self.store.h0, self.store.h1
        start, end = lo,hi
        try:
            offsets = np.cumsum((0,) + spec.sizes[:-1])
            self.sizes = torch.tensor(spec.sizes[start:end], device=device)
            self.offsets = torch.tensor(offsets[start:end], device=device)
            self.orders = [(j // spec.heads) + 2 for j in range(start, end)]
            self.mult = multipliers(seed, spec)
            gen = torch.Generator().manual_seed(seed + spec.block)
            full = (
                torch.randn(
                    2 * width, len(spec.sizes) * spec.dim, generator=gen, device="cpu"
                )
                / (len(spec.sizes) * spec.dim) ** 0.5
            )
            self.weight = (
                full[:, lo * spec.dim : hi * spec.dim]
                .to(device=device, dtype=torch.bfloat16)
                .contiguous()
            )
            self.conv = (torch.randn(4, width, generator=gen, device="cpu") * 0.02).to(
                device=device, dtype=torch.bfloat16
            )
            self.history = torch.zeros(
                max_reqs, 3, width, device=device, dtype=torch.bfloat16
            )
        except BaseException:
            self.store.close()
            raise

    def start(self, step):
        adapter = self.store.adapter
        if adapter is not None and adapter.pipeline.profile_capacity:
            adapter.begin_profile()
        ids = lookup_rows(step.windows, self.mult, self.orders, self.sizes, self.offsets)
        self.store.start(ids, step.decode)

    def delta(self, step, rows, query, group):
        kv = F.linear(rows, self.weight)
        if group is not None:
            kv = group.all_reduce(kv)
        value, key = kv.chunk(2, dim=1)
        # Cosine-similarity gate on the logical residual stream.
        gate = (
            (F.normalize(query.float(), dim=-1) * F.normalize(key.float(), dim=-1))
            .sum(-1, keepdim=True)
            .sigmoid()
        )
        y = value * gate.to(value.dtype)
        from conv_blocks import restore, save
        restore(self,step,group)
        saved = self.history[step.slots]

        def lagged(req, ix, lag):
            local = ix - step.starts[req] - lag
            past = saved[req, local.clamp(-3, -1)]
            return torch.where(
                (local >= 0)[:, None],
                y[(ix - lag).clamp_min(0)],
                torch.where((step.first[req] + local >= 0)[:, None], past, 0),
            )

        ix = torch.arange(step.count, device=y.device)
        out = y + y * self.conv[3]
        for lag in range(1, 4):
            out = out + lagged(step.req, ix, lag) * self.conv[3 - lag]
        req = torch.arange(len(step.starts), device=y.device)
        save(self,step,group,lagged)
        self.history[step.slots] = torch.stack(
            [lagged(req, step.ends - 1, lag) for lag in (2, 1, 0)], dim=1
        )
        return out


class Controller:
    def __init__(self, body, settings, runner, tp):
        from vllm.compilation.breakable_cudagraph import eager_break_during_capture

        seed, directory, specs = settings
        if not specs:
            raise ValueError("use the stock worker for the bare backbone")
        width = runner.model_config.hf_text_config.hidden_size
        depth = len(body.layers)
        if (
            depth != runner.model_config.hf_text_config.num_hidden_layers
            or specs[-1].block > depth
        ):
            raise ValueError("injection block outside full decoder stack")
        self.runner = runner
        self.group = tp if tp.world_size > 1 else None
        self.sequence_parallel = bool(getattr(body, "use_sequence_parallel", False))
        self.modules = {}
        # One owner per worker/device for immutable row routing; cache and weights stay per layer.
        self.layouts = {}
        self.handles = []
        self.order = [s.block for s in specs]
        self.max_order = max(s.n for s in specs)
        self.step = None
        self.cursor = 0
        self.previous = {}
        self.warmup_history = None
        self.synthetic_prefix_slots_initialized = 0
        self.calls = {s.block: 0 for s in specs}
        self.real_steps = 0
        import os, json
        from pathlib import Path
        from .raw import open_shared

        media_path = os.environ.get("ENGRAM_ATTACH_MEDIA")
        media = json.loads(Path(media_path).read_text()) if media_path else None
        self.shared = None
        try:
            if any(s.storage == "native" for s in specs):
                self.shared = open_shared(
                    os.environ["ENGRAM_ATTACH_OWNER"], runner.device.index
                )
            for spec in specs:
                self.modules[spec.block] = Injection(
                    spec,
                    directory,
                    seed,
                    tp.rank_in_group,
                    tp.world_size,
                    runner.max_num_tokens,
                    runner.max_num_reqs,
                    width,
                    runner.device.index,
                    media,
                    self.shared,
                    self.layouts,
                )
            for block in sorted({1, *self.order}):
                layer = body.layers[block - 1]
                params = inspect.signature(layer.forward).parameters
                if not {"positions", "hidden_states", "residual"} <= set(params):
                    raise TypeError(
                        f"unsupported decoder input signature at Block {block}: {params}"
                    )

                def make_hook(block, signature):
                    params = list(signature)
                    residual_default = signature["residual"].default

                    @eager_break_during_capture
                    def launch():
                        if self.step is not None:
                            first = self.modules[self.order[0]]
                            if first.spec.prefetch == "overlap":
                                first.start(self.step)

                    @eager_break_during_capture
                    def consume(hidden, residual, out):
                        out.zero_()
                        if self.step is None:
                            return
                        if (
                            self.cursor >= len(self.order)
                            or self.order[self.cursor] != block
                        ):
                            raise RuntimeError(
                                f"invalid injection order at Block {block}"
                            )
                        unit = self.modules[block]
                        if unit.spec.prefetch == "on_demand":
                            unit.start(self.step)
                        rows = unit.store.take()
                        self.cursor += 1
                        if self.cursor < len(self.order):
                            following = self.modules[self.order[self.cursor]]
                            if following.spec.prefetch == "overlap":
                                following.start(self.step)
                        n = self.step.count
                        query = hidden if residual is None else hidden + residual
                        sharded = self.sequence_parallel and self.group is not None
                        if sharded:
                            query = self.group.all_gather(query, dim=0)
                        if query.ndim != 2 or len(query) < n:
                            raise RuntimeError("unrecognized hidden-state sharding")
                        delta = unit.delta(self.step, rows, query[:n], self.group)
                        start = self.group.rank_in_group * len(hidden) if sharded else 0
                        count = max(0, min(len(out), n - start))
                        out[:count].copy_(delta[start : start + count])
                        self.calls[block] += 1

                    def hook(module, args, kw):
                        if block == 1:
                            launch()
                        if block not in self.modules:
                            return

                        def arg(name):
                            if name in kw:
                                return kw[name]
                            idx = params.index(name)
                            if (
                                name == "residual"
                                and idx >= len(args)
                                and residual_default is not inspect.Parameter.empty
                            ):
                                return residual_default
                            return args[idx]

                        hidden = arg("hidden_states")
                        delta = torch.empty_like(hidden)
                        consume(hidden, arg("residual"), delta)
                        injected = hidden + delta
                        if "hidden_states" in kw:
                            return args, dict(kw, hidden_states=injected)
                        pos = params.index("hidden_states")
                        return (*args[:pos], injected, *args[pos + 1 :]), kw

                    return hook

                self.handles.append(
                    layer.register_forward_pre_hook(
                        make_hook(block, params), with_kwargs=True
                    )
                )
        except BaseException:
            self.close()
            raise

    @contextmanager
    def framework_warmup(self):
        self.warmup_history = {}
        try:
            yield
        finally:
            # Warmup owns the slots it touched; their tensors now contain synthetic state.
            for slot in self.warmup_history:
                self.previous.pop(slot, None)
            self.warmup_history = None

    def prepare(self, batch, states, scheduler_output=None):
        history = self.previous if self.warmup_history is None else self.warmup_history
        # MLA sizing creates *new* synthetic requests with an already-computed
        # prefix. Run the full Engram forward, with neutral missing conv history.
        new_prefixes = (
            {}
            if self.warmup_history is None
            else {
                r.req_id: r.num_computed_tokens
                for r in scheduler_output.scheduled_new_reqs
                if r.num_computed_tokens > 0
            }
        )

        checkpoints=None
        if self.warmup_history is None and self.runner.vllm_config.cache_config.enable_prefix_caching:
            from conv_blocks import plan
            checkpoints=plan(self.runner,batch,history)
        for rid, slot, start, count in zip(
            batch.req_ids,
            batch.idx_mapping_np,
            batch.num_computed_tokens_np,
            batch.num_scheduled_tokens,
        ):
            slot = int(slot)
            if start and new_prefixes.get(rid) == start:
                for unit in self.modules.values():
                    unit.history[slot].zero_()
                self.synthetic_prefix_slots_initialized += 1
            elif start and checkpoints is None and history.get(slot) != (rid, int(start)):
                raise ValueError(
                    f"cannot restore Engram conv history for {rid} at {start}"
                )
            history[slot] = (rid, int(start + count))
        self.step = Step(batch, states, self.max_order)
        self.step.checkpoints = checkpoints
        self.cursor = 0

    def complete(self):
        if self.step is not None:
            if self.cursor != len(self.order):
                raise RuntimeError(
                    "model did not consume every configured Engram layer"
                )
            for unit in self.modules.values():
                if unit.store.adapter is not None and unit.store.developer is None:
                    unit.store.adapter.finish_batch()
            self.real_steps += 1

    def reset_window(self):
        if self.step is not None or self.warmup_history is not None:
            raise RuntimeError("reset requires a drained engine between independent windows")
        torch.cuda.synchronize()
        resident = {}
        for block, unit in self.modules.items():
            adapter = unit.store.adapter
            if adapter is not None:
                if adapter.state not in ("idle", "retired"):
                    raise RuntimeError(f"block {block} has outstanding work")
                adapter.pipeline.reset_startup()
                resident[block] = adapter.pipeline.cache_fingerprint()["resident_rows"]
                if resident[block]:
                    raise RuntimeError(f"block {block} retained dynamic rows after reset")
            unit.history.zero_()
        self.previous.clear()
        torch.cuda.synchronize()
        return resident

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.step = None
        errors = []
        for block, unit in list(self.modules.items()):
            try:
                unit.store.close()
            except Exception as exc:
                errors.append(exc)
            else:
                del self.modules[block]
        if errors:
            # A failed consumer may still reference the shared native binding.
            raise RuntimeError(f"{len(errors)} Engram store(s) did not close") from errors[0]
        self.layouts.clear()
        if self.shared is not None:
            self.shared.close()
            if self.shared.green_resource:
                self.shared.green_resource.close()
            self.shared = None
