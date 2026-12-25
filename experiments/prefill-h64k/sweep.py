from pathlib import Path
import hashlib, json, math, os, random, statistics, sys, time, traceback

HERE = Path(__file__).resolve().parent
LENGTHS = [1 << i for i in range(7, 17)]
BUDGETS = (65536,)
HISTORY = 65536
CAP = HISTORY + max(LENGTHS) + 1
N = 4


def save(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def model_config(job, family, cap):
    dest = job / "model"
    dest.mkdir()
    if family == "small":
        base = json.loads((HERE / "qwen4b.json").read_text())
        cfg = base["config"]
        source = base["model"] + "@" + base["revision"]
        native = 32768
    else:
        ck = (
            Path(os.environ["ENGRAM_ASSETS"])
            / "models"
            / "Qwen3.8-Flash-Next-BF16-FP8PLE"
        )
        cfg = json.loads((ck / "config.json").read_bytes())
        source = str(ck)
        native = 262144
        for p in ck.iterdir():
            if (
                p.is_file()
                and p.name != "config.json"
                and p.suffix in (".model", ".jinja", ".txt", ".json", ".py")
            ):
                (dest / p.name).symlink_to(p.resolve())
    text = cfg.get("text_config", cfg)
    limit = text["max_position_embeddings"]
    if family == "small":
        # A single frozen position encoding throughout the sweep. Only extend
        # the position-cache bound for synthetic timing, never modify the checkpoint.
        text["max_position_embeddings"] = max(limit, cap)
    else:
        assert limit >= cap and text.get("ple_embedding_dtype") in (
            None,
            "float8_e4m3fn",
        )
        text["ple_embedding_dtype"] = "float8_e4m3fn"
    save(dest / "config.json", cfg)
    return dict(
        source=source,
        native=native,
        original_position_limit=limit,
        config_sha256=hashlib.sha256((dest / "config.json").read_bytes()).hexdigest(),
        position_limit=text["max_position_embeddings"],
        depth=text["num_hidden_layers"],
        extension="synthetic position bound only, RoPE unchanged"
        if limit < cap
        else None,
    )


def engine_options(
    job, family, tp=8, lengths=LENGTHS, budget=BUDGETS[0], cap=CAP, mem=0.90
):
    graph = dict(
        mode=3,
        backend="inductor",
        cudagraph_mode="PIECEWISE",
        use_breakable_cudagraph=True,
        prefill_cudagraph_capture_token_sizes=sorted({min(n, budget) for n in lengths}),
    )
    opts = dict(
        model=str(job / "model"),
        load_format="dummy",
        dtype="bfloat16",
        skip_tokenizer_init=True,
        seed=17,
        language_model_only=True,
        worker_cls="prefill_meter.MeterWorker",
        tensor_parallel_size=tp,
        distributed_executor_backend="mp",
        numa_bind=False,
        enable_chunked_prefill=True,
        max_num_batched_tokens=budget,
        max_num_seqs=1,
        max_model_len=cap,
        gpu_memory_utilization=mem,
        enable_prefix_caching=False,
        async_scheduling=False,
        speculative_config=None,
        compilation_config=graph,
        generation_config="vllm",
        disable_log_stats=True,
    )
    if family == "flash":
        opts["engram_config"] = dict(
            cpu_offload=False,
            disk_offload=False,
            dp_shared_memory=False,
            embedding_across_dp=False,
        )
    return opts


def collect(rows, tp, length, elapsed):
    rows = sorted(rows, key=lambda row: row["rank"])
    if [x["rank"] for x in rows] != list(range(tp)):
        raise ValueError("incomplete TP group")
    if not (elapsed > 0 and math.isfinite(elapsed)):
        raise ValueError("bad wall time")
    for row in rows:
        if [(s["start"], s["n"]) for s in row["steps"]] != [(HISTORY, length)]:
            raise ValueError(
                f"Expected a single {length} token step at {HISTORY}, got {row}"
            )
        step = row["steps"][0]
        if not (
            step["prefill"]
            and step["drafts"] == 0
            and step["padded"] == length
            and step["segments"] > 0
            and step.get("pw")
        ):
            raise ValueError(f"not exact piecewise prefill graph: {step}")
        if not (
            0 < row["block0_ms"] <= step["forward_ms"]
            and math.isfinite(step["forward_ms"])
        ):
            raise ValueError(f"invalid CUDA timing: {row}")
    block0 = max(x["block0_ms"] for x in rows)
    return dict(
        step_ms=elapsed,
        forward_ms=max(x["steps"][0]["forward_ms"] for x in rows),
        layer_ms=block0,
        block0_ms=block0,
        peak_allocated_bytes_by_rank=[x["peak_allocated_bytes"] for x in rows],
        peak_reserved_bytes_by_rank=[x["peak_reserved_bytes"] for x in rows],
        chunk_tokens=[length],
        start_by_rank=[x["steps"][0]["start"] for x in rows],
        segments_by_rank=[x["steps"][0]["segments"] for x in rows],
        block0_by_rank_ms=[x["block0_ms"] for x in rows],
        forward_by_rank_ms=[x["steps"][0]["forward_ms"] for x in rows],
    )


def request(engine, sch, case, rep, tp):
    from vllm import SamplingParams

    length = case["tokens"]
    seed = 71100000 + length * 10 + rep
    history_seed = seed + 100000000
    ids = random.Random(history_seed).choices(range(1000, 32000), k=HISTORY)
    ids.extend(random.Random(seed).choices(range(1000, 32000), k=length))
    prompt = {"type": "token", "prompt_token_ids": ids}
    params = SamplingParams(
        temperature=0, max_tokens=1, detokenize=False, ignore_eos=True
    )
    if engine.has_unfinished_requests() or sch.requests:
        raise RuntimeError("unexpected pending request")
    t = time.perf_counter_ns()
    key = engine.add_request(f"append-{length}-{rep}", prompt, params)
    partial = engine.step()
    req = sch.requests.get(key)
    if (
        req is None
        or req.num_output_tokens
        or req.num_preemptions
        or any(x.finished for x in partial)
    ):
        raise RuntimeError(f"history incomplete or preempted at {HISTORY}, {key}")
    computed = int(req.num_computed_tokens)
    if computed != HISTORY:
        raise RuntimeError(f"history boundary expected {HISTORY}, got {computed}")
    prep_ms = (time.perf_counter_ns() - t) / 1e6
    engine.collective_rpc("meter_begin")
    start = time.perf_counter_ns()
    done = engine.step()
    elapsed = (time.perf_counter_ns() - start) / 1e6
    rows = engine.collective_rpc("meter_end")
    try:
        if (
            engine.has_unfinished_requests()
            or sch.requests
            or len(done) != 1
            or not done[0].finished
            or len(done[0].outputs[0].token_ids) != 1
        ):
            raise RuntimeError("expected one final prefill step returning one token")
        obs = collect(rows, tp, length, elapsed)
    except Exception:
        case.update(unexpected_workers=rows, failed_rep=rep)
        raise
    obs.update(
        seed=seed,
        history_seed=history_seed,
        history_endpoints=[computed],
        history_setup_ms=prep_ms,
    )
    return obs


def measure(
    job, family, tp=8, lengths=LENGTHS, budget=BUDGETS[0], cap=CAP, reps=N, mem=0.90
):
    os.environ["FG_MODEL"] = family
    out = job / "result.json"
    report = dict(
        family=family,
        budget=budget,
        status="starting",
        cases=[],
        tp=tp,
        history=HISTORY,
    )
    assert budget in BUDGETS
    save(out, report)
    engine = None
    try:
        import vllm, torch, transformers
        from vllm import EngineArgs
        from vllm.v1.engine.llm_engine import LLMEngine
        from vllm._version import __commit_id__

        report.update(
            runtime=dict(
                python=sys.executable,
                vllm=vllm.__version__,
                commit=__commit_id__,
                module=vllm.__file__,
                torch=str(torch.__version__),
                transformers=transformers.__version__,
                meter=str(HERE / "prefill_meter.py"),
            )
        )
        assert vllm.__version__ == "0.35.0rc2" and __commit_id__.lstrip("g").startswith(
            "c16520179"
        )
        cfg = model_config(job, family, cap)
        opts = engine_options(job, family, tp, lengths, budget, cap, mem)
        report.update(model=cfg, engine=opts)
        save(out, report)
        engine = LLMEngine.from_engine_args(EngineArgs(**opts))
        core = engine.engine_core.engine_core
        sch = core.scheduler
        actual = engine.vllm_config
        if (
            actual.parallel_config.numa_bind is not False
            or core.batch_queue_size != 1
            or actual.cache_config.enable_prefix_caching
            or actual.scheduler_config.async_scheduling
            or actual.speculative_config is not None
            or actual.scheduler_config.max_num_seqs != 1
        ):
            raise RuntimeError(
                "expected synchronous B1 with NUMA binding, prefix sharing and speculation disabled"
            )
        report["workers"] = engine.collective_rpc("meter_init")
        assert len(report["workers"]) == tp and all(
            x["layers"] == cfg["depth"]
            and x["budget"] == budget
            and x["max_model_len"] == cap
            for x in report["workers"]
        )
        report["status"] = "running"
        save(out, report)
        print("READY", family, flush=True)
        report["phase"] = "append"
        for length in lengths:
            case = dict(
                tokens=length,
                status="running",
                samples=[],
                outside_native=HISTORY + length > cfg["native"],
                layer_source="measured_block0_cuda",
            )
            report["cases"].append(case)
            save(out, report)
            print("START", family, length, flush=True)
            for rep in range(reps + 1):
                obs = request(engine, sch, case, rep, tp)
                if rep == 0:
                    case["warmup_chunks"] = obs["chunk_tokens"]
                else:
                    case["samples"].append(obs)
                save(out, report)
            mean = {
                k: statistics.mean(x[k] for x in case["samples"])
                for k in ["step_ms", "forward_ms", "layer_ms"]
            }
            mean["raw_miops"] = 16 * length / (1000 * mean["layer_ms"])
            mean["layer_us_per_token"] = mean["layer_ms"] * 1000 / length
            case.update(mean=mean, status="pass")
            save(out, report)
            print("PASS", family, length, mean, flush=True)
        report["phase"] = "complete"
        report["status"] = "pass"
    except BaseException:
        report.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        save(out, report)
        if engine is not None:
            engine.engine_core.shutdown()


if __name__ == "__main__":
    measure(Path(sys.argv[1]), sys.argv[2], budget=int(sys.argv[3]))
