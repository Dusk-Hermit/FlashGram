"""Portable entry point for the Engram plugin's diagnostic tools."""

import argparse
import ctypes
import json
import math
import os
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from engram_attach.config import load_config


def doctor(_):
    packages = {}
    for name in ("vllm", "torch", "triton"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    try:
        p = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        gpu = (
            p.stdout.splitlines()
            if not p.returncode and all(len(row.split(",")) == 3 and "GPU-" not in row for row in p.stdout.splitlines())
            else {"exit": p.returncode}
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        gpu = {"error": type(e).__name__}
    drives = []
    for b in sorted(Path("/sys/class/block").glob("nvme*")):
        if (
            not (b / "partition").exists()
            and (b / "queue/logical_block_size").is_file()
        ):
            drives.append(
                {
                    "bytes": int((b / "size").read_text()) * 512,
                    "sector_bytes": int((b / "queue/logical_block_size").read_text()),
                }
            )
    libs = {}
    for name in ("libcuda.so.1", "libcufile.so.0"):
        try:
            ctypes.CDLL(name)
            libs[name] = True
        except OSError:
            libs[name] = False
    return {
        "platform": platform.system(),
        "python": sys.version.split()[0],
        "packages": packages,
        "gpu": gpu,
        "nvme": drives,
        "libraries_loadable": libs,
        "cpu_affinity": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
    }


def inspect_config(args):
    _, _, modules = load_config(args.config)
    if not modules or any(
        m.block > args.layers or len(m.sizes) < args.tp for m in modules
    ):
        raise ValueError("check module count, block number, head count and TP")
    prev = 1
    rows = []
    for m in modules:
        sizes = m.sizes
        n = len(sizes)
        rows.append(
            {
                "block": m.block,
                "gap_layers": m.block - prev,
                "rows_per_token": n,
                "table_rows": sum(sizes),
                "storage": m.storage,
                "prefetch": m.prefetch,
                "prefill": m.prefill,
                "decode": m.decode,
                "head_slices": [
                    [n * r // args.tp, n * (r + 1) // args.tp] for r in range(args.tp)
                ],
            }
        )
        prev = m.block
    return rows


def addresses(args):
    import numpy as np

    runs = json.loads(args.streams.read_text())
    if not isinstance(runs, dict) or not runs:
        raise ValueError("expected an object with one list of LBAs per rank/layer")
    arrays = []
    for name, x in runs.items():
        if not isinstance(x, list) or any(
            type(v) is not int or v < 0 or v > 2**63 - 2 for v in x
        ):
            raise ValueError(f"invalid address stream: {name}")
        arrays.append(np.asarray(x, dtype=np.int64))

    def summary(samples):
        if not samples:
            return {"count": 0}
        a = np.concatenate(samples)
        return {
            "count": len(a),
            "mean_bytes": float(a.mean()) * args.sector_bytes,
            "p50_bytes": float(np.median(a)) * args.sector_bytes,
            "p95_bytes": float(np.percentile(a, 95)) * args.sector_bytes,
            "max_bytes": int(a.max()) * args.sector_bytes,
        }

    gaps = [np.abs(np.diff(x)) for x in arrays if len(x) >= 2]
    result = {"commands": sum(map(len, arrays)), "gap": summary(gaps), "span": {}}
    for depth in args.qd:
        windows = (
            np.lib.stride_tricks.sliding_window_view(x, depth)
            for x in arrays
            if len(x) >= depth
        )
        result["span"][str(depth)] = summary(
            [w.max(axis=1) - w.min(axis=1) + 1 for w in windows]
        )
    return result


def predict(args):
    if (
        sorted(set(args.blocks)) != args.blocks
        or max(args.blocks) > args.layers
        or not 0 <= args.saving <= 100
    ):
        raise ValueError(
            "blocks must be strictly increasing in the model, savings must be 0..100"
        )
    if not all(math.isfinite(x) and x > 0 for x in (args.forward_ms, args.miops)):
        raise ValueError("forward time and MIOPS must be finite and positive")
    raw = args.tokens * args.dp * (args.n - 1) * args.heads
    io = raw * (1 - args.saving / 100) / (args.miops * 1000)
    windows = [
        (b - p) * args.forward_ms / args.layers
        for p, b in zip([1, *args.blocks[:-1]], args.blocks)
    ]
    waits = [max(0.0, io - w) for w in windows]
    return {
        "raw_rows_per_module": raw,
        "io_ms_per_module": io,
        "compute_window_ms": windows,
        "exposed_ms": waits,
        "predicted_forward_ms": args.forward_ms + sum(waits),
    }


def positive(s):
    n = int(s)
    if n <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="tool", required=True)
    sub.add_parser("doctor", help="inventory runtime, GPU and NVMe").set_defaults(
        run=doctor
    )
    c = sub.add_parser(
        "config",
        help="validate plugin configuration and display per-rank head ownership",
    )
    c.add_argument("config", type=Path)
    c.add_argument("--layers", type=positive, required=True)
    c.add_argument("--tp", type=positive, default=1)
    c.set_defaults(run=inspect_config)
    a = sub.add_parser(
        "address-spacing",
        help="measure gaps and sliding-window spans from a list per rank/layer",
    )
    a.add_argument("streams", type=Path)
    a.add_argument("--qd", type=positive, nargs="+", default=[128, 256])
    a.add_argument("--sector-bytes", type=positive, default=512)
    a.set_defaults(run=addresses)
    w = sub.add_parser(
        "window", help="estimate exposed SSD time at each injection point"
    )
    for key in ("layers", "heads", "tokens", "dp"):
        w.add_argument("--" + key, type=positive, required=True)
    w.add_argument("--n", type=int, choices=range(2, 9), required=True)
    for key in ("forward-ms", "miops", "saving"):
        w.add_argument("--" + key, type=float, required=True)
    w.add_argument("--blocks", type=positive, nargs="+", required=True)
    w.set_defaults(run=predict)
    s = sub.add_parser("ssd-read", help="sweep Linux read-only random direct I/O")
    s.add_argument("path", type=Path)
    s.add_argument("--start-mib", type=int, default=0)
    s.add_argument("--span-mib", type=positive, required=True)
    s.add_argument(
        "--payload", type=int, nargs="+", choices=(512, 1024, 1536, 2048), default=[512]
    )
    s.add_argument("--threads", type=int, nargs="+", default=[1])
    s.add_argument("--qd", type=positive, nargs="+", default=[16])
    s.add_argument("--seconds", type=int, default=5)
    s.add_argument("--warmup", type=int, default=1)
    args = p.parse_args()
    try:
        if args.tool == "ssd-read":
            from ssd import measure

            if (
                not 1 <= args.seconds <= 30
                or not 0 <= args.warmup <= 30
                or not all(1 <= n <= 32 for n in args.threads)
                or max(args.qd) > 512
            ):
                p.error(
                    "use 1..32 threads, QD 1..512, sample 1..30 s and warmup 0..30 s"
                )
            result = measure(args)
        else:
            result = args.run(args)
    except (
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
        ImportError,
    ) as e:
        p.exit(1, f"{args.tool}: {e}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
