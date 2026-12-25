"""Check the aggregate CSVs offline. This does not run any GPU/SSD tests."""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name, keys, count):
    with (ROOT / (name + ".csv")).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    data = {tuple(r[k] for k in keys): r for r in rows}
    if len(data) != count or len(rows) != count:
        raise ValueError(f"Unexpected or duplicate rows in {name}")
    return data


def check(a, b):
    if not math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Different results: {a} vs {b}")


def run():
    serving = read("serving", ("model", "path", "source", "load"), 128)
    pct = []
    for (model, path, source, concurrency), row in serving.items():
        baseline = serving[model, "hbm", source, concurrency]
        value = 100 * float(row["output_tps"]) / float(baseline["output_tps"])
        check(row["hbm_pct"], value)
        if path == "native-full" and concurrency == "128":
            pct.append(value)
    check(len(pct), 12)
    print(f"FlashGram throughput relative to HBM at 128 sessions: {min(pct):.1f}% to {max(pct):.1f}%")
    def metric(path, field):
        return float(serving["DeepSeek-V4.1-Flash", path, "open-swe", "512"][field])
    for field in ("output_tps", "ttft_ms", "tpot_ms"):
        ratio = metric("native-full", field) / metric("hbm", field)
        print(f"DeepSeek at 512 sessions, {field}: {100*ratio:.1f}% of HBM ({100*(ratio-1):+.1f}%)")
    fetch = read("fetch", ("model", "path", "load"), 27)
    stages = ("dedup", "cache", "lookup", "merge", "submit", "io", "restore")
    for (model, path, shape), row in fetch.items():
        check(sum(float(row[s + "_ms"]) for s in stages), row["total_ms"])
        check(row["reference_ms"], fetch[model, "native-full", shape]["layer_ms"])
        check(float(row["total_ms"]) / float(row["reference_ms"]), row["ratio"])
    print("All 27 fetch stage sums and reference ratios verified.")
    table = read("ablation", ("model", "path"), 24)
    print("Table 1: Qwen3-4B TTFT / TPOT, DeepSeek TTFT / TPOT (ms)")
    for method in ("native", "relay", "gds"):
        for flags in ("full", "front", "cache", "base"):
            key = method + "-" + flags + ("-local" if method == "relay" else "")
            print(key, *(f"{float(table[m, key][f]):.2f}" for m in ("Qwen3-4B", "DeepSeek-V4.1-Flash")
                         for f in ("ttft_ms", "tpot_ms")))


if __name__ == "__main__":
    run()
