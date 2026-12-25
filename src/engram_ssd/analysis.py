"""Strict GPU timeline analysis; independent of CUDA, service and profiler tools."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from .html_report import write_html
from .lab_report import write_json

PAIRS = {
    "hash_us": ("prefetch", "hashed"),
    "fetch_us": ("prefetch", "ready"),
    "planning_us": ("prefetch", "planned"),
    "dedup_us": ("prefetch", "dedup_done"),
    "cache_query_us": ("dedup_done", "lookup_done"),
    "address_us": ("lookup_done", "planned"),
    "io_and_extract_us": ("planned", "ready"),
    "first_block_us": ("block_start", "block_end"),
    "prefetch_to_block_start_us": ("prefetch", "block_start"),
    "hash_to_block_start_us": ("hashed", "block_start"),
    "maintenance_us": ("commit_start", "commit_end"),
    "tail_wait_us": ("batch_end_need", "batch_end"),
    "consumer_wait_to_handoff_us": ("need", "handoff"),
}


def distribution(values):
    values = sorted(values)

    def percentile(q):
        index = (len(values) - 1) * q
        lo = int(index)
        hi = min(len(values) - 1, lo + 1)
        return values[lo] + (values[hi] - values[lo]) * (index - lo)

    return {
        "n": len(values),
        "min": values[0],
        "max": values[-1],
        "mean": sum(values) / len(values),
        **{f"p{q}": percentile(q / 100) for q in (50, 95, 99)},
    }


def analyze(records):
    groups = defaultdict(lambda: defaultdict(list))
    totals = defaultdict(lambda: defaultdict(int))
    batches = defaultdict(dict)
    examples = []
    seen = set()
    excluded, count = 0, 0
    for record in records:
        if record.get("schema_version") != 1:
            raise ValueError("unsupported timeline schema")
        identity = tuple(record.get(k) for k in ("run_id", "rank", "module", "batch"))
        if any(v is None for v in identity) or identity in seen:
            raise ValueError("missing or duplicate timeline identity")
        seen.add(identity)
        if record.get("warmup") or record.get("status") != "pass":
            excluded += 1
            continue
        times = record.get("timestamps_ns", {})
        if any(type(v) is not int or v < 0 for v in times.values()):
            raise ValueError("timestamps must be nonnegative integer GPU nanoseconds")
        key = tuple(
            str(record.get(k, "unknown"))
            for k in (
                "case_id",
                "workload",
                "phase",
                "module",
                "rank",
                "transport",
                "execution",
                "scheduled_tokens",
                "active_requests",
            )
        )
        metrics = groups[key]
        for name, value in record.get("counters", {}).items():
            if type(value) is not int or value < 0:
                raise ValueError("counters must be nonnegative integers")
            totals[key][name] += value
        if {"handoff", "commit_start"} <= times.keys():
            # The consumer publishes the handoff event before its timestamp
            # kernel. Maintenance on another stream can precede that marker.
            # Preserve the signed observation; it is not an ordered delay.
            metrics["maintenance_start_relative_to_handoff_us"].append(
                (times["commit_start"] - times["handoff"]) / 1000
            )
        for name, (start, end) in PAIRS.items():
            if name in ("planning_us", "dedup_us") and "hashed" in times:
                start = "hashed"
            if start in times and end in times:
                if times[end] < times[start] and name != "hash_to_block_start_us":
                    raise ValueError(f"negative ordered interval: {name}")
                metrics[name].append((times[end] - times[start]) / 1000)
        if {"prefetch", "ready", "need"} <= times.keys():
            if times["need"] < times["prefetch"]:
                raise ValueError("need precedes prefetch")
            metrics["window_us"].append((times["need"] - times["prefetch"]) / 1000)
            slack = (times["need"] - times["ready"]) / 1000
            metrics["slack_us"].append(slack)
            metrics["residual_wait_us"].append(max(0, -slack))
            metrics["deadline_miss_fraction"].append(float(slack < 0))
            fetch = times["ready"] - times["prefetch"]
            metrics["hidden_fraction"].append(
                1 if fetch == 0 else min(1, (times["need"] - times["prefetch"]) / fetch)
            )
            if {"block_start", "block_end"} <= times.keys():
                block_start, block_end = times["block_start"], times["block_end"]
                if block_end < block_start:
                    raise ValueError("negative Transformer block interval")
                # Use the intersection, not min(duration), because launch gaps
                # can shift the two intervals relative to one another.
                overlap = max(0, min(times["ready"], block_end)
                              - max(times["prefetch"], block_start))
                available_block = max(0, min(times["need"], block_end)
                                      - max(times["prefetch"], block_start))
                metrics["fetch_transformer_overlap_us"].append(overlap / 1000)
                metrics["fetch_transformer_overlap_fraction"].append(
                    overlap / fetch if fetch else 1)
                metrics["ready_after_transformer_end_us"].append(
                    max(0, times["ready"] - block_end) / 1000)
                metrics["ready_margin_at_transformer_end_us"].append(
                    (block_end - times["ready"]) / 1000)
                metrics["window_outside_transformer_us"].append(
                    (times["need"] - times["prefetch"] - available_block) / 1000)
            if "handoff" in times:
                after_local = times["handoff"] - max(times["ready"], times["need"])
                if after_local < 0:
                    raise ValueError("handoff precedes local readiness")
                metrics["exchange_after_local_ready_us"].append(after_local / 1000)
            dispatch = record.get("dispatch_id")
            batch_key = tuple(
                record.get(k) for k in ("run_id", "case_id", "module")
            ) + (
                ("dispatch", dispatch)
                if dispatch is not None
                else ("batch", record["batch"]),
            )
            if record["rank"] in batches[batch_key]:
                raise ValueError(
                    "multiple measured profile records for one rank/dispatch; exclude capture warmups explicitly"
                )
            batches[batch_key][record["rank"]] = {
                "wait_us": max(0, -slack),
                "tp_size": record.get("tp_size", 1),
            }
        if len(examples) < 8 and "prefetch" in times:
            examples.append(
                {"key": list(key), "batch": record["batch"], "timestamps_ns": times}
            )
        count += 1
    return {
        "schema_version": 1,
        "status": "pass" if count else "empty",
        "included": count,
        "excluded": excluded,
        "clock_scope": "per-rank GPU only; no cross-device clock subtraction",
        "maintenance_marker_semantics": "commit_start minus handoff marker is signed across streams; negative does not violate the handoff event dependency",
        "examples": examples,
        "tp_batches": [
            {
                "key": list(key),
                "ranks": sorted(ranks),
                "complete": set(ranks)
                == set(range(max(v["tp_size"] for v in ranks.values()))),
                "max_local_wait_us": max(v["wait_us"] for v in ranks.values()),
                "interpretation": "maximum measured local wait, not collective skew or synchronized global time",
            }
            for key, ranks in sorted(batches.items(), key=lambda item: str(item[0]))
        ],
        "group_fields": [
            "case_id",
            "workload",
            "phase",
            "module",
            "rank",
            "transport",
            "execution",
            "scheduled_tokens",
            "active_requests",
        ],
        "groups": [
            {
                "key": list(key),
                "totals": dict(totals[key]),
                "ratios": {
                    "deadline_miss_fraction": sum(metrics["deadline_miss_fraction"])
                    / len(metrics["deadline_miss_fraction"])
                    if metrics["deadline_miss_fraction"]
                    else None,
                    "unique_per_reference": totals[key]["unique"]
                    / totals[key]["references"]
                    if totals[key]["references"]
                    else None,
                    "hot_hit_fraction_unique": totals[key]["hot_hits"]
                    / totals[key]["unique"]
                    if totals[key]["unique"]
                    else None,
                    "dynamic_hit_fraction_unique": totals[key]["dynamic_hits"]
                    / totals[key]["unique"]
                    if totals[key]["unique"]
                    else None,
                    "io_bytes_per_miss": totals[key]["sectors"]
                    * 512
                    / totals[key]["misses"]
                    if totals[key]["misses"]
                    else None,
                },
                "metrics": {
                    name: distribution(values)
                    for name, values in sorted(metrics.items())
                    if values
                },
            }
            for key, metrics in sorted(groups.items())
        ],
    }


def read_records(paths):
    for path in paths:
        with Path(path).open() as source:
            for line in source:
                if len(line) > 1024 * 1024:
                    raise ValueError("timeline line exceeds 1 MiB")
                if line.strip():
                    value = json.loads(line)
                    yield value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    result = analyze(read_records(args.inputs))
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "analysis.json", result)
    with (args.output / "analysis.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            result["group_fields"]
            + ["metric", "n", "mean", "p50", "p95", "p99", "unit"]
        )
        for group in result["groups"]:
            for name, values in group["metrics"].items():
                writer.writerow(
                    group["key"]
                    + [name]
                    + [values[k] for k in ("n", "mean", "p50", "p95", "p99")]
                    + ["us" if name.endswith("_us") else "ratio"]
                )
    write_html(args.output / "index.html", result, "Engram GPU 时间线分析")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
