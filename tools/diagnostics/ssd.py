"""Linux native AIO SSD random-read measurements."""

import math
import os
import subprocess
import tempfile
from itertools import product
from pathlib import Path


def record(raw, threads, depth, seconds, payload):
    series = [0] * seconds
    histogram = [0] * 512
    issuers = []
    latency_ns = 0
    total_count = 0
    for rank, line in enumerate(raw.splitlines()):
        row = list(map(int, line.split()))
        if len(row) != 6 + seconds + len(histogram) or row[0] != rank:
            raise ValueError("invalid issuer output")
        _, peak, all_reads, occupancy, latency, cpu_time = row[:6]
        samples = row[6 : 6 + seconds]
        count = sum(samples)
        bins = row[6 + seconds :]
        if not (
            0 < count <= all_reads
            and count == sum(bins)
            and peak <= depth
            and 0 <= occupancy <= seconds * 10**9 * depth
        ):
            raise ValueError("invalid issuer count or occupancy")
        series = [a + b for a, b in zip(series, samples)]
        histogram = [a + b for a, b in zip(histogram, bins)]
        issuers.append(
            {
                "rank": rank,
                "read_ios": count,
                "peak_depth": peak,
                "mean_depth": occupancy / (seconds * 1e9),
                "cpu_s_including_warmup_drain": cpu_time / 1e9,
            }
        )
        total_count += all_reads
        latency_ns += latency
    if len(issuers) != threads:
        raise ValueError("missing issuer")
    ios = sum(series)

    def quantile(frac):
        target = math.ceil(frac * ios)
        observed = 0
        for i, n in enumerate(histogram):
            observed += n
            if observed >= target:
                exponent, sub = divmod(i, 8)
                return math.ceil((2**exponent) * (9 + sub) / 8) / 1000

    avg = ios / seconds
    return {
        "aggregate_iops": avg,
        "mib_s": avg * payload / (1 << 20),
        "measured_reads": ios,
        "all_reads_including_warmup_drain": total_count,
        "iops_by_second": series,
        "user_latency_mean_us": latency_ns / ios / 1000,
        "user_p50_upper_us": quantile(0.5),
        "user_p99_upper_us": quantile(0.99),
        "configured_total_depth": threads * depth,
        "measured_mean_total_depth": sum(r["mean_depth"] for r in issuers),
        "issuers": issuers,
    }


def measure(args):
    path = args.path.resolve(strict=True)
    cpus = sorted(cpu for cpu in os.sched_getaffinity(0) if cpu < 1024)
    if max(args.threads) > len(cpus):
        raise ValueError(
            f"requested {max(args.threads)} threads, available CPUs: {len(cpus)}"
        )
    if args.start_mib < 0 or args.span_mib < 1:
        raise ValueError("start must be nonnegative and span must be positive")
    if not path.is_file():
        raise ValueError("select an ordinary file")
    size = path.stat().st_size
    if (args.start_mib + args.span_mib) * (1 << 20) > size:
        raise ValueError("read window exceeds target size")
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "random-read"
        subprocess.run(
            [
                "cc",
                "-O2",
                "-pthread",
                str(Path(__file__).with_name("random_read.c")),
                "-o",
                str(binary),
            ],
            check=True,
        )
        for payload, threads, depth in product(args.payload, args.threads, args.qd):
            cmd = [
                binary,
                path,
                args.start_mib * 2048,
                args.span_mib * 2048,
                payload,
                depth,
                args.seconds,
                args.warmup,
                *cpus[:threads],
            ]
            proc = subprocess.run(
                list(map(str, cmd)),
                text=True,
                stdout=subprocess.PIPE,
                check=True,
                timeout=args.seconds + args.warmup + 90,
            )
            results.append(
                dict(
                    payload_bytes=payload,
                    threads=threads,
                    depth_per_thread=depth,
                    **record(proc.stdout, threads, depth, args.seconds, payload),
                )
            )
    return {
        "start_mib": args.start_mib,
        "span_mib": args.span_mib,
        "sample_seconds": args.seconds,
        "warmup_seconds": args.warmup,
        "cases": results,
    }
