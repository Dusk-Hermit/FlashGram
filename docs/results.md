# Locating a result

All paths below are relative to `results/`. The 179 rows of `matrix.csv` describe 152 service windows and 27 fixed shapes. The three main CSVs follow matrix order within their letter ranges. Join by model, path, source and load within the corresponding range. `windows.csv` and `fetch_samples.csv` use the matrix ID directly. A plus sign in the figure field marks a measurement used twice.

| Paper item | Source and selection |
|---|---|
| Figure 1 | `fetch.csv`, Qwen3.8-Flash-Next, single-sequence prefill with 512, 1,024, 2,048 or 4,096 new tokens |
| Figures 2, 3, 8, 9 | Architecture and layout drawings in `figures/` |
| Figure 4 | `fig04/random_reads.csv` for payload and alignment. `fig04/trials.csv` and `batch.csv` for per-round latency and the fit |
| Figure 5 | `fig05/demand.csv`, 79 points. Four prefill trials or three decode trials per point |
| Figure 6 | `fig06/segments.csv` counts initial and appended inputs. `fig06/chunks.csv` holds forward times for one 4,096-token input |
| Figure 7 | `fig07/{0,1}.curves.csv` and matching group counts. Use minimum support 1. Mode 0 uses all references and mode 1 uses cache misses. Quartile 1 is the hottest. `attribution*.csv` separates within-gram co-access from other co-access |
| Figure 10 | `serving.csv`, load 128, four models, three sources and four deployments. 48 points |
| Figure 11 | `serving.csv`, Open-SWE at 16 through 512 concurrent sessions, six powers of two. 96 points including 16 shared with Figure 10 |
| Table 1 | `ablation.csv`, Open-SWE at 128 sessions, two models, three transports and four optimization settings. 24 points |
| Figure 12 | `fetch.csv`, both native models, prefill of 4,096 or decode batches of 1 and 32. 18 points including three shared with Figure 1 |
| Figure 13 | `fig13/summary.csv`, cache hit rate versus dynamic cache share for the two table geometries |
| Figure 14 | `fig14/curves.csv`, five sources, cache disabled or 200,000 rows, group counts on a linear axis |
| Figure 15 | `fig15/grid.csv`, select 4 or 8 modules, shared or separate indexes, TP 1, 2, 4 or 8. The sweep also includes 2 and 16 modules |
| Supporting statistics | `reuse/hot.json` and `reuse/turns.json` report row popularity and temporal reuse. Each file defines its own denominator |

## Deployment keys

`hbm` keeps the tables resident. `native` denotes GPU-initiated I/O, `relay` host relay and `gds` GPUDirect Storage. Host relay works on the heads owned by each tensor-parallel rank, denoted by `-local`. The optimization suffix is independent of the transport.

| Suffix | Hybrid cache | Local reordering |
|---|---|---|
| `base` | off | off |
| `cache` | on | off |
| `front` | off | on |
| `full` | on | on |

Figures 10 and 11 compare HBM, FlashGram, host relay and GDS using `hbm`, `native-full`, `relay-base-local` and `gds-base`. Table 1 varies both optimizations on each transport. Figures 1 and 12 enable both optimizations on all three SSD paths.

## Timing and aggregation

* A001–A128 have 120-second windows. B129–B152 have 240-second windows. The unit of load is active sessions. Each source runs separately. Time windows are independent, including cases with the same model and load in the two experiments.
* `ttft_ms` averages time to the first observed output token. For completed requests with at least two output tokens, TPOT is time from first to last output token divided by output length minus one. `tpot_ms` averages those per-request values. `output_tps` counts system output tokens per second. `hbm_pct` compares the same model, source and load.
* `windows.csv` records the observation denominators. `first_tokens` counts requests with a first token in the window and `no_first` counts the rest. `tpot_n` counts eligible completions. Queue time and the two P95 fields use seconds. Request-level payloads and timing logs remain private. The window means are reported aggregates.
* C153–C179 encode phase, batch size and new tokens per sequence in `load`. `history` is the observed history length, including the extra token for batched decode. Each case contributes 10 repetitions × 8 ranks. The samples contain elapsed times in ms. Average each stage over ranks and repetitions, sum the stages for `total_ms` and sum rank reads before averaging repetitions. The first stage starts at prefetch and includes hashing through deduplication. The remaining boundaries are cache lookup, address resolution, coalescing, submission, I/O completion and vector restoration. `reference_ms` uses the matching FlashGram Layer 0 time. `ratio` is total fetch time divided by this reference.

## Offline calculations

Figure 4 pools the slowest-rank times by command count and fits the medians by nonlinear least squares. Figure 5 reports 16 times the new token count divided by 1,000 times mean Layer 0 time in ms, in MIOPS. The 4B demand curve assumes 16 lookups per token. It is a demand estimate, independent of measured SSD throughput.

For Figure 13 the two headerless replay files use these columns in order.

```
capacity,dynamic_pct,seed,fixed,dynamic,refs,fixed_hits,dynamic_hits,misses,unique_misses,commands,decode_fixed,decode_dynamic,decode_misses
```

Pool the two seeds by summing counts. Hit rate is one minus misses divided by references. Read savings use commands in place of misses. Figure 14 uses 24 references per token on the DeepSeek geometry, including input and output tokens. For Figure 15 the combined budget is 128 MiB. Empty savings with `feasible=0` indicate that the residual memory cannot fit the minimum index. At 100% cache the index is absent. Leave gaps in the curves across infeasible points.

## Block-layer dispatch experiment in Section 5.3.1

`dispatch.csv` contains 16 traced batches per setting. This is a separate transport microbenchmark. Each batch accesses 32 random 4 KiB pages. `issue_span_us` measures the time from the first block-layer issue to the last issue in that batch. `peak_inflight` counts the maximum outstanding reads. Host relay has a median span of 5 μs. The cuFile limits of 32 and 128 yield 112 μs and 110.5 μs, both with median peak depth 20.5. This interval excludes the drain after the last issue. `experiments/dispatch/` contains the workload code. The CSV omits device addresses and kernel records.
