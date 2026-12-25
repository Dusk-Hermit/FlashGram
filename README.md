# FlashGram

**[FlashGram: Serving Engram Tables for LLM Agents with GPU-Initiated SSD Reads](FlashGram.pdf)**

Boyuan Zhang, Kai Zhang, Yanfei Wang, Yongqiang Yang, Chaoqun Lv, Zhenying He, Yinan Jing, Xiaoyang Wang

[Paper (PDF)](FlashGram.pdf) · [Results](docs/results.md) · [Hardware setup](docs/hardware.md) · [Citation](CITATION.cff)

FlashGram serves Engram embedding tables from NVMe storage. To reduce the number of reads within a short prefetch window, it caches both popular rows and recently accessed rows. It ranks n-grams across orders and packs frequently co-accessed rows from different heads into contiguous groups. A compact index locates the rows after reordering. The GPU combines requests for the same 2 KiB unit and submits reads directly to NVMe queues.

This artifact contains the implementation, experiment configurations, measurements and plotting code behind the paper. Use the [experiment matrix](results/matrix.csv) to locate a measurement and the [data guide](docs/results.md) to interpret it. The [hardware guide](docs/hardware.md) describes a separate service run.

## Reproduce the results locally

The CPU workflow runs offline after dependency installation. It does not access a GPU, an SSD controller, a model checkpoint or a trace archive. Use Linux, Python 3.11, the packages in [requirements.txt](requirements.txt), GCC and a C++17 compiler with OpenMP. The typeset figures also require pdfLaTeX, standalone, TikZ, PGFPlots, Libertine, newtx, Helvetica and fix-cm.

From the repository root invoke `bash tools/reproduce.sh`. Output goes into `build/`. The individual stages can also run separately.

| Entry point | Output |
|---|---|
| `python3 results/check_results.py` | Key throughput and latency ratios, stage totals and Table 1. Python standard library only |
| `bash tools/verify.sh` | File checksums, aggregate and sample checks, SSD latency fit, CPU readback of synthetic tables, replay and configuration tests |
| `python3 tools/plot.py` | Eleven data figures regenerated from the CSV files in `build/plots/` |
| `bash tools/build_offline.sh` | Thirteen C++ analysis programs in `build/offline/` |
| `bash tools/render.sh` | All 15 standalone paper figures in `build/figures/` |

The TeX sources preserve the coordinates and styling used in the paper. The Python plots read the numeric tables independently and use their own layout. Editing a CSV changes the Python plot. To typeset a changed curve, update its TeX coordinates as well. File verification checks the distributed snapshot, so keep local edits and new runs in a separate copy or outside the checked tree.

### Expected checks

* At 128 sessions, FlashGram delivers 91.0% to 97.7% of the HBM output throughput across the model and workload pairs.
* On Open-SWE with DeepSeek at 512 sessions, the output rate is 126.8% of HBM. Mean TTFT and TPOT are 38.9% and 121.3% of their respective HBM values.
* The SSD fit in microseconds is `69.94 + 0.5011 C + 61.72 ln(1 + C / 32.85)` for 8 to 4,096 commands.
* The two synthetic layout tests recover every logical row in the 160 B and 256 B fixtures.

## Repository map

| Directory | Contents |
|---|---|
| [src](src/) | vLLM worker, Engram plugin, hashing, compact index, cache, CUDA kernels, NVMe, host relay and cuFile transports, trace preparation and measurement |
| [experiments](experiments/) | Model geometry, dataset versions, SSD probes, layer timing sweeps and offline replay studies |
| [results](results/) | Formal measurements, per-rank timing samples and aggregated workload statistics |
| [figures](figures/) | Standalone figure sources including the four diagrams |
| [tests](tests/) | Small deterministic fixtures generated locally |
| [tools](tools/) | Build, verification, plotting and typesetting scripts |
| [tools/diagnostics](tools/diagnostics/) | Optional runtime, configuration, address, window and storage checks |

See [inputs](docs/inputs.md) for dataset links, model revisions and the preparation workflow. The released tables allow the reported comparisons to be checked without redistributing conversations, checkpoint bytes or machine-specific records. Exact service replay requires the corresponding local corpus snapshot, hardware integration and software stack. Consult [third-party notices](THIRD_PARTY.md) for upstream attributions.

## Citation and license

If you use this work in your research, please cite [FlashGram](CITATION.cff) and identify the commit used. The original implementation, software documentation, separately distributed figures and experimental results are available under the [Apache License 2.0](LICENSE). The [author manuscript](FlashGram.pdf) is provided for reading and citation. The Apache license does not cover the manuscript as a whole. See [third-party notices](THIRD_PARTY.md) for exceptions.
