# Repeating the hardware experiments

Start with the [CPU checks](../README.md) and the [input preparation guide](inputs.md). The CUDA and service paths need a dedicated research server. The public tree separates the experiment from local driver provisioning, hardware identities, controller authorizations and private trace files. The packaged entry points were tested offline. A new installation needs its own GPU and storage checks.

## Reference environment

* Eight NVIDIA A100-SXM4-80GB GPUs on one host, one TP8 replica, one shared 7.68 TB DAPUSTOR DPRD3108T0T507T6000 NVMe SSD with 512 B logical sectors.
* Python 3.11, vLLM 0.35.0rc2 from [the pinned revision](https://github.com/vllm-project/vllm/tree/c16520179720fa8b49a6c0af2333fee21c33bafc), PyTorch 2.14.0+cu130, CUDA 13.3, cuFile 1.18.0. Use the serving environment's matching Transformers, Triton, aiohttp, FastAPI and Prometheus client dependencies. The root requirements file covers CPU analysis only.
* In a dedicated vLLM environment, `src/patches/apply_backend.py` checks source hashes and patches the installed modules. It changes files in that environment. `src/runtime_guard.py` verifies the imported worker, framework, PyTorch and patched file hashes and records provenance locally. Use `tools/build_cuda.sh` with `CUDA_HOME` set to the toolkit root to build the native libraries under `src/build/`. Add the absolute `src` directory to the worker Python path.
* Set `CUDA_DEVICE_ORDER` to `PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES` to `0,1,2,3,4,5,6,7` and OMP, MKL and OpenBLAS thread counts to one. Use offline model loading. The server uses 8,192 batched tokens, at most 512 sequences, prefix caching, piecewise CUDA graphs, seed 17 and no speculative decoding. Its development RPC endpoint must stay on loopback on a trusted machine.

## Storage integration

Use an isolated, disposable controller with exclusive ownership. The device owner can reset a controller and disrupt other users. Do not use a boot, mounted, production or shared device. No controller authorization, device binding procedure or raw-media writer is distributed. The included image writer accepts regular files. A site administrator must provision the read-only images, mappings, permitted extents and driver lifecycle before a device run. Never infer permission to reset a device from a dataset or experiment ID.

* **GPU-initiated reads.** `src/engram_ssd/native_owner.py` and `native_nvme.py` implement the owner protocol and authorization checks. Supply a site-specific, verified owner descriptor through `ENGRAM_ATTACH_OWNER` and set `ENGRAM_TOPOLOGY_LIBRARY` to the built `libengram_native_nvme.so`. Set `ENGRAM_ATTACH_NATIVE_SMS=2`. Each GPU uses two queues at depth 128, 1,024 queue entries, a batch of eight and two SMs in a Green Context. Check normal device recovery between deployments.
* **Host relay.** Each TP worker computes its local row IDs. The host submits 2 KiB reads via io_uring, with waves of 32 and four pipeline slots. The GPU extracts rows from the staging buffers.
* **GDS.** Use the CUDA 13.3 toolkit with the pinned cuFile provider. Supply `FLASHGRAM_GPU_BDFS` as the ordered comma-separated list of local GPU PCI addresses. Leave `CUFILE_VISIBLE_DEVICES` unset in the launcher. Each worker sets its own device mask. The [cuFile configuration](../src/cufile.strict.json) disables compatibility mode and dynamic routing, with a maximum of 32 I/O threads. Direct requests cover aligned 4 KiB ranges. The source manifest must identify the approved read-only range with `source_kind` equal to `chapter6-readonly`. The range and its padding must fit the namespace.
* **HBM.** Load the matching original-order reference table into each rank's shard. Retain the reference image for independent checks of all transports.

## Experiment selection

`src/plan.py` accepts IDs from [matrix.csv](../results/matrix.csv). With just the IDs it prints the plan and never starts a service. For example, `A004` is Qwen3-4B with HBM, Open-SWE and 128 concurrent sessions. Group only IDs with the same leading letter, model and deployment. Use fresh job directories outside the repository. All input paths in a local JSON spec should be absolute.

| Spec entry | Meaning |
|---|---|
| `input_dir` | Prepared family directory from `inputs.prepare` |
| `reference` | Path to the plain-layout manifest with original-order weights and sampled logical rows |
| `params` | Dictionary of weight records from `image23.describe_weights`, keyed by one-based block strings |
| `checkpoint` | Local native checkpoint directory. Injected models use the included configurations |
| `media` | SSD paths only. Path to the deployment-specific manifest with `source` and `blocks` objects following `media.file_plan`. Its physical device mapping is supplied locally. The fixed hot-row count must match the optimization setting |
| `checks` | Formal runs only. Path to the eight matching per-rank signatures from a successful deployment check |

Stage a short check with `src/plan.py` using the desired IDs, `--assets` followed by the spec file, `--job` followed by a fresh directory and `--verify`. Invoke `src/load_service_case.py` with that directory in the prepared environment. Confirm clean shutdown, byte matches, traffic counters and device recovery. Compare the signatures for the same model across transports. Keep the resulting signatures local. Repeat this step for all planned service configurations before timing.

For measurement, include `checks` in the spec, stage the IDs in another fresh job directory without `--verify` and use the same service entry point. Stage jobs immediately before execution since the plan contains a deadline. A timing job checks the signatures before and after each point. `measure.py` records completed requests and output timing for service windows. The fixed-shape path uses an aligned scheduler, one warmup and ten measured repetitions with CUDA events. Use the relative stages and aggregation rules in [results.md](results.md). Keep generated service records private since they include local paths and request identifiers.

## Other experiments

The `experiments/ssd` and `experiments/dispatch` directories contain the I/O workloads. Use `src/native` as an additional include directory. The dispatch study uses the host and cuFile builds of `bench.cu` and derives issue times from Linux block-layer tracing. Local tracing and device management are external. The `prefill-*` and `decode-*` directories contain Layer 0 timing sweeps. `chunks` contains the chunking workload and timing worker. The `covisit`, `cache`, `layout` and `budget` directories contain offline analysis kernels. These workloads depend on the corresponding local assets or platform harness. Their processed measurements are available directly for plotting.
