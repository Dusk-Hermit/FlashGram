# Preparing inputs

The published measurements are sufficient to reproduce the plots. Replaying a workload from scratch requires separate access to its sources under the applicable terms. Keep all downloaded content, generated token IDs, temporary work files and local paths outside this tree.

## Models

| Model | Input | Modules |
|---|---|---|
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) | `src/qwen4b.json` | Engram-40B geometry at Layers 1 and 14 |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) | `src/qwen30.json` and Qwen3 tokenizer | Same geometry and layer numbers |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json) | [FP8 tensor index](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/blob/7fb48d708ca6cd8eeed8f4db0433be18af96984f/model.safetensors.index.json) | Layer 1, FP8 rows and global scale |
| [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json) | Native FP8 tensors and UE8M0 block scales | Layers 1 and 14 |

Layers in the paper start at zero. The plugin numbers blocks from one, so the corresponding keys are `2` and `15`. The generic models share a hash mapping across injected modules. Each module has 115,837,464 BF16 rows of 160 bytes, with independent values. The two native models retain their own mappings. `experiments/geometry.json` records the head sizes, hash parameters, exposure counts and selected groups. For the generic models reuse the geometry of block 2 for block 15.

The experiment measures serving performance with recorded completions. The service uses vLLM's seeded dummy loader for the backbone and supplies embedding values separately. The injected tables use deterministic BF16 records. Native table bytes and scales come from the corresponding model. All four paths use matching logical table contents within each comparison.

## Corpora

The main service workloads are [Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces), [OpenResearcher](https://huggingface.co/datasets/OpenResearcher/OpenResearcher-Dataset) and [Toucan](https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M). The training pipeline also supports [Terminal-Bench ATIF traces](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard) and [τ²-bench](https://huggingface.co/datasets/AgentSuite/tau2-bench-trajectories). The repository identifiers and available revision pins are in [sources.json](../experiments/sources.json).

The offline workload studies use different source sets. Figure 6 includes Open-SWE, Toucan, [Agent-Trove](https://huggingface.co/datasets/open-thoughts/AgentTrove), [SWE-rebench OpenHands](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories), [TerminalBench-Trajectories](https://huggingface.co/datasets/yoonholee/terminalbench-trajectories) and [Nemotron-Agentic-v1](https://huggingface.co/datasets/nvidia/Nemotron-Agentic-v1). In Figure 14 the `cohort` field identifies held-out and cross-source data. Follow the source names in each results file when comparing studies.

### Service inputs

1. Acquire a stable, ordered list of source files. `src/cohorts.py` accepts a family, source, local tokenizer directory, new archive root and input files, in that order. Use `generic`, `qwen` or `deepseek` and `open-swe`, `openresearcher` or `toucan`. Use JSON Lines or Parquet with PyArrow. Prepare ATIF records with task identity and trajectory fields. The normalizer in `src/agent_corpus_adapter.py` checks roles, tools and group identity. The renderer uses local tokenizer files and the target chat template. Keep input order unchanged across all deployments.
2. `src/prepare.py` hashes the source and group together to split by group into 70% training, 10% validation and 20% test buckets. `src/cohorts.py` writes private session files and `family/source/cohorts.json` with an ID, group, file path and digest per entry. Keep the archive at its original path. The recorded trace contains the initial prompt and a list of turns. Each turn specifies appended tokens or a replacement prompt, forced output IDs and a wait. The client simulates 50 ms for tool calls and zero user delay.
3. From the `src` module directory call `inputs.prepare(root, family, {"archive": archive}, report)` with local Path objects and an empty dictionary for the report. It selects held-out test sessions and unused validation groups, excluding groups used for setup. The length check retains complete turns up to 32,768 tokens for generic models and 262,144 for native models, including recorded replies. The function returns the input directory containing the replay lists. Fixed-shape timing uses the Open-SWE token bank of 128 × 36,864 little-endian uint32 values.
4. The original per-session selection and source order are private. A new selection can change the trace mix and therefore the observed performance. Record input file revisions, ordering, accepted counts and the resulting fingerprints when repeating the comparison.

### Layout and logical row checks

Use training data for frequency estimation. Encode each training prompt as its uint32 length followed by its uint32 token IDs, little endian. Apply the model's token map before producing the DeepSeek training stream. `src/trainer.py` and `src/count.cpp` produce hot-row counts. Use `src/train23.py` with `src/rank.cpp` for the final selection across n-gram orders. Skip groups whose rows are already assigned. The target is floor(total rows / 160) groups of eight, or about 5% of the rows.

`src/layout.py` builds the compact index and resolves logical addresses. The index archive stores the encoded arrays and `hot` in descending frequency order. `src/image23.py` reads the local model assets via `describe_weights`. Pass a namespace with `ASSETS` pointing to the model root's parent and `NAMES` mapping family to directory name under `models`. The remaining arguments are the family, block key string and geometry entry.

`tests/test_layout.py` demonstrates the complete CPU sequence with generated rows, two disjoint regular-file extents, a compact index and exhaustive readback. Replace the generated byte chunks with `write23.weights` for full-size table images. `media.file_plan` builds read-only metadata and samples. Use 100,000 hot IDs per module in the reference and cache-enabled plans and zero for the cache-disabled SSD plans. Preserve the additional cold samples in each plan. Keep the original-order reference separate from the SSD input. The service checks each sampled row against its original-order bytes before collecting timings. Production device preparation is a site operation described in the [hardware guide](hardware.md).
