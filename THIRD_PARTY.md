# Third-party material

* [vLLM](https://github.com/vllm-project/vllm) is used at revision `c16520179720fa8b49a6c0af2333fee21c33bafc`. The [patches](src/patches/) adapt attention and capability dispatch. [local23.py](src/local23.py) adapts upstream hashing and embedding kernels for tensor-parallel execution. The [Apache License 2.0](src/patches/LICENSE.vllm) and upstream notices apply to those sources.
* [ssd-gpu-dma](https://github.com/enfiskutensykkel/ssd-gpu-dma) provides the pinned libnvm ABI headers. See the [revision](src/third_party/libnvm/UPSTREAM.json) and [BSD license](src/third_party/libnvm/LICENSE). Obtain compatible drivers and runtime components separately.
* Model configuration values originate from the repositories in the [input guide](docs/inputs.md). Model checkpoints, tokenizer files, corpus records, NVIDIA libraries and third-party runtimes are distributed by their respective providers. Check the terms for each input before use or redistribution.

The [Apache License 2.0](LICENSE) covers the original FlashGram code, software documentation, separately distributed figures and experimental results. The [paper](FlashGram.pdf) as a whole is excluded from this grant. Third-party materials retain their respective licenses and notices. This distribution grants no rights to the external models or corpora.
