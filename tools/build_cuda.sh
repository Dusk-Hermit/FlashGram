#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../src"
export PYTHONDONTWRITEBYTECODE=1
: "${CUDA_HOME:?Set CUDA_HOME to your CUDA 13.3 toolkit with the cuFile development kit}"
python3 tools/build_native.py --nvcc "$CUDA_HOME/bin/nvcc"
python3 tools/build_io.py --nvcc "$CUDA_HOME/bin/nvcc" --native --gds
