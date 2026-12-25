#!/usr/bin/env bash
# CPU only. Use a Python environment with the dependencies in requirements.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
bash tools/verify.sh
mkdir -p build
python3 results/check_results.py > build/table-and-ratios.txt
python3 tools/plot.py
bash tools/build_offline.sh
if command -v pdflatex >/dev/null; then
    bash tools/render.sh
else
    echo 'Install pdfLaTeX to typeset the paper figures. CSV plots are in build/plots.'
fi
