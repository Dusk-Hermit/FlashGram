#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
unset PYTHONPATH
python3 tools/verify_clean.py
python3 tools/verify_results.py
python3 tests/test_layout.py
python3 tests/test_workload.py
gcc -std=gnu11 -fsyntax-only src/native/uring_reader.c
c++ -std=c++17 -fsyntax-only src/count.cpp
gcc -Isrc/native -std=gnu11 -pthread -fsyntax-only experiments/ssd/random_read_uring.c
python3 tests/test_diagnostics.py
gcc -std=gnu11 -pthread -fsyntax-only tools/diagnostics/random_read.c
