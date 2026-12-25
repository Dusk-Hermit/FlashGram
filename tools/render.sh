#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build/figures
for file in figures/fig??.tex; do
  echo "Typesetting $file"
  pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode -output-directory=build/figures "$file" > "build/figures/$(basename "$file").stdout"
done
