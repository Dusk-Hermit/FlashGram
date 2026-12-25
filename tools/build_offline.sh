#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dest="$PWD/build/offline"
mkdir -p "$dest"
cd experiments
for source in covisit/*.cpp cache/*.cpp layout/*.cpp budget/*.cpp; do
  base=.
  if [[ "$source" = budget/* ]]; then base=budget; fi
  out="$dest/$(dirname "$source")"
  mkdir -p "$out"
  echo "Compiling $source"
  c++ -O2 -std=c++17 -fopenmp -I"$base" -I"$base/order" "$source" -o "$dest/$source.bin"
done
