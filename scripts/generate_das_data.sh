#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for target in pc pi rho m; do
  python code/run_interference_suite.py das-generate \
    --n-base-events 1000 --seed 0 --target "$target" \
    --output-dir "data/das/$target"
done
