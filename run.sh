#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python code/run_interference_suite.py score \
  --samples data/dev/behavioral.csv \
  --model-name "${MODEL_NAME:-Qwen/Qwen3-8B}" \
  --torch-dtype bfloat16 \
  --output-dir outputs/dev "$@"
