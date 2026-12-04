#!/usr/bin/env bash
# Appendix E.1 (Figure 6): train p_i DAS rotations at the final token of the
# matching assumption, at every second layer, rank 64, seeds 0..2.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_pi_matched_assumption.sh qwen
#   CUDA_VISIBLE_DEVICES=1 bash scripts/run_pi_matched_assumption.sh phi4
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

START_SEED="${START_SEED:-0}"
NUM_SEEDS="${NUM_SEEDS:-3}"
DTYPE="${DTYPE:-bfloat16}"
EVAL_INTERVAL="${EVAL_INTERVAL:-0}"

case "${1:-}" in
  qwen)
    MODEL="Qwen/Qwen3-8B"
    LAYERS=(0 2 4 6 8 10 12 14 16 18 20 22 24 26 28 30 32 34)
    ;;
  phi4)
    MODEL="microsoft/Phi-4-mini-instruct"
    LAYERS=(0 2 4 6 8 10 12 14 16 18 20 22 24 26 28 30)
    ;;
  *)
    echo "Usage: bash scripts/run_pi_matched_assumption.sh qwen|phi4" >&2
    exit 2
    ;;
esac
OUTPUT_ROOT="${OUTPUT_ROOT:-data/das/seed_sweep_$1_pi_r64_matched_assumption_final}"

for seed in $(seq "$START_SEED" $((START_SEED + NUM_SEEDS - 1))); do
  echo
  echo "=== $1 p_i matched_assumption_final seed $seed ==="
  python -m interference_suite.das.run_relay_map \
    --samples data/das/pi/pairs.csv \
    --model-name "$MODEL" \
    --target-var pi \
    --layers "${LAYERS[@]}" \
    --sites matched_assumption_final \
    --rank 64 \
    --epochs 1 \
    --batch-size 20 \
    --eval-batch-size 60 \
    --learning-rate 0.002 \
    --eval-interval "$EVAL_INTERVAL" \
    --seed "$seed" \
    --torch-dtype "$DTYPE" \
    --device-map none \
    --device cuda \
    --resume \
    --output-dir "$OUTPUT_ROOT/seed$seed"
done

echo
echo "DONE. Results under $OUTPUT_ROOT/seed*/L{layer}_matched_assumption_final/"
