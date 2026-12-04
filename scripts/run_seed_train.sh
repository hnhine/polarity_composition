#!/usr/bin/env bash
# Train DAS subspaces for each model/variable over seeds 0..2, at every second
# layer and at claim_final and answer_token. Outputs go to
# data/das/seed_sweep_<combo>[_r<rank>]/seed<seed>/; later experiments read these.
#
# Usage:
#   bash scripts/run_seed_train.sh                          # all 8 combos, seeds 0..2
#   bash scripts/run_seed_train.sh qwen_rho phi4_pi         # only listed combos
#   START_SEED=1 NUM_SEEDS=2 bash scripts/run_seed_train.sh # resume partial sweeps
#   QWEN_RANK=16 bash scripts/run_seed_train.sh qwen_pc qwen_pi  # rank-16 Qwen subspaces
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}"

NUM_SEEDS="${NUM_SEEDS:-3}"
START_SEED="${START_SEED:-0}"
DTYPE="${DTYPE:-bfloat16}"
QWEN_RANK="${QWEN_RANK:-64}" # Qwen subspace rank; output dirs get an _r<rank> suffix unless rank is 16
QWEN_LAYERS=(0 2 4 6 8 10 12 14 16 18 20 22 24 26 28 30 32 34)
PHI4_LAYERS=(0 2 4 6 8 10 12 14 16 18 20 22 24 26 28 30)
if ! [[ "$QWEN_RANK" =~ ^[1-9][0-9]*$ ]]; then
  echo "QWEN_RANK must be a positive integer" >&2
  exit 2
fi
# STEPS: override the default of one epoch (--epochs 1).
# EVAL_INTERVAL: 0 (default) disables mid-training validation; e.g. 100 logs IIA every 100 steps.
STEPS="${STEPS:-}"
EVAL_INTERVAL="${EVAL_INTERVAL:-0}"
if [ -n "$STEPS" ]; then DURATION=(--steps "$STEPS"); else DURATION=(--epochs 1); fi

# name variable model rank batch eval_batch.
# run_relay_map reads the control mix from configs/das_controls.json.
TRN=(
  "qwen_rho rho Qwen/Qwen3-8B                 $QWEN_RANK 32 64"
  "qwen_pc  pc  Qwen/Qwen3-8B                 $QWEN_RANK 32 64"
  "qwen_m   m   Qwen/Qwen3-8B                 $QWEN_RANK 32 64"
  "qwen_pi  pi  Qwen/Qwen3-8B                 $QWEN_RANK 20 60"
  "phi4_rho rho microsoft/Phi-4-mini-instruct 64 32 64"
  "phi4_pc  pc  microsoft/Phi-4-mini-instruct 64 32 64"
  "phi4_m   m   microsoft/Phi-4-mini-instruct 64 20 64"
  "phi4_pi  pi  microsoft/Phi-4-mini-instruct 64 20 60"
)

WANT=("$@")
want() { [ ${#WANT[@]} -eq 0 ] && return 0; for w in "${WANT[@]}"; do [ "$w" = "$1" ] && return 0; done; return 1; }

for row in "${TRN[@]}"; do
  set -- $row; NAME=$1; VAR=$2; MODEL=$3; RANK=$4; B=$5; EB=$6
  want "$NAME" || continue
  RANK_SUFFIX=""
  if [[ "$NAME" == qwen_* ]] && [ "$RANK" != "16" ]; then
    RANK_SUFFIX="_r${RANK}"
  fi
  if [[ "$NAME" == qwen_* ]]; then
    RUN_LAYERS=("${QWEN_LAYERS[@]}")
  else
    RUN_LAYERS=("${PHI4_LAYERS[@]}")
  fi
  OUTPUT_ROOT="data/das/seed_sweep_${NAME}${RANK_SUFFIX}"
  for S in $(seq "$START_SEED" $((START_SEED + NUM_SEEDS - 1))); do
    echo "=== train $NAME seed $S rank$RANK ==="
    python -m interference_suite.das.run_relay_map \
      --samples data/das/$VAR/pairs.csv \
      --model-name $MODEL \
      --target-var $VAR \
      --layers "${RUN_LAYERS[@]}" --sites claim_final answer_token \
      --rank $RANK "${DURATION[@]}" \
      --batch-size $B --eval-batch-size $EB \
      --learning-rate 0.002 --eval-interval "$EVAL_INTERVAL" \
      --seed $S \
      --torch-dtype "$DTYPE" \
      --output-dir "$OUTPUT_ROOT/seed$S" --resume
  done
done
echo "DONE. Sweeps under data/das/seed_sweep_<combo>[_r<rank>]/seed*/L{layer}_{site}/"
