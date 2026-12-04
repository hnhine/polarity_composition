#!/usr/bin/env bash
# Necessity (NEx) at the Table 3 peak cells for all four variables and the
# three trained rotation seeds. No DAS rotation is trained by this script.
#
# The evaluator seed is fixed at 0 for every rotation seed, so variation
# across seeds 0-2 measures rotation variation rather than donor/random-control
# resampling variation.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_peak_nex.sh qwen
#   CUDA_VISIBLE_DEVICES=1 bash scripts/run_peak_nex.sh phi4
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

DTYPE="${DTYPE:-bfloat16}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
ABLATION_SEED="${ABLATION_SEED:-0}"

# variable layer site
case "${1:-}" in
  qwen)
    MODEL="Qwen/Qwen3-8B"
    ROTATIONS="seed_sweep_qwen_%s_r64"
    SPECS=(
      "pc 14 claim_final" "pc 22 answer_token"
      "pi 16 claim_final" "pi 22 answer_token"
      "rho 18 claim_final" "rho 24 answer_token"
      "m 16 claim_final" "m 22 answer_token"
    )
    ;;
  phi4)
    MODEL="microsoft/Phi-4-mini-instruct"
    ROTATIONS="seed_sweep_phi4_%s"
    SPECS=(
      "pc 10 claim_final" "pc 16 answer_token"
      "pi 10 claim_final" "pi 16 answer_token"
      "rho 12 claim_final" "rho 16 answer_token"
      "m 12 claim_final" "m 16 answer_token"
    )
    ;;
  *)
    echo "Usage: bash scripts/run_peak_nex.sh qwen|phi4" >&2
    exit 2
    ;;
esac
MODEL_KEY=$1

for spec in "${SPECS[@]}"; do
  read -r var layer site <<< "$spec"
  cell="L$(printf '%02d' "$layer")_${site}"
  for rotation_seed in 0 1 2; do
    rotation_dir="data/das/$(printf "$ROTATIONS" "$var")/seed${rotation_seed}/${cell}"
    output_dir="data/das/ablation_${MODEL_KEY}_seed${rotation_seed}_peak/${var}/${cell}"

    if [[ -s "$output_dir/ablation_summary.json" && -s "$output_dir/ablation_scored.csv" ]]; then
      echo "=== skip completed NEx: $output_dir ==="
      continue
    fi
    if [[ ! -s "$rotation_dir/rotation_weight.npy" || ! -s "$rotation_dir/summary_metrics.json" ]]; then
      echo "ERROR: incomplete rotation cell: $rotation_dir" >&2
      exit 2
    fi

    echo
    echo "=== $MODEL_KEY NEx var=$var seed=$rotation_seed $cell ==="
    python -m interference_suite.das.run_ablation \
      --samples "data/das/${var}/pairs.csv" \
      --rotation-dir "$rotation_dir" \
      --model-name "$MODEL" \
      --target-var "$var" \
      --split test \
      --eval-batch-size "$EVAL_BATCH_SIZE" \
      --seed "$ABLATION_SEED" \
      --device-map none \
      --device cuda \
      --torch-dtype "$DTYPE" \
      --output-dir "$output_dir"
  done
done

echo
echo "DONE. Results under data/das/ablation_${MODEL_KEY}_seed{0,1,2}_peak/<var>/L<layer>_<site>/"
