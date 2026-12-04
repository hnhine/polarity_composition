#!/usr/bin/env bash
# Joint (m, rho) patch of Section 5.3 for the three trained rotation seeds.
#   qwen: each variable at its own peak (two_peak composition):
#         claim_final m=L16, rho=L18; answer_token m=L22, rho=L24
#   phi4: both variables at the shared peak (common composition):
#         claim_final L12; answer_token L16
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_joint_gate.sh qwen
#   CUDA_VISIBLE_DEVICES=1 bash scripts/run_joint_gate.sh phi4
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

SAMPLES="${SAMPLES:-data/das/joint_gate_test150/triples.csv}"
START_SEED="${START_SEED:-0}"
NUM_SEEDS="${NUM_SEEDS:-3}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-32}"
DTYPE="${DTYPE:-bfloat16}"

# site m_layer rho_layer
case "${1:-}" in
  qwen)
    MODEL="Qwen/Qwen3-8B"
    M_ROTATIONS="data/das/seed_sweep_qwen_m_r64"
    RHO_ROTATIONS="data/das/seed_sweep_qwen_rho_r64"
    MODE="two_peak"
    CELLS=("claim_final 16 18" "answer_token 22 24")
    ;;
  phi4)
    MODEL="microsoft/Phi-4-mini-instruct"
    M_ROTATIONS="data/das/seed_sweep_phi4_m"
    RHO_ROTATIONS="data/das/seed_sweep_phi4_rho"
    MODE="common"
    CELLS=("claim_final 12 12" "answer_token 16 16")
    ;;
  *)
    echo "Usage: bash scripts/run_joint_gate.sh qwen|phi4" >&2
    exit 2
    ;;
esac
OUTPUT_ROOT="${OUTPUT_ROOT:-data/das/joint_gate_test150_$1}"

require_file() {
  if [[ ! -s "$1" ]]; then
    echo "ERROR: required file is missing or empty: $1" >&2
    exit 2
  fi
}

require_file "$SAMPLES"
for seed in $(seq "$START_SEED" $((START_SEED + NUM_SEEDS - 1))); do
  for cell in "${CELLS[@]}"; do
    read -r site m_layer rho_layer <<< "$cell"
    m_rotation="$M_ROTATIONS/seed${seed}/L$(printf '%02d' "$m_layer")_${site}"
    rho_rotation="$RHO_ROTATIONS/seed${seed}/L$(printf '%02d' "$rho_layer")_${site}"
    output_dir="$OUTPUT_ROOT/seed${seed}/${site}"
    for rotation in "$m_rotation" "$rho_rotation"; do
      require_file "$rotation/rotation_weight.npy"
      require_file "$rotation/rotation_weight_metadata.json"
    done
    if [[ -s "$output_dir/joint_gate_scored.csv" &&
          -s "$output_dir/joint_gate_summary.csv" &&
          -s "$output_dir/run_metadata.json" ]]; then
      echo "=== skip completed joint gate: seed$seed $site ==="
      continue
    fi

    echo
    echo "=== $1 joint gate seed$seed $site: m=L$m_layer rho=L$rho_layer ==="
    python -m interference_suite.das.run_joint_gate \
      --samples "$SAMPLES" \
      --model-name "$MODEL" \
      --m-rotation "$m_rotation" \
      --rho-rotation "$rho_rotation" \
      --composition-mode "$MODE" \
      --site "$site" \
      --eval-batch-size "$EVAL_BATCH_SIZE" \
      --random-seeds 0 1 2 \
      --bootstrap-samples 1000 \
      --checkpoint-every 5 \
      --seed "$seed" \
      --device-map none \
      --device cuda \
      --torch-dtype "$DTYPE" \
      --output-dir "$output_dir"
  done
done

echo
echo "DONE. Joint-gate results under $OUTPUT_ROOT/seed*/<site>/"
