# Recreate experiment data

Run these commands from the repository root with the local package on the Python path.

```bash
export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}"
```

[dev/](dev) contains a few examples of the behavioral format and each atomic DAS dataset. The generators write the full inputs locally.

## Behavioral

Generate the three sets for the two main models. Seed 0 is also the shared seven-model screening set.

```bash
for seed in 0 1 2; do
  python -m interference_suite.behavioral.prepare_screening \
    --n-base-events 1000 --seed "$seed" \
    --output-dir "data/section4_screening/protocol_seed$seed"

  for model in qwen phi4; do
    PROTOCOL_DIR="data/section4_screening/protocol_seed$seed" \
    OUTPUT_ROOT="data/section4_screening/results/seed$seed" \
      bash scripts/run_section4_screening.sh "$model"
  done
done
```

Each set has 4,000 polarity-comparison, 20,000 matching-gate and 18,000 assumption-selection prompts. The generated manifest records the checksum. For Appendix C run seed 0 for `qwen phi4 gemma3 gemma2 olmo3 granite llama31` with the same seed 0 protocol. Some Hugging Face model repositories require account access.

## Atomic DAS

Each command generates pairs from 1,000 SVO events with a 70/15/15 event split. Each variable is generated separately with its own lexical inventory.

```bash
bash scripts/generate_das_data.sh
bash scripts/run_seed_train.sh
```

The generator writes `data/das/<variable>/pairs.csv`. Expected nominal counts before filtering:

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| `pc` | 42,000 | 9,000 | 9,000 |
| `pi` | 58,800 | 12,600 | 12,600 |
| `rho` | 50,400 | 10,800 | 10,800 |
| `m` | 109,200 | 7,200 | 7,200 |

The DAS runner defaults to excluding pairs flagged `mismatch_exclusion_relaxed`. The dataset seed sets the event split. The `--seed` passed to the training runner controls subspace training.

Relative-polarity confirmatory IIA is the minimum across `flip_pi`, `flip_pc`, and `hold_both`. For results across seeds, average each control first, then take the minimum. All three controls must be present.

The remaining Section 5 and Appendix E runs reuse these datasets. Pass `qwen` or `phi4` to each script.

```bash
bash scripts/run_peak_nex.sh qwen               # necessity at the Table 3 peak cells
bash scripts/run_pi_matched_assumption.sh qwen  # p_i at the assumption-final token (Figure 6)
bash scripts/run_rank_robustness.sh             # ranks 16-512 at layers 0, 10, 20, 30 (Figure 7)
```

`run_rank_robustness.sh` takes combo names such as `qwen_rho phi4_pi`; with no argument it runs all eight.

## Joint gate and matching context

Use the held-out events from `rho`.

```bash
python -m interference_suite.das.generate_joint_gate --n-base-events 150 --seed 1729 \
  --reference-samples data/das/rho/pairs.csv --reference-split test \
  --output data/das/joint_gate_test150/triples.csv --jsonl ""
```

The generator writes 10,800 triples. It includes open- and closed-gate relation sources. The strict gate-opening result in the paper uses the closed-gate relation source.

```bash
bash scripts/run_joint_gate.sh qwen
bash scripts/run_joint_gate.sh phi4
python -m interference_suite.das.run_rho_context_2x2 \
  --model-name Qwen/Qwen3-8B --site answer_token --torch-dtype bfloat16 \
  --rho-rotation data/das/seed_sweep_qwen_rho_r64/seed0/L24_answer_token \
  --output-dir outputs/rho-context/qwen/seed0/answer
```

For Qwen the joint patch uses each variable's own peak (claim-final L16 for matching and L18 for relation). For Phi-4 both peaks are at claim-final L12, so the two subspaces are patched together with a minimum-norm update. Run the 2x2 audit at L12/L16 for Phi-4 and L18/L24 for Qwen, at both positions and for seeds 0–2.

## Negation forms

Build the lexical evaluation sets from held-out events. Use the corresponding frozen rotations from the DAS runs.

```bash
python -m interference_suite.forms.run generate \
  --rho-samples data/das/rho/pairs.csv --pi-samples data/das/pi/pairs.csv \
  --pc-samples data/das/pc/pairs.csv --m-samples data/das/m/pairs.csv \
  --split test --n-events 150 --output-dir data/section61/generated

python -m interference_suite.forms.run behavioral \
  --samples data/section61/generated/e1_behavioral.csv \
  --model-name Qwen/Qwen3-8B --torch-dtype bfloat16 \
  --output-dir outputs/section61/qwen/behavioral

python -m interference_suite.forms.run das \
  --samples data/section61/generated/e2_rho_within.csv \
            data/section61/generated/e3_rho_cross.csv \
  --rotation-dir data/das/seed_sweep_qwen_rho_r64/seed0/L18_claim_final \
  --model-name Qwen/Qwen3-8B --torch-dtype bfloat16 \
  --output-dir outputs/section61/qwen/seed0/rho_claim
```

There are 150 held-out events and 600 behavioral prompts per form in E1. Repeat evaluation for each model, seed and reported layer/site. Use E4 for the raw polarities and E5 for matching, with the corresponding variable's rotation. E6 creates mixed-form pairs. E7 evaluates double negation and takes a separate behavioral gate summary via `--require-gate-summary`. Pass the behavioral and DAS summary JSONs to `python -m interference_suite.forms.run summarize --behavioral-summaries ... --das-summaries ... --output-dir ...`.

## MNLI

Obtain MultiNLI 1.0 from the [MultiNLI project](https://cims.nyu.edu/~sbowman/multinli/) and put the extracted `multinli_1.0/` directory in `data/section62/upstream/`. Use the train, matched development and mismatched development files. The negation benchmark is pinned to commit `e7848fb621c32ec43511a5bfc406fc9208baf4f8`.

```bash
mkdir -p data/section62/upstream
git clone https://github.com/mosharafhossain/negation-and-nli.git \
  data/section62/upstream/negation-and-nli
git -C data/section62/upstream/negation-and-nli checkout e7848fb621c32ec43511a5bfc406fc9208baf4f8

upstream=data/section62/upstream
python -m interference_suite.mnli.run prepare \
  --mnli-negation "$upstream/negation-and-nli/data/new_benchmarks/clean_data/MNLI.txt" \
  --mnli-source "train=$upstream/multinli_1.0/multinli_1.0_train.txt" \
  --mnli-source "dev_matched=$upstream/multinli_1.0/multinli_1.0_dev_matched.txt" \
  --mnli-source "dev_mismatched=$upstream/multinli_1.0/multinli_1.0_dev_mismatched.txt" \
  --allow-normalized-fallback \
  --source-join-overrides configs/section62/source_join_overrides.json \
  --output-dir data/section62/generated

python -m interference_suite.mnli.run behavioral \
  --r0-manifest data/section62/generated/manifest.json \
  --square-samples data/section62/generated/mnli_square_valid.csv \
  --all-u-samples data/section62/generated/mnli_all_u.csv \
  --model-name Qwen/Qwen3-8B --torch-dtype bfloat16 \
  --output-dir data/section62/qwen/behavioral
```

Preparation resolves all 500 original pairs and applies 17 explicit join overrides. The expected output is 155 polarity squares (620 examples) and 101 all-U squares (404 examples). Input hashes and the counts are recorded in `manifest.json`.

For causal evaluation, use the behavioral summary with `python -m interference_suite.mnli.run_ablation` on the full-square population. Use the `m` rotation and the `rho` rotation at the **matching** layer for the matching transfer run. Then use `--opposite-rho-only` with the **relative-polarity peak** and `--existing-run-dir` pointing to the matching run. Use `python -m interference_suite.mnli.run_m_gate_transfer` for gate transfer against the same behavioral summary. Run both sites and seeds 0–2. For Table 12(c), use the learned and random zeroing rows written by `python -m interference_suite.mnli.run_ablation` at claim-final. Compute the relative change in the mean of `rho_i * (logit(T) - logit(F))` on T/F examples. Use the claim-final relation peak for the relative-polarity zeroing comparison.

For example, the Qwen answer-token matching and opposite-relation runs for seed 0 are:

```bash
behavioral=data/section62/qwen/behavioral/behavioral_summary.json
matching=outputs/section62/qwen/seed0/answer
rho=data/das/seed_sweep_qwen_rho_r64/seed0
m=data/das/seed_sweep_qwen_m_r64/seed0

python -m interference_suite.mnli.run_ablation \
  --behavioral-summary "$behavioral" --sites answer_token \
  --m-rotation-dir "$m/L22_answer_token" --rho-rotation-dir "$rho/L22_answer_token" \
  --rotation-rank 64 --rotation-layer 22 --rotation-seed 0 \
  --analysis-population full-square --torch-dtype bfloat16 --output-dir "$matching"

python -m interference_suite.mnli.run_ablation --opposite-rho-only \
  --behavioral-summary "$behavioral" --sites answer_token --existing-run-dir "$matching" \
  --rho-rotation-dir "$rho/L24_answer_token" --rotation-rank 64 --rotation-layer 24 \
  --rotation-seed 0 --analysis-population full-square --torch-dtype bfloat16 \
  --output-dir "${matching}_opposite_rho"

python -m interference_suite.mnli.run_m_gate_transfer \
  --behavioral-summary "$behavioral" --existing-run-dir "$matching" --sites answer_token \
  --m-rotation-dir "$m/L22_answer_token" --rho-rotation-dir "$rho/L22_answer_token" \
  --rotation-rank 64 --rotation-layer 22 --rotation-seed 0 --torch-dtype bfloat16 \
  --output-dir "${matching}_gate_transfer"
```
