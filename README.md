# Polarity Composition Hypothesis

**LLMs Process Negation in NLI Using Event Matching and Relative Polarity**

Nhi Hoai Doan, Tatsuya Hiraoka, Munachiso Samuel Nwadike, and Kentaro Inui

<img src="assets/fig1_pch.svg" alt="Polarity Composition Hypothesis and DAS-aligned subspaces" width="100%">

We study how language models use event matching and relative polarity to process negation in natural language inference. We test the hypothesis behaviorally and use distributed alignment search (DAS) to identify causally effective subspaces in Qwen3-8B and Phi-4 Mini Instruct.

## Setup

Requires Python 3.12. The pinned PyTorch build targets CUDA 12.8.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pytest  # CPU-only checks of data generation, interventions and metrics
```

Model runs use CUDA and bfloat16. Hugging Face caches the weights on first use. Pass `--cache-dir /path/to/hub --local-files-only` to use an existing cache offline.

## Quick start

```bash
bash run.sh
```

This scores the small behavioral sample with Qwen3-8B and writes the logits and summary to `outputs/dev/`. Set `MODEL_NAME=microsoft/Phi-4-mini-instruct` to run Phi-4 Mini.

## Experiments

For the Python commands below, run `export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}"` from the repository root.

| Experiment | Entry point |
| --- | --- |
| Behavioral (§4, App. C) | `scripts/run_section4_screening.sh` |
| DAS data and layer-wise identification (§5) | `scripts/generate_das_data.sh`, `scripts/run_seed_train.sh` |
| Necessity at peak cells (§5.2) | `scripts/run_peak_nex.sh` |
| Joint gate (§5.3) | `scripts/run_joint_gate.sh` |
| Matching-state transfer (§5.4) | `python -m interference_suite.das.run_rho_context_2x2` |
| Assumption-final p_i (App. E.1) | `scripts/run_pi_matched_assumption.sh` |
| Rank robustness (App. E.3) | `scripts/run_rank_robustness.sh` |
| Negation forms (§6.1) | `python -m interference_suite.forms.run` |
| MNLI (§6.2) | `python -m interference_suite.mnli.run`, `python -m interference_suite.mnli.run_ablation` |

See [experiment recipes](data/README.md) for data generation and full runs. [data/dev/](data/dev) contains a few examples. Full datasets and run outputs are generated locally.

## Project structure

```text
code/interference_suite/
  common/      Prompt templates, model scoring and file helpers
  behavioral/  Behavioral data and metrics (§4)
  das/         DAS data, training, necessity and joint interventions (§5)
  forms/       Negation-form robustness (§6.1)
  mnli/        MNLI transfer (§6.2)
  run.py       CLI for behavioral scoring and DAS data generation
scripts/     Experiment shell scripts
configs/     DAS control mixtures and MNLI join overrides
data/dev/    Small behavioral and DAS examples
tests/       Unit tests, one folder per code subpackage
run.sh       Quick-start run
```

## License

The code is released under the [Apache License 2.0](LICENSE). MultiNLI and the negation benchmark used in §6.2 are downloaded separately and remain under their own licenses.
