"""Command line entry point for behavioral scoring and DAS data generation."""

from __future__ import annotations

import argparse
from pathlib import Path

from interference_suite.behavioral.metrics import load_results, write_summary_outputs
from interference_suite.common.io_utils import read_rows_csv, write_rows_csv
from interference_suite.common.model import DEFAULT_CACHE_DIR, evaluate_rows
from interference_suite.das.data import DAS_TARGETS, generate_das_pairs


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "score":
        print(f"Using Hugging Face cache directory: {args.cache_dir}")
        if args.local_files_only:
            print("local_files_only=True: missing model files will fail instead of downloading.")
        rows = evaluate_rows(
            read_rows_csv(args.samples),
            model_name=args.model_name,
            batch_size=args.batch_size,
            device=args.device,
            device_map=args.device_map,
            torch_dtype=args.torch_dtype,
            label_token_style=args.label_token_style,
            trust_remote_code=args.trust_remote_code,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
        output_dir = Path(args.output_dir)
        csv_path = write_rows_csv(rows, output_dir / args.csv_name)
        write_summary_outputs(load_results(csv_path), output_dir / "summary")
        print(f"Wrote {len(rows)} scored samples to {csv_path}")
        print(f"Wrote summary to {output_dir / 'summary' / 'summary_metrics.json'}")
        return 0

    rows = generate_das_pairs(
        n_base_events=args.n_base_events,
        seed=args.seed,
        target=args.target,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
    )
    csv_path = write_rows_csv(rows, Path(args.output_dir) / args.csv_name)
    print(f"Wrote {len(rows)} DAS pairs to {csv_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score behavioral prompts or generate DAS pairs.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    score = subparsers.add_parser("score", help="Score a prompt CSV with a causal LM and summarize Section 4 metrics.")
    score.add_argument("--samples", required=True, help="Prompt CSV, e.g. from behavioral.prepare_screening.")
    score.add_argument("--output-dir", required=True)
    score.add_argument("--csv-name", default="scored.csv")
    add_model_args(score)

    das_generate = subparsers.add_parser("das-generate", help="Generate base/source DAS pairs for one variable: pc, pi, m or rho.")
    add_das_generation_args(das_generate)
    return parser


def add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-name", required=True, help="Hugging Face model id or local model path.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None, help="Explicit device when --device-map none is used.")
    parser.add_argument("--device-map", default="auto", help="Transformers device_map. Use 'none' to disable.")
    parser.add_argument("--torch-dtype", default="auto", choices=["auto", "none", "float16", "fp16", "bfloat16", "bf16", "float32", "fp32"])
    parser.add_argument("--label-token-style", default="auto", choices=["auto", "bare", "space", "newline"])
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Hugging Face hub cache directory. Use default/none to let Transformers choose.")
    parser.add_argument("--local-files-only", action="store_true", help="Load only from --cache-dir and fail if any model file is missing.")


def add_das_generation_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--n-base-events", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target", required=True, choices=DAS_TARGETS)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--output-dir", default="data/das/generated")
    parser.add_argument("--csv-name", default="pairs.csv")


if __name__ == "__main__":
    raise SystemExit(main())
