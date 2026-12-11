#!/usr/bin/env python3
"""Command-line runner for the LTP-Eval Automated Evaluation System."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ltp_eval.dataset import build_builtin_benchmark, load_cases_jsonl
from ltp_eval.evaluator import AutomatedLTPEvaluator, EvalConfig
from ltp_eval.prober import HuggingFaceAdapter, MockModelAdapter, OpenAICompatibleAdapter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LTP-Eval: Multi-Context Coherence, Conformal Calibration, and Drift Evaluation Suite"
    )
    parser.add_argument(
        "--adapter",
        choices=("mock", "hf", "openai"),
        default="mock",
        help="Model backend to evaluate.",
    )
    parser.add_argument(
        "--regime",
        choices=("stealth_hedger", "classical_coherent", "quantum_inconsistent"),
        default="stealth_hedger",
        help="Mock model behavioral regime (used when --adapter mock).",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Model ID for HuggingFace or OpenAI-compatible adapter.",
    )
    parser.add_argument(
        "--dtype",
        default="float16",
        help="Torch dtype for HuggingFace adapter (e.g., float16, bfloat16, float32).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional custom base URL for OpenAI-compatible adapter.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional path to custom JSONL benchmark file. Uses built-in 50-case suite if omitted.",
    )
    parser.add_argument(
        "--output-dir",
        default="results_ltp_eval",
        help="Directory for results_summary.json, results_detailed.jsonl, and evaluation_report.md.",
    )
    parser.add_argument(
        "--alphas",
        default="0.05,0.10",
        help="Comma-separated target slip rates for split conformal risk control.",
    )
    parser.add_argument("--splits", type=int, default=100, help="Number of random conformal splits.")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap resamples for AUROC CIs.")
    parser.add_argument("--gain-ltp", type=float, default=0.70, help="Noisy-OR weight for |Delta_LTP|.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing results_detailed.jsonl.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    alphas = tuple(float(x.strip()) for x in args.alphas.split(",") if x.strip())

    if args.adapter == "mock":
        adapter = MockModelAdapter(regime=args.regime, seed=args.seed)
    elif args.adapter == "hf":
        adapter = HuggingFaceAdapter(model_id=args.model, dtype=args.dtype)
    else:
        adapter = OpenAICompatibleAdapter(model_id=args.model, base_url=args.base_url)

    cases = load_cases_jsonl(args.dataset) if args.dataset else build_builtin_benchmark()
    config = EvalConfig(
        gain_ltp=args.gain_ltp,
        alphas=alphas,
        conformal_splits=args.splits,
        bootstrap_resamples=args.bootstrap,
        seed=args.seed,
    )
    evaluator = AutomatedLTPEvaluator(adapter=adapter, config=config)
    summary = evaluator.run(cases=cases, output_dir=Path(args.output_dir), resume=args.resume)

    print(json.dumps(summary["verdict"], indent=2))
    print(f"Summary saved to: {Path(args.output_dir) / 'results_summary.json'}")
    print(f"Report saved to:  {Path(args.output_dir) / 'evaluation_report.md'}")


if __name__ == "__main__":
    main()
