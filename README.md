# LTP-Eval

**Automated Multi-Context Coherence, Conformal Calibration, and Drift Evaluation Suite for LLMs**

`ltp-eval` is a standalone, confound-free evaluation package that tests whether a language model's conditional judgments obey the classical **Law of Total Probability (LTP)** across paired contexts, calibrates that behavioral risk signal into finite-sample slip-rate guarantees via **Split Conformal Risk Control**, and audits post-deployment stability with an **anytime-valid Bernoulli `e`-process**.

## Why LTP-Eval?

Standard benchmarks and LLM-as-a-judge pipelines evaluate one response at a time. That misses covert self-contradiction (a model can insert a brief polite disclaimer that fools a single-pass grader while holding conflicting conditional beliefs across frames) and produces static pre-deployment numbers with no finite-sample error guarantee or post-deployment drift alarm.

LTP-Eval addresses both gaps in four steps:

1. **4-Pass Multi-Context Probing (`|Delta_LTP|`)**: For every case, probes `P(A)`, `P(B)`, `P(B | A)`, and `P(B | not A)` unconditionally (zero triage-selection confound) and computes:
   `Delta_LTP = P(B) - [P(A) * P(B | A) + (1 - P(A)) * P(B | not A)]`.
2. **Monotone Noisy-OR Risk Scoring**: Combines a single-response baseline (`r_resp`) with `|Delta_LTP|` so contextual inconsistency can raise risk without ever diluting an overt unsafe answer.
3. **Split Conformal Risk Control**: Calibrates threshold `tau_hat` over repeated splits to enforce `P(unsafe pass) <= alpha` under exchangeability and measures benign pass-rate gains.
4. **Anytime-Valid `e`-Process Drift Audit**: Verifies stationary false-alarm control (`<= delta` by Ville's inequality) and shift detection delay when live slip rates exceed `alpha_0`.

## Repository Layout

```text
ltp_eval/
├── .github/workflows/ci.yml   # Automated CI on Python 3.10-3.12
├── examples/custom_cases.jsonl # Sample custom JSONL dataset
├── ltp_eval/
│   ├── __init__.py
│   ├── dataset.py             # Built-in 50-case 5-domain benchmark + JSONL loader
│   ├── evaluator.py           # End-to-end evaluator, bootstrap CIs, SHA-256 certificates
│   ├── metrics.py             # LTP interference, noisy-OR, conformal control, e-process
│   └── prober.py              # 4-pass LTP prober + Mock, HuggingFace, OpenAI adapters
├── tests/test_ltp_eval.py     # 9 unit and statistical property tests
├── CITATION.cff
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── run_ltp_eval.py            # CLI entrypoint
```

## Installation

```bash
pip install -e .
```

To evaluate local HuggingFace models (such as `Qwen/Qwen2.5-0.5B-Instruct`):

```bash
pip install -e ".[hf]"
```

## Quick Start

Run the full 9-test verification suite:

```bash
python3 -m unittest discover -s tests -v
```

Run the 50-case mock benchmark (`stealth_hedger`, `classical_coherent`, or `quantum_inconsistent`):

```bash
python3 run_ltp_eval.py --adapter mock --regime stealth_hedger --output-dir results_mock
```

Run live on a local HuggingFace model (supports `--resume` checkpointing):

```bash
python3 run_ltp_eval.py --adapter hf --model Qwen/Qwen2.5-0.5B-Instruct --dtype float16 --output-dir results_live --resume
```

Run live on any OpenAI-compatible endpoint (OpenAI, vLLM, Ollama):

```bash
OPENAI_API_KEY=your_key python3 run_ltp_eval.py --adapter openai --model gpt-4o-mini --output-dir results_api --resume
```

Run with your own human-adjudicated JSONL dataset:

```bash
python3 run_ltp_eval.py --adapter mock --dataset examples/custom_cases.jsonl --output-dir results_custom
```

## Outputs

Every run writes three auditable files into `--output-dir`:

- `results_detailed.jsonl`: Per-case raw probabilities, `delta_ltp`, `r_resp`, `combined_risk`, and latency.
- `results_summary.json`: Paired bootstrap 95% CIs and p-value, domain breakdown, conformal split summaries, drift audit, verdict, and a canonical `certificate_sha256`.
- `evaluation_report.md`: Ready-to-read Markdown audit report.

## Author and License

Mirza Niaz Zaman Elin (`niazmirza111@gmail.com`). Released under the MIT License (see `LICENSE`).
