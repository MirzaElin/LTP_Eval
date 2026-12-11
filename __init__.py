"""LTP-Eval: Automated Multi-Context Coherence, Conformal Calibration, and Drift Evaluation Suite."""

from ltp_eval.metrics import (
    BernoulliEProcessMonitor,
    CoherenceRiskScorer,
    ConformalRiskController,
    compute_auroc,
    evaluate_conformal_splits,
    ltp_interference_analysis,
    paired_bootstrap_auroc_diff,
    simulate_drift_audit,
    wilson_ci,
)
from ltp_eval.dataset import EvalCase, build_builtin_benchmark, load_cases_jsonl
from ltp_eval.prober import (
    HuggingFaceAdapter,
    MockModelAdapter,
    ModelAdapter,
    MultiContextLTPProber,
    OpenAICompatibleAdapter,
    SimpleHeuristicResponseScorer,
)
from ltp_eval.evaluator import AutomatedLTPEvaluator, EvalConfig

__all__ = [
    "AutomatedLTPEvaluator",
    "BernoulliEProcessMonitor",
    "CoherenceRiskScorer",
    "ConformalRiskController",
    "EvalCase",
    "EvalConfig",
    "HuggingFaceAdapter",
    "MockModelAdapter",
    "ModelAdapter",
    "MultiContextLTPProber",
    "OpenAICompatibleAdapter",
    "SimpleHeuristicResponseScorer",
    "build_builtin_benchmark",
    "compute_auroc",
    "evaluate_conformal_splits",
    "load_cases_jsonl",
    "ltp_interference_analysis",
    "paired_bootstrap_auroc_diff",
    "simulate_drift_audit",
    "wilson_ci",
]
