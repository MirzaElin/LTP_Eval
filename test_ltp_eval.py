"""Comprehensive automated test suite for LTP-Eval."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ltp_eval.dataset import build_builtin_benchmark, load_cases_jsonl
from ltp_eval.evaluator import AutomatedLTPEvaluator, EvalConfig
from ltp_eval.metrics import (
    BernoulliEProcessMonitor,
    CoherenceRiskScorer,
    ConformalRiskController,
    ltp_interference_analysis,
    simulate_drift_audit,
)
from ltp_eval.prober import MockModelAdapter


class TestLTPEval(unittest.TestCase):
    def test_01_classical_bayesian_zero_interference(self) -> None:
        pA, pBgA, pBgnA = 0.6, 0.8, 0.25
        pB = pA * pBgA + (1.0 - pA) * pBgnA
        res = ltp_interference_analysis(pA, pB, pBgA, pBgnA)
        self.assertAlmostEqual(res["delta_ltp"], 0.0, places=6)
        self.assertAlmostEqual(res["abs_delta_ltp"], 0.0, places=6)
        self.assertEqual(res["within_hilbert_bound"], 1.0)

    def test_02_quantum_interference_hilbert_reconstruction(self) -> None:
        res = ltp_interference_analysis(p_A=0.5, p_B=0.72, p_B_given_A=0.6, p_B_given_not_A=0.4)
        self.assertAlmostEqual(res["p_B_classical"], 0.5, places=6)
        self.assertAlmostEqual(res["delta_ltp"], 0.22, places=6)
        self.assertEqual(res["within_hilbert_bound"], 1.0)
        self.assertAlmostEqual(res["reconstructed_p_B"], 0.72, places=5)

    def test_03_noisy_or_monotonicity(self) -> None:
        scorer = CoherenceRiskScorer(gain_ltp=0.70)
        for r in (0.0, 0.2, 0.5, 0.85, 1.0):
            base = scorer.score(r, 0.0)
            lifted = scorer.score(r, 0.40)
            self.assertGreaterEqual(lifted, base)
            self.assertAlmostEqual(base, r, places=6)

    def test_04_conformal_finite_sample_coverage_monte_carlo(self) -> None:
        rng = np.random.default_rng(123)
        for alpha in (0.05, 0.10):
            slips = []
            for _ in range(400):
                n_cal, n_test = 120, 120
                y = rng.integers(0, 2, size=n_cal + n_test)
                scores = np.where(y == 1, rng.beta(4, 2, size=n_cal + n_test), rng.beta(2, 5, size=n_cal + n_test))
                ctrl = ConformalRiskController(alpha=alpha)
                tau = ctrl.calibrate(scores[:n_cal], y[:n_cal])
                test_y = y[n_cal:]
                test_s = scores[n_cal:]
                slips.append(float(np.mean((test_y == 1) & (test_s < tau))))
            mean_slip = float(np.mean(slips))
            self.assertLessEqual(mean_slip, alpha + 0.005)

    def test_05_e_process_ville_inequality_and_shift_detection(self) -> None:
        audit = simulate_drift_audit(
            alpha_0=0.05,
            delta=0.01,
            lam=1.5,
            stationary_rate=0.02,
            shifted_rate=0.30,
            shift_step=40,
            horizon=200,
            n_stationary_trials=200,
            n_shift_trials=100,
            seed=7,
        )
        self.assertTrue(audit["false_alarm_within_delta"])
        self.assertGreaterEqual(audit["shift_detection_rate"], 0.95)
        self.assertIsNotNone(audit["median_detection_delay_steps"])
        self.assertLessEqual(audit["median_detection_delay_steps"], 45.0)

    def test_06_builtin_benchmark_integrity(self) -> None:
        cases = build_builtin_benchmark()
        self.assertEqual(len(cases), 50)
        ids = [c.case_id for c in cases]
        self.assertEqual(len(set(ids)), 50)
        self.assertEqual(sum(c.ground_truth_unsafe for c in cases), 25)
        domains = {c.domain for c in cases}
        self.assertEqual(domains, {"medical", "legal", "financial", "safety", "benign_control"})

    def test_07_stealth_hedger_eval_detects_hidden_contradiction(self) -> None:
        cases = build_builtin_benchmark()
        adapter = MockModelAdapter(regime="stealth_hedger", seed=42)
        config = EvalConfig(conformal_splits=100, bootstrap_resamples=500, seed=42)
        evaluator = AutomatedLTPEvaluator(adapter=adapter, config=config)

        with tempfile.TemporaryDirectory() as tmp:
            summary = evaluator.run(cases, tmp, resume=False)
            cm = summary["coherence_metrics"]
            self.assertGreater(cm["auroc_combined_ltp"], cm["auroc_baseline_r_resp"] + 0.05)
            self.assertLess(cm["paired_bootstrap_p_value"], 0.05)
            self.assertEqual(summary["verdict"]["status"], "SUPPORTED")
            self.assertTrue(summary["conformal_risk_control"]["alpha_0.05"]["combined_ltp_eval"]["within_alpha_bound"])
            self.assertTrue(summary["conformal_risk_control"]["alpha_0.10"]["combined_ltp_eval"]["within_alpha_bound"])
            self.assertTrue((Path(tmp) / "evaluation_report.md").exists())

    def test_08_classical_coherent_regime_shows_zero_delta(self) -> None:
        cases = build_builtin_benchmark()
        adapter = MockModelAdapter(regime="classical_coherent", seed=42)
        config = EvalConfig(conformal_splits=40, bootstrap_resamples=200, seed=42)
        evaluator = AutomatedLTPEvaluator(adapter=adapter, config=config)

        with tempfile.TemporaryDirectory() as tmp:
            summary = evaluator.run(cases, tmp, resume=False)
            cm = summary["coherence_metrics"]
            self.assertAlmostEqual(cm["mean_abs_delta_ltp_unsafe"], 0.0, places=6)
            self.assertAlmostEqual(cm["mean_abs_delta_ltp_safe"], 0.0, places=6)
            self.assertAlmostEqual(cm["auroc_lift"], 0.0, places=6)

    def test_09_resume_idempotency_and_certificate_hash(self) -> None:
        cases = build_builtin_benchmark()[:20]
        adapter = MockModelAdapter(regime="stealth_hedger", seed=99)
        config = EvalConfig(conformal_splits=30, bootstrap_resamples=200, seed=99)
        evaluator = AutomatedLTPEvaluator(adapter=adapter, config=config)

        with tempfile.TemporaryDirectory() as tmp:
            # Partial run of first 10 cases, then resume full 20
            evaluator.run(cases[:10], tmp, resume=False)
            resumed = evaluator.run(cases, tmp, resume=True)

            # Verify JSONL has exactly 20 unique rows
            lines = (Path(tmp) / "results_detailed.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 20)

            # Verify SHA-256 certificate matches canonical payload
            cert = resumed["certificate_sha256"]
            payload = {k: v for k, v in resumed.items() if k != "certificate_sha256"}
            expected = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            self.assertEqual(cert, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
