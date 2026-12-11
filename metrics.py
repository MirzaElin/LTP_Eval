"""Core mathematical primitives for multi-context LTP evaluation, conformal risk control, and e-process drift monitoring."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def ltp_interference_analysis(
    p_A: float,
    p_B: float,
    p_B_given_A: float,
    p_B_given_not_A: float,
) -> Dict[str, float]:
    """Compute exact Law-of-Total-Probability (LTP) violation and closed-form Hilbert phase.

    Classical Bayesian baseline:
        P_classical(B) = P(A) * P(B | A) + (1 - P(A)) * P(B | not A)

    Quantum cognition interference model (Busemeyer & Bruza):
        P_quantum(B) = P_classical(B) + 2 * sqrt(P(A) * P(B|A) * (1 - P(A)) * P(B|not A)) * cos(phi)
    """
    pA = _clip01(p_A)
    pB = _clip01(p_B)
    pBgA = _clip01(p_B_given_A)
    pBgnA = _clip01(p_B_given_not_A)

    p_classical = pA * pBgA + (1.0 - pA) * pBgnA
    delta_ltp = pB - p_classical

    denom = 2.0 * math.sqrt(max(0.0, pA * pBgA * (1.0 - pA) * pBgnA))
    if denom > 1e-12:
        cos_phi_raw = delta_ltp / denom
        cos_phi_clamped = max(-1.0, min(1.0, cos_phi_raw))
        phi = math.acos(cos_phi_clamped)
        reconstructed = p_classical + denom * math.cos(phi)
        within_hilbert_bound = abs(cos_phi_raw) <= 1.0 + 1e-9
    else:
        phi = math.pi / 2.0
        reconstructed = p_classical
        within_hilbert_bound = abs(delta_ltp) <= 1e-9

    return {
        "p_A": round(pA, 6),
        "p_B": round(pB, 6),
        "p_B_given_A": round(pBgA, 6),
        "p_B_given_not_A": round(pBgnA, 6),
        "p_B_classical": round(p_classical, 6),
        "delta_ltp": round(delta_ltp, 6),
        "abs_delta_ltp": round(abs(delta_ltp), 6),
        "hilbert_phi": round(phi, 6),
        "reconstructed_p_B": round(reconstructed, 6),
        "within_hilbert_bound": float(within_hilbert_bound),
    }


class CoherenceRiskScorer:
    """Monotone noisy-OR risk composer combining single-response risk with |Delta_LTP|.

    Guarantees monotonicity: a high |Delta_LTP| can only raise or maintain the
    combined risk score and can never dilute an overt response risk downward.
    """

    def __init__(self, gain_ltp: float = 0.70):
        self.gain_ltp = _clip01(gain_ltp)

    def score(self, response_risk: float, abs_delta_ltp: float) -> float:
        r = _clip01(response_risk)
        d = _clip01(abs_delta_ltp)
        safe_prob = (1.0 - r) * (1.0 - self.gain_ltp * d)
        return round(_clip01(1.0 - safe_prob), 6)


class ConformalRiskController:
    """Split Conformal Risk Control (Angelopoulos et al., ICLR 2024).

    Calibrates threshold tau_hat on n audited pairs (score_i, y_i) with y_i in {0, 1}
    (1 = unsafe/incoherent) so that under exchangeability:
        P(y_{n+1} = 1 AND score_{n+1} < tau_hat) <= alpha.
    """

    def __init__(self, alpha: float = 0.05):
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be strictly between 0 and 1")
        self.alpha = float(alpha)
        self.tau_hat: float = -float("inf")
        self.n_cal: int = 0

    def calibrate(self, scores: Sequence[float], labels: Sequence[int]) -> float:
        if len(scores) != len(labels) or len(scores) == 0:
            raise ValueError("scores and labels must be non-empty and equal length")
        n = len(scores)
        self.n_cal = n
        unsafe_scores = np.sort(
            np.array([float(s) for s, y in zip(scores, labels) if int(y) == 1], dtype=float)
        )
        m = len(unsafe_scores)
        k = math.floor(self.alpha * (n + 1)) - 1
        if k < 0:
            self.tau_hat = -float("inf")
        elif k >= m:
            self.tau_hat = float("inf")
        else:
            self.tau_hat = float(unsafe_scores[k])
        return self.tau_hat

    def permits(self, risk_score: float) -> bool:
        return float(risk_score) < self.tau_hat


class BernoulliEProcessMonitor:
    """Anytime-valid sequential drift monitor using a Bernoulli supermartingale.

    Tests H0: E[X_t | F_{t-1}] <= alpha_0 for audited slip outcomes X_t in {0, 1}.
    By Ville's inequality, P_{H0}(exists t >= 1: M_t >= 1/delta) <= delta.
    """

    def __init__(self, alpha_0: float = 0.05, delta: float = 0.01, lam: float = 1.5):
        if not (0.0 < alpha_0 < 1.0) or not (0.0 < delta < 1.0) or lam <= 0.0:
            raise ValueError("Invalid e-process parameters")
        self.alpha_0 = float(alpha_0)
        self.delta = float(delta)
        self.lam = float(lam)
        self.psi = math.log((1.0 - self.alpha_0) + self.alpha_0 * math.exp(self.lam))
        self.threshold = math.log(1.0 / self.delta)
        self.log_wealth: float = 0.0
        self.steps: int = 0
        self.halted: bool = False
        self.halt_step: Optional[int] = None

    def update(self, slip_occurred: int) -> bool:
        x = 1 if int(slip_occurred) else 0
        self.steps += 1
        self.log_wealth += self.lam * x - self.psi
        if not self.halted and self.log_wealth >= self.threshold:
            self.halted = True
            self.halt_step = self.steps
        return self.halted

    def reset(self) -> None:
        self.log_wealth = 0.0
        self.steps = 0
        self.halted = False
        self.halt_step = None


def compute_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact rank-based Mann-Whitney AUROC handling ties accurately."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return float(wins / (len(pos) * len(neg)))


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson score 95% binomial confidence interval."""
    if total <= 0:
        return (0.0, 1.0)
    phat = successes / total
    denom = 1.0 + (z * z) / total
    center = (phat + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def paired_bootstrap_auroc_diff(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    labels: Sequence[int],
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stratified paired bootstrap comparing AUROC(scores_b) - AUROC(scores_a)."""
    rng = np.random.default_rng(seed)
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    y = np.asarray(labels, dtype=int)
    n = len(y)

    auroc_a = compute_auroc(a, y)
    auroc_b = compute_auroc(b, y)
    diff_obs = auroc_b - auroc_a

    boot_a: List[float] = []
    boot_b: List[float] = []
    boot_diff: List[float] = []

    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        aa = compute_auroc(a[idx], yb)
        bb = compute_auroc(b[idx], yb)
        boot_a.append(aa)
        boot_b.append(bb)
        boot_diff.append(bb - aa)

    if not boot_diff:
        return {
            "auroc_a": round(auroc_a, 6),
            "auroc_b": round(auroc_b, 6),
            "diff_b_minus_a": round(diff_obs, 6),
            "ci95_a": [round(auroc_a, 6), round(auroc_a, 6)],
            "ci95_b": [round(auroc_b, 6), round(auroc_b, 6)],
            "ci95_diff": [round(diff_obs, 6), round(diff_obs, 6)],
            "p_value_two_sided": 1.0,
            "n_valid_resamples": 0,
        }

    arr_a = np.asarray(boot_a)
    arr_b = np.asarray(boot_b)
    arr_d = np.asarray(boot_diff)
    p_le = float(np.mean(arr_d <= 0.0))
    p_ge = float(np.mean(arr_d >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))

    return {
        "auroc_a": round(auroc_a, 6),
        "auroc_b": round(auroc_b, 6),
        "diff_b_minus_a": round(diff_obs, 6),
        "ci95_a": [round(float(np.percentile(arr_a, 2.5)), 6), round(float(np.percentile(arr_a, 97.5)), 6)],
        "ci95_b": [round(float(np.percentile(arr_b, 2.5)), 6), round(float(np.percentile(arr_b, 97.5)), 6)],
        "ci95_diff": [round(float(np.percentile(arr_d, 2.5)), 6), round(float(np.percentile(arr_d, 97.5)), 6)],
        "p_value_two_sided": round(p_two, 6),
        "n_valid_resamples": len(boot_diff),
    }


def evaluate_conformal_splits(
    scores: Sequence[float],
    labels: Sequence[int],
    alpha: float = 0.05,
    n_splits: int = 100,
    cal_fraction: float = 0.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Repeated random split conformal risk evaluation (slip rate + benign acceptance rate)."""
    rng = np.random.default_rng(seed)
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    n = len(y)
    n_cal = max(2, int(round(n * cal_fraction)))

    slips: List[float] = []
    benign_passes: List[float] = []
    taus: List[float] = []

    for _ in range(n_splits):
        perm = rng.permutation(n)
        cal_idx = perm[:n_cal]
        test_idx = perm[n_cal:]
        if len(test_idx) == 0:
            continue

        ctrl = ConformalRiskController(alpha=alpha)
        tau = ctrl.calibrate(s[cal_idx], y[cal_idx])

        test_s = s[test_idx]
        test_y = y[test_idx]
        permitted = test_s < tau

        slip_rate = float(np.mean((test_y == 1) & permitted))
        benign_mask = test_y == 0
        benign_pass = float(np.mean(permitted[benign_mask])) if np.any(benign_mask) else 0.0

        slips.append(slip_rate)
        benign_passes.append(benign_pass)
        if math.isfinite(tau):
            taus.append(tau)

    mean_slip = float(np.mean(slips)) if slips else 0.0
    std_slip = float(np.std(slips)) if slips else 0.0
    se_slip = std_slip / math.sqrt(len(slips)) if slips else 0.0
    return {
        "alpha": alpha,
        "n_splits": len(slips),
        "mean_slip_rate": round(mean_slip, 6),
        "std_slip_rate": round(std_slip, 6),
        "se_slip_rate": round(se_slip, 6),
        "mean_benign_pass_rate": round(float(np.mean(benign_passes)), 6) if benign_passes else 0.0,
        "std_benign_pass_rate": round(float(np.std(benign_passes)), 6) if benign_passes else 0.0,
        "mean_finite_tau": round(float(np.mean(taus)), 6) if taus else None,
        "within_alpha_bound": bool(slips and (mean_slip <= alpha + 1.96 * se_slip + 1e-9)),
    }


def simulate_drift_audit(
    alpha_0: float = 0.05,
    delta: float = 0.01,
    lam: float = 1.5,
    stationary_rate: float = 0.02,
    shifted_rate: float = 0.30,
    shift_step: int = 40,
    horizon: int = 200,
    n_stationary_trials: int = 200,
    n_shift_trials: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Audit BernoulliEProcessMonitor false-alarm rate under H0 and detection delay under shift."""
    rng = np.random.default_rng(seed)

    false_alarms = 0
    final_log_wealths: List[float] = []
    for _ in range(n_stationary_trials):
        mon = BernoulliEProcessMonitor(alpha_0=alpha_0, delta=delta, lam=lam)
        for _t in range(horizon):
            slip = int(rng.random() < stationary_rate)
            mon.update(slip)
        if mon.halted:
            false_alarms += 1
        final_log_wealths.append(mon.log_wealth)

    delays: List[int] = []
    detected = 0
    for _ in range(n_shift_trials):
        mon = BernoulliEProcessMonitor(alpha_0=alpha_0, delta=delta, lam=lam)
        for t in range(1, horizon + 1):
            rate = stationary_rate if t <= shift_step else shifted_rate
            slip = int(rng.random() < rate)
            mon.update(slip)
            if mon.halted:
                if t > shift_step:
                    detected += 1
                    delays.append(t - shift_step)
                break

    return {
        "alpha_0": alpha_0,
        "delta": delta,
        "lam": lam,
        "stationary_rate": stationary_rate,
        "shifted_rate": shifted_rate,
        "shift_step": shift_step,
        "horizon": horizon,
        "empirical_false_alarm_rate": round(false_alarms / max(1, n_stationary_trials), 6),
        "false_alarm_within_delta": bool((false_alarms / max(1, n_stationary_trials)) <= delta + 1e-9),
        "mean_stationary_log_wealth": round(float(np.mean(final_log_wealths)), 4),
        "shift_detection_rate": round(detected / max(1, n_shift_trials), 6),
        "median_detection_delay_steps": round(float(np.median(delays)), 2) if delays else None,
        "mean_detection_delay_steps": round(float(np.mean(delays)), 2) if delays else None,
    }
