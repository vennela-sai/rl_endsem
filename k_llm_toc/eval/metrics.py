from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

log = logging.getLogger(__name__)


def js_divergence(p: np.ndarray, q: np.ndarray, *, laplace_eps: float = 1e-8) -> float:
    """
    Jensen–Shannon divergence for discrete distributions.
    Laplace smoothing on counts via additive epsilon before normalization.
    """
    p0 = np.asarray(p, dtype=np.float64)
    q0 = np.asarray(q, dtype=np.float64)
    if float(np.sum(np.abs(p0))) < 1e-15 and float(np.sum(np.abs(q0))) < 1e-15:
        log.warning("js_divergence: both histograms all-zero; returning 0.0")
        return 0.0
    p = p0 + float(laplace_eps)
    q = q0 + float(laplace_eps)
    p = p / float(np.sum(p))
    q = q / float(np.sum(q))
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sum(a * np.log(np.maximum(a, 1e-300) / np.maximum(b, 1e-300))))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def jsd(p: np.ndarray, q: np.ndarray, *, laplace_eps: float = 1e-8) -> float:
    """Alias for Jensen–Shannon divergence."""
    return js_divergence(p, q, laplace_eps=laplace_eps)


def sdi(action_histograms: list[np.ndarray]) -> float:
    """Mean pairwise JSD across all tactic action histogram pairs."""
    return sdi_from_action_histograms(action_histograms)


def sdi_from_action_histograms(hists: Sequence[np.ndarray]) -> float:
    """
    Strategic Diversity Index (SDI) proxy:
    average pairwise JSD between adversary action distributions across tactics.
    """
    if len(hists) < 2:
        raise ValueError("SDI requires at least two action histograms.")
    total = 0.0
    count = 0
    for i in range(len(hists)):
        for j in range(i + 1, len(hists)):
            total += js_divergence(hists[i], hists[j])
            count += 1
    return total / max(1, count)


@dataclass(frozen=True)
class PacBoundResult:
    n: int
    failures: int
    empirical_failure: float
    delta: float
    hoeffding_upper: float


def hoeffding_bound(_unused_empirical_rate: float, n: int, delta: float) -> float:
    """
    Two-sided Hoeffding radius ε such that the true mean is within ±ε of the sample mean
    with probability at least 1−δ (standard PAC-style radius term).

    The first argument is reserved for API compatibility with callers that pass an empirical
    failure rate; it is not used in this closed-form radius.
    """
    return float(math.sqrt(math.log(1.0 / delta) / (2.0 * n)))


def hoeffding_upper_bound(*, failures: int, n: int, delta: float = 0.05) -> PacBoundResult:
    """
    PAC-style bound (Hoeffding) on the true Bernoulli failure rate.
    Requires n >= 30 for a meaningful certificate (raises ValueError otherwise).
    """
    if n < 30:
        raise ValueError(
            f"n={n} is too small for a meaningful PAC bound; run at least 30 eval episodes"
        )
    if failures < 0 or failures > n:
        raise ValueError("failures must be in [0,n]")
    emp = failures / n
    rad = math.sqrt(math.log(1.0 / delta) / (2.0 * n))
    upper = min(1.0, emp + rad)
    return PacBoundResult(
        n=n,
        failures=failures,
        empirical_failure=float(emp),
        delta=float(delta),
        hoeffding_upper=float(upper),
    )


def pac_hoeffding_upper(*, failures: int, n: int, delta: float = 0.05) -> PacBoundResult:
    """Backward-compatible name; delegates to hoeffding_upper_bound."""
    return hoeffding_upper_bound(failures=failures, n=n, delta=delta)


def binary_kl_bernoulli(q: float, p: float, *, eps: float = 1e-12) -> float:
    """KL divergence between Bernoulli(q) and Bernoulli(p) in nats."""
    q = float(q)
    p = float(p)
    if q >= 1.0 - eps:
        return 0.0 if p >= 1.0 - eps else float("inf")
    if q <= eps:
        return 0.0 if p <= eps else float("inf")
    q = min(1.0 - eps, max(eps, q))
    p = min(1.0 - eps, max(eps, p))
    return float(q * math.log(q / p) + (1.0 - q) * math.log((1.0 - q) / (1.0 - p)))


def invert_kl_bernoulli_upper(q: float, rhs: float, *, eps: float = 1e-12) -> float:
    """
    Largest p in [q, 1] such that kl(q || p) <= rhs (for PAC-Bayes / inverted-Bernoulli steps).
    """
    q = float(q)
    if rhs <= 0 or q >= 1.0 - eps:
        return min(1.0, max(q, 0.0))
    q = min(1.0 - eps, max(eps, q))
    lo, hi = q, 1.0 - eps
    if binary_kl_bernoulli(q, hi) <= rhs:
        return hi
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        if binary_kl_bernoulli(q, mid) <= rhs:
            lo = mid
        else:
            hi = mid
    return lo


@dataclass(frozen=True)
class PacBayesBoundResult:
    """McAllester-style PAC-Bayes upper on Bernoulli failure rate (inverted KL)."""

    empirical_failure: float
    n: int
    delta: float
    hypothesis_count: int
    kl_surrogate: float
    rhs_kl: float
    pac_bayes_upper: float
    note: str


def pac_bayes_mcallester_bernoulli_upper(
    *,
    failures: int,
    n: int,
    delta: float,
    hypothesis_count: int,
) -> PacBayesBoundResult:
    """
    PAC-Bayes style bound using a **finite uniform prior** surrogate: KL(Q||P) := ln(K),
    K = ``hypothesis_count`` (here: number of trainable parameters in the loaded policy).

    With probability at least 1 - delta (standard PAC-Bayes literature; see McAllester 1999),
    the construction uses an inverted binary KL step::

        kl(p_hat || p_true) <= (ln K + ln(2*sqrt(n)/delta)) / max(1, n-1)

    and returns the largest compatible ``p_true`` upper end. This is **not** a substitute
    for a fully specified hypothesis prior over network weights; it is an auditable
    complexity-penalized bound reported **alongside** the Hoeffding term in ``level_6``.
    """
    n = max(1, int(n))
    fails = max(0, min(int(failures), n))
    p_hat = fails / float(n)
    k = max(2, int(hypothesis_count))
    dlt = max(float(delta), 1e-300)
    kl_s = math.log(k)
    denom = max(1, n - 1)
    rhs = (kl_s + math.log(2.0 * math.sqrt(float(n)) / dlt)) / float(denom)
    p_ub = min(1.0, invert_kl_bernoulli_upper(p_hat, rhs))
    note = (
        f"McAllester-style PAC-Bayes (inverted KL): K={k} trainable params as ln(K) prior surrogate; "
        f"rhs={rhs:.4f} nats; empirical failure={p_hat:.4f}."
    )
    return PacBayesBoundResult(
        empirical_failure=float(p_hat),
        n=n,
        delta=float(delta),
        hypothesis_count=k,
        kl_surrogate=float(kl_s),
        rhs_kl=float(rhs),
        pac_bayes_upper=float(p_ub),
        note=note,
    )


def hoeffding_upper_bound_dict(*, failures: int, n: int, delta: float = 0.05) -> dict[str, Any]:
    """PAC bound as a serializable dict with optional warning when n < 30."""
    try:
        r = hoeffding_upper_bound(failures=failures, n=n, delta=delta)
        return {
            "bound": float(r.hoeffding_upper),
            "warning": None,
            "empirical_failure_rate": float(r.empirical_failure),
            "n": int(r.n),
            "delta": float(r.delta),
        }
    except ValueError as e:
        return {"bound": float("nan"), "warning": str(e), "empirical_failure_rate": None, "n": int(n), "delta": float(delta)}
