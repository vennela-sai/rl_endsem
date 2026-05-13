"""
Sequential Probability Ratio Test (SPRT) for Bernoulli observations.

Use for early exit during diagnostic evaluation when a fixed episode budget
is unnecessary once the likelihood ratio crosses Wald thresholds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SPRTConfig:
    """Test H0: p <= p0 versus H1: p >= p1 on failure probability ``p``."""

    p0: float = 0.05
    p1: float = 0.15
    alpha: float = 0.05
    beta: float = 0.10


def sprt_bernoulli_failures(
    *,
    n_trials: int,
    n_failures: int,
    cfg: SPRTConfig,
) -> Literal["continue", "accept_h0", "accept_h1"]:
    if n_trials <= 0:
        return "continue"
    x = int(n_failures)
    n = int(n_trials)
    a = math.log(cfg.beta / (1.0 - cfg.alpha))
    b = math.log((1.0 - cfg.beta) / cfg.alpha)
    log_lr = x * math.log(cfg.p1 / cfg.p0) + (n - x) * math.log((1.0 - cfg.p1) / (1.0 - cfg.p0))
    if log_lr >= b:
        return "accept_h1"
    if log_lr <= a:
        return "accept_h0"
    return "continue"
