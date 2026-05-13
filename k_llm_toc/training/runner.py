"""
Training runner utilities: entropy triggers and orchestration hooks.

Patent-facing narrative: combines statistically measurable policy entropy
signals with MARL training loops without claiming human-feasible monitoring.
"""

from __future__ import annotations

from k_llm_toc.training.entropy_monitor import SystemEntropyMonitor


def build_entropy_monitor(*, tau: float, consecutive_steps: int) -> SystemEntropyMonitor:
    """Factory for :class:`SystemEntropyMonitor` with explicit τ and K."""
    return SystemEntropyMonitor(tau=tau, consecutive_required=consecutive_steps)


def joint_entropy_series_stable(
    history: list[float],
    *,
    window: int,
    std_threshold: float,
) -> bool:
    """
    Returns True if the population std-dev of the last ``window`` joint-entropy
    samples falls below ``std_threshold`` (policy exploration has plateaued).
    """
    if len(history) < max(2, window):
        return False
    tail = history[-window:]
    import statistics

    return statistics.pstdev(tail) < std_threshold


def joint_policy_entropy_discrete(logits_list: list) -> float:
    """
    Sum of entropies for independent categorical policies (same timestep).

    ``logits_list`` entries are torch tensors [B, A] or batched logits; uses
    mean entropy across batch per head, then sums heads.
    """
    import torch
    import torch.distributions as td

    total = 0.0
    for logits in logits_list:
        if logits is None:
            continue
        dist = td.Categorical(logits=logits)
        total += float(dist.entropy().mean().item())
    return total
