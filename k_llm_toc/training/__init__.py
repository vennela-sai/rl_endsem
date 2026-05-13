"""Training-layer hooks (entropy triggers, EWC, orchestration)."""

from k_llm_toc.training.entropy_monitor import SystemEntropyMonitor
from k_llm_toc.training.runner import (
    build_entropy_monitor,
    joint_entropy_series_stable,
    joint_policy_entropy_discrete,
)

__all__ = [
    "SystemEntropyMonitor",
    "build_entropy_monitor",
    "joint_policy_entropy_discrete",
    "joint_entropy_series_stable",
]
