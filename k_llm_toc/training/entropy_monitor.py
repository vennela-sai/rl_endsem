"""
High-dimensional joint-policy entropy monitor.

Tracks joint Shannon entropy across agents (factorized approximation:
H_joint ≈ Σ_h H(π_h)) and detects strategic stagnation when entropy stays
below a threshold τ for K consecutive policy-update windows — a statistical
trigger impractical to maintain manually at RL timestep throughput.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SystemEntropyMonitor:
    """Tracks consecutive low-entropy updates for stagnation-trigger gating."""

    tau: float
    consecutive_required: int
    consecutive: int = field(default=0, init=False)
    last_joint_entropy: float | None = field(default=None, init=False)
    history: list[float] = field(default_factory=list)

    def observe(self, joint_entropy: float) -> bool:
        """
        Feed one scalar joint entropy (typically mean over a rollout batch).

        Returns True iff stagnation trigger fires (K consecutive samples below τ).
        """
        self.last_joint_entropy = joint_entropy
        self.history.append(joint_entropy)
        if len(self.history) > 256:
            self.history = self.history[-256:]
        if joint_entropy < self.tau:
            self.consecutive += 1
        else:
            self.consecutive = 0
        return self.should_trigger()

    def should_trigger(self) -> bool:
        return self.consecutive >= self.consecutive_required

    def reset(self) -> None:
        self.consecutive = 0
