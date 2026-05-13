"""
TrafficSignalQueueEnv: discrete-time queue-theoretic traffic signal control.

Not SUMO/VISSIM — sufficient for RL policy learning, not infrastructure certification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass(frozen=True)
class TrafficSimConfig:
    """Legacy knob bundle for scripts/train_traffic_signal.py (subset mapped to the 4-lane env)."""

    max_steps: int = 200
    arrival_rate_ns: float = 0.25
    arrival_rate_ew: float = 0.25
    service_rate: int = 2
    switch_penalty: float = 0.1
    queue_clip: int = 50


class TrafficSignalQueueEnv(gym.Env):
    """
    4-lane intersection (queue per lane). Actions pick an active phase index.
    Reward minimizes normalized total queue length (plus optional legacy switch penalty).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: TrafficSimConfig | None = None,
        *,
        n_lanes: int = 4,
        arrival_rates: Sequence[float] | None = None,
        saturation_flow: float = 0.5,
        yellow_steps: int = 2,
        max_queue: int = 50,
        max_steps: int = 200,
        seed: int | None = None,
        switch_penalty: float = 0.0,
    ):
        super().__init__()
        self._legacy_switch_penalty = float(switch_penalty)
        if cfg is not None:
            max_steps = int(cfg.max_steps)
            max_queue = int(cfg.queue_clip)
            saturation_flow = float(cfg.service_rate)
            self._legacy_switch_penalty = float(cfg.switch_penalty)
            # Spread NS/EW arrivals across paired lanes
            n_lanes = 4
            arrival_rates = [
                float(cfg.arrival_rate_ns) / 2.0,
                float(cfg.arrival_rate_ns) / 2.0,
                float(cfg.arrival_rate_ew) / 2.0,
                float(cfg.arrival_rate_ew) / 2.0,
            ]

        self.n_lanes = int(n_lanes)
        self.arrival_rates = np.array(
            arrival_rates or [0.3, 0.3, 0.2, 0.2][: self.n_lanes],
            dtype=np.float64,
        )
        if len(self.arrival_rates) < self.n_lanes:
            pad = np.full(self.n_lanes - len(self.arrival_rates), 0.2, dtype=np.float64)
            self.arrival_rates = np.concatenate([self.arrival_rates, pad])
        self.saturation_flow = float(saturation_flow)
        self.yellow_steps = int(yellow_steps)
        self.max_queue = int(max_queue)
        self.max_steps = int(max_steps)

        obs_dim = self.n_lanes + self.n_lanes + 1
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.n_lanes)

        self.feature_names = (
            [f"queue_lane_{i}" for i in range(self.n_lanes)]
            + [f"phase_active_{i}" for i in range(self.n_lanes)]
            + ["yellow_countdown"]
        )

        self._rng = np.random.default_rng(seed)
        self._queues = np.zeros(self.n_lanes)
        self._current_phase = 0
        self._yellow_countdown = 0
        self._step_count = 0
        self._last_switch = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._queues = np.zeros(self.n_lanes)
        self._current_phase = 0
        self._yellow_countdown = 0
        self._step_count = 0
        self._last_switch = 0
        return self._get_obs(), {}

    def step(self, action: int):
        self._step_count += 1
        action = int(action) % max(1, self.n_lanes)

        arrivals = self._rng.poisson(self.arrival_rates)
        self._queues = self._queues.astype(np.float64) + arrivals.astype(np.float64)
        self._queues = np.minimum(self._queues, float(self.max_queue))

        switch = 0
        if self._yellow_countdown > 0:
            self._yellow_countdown -= 1
        else:
            if action != self._current_phase:
                switch = 1
                self._yellow_countdown = self.yellow_steps
                self._current_phase = action
            else:
                lane = int(self._current_phase) % self.n_lanes
                self._queues[lane] = max(
                    0.0,
                    float(self._queues[lane]) - self.saturation_flow,
                )

        reward = -float(np.sum(self._queues)) / float(self.max_queue * max(1, self.n_lanes))
        reward -= self._legacy_switch_penalty * float(switch)
        terminated = False
        truncated = self._step_count >= self.max_steps

        return (
            self._get_obs(),
            float(reward),
            terminated,
            truncated,
            {
                "queues": self._queues.copy(),
                "phase": self._current_phase,
                "yellow": self._yellow_countdown,
            },
        )

    def _get_obs(self) -> np.ndarray:
        phase_onehot = np.zeros(self.n_lanes, dtype=np.float32)
        phase_onehot[self._current_phase % self.n_lanes] = 1.0
        ynorm = (
            float(self._yellow_countdown) / float(self.yellow_steps)
            if self.yellow_steps > 0
            else 0.0
        )
        obs = np.concatenate(
            [
                (self._queues / float(self.max_queue)).astype(np.float32),
                phase_onehot,
                np.array([ynorm], dtype=np.float32),
            ]
        )
        return obs.astype(np.float32)

    def render(self):
        return None
