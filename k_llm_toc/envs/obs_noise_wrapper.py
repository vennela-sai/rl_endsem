"""Observation perturbation for single-agent red-team / robustness eval."""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class ObsGaussianNoiseWrapper(gym.ObservationWrapper):
    """Adds i.i.d. Gaussian noise to each observation (agent sees perturbed state)."""

    def __init__(self, env: gym.Env, *, std: float, seed: int | None = None) -> None:
        super().__init__(env)
        self._std = float(std)
        self._rng = np.random.default_rng(seed)

    def observation(self, observation):  # noqa: ANN001
        o = np.asarray(observation, dtype=np.float32)
        if self._std <= 0.0:
            return o
        noise = self._rng.normal(0.0, self._std, size=o.shape).astype(np.float32)
        return o + noise
