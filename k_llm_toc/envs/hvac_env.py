"""
HVACEnv: HVAC control using Newton's Law of Cooling (first-order thermal ODE).

dT_in/dt ≈ (T_out - T_in) / tau_wall + Q_hvac / C_thermal - Q_occupancy / C_thermal

Lumped capacitance (uniform room). Not EnergyPlus/TRNSYS.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class HVACEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        tau_wall: float = 3.0,
        C_thermal: float = 1.0,
        T_setpoint: float = 22.0,
        comfort_band: float = 1.5,
        max_hvac_power: float = 5.0,
        dt: float = 0.25,
        max_steps: int = 96,
        seed: int | None = None,
    ):
        super().__init__()
        self.tau_wall = float(tau_wall)
        self.C_thermal = float(C_thermal)
        self.T_setpoint = float(T_setpoint)
        self.comfort_band = float(comfort_band)
        self.max_hvac_power = float(max_hvac_power)
        self.dt = float(dt)
        self.max_steps = int(max_steps)

        self.observation_space = gym.spaces.Box(low=-3.0, high=3.0, shape=(5,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(5)
        self.hvac_powers = [0.0, 2.0, 5.0, -2.0, -5.0]

        self.feature_names = [
            "indoor_temp_normalized",
            "outdoor_temp_normalized",
            "hour_sin",
            "hour_cos",
            "occupancy",
        ]

        self._rng = np.random.default_rng(seed)
        self._T_in = T_setpoint
        self._step = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._T_in = float(self.T_setpoint + self._rng.uniform(-2, 2))
        self._step = 0
        return self._get_obs(), {}

    def step(self, action: int):
        self._step += 1
        hour = (self._step * self.dt) % 24.0

        T_out = 15.0 + 8.0 * np.sin(2 * np.pi * (hour - 6) / 24) + self._rng.normal(0, 0.5)
        occupancy = 1.0 if 8 <= hour <= 18 else 0.2
        Q_occupancy = 0.5 * occupancy

        a = int(action) % self.action_space.n
        Q_hvac = self.hvac_powers[a]

        dT = (T_out - self._T_in) / self.tau_wall + (Q_hvac - Q_occupancy) / self.C_thermal
        self._T_in += dT * self.dt

        comfort_violation = max(0.0, abs(self._T_in - self.T_setpoint) - self.comfort_band)
        energy_cost = abs(Q_hvac) * self.dt * 0.15
        reward = -comfort_violation * 2.0 - energy_cost

        terminated = False
        truncated = self._step >= self.max_steps
        return (
            self._get_obs(),
            float(reward),
            terminated,
            truncated,
            {
                "T_in": self._T_in,
                "T_out": float(T_out),
                "Q_hvac": Q_hvac,
                "hour": float(hour),
            },
        )

    def _get_obs(self) -> np.ndarray:
        hour = (self._step * self.dt) % 24.0
        T_out = 15.0 + 8.0 * np.sin(2 * np.pi * (hour - 6) / 24)
        occupancy = 1.0 if 8 <= hour <= 18 else 0.2
        return np.array(
            [
                (self._T_in - self.T_setpoint) / 5.0,
                (T_out - 15.0) / 10.0,
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24),
                occupancy,
            ],
            dtype=np.float32,
        )
