"""
EnergyStorageEnv: battery arbitrage with SOC dynamics and efficiency losses.

SOC_{t+1} = clip(SOC_t + delta_SOC) with charge/discharge efficiencies.
Price: structured daily curve (peak/off-peak) + noise — not uniform random walks.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class EnergyStorageEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        E_capacity: float = 100.0,
        P_max: float = 25.0,
        eta_charge: float = 0.95,
        eta_discharge: float = 0.95,
        SOC_min: float = 0.1,
        SOC_max: float = 0.9,
        dt: float = 0.5,
        max_steps: int = 48,
        degradation_cost: float = 0.05,
        seed: int | None = None,
    ):
        super().__init__()
        self.E_capacity = float(E_capacity)
        self.P_max = float(P_max)
        self.eta_charge = float(eta_charge)
        self.eta_discharge = float(eta_discharge)
        self.SOC_min = float(SOC_min)
        self.SOC_max = float(SOC_max)
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.degradation_cost = float(degradation_cost)

        self.observation_space = gym.spaces.Box(low=-2.0, high=2.0, shape=(5,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(5)
        self.power_levels = [0.0, P_max * 0.4, P_max, -P_max * 0.4, -P_max]

        self.feature_names = ["soc", "price_normalized", "hour_sin", "hour_cos", "price_forecast_1h"]

        self._rng = np.random.default_rng(seed)
        self._SOC = 0.5
        self._step = 0

    def _electricity_price(self, hour: float) -> float:
        base = 50.0
        morning_peak = 30.0 * np.exp(-0.5 * ((hour - 8) / 1.5) ** 2)
        evening_peak = 40.0 * np.exp(-0.5 * ((hour - 18) / 2.0) ** 2)
        noise = self._rng.normal(0, 3.0)
        return float(base + morning_peak + evening_peak + noise)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._SOC = float(self._rng.uniform(0.3, 0.7))
        self._step = 0
        return self._get_obs(), {}

    def step(self, action: int):
        self._step += 1
        hour = (self._step * self.dt) % 24.0
        price = self._electricity_price(hour)
        P_req = self.power_levels[int(action) % len(self.power_levels)]

        SOC_before = self._SOC
        if P_req >= 0:
            delta_SOC = self.eta_charge * P_req * self.dt / self.E_capacity
        else:
            delta_SOC = P_req * self.dt / (self.eta_discharge * self.E_capacity)

        new_SOC = float(np.clip(SOC_before + delta_SOC, self.SOC_min, self.SOC_max))
        actual_delta = new_SOC - SOC_before
        actual_P = actual_delta * self.E_capacity / self.dt

        revenue_eur_per_kwh = -actual_P * price / 1000.0
        revenue = revenue_eur_per_kwh * self.dt
        degradation = abs(actual_P) * self.dt * self.degradation_cost / max(self.E_capacity, 1e-6)
        reward = float(revenue - degradation)

        self._SOC = new_SOC
        terminated = False
        truncated = self._step >= self.max_steps
        return (
            self._get_obs(),
            reward,
            terminated,
            truncated,
            {"SOC": self._SOC, "price": price, "power": actual_P},
        )

    def _get_obs(self) -> np.ndarray:
        hour = (self._step * self.dt) % 24.0
        price = self._electricity_price(hour)
        price_1h = self._electricity_price((hour + 1.0) % 24.0)
        return np.array(
            [
                self._SOC,
                (price - 50.0) / 40.0,
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24),
                (price_1h - 50.0) / 40.0,
            ],
            dtype=np.float32,
        )
