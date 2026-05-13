"""
InventoryEnv: (s,S)-style replenishment with Poisson demand and lead time.

Costs: ordering (fixed + variable), holding, stockouts — standard OR structure.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class InventoryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        avg_demand: float = 10.0,
        holding_cost: float = 1.0,
        stockout_penalty: float = 10.0,
        fixed_order_cost: float = 50.0,
        variable_order_cost: float = 2.0,
        base_order_qty: int = 10,
        max_order_levels: int = 6,
        max_inventory: int = 200,
        lead_time: int = 2,
        max_steps: int = 365,
        seed: int | None = None,
    ):
        super().__init__()
        self.avg_demand = float(avg_demand)
        self.holding_cost = float(holding_cost)
        self.stockout_penalty = float(stockout_penalty)
        self.fixed_order_cost = float(fixed_order_cost)
        self.variable_order_cost = float(variable_order_cost)
        self.base_order_qty = int(base_order_qty)
        self.max_inventory = int(max_inventory)
        self.lead_time = int(lead_time)
        self.max_steps = int(max_steps)

        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(max_order_levels)
        self.order_quantities = [i * self.base_order_qty for i in range(max_order_levels)]

        self.feature_names = [
            "inventory_level_normalized",
            "lead_time_timer_normalized",
            "pipeline_order_normalized",
            "episode_progress",
        ]

        self._rng = np.random.default_rng(seed)
        self._inventory = 50
        self._pending_arrivals: list[tuple[int, int]] = []
        self._step = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._inventory = int(self._rng.uniform(20, 80))
        self._pending_arrivals = []
        self._step = 0
        return self._get_obs(), {}

    def step(self, action: int):
        self._step += 1
        order_qty = self.order_quantities[int(action) % self.action_space.n]

        arrived = sum(q for t, q in self._pending_arrivals if t == self._step)
        self._pending_arrivals = [(t, q) for t, q in self._pending_arrivals if t > self._step]
        self._inventory = min(self.max_inventory, self._inventory + arrived)

        order_cost = 0.0
        if order_qty > 0:
            order_cost = self.fixed_order_cost + self.variable_order_cost * order_qty
            eta = self._step + self.lead_time
            if eta == self._step:
                self._inventory = min(self.max_inventory, self._inventory + order_qty)
            else:
                self._pending_arrivals.append((eta, int(order_qty)))

        demand = int(self._rng.poisson(self.avg_demand))
        shortage = max(0, demand - self._inventory)
        self._inventory = max(0, self._inventory - demand)
        self._inventory = min(self._inventory, self.max_inventory)

        holding = self.holding_cost * self._inventory
        stockout = self.stockout_penalty * shortage
        reward = -(holding + stockout + order_cost) / 100.0

        terminated = False
        truncated = self._step >= self.max_steps
        pipeline = sum(q for _, q in self._pending_arrivals)
        return (
            self._get_obs(),
            float(reward),
            terminated,
            truncated,
            {
                "inventory": self._inventory,
                "demand": demand,
                "shortage": shortage,
                "order_cost": order_cost,
                "pipeline_units": pipeline,
            },
        )

    def _get_obs(self) -> np.ndarray:
        pipeline = sum(q for _, q in self._pending_arrivals)
        timer = 0.0
        if self._pending_arrivals and self.lead_time > 0:
            next_eta = min(t for t, _ in self._pending_arrivals)
            timer = max(0.0, (next_eta - self._step) / float(self.lead_time))
        return np.array(
            [
                self._inventory / self.max_inventory,
                float(timer),
                pipeline / self.max_inventory,
                self._step / self.max_steps,
            ],
            dtype=np.float32,
        )
