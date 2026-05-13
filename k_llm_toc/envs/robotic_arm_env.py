"""
RoboticArmEnv: 2-DOF planar arm — forward kinematics + damped torque dynamics.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class RoboticArmEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        L1: float = 1.0,
        L2: float = 0.8,
        I1: float = 0.5,
        I2: float = 0.3,
        damping: float = 0.1,
        tau_max: float = 2.0,
        dt: float = 0.05,
        max_steps: int = 200,
        target_tolerance: float = 0.05,
        seed: int | None = None,
    ):
        super().__init__()
        self.L1 = float(L1)
        self.L2 = float(L2)
        self.I1 = float(I1)
        self.I2 = float(I2)
        self.damping = float(damping)
        self.tau_max = float(tau_max)
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.target_tolerance = float(target_tolerance)
        self.max_reach = self.L1 + self.L2

        self.observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(9,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(7)
        tm = self.tau_max
        self._tau_map = {
            0: (0.0, 0.0),
            1: (tm, 0.0),
            2: (-tm, 0.0),
            3: (0.0, tm),
            4: (0.0, -tm),
            5: (tm, tm),
            6: (-tm, -tm),
        }

        self.feature_names = [
            "theta1_normalized",
            "theta2_normalized",
            "theta1_dot_normalized",
            "theta2_dot_normalized",
            "target_x_normalized",
            "target_y_normalized",
            "ee_x_normalized",
            "ee_y_normalized",
            "distance_to_target_normalized",
        ]

        self._rng = np.random.default_rng(seed)
        self._theta = np.zeros(2)
        self._theta_dot = np.zeros(2)
        self._target = np.array([0.5, 0.5])
        self._step = 0

    def _forward_kinematics(self, theta: np.ndarray) -> np.ndarray:
        x = self.L1 * np.cos(theta[0]) + self.L2 * np.cos(theta[0] + theta[1])
        y = self.L1 * np.sin(theta[0]) + self.L2 * np.sin(theta[0] + theta[1])
        return np.array([x, y])

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._theta = self._rng.uniform(-np.pi / 2, np.pi / 2, size=2)
        self._theta_dot = np.zeros(2)
        angle = self._rng.uniform(0, 2 * np.pi)
        radius = self._rng.uniform(0.3, self.max_reach * 0.9)
        self._target = np.array([radius * np.cos(angle), radius * np.sin(angle)])
        self._step = 0
        return self._get_obs(), {}

    def step(self, action: int):
        self._step += 1
        tau1, tau2 = self._tau_map[int(action) % self.action_space.n]

        for _ in range(4):
            theta_ddot = np.array(
                [
                    (tau1 - self.damping * self._theta_dot[0]) / self.I1,
                    (tau2 - self.damping * self._theta_dot[1]) / self.I2,
                ]
            )
            self._theta_dot += theta_ddot * (self.dt / 4)
            self._theta += self._theta_dot * (self.dt / 4)

        self._theta = np.clip(self._theta, -np.pi, np.pi)

        ee_pos = self._forward_kinematics(self._theta)
        distance = float(np.linalg.norm(ee_pos - self._target))

        reward = -distance / self.max_reach
        success = distance < self.target_tolerance
        if success:
            reward += 10.0

        terminated = bool(success)
        truncated = self._step >= self.max_steps
        return (
            self._get_obs(),
            float(reward),
            terminated,
            truncated,
            {
                "ee_pos": ee_pos.tolist(),
                "target": self._target.tolist(),
                "distance": distance,
                "success": success,
            },
        )

    def _get_obs(self) -> np.ndarray:
        ee_pos = self._forward_kinematics(self._theta)
        distance = float(np.linalg.norm(ee_pos - self._target))
        return np.array(
            [
                self._theta[0] / np.pi,
                self._theta[1] / np.pi,
                np.clip(self._theta_dot[0] / 10, -1, 1),
                np.clip(self._theta_dot[1] / 10, -1, 1),
                self._target[0] / self.max_reach,
                self._target[1] / self.max_reach,
                ee_pos[0] / self.max_reach,
                ee_pos[1] / self.max_reach,
                distance / self.max_reach,
            ],
            dtype=np.float32,
        )
