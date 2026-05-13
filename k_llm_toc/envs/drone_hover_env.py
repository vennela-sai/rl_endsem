"""
DroneHoverEnv: 2D vertical-plane quadrotor proxy — Newton–Euler rigid-body dynamics.

Limitations: x–z plane only; no aerodynamic drag. For 3D quadrotor fidelity use PyBullet drones.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class DroneHoverEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        mass: float = 0.5,
        I_xx: float = 0.01,
        arm_length: float = 0.15,
        g: float = 9.81,
        dt: float = 0.02,
        max_steps: int = 500,
        motor_force_max: float = 5.0,
        seed: int | None = None,
    ):
        super().__init__()
        self.mass = float(mass)
        self.I_xx = float(I_xx)
        self.arm_length = float(arm_length)
        self.g = float(g)
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.motor_force_max = float(motor_force_max)

        self.observation_space = gym.spaces.Box(low=-1.5, high=1.5, shape=(9,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(9)
        levels = [0.3, 0.6, 1.0]
        self._motor_cmds = [
            (a * motor_force_max, b * motor_force_max) for a in levels for b in levels
        ]

        self.feature_names = [
            "x_normalized",
            "z_normalized",
            "roll_normalized",
            "x_dot_normalized",
            "z_dot_normalized",
            "roll_dot_normalized",
            "target_x_normalized",
            "target_z_normalized",
            "distance_to_target_normalized",
        ]

        self._rng = np.random.default_rng(seed)
        self._state = np.zeros(6)
        self._target = np.array([0.0, 2.0])
        self._step = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._state = np.array(
            [
                self._rng.uniform(-1, 1),
                self._rng.uniform(0, 1),
                self._rng.uniform(-0.1, 0.1),
                0.0,
                0.0,
                0.0,
            ]
        )
        self._target = np.array([self._rng.uniform(-2, 2), self._rng.uniform(1, 4)])
        self._step = 0
        return self._get_obs(), {}

    def step(self, action: int):
        self._step += 1
        F1, F2 = self._motor_cmds[int(action) % len(self._motor_cmds)]
        x, z, phi, xd, zd, phid = self._state

        T = F1 + F2
        tau = (F2 - F1) * self.arm_length

        x_ddot = (T / self.mass) * np.sin(phi)
        z_ddot = (T / self.mass) * np.cos(phi) - self.g
        phi_ddot = tau / self.I_xx

        x += xd * self.dt + 0.5 * x_ddot * self.dt**2
        z += zd * self.dt + 0.5 * z_ddot * self.dt**2
        phi += phid * self.dt + 0.5 * phi_ddot * self.dt**2
        xd += x_ddot * self.dt
        zd += z_ddot * self.dt
        phid += phi_ddot * self.dt

        phi = float(np.clip(phi, -np.pi / 3, np.pi / 3))
        self._state = np.array([x, z, phi, xd, zd, phid])

        dist = float(np.linalg.norm(np.array([x, z]) - self._target))
        reward = -dist / 5.0
        if dist < 0.1:
            reward += 5.0

        crashed = z < 0
        terminated = bool(dist < 0.1)
        truncated = self._step >= self.max_steps or crashed
        return (
            self._get_obs(),
            float(reward),
            terminated,
            truncated,
            {"pos": [x, z], "phi": phi, "target": self._target.tolist(), "distance": dist, "crashed": crashed},
        )

    def _get_obs(self) -> np.ndarray:
        x, z, phi, xd, zd, phid = self._state
        dist = float(np.linalg.norm(np.array([x, z]) - self._target))
        return np.clip(
            np.array(
                [
                    x / 5,
                    z / 5,
                    phi / np.pi,
                    xd / 5,
                    zd / 5,
                    phid / 5,
                    self._target[0] / 5,
                    self._target[1] / 5,
                    dist / 5,
                ],
                dtype=np.float32,
            ),
            -1.5,
            1.5,
        )
