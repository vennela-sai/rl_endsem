from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces

from k_llm_toc.safety.policy_sandbox import validate_env_code_full


MINIMAL_ENV = """
import numpy as np
import gymnasium as gym
from gymnasium import spaces

class GeneratedTabularEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)
        self._t = 0
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._t = 0
        return self.observation_space.sample(), {}
    def step(self, action):
        self._t += 1
        obs = self.observation_space.sample()
        return obs, 0.0, self._t >= 5, False, {}
"""


def test_validate_env_code_minimal() -> None:
    vr = validate_env_code_full(MINIMAL_ENV)
    assert vr.valid and vr.runtime_test_passed
