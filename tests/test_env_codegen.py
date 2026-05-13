from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from k_llm_toc.envs.env_codegen import (
    EnvCodegenError,
    build_codegen_prompt,
    extract_python_code,
    generate_env_code,
    validate_codegen_basics,
)
from k_llm_toc.models import ActionSpec, ObsField, WizardSpec


def make_spec(**kwargs: object) -> WizardSpec:
    defaults: dict[str, object] = {
        "agent_description": "A cart that balances a pole",
        "observations": [
            ObsField(name="position", type="continuous", low=-5, high=5, n_values=2),
            ObsField(name="angle", type="continuous", low=-0.5, high=0.5, n_values=2),
        ],
        "actions": ActionSpec(type="discrete", n=2, low=-1, high=1, shape=[1]),
        "success_description": "Pole stays upright",
        "failure_description": "Pole falls more than 15 degrees",
        "episode_length": 200,
        "n_agents": 2,
    }
    defaults.update(kwargs)
    return WizardSpec(**defaults)


def test_build_prompt_contains_description() -> None:
    spec = make_spec()
    prompt = build_codegen_prompt(spec)
    assert "cart that balances a pole" in prompt
    assert "position" in prompt
    assert "WizardGeneratedEnv" in prompt
    assert "numpy.random" in prompt


def test_extract_python_strips_fences() -> None:
    raw = "```python\nclass Foo:\n    pass\n```"
    assert extract_python_code(raw) == "class Foo:\n    pass"


def test_validate_basics_missing_class() -> None:
    code = "def foo(): pass"
    errors = validate_codegen_basics(code)
    assert any("WizardGeneratedEnv" in e for e in errors)


def test_validate_basics_missing_step() -> None:
    code = """
import gymnasium as gym
class WizardGeneratedEnv(gym.Env):
    def __init__(self): pass
    def reset(self): return None, {}
"""
    errors = validate_codegen_basics(code)
    assert any("step" in e for e in errors)


def test_validate_basics_banned_import() -> None:
    code = """
import os
import gymnasium as gym
class WizardGeneratedEnv(gym.Env):
    def __init__(self): pass
    def reset(self): return None, {}
    def step(self, a): return None, 0, False, False, {}
"""
    errors = validate_codegen_basics(code)
    assert any("os" in e for e in errors)


def test_validate_basics_valid_code() -> None:
    code = """
import gymnasium as gym
import numpy as np
class WizardGeneratedEnv(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self._step = 0
        self._pos = 0.0
    def reset(self, seed=None, options=None):
        self._pos = 0.0
        self._step = 0
        return np.array([self._pos, 0.0], dtype=np.float32), {}
    def step(self, action):
        self._pos += 0.1 if action == 1 else -0.1
        reward = 1.0 if abs(self._pos) < 0.5 else -1.0
        self._step += 1
        done = self._step >= 200
        return np.array([self._pos, 0.0], dtype=np.float32), reward, done, False, {}
"""
    errors = validate_codegen_basics(code)
    assert errors == []


VALID_ENV_CODE = """
import gymnasium as gym
import numpy as np
class WizardGeneratedEnv(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self._step = 0
        self._pos = 0.0
    def reset(self, seed=None, options=None):
        self._pos = 0.0; self._step = 0
        return np.array([self._pos, 0.0], dtype=np.float32), {}
    def step(self, action):
        self._pos += 0.1 if action == 1 else -0.1
        reward = 1.0 if abs(self._pos) < 0.5 else -1.0
        self._step += 1
        return np.array([self._pos, 0.0], dtype=np.float32), reward, self._step>=200, False, {}
"""


def test_generate_env_code_uses_llm_and_validates() -> None:
    spec = make_spec()
    mock_chat = MagicMock(return_value=VALID_ENV_CODE)
    with (
        patch("k_llm_toc.llm.aikipedia_client.load_aikipedia_config", return_value=object()),
        patch("k_llm_toc.llm.aikipedia_client.aikipedia_chat", mock_chat),
    ):
        code, retries = generate_env_code(spec, max_retries=3)
    assert "WizardGeneratedEnv" in code
    assert retries == 0


def test_generate_env_code_retries_on_error() -> None:
    spec = make_spec()
    bad_code = "class WizardGeneratedEnv: pass  # missing methods"
    mock_chat = MagicMock(side_effect=[bad_code, bad_code, VALID_ENV_CODE])
    with (
        patch("k_llm_toc.llm.aikipedia_client.load_aikipedia_config", return_value=object()),
        patch("k_llm_toc.llm.aikipedia_client.aikipedia_chat", mock_chat),
    ):
        code, retries = generate_env_code(spec, max_retries=3)
    assert "WizardGeneratedEnv" in code
    assert retries == 2


def test_generate_env_code_fails_after_max_retries() -> None:
    spec = make_spec()
    mock_chat = MagicMock(return_value="class WizardGeneratedEnv: pass")
    with (
        patch("k_llm_toc.llm.aikipedia_client.load_aikipedia_config", return_value=object()),
        patch("k_llm_toc.llm.aikipedia_client.aikipedia_chat", mock_chat),
    ):
        with pytest.raises(EnvCodegenError):
            generate_env_code(spec, max_retries=2)
