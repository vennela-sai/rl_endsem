from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from k_llm_toc.envs.env_builder import EnvBuilder
from k_llm_toc.envs.env_codegen import EnvCodegenError
from k_llm_toc.envs.parallel_env_codegen import (
    build_parallel_codegen_prompt,
    generate_parallel_env_code,
    validate_parallel_codegen_basics,
)
from k_llm_toc.llm.formal_verifier import verify_synthesized_parallel_env_contract
from k_llm_toc.models import ActionSpec, ObsField, WizardSpec
from k_llm_toc.safety.policy_sandbox import validate_parallel_env_code_full

MINIMAL_VALID_PARALLEL = """
import numpy as np
from gymnasium import spaces
from pettingzoo.utils.env import ParallelEnv

POSS = ("agent_0", "agent_1", "adversary_0")


class WizardGeneratedParallelEnv(ParallelEnv):
    metadata = {}

    def __init__(self, max_cycles=25, **kwargs):
        super().__init__()
        self.max_cycles = int(max_cycles)
        self.possible_agents = list(POSS)
        self.agents = []
        self._cycle = 0
        self._rng = np.random.default_rng(0)
        self._state = np.zeros(8, dtype=np.float32)

    @property
    def feature_names(self):
        return [
            "self_vel_x", "self_vel_y", "self_pos_x", "self_pos_y",
            "lm0_rel_x", "lm0_rel_y", "lm1_rel_x", "lm1_rel_y",
            "teammate_rel_x", "teammate_rel_y", "adv_rel_x", "adv_rel_y",
            "teammate_rel_vel_x", "teammate_rel_vel_y", "adv_rel_vel_x", "adv_rel_vel_y",
            "goal_is_lm0", "goal_is_lm1",
        ]

    def observation_space(self, agent):
        d = 18 if agent != "adversary_0" else 16
        return spaces.Box(low=-np.inf, high=np.inf, shape=(d,), dtype=np.float32)

    def action_space(self, agent):
        return spaces.Discrete(5)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.agents = list(POSS)
        self._cycle = 0
        self._state = self._rng.normal(size=8).astype(np.float32)
        return {a: self._obs(a) for a in self.agents}, {a: {} for a in self.agents}

    def _obs(self, agent):
        if agent == "adversary_0":
            v = np.concatenate([self._state, np.zeros(6, dtype=np.float32)])
            return np.concatenate([v, np.zeros(2, dtype=np.float32)]).astype(np.float32)
        return np.concatenate([self._state, np.zeros(10, dtype=np.float32)]).astype(np.float32)

    def step(self, actions):
        self._cycle += 1
        self._state += 0.01 * self._rng.normal(size=self._state.shape).astype(np.float32)
        obs = {a: self._obs(a) for a in self.agents}
        rew = {a: float(np.linalg.norm(self._state)) * 0.001 for a in self.agents}
        done = self._cycle >= self.max_cycles
        term = {a: False for a in self.agents}
        trunc = {a: done for a in self.agents}
        infos = {a: {} for a in self.agents}
        return obs, rew, term, trunc, infos

    def validate_dynamics(self):
        o, _ = self.reset(seed=1)
        assert o["agent_0"].shape == (18,)
        assert o["adversary_0"].shape == (16,)
        self.step({a: 0 for a in POSS})

    def render(self):
        return None

    def close(self):
        pass
"""


def make_spec(**kwargs: object) -> WizardSpec:
    defaults: dict[str, object] = {
        "agent_description": "Two teammates and an adversary in a 2D plane",
        "observations": [ObsField(name="x", type="continuous")],
        "actions": ActionSpec(type="discrete", n=5),
        "success_description": "Good agents maximize return",
        "failure_description": "Episode truncates at horizon",
        "episode_length": 200,
        "n_agents": 2,
    }
    defaults.update(kwargs)
    return WizardSpec(**defaults)


def test_build_parallel_prompt_contract() -> None:
    p = build_parallel_codegen_prompt(make_spec())
    assert "WizardGeneratedParallelEnv" in p
    assert "18" in p and "16" in p
    assert "ParallelEnv" in p


def test_validate_parallel_basics_ok() -> None:
    assert validate_parallel_codegen_basics(MINIMAL_VALID_PARALLEL) == []


def test_formal_and_runtime_parallel_env() -> None:
    fc = verify_synthesized_parallel_env_contract(MINIMAL_VALID_PARALLEL)
    assert fc.ok, fc.errors
    vr = validate_parallel_env_code_full(MINIMAL_VALID_PARALLEL, run_validate_dynamics=False)
    assert vr.valid and vr.runtime_test_passed, (vr.error, vr.ast_errors)


def test_generate_parallel_env_code_mock() -> None:
    spec = make_spec()
    mock_chat = MagicMock(return_value=MINIMAL_VALID_PARALLEL)
    with (
        patch("k_llm_toc.llm.aikipedia_client.load_aikipedia_config", return_value=object()),
        patch("k_llm_toc.llm.aikipedia_client.aikipedia_chat", mock_chat),
    ):
        code, retries = generate_parallel_env_code(spec, max_retries=2)
    assert "WizardGeneratedParallelEnv" in code
    assert retries == 0


def test_env_builder_parallel_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_gym(*_a: object, **_k: object) -> None:
        raise EnvCodegenError("skip gym")

    monkeypatch.setattr("k_llm_toc.envs.env_builder.generate_env_code", _fail_gym)
    monkeypatch.setattr(
        "k_llm_toc.envs.env_builder.generate_parallel_env_code",
        lambda *a, **k: (MINIMAL_VALID_PARALLEL, 0),
    )
    w = make_spec(agent_description="unique non matching curated xyz12345")
    monkeypatch.setattr(
        "k_llm_toc.envs.env_builder.list_curated_matches",
        lambda *a, **k: [],
    )
    be = EnvBuilder().build_from_wizard(w)
    assert be.env_type == "pettingzoo"
    assert be.source == "wizard_generated_parallel"
    assert be.obs_dim == 18 and be.act_dim == 5
    env = be.make_env(max_cycles=5)
    try:
        o, _ = env.reset(seed=0)
        assert o["agent_0"].shape == (18,)
        assert o["adversary_0"].shape == (16,)
    finally:
        env.close()
