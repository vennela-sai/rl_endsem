from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from k_llm_toc.envs.env_codegen import EnvCodegenError
from k_llm_toc.envs.env_builder import EnvBuildError, EnvBuilder
from k_llm_toc.models import ActionSpec, ObsField, WizardSpec


def make_spec(desc: str = "balance a pole on a cart", **kwargs: object) -> WizardSpec:
    defaults: dict[str, object] = {
        "agent_description": desc,
        "observations": [ObsField(name="pos", type="continuous", low=-5, high=5, n_values=2)],
        "actions": ActionSpec(type="discrete", n=2, low=-1, high=1, shape=[1]),
        "success_description": "Pole upright",
        "failure_description": "Pole falls",
        "episode_length": 200,
        "n_agents": 2,
    }
    defaults.update(kwargs)
    return WizardSpec(**defaults)


VALID_SUPPLY_CHAIN_CODE = """
import gymnasium as gym
import numpy as np
class WizardGeneratedEnv(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-1,1,shape=(1,),dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self._s = 0
    def reset(self, seed=None, options=None):
        self._s = 0
        return np.zeros(1,dtype=np.float32), {}
    def step(self, a):
        self._s += 1
        r = 1.0 if a==1 else 0.0
        return np.zeros(1,dtype=np.float32), r, self._s>=10, False, {}
"""


def test_simple_adversary_description_uses_curated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wizard defaults use n_agents>=2; curated CartPole (n_agents=1) no longer fits."""
    def _force_codegen_fail(*_a: object, **_k: object) -> None:
        raise EnvCodegenError("test: force curated fallback")

    monkeypatch.setattr("k_llm_toc.envs.env_builder.generate_env_code", _force_codegen_fail)
    spec = make_spec("multi-agent cooperative pursuit with adversarial opponent")
    handle = EnvBuilder().build_from_wizard(spec)
    assert handle.source == "pz_registry"
    assert handle.env_type == "pettingzoo"
    assert handle.meta is not None
    assert handle.meta["wizard_env_source"] == "curated"
    assert handle.obs_dim == 18
    assert handle.generated_code is None


def test_unknown_description_uses_codegen() -> None:
    # Must not substring-match curated keywords (inventory uses "supply chain", "stock", etc.).
    spec = make_spec(
        "optimize bespoke alien trade negotiation simulator K9ZM_NO_CURATED with stochastic treaty breaches"
    )
    mock_chat = MagicMock(return_value=VALID_SUPPLY_CHAIN_CODE)
    with (
        patch("k_llm_toc.llm.aikipedia_client.load_aikipedia_config", return_value=object()),
        patch("k_llm_toc.llm.aikipedia_client.aikipedia_chat", mock_chat),
    ):
        handle = EnvBuilder().build_from_wizard(spec)
    assert handle.source == "wizard_generated"
    assert handle.meta is not None
    assert handle.meta["wizard_env_source"] == "llm_codegen"
    assert handle.generated_code is not None


def test_no_template_fallback() -> None:
    spec = make_spec("optimize a completely unknown novel domain XYZ123")
    mock_chat = MagicMock(return_value="class WizardGeneratedEnv: pass")
    with (
        patch("k_llm_toc.llm.aikipedia_client.load_aikipedia_config", return_value=object()),
        patch("k_llm_toc.llm.aikipedia_client.aikipedia_chat", mock_chat),
    ):
        with pytest.raises(EnvBuildError) as exc_info:
            EnvBuilder().build_from_wizard(spec)
    assert "Expert mode" in str(exc_info.value)


def test_traffic_description_uses_internal_env(monkeypatch: pytest.MonkeyPatch) -> None:
    def _force_codegen_fail(*_a: object, **_k: object) -> None:
        raise EnvCodegenError("test: force curated fallback")

    monkeypatch.setattr("k_llm_toc.envs.env_builder.generate_env_code", _force_codegen_fail)
    spec = make_spec("traffic light controller to minimize queue at intersection")
    handle = EnvBuilder().build_from_wizard(spec)
    assert handle.meta is not None
    assert handle.meta.get("curated_env_id") == "traffic_signal_queue_sim"


def test_handle_has_feature_names(monkeypatch: pytest.MonkeyPatch) -> None:
    def _force_codegen_fail(*_a: object, **_k: object) -> None:
        raise EnvCodegenError("test: force curated fallback")

    monkeypatch.setattr("k_llm_toc.envs.env_builder.generate_env_code", _force_codegen_fail)
    spec = make_spec("multi-agent cooperative pursuit game adversarial")
    handle = EnvBuilder().build_from_wizard(spec)
    assert len(handle.feature_names) == handle.obs_dim
