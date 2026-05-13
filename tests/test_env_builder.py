from __future__ import annotations

import pytest

from k_llm_toc.envs.env_codegen import EnvCodegenError
from k_llm_toc.envs.env_builder import EnvBuilder
from k_llm_toc.envs.env_router import EnvRouter
from k_llm_toc.models import ActionSpec, ExpertSpec, ObsField, WizardSpec


def test_expert_gym_cartpole_handle() -> None:
    be = EnvBuilder().build_from_expert(
        ExpertSpec(mode="gym_id", value="CartPole-v1"),
        {"seed": 0},
    )
    assert be.source == "gym_registry"
    assert be.obs_dim > 0
    assert be.act_dim > 0


def test_router_wizard_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_codegen(*_a: object, **_k: object) -> None:
        raise EnvCodegenError("test: force curated registry")

    monkeypatch.setattr("k_llm_toc.envs.env_builder.generate_env_code", _fail_codegen)
    w = WizardSpec(
        agent_description="multi-agent cooperative pursuit game with adversarial opponent",
        observations=[ObsField(name="x", type="continuous")],
        actions=ActionSpec(type="discrete", n=2),
        success_description="ok",
        failure_description="bad",
        episode_length=200,
        n_agents=2,
    )
    r = EnvRouter()
    h = r.route({"mode": "wizard", "wizard_spec": w.model_dump()})
    assert h.source == "pz_registry"
    assert h.env_type == "pettingzoo"
    assert "simple_adversary" in (h.env_id or "")
    assert (h.meta or {}).get("wizard_env_source") == "curated"
    assert h.obs_dim == 18
