from __future__ import annotations

from k_llm_toc.studio.expert_env_risk_hints import hints_for_gym_id


def test_hints_acrobot_contains_timeout_note() -> None:
    h = hints_for_gym_id("Acrobot-v1")
    blob = " ".join(h)
    assert "500" in blob
    assert "timeout" in blob.lower() or "timestep" in blob.lower() or "−1" in blob or "-1" in blob


def test_hints_unknown_env_has_generic() -> None:
    h = hints_for_gym_id("UnknownCustomEnv-v0")
    assert len(h) >= 1
