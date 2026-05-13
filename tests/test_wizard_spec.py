from __future__ import annotations

import pytest
from pydantic import ValidationError

from k_llm_toc.models import ActionSpec, ExpertSpec, JobSpec, ObsField, WizardSpec


def test_wizard_spec_ok() -> None:
    w = WizardSpec(
        agent_description="control traffic lights",
        observations=[ObsField(name="queue", type="continuous", low=0, high=100)],
        actions=ActionSpec(type="discrete", n=4),
        success_description="short waits",
        failure_description="long queues",
        episode_length=100,
    )
    js = JobSpec(mode="wizard", wizard_spec=w)
    assert js.mode == "wizard"


def test_job_spec_requires_nested_spec() -> None:
    with pytest.raises(ValidationError):
        JobSpec(mode="wizard")


def test_expert_job_spec_with_task_context() -> None:
    es = ExpertSpec(
        mode="gym_id",
        value="Acrobot-v1",
        goal_description="Swing up fast",
        reward_shaping_intent="Bonus for upward tip velocity",
    )
    js = JobSpec(mode="expert", expert_spec=es)
    assert js.expert_spec is not None
    assert js.expert_spec.goal_description == "Swing up fast"


def test_expert_job_spec_robustness_mappo_fields() -> None:
    es = ExpertSpec(mode="gym_id", value="CartPole-v1")
    js = JobSpec(
        mode="expert",
        expert_spec=es,
        robustness_mappo_env_steps=1000,
        robustness_mappo_domain_id="posg_simple_adversary",
    )
    assert js.robustness_mappo_env_steps == 1000
    assert js.robustness_mappo_domain_id == "posg_simple_adversary"
