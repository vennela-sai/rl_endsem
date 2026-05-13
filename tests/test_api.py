from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from k_llm_toc.app import create_app
from k_llm_toc.envs.env_builder import BuiltEnv, EnvBuilder


def _client() -> TestClient:
    return TestClient(create_app())


VALID_ENV_CODE = """
import numpy as np
import gymnasium as gym
from gymnasium import spaces

class WizardGeneratedEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)
        self._t = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._t = 0
        return self.observation_space.sample(), {}

    def step(self, action):
        self._t += 1
        obs = self.observation_space.sample()
        return obs, 1.0, True, False, {}
"""


def _wizard_spec() -> dict[str, Any]:
    return {
        "agent_description": "Control a cart balancing a pole at the intersection",
        "observations": [{"name": "angle", "type": "continuous", "low": -1.0, "high": 1.0}],
        "actions": {"type": "discrete", "n": 2},
        "success_description": "pole stays balanced",
        "failure_description": "pole falls off",
        "episode_length": 100,
        "n_agents": 2,
    }


def test_health_v2() -> None:
    c = _client()
    r = c.get("/api/health")
    j = r.json()
    assert j["status"] == "ok"
    assert j["data"]["version"] == "2.0.0"
    assert "wizard" in j["data"]["modes"]


def test_jobs_start_validation_error_status() -> None:
    c = _client()
    r = c.post("/api/jobs/start", json={"mode": "wizard"})
    assert r.status_code == 422
    body = r.json()
    assert body["status"] == "error"


def test_gymnasium_route_alias() -> None:
    c = _client()
    r = c.get("/api/envs/gymnasium")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_wizard_validate_ok() -> None:
    c = _client()
    r = c.post("/api/wizard/validate", json=_wizard_spec())
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok"
    assert j["data"]["valid"] is True
    assert j["data"]["n_obs"] == 1
    assert j["data"]["algorithm"] == "MAPPO"


def test_wizard_validate_missing_field_422() -> None:
    c = _client()
    bad = {**_wizard_spec()}
    del bad["observations"]
    r = c.post("/api/wizard/validate", json=bad)
    assert r.status_code == 422
    assert r.json()["status"] == "error"


def test_wizard_preview_env_mock_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    import gymnasium as gym

    def _fake_build(self: EnvBuilder, spec: Any, **_: Any) -> BuiltEnv:
        return BuiltEnv(
            env_type="wizard",
            make_env=lambda **__: gym.make("CartPole-v1"),
            feature_names=["f0"],
            domain_spec=None,
            num_agents=1,
            env_id="wizard_generated",
            source="wizard_generated",
            obs_dim=4,
            act_dim=2,
            generated_code=VALID_ENV_CODE,
            meta={
                "wizard_env_source": "llm_codegen",
                "codegen_retries": 0,
                "curated_env_id": None,
                "curated_domain": None,
                "env_notes": None,
                "install_hint": None,
            },
        )

    monkeypatch.setattr(EnvBuilder, "build_from_wizard", _fake_build)
    c = _client()
    r = c.post("/api/wizard/preview_env", json=_wizard_spec())
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok"
    assert j["data"]["valid"] is True
    assert j["data"]["env_source"] == "llm_codegen"
    assert j["data"]["obs_dim"] == 4
    assert j["data"]["act_dim"] == 2
    assert "WizardGeneratedEnv" in (j["data"]["preview_code"] or "")


def test_upload_env_file_valid() -> None:
    c = _client()
    files = {"file": ("env.py", VALID_ENV_CODE.encode(), "text/x-python")}
    r = c.post("/api/upload/env_file", files=files)
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok"
    assert j["data"]["validation"]["valid"] is True


def test_upload_env_file_banned_import() -> None:
    c = _client()
    bad = "import os\n" + VALID_ENV_CODE
    files = {"file": ("env.py", bad.encode(), "text/x-python")}
    r = c.post("/api/upload/env_file", files=files)
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok"
    assert j["data"]["validation"]["valid"] is False


def test_get_job_unknown_404() -> None:
    c = _client()
    r = c.get("/api/jobs/does-not-exist-job-id")
    assert r.status_code == 404
    assert r.json()["status"] == "error"


def test_list_runs_ok() -> None:
    c = _client()
    r = c.get("/api/runs")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok"
    assert isinstance(j["data"], list)


def test_bundle_unknown_run_404() -> None:
    c = _client()
    r = c.get("/api/runs/run_does_not_exist_zzzz/download/bundle")
    assert r.status_code == 404


def test_envs_preflight_cartpole() -> None:
    c = _client()
    r = c.post("/api/envs/preflight", json={"env_id": "CartPole-v1", "mode": "gym_id"})
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok"
    d = j["data"]
    assert d["ok"] is True
    assert d["obs_dim"] == 4
    assert d["act_dim"] == 2


def test_profiles_at_least_one() -> None:
    c = _client()
    r = c.get("/api/profiles")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok"
    assert len(j["data"]["profiles"]) >= 1
