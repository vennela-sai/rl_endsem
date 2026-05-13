"""
Full end-to-end test: expert mode CartPole → train → certify → bundle download.
Uses fast_debug profile (short training).
No mocks — real training runs.

Under pytest, ``job_runner`` runs Gymnasium PPO training in a subprocess (see
``_train_gymnasium_subprocess_enabled``) so PyTorch autograd is not on a worker thread
inside Starlette's TestClient context (Windows-safe).
"""

from __future__ import annotations

import io
import json
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

from k_llm_toc.app import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def test_full_job_lifecycle_expert_cartpole(client):
    job_spec = {
        "mode": "expert",
        "expert_spec": {"mode": "gym_id", "value": "CartPole-v1"},
        "profile": "fast_debug",
    }
    r = client.post("/api/jobs/start", json=job_spec)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body.get("status") == "ok", body
    data = body["data"]
    job_id = data["job_id"]
    run_id = data["run_id"]

    deadline = time.time() + 300
    state = "QUEUED"
    while state not in ("DONE", "FAILED") and time.time() < deadline:
        time.sleep(3)
        jr = client.get(f"/api/jobs/{job_id}")
        assert jr.status_code == 200
        state = jr.json()["data"]["state"]
    assert state == "DONE", f"Job ended in state {state} — check log"

    mr = client.get(f"/api/runs/{run_id}/metrics")
    assert mr.status_code == 200
    metrics_payload = mr.json()["data"]
    assert metrics_payload["n_episodes"] > 0

    cr = client.get(f"/api/runs/{run_id}/certification")
    assert cr.status_code == 200
    cert = cr.json()["data"]
    assert cert["verdict"] in ("CERTIFIED", "CONDITIONAL", "INSUFFICIENT_DATA", "FAILED")
    assert isinstance(cert["human_explanation"], str)
    assert len(cert["human_explanation"]) > 20
    assert isinstance(cert["verdict_reason"], str)
    assert cert["total_episodes"] > 0

    mr2 = client.get(f"/api/runs/{run_id}/kllm_mapping")
    assert mr2.status_code == 200
    mapping = mr2.json()["data"]
    assert "pillars" in mapping
    for pillar in ("trigger", "bridge", "script", "proof"):
        assert pillar in mapping["pillars"], f"Missing pillar: {pillar}"
        assert "active" in mapping["pillars"][pillar]

    hr = client.get(f"/api/runs/{run_id}/certification/html")
    assert hr.status_code == 200
    assert "K-LLM-TOC" in hr.text
    assert cert["verdict"] in hr.text

    br = client.get(f"/api/runs/{run_id}/download/bundle")
    assert br.status_code == 200
    assert "zip" in br.headers.get("content-type", "")
    z = zipfile.ZipFile(io.BytesIO(br.content))
    names = z.namelist()
    assert "README.txt" in names, f"README.txt missing from bundle. Files: {names}"
    assert "kllm_mapping.json" in names
    assert "certification_report.json" in names
    readme = z.read("README.txt").decode()
    assert "K-LLM-TOC" in readme
    assert run_id in readme

    er = client.get(f"/api/jobs/{job_id}/events")
    assert er.status_code == 200
    events = er.json()["data"]["events"]
    assert len(events) > 0


def test_wizard_validate_endpoint(client):
    wizard_spec = {
        "agent_description": "A traffic light controller",
        "observations": [
            {"name": "queue_length", "type": "continuous", "low": 0, "high": 100, "n_values": 2}
        ],
        "actions": {"type": "discrete", "n": 4, "low": -1, "high": 1, "shape": [1]},
        "success_description": "Cars pass quickly",
        "failure_description": "Long queues form",
        "episode_length": 100,
        "n_agents": 2,
    }
    r = client.post("/api/wizard/validate", json=wizard_spec)
    assert r.status_code == 200
    assert r.json()["data"]["valid"] is True


def test_upload_env_file_valid(client):
    valid_env = """
import gymnasium as gym
import numpy as np

class SimpleEnv(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.step_count = 0
    def reset(self, seed=None, options=None):
        self.step_count = 0
        return np.zeros(2, dtype=np.float32), {}
    def step(self, action):
        self.step_count += 1
        obs = np.random.uniform(-1, 1, 2).astype(np.float32)
        reward = 1.0 if action == 0 else 0.0
        done = self.step_count >= 10
        return obs, reward, done, False, {}
"""
    r = client.post(
        "/api/upload/env_file",
        files={"file": ("simple_env.py", valid_env.encode(), "text/plain")},
    )
    assert r.status_code == 200
    assert r.json()["data"]["validation"]["valid"] is True


def test_preflight_cartpole(client):
    r = client.post("/api/envs/preflight", json={"env_id": "CartPole-v1", "mode": "gym_id"})
    assert r.status_code == 200
    d = r.json()["data"]
    assert d["ok"] is True
    assert d["obs_dim"] == 4
    assert d["act_dim"] == 2
