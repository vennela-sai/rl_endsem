from __future__ import annotations

from k_llm_toc.app import create_app
from fastapi.testclient import TestClient


def _client() -> TestClient:
    return TestClient(create_app())


def test_health_envelope() -> None:
    c = _client()
    r = c.get("/api/health")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok"
    assert "pillars" in j["data"]


def test_runs_list_envelope() -> None:
    c = _client()
    r = c.get("/api/runs")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok"
    assert isinstance(j["data"], list)


def test_studio_templates_envelope() -> None:
    c = _client()
    r = c.get("/api/studio/templates")
    j = r.json()
    assert j["status"] == "ok"
    assert isinstance(j["data"], list)


def test_gymnasium_list_envelope() -> None:
    c = _client()
    r = c.get("/api/envs/gymnasium/list")
    j = r.json()
    assert j["status"] == "ok"
    assert "env_ids" in j["data"]


def test_gymnasium_catalog_only_ok_rows() -> None:
    """Explore UI requests only_ok so broken optional-dep envs are omitted."""
    c = _client()
    r = c.get("/api/envs/gymnasium", params={"limit": 30, "offset": 0, "only_ok": True})
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok"
    data = j["data"]
    assert data.get("only_ok") is True
    for row in data.get("envs") or []:
        assert row.get("preflight_status") == "ok"
        assert row.get("error") in (None, "")
    assert "next_scan_offset" in data
    assert "exhausted" in data


def test_studio_route_envelope() -> None:
    c = _client()
    r = c.post("/api/studio/route", json={"prompt": "train cartpole on Gymnasium"})
    j = r.json()
    assert j["status"] == "ok"
    assert "kllm_mapping" in j["data"]


def test_run_meta_missing_is_error_envelope() -> None:
    c = _client()
    r = c.get("/api/runs/__missing_run__/meta")
    assert r.status_code == 404
    j = r.json()
    assert j["status"] == "error"
    assert j["error_msg"]
