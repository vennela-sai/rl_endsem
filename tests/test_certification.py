"""Tests for CertificationReport v2."""

from __future__ import annotations

import json
import os

import pytest

from k_llm_toc.eval import certification as cert_module
from k_llm_toc.eval.certification import CertificationReport, build_certification_report

@pytest.fixture(autouse=True)
def _stub_llm_explanation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cert_module,
        "_call_llm_for_explanation",
        lambda s, u: "Stub explanation for automated tests.",
    )


MINIMAL_MAPPING = {
    "pillars": {
        "trigger": {"active": False, "description": "no adversary", "events": []},
        "bridge": {"active": False, "description": "no adversary"},
        "script": {"active": False, "description": "no adversary"},
        "proof": {"active": True, "description": "PAC eval run"},
    }
}


def make_report(**overrides: object) -> CertificationReport:
    defaults = dict(
        run_id="test-run-001",
        env_description="CartPole balance task",
        env_source="gym_registry",
        algorithm="PPO",
        n_agents=1,
        created_at="2025-01-01T00:00:00+00:00",
        total_episodes=500,
        final_return_mean=180.0,
        final_return_std=20.0,
        convergence_episode=300,
        zsc=None,
        sdi=None,
        regret_mean=None,
        regret_max=None,
        empirical_failure_rate=0.05,
        hoeffding_upper_bound=0.15,
        pac_delta=0.05,
        n_eval_episodes=100,
        pac_warning=None,
        n_injections=0,
        sawtooth_recovery_steps=None,
        kllm_mapping=MINIMAL_MAPPING,
    )
    defaults.update(overrides)
    return CertificationReport(**defaults)


def test_verdict_certified_single_agent() -> None:
    r = make_report(
        hoeffding_upper_bound=0.15,
        final_return_mean=180.0,
        n_eval_episodes=100,
        zsc=None,
        sdi=None,
    )
    assert r.verdict == "CERTIFIED"


def test_verdict_certified_marl() -> None:
    r = make_report(
        n_agents=2,
        hoeffding_upper_bound=0.15,
        final_return_mean=180.0,
        n_eval_episodes=100,
        zsc=0.75,
        sdi=0.30,
    )
    assert r.verdict == "CERTIFIED"


def test_verdict_conditional() -> None:
    r = make_report(
        hoeffding_upper_bound=0.40,
        final_return_mean=50.0,
        n_eval_episodes=100,
        zsc=None,
        sdi=None,
    )
    assert r.verdict == "CONDITIONAL"


def test_verdict_conditional_marl_low_zsc() -> None:
    r = make_report(
        n_agents=2,
        hoeffding_upper_bound=0.20,
        final_return_mean=50.0,
        n_eval_episodes=100,
        zsc=0.40,
        sdi=0.25,
    )
    assert r.verdict == "CONDITIONAL"


def test_verdict_insufficient_data() -> None:
    r = make_report(
        n_eval_episodes=10,
        hoeffding_upper_bound=0.10,
        final_return_mean=180.0,
    )
    assert r.verdict == "INSUFFICIENT_DATA"


def test_verdict_failed_nonpositive_return() -> None:
    r = make_report(final_return_mean=-5.0, n_eval_episodes=100, hoeffding_upper_bound=0.10)
    assert r.verdict == "FAILED"


def test_verdict_failed_high_pac_bound() -> None:
    r = make_report(hoeffding_upper_bound=0.55, final_return_mean=100.0, n_eval_episodes=100)
    assert r.verdict == "FAILED"


def test_verdict_certified_single_agent_zsc_sdi_none_only_pac_return() -> None:
    r = make_report(
        hoeffding_upper_bound=0.15,
        final_return_mean=50.0,
        n_eval_episodes=100,
        zsc=None,
        sdi=None,
    )
    assert r.verdict == "CERTIFIED"


def test_to_json_contains_required_fields() -> None:
    r = make_report()
    j = json.loads(r.to_json())
    for key in (
        "run_id",
        "verdict",
        "verdict_reason",
        "human_explanation",
        "final_return_mean",
        "hoeffding_upper_bound",
        "n_eval_episodes",
    ):
        assert key in j, f"Missing key: {key}"


def test_to_json_writes_file(tmp_path: pytest.TempPathFactory) -> None:
    r = make_report()
    path = str(tmp_path / "cert.json")
    r.to_json(path=path)
    assert os.path.exists(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    assert data["run_id"] == "test-run-001"


def test_to_html_contains_verdict_and_branding() -> None:
    r = make_report()
    html = r.to_html()
    assert "CERTIFIED" in html
    assert "K-LLM-TOC" in html
    assert "CartPole balance task" in html


def test_human_explanation_fallback_on_lm_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cert_module,
        "_call_llm_for_explanation",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no llm")),
    )
    r = make_report()
    assert len(r.human_explanation) > 20


def test_build_certification_report_alias(tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("k_llm_toc.config.get_artifacts_dir", lambda: str(tmp_path))
    result = build_certification_report(
        run_id="alias-test",
        metrics=dict(
            total_episodes=100,
            final_return_mean=50.0,
            final_return_std=5.0,
            empirical_failure_rate=0.1,
            hoeffding_upper_bound=0.25,
            pac_delta=0.05,
            n_eval_episodes=100,
        ),
        kllm_mapping=MINIMAL_MAPPING,
        env_description="test env",
        env_source="gym_registry",
        algorithm="PPO",
        n_agents=1,
    )
    assert result["verdict"] in ("CERTIFIED", "CONDITIONAL", "FAILED", "INSUFFICIENT_DATA")
    assert os.path.exists(tmp_path / "alias-test" / "certification_report.json")
    assert os.path.exists(tmp_path / "alias-test" / "certification_report.html")


def test_roundtrip_json_read_back(tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cert_module, "_call_llm_for_explanation", lambda *a, **kw: "stub")
    monkeypatch.setattr("k_llm_toc.config.get_artifacts_dir", lambda: str(tmp_path))
    d1 = build_certification_report(
        run_id="rt",
        metrics=dict(
            total_episodes=40,
            final_return_mean=10.0,
            final_return_std=1.0,
            empirical_failure_rate=0.05,
            hoeffding_upper_bound=0.2,
            pac_delta=0.05,
            n_eval_episodes=40,
        ),
        kllm_mapping=MINIMAL_MAPPING,
        env_description="e",
        algorithm="PPO",
        n_agents=1,
    )
    p = tmp_path / "rt" / "certification_report.json"
    d2 = json.loads(p.read_text(encoding="utf-8"))
    assert d2["run_id"] == d1["run_id"]
    assert d2["verdict"] == d1["verdict"]
