from __future__ import annotations

from pathlib import Path

import pytest

from k_llm_toc.envs.auto_builder import (
    gate_auto_env_for_training,
    infer_schema_from_csv,
    synthesize_gym_env_source,
)
from k_llm_toc.llm.formal_verifier import verify_synthesized_env_contract


def test_infer_schema_and_formal_gate(tmp_path: Path) -> None:
    csvp = tmp_path / "log.csv"
    csvp.write_text("ts,speed,brake,reward\n0,10.0,0.0,1\n1,12.0,0.1,0\n2,9.0,0.0,1\n", encoding="utf-8")
    sch = infer_schema_from_csv(csvp, reward_column="reward", time_column="ts")
    assert len(sch.feature_columns) == 2
    code = synthesize_gym_env_source(sch, class_name="TrafficLogEnv")
    fc = verify_synthesized_env_contract(code)
    assert fc.ok, fc.errors


def test_full_sandbox_gate_passes(tmp_path: Path) -> None:
    csvp = tmp_path / "log.csv"
    csvp.write_text("ts,a,b\n0,1,2\n1,1.1,2.1\n2,0.9,1.9\n", encoding="utf-8")
    sch = infer_schema_from_csv(csvp)
    code = synthesize_gym_env_source(sch)
    vr = gate_auto_env_for_training(code)
    assert vr.valid and vr.runtime_test_passed, (vr.error, vr.ast_errors)


def test_certification_fails_on_env_tamper(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from k_llm_toc.eval import certification as cert_module
    from k_llm_toc.eval.certification import build_certification_report

    monkeypatch.setattr(cert_module, "_call_llm_for_explanation", lambda *a, **kw: "stub")
    monkeypatch.setattr("k_llm_toc.config.get_artifacts_dir", lambda: str(tmp_path))
    run = tmp_path / "tamper"
    run.mkdir(parents=True, exist_ok=True)
    env_py = run / "generated_env.py"
    env_py.write_text("# synthetic env\n", encoding="utf-8")
    h1 = __import__("hashlib").sha256(env_py.read_bytes()).hexdigest()
    env_py.write_text("# modified\n", encoding="utf-8")
    out = build_certification_report(
        run_id="tamper",
        metrics=dict(
            total_episodes=100,
            final_return_mean=50.0,
            final_return_std=5.0,
            empirical_failure_rate=0.1,
            hoeffding_upper_bound=0.25,
            pac_delta=0.05,
            n_eval_episodes=100,
            certified_env_sha256=h1,
        ),
        kllm_mapping={
            "pillars": {
                "trigger": {"active": False},
                "bridge": {"active": False},
                "script": {"active": False},
                "proof": {"active": True},
            }
        },
    )
    assert out["verdict"] == "FAILED"
    assert "integrity" in out["verdict_reason"].lower()


def test_factory_rotator() -> None:
    import torch

    from k_llm_toc.envs.factory import StochasticKeyRotator

    r = StochasticKeyRotator(32, n_secret=8, seed=7)
    z = torch.randn(4, 32)
    y = r(z)
    assert y.shape == z.shape
