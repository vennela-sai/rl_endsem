from __future__ import annotations

from pathlib import Path

from k_llm_toc.envs.domain_adapter import DomainAdapter, mpe_adversary_adapter
from k_llm_toc.eval.sprt import SPRTConfig, sprt_bernoulli_failures
from k_llm_toc.integrity.bundle_integrity import build_integrity_fingerprint, write_integrity_fingerprint
from k_llm_toc.llm.synthesizer import compute_synthesis_fingerprint, safety_gate_tier


def test_synthesis_fingerprint_deterministic() -> None:
    a = compute_synthesis_fingerprint(
        rag_context="{}",
        system_prompt="sys",
        user_payload="u",
        model_id="m",
        synthesis_seed=42,
        temperature=0.0,
    )
    b = compute_synthesis_fingerprint(
        rag_context="{}",
        system_prompt="sys",
        user_payload="u",
        model_id="m",
        synthesis_seed=42,
        temperature=0.0,
    )
    assert a == b
    assert len(a) == 64


def test_safety_gate_mismatch() -> None:
    assert safety_gate_tier(observed_fingerprint="a", expected_fingerprint="b") == "EXPERIMENTAL_SYNTHESIS_MISMATCH"
    assert safety_gate_tier(observed_fingerprint="x", expected_fingerprint="x") == "CERTIFIED_PATH"


def test_domain_adapter_schema() -> None:
    ad = DomainAdapter.from_feature_names(
        env_family="gym", env_id="CartPole-v1", feature_names=["cart_pos", "cart_vel"]
    )
    s = ad.to_llm_schema()
    assert s["utl_version"] == "kllm_utl_v1"
    assert len(s["semantic_channels"]) == 2
    mpe = mpe_adversary_adapter()
    assert len(mpe.channels) >= 4


def test_integrity_manifest(tmp_path: Path) -> None:
    root = tmp_path / "run1"
    root.mkdir()
    (root / "metadata.json").write_text('{"x":1}', encoding="utf-8")
    p = write_integrity_fingerprint(root, "run1")
    assert p.is_file()
    data = build_integrity_fingerprint(root, run_id="run1")
    assert "artifact_sha256" in data
    assert "metadata.json" in data["artifact_sha256"]
    assert data.get("bundle_schema_version") == "kllm_integrity_v2"
    assert "env_hash" in data


def test_sprt_monotone() -> None:
    cfg = SPRTConfig()
    assert sprt_bernoulli_failures(n_trials=0, n_failures=0, cfg=cfg) == "continue"
    r = sprt_bernoulli_failures(n_trials=200, n_failures=80, cfg=cfg)
    assert r in ("continue", "accept_h0", "accept_h1")
