from __future__ import annotations

import json
from pathlib import Path

from k_llm_toc.studio.kllm_mapping import build_platform_kllm_mapping


def test_mapping_has_four_pillars(tmp_path: Path) -> None:
    m = build_platform_kllm_mapping(
        run_id="t1",
        user_prompt="",
        env_type="gymnasium",
        algorithm="PPO",
    )
    assert m["schema_version"] == "2.0"
    assert "pillars" in m
    assert set(m["pillars"].keys()) == {"trigger", "bridge", "script", "proof"}
    assert "env_resolution" in m["pillars"]["bridge"]
    assert m["pillars"]["bridge"]["env_resolution"] is None
    p = tmp_path / "kllm_mapping.json"
    p.write_text(json.dumps(m), encoding="utf-8")
    assert p.exists()


def test_bridge_env_resolution_from_pillars_context() -> None:
    er = {
        "method": "curated",
        "curated_env_id": "CartPole-v1",
        "curated_domain": "Classic Control",
        "codegen_retries": 0,
    }
    m = build_platform_kllm_mapping(
        run_id="t2",
        user_prompt="x",
        env_type="gymnasium",
        algorithm="PPO",
        pillars_context={"env_resolution": er},
    )
    assert m["pillars"]["bridge"]["env_resolution"] == er
