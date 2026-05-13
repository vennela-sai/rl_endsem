from __future__ import annotations

import json
import time
from pathlib import Path

from k_llm_toc.studio.job_runner import start_platform_job


def test_cartpole_job_produces_core_artifacts(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("KLLM_TOC_CHECKPOINTS_DIR", str(tmp_path / "checkpoints"))
    (tmp_path / "checkpoints").mkdir(parents=True, exist_ok=True)

    job = start_platform_job(
        template_id="gymnasium_env",
        prompt="train cartpole",
        run_id="jr_unit_run",
        job_id="jr_unit_job",
        profile="fast_debug",
        total_env_steps=128,
        env_id="CartPole-v1",
    )
    assert job.thread is not None
    # Bridging (RAG + optional LLM) + inject + outer PPO can exceed 5m on slow or rate-limited hosts.
    deadline = time.time() + 900
    while job.thread.is_alive() and time.time() < deadline:
        job.thread.join(timeout=2.0)
    assert not job.thread.is_alive(), "job thread still running after deadline"
    assert job.state == "DONE"
    root = tmp_path / "artifacts" / "jr_unit_run"
    for name in (
        "train_metrics.jsonl",
        "kllm_mapping.json",
        "certification_report.json",
        "job_events.jsonl",
        "outer_loop_summary.json",
    ):
        assert (root / name).exists(), name
    ev = root / "job_events.jsonl"
    states = [json.loads(line)["state"] for line in ev.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert "BUILDING_ENV" in states
    assert "DONE" in states
