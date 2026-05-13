from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path

import pytest

from k_llm_toc.app import create_app
from fastapi.testclient import TestClient

from k_llm_toc.studio.job_runner import start_platform_job


def _events(run_id: str, artifacts: Path) -> list[str]:
    p = artifacts / run_id / "job_events.jsonl"
    if not p.exists():
        return []
    states = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
            states.append(str(rec.get("state", "")))
        except json.JSONDecodeError:
            continue
    return states


def test_gym_job_fsm_includes_triggered_bridging_warm_start(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("KLLM_TOC_CHECKPOINTS_DIR", str(tmp_path / "checkpoints"))
    (tmp_path / "checkpoints").mkdir(parents=True, exist_ok=True)

    warm = tmp_path / "warm_dummy.pt"
    warm.write_bytes(b"\x00")

    job = start_platform_job(
        template_id="gymnasium_env",
        prompt="train cartpole smoke",
        run_id="fsm_test_run",
        job_id="fsm_test_job",
        profile="fast_debug",
        total_env_steps=256,
        env_id="CartPole-v1",
        warm_start_checkpoint=str(warm),
    )
    assert job.thread is not None
    job.thread.join(timeout=300)
    assert job.state == "DONE", getattr(job, "exit_message", None)

    states = _events(job.run_id, tmp_path / "artifacts")
    assert "TRIGGERED" in states
    assert "BRIDGING" in states
    assert "WARM_START" in states


def test_upload_zip_uses_async_storage(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("birds/a.jpg", b"\xff\xd8\xff\xd9")  # minimal jpeg-ish
    buf.seek(0)

    async def _run() -> dict:
        from k_llm_toc.upload.handlers import validate_and_store_zip_images

        return await validate_and_store_zip_images(buf.getvalue(), "{}")

    info = asyncio.run(_run())
    root = Path(info["path"])
    assert (root / "task_spec.json").is_file()


def test_upload_dataset_route_envelope() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("cls/x.jpg", b"\xff\xd8\xff\xd9")
    buf.seek(0)

    app = create_app()
    c = TestClient(app)
    files = {"file": ("ds.zip", buf.getvalue(), "application/zip")}
    r = c.post("/api/upload/dataset", files=files, data={"task_spec": "{}"})
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok"
    assert j["data"]["n_images"] >= 1
