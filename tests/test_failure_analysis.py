from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

from k_llm_toc.studio.failure_analysis import find_resume_checkpoint


def test_find_resume_checkpoint_prefers_last_json(tmp_path: Path) -> None:
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    art = tmp_path / "artifacts" / "runA"
    art.mkdir(parents=True)
    old = checkpoints / "runA_old.pt"
    new = checkpoints / "runA_new.pt"
    old.write_bytes(b"1")
    new.write_bytes(b"2")
    (art / "last_checkpoint.json").write_text(
        json.dumps({"path": str(new), "ts": "t"}),
        encoding="utf-8",
    )
    paths = SimpleNamespace(checkpoints_dir=checkpoints)
    found = find_resume_checkpoint(
        paths=paths, run_id="runA", spec={}, log_path=None, art=art
    )
    assert found == new


def test_find_resume_checkpoint_from_log_line(tmp_path: Path) -> None:
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    art = tmp_path / "artifacts" / "runB"
    art.mkdir(parents=True)
    ck = checkpoints / "runB_env_ppo.pt"
    ck.write_bytes(b"x")
    log = art / "studio_job.log"
    log.write_text("x\nTRAINING complete checkpoint=" + str(ck) + "\n", encoding="utf-8")
    paths = SimpleNamespace(checkpoints_dir=checkpoints)
    found = find_resume_checkpoint(
        paths=paths, run_id="runB", spec={}, log_path=log, art=art
    )
    assert found == ck


def test_find_resume_checkpoint_glob_by_run_id(tmp_path: Path) -> None:
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    art = tmp_path / "artifacts" / "runC"
    art.mkdir(parents=True)
    a = checkpoints / "runC_x.pt"
    b = checkpoints / "runC_y.pt"
    a.write_bytes(b"1")
    time.sleep(0.05)
    b.write_bytes(b"22")
    paths = SimpleNamespace(checkpoints_dir=checkpoints)
    found = find_resume_checkpoint(
        paths=paths, run_id="runC", spec={}, log_path=art / "missing.log", art=art
    )
    assert found == b
