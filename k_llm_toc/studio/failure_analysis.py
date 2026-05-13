"""Persist studio job spec, discover resume checkpoints, and optional LLM failure summaries."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from k_llm_toc.llm.aikipedia_client import aikipedia_chat, load_aikipedia_config


def _iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_studio_job_spec(art: Path, job: Any) -> None:
    snap = {
        "run_id": job.run_id,
        "job_id": job.job_id,
        "prompt": job.prompt,
        "spec": json.loads(json.dumps(job.spec, default=str)),
        "saved_at": _iso(),
    }
    (art / "studio_job_spec.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")


def write_last_checkpoint(art: Path, checkpoint_path: str) -> None:
    rec = {"path": str(checkpoint_path), "ts": _iso()}
    (art / "last_checkpoint.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")


def find_resume_checkpoint(
    *,
    paths: Any,
    run_id: str,
    spec: dict[str, Any],
    log_path: Path | None,
    art: Path | None = None,
) -> Path | None:
    cdir = paths.checkpoints_dir

    if art is not None:
        hint = art / "last_checkpoint.json"
        if hint.is_file():
            try:
                data = json.loads(hint.read_text(encoding="utf-8"))
                p = Path(str(data.get("path") or ""))
                if p.is_file():
                    return p
                alt = cdir / p.name
                if alt.is_file():
                    return alt
            except (json.JSONDecodeError, OSError, TypeError):
                pass

    if log_path and log_path.is_file():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        for line in reversed(text.splitlines()):
            if "TRAINING complete checkpoint=" in line:
                tail = line.split("TRAINING complete checkpoint=", 1)[1].strip()
                if not tail:
                    continue
                p = Path(tail)
                if p.is_file():
                    return p
                alt = cdir / p.name
                if alt.is_file():
                    return alt

    candidates: list[Path] = [p for p in cdir.glob(f"{run_id}_*.pt") if p.is_file()]

    named = spec.get("checkpoint_name")
    if named:
        cp = Path(str(named))
        if cp.is_file():
            candidates.append(cp)
        else:
            alt = cdir / cp.name
            if alt.is_file():
                candidates.append(alt)

    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def llm_summarize_failure(
    *,
    exit_message: str,
    log_tail: str,
    model: str = "qwen/qwen-2.5-coder-32b-instruct",
) -> tuple[bool, str | None, str | None]:
    system = (
        "You summarize ML/RL training pipeline failures for developers. "
        "Reply with 2-4 short bullet lines (each starting with '- '), plain text, no JSON."
    )
    user = f"Exit error:\n{exit_message[:4000]}\n\nLog tail:\n{log_tail[-12000:]}"
    try:
        cfg = load_aikipedia_config()
        raw = aikipedia_chat(
            cfg=cfg,
            system=system,
            user=user,
            model=model,
            temperature=0.2,
            max_message_chars=14000,
            retries=2,
        )
        return True, (raw or "").strip()[:8000], None
    except Exception as e:  # noqa: BLE001
        return False, None, f"{type(e).__name__}: {e}"


def persist_failure_artifacts(
    *,
    job: Any,
    paths: Any,
    art: Path,
    exit_message: str,
) -> dict[str, Any]:
    log_path = art / "studio_job.log"
    log_tail = ""
    if log_path.is_file():
        log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:]

    ckpt = find_resume_checkpoint(
        paths=paths, run_id=job.run_id, spec=job.spec or {}, log_path=log_path, art=art
    )
    model = str((job.spec or {}).get("llm_model") or "qwen/qwen-2.5-coder-32b-instruct")
    skip_llm = str(exit_message).strip().lower() in ("cancelled", "user_cancelled")
    if skip_llm:
        llm_ok, summary, llm_err = False, None, "skipped (cancelled)"
    else:
        llm_ok, summary, llm_err = llm_summarize_failure(exit_message=exit_message, log_tail=log_tail, model=model)

    analysis = {
        "ts": _iso(),
        "run_id": job.run_id,
        "job_id": job.job_id,
        "exit_message": exit_message[:8000],
        "likely_cause": summary,
        "llm_ok": llm_ok,
        "llm_error": llm_err,
        "resume_checkpoint": str(ckpt.resolve()) if ckpt and ckpt.is_file() else None,
    }
    (art / "failure_analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    return analysis
