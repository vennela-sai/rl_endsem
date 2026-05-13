from __future__ import annotations

import json
from pathlib import Path

from k_llm_toc.config import load_paths


def list_run_summaries() -> list[dict[str, object]]:
    """Runs that have metadata.json or kllm_mapping.json, sorted by created_at desc."""
    root = load_paths().artifacts_dir
    if not root.exists():
        return []

    rows: list[tuple[float, dict[str, object]]] = []
    for p in root.iterdir():
        if not p.is_dir():
            continue
        meta_f = p / "metadata.json"
        km_f = p / "kllm_mapping.json"
        if not meta_f.exists() and not km_f.exists():
            continue

        run_id = p.name
        km: dict = {}
        if km_f.exists():
            try:
                km = json.loads(km_f.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                km = {}

        cert_path = p / "certification_report.json"
        verdict = None
        if cert_path.exists():
            try:
                cj = json.loads(cert_path.read_text(encoding="utf-8"))
                verdict = cj.get("verdict")
            except json.JSONDecodeError:
                verdict = None

        ck_meta = {}
        if meta_f.exists():
            try:
                ck_meta = json.loads(meta_f.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                ck_meta = {}

        created = km.get("job_created_at") or ""
        try:
            ts = (p / "kllm_mapping.json").stat().st_mtime if km_f.exists() else p.stat().st_mtime
        except OSError:
            ts = 0.0

        ck_path_str = str(ck_meta.get("checkpoint", ""))
        has_ck = bool(ck_path_str and Path(ck_path_str).exists()) or any(p.glob("*.pt"))
        has_cert = cert_path.exists() or (p / "certification_report.html").exists()

        env_description = str(
            km.get("env_description") or km.get("user_prompt") or ck_meta.get("env_id") or run_id
        )
        algorithm = str(km.get("algorithm") or ck_meta.get("algorithm") or "unknown")
        state = str(km.get("status") or ("DONE" if has_cert else "unknown"))

        rows.append(
            (
                -ts,
                {
                    "run_id": run_id,
                    "env_description": env_description,
                    "algorithm": algorithm,
                    "state": state,
                    "verdict": verdict,
                    "created_at": created or "",
                    "has_checkpoint": has_ck,
                    "has_certificate": has_cert,
                },
            )
        )

    rows.sort(key=lambda x: x[0])
    return [r[1] for r in rows]
