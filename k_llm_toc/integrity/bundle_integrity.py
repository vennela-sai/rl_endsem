"""Tamper-evident bundle manifests for downloadable run artifacts."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_integrity_fingerprint(run_root: Path, *, run_id: str) -> dict[str, Any]:
    """Hash key artifacts under ``run_root``; output suitable for ``integrity_fingerprint.json``."""
    names = (
        "certification_report.json",
        "kllm_mapping.json",
        "metadata.json",
        "synthesis_fingerprint.json",
        "train_metrics.jsonl",
        "level_2_captum_attribution.json",
        "generated_env.py",
        "agent_runtime.py",
        "deployment_contract.json",
    )
    digests: dict[str, str] = {}
    for n in names:
        p = run_root / n
        if p.is_file():
            digests[n] = sha256_file(p)
    env_hash = digests.get("generated_env.py")
    return {
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "artifact_sha256": digests,
        "env_hash": env_hash,
        "bundle_schema_version": "kllm_integrity_v2",
    }


def write_integrity_fingerprint(run_root: Path, run_id: str) -> Path:
    payload = build_integrity_fingerprint(run_root, run_id=run_id)
    out = run_root / "integrity_fingerprint.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
