from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from k_llm_toc.api.deployment_shim import ensure_deployment_shims
from k_llm_toc.config import load_paths
from k_llm_toc.integrity.bundle_integrity import write_integrity_fingerprint


README_TEMPLATE = """K-LLM-TOC Certified Model Bundle
Run ID: {run_id}
Generated: {ts}

Files in this bundle:
- model.pt: Trained RL model weights (PyTorch)
- certification_report.html: Open in a browser to view your full certification
- certification_report.json: Machine-readable certification data
- train_metrics.jsonl: Episode-by-episode training metrics
- kllm_mapping.json: K-LLM-TOC pillar trace for this run
- generated_env.py: The environment code used for training (if wizard-generated)
- holdout_eval.json: Holdout evaluation results across tactics
- integrity_fingerprint.json: SHA-256 manifest of bundled artifacts (tamper-evident); includes env_hash when custom env present
- agent_runtime.py: Fail-closed action guard (reads deployment_contract.json)
- deployment_contract.json: Discrete action bounds and forbidden actions for runtime enforcement

To load your model:
    import torch
    policy = torch.load('model.pt', map_location='cpu')

For questions: https://github.com/your-repo/k-llm-toc
"""


def bundle_paths_for_run(run_id: str) -> tuple[Path, list[tuple[str, Path]]]:
    """Return (run_root, list of (arcname, path)) for files that exist."""
    root = load_paths().artifacts_dir / run_id
    if not root.is_dir():
        return root, []

    pairs: list[tuple[str, Path]] = []

    # model.pt from glob or metadata checkpoint name
    for p in root.glob("*.pt"):
        pairs.append(("model.pt", p))
        break
    meta = root / "metadata.json"
    if meta.exists():
        try:
            m = json.loads(meta.read_text(encoding="utf-8"))
            ck = Path(str(m.get("checkpoint", "")))
            if ck.is_file() and not any(a == "model.pt" for a, _ in pairs):
                pairs.append(("model.pt", ck))
        except json.JSONDecodeError:
            pass

    for name, fname in (
        ("certification_report.html", "certification_report.html"),
        ("certification_report.json", "certification_report.json"),
        ("train_metrics.jsonl", "train_metrics.jsonl"),
        ("kllm_mapping.json", "kllm_mapping.json"),
        ("generated_env.py", "generated_env.py"),
        ("holdout_eval.json", "holdout_eval.json"),
        ("synthesis_fingerprint.json", "synthesis_fingerprint.json"),
        ("domain_semantic_mapping.json", "domain_semantic_mapping.json"),
        ("integrity_fingerprint.json", "integrity_fingerprint.json"),
        ("agent_runtime.py", "agent_runtime.py"),
        ("deployment_contract.json", "deployment_contract.json"),
    ):
        p = root / fname
        if p.is_file():
            pairs.append((name, p))

    return root, pairs


def build_bundle_zip_bytes(run_id: str) -> tuple[bytes | None, str | None]:
    """
    Returns (zip_bytes, error_msg).
    error_msg set if run dir missing or no artifact files at all (README always included).
    """
    root, pairs = bundle_paths_for_run(run_id)
    if not root.is_dir():
        return None, "run not found"

    if not pairs:
        return None, "No artifacts found for this run"

    try:
        ensure_deployment_shims(root)
        for arc, fname in (
            ("agent_runtime.py", "agent_runtime.py"),
            ("deployment_contract.json", "deployment_contract.json"),
        ):
            p = root / fname
            if p.is_file() and not any(a == arc for a, _ in pairs):
                pairs.append((arc, p))
    except OSError:
        pass

    try:
        write_integrity_fingerprint(root, run_id)
        integ = root / "integrity_fingerprint.json"
        if integ.is_file() and not any(a == "integrity_fingerprint.json" for a, _ in pairs):
            pairs.append(("integrity_fingerprint.json", integ))
    except OSError:
        pass

    buf = io.BytesIO()
    ts = datetime.now(timezone.utc).isoformat()
    readme = README_TEMPLATE.format(run_id=run_id, ts=ts)

    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.txt", readme)
        for arc, p in pairs:
            zf.write(p, arcname=arc)

    return buf.getvalue(), None
