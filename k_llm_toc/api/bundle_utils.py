from __future__ import annotations

import io
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def build_kllm_bundle_zip(*, run_id: str, art_root: Path) -> tuple[bytes, list[str]]:
    """
    Build bundle zip bytes; returns (zip_bytes, list of member paths included).
    README.txt is always included when any file exists.
    """
    root = art_root / run_id
    if not root.is_dir():
        raise FileNotFoundError("run directory missing")

    buf = io.BytesIO()
    included: list[str] = []
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")

    candidates = [
        ("model.pt", list(root.glob("*.pt"))[:1]),
        ("certification_report.html", [root / "certification_report.html"] if (root / "certification_report.html").exists() else []),
        ("certification_report.json", [root / "certification_report.json"] if (root / "certification_report.json").exists() else []),
        ("train_metrics.jsonl", [root / "train_metrics.jsonl"] if (root / "train_metrics.jsonl").exists() else []),
        ("kllm_mapping.json", [root / "kllm_mapping.json"] if (root / "kllm_mapping.json").exists() else []),
        ("generated_env.py", [root / "generated_env.py"] if (root / "generated_env.py").exists() else []),
        ("holdout_eval.json", [root / "holdout_eval.json"] if (root / "holdout_eval.json").exists() else []),
    ]

    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        any_file = False
        for arcname, paths in candidates:
            for p in paths:
                if p.is_file():
                    zf.write(p, arcname=arcname)
                    included.append(arcname)
                    any_file = True

        readme = f"""K-LLM-TOC Certified Model Bundle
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

To load your model:
    import torch
    policy = torch.load('model.pt', map_location='cpu')

For questions: https://github.com/your-repo/k-llm-toc
"""
        if any_file or True:
            zf.writestr("README.txt", readme)
            included.append("README.txt")

    if not any_file:
        raise ValueError("No artifacts found for this run")

    return buf.getvalue(), included
