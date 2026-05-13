"""
Print a paste-ready evaluation snapshot for K-LLM-TOC (Markdown-style **bold**).

Reads real artifacts only — no fabricated metrics.

Usage:
  python scripts/export_kllm_toc_eval_snapshot.py --artifacts-dir artifacts/<run_id>
  python scripts/export_kllm_toc_eval_snapshot.py --metrics path/to/train_metrics.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from k_llm_toc.api.dashboard_analytics import build_training_analytics, read_level4_meta, read_level6_pac


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _load_json(p: Path) -> dict[str, Any] | None:
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts-dir", type=Path, default=None, help="Run artifact folder (contains train_metrics.jsonl)")
    ap.add_argument("--metrics", type=Path, default=None, help="Direct path to train_metrics.jsonl")
    args = ap.parse_args()

    if args.metrics:
        root = args.metrics.parent
        rows = _read_jsonl(args.metrics)
    elif args.artifacts_dir:
        root = Path(args.artifacts_dir)
        rows = _read_jsonl(root / "train_metrics.jsonl")
    else:
        raise SystemExit("Provide --artifacts-dir or --metrics")

    ta = build_training_analytics(rows)
    l6 = read_level6_pac(root) if root else None
    l4 = read_level4_meta(root) if root else None
    holdout = _load_json(root / "holdout_eval.json") if root else None
    cert = _load_json(root / "certification.json") or _load_json(root / "certification_report.json")
    inj = _load_json(root / "injection_manifest.json")

    lines: list[str] = []
    lines.append("## K-LLM-TOC -- empirical snapshot (paste into report / slides)")
    lines.append("")
    lines.append(
        "**Data sources:** `train_metrics.jsonl` (`record=update|episode|adv_action_rollout`), "
        "optional `holdout_eval.json`, `level_6_pac_eval.json`, `injection_manifest.json`, certification JSON."
    )
    lines.append("")
    lines.append("### Training analytics (from logged rows)")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(ta, indent=2, ensure_ascii=True))
    lines.append("```")
    lines.append("")
    if inj:
        lines.append("### Injection manifest")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(inj, indent=2, ensure_ascii=True))
        lines.append("```")
        lines.append("")
    if l4:
        lines.append("### Level-4 LLM meta")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(l4, indent=2, ensure_ascii=True))
        lines.append("```")
        lines.append("")
    if l6:
        lines.append("### Level-6 PAC / MARL eval")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(l6, indent=2, ensure_ascii=True))
        lines.append("```")
        lines.append("")
    if holdout:
        lines.append("### Holdout tactics library (GPR / SDI / PAC)")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(holdout, indent=2, ensure_ascii=True))
        lines.append("```")
        lines.append("")
    if cert:
        lines.append("### Certification")
        lines.append("")
        cert_s = json.dumps(cert, indent=2, ensure_ascii=True)
        if len(cert_s) > 12000:
            cert_s = cert_s[:12000] + "\n... (truncated for console)"
        lines.append("```json")
        lines.append(cert_s)
        lines.append("```")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
