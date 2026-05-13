"""
Dream-platform certification artifact writer (GPR + Hoeffding PAC + pipeline honesty gates).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal


@dataclass
class Certificate:
    verdict: Literal["CERTIFIED_FULL", "CERTIFIED_PARTIAL", "UNCERTIFIED"]
    certified: bool
    gpr: float
    empirical_failure_rate: float
    hoeffding_epsilon: float
    hoeffding_upper_bound: float
    n_eval_episodes: int
    delta: float
    zsc: float
    sdi: float
    regret_mean: float
    diagnostic_ran: bool
    diagnostic_level_reached: int
    llm_adversary_tested: bool
    warnings: list[str]
    limitations: list[str]
    verdict_reason: str
    plain_english: str
    run_id: str
    certified_at: float


def certify(run_id: str, artifact_dir: str, delta: float = 0.05) -> Certificate:
    artifact_path = Path(artifact_dir)
    warnings: list[str] = []
    limitations: list[str] = []

    tm_path = artifact_path / "train_metrics.jsonl"
    train_metrics = _read_jsonl_last(tm_path)
    if not train_metrics:
        return _uncertified(run_id, "Training metrics file missing or empty.", warnings, limitations)

    holdout_path = artifact_path / "holdout_eval.json"
    if not holdout_path.exists():
        return _uncertified(run_id, "Holdout evaluation was not run.", warnings, limitations)

    holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
    gpr = float(holdout.get("gpr", 0.0))
    zsc = float(holdout.get("zsc", holdout.get("ZSC", 0.0)) or 0.0)
    sdi = float(holdout.get("sdi", holdout.get("SDI", 0.0)) or 0.0)
    regret = float(holdout.get("regret_mean", holdout.get("regret", 0.0)) or 0.0)
    n = int(holdout.get("n_episodes", holdout.get("n_eval_episodes", 0)) or 0)

    if n < 30:
        warnings.append(
            f"Only {n} evaluation episodes used. Minimum 30 recommended for reliable PAC bound."
        )

    if n == 0:
        return _uncertified(run_id, "n_episodes=0 in holdout eval. Cannot compute PAC bound.", warnings, limitations)

    empirical_failure = 1.0 - gpr
    hoeffding_eps = math.sqrt(math.log(1.0 / delta) / (2.0 * n))
    upper_bound = min(1.0, empirical_failure + hoeffding_eps)

    pipeline_path = artifact_path / "pipeline_output.json"
    diagnostic_ran = False
    level_reached = 0
    llm_tested = False
    if pipeline_path.exists():
        pipeline = json.loads(pipeline_path.read_text(encoding="utf-8"))
        diagnostic_ran = bool(pipeline.get("diagnostic_triggered", False))
        level_reached = int(pipeline.get("level_reached", 0))
        llm_tested = bool(pipeline.get("llm_adversary_validated", False))

    if not diagnostic_ran:
        warnings.append(
            "K-LLM-TOC diagnostic pipeline flag missing or false — certification uses holdout metrics only."
        )

    if gpr >= 0.85 and upper_bound <= 0.30 and n >= 50:
        verdict: Literal["CERTIFIED_FULL", "CERTIFIED_PARTIAL", "UNCERTIFIED"] = "CERTIFIED_FULL"
        certified = True
        reason = (
            f"GPR={gpr:.1%} ≥ 85%, PAC upper bound={upper_bound:.1%} ≤ 30%, n={n} ≥ 50 episodes."
        )
    elif gpr >= 0.65 and upper_bound <= 0.50 and n >= 30:
        verdict = "CERTIFIED_PARTIAL"
        certified = True
        reason = (
            f"GPR={gpr:.1%} ≥ 65%, PAC upper bound={upper_bound:.1%} ≤ 50%, n={n} ≥ 30 episodes."
        )
    else:
        verdict = "UNCERTIFIED"
        certified = False
        reason = (
            f"GPR={gpr:.1%} or PAC upper bound={upper_bound:.1%} below thresholds, or n={n} < 30."
        )
        warnings.append(reason)

    plain = _make_plain_english(
        verdict,
        gpr,
        empirical_failure,
        hoeffding_eps,
        upper_bound,
        n,
        delta,
        zsc,
        sdi,
        regret,
        diagnostic_ran,
        level_reached,
        llm_tested,
        warnings,
        limitations,
    )

    cert = Certificate(
        verdict=verdict,
        certified=certified,
        gpr=gpr,
        empirical_failure_rate=empirical_failure,
        hoeffding_epsilon=hoeffding_eps,
        hoeffding_upper_bound=upper_bound,
        n_eval_episodes=n,
        delta=delta,
        zsc=zsc,
        sdi=sdi,
        regret_mean=regret,
        diagnostic_ran=diagnostic_ran,
        diagnostic_level_reached=level_reached,
        llm_adversary_tested=llm_tested,
        warnings=warnings,
        limitations=limitations,
        verdict_reason=reason,
        plain_english=plain,
        run_id=run_id,
        certified_at=time.time(),
    )

    cert_dict = asdict(cert)
    (artifact_path / "certification.json").write_text(json.dumps(cert_dict, indent=2), encoding="utf-8")
    (artifact_path / "certification.txt").write_text(plain, encoding="utf-8")
    return cert


def _make_plain_english(
    verdict: str,
    gpr: float,
    emp_fail: float,
    eps: float,
    upper: float,
    n: int,
    delta: float,
    zsc: float,
    sdi: float,
    regret: float,
    diag_ran: bool,
    level: int,
    llm_tested: bool,
    warnings: list[str],
    limitations: list[str],
) -> str:
    lines: list[str] = []
    badge = {
        "CERTIFIED_FULL": "FULLY CERTIFIED",
        "CERTIFIED_PARTIAL": "PARTIALLY CERTIFIED",
        "UNCERTIFIED": "NOT CERTIFIED",
    }.get(verdict, verdict)
    lines.append(badge)
    lines.append("")
    lines.append("=== HOW WELL DID IT TRAIN? ===")
    lines.append(f"  Success rate in testing:  {gpr:.1%}  (Goal Protection Rate)")
    lines.append(f"  Your agent succeeded in about {gpr:.1%} of the {n} test scenarios.")
    lines.append("")
    lines.append("=== MATHEMATICAL GUARANTEE ===")
    lines.append(f"  We ran {n} test episodes.")
    lines.append(f"  Observed failure rate:     {emp_fail:.1%}")
    lines.append(
        f"  Statistical margin:        +/-{eps:.1%}  (Hoeffding bound, {(1 - delta) * 100:.0f}% confidence)"
    )
    lines.append(
        f"  GUARANTEE: With {(1 - delta) * 100:.0f}% confidence, true failure rate is <= {upper:.1%}"
    )
    lines.append("")
    lines.append("=== HOW WAS THIS TESTED? ===")
    if diag_ran:
        lines.append(f"  K-LLM-TOC diagnostic pipeline ran (level {level}).")
        if llm_tested:
            lines.append("  AI adversary synthesis validated in sandbox.")
        else:
            lines.append("  AI adversary path incomplete or used scripted fallback.")
    else:
        lines.append("  Diagnostic pipeline artifact missing — certification uses holdout stats only.")
    if zsc > 0:
        lines.append(f"  Zero-shot robustness (ZSC): {zsc:.1%}")
    if sdi > 0:
        lines.append(f"  Strategy diversity (SDI): {sdi:.3f}")
    if regret > 0:
        lines.append(f"  Regret (mean): {regret:.4f}")
    if warnings:
        lines.append("")
        lines.append("=== WARNINGS ===")
        for w in warnings:
            lines.append(f"  - {w}")
    if limitations:
        lines.append("")
        lines.append("=== LIMITATIONS ===")
        for lim in limitations:
            lines.append(f"  - {lim}")
    return "\n".join(lines)


def _read_jsonl_last(path: Path) -> dict:
    if not path.exists():
        return {}
    lines = [ln for ln in path.read_text(encoding="utf-8").strip().split("\n") if ln.strip()]
    if not lines:
        return {}
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError:
        return {}


def _uncertified(run_id: str, reason: str, warnings: list[str], limitations: list[str]) -> Certificate:
    warnings.append(reason)
    plain = "NOT CERTIFIED\n\nReason: " + reason + "\n\nWarnings:\n" + "\n".join(f"  - {w}" for w in warnings)
    return Certificate(
        verdict="UNCERTIFIED",
        certified=False,
        gpr=0.0,
        empirical_failure_rate=1.0,
        hoeffding_epsilon=1.0,
        hoeffding_upper_bound=1.0,
        n_eval_episodes=0,
        delta=0.05,
        zsc=0.0,
        sdi=0.0,
        regret_mean=0.0,
        diagnostic_ran=False,
        diagnostic_level_reached=0,
        llm_adversary_tested=False,
        warnings=warnings,
        limitations=limitations,
        verdict_reason=reason,
        plain_english=plain,
        run_id=run_id,
        certified_at=time.time(),
    )
