from __future__ import annotations

import argparse
import json
import math
import statistics as stats
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def _latest_run_with(root: Path, filename: str, prefix: Optional[str] = None) -> Optional[Path]:
    if not root.exists():
        return None
    runs = [p for p in root.iterdir() if p.is_dir()]
    if prefix:
        runs = [p for p in runs if p.name.startswith(prefix)]
    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for r in runs:
        cand = r / filename
        if cand.exists():
            return cand
    return None


def _fmt(x: float, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "NA"
    return f"{x:.{nd}f}"


def _latex_escape(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("$", "\\$")
    )


@dataclass(frozen=True)
class TrainSummary:
    run_id: str
    episodes: int
    total_env_steps: int
    good_return_mean: float
    good_return_std: float
    good_return_min: float
    good_return_max: float
    adv_return_mean: float
    adv_return_std: float


def summarize_training(train_metrics_jsonl: Path) -> TrainSummary:
    rows = _read_jsonl(train_metrics_jsonl)
    header = next((r for r in rows if r.get("record") == "run_header"), {})
    eps = [r for r in rows if r.get("record") == "episode"]
    if not eps:
        raise SystemExit(f"No episode records found in {train_metrics_jsonl}")
    good = [float(r["ep_return_agent_0"]) + float(r["ep_return_agent_1"]) for r in eps]
    adv = [float(r["ep_return_adversary_0"]) for r in eps]
    g_mean = float(stats.mean(good))
    g_std = float(stats.pstdev(good)) if len(good) > 1 else 0.0
    a_mean = float(stats.mean(adv))
    a_std = float(stats.pstdev(adv)) if len(adv) > 1 else 0.0
    total_steps = int(max(r.get("global_step", 0) for r in eps))
    return TrainSummary(
        run_id=str(header.get("run_id") or train_metrics_jsonl.parent.name),
        episodes=len(eps),
        total_env_steps=total_steps,
        good_return_mean=g_mean,
        good_return_std=g_std,
        good_return_min=float(min(good)),
        good_return_max=float(max(good)),
        adv_return_mean=a_mean,
        adv_return_std=a_std,
    )


@dataclass(frozen=True)
class HoldoutSummary:
    run_id: str
    n_tactics: int
    episodes_per_tactic: int
    zsc: float
    sdi: float
    regret_mean: float
    regret_max: float
    pac_emp_fail: float
    pac_upper: float
    best_gpr_tactic: str
    best_gpr: float
    worst_gpr_tactic: str
    worst_gpr: float
    max_regret_tactic: str
    max_regret: float


def summarize_holdout(holdout_eval_json: Path) -> HoldoutSummary:
    obj = json.loads(holdout_eval_json.read_text(encoding="utf-8"))
    per = obj.get("per_tactic", []) or []
    if not per:
        raise SystemExit(f"No per_tactic found in {holdout_eval_json}")

    # Identify best/worst GPR and max regret
    per_sorted_gpr = sorted(per, key=lambda r: float(r.get("gpr", 0.0)), reverse=True)
    per_sorted_worst = sorted(per, key=lambda r: float(r.get("gpr", 0.0)))
    per_sorted_regret = sorted(per, key=lambda r: float(r.get("regret_proxy_vs_learned_adv", 0.0)), reverse=True)

    def name(p: Dict[str, Any]) -> str:
        s = str(p.get("tactic_file", "tactic"))
        return Path(s).name

    pac = obj.get("pac_bound", {}) or {}
    return HoldoutSummary(
        run_id=str(obj.get("run_id") or holdout_eval_json.parent.name),
        n_tactics=int(obj.get("n_tactics", len(per))),
        episodes_per_tactic=int(obj.get("episodes_per_tactic", 0)),
        zsc=float(obj.get("ZSC", 0.0)),
        sdi=float(obj.get("SDI_JSD_action_dist", 0.0)),
        regret_mean=float(obj.get("regret_proxy_mean", 0.0)),
        regret_max=float(obj.get("regret_proxy_max", 0.0)),
        pac_emp_fail=float(pac.get("empirical_failure", 0.0)),
        pac_upper=float(pac.get("hoeffding_upper", 0.0)),
        best_gpr_tactic=name(per_sorted_gpr[0]),
        best_gpr=float(per_sorted_gpr[0].get("gpr", 0.0)),
        worst_gpr_tactic=name(per_sorted_worst[0]),
        worst_gpr=float(per_sorted_worst[0].get("gpr", 0.0)),
        max_regret_tactic=name(per_sorted_regret[0]),
        max_regret=float(per_sorted_regret[0].get("regret_proxy_vs_learned_adv", 0.0)),
    )


@dataclass(frozen=True)
class DiagSummary:
    run_id: str
    trigger: str
    level5_ok: bool
    level6_emp_fail: float
    level6_upper: float


def summarize_diagnostic(pipeline_summary_json: Path) -> DiagSummary:
    obj = json.loads(pipeline_summary_json.read_text(encoding="utf-8"))
    run_id = str(obj.get("run_id") or pipeline_summary_json.parent.name)
    level1 = obj.get("level_1", {}) or {}
    level5 = obj.get("level_5", {}) or {}
    level6 = obj.get("level_6", {}) or {}
    trig = str(level1.get("trigger") or "none")
    ok = bool(level5.get("ok")) if isinstance(level5, dict) else False
    return DiagSummary(
        run_id=run_id,
        trigger=trig,
        level5_ok=ok,
        level6_emp_fail=float(level6.get("empirical_failure", 0.0)),
        level6_upper=float(level6.get("hoeffding_upper", 0.0)),
    )


def write_latex_include(
    out_path: Path,
    *,
    train: Optional[TrainSummary],
    holdout: Optional[HoldoutSummary],
    diag: Optional[DiagSummary],
) -> None:
    lines: List[str] = []
    lines.append("% Auto-generated values for the report")
    lines.append("% Do not edit by hand; regenerate with scripts/make_report_results.py")
    lines.append("")

    if train:
        lines += [
            f"\\newcommand\\TrainRunId{{{_latex_escape(train.run_id)}}}",
            f"\\newcommand\\TrainEpisodes{{{train.episodes}}}",
            f"\\newcommand\\TrainTotalSteps{{{train.total_env_steps}}}",
            f"\\newcommand\\TrainGoodMean{{{_fmt(train.good_return_mean)}}}",
            f"\\newcommand\\TrainGoodStd{{{_fmt(train.good_return_std)}}}",
            f"\\newcommand\\TrainGoodMin{{{_fmt(train.good_return_min)}}}",
            f"\\newcommand\\TrainGoodMax{{{_fmt(train.good_return_max)}}}",
            f"\\newcommand\\TrainAdvMean{{{_fmt(train.adv_return_mean)}}}",
            f"\\newcommand\\TrainAdvStd{{{_fmt(train.adv_return_std)}}}",
            "",
        ]
    else:
        lines += [
            "\\newcommand\\TrainRunId{NA}",
            "\\newcommand\\TrainEpisodes{NA}",
            "\\newcommand\\TrainTotalSteps{NA}",
            "\\newcommand\\TrainGoodMean{NA}",
            "\\newcommand\\TrainGoodStd{NA}",
            "\\newcommand\\TrainGoodMin{NA}",
            "\\newcommand\\TrainGoodMax{NA}",
            "\\newcommand\\TrainAdvMean{NA}",
            "\\newcommand\\TrainAdvStd{NA}",
            "",
        ]

    if holdout:
        lines += [
            f"\\newcommand\\HoldoutRunId{{{_latex_escape(holdout.run_id)}}}",
            f"\\newcommand\\HoldoutNTactics{{{holdout.n_tactics}}}",
            f"\\newcommand\\HoldoutEpisodesPerTactic{{{holdout.episodes_per_tactic}}}",
            f"\\newcommand\\HoldoutZSC{{{_fmt(holdout.zsc)}}}",
            f"\\newcommand\\HoldoutSDI{{{_fmt(holdout.sdi)}}}",
            f"\\newcommand\\HoldoutRegretMean{{{_fmt(holdout.regret_mean)}}}",
            f"\\newcommand\\HoldoutRegretMax{{{_fmt(holdout.regret_max)}}}",
            f"\\newcommand\\HoldoutPacEmpFail{{{_fmt(holdout.pac_emp_fail)}}}",
            f"\\newcommand\\HoldoutPacUpper{{{_fmt(holdout.pac_upper)}}}",
            f"\\newcommand\\HoldoutBestTactic{{{_latex_escape(holdout.best_gpr_tactic)}}}",
            f"\\newcommand\\HoldoutBestGPR{{{_fmt(holdout.best_gpr)}}}",
            f"\\newcommand\\HoldoutWorstTactic{{{_latex_escape(holdout.worst_gpr_tactic)}}}",
            f"\\newcommand\\HoldoutWorstGPR{{{_fmt(holdout.worst_gpr)}}}",
            f"\\newcommand\\HoldoutMaxRegretTactic{{{_latex_escape(holdout.max_regret_tactic)}}}",
            f"\\newcommand\\HoldoutMaxRegret{{{_fmt(holdout.max_regret)}}}",
            "",
        ]
    else:
        lines += [
            "\\newcommand\\HoldoutRunId{NA}",
            "\\newcommand\\HoldoutNTactics{NA}",
            "\\newcommand\\HoldoutEpisodesPerTactic{NA}",
            "\\newcommand\\HoldoutZSC{NA}",
            "\\newcommand\\HoldoutSDI{NA}",
            "\\newcommand\\HoldoutRegretMean{NA}",
            "\\newcommand\\HoldoutRegretMax{NA}",
            "\\newcommand\\HoldoutPacEmpFail{NA}",
            "\\newcommand\\HoldoutPacUpper{NA}",
            "\\newcommand\\HoldoutBestTactic{NA}",
            "\\newcommand\\HoldoutBestGPR{NA}",
            "\\newcommand\\HoldoutWorstTactic{NA}",
            "\\newcommand\\HoldoutWorstGPR{NA}",
            "\\newcommand\\HoldoutMaxRegretTactic{NA}",
            "\\newcommand\\HoldoutMaxRegret{NA}",
            "",
        ]

    if diag:
        lines += [
            f"\\newcommand\\DiagRunId{{{_latex_escape(diag.run_id)}}}",
            f"\\newcommand\\DiagTrigger{{{_latex_escape(diag.trigger)}}}",
            f"\\newcommand\\DiagLlmPolicyOk{{{('Yes' if diag.level5_ok else 'No')}}}",
            f"\\newcommand\\DiagPacEmpFail{{{_fmt(diag.level6_emp_fail)}}}",
            f"\\newcommand\\DiagPacUpper{{{_fmt(diag.level6_upper)}}}",
            "",
        ]
    else:
        lines += [
            "\\newcommand\\DiagRunId{NA}",
            "\\newcommand\\DiagTrigger{NA}",
            "\\newcommand\\DiagLlmPolicyOk{NA}",
            "\\newcommand\\DiagPacEmpFail{NA}",
            "\\newcommand\\DiagPacUpper{NA}",
            "",
        ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts-root", type=str, default="artifacts")
    ap.add_argument("--out-tex", type=str, default="report/_auto_results.tex")
    ap.add_argument("--train-run-id", type=str, default=None)
    ap.add_argument("--holdout-run-id", type=str, default=None)
    ap.add_argument("--diag-run-id", type=str, default=None)
    args = ap.parse_args()

    root = Path(args.artifacts_root)

    train_path = (root / args.train_run_id / "train_metrics.jsonl") if args.train_run_id else _latest_run_with(root, "train_metrics.jsonl", prefix="train_")
    hold_path = (root / args.holdout_run_id / "holdout_eval.json") if args.holdout_run_id else _latest_run_with(root, "holdout_eval.json", prefix="holdout_")
    diag_path = (root / args.diag_run_id / "pipeline_summary.json") if args.diag_run_id else _latest_run_with(root, "pipeline_summary.json", prefix="diag_")

    train = summarize_training(train_path) if train_path and train_path.exists() else None
    hold = summarize_holdout(hold_path) if hold_path and hold_path.exists() else None
    diag = summarize_diagnostic(diag_path) if diag_path and diag_path.exists() else None

    write_latex_include(Path(args.out_tex), train=train, holdout=hold, diag=diag)

    print(
        {
            "ok": True,
            "out_tex": args.out_tex,
            "train_source": str(train_path) if train_path else None,
            "holdout_source": str(hold_path) if hold_path else None,
            "diag_source": str(diag_path) if diag_path else None,
        }
    )


if __name__ == "__main__":
    main()

