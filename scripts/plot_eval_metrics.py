from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def _moving_avg(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x
    w = min(int(w), len(x))
    k = np.ones((w,), dtype=np.float64) / float(w)
    return np.convolve(x, k, mode="valid")


def plot_training(metrics_jsonl: Path, out_dir: Path, *, smooth_window: int = 20) -> None:
    rows = _read_jsonl(metrics_jsonl)
    ep = [r for r in rows if r.get("record") == "episode"]
    up = [r for r in rows if r.get("record") == "update"]
    if not ep:
        raise SystemExit(f"No episode records found in {metrics_jsonl}")

    epdf = pd.DataFrame(ep).sort_values("global_step")
    x = epdf["global_step"].to_numpy()
    y0 = epdf["ep_return_agent_0"].to_numpy(dtype=np.float64)
    y1 = epdf["ep_return_agent_1"].to_numpy(dtype=np.float64)
    ya = epdf["ep_return_adversary_0"].to_numpy(dtype=np.float64)
    yteam = y0 + y1

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y0, mode="lines", name="agent_0 return"))
    fig.add_trace(go.Scatter(x=x, y=y1, mode="lines", name="agent_1 return"))
    fig.add_trace(go.Scatter(x=x, y=ya, mode="lines", name="adversary_0 return"))
    fig.add_trace(go.Scatter(x=x, y=yteam, mode="lines", name="good team return", line=dict(width=3)))
    fig.update_layout(
        title="Training: Episode returns vs global_step",
        xaxis_title="global_step",
        yaxis_title="episode return",
        legend_title="metric",
        template="plotly_white",
        height=520,
    )
    pio.write_html(fig, out_dir / "train_returns.html", auto_open=False)

    if smooth_window > 1 and len(yteam) >= smooth_window:
        xs = x[smooth_window - 1 :]
        ys = _moving_avg(yteam, smooth_window)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=x, y=yteam, mode="lines", name="raw", opacity=0.35))
        fig2.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=f"moving_avg(w={smooth_window})", line=dict(width=3)))
        fig2.update_layout(
            title="Training: Good team return (smoothed)",
            xaxis_title="global_step",
            yaxis_title="good team return",
            template="plotly_white",
            height=520,
        )
        pio.write_html(fig2, out_dir / "train_good_team_return_smoothed.html", auto_open=False)

    if up:
        updf = pd.DataFrame(up).sort_values("global_step")
        xu = updf["global_step"].to_numpy()
        fig3 = go.Figure()
        for col, name in [
            ("good_policy_loss", "good policy loss"),
            ("good_value_loss", "good value loss"),
            ("good_entropy", "good entropy"),
            ("adv_policy_loss", "adversary policy loss"),
            ("adv_value_loss", "adversary value loss"),
            ("adv_entropy", "adversary entropy"),
        ]:
            if col in updf.columns:
                fig3.add_trace(go.Scatter(x=xu, y=updf[col], mode="lines", name=name))
        fig3.update_layout(
            title="Training: PPO update metrics vs global_step",
            xaxis_title="global_step",
            yaxis_title="value",
            template="plotly_white",
            height=560,
        )
        pio.write_html(fig3, out_dir / "train_update_metrics.html", auto_open=False)


def plot_holdout(holdout_json: Path, out_dir: Path) -> None:
    obj = json.loads(holdout_json.read_text(encoding="utf-8"))
    per = obj.get("per_tactic", []) or []
    if not per:
        raise SystemExit(f"No per_tactic records found in {holdout_json}")

    df = pd.DataFrame(per)
    df["tactic_name"] = df["tactic_file"].apply(lambda s: Path(s).name)

    # GPR per tactic
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["tactic_name"], y=df["gpr"], name="GPR"))
    fig.update_layout(
        title="Holdout: Goal Protection Rate (GPR) per tactic",
        xaxis_title="tactic",
        yaxis_title="GPR (1 - failure_rate)",
        template="plotly_white",
        height=520,
    )
    pio.write_html(fig, out_dir / "holdout_gpr_per_tactic.html", auto_open=False)

    # Regret / exploitability proxy
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=df["tactic_name"], y=df["regret_proxy_vs_learned_adv"], name="regret proxy"))
    fig2.update_layout(
        title="Holdout: Regret / exploitability proxy vs learned adversary",
        xaxis_title="tactic",
        yaxis_title="mean_adv_return(tactic) - mean_adv_return(learned_adv)",
        template="plotly_white",
        height=520,
    )
    pio.write_html(fig2, out_dir / "holdout_regret_proxy.html", auto_open=False)

    # Action distributions (stacked bars)
    act = np.vstack(df["adv_action_dist"].to_list()).astype(np.float64)
    labels = ["0(None)", "1(Left)", "2(Right)", "3(Down)", "4(Up)"]
    fig3 = go.Figure()
    for i in range(5):
        fig3.add_trace(go.Bar(x=df["tactic_name"], y=act[:, i], name=labels[i]))
    fig3.update_layout(
        barmode="stack",
        title="Holdout: Adversary action distribution per tactic",
        xaxis_title="tactic",
        yaxis_title="probability",
        template="plotly_white",
        height=560,
    )
    pio.write_html(fig3, out_dir / "holdout_action_distributions.html", auto_open=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", type=str, default="artifacts", help="artifacts root directory")
    p.add_argument("--run-id", type=str, default=None, help="e.g., train_... or holdout_...")
    p.add_argument("--out", type=str, default="artifacts/_plots", help="output directory for HTML plots")
    p.add_argument("--smooth-window", type=int, default=20, help="moving average window (episodes)")
    args = p.parse_args()

    artifacts = Path(args.artifacts)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.run_id:
        run = artifacts / args.run_id
        if not run.exists():
            raise SystemExit(f"Run not found: {run}")
        # Try training first
        tm = run / "train_metrics.jsonl"
        if tm.exists():
            plot_training(tm, out_dir, smooth_window=int(args.smooth_window))
        hj = run / "holdout_eval.json"
        if hj.exists():
            plot_holdout(hj, out_dir)
        print({"ok": True, "out_dir": str(out_dir), "run_id": args.run_id})
        return

    # Auto-pick most recent run for each kind
    runs = [p for p in artifacts.iterdir() if p.is_dir()]
    runs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    for r in runs:
        if (r / "train_metrics.jsonl").exists():
            plot_training(r / "train_metrics.jsonl", out_dir, smooth_window=int(args.smooth_window))
            break
    for r in runs:
        if (r / "holdout_eval.json").exists():
            plot_holdout(r / "holdout_eval.json", out_dir)
            break
    print({"ok": True, "out_dir": str(out_dir), "note": "plotted most recent training and holdout runs"})


if __name__ == "__main__":
    main()

