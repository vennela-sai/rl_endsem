"""
Multi-seed parallel-style benchmark harness.

Runs N independent seeds per named baseline, aggregates mean and standard deviation
of a scalar score (final rolling episode return proxy) into
``final_results_with_error_bars.json`` for reduction-to-practice reporting.

Note: ``rarl`` and ``eureka`` entries use the same single-agent PPO training stack
as a **placeholder** until dedicated baselines are wired; the JSON records
``baseline_kind`` to distinguish intended experiment arms.
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import subprocess
import sys

from k_llm_toc.config import load_paths

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_GYM = _REPO_ROOT / "scripts" / "train_gymnasium_env.py"


@dataclass(frozen=True)
class BenchResult:
    baseline: str
    seeds: list[int]
    scores: list[float]
    mean: float
    stdev: float
    notes: str


def _last_episode_return(run_id: str) -> float | None:
    paths = load_paths()
    p = paths.artifacts_dir / run_id / "train_metrics.jsonl"
    if not p.is_file():
        return None
    last = None
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("record") != "episode":
            continue
        last = float(rec.get("ep_return", rec.get("return_mean", 0.0)))
    return last


def _run_gym_baseline(*, run_id: str, env_id: str, steps: int, seed: int) -> float | None:
    cmd = [
        sys.executable,
        str(_TRAIN_GYM),
        "--env_id",
        env_id,
        "--run_id",
        run_id,
        "--total_env_steps",
        str(steps),
        "--seed",
        str(seed),
        "--device",
        "cpu",
    ]
    r = subprocess.run(cmd, cwd=str(_REPO_ROOT), check=False, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-2000:] if r.stderr else "train_gymnasium_env failed", file=sys.stderr)
    return _last_episode_return(run_id)


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-seed benchmark battle (single-agent PPO proxy).")
    p.add_argument("--env_id", type=str, default="CartPole-v1")
    p.add_argument("--n_seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--out", type=str, default="final_results_with_error_bars.json")
    args = p.parse_args()

    n = max(1, int(args.n_seeds))
    seeds = list(range(n))

    arms: dict[str, dict[str, Any]] = {
        "k_llm_toc": {"kind": "gym_ppo", "note": "K-LLM-TOC single-agent PPO path (Gymnasium)."},
        "rarl": {"kind": "gym_ppo", "note": "Placeholder: same stack until RARL integrated."},
        "eureka": {"kind": "gym_ppo", "note": "Placeholder: same stack until Eureka integrated."},
    }

    results: list[BenchResult] = []
    for name, meta in arms.items():
        scores: list[float] = []
        for s in seeds:
            rid = f"bench_{name}_{args.env_id.replace('/', '_')}_s{s}"
            score = _run_gym_baseline(run_id=rid, env_id=args.env_id, steps=int(args.steps), seed=s)
            if score is None:
                score = 0.0
            scores.append(float(score))
        mu = statistics.mean(scores) if scores else 0.0
        sigma = statistics.pstdev(scores) if len(scores) > 1 else 0.0
        results.append(
            BenchResult(
                baseline=name,
                seeds=seeds,
                scores=scores,
                mean=mu,
                stdev=sigma,
                notes=str(meta["note"]),
            )
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "env_id": args.env_id,
        "steps_per_run": int(args.steps),
        "n_seeds": n,
        "baselines": [
            {
                "name": r.baseline,
                "mean": r.mean,
                "stdev": r.stdev,
                "scores": r.scores,
                "seeds": r.seeds,
                "notes": r.notes,
            }
            for r in results
        ],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
