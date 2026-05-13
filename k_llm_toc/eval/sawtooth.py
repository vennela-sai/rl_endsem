from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SawtoothPoint:
    inject_round: int
    inject_global_step: int | None
    policy_path: str | None
    recovery_global_step: int | None
    recovery_steps: int | None
    note: str | None = None


def compute_adaptation_sawtooth(
    metrics_jsonl: Path,
    *,
    rolling_window_episodes: int = 5,
    recovery_return_threshold: float = 0.0,
) -> dict[str, Any]:
    """
    Computes a simple "sawtooth adaptation" curve:
    after each inject_event, find the first episode where rolling mean good-team return
    exceeds recovery_return_threshold.
    """
    inj_events: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []

    for line in metrics_jsonl.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if rec.get("record") == "inject_event":
            inj_events.append(rec)
        if rec.get("record") == "episode":
            episodes.append(rec)

    # Build rolling means by episode index
    good_team = [
        float(e.get("ep_return_agent_0", 0.0)) + float(e.get("ep_return_agent_1", 0.0)) for e in episodes
    ]
    steps = [int(e.get("global_step", 0)) for e in episodes]

    roll: list[float] = []
    for i in range(len(good_team)):
        j0 = max(0, i - rolling_window_episodes + 1)
        w = good_team[j0 : i + 1]
        roll.append(sum(w) / max(1, len(w)))

    points: list[dict[str, Any]] = []
    for ev in inj_events:
        inj_round = int(ev.get("inject_round", -1))
        policy = ev.get("policy_path")
        # inject_global_step may not be present; approximate by nearest episode step after inject record
        inj_step = ev.get("inject_global_step")
        inj_step = int(inj_step) if inj_step is not None else None
        # Find recovery: first episode after inject record where rolling mean meets threshold
        rec_step = None
        for i in range(len(episodes)):
            if inj_step is not None and steps[i] < inj_step:
                continue
            if roll[i] >= recovery_return_threshold:
                rec_step = steps[i]
                break
        points.append(
            SawtoothPoint(
                inject_round=inj_round,
                inject_global_step=inj_step,
                policy_path=str(policy) if policy else None,
                recovery_global_step=rec_step,
                recovery_steps=None if rec_step is None or inj_step is None else rec_step - inj_step,
                note="Uses simple rolling-mean threshold; refine later.",
            ).__dict__
        )

    return {
        "rolling_window_episodes": rolling_window_episodes,
        "recovery_return_threshold": recovery_return_threshold,
        "points": points,
        "n_injections": len(points),
    }

