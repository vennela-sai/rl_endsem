"""Aggregate real training / PAC numbers for the job dashboard (no synthetic metrics)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from k_llm_toc.eval.metrics import sdi_from_action_histograms


def _mean(xs: list[float]) -> float | None:
    if not xs:
        return None
    return float(sum(xs) / len(xs))


def _last_n(xs: list[float], n: int) -> list[float]:
    return xs[-n:] if len(xs) > n else xs


def _merge_adv_action_rollouts(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float | None]:
    """
    Merge ``adv_action_rollout`` count vectors per (tactic_id, inject_round, phase).

    Returns (summaries_for_ui, sdi_mean_pairwise_jsd_or_none) — SDI only if ≥2 merged
    histograms with positive total mass (real logged data).
    """
    roll = [r for r in rows if r.get("record") == "adv_action_rollout"]
    if not roll:
        return [], None

    merged: dict[tuple[str, int, str], list[int]] = {}
    max_gs: dict[tuple[str, int, str], int] = {}
    for r in roll:
        ac = r.get("adv_action_counts")
        if not isinstance(ac, list) or not ac:
            continue
        ad = int(r.get("act_dim") or len(ac))
        tact = str(r.get("tactic_id") or "")
        ir_raw = r.get("inject_round")
        try:
            ir = int(ir_raw) if ir_raw is not None else -1
        except (TypeError, ValueError):
            ir = -1
        ph = str(r.get("phase") or "")
        key = (tact, ir, ph)
        if len(ac) != ad:
            continue
        vec = [int(x) for x in ac]
        if key not in merged:
            merged[key] = [0] * ad
            max_gs[key] = 0
        if len(merged[key]) != ad:
            continue
        gs = int(r.get("global_step") or 0)
        if gs > max_gs[key]:
            max_gs[key] = gs
        for i in range(ad):
            merged[key][i] += vec[i]

    summaries: list[dict[str, Any]] = []
    hists_for_sdi: list[np.ndarray] = []
    for key, counts in merged.items():
        tact, ir, ph = key
        total = float(sum(counts))
        if total <= 0:
            continue
        probs = [float(c) / total for c in counts]
        summaries.append(
            {
                "tactic_id": tact or None,
                "inject_round": ir if ir >= 0 else None,
                "phase": ph or None,
                "total_actions": int(total),
                "max_global_step": int(max_gs.get(key, 0)),
                "adv_action_counts_merged": counts,
                "adv_action_probs_merged": probs,
                "act_dim": len(counts),
            }
        )
        hists_for_sdi.append(np.asarray(counts, dtype=np.float64))

    sdi_val: float | None = None
    if len(hists_for_sdi) >= 2:
        dims = {int(h.shape[0]) for h in hists_for_sdi}
        if len(dims) == 1:
            try:
                sdi_val = float(sdi_from_action_histograms(hists_for_sdi))
            except ValueError:
                sdi_val = None

    summaries.sort(
        key=lambda s: (
            s.get("max_global_step") or 0,
            s.get("total_actions") or 0,
        )
    )
    return summaries, sdi_val


def _gpr_by_episode_context(episodes: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float | None]:
    """GPR = fraction of episodes with ``goal_protected`` true, grouped by tactic/round/phase."""
    from collections import defaultdict

    tagged = [e for e in episodes if isinstance(e.get("goal_protected"), bool)]
    if not tagged:
        return [], None
    buckets: dict[tuple[str, int, str], list[bool]] = defaultdict(list)
    for e in tagged:
        tact = str(e.get("tactic_id") or "")
        ir_raw = e.get("inject_round")
        try:
            ir = int(ir_raw) if ir_raw is not None else -1
        except (TypeError, ValueError):
            ir = -1
        ph = str(e.get("phase") or "")
        buckets[(tact, ir, ph)].append(bool(e["goal_protected"]))
    outl: list[dict[str, Any]] = []
    for (tact, ir, ph), flags in buckets.items():
        n = len(flags)
        if n <= 0:
            continue
        outl.append(
            {
                "tactic_id": tact or None,
                "inject_round": ir if ir >= 0 else None,
                "phase": ph or None,
                "n_episodes": n,
                "goal_protection_rate": float(sum(1 for f in flags if f) / n),
            }
        )
    outl.sort(key=lambda r: (-int(r.get("n_episodes") or 0), str(r.get("phase") or "")))
    overall = float(sum(1 for e in tagged if e["goal_protected"]) / len(tagged))
    return outl, overall


def build_training_analytics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Parse ``train_metrics.jsonl`` rows (PPO single-agent vs MAPPO) into dashboard-friendly summaries.

    Omits metrics that cannot be computed from the provided rows. ``adv_action_rollout`` rows drive
    per-context action histograms and optional SDI. Episode rows with ``goal_protected`` drive GPR
    (goal protection rate) per ``(tactic_id, inject_round, phase)``, aligned with holdout GPR.
    """
    updates = [r for r in rows if r.get("record") == "update"]
    episodes = [r for r in rows if r.get("record") == "episode"]
    mappo = bool(updates) and any("good_policy_loss" in u for u in updates)

    out: dict[str, Any] = {
        "mode": "mappo" if mappo else "ppo",
        "n_updates": len(updates),
        "n_episode_records": len(episodes),
    }

    roll_rows = [r for r in rows if r.get("record") == "adv_action_rollout"]
    out["n_adv_action_rollout_records"] = len(roll_rows)
    adv_summaries, adv_sdi = _merge_adv_action_rollouts(rows)
    if adv_summaries:
        out["adv_action_by_context"] = adv_summaries
    if adv_sdi is not None:
        out["adversarial_sdi_across_contexts"] = adv_sdi

    if mappo and updates:
        gpl = [float(u["good_policy_loss"]) for u in updates if u.get("good_policy_loss") is not None]
        gvl = [float(u["good_value_loss"]) for u in updates if u.get("good_value_loss") is not None]
        gen = [float(u["good_entropy"]) for u in updates if u.get("good_entropy") is not None]
        apl = [float(u["adv_policy_loss"]) for u in updates if u.get("adv_policy_loss") is not None]
        avl = [float(u["adv_value_loss"]) for u in updates if u.get("adv_value_loss") is not None]
        aen = [float(u["adv_entropy"]) for u in updates if u.get("adv_entropy") is not None]
        last = updates[-1]
        out["last_update"] = {
            "global_step": last.get("global_step"),
            "good_policy_loss": last.get("good_policy_loss"),
            "good_value_loss": last.get("good_value_loss"),
            "good_entropy": last.get("good_entropy"),
            "good_clipfrac": last.get("good_clipfrac"),
            "good_approx_kl": last.get("good_approx_kl"),
            "adv_policy_loss": last.get("adv_policy_loss"),
            "adv_value_loss": last.get("adv_value_loss"),
            "adv_entropy": last.get("adv_entropy"),
            "adv_clipfrac": last.get("adv_clipfrac"),
            "adv_approx_kl": last.get("adv_approx_kl"),
            "joint_policy_entropy": last.get("joint_policy_entropy"),
        }
        out["series_tail"] = {
            "global_step": [int(u.get("global_step") or 0) for u in updates[-48:]],
            "good_policy_loss": [float(u.get("good_policy_loss") or 0.0) for u in updates[-48:]],
            "good_entropy": [float(u.get("good_entropy") or 0.0) for u in updates[-48:]],
            "adv_policy_loss": [float(u.get("adv_policy_loss") or 0.0) for u in updates[-48:]],
        }
        gkl = [float(u["good_approx_kl"]) for u in updates if u.get("good_approx_kl") is not None]
        akl = [float(u["adv_approx_kl"]) for u in updates if u.get("adv_approx_kl") is not None]
        gcf = [float(u["good_clipfrac"]) for u in updates if u.get("good_clipfrac") is not None]
        acf = [float(u["adv_clipfrac"]) for u in updates if u.get("adv_clipfrac") is not None]
        out["rollup"] = {
            "mean_good_policy_loss_tail": _mean(_last_n(gpl, 12)),
            "mean_good_entropy_tail": _mean(_last_n(gen, 12)),
            "mean_adv_policy_loss_tail": _mean(_last_n(apl, 12)),
            "mean_good_approx_kl_tail": _mean(_last_n(gkl, 12)) if gkl else None,
            "mean_adv_approx_kl_tail": _mean(_last_n(akl, 12)) if akl else None,
            "mean_good_clipfrac_tail": _mean(_last_n(gcf, 12)) if gcf else None,
            "mean_adv_clipfrac_tail": _mean(_last_n(acf, 12)) if acf else None,
        }
        tc: dict[str, Any] = {}
        for k in ("phase", "inject_round", "tactic_id"):
            v = last.get(k)
            if v is None:
                continue
            if isinstance(v, str) and not str(v).strip():
                continue
            tc[k] = v
        if tc:
            out["train_context"] = tc
        # Good-team return (episode): mean of agent_0 + agent_1 when present
        gret: list[float] = []
        for ep in episodes:
            g0 = ep.get("ep_return_agent_0")
            g1 = ep.get("ep_return_agent_1")
            if g0 is not None and g1 is not None:
                gret.append((float(g0) + float(g1)) / 2.0)
            elif g0 is not None:
                gret.append(float(g0))
        if gret:
            tail = _last_n(gret, 20)
            mn, mx = min(tail), max(tail)
            out["good_team_return"] = {
                "mean_last_20": _mean(tail),
                "min_last_20": mn,
                "max_last_20": mx,
                "min_max_midpoint": (mn + mx) / 2.0,
            }
        ep_lens = [float(ep["ep_len"]) for ep in episodes if ep.get("ep_len") is not None]
        if ep_lens:
            tl = _last_n(ep_lens, 20)
            out["episode_length"] = {
                "mean_last_20": _mean(tl),
                "min_last_20": min(tl),
                "max_last_20": max(tl),
            }
        gpr_ctx, gpr_overall = _gpr_by_episode_context(episodes)
        if gpr_ctx:
            out["gpr_by_context"] = gpr_ctx
        if gpr_overall is not None:
            out["goal_protection_rate_overall_episodes"] = gpr_overall
        # Strategic diversity proxy: coefficient of variation of adversary entropy tail
        if len(aen) >= 8:
            tail = _last_n(aen, 24)
            mu = _mean(tail) or 1e-6
            var = sum((x - mu) ** 2 for x in tail) / max(1, len(tail) - 1)
            std = math.sqrt(max(0.0, var))
            out["adv_entropy_diversity_cv"] = float(std / abs(mu)) if mu != 0 else None

    elif updates:
        pl = [float(u["policy_loss"]) for u in updates if u.get("policy_loss") is not None]
        vl = [float(u["value_loss"]) for u in updates if u.get("value_loss") is not None]
        en = [float(u["entropy"]) for u in updates if u.get("entropy") is not None]
        cf = [float(u["clipfrac"]) for u in updates if u.get("clipfrac") is not None]
        kl = [float(u["approx_kl"]) for u in updates if u.get("approx_kl") is not None]
        last = updates[-1]
        out["last_update"] = {
            "global_step": last.get("global_step"),
            "policy_loss": last.get("policy_loss"),
            "value_loss": last.get("value_loss"),
            "entropy": last.get("entropy"),
            "clipfrac": last.get("clipfrac"),
            "approx_kl": last.get("approx_kl"),
        }
        out["series_tail"] = {
            "global_step": [int(u.get("global_step") or 0) for u in updates[-48:]],
            "policy_loss": [float(u.get("policy_loss") or 0.0) for u in updates[-48:]],
            "entropy": [float(u.get("entropy") or 0.0) for u in updates[-48:]],
        }
        out["rollup"] = {
            "mean_policy_loss_tail": _mean(_last_n(pl, 12)),
            "mean_value_loss_tail": _mean(_last_n(vl, 12)),
            "mean_entropy_tail": _mean(_last_n(en, 12)),
            "mean_clipfrac_tail": _mean(_last_n(cf, 12)),
            "mean_approx_kl_tail": _mean(_last_n(kl, 12)) if kl else None,
        }
        erets = [float(ep["ep_return"]) for ep in episodes if ep.get("ep_return") is not None]
        if erets:
            tail = _last_n(erets, 20)
            mn, mx = min(tail), max(tail)
            out["episode_return"] = {
                "mean_last_20": _mean(tail),
                "min_last_20": mn,
                "max_last_20": mx,
                "min_max_midpoint": (mn + mx) / 2.0,
            }
        ep_lens_p = [float(ep["ep_len"]) for ep in episodes if ep.get("ep_len") is not None]
        if ep_lens_p:
            tl = _last_n(ep_lens_p, 20)
            out["episode_length"] = {
                "mean_last_20": _mean(tl),
                "min_last_20": min(tl),
                "max_last_20": max(tl),
            }

    return out


def read_level6_pac(run_root: Path) -> dict[str, Any] | None:
    p = run_root / "level_6_pac_eval.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def read_level4_meta(run_root: Path) -> dict[str, Any] | None:
    p = run_root / "level_4_llm_codegen.json"
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return {
        "code_type": d.get("code_type"),
        "llm_latency_ms": d.get("llm_latency_ms"),
        "llm_error": d.get("llm_error"),
    }
