from __future__ import annotations

import json
from pathlib import Path

from k_llm_toc.api.dashboard_analytics import build_training_analytics


def test_ppo_analytics_includes_approx_kl() -> None:
    rows = [
        {"record": "update", "global_step": 100, "policy_loss": 0.1, "value_loss": 0.2, "entropy": 0.5, "clipfrac": 0.01, "approx_kl": 0.002},
        {"record": "episode", "global_step": 120, "episodes": 1, "ep_len": 10.0, "ep_return": 3.0},
    ]
    out = build_training_analytics(rows)
    assert out["mode"] == "ppo"
    assert out["last_update"]["approx_kl"] == 0.002
    assert out["rollup"]["mean_approx_kl_tail"] == 0.002


def test_mappo_analytics_carries_kl_fields() -> None:
    rows = [
        {
            "record": "update",
            "global_step": 50,
            "good_policy_loss": 0.05,
            "good_value_loss": 0.06,
            "good_entropy": 1.0,
            "good_clipfrac": 0.02,
            "good_approx_kl": 0.001,
            "adv_policy_loss": 0.07,
            "adv_value_loss": 0.08,
            "adv_entropy": 1.1,
            "adv_clipfrac": 0.03,
            "adv_approx_kl": 0.004,
        },
        {
            "record": "episode",
            "global_step": 60,
            "episodes": 1,
            "ep_len": 20.0,
            "ep_return_agent_0": 1.0,
            "ep_return_agent_1": 3.0,
            "ep_return_adversary_0": 0.0,
            "good_team_return_sum": 4.0,
            "good_team_failure_threshold": -5.0,
            "goal_protected": True,
            "phase": "inner_mappo",
        },
    ]
    out = build_training_analytics(rows)
    assert out["mode"] == "mappo"
    assert out["last_update"]["good_approx_kl"] == 0.001
    assert out["last_update"]["adv_approx_kl"] == 0.004
    assert out["good_team_return"]["mean_last_20"] == 2.0
    assert out["episode_length"]["mean_last_20"] == 20.0
    assert out.get("goal_protection_rate_overall_episodes") == 1.0


def test_gpr_by_tactic_context_split() -> None:
    rows = [
        {
            "record": "update",
            "global_step": 10,
            "good_policy_loss": 0.1,
            "good_value_loss": 0.0,
            "good_entropy": 1.0,
            "adv_policy_loss": 0.0,
            "adv_value_loss": 0.0,
            "adv_entropy": 0.0,
        },
        {"record": "episode", "goal_protected": True, "phase": "inner_mappo", "tactic_id": "t1", "inject_round": 0},
        {
            "record": "episode",
            "goal_protected": False,
            "phase": "outer_loop_mappo_adversary",
            "tactic_id": "t1",
            "inject_round": 0,
        },
    ]
    out = build_training_analytics(rows)
    assert out["mode"] == "mappo"
    assert out["goal_protection_rate_overall_episodes"] == 0.5
    gprs = {g["phase"]: g["goal_protection_rate"] for g in (out.get("gpr_by_context") or [])}
    assert gprs["inner_mappo"] == 1.0
    assert gprs["outer_loop_mappo_adversary"] == 0.0


def test_mappo_adv_rollout_histograms_and_sdi() -> None:
    rows = [
        {
            "record": "update",
            "global_step": 512,
            "good_policy_loss": 0.1,
            "good_value_loss": 0.1,
            "good_entropy": 1.0,
            "adv_policy_loss": 0.0,
            "adv_value_loss": 0.0,
            "adv_entropy": 0.0,
        },
        {
            "record": "adv_action_rollout",
            "global_step": 512,
            "act_dim": 3,
            "adv_action_counts": [10, 0, 0],
            "phase": "inner_mappo",
            "tactic_id": "aaa",
            "inject_round": -1,
        },
        {
            "record": "adv_action_rollout",
            "global_step": 1024,
            "act_dim": 3,
            "adv_action_counts": [0, 0, 10],
            "phase": "outer_loop_mappo_adversary",
            "tactic_id": "bbb",
            "inject_round": 0,
        },
    ]
    out = build_training_analytics(rows)
    assert out["n_adv_action_rollout_records"] == 2
    assert len(out["adv_action_by_context"]) == 2
    assert out["adversarial_sdi_across_contexts"] is not None
    assert out["adversarial_sdi_across_contexts"] > 0.0


def test_read_level4_meta_roundtrip(tmp_path: Path) -> None:
    from k_llm_toc.api.dashboard_analytics import read_level4_meta

    p = tmp_path / "level_4_llm_codegen.json"
    p.write_text(json.dumps({"code_type": "adversary_policy", "llm_latency_ms": 123.4}), encoding="utf-8")
    meta = read_level4_meta(tmp_path)
    assert meta == {"code_type": "adversary_policy", "llm_latency_ms": 123.4, "llm_error": None}
