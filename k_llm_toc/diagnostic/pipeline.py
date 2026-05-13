from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from captum.attr import IntegratedGradients

from k_llm_toc.config import load_paths
from k_llm_toc.diagnostic.errors import DiagnosticError
from k_llm_toc.domains import registry as _registry  # noqa: F401
from k_llm_toc.domains.registry import get_domain
from k_llm_toc.envs.mpe_obs18_16_wrapper import ADV_FEATURE_NAMES_16, GOOD_FEATURE_NAMES_18
from k_llm_toc.eval.metrics import pac_bayes_mcallester_bernoulli_upper, pac_hoeffding_upper
from k_llm_toc.llm.aikipedia_client import aikipedia_chat, load_aikipedia_config
from k_llm_toc.rl.mappo import MAPPOAgentBundle
from k_llm_toc.safety.policy_sandbox import (
    PolicyValidationResult,
    load_adversary_policy,
    validate_policy_code,
)
from k_llm_toc.utils.jsonl import write_json, write_jsonl
from k_llm_toc.utils.run_id import new_run_id
from k_llm_toc.wiki.wikipedia_client import build_rag_context, load_wikipedia_config

TriggerMode = Literal["high_adversary_reward", "episode_failure"]


@dataclass(frozen=True)
class DiagnosticConfig:
    domain_id: str = "posg_simple_adversary"
    domain_version: str = "1"
    checkpoint: Path = Path("checkpoints/mappo.pt")
    run_id: str = ""
    seed: int = 0
    device: str = "cpu"
    max_cycles: int = 25

    trigger_mode: TriggerMode = "high_adversary_reward"
    adversary_reward_threshold: float = 0.5
    episode_failure_threshold: float = -5.0
    search_episodes: int = 50

    ig_steps: int = 64
    topk_features: int = 6

    llm_model: str = "qwen/qwen-2.5-coder-32b-instruct"
    llm_temperature: float = 0.2


def _artifact_dir(run_id: str) -> Path:
    paths = load_paths()
    return paths.artifacts_dir / run_id


def _dual_write(path_canonical: Path, path_legacy: Path | None, obj: dict[str, Any]) -> None:
    path_canonical.parent.mkdir(parents=True, exist_ok=True)
    write_json(path_canonical, obj)
    if path_legacy is not None:
        write_json(path_legacy, obj)


def _constraints_text() -> str:
    lines = []
    lines.append("ENV CONSTRAINTS (HALLUCINATION GUARD)")
    lines.append("")
    lines.append("You are writing code for the *adversary only*.")
    lines.append("The adversary observation is exactly 16 floats: obs[0]..obs[15].")
    lines.append("You MUST NOT assume any extra sensors or hidden goal identity.")
    lines.append("Valid actions are integers 0..4 mapping to: {None, Left, Right, Down, Up}.")
    lines.append("")
    lines.append("Adversary features by index:")
    for i, name in enumerate(ADV_FEATURE_NAMES_16):
        lines.append(f"- obs[{i}]: {name}")
    lines.append("")
    lines.append("Required Python function signature:")
    lines.append("def adversary_policy(obs: list[float], step: int, rng) -> int:")
    lines.append("    ... return an int 0..4 ...")
    lines.append("")
    return "\n".join(lines)


def level0_checkpoint_inventory(cfg: DiagnosticConfig) -> dict[str, Any]:
    """Level 0 — checkpoint inventory (canonical + legacy level_0_setup.json)."""
    run_id = cfg.run_id or new_run_id("diag")
    art = _artifact_dir(run_id)
    art.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(cfg.checkpoint)
    warm_start = ckpt_path.exists()
    obs_dim = 18
    act_dim = 5
    adv_dim = 16
    if warm_start:
        try:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            extra = payload.get("extra") or {}
            dims = extra.get("obs_dims") or {}
            obs_dim = int(dims.get("good", 18))
            adv_dim = int(dims.get("adv", 16))
            act_dim = int(dims.get("act", 5))
        except Exception as e:  # noqa: BLE001
            raise DiagnosticError(0, f"Cannot load checkpoint for inventory: {e}") from e

    meta = {
        "run_id": run_id,
        "domain_id": cfg.domain_id,
        "domain_version": cfg.domain_version,
        "checkpoint_path": str(cfg.checkpoint),
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "adv_obs_dim": adv_dim,
        "warm_start": warm_start,
        "device": cfg.device,
        "seed": cfg.seed,
        "methodology_note": "Diagnostic expects a warm-start checkpoint (not random policy).",
    }
    _dual_write(art / "level_0_checkpoint_inventory.json", art / "level_0_setup.json", meta)
    return meta


def level1_rollout_search(cfg: DiagnosticConfig, run_meta: dict[str, Any]) -> dict[str, Any]:
    art = _artifact_dir(run_meta["run_id"])
    dom = get_domain(cfg.domain_id, cfg.domain_version)
    env = dom.make_env(max_cycles=cfg.max_cycles)
    device = torch.device(cfg.device)

    bundle, _extra = MAPPOAgentBundle.load(cfg.checkpoint, device=device)
    bundle.eval()

    def act_from_policies(obs: dict[str, np.ndarray]) -> dict[str, int]:
        with torch.no_grad():
            g0 = torch.tensor(obs["agent_0"], device=device, dtype=torch.float32)
            g1 = torch.tensor(obs["agent_1"], device=device, dtype=torch.float32)
            a0 = torch.tensor(obs["adversary_0"], device=device, dtype=torch.float32)
            ag0, _, _ = bundle.good_policy.sample(g0)
            ag1, _, _ = bundle.good_policy.sample(g1)
            aa0, _, _ = bundle.adv_policy.sample(a0)
        return {
            "agent_0": int(ag0.item()),
            "agent_1": int(ag1.item()),
            "adversary_0": int(aa0.item()),
        }

    trigger_episodes: list[int] = []
    log_path = art / "level_1_rollout.jsonl"
    found: dict[str, Any] | None = None
    best_candidate: dict[str, Any] | None = None

    episodes = 0
    obs, _ = env.reset(seed=cfg.seed)
    ep_ret_good = 0.0
    step_count = 0
    adv_win_steps = 0

    for step in range(cfg.search_episodes * cfg.max_cycles):
        actions = act_from_policies(obs)
        next_obs, rewards, terms, truncs, infos = env.step(actions)
        done = any(terms.values()) or any(truncs.values())

        rec = {
            "step": step,
            "episode": episodes,
            "actions": actions,
            "rewards": {k: float(v) for k, v in rewards.items()},
            "done": done,
        }
        write_jsonl(log_path, [rec])

        ep_ret_good += float(rewards["agent_0"]) + float(rewards["agent_1"])

        adv_r = float(rewards["adversary_0"])
        if adv_r >= cfg.adversary_reward_threshold:
            adv_win_steps += 1
        step_count += 1

        if best_candidate is None or adv_r > float(best_candidate.get("reward_adversary_0", -1e9)):
            best_candidate = {
                "trigger": "best_adversary_reward_step",
                "step": step,
                "episode": episodes,
                "obs_agent_0": obs["agent_0"].tolist(),
                "action_agent_0": actions["agent_0"],
                "reward_adversary_0": adv_r,
            }

        if cfg.trigger_mode == "high_adversary_reward":
            if adv_r >= cfg.adversary_reward_threshold and found is None:
                trigger_episodes.append(episodes)
                found = {
                    "trigger": "high_adversary_reward",
                    "step": step,
                    "episode": episodes,
                    "obs_agent_0": obs["agent_0"].tolist(),
                    "action_agent_0": actions["agent_0"],
                    "reward_adversary_0": adv_r,
                }
        elif cfg.trigger_mode == "episode_failure":
            if done and ep_ret_good < cfg.episode_failure_threshold and found is None:
                trigger_episodes.append(episodes)
                found = {
                    "trigger": "episode_failure",
                    "step": step,
                    "episode": episodes,
                    "obs_agent_0": obs["agent_0"].tolist(),
                    "action_agent_0": actions["agent_0"],
                    "ep_ret_good": ep_ret_good,
                }

        obs = next_obs
        if done:
            episodes += 1
            ep_ret_good = 0.0
            if episodes >= cfg.search_episodes:
                break
            obs, _ = env.reset(seed=cfg.seed + episodes)

        if found is not None:
            break

    summary = found or best_candidate or {"trigger": None, "note": "No trigger found in search budget."}
    adversary_win_rate = float(adv_win_steps / max(1, step_count))

    canonical = {
        "summary": summary,
        "adversary_win_rate": adversary_win_rate,
        "trigger_episodes": trigger_episodes,
        "search_budget_steps": step_count,
    }
    _dual_write(art / "level_1_failure_rollout.json", art / "level_1_summary.json", canonical)
    return canonical


def level2_captum_attribution(
    cfg: DiagnosticConfig, run_meta: dict[str, Any], level1: dict[str, Any]
) -> dict[str, Any]:
    """Level 2 — Captum (canonical level_2_captum_attribution.json)."""
    art = _artifact_dir(run_meta["run_id"])
    summ = level1.get("summary") or level1
    if not summ.get("trigger"):
        out = {"skipped": True, "reason": "No trigger found.", "feature_names": list(GOOD_FEATURE_NAMES_18)}
        _dual_write(art / "level_2_captum_attribution.json", art / "level_2_captum.json", out)
        return out

    device = torch.device(cfg.device)
    bundle, _ = MAPPOAgentBundle.load(cfg.checkpoint, device=device)
    bundle.eval()

    obs = torch.tensor(summ["obs_agent_0"], device=device, dtype=torch.float32).unsqueeze(0)
    action = int(summ["action_agent_0"])

    def forward_logits(x: torch.Tensor) -> torch.Tensor:
        return bundle.good_policy.logits(x)

    ig = IntegratedGradients(forward_logits)
    baseline = torch.zeros_like(obs)
    attributions = ig.attribute(obs, baselines=baseline, target=action, n_steps=cfg.ig_steps)
    attr = attributions.squeeze(0).detach().cpu().numpy().astype(np.float32)

    abs_attr = np.abs(attr)
    idx_sorted = np.argsort(abs_attr)
    bottleneck_idx = idx_sorted[: cfg.topk_features].tolist()
    top_idx = np.argsort(abs_attr)[-cfg.topk_features :][::-1].tolist()

    top_features_named = [
        {"name": GOOD_FEATURE_NAMES_18[i], "ig_score": float(attr[i])} for i in top_idx
    ]
    out = {
        "action": action,
        "attributions": attr.tolist(),
        "feature_names": GOOD_FEATURE_NAMES_18,
        "top_features": top_features_named,
        "bottleneck_features": [
            {"idx": i, "name": GOOD_FEATURE_NAMES_18[i], "abs_attr": float(abs_attr[i])} for i in bottleneck_idx
        ],
    }
    _dual_write(art / "level_2_captum_attribution.json", art / "level_2_captum.json", out)
    return out


def level3_wiki_rag_constraints(
    cfg: DiagnosticConfig, run_meta: dict[str, Any], level2: dict[str, Any]
) -> dict[str, Any]:
    art = _artifact_dir(run_meta["run_id"])
    constraints_txt = _constraints_text()
    (art / "level_3_env_constraints.txt").write_text(constraints_txt, encoding="utf-8")

    if level2.get("skipped"):
        out = {"skipped": True, "reason": "Captum skipped.", "env_constraints_txt": constraints_txt}
        write_json(art / "level_3_wiki_rag_constraints.json", out)
        write_json(art / "level_3_rag.json", out)
        return out

    bottlenecks = level2.get("bottleneck_features", [])
    keywords = [b["name"].replace("_", " ") for b in bottlenecks[:3]]
    queries = [
        f"tactic defend against flanking {keywords[0]}" if keywords else "tactical defense flanking decoy",
        "decoy tactics in pursuit and evasion",
    ]
    search_seeds = queries[:]

    wiki_cfg = load_wikipedia_config()
    rag = build_rag_context(wiki_cfg, queries)
    wiki_snippets = [{"title": a["title"], "extract": a["extract"][:800]} for a in rag.get("articles", [])[:6]]

    canonical = {
        "search_seeds": search_seeds,
        "wiki_snippets": wiki_snippets,
        "env_constraints_txt": constraints_txt,
        "warning": rag.get("warning"),
        "constraints_path": str(art / "level_3_env_constraints.txt"),
        "rag_backend": rag.get("backend", "wikipedia-api"),
    }
    write_json(art / "level_3_wiki_rag_constraints.json", canonical)
    write_json(art / "level_3_rag.json", {**rag, "constraints_path": canonical["constraints_path"]})
    return {"constraints_path": canonical["constraints_path"], "rag": rag, **canonical}


def level4_llm_codegen(
    cfg: DiagnosticConfig,
    run_meta: dict[str, Any],
    level2: dict[str, Any],
    level3: dict[str, Any],
    *,
    feedback_suffix: str = "",
    attempt: int = 0,
) -> dict[str, Any]:
    art = _artifact_dir(run_meta["run_id"])
    if level2.get("skipped"):
        out = {"skipped": True, "reason": "Captum skipped.", "policy_code": "", "model_used": cfg.llm_model, "retries": attempt}
        write_json(art / "level_4_llm_codegen.json", out)
        write_json(art / "level_4_llm.json", out)
        return out

    constraints = Path(level3["constraints_path"]).read_text(encoding="utf-8")
    rag = level3["rag"]
    wiki_text = ""
    if rag.get("articles"):
        for a in rag["articles"][:4]:
            wiki_text += f"\n\n== {a['title']} ==\n{a['extract']}"
    if rag.get("warning"):
        wiki_text += f"\n\n[WARNING] {rag['warning']}"

    bottleneck = level2.get("bottleneck_features", [])
    bottleneck_txt = "\n".join([f"- {b['name']} (low attribution)" for b in bottleneck])

    system = (
        "You are a code generator. Output ONLY a Python code block defining adversary_policy.\n"
        "No explanations, no markdown outside the single code block."
    )
    user = (
        f"{constraints}\n\n"
        "Context from Captum (weak/ignored features for a failing step):\n"
        f"{bottleneck_txt}\n\n"
        "Wikipedia snippets (may be empty if blocked):\n"
        f"{wiki_text}\n\n"
        "Task: Write adversary_policy to exploit likely weaknesses of the good agents.\n"
        "It must be deterministic given rng, and must never crash."
    )
    if feedback_suffix:
        user += f"\n\nFix validation errors:\n{feedback_suffix}\n"

    try:
        llm_cfg = load_aikipedia_config()
        raw = aikipedia_chat(
            cfg=llm_cfg,
            system=system,
            user=user,
            model=cfg.llm_model,
            temperature=cfg.llm_temperature,
            max_message_chars=12_000,
            retries=3,
        )
    except Exception as e:  # noqa: BLE001
        out = {
            "skipped": True,
            "reason": f"LLM unavailable: {type(e).__name__}: {e}",
            "policy_code": "",
            "model_used": cfg.llm_model,
            "retries": attempt,
        }
        write_json(art / "level_4_llm_codegen.json", out)
        write_json(art / "level_4_llm.json", out)
        return out

    (art / "level_4_llm_raw.txt").write_text(raw, encoding="utf-8")
    code = _extract_python_code(raw)
    code_path = art / "level_4_llm_code.py"
    code_path.write_text(code, encoding="utf-8")

    val = validate_policy_code(code)
    out = {
        "policy_code": code,
        "model_used": cfg.llm_model,
        "retries": attempt,
        "code_path": str(code_path),
        "ast_ok": val.ok,
        "ast_error": val.error,
    }
    write_json(art / "level_4_llm_codegen.json", out)
    write_json(art / "level_4_llm.json", {"ok": val.ok, "error": val.error, "code_path": str(code_path)})
    return out


def level5_sandbox_validation(code: str, *, act_dim_max: int = 4) -> dict[str, Any]:
    ast_errors: list[str] = []
    vr: PolicyValidationResult = validate_policy_code(code)
    if not vr.ok:
        ast_errors.append(vr.error or "AST validation failed")
    formal_ok = True
    if vr.ok:
        from k_llm_toc.llm.formal_verifier import verify_symbolic_contract

        fc = verify_symbolic_contract(code, act_dim_max=act_dim_max)
        formal_ok = fc.ok
        if not fc.ok:
            ast_errors.extend(fc.errors)
    runtime_ok = False
    rt_err = None
    if vr.ok and formal_ok:
        try:
            load_adversary_policy(code, act_dim_max=act_dim_max, formal_verify=False)
            runtime_ok = True
        except Exception as e:  # noqa: BLE001
            rt_err = f"{type(e).__name__}: {e}"
            ast_errors.append(rt_err)
    return {
        "valid": bool(vr.ok and formal_ok and runtime_ok),
        "ast_errors": ast_errors,
        "runtime_test_passed": runtime_ok,
        "runtime_error": rt_err,
    }


def level5_publish_policy(run_meta: dict[str, Any], code: str) -> dict[str, Any]:
    art = _artifact_dir(run_meta["run_id"])
    policy_out = art / "level_5_adversary_policy.py"
    policy_out.write_text(code, encoding="utf-8")
    paths = load_paths()
    paths.tactics_library_dir.mkdir(parents=True, exist_ok=True)
    lib_copy = paths.tactics_library_dir / f"{run_meta['run_id']}_adversary_policy.py"
    lib_copy.write_text(code, encoding="utf-8")
    inject_payload = {"ok": True, "policy_path": str(policy_out), "library_copy": str(lib_copy)}
    write_json(art / "level_5_inject.json", inject_payload)
    return inject_payload


def level6_pac_eval(cfg: DiagnosticConfig, run_meta: dict[str, Any]) -> dict[str, Any]:
    art = _artifact_dir(run_meta["run_id"])
    dom = get_domain(cfg.domain_id, cfg.domain_version)
    env = dom.make_env(max_cycles=cfg.max_cycles)
    device = torch.device(cfg.device)

    bundle, _ = MAPPOAgentBundle.load(cfg.checkpoint, device=device)
    bundle.eval()

    failures = 0
    n = max(30, int(cfg.search_episodes))
    for i in range(n):
        obs, _ = env.reset(seed=cfg.seed + 20_000 + i)
        ep_good = 0.0
        for t in range(cfg.max_cycles):
            with torch.no_grad():
                g0 = torch.tensor(obs["agent_0"], device=device, dtype=torch.float32)
                g1 = torch.tensor(obs["agent_1"], device=device, dtype=torch.float32)
                a0 = torch.tensor(obs["adversary_0"], device=device, dtype=torch.float32)
                ag0, _, _ = bundle.good_policy.sample(g0)
                ag1, _, _ = bundle.good_policy.sample(g1)
                aa0, _, _ = bundle.adv_policy.sample(a0)
            actions = {
                "agent_0": int(ag0.item()),
                "agent_1": int(ag1.item()),
                "adversary_0": int(aa0.item()),
            }
            obs, rewards, terms, truncs, _ = env.step(actions)
            ep_good += float(rewards["agent_0"]) + float(rewards["agent_1"])
            if any(terms.values()) or any(truncs.values()):
                break
        if ep_good < cfg.episode_failure_threshold:
            failures += 1

    pac = pac_hoeffding_upper(failures=failures, n=n, delta=0.05)

    k_params = int(sum(p.numel() for p in bundle.parameters() if p.requires_grad))
    pb = pac_bayes_mcallester_bernoulli_upper(
        failures=failures, n=n, delta=0.05, hypothesis_count=max(2, k_params)
    )

    zsc = 0.0
    sdi = 0.0
    tactics_dir = load_paths().tactics_library_dir
    tactic_paths = sorted([p for p in tactics_dir.glob("*.py") if p.is_file()])
    if len(tactic_paths) >= 1:
        try:
            from k_llm_toc.eval.holdout_tactics import HoldoutEvalConfig, evaluate_tactics_library

            ho = evaluate_tactics_library(
                cfg=HoldoutEvalConfig(
                    domain_id=cfg.domain_id,
                    domain_version=cfg.domain_version,
                    checkpoint=cfg.checkpoint,
                    device=cfg.device,
                    seed=cfg.seed,
                    episodes=30,
                    max_cycles=cfg.max_cycles,
                    good_team_failure_threshold=cfg.episode_failure_threshold,
                ),
                tactics=tactic_paths[: min(5, len(tactic_paths))],
            )
            zsc = float(ho.get("ZSC", 0.0))
            sdi = float(ho.get("SDI_JSD_action_dist", 0.0))
        except Exception:  # noqa: BLE001
            pass

    out = {
        "empirical_failure_rate": pac.empirical_failure,
        "hoeffding_upper_bound": pac.hoeffding_upper,
        "delta": pac.delta,
        "n_episodes": n,
        "failures": failures,
        "failure_threshold": cfg.episode_failure_threshold,
        "zsc": zsc,
        "sdi": sdi,
        "pac_bayes_upper_bound": float(pb.pac_bayes_upper),
        "pac_bayes_kl_lnK": float(pb.kl_surrogate),
        "pac_bayes_param_count": int(pb.hypothesis_count),
        "pac_bayes_rhs_kl": float(pb.rhs_kl),
        "pac_bayes_note": pb.note,
    }
    write_json(art / "level_6_pac_eval.json", out)
    write_json(art / "level_6_pac.json", out)
    return out


def _extract_python_code(raw: str) -> str:
    fence = "```"
    if fence in raw:
        parts = raw.split(fence)
        for p in parts:
            s = p.strip()
            if s.startswith("python"):
                code = s[len("python") :].lstrip("\n")
                return code.strip() + "\n"
        for p in parts:
            s = p.strip()
            if s and "def adversary_policy" in s:
                return s + "\n"
    if "def adversary_policy" in raw:
        return raw.strip() + "\n"
    return (
        "def adversary_policy(obs, step, rng):\n"
        "    # Fallback policy\n"
        "    return 0\n"
    )


def run_full_diagnostic(cfg: DiagnosticConfig) -> dict[str, Any]:
    meta = level0_checkpoint_inventory(cfg)
    level1 = level1_rollout_search(cfg, meta)
    level2 = level2_captum_attribution(cfg, meta, level1)
    level3 = level3_wiki_rag_constraints(cfg, meta, level2)

    level4: dict[str, Any] | None = None
    level5_val: dict[str, Any] | None = None
    level5_inj: dict[str, Any] | None = None
    feedback = ""

    for attempt in range(3):
        level4 = level4_llm_codegen(cfg, meta, level2, level3, feedback_suffix=feedback, attempt=attempt)
        if level4.get("skipped"):
            break
        code = str(level4.get("policy_code") or "")
        if not code.strip():
            code_path = level4.get("code_path")
            if code_path:
                code = Path(code_path).read_text(encoding="utf-8")
        level5_val = level5_sandbox_validation(code)
        art = _artifact_dir(meta["run_id"])
        write_json(art / "level_5_sandbox_validation.json", level5_val)
        write_json(art / "level_5_inject.json", {"pending": True, "attempt": attempt})

        if level5_val["valid"]:
            level5_inj = level5_publish_policy(meta, code)
            break
        feedback = "\n".join(level5_val.get("ast_errors") or []) or "validation failed"

    if level4 and not level4.get("skipped") and (level5_val is None or not level5_val.get("valid")):
        raise DiagnosticError(5, f"Sandbox validation failed after 3 attempts: {feedback}")

    level6 = level6_pac_eval(cfg, meta)

    summ = level1.get("summary") or level1
    final = {
        "run_id": meta["run_id"],
        "level_1": summ,
        "level_2": level2,
        "level_3": level3,
        "level_4": level4,
        "level_5_validation": level5_val,
        "level_5_inject": level5_inj,
        # Back-compat for scripts expecting diag["level_5"]["ok"] / policy_path
        "level_5": level5_inj
        if isinstance(level5_inj, dict)
        else {"ok": False, "policy_path": None},
        "level_6": level6,
    }
    write_json(_artifact_dir(meta["run_id"]) / "pipeline_summary.json", final)
    return final


# Back-compat aliases for tests / imports
level0_setup = level0_checkpoint_inventory

# Platform studio pipeline (Slice 2) — re-export for ``from k_llm_toc.diagnostic.pipeline import ...``
from k_llm_toc.diagnostic.platform_pipeline import (  # noqa: E402
    run_full_pipeline,
    run_level_0,
    run_level_1,
    run_level_2,
    run_level_3,
    run_level_4,
    run_level_5,
    run_level_6,
)
