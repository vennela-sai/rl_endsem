from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


def build_kllm_mapping(prompt: str, *, template_id: str | None) -> Dict[str, Any]:
    """
    Produces a structured explanation mapping ANY user prompt to the K-LLM-TOC base:
    - Inner loop: learner (follower) trains (RL or supervised proxy)
    - Outer loop: semantic oracle generates stressors/curriculum/tactics
    - Bridge: saliency/attribution -> semantic query -> tactic synthesis
    - Proof: empirical eval + Hoeffding PAC-style bound + PAC-Bayes (McAllester-style) upper when level-6 runs
    """
    p = (prompt or "").lower()

    domain_tags: list[str] = []
    if any(k in p for k in ["traffic", "signal", "intersection", "junction"]):
        domain_tags.append("traffic_control")
    if any(k in p for k in ["vision", "image", "camera", "cnn", "yolo", "opencv"]):
        domain_tags.append("computer_vision")
    if any(k in p for k in ["multi-agent", "adversary", "teammate", "marl"]):
        domain_tags.append("marl")

    inner_loop = {
        "name": "Follower (Learner)",
        "what_runs": "Training loop that updates a policy/model from data (RL rollouts or supervised batches).",
        "this_project_instance": (
            "MAPPO (MARL) for MPE tasks"
            if template_id in (None, "mpe_simple_adversary")
            else "Single-agent PPO (template) or supervised vision baseline (CV upload)"
        ),
    }

    outer_loop = {
        "name": "Semantic Oracle (Curriculum/Red-team Generator)",
        "what_runs": "Generates executable stressors (tactics, scenarios, perturbations) to maximize learner regret/failure.",
        "this_project_instance": (
            "Wikipedia RAG + Aikipedia (Qwen coder) synthesizes adversary_policy code for MARL"
            if "marl" in domain_tags or template_id == "mpe_simple_adversary"
            else "Same stack on single-agent runs: Level-4 LLM emits additive reward_fn shaping from RAG-backed constraints "
            "(not a separate template oracle)."
        ),
    }

    bridge = {
        "name": "Neural-to-Semantic Bridge",
        "what_runs": "Attribution/saliency identifies weak features -> becomes semantic query -> informs tactic generation.",
        "this_project_instance": (
            "Captum Integrated Gradients on good-agent observations → bottleneck features → Wikipedia query seeds"
            if template_id == "mpe_simple_adversary"
            else "Captum saliency (when enabled for the run) plus live training signals feed Level-3 seeds for open-knowledge RAG."
        ),
    }

    proof = {
        "name": "Proof / Robustness Reporting",
        "what_runs": "Holdout evaluation + statistical bound on failure rate.",
        "this_project_instance": "Held-out rollouts in level_6_pac_eval.json: empirical failure rate + Hoeffding upper bound + PAC-Bayes (McAllester-style) upper using ln(K) with K = trainable parameter count; MARL exports also include ZSC/SDI when computed.",
    }

    return {
        "prompt": prompt,
        "template_id": template_id,
        "domain_tags": domain_tags,
        "kllm_toc_mapping": {
            "inner_loop": inner_loop,
            "outer_loop": outer_loop,
            "bridge": bridge,
            "proof": proof,
        },
        "note": (
            "This mapping is produced for every prompt so all projects remain explicitly grounded in the K-LLM-TOC base paper structure. "
            "Course methodology deck (inner vs outer loop alignment): C:\\\\Users\\\\moony\\\\Desktop\\\\rlmeth.pptx"
        ),
    }


def build_platform_kllm_mapping(
    *,
    run_id: str,
    user_prompt: str,
    env_type: str,
    algorithm: str,
    pillars_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Platform-wide artifact matching user-specified pillar JSON shape."""
    pc = pillars_context or {}
    marl = algorithm.upper() == "MAPPO"
    return {
        "schema_version": "2.0",
        "run_id": run_id,
        "job_created_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "status": pc.get("status", "RUNNING"),
        "user_prompt": user_prompt,
        "env_type": env_type,
        "algorithm": algorithm,
        "pillars": {
            "trigger": {
                "active": bool(pc.get("trigger_active", True)),
                "description": (
                    "Detect when evaluation/training behaviour crosses thresholds worth diagnosing "
                    "(MARL: adversary pressure; single-agent: return failure bands)."
                ),
                "events": pc.get("trigger_events", []),
            },
            "bridge": {
                "active": bool(pc.get("bridge_active", True)),
                "description": (
                    "Neural attribution (Captum IG when enabled) → open-knowledge RAG "
                    "(Wikipedia + arXiv by default; configurable) → seeds for LLM tactic synthesis."
                ),
                "top_features": pc.get("top_features", []),
                "wiki_seeds": pc.get("wiki_seeds", []),
                "codegen_retries": int(pc.get("codegen_retries", 0)),
                "env_resolution": pc.get("env_resolution"),
            },
            "script": {
                "active": bool(pc.get("script_active", True)),
                "description": (
                    "LLM writes challenger code (adversary_policy or reward shaping); sandbox-validated; "
                    "saved under artifacts as synthesized_adversary_policy.py / injection_manifest.json."
                ),
                "scripts_generated": int(pc.get("scripts_generated", 0)),
                "scripts_validated": int(pc.get("scripts_validated", 0)),
            },
            "proof": {
                "active": True,
                "description": "Holdout tactics eval + Hoeffding PAC bound + ZSC + SDI (+ sawtooth when injecting).",
                "zsc": pc.get("zsc"),
                "sdi": pc.get("sdi"),
                "hoeffding_bound": pc.get("hoeffding_bound"),
                "n_eval_episodes": pc.get("n_eval_episodes"),
            },
        },
    }

