from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional


@dataclass(frozen=True)
class StudioTemplate:
    template_id: str
    display_name: str
    description: str
    keywords: list[str]


_TEMPLATES: Dict[str, StudioTemplate] = {}


def register_template(t: StudioTemplate) -> None:
    if t.template_id in _TEMPLATES:
        raise ValueError(f"Template already registered: {t.template_id}")
    _TEMPLATES[t.template_id] = t


def list_templates() -> list[StudioTemplate]:
    return [v for _, v in sorted(_TEMPLATES.items(), key=lambda kv: kv[0])]


def route_prompt_to_template(prompt: str) -> StudioTemplate | None:
    p = prompt.lower()
    # If prompt implies a Gymnasium env, force gymnasium_env template.
    if infer_gymnasium_env_id(prompt) is not None:
        return _TEMPLATES.get("gymnasium_env")
    best: tuple[int, StudioTemplate] | None = None
    for t in _TEMPLATES.values():
        score = sum(1 for k in t.keywords if k in p)
        if score <= 0:
            continue
        if best is None or score > best[0]:
            best = (score, t)
    return best[1] if best else None


def infer_gymnasium_env_id(prompt: str) -> str | None:
    """
    Heuristic mapping from natural language to common Gymnasium env IDs.
    This is best-effort; the UI still supports explicit env_id entry.
    """
    p = (prompt or "").lower()
    if "taxi" in p:
        return "Taxi-v4"
    if "cartpole" in p or "cart pole" in p:
        return "CartPole-v1"
    if "mountaincar" in p or "mountain car" in p:
        return "MountainCar-v0"
    if "acrobot" in p:
        return "Acrobot-v1"
    if "lunarlander" in p or "lunar lander" in p:
        return "LunarLander-v3"
    if "frozenlake" in p or "frozen lake" in p:
        return "FrozenLake-v1"
    if "cliffwalking" in p or "cliff walking" in p:
        return "CliffWalking-v1"
    return None


# v1 templates (more can be added later)
register_template(
    StudioTemplate(
        template_id="traffic_signal_queue_sim",
        display_name="Traffic signal control (queue-based simulator)",
        description="A lightweight queue-based traffic intersection simulator (no SUMO required).",
        keywords=["traffic", "signal", "intersection", "junction", "lights"],
    )
)
register_template(
    StudioTemplate(
        template_id="mpe_simple_adversary",
        display_name="MPE simple_adversary (K-LLM-TOC baseline)",
        description="PettingZoo MPE simple_adversary_v3 with 18/16 obs wrapper.",
        keywords=["mpe", "particle", "adversary", "pettingzoo", "landmark"],
    )
)
register_template(
    StudioTemplate(
        template_id="gymnasium_env",
        display_name="Gymnasium env (any installed env_id)",
        description="Train single-agent PPO on an installed Gymnasium env_id. Supports Discrete and Box actions (e.g. Taxi-v4, BipedalWalker-v3); not MultiDiscrete/Tuple actions.",
        keywords=["gym", "gymnasium", "openai gym", "taxi", "cartpole", "mujoco", "atari", "box2d"],
    )
)

