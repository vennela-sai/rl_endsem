"""Curated notes for Expert-mode Gymnasium preflight (common pitfalls, not exhaustive)."""

from __future__ import annotations

# Keys matched as substrings of lowercased env_id (e.g. "Acrobot-v1" -> "acrobot").
_ENV_FRAG_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "acrobot",
        (
            "Reward is −1 per timestep until termination; if the agent never reaches the goal, "
            "episode return is −max_episode_steps (often −500). A flat −500 curve usually means "
            "timeout every episode, not a broken dashboard.",
            "Swing-up is hard; short budgets (e.g. 8k env steps) may show little or no improvement.",
        ),
    ),
    (
        "cartpole",
        (
            "Discrete actions {0,1}; observation is 4D continuous.",
            "Episode truncates at 500 steps; return is sum of +1 rewards until pole falls.",
        ),
    ),
    (
        "pendulum",
        (
            "Continuous torque action in [−max_torque, max_torque]; angle wraps.",
            "Reward in about [−16.27, 0]; good policies cluster near 0.",
        ),
    ),
    (
        "hopper",
        (
            "MuJoCo-style continuous Box action; ensure training script uses Gaussian policy branch.",
            "Early training can show unstable value loss; watch for NaNs if reward explodes.",
        ),
    ),
    (
        "halfcheetah",
        (
            "High-dimensional continuous control; needs enough steps and sensible learning rate.",
        ),
    ),
    (
        "walker",
        (
            "Like other MuJoCo locomotion tasks: continuous actions; falling early yields low return.",
        ),
    ),
    (
        "ant",
        (
            "8 legs, continuous actions; heavier than CartPole—CPU training can be slow.",
        ),
    ),
    (
        "frozenlake",
        (
            "Sparse 0/1 returns: 1 = goal, 0 = hole or not goal. For PAC, success threshold is often "
            "treated as return ≥ 1 when failure_threshold is left at 0.",
        ),
    ),
    (
        "mountaincar",
        (
            "Sparse reward at goal only; long episodes until policy discovers the swing pattern.",
        ),
    ),
    (
        "lunarlander",
        (
            "Continuous Box thrust; mixed discrete+continuous variants exist—check act_space_str.",
        ),
    ),
    (
        "breakout",
        (
            "Atari-style: may need ale/pygame stack; observation shape depends on wrappers.",
        ),
    ),
    (
        "inverteddoublependulum",
        (
            "Continuous control; reward shaped toward upright; value loss can grow before policy improves.",
        ),
    ),
)


def hints_for_gym_id(env_id: str) -> list[str]:
    """Return deduplicated hint lines for ``env_id`` (substring match, capped)."""
    key = (env_id or "").lower()
    seen: set[str] = set()
    out: list[str] = []
    for frag, msgs in _ENV_FRAG_HINTS:
        if frag not in key:
            continue
        for m in msgs:
            if m not in seen:
                seen.add(m)
                out.append(m)
            if len(out) >= 14:
                return out
    if not out:
        out.append(
            "Generic Gymnasium: confirm obs_space_str / act_space_str match your mental model "
            "before trusting Level-4 shaping code. Increase total_env_steps if learning is flat."
        )
    return out
