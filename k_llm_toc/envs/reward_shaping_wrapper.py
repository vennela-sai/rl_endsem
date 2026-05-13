"""Wrap a Gymnasium env to add Level-4 synthesized reward shaping (real additive bonus)."""

from __future__ import annotations

import inspect
from typing import Any, Callable

import gymnasium as gym
import numpy as np

# Level-4 / Level-5 contract: required prefix + optional extras (LLMs often add ``done``).
REWARD_FN_REQUIRED_PARAMS = ("obs", "action", "next_obs", "step")
REWARD_FN_OPTIONAL_PARAMS = frozenset({"done", "terminated", "truncated", "info"})


def call_synthesized_reward_fn(
    fn: Callable[..., Any],
    prev_obs: Any,
    action: Any,
    next_obs: Any,
    step_idx: int,
    *,
    terminated: bool,
    truncated: bool,
    info: Any,
) -> float:
    """
    Invoke ``reward_fn`` with the parameter order declared on ``fn``.
    Required leading parameters: ``obs``, ``action``, ``next_obs``, ``step``.
    Optional names (in any order after step): ``done``, ``terminated``, ``truncated``, ``info``.
    """
    names = list(inspect.signature(fn).parameters.keys())
    if len(names) < 4 or tuple(names[:4]) != REWARD_FN_REQUIRED_PARAMS:
        raise TypeError(
            "reward_fn must declare (obs, action, next_obs, step, ...) in that order; "
            f"got {names!r}"
        )
    for n in names[4:]:
        if n not in REWARD_FN_OPTIONAL_PARAMS:
            raise TypeError(
                f"unsupported reward_fn parameter {n!r}; allowed after step: {sorted(REWARD_FN_OPTIONAL_PARAMS)}"
            )
    done_v = bool(terminated or truncated)
    info_d = info if isinstance(info, dict) else {}
    vals: dict[str, Any] = {
        "obs": prev_obs,
        "action": action,
        "next_obs": next_obs,
        "step": step_idx,
        "done": done_v,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "info": info_d,
    }
    return float(fn(*[vals[nm] for nm in names]))


class RewardShapingWrapper(gym.Wrapper):
    """
    r_total = r_env + scale * bonus where bonus comes from injected ``reward_fn``.
    Expected signature: reward_fn(prev_obs, action, next_obs, step:int) -> float
    (matches diagnostic / sandbox conventions).
    """

    def __init__(
        self,
        env: gym.Env,
        reward_fn: Callable[..., Any],
        *,
        scale: float = 1.0,
    ) -> None:
        super().__init__(env)
        self._reward_fn = reward_fn
        self._scale = float(scale)
        self._step_idx = 0
        self._last_obs: Any = None

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        self._step_idx = 0
        obs, info = self.env.reset(seed=seed, options=options)
        self._last_obs = obs
        return obs, info

    def step(self, action):
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_idx += 1
        bonus = 0.0
        try:
            a_int = int(action) if isinstance(action, (int, np.integer)) else action
            bonus = call_synthesized_reward_fn(
                self._reward_fn,
                self._last_obs,
                a_int,
                next_obs,
                self._step_idx,
                terminated=bool(terminated),
                truncated=bool(truncated),
                info=info,
            )
        except Exception:
            bonus = 0.0
        shaped = float(reward) + self._scale * bonus
        self._last_obs = next_obs
        if not isinstance(info, dict):
            info = {}
        info = {**info, "reward_shaping_bonus": bonus, "reward_env": float(reward)}
        return next_obs, shaped, terminated, truncated, info
