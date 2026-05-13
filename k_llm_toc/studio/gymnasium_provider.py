from __future__ import annotations

import contextlib
import io
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import gymnasium as gym
from gymnasium.envs.registration import registry

from k_llm_toc.envs.internal_registry import ensure_internal_envs_registered

ensure_internal_envs_registered()

try:
    # Legacy ``gym`` prints an unmaintained-project banner to stderr on import; Shimmy pulls ``gym`` in.
    with contextlib.redirect_stderr(io.StringIO()):
        import shimmy  # noqa: F401 - registers GymV21/GymV26 entry points (replaces Gymnasium stubs).
except ImportError:
    pass


def gym_make_kwargs(env_id: str) -> dict[str, Any]:
    """Extra kwargs for ``gymnasium.make(env_id, **kwargs)``.

    Shimmy's legacy-Gym compatibility layers are not standalone envs: they require an inner
    legacy ``env_id`` (see ``shimmy.openai_gym_compatibility``). Explore Envs uses a tiny
    probe env so preflight can succeed when Shimmy + ``gym`` are installed.
    """
    if env_id in ("GymV21Environment-v0", "GymV26Environment-v0"):
        return {"env_id": "CartPole-v1"}
    return {}


@dataclass(frozen=True)
class EnvPreflight:
    env_id: str
    exists_in_registry: bool
    can_make: bool
    obs_space: str | None = None
    act_space: str | None = None
    error: str | None = None


def list_gymnasium_env_ids() -> list[str]:
    return sorted(list(registry.keys()))


def preflight_gymnasium_env(env_id: str) -> EnvPreflight:
    exists = env_id in registry
    if not exists:
        return EnvPreflight(env_id=env_id, exists_in_registry=False, can_make=False, error="Not in registry")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            env = gym.make(env_id, **gym_make_kwargs(env_id))
        obs_space = str(env.observation_space)
        act_space = str(env.action_space)
        env.close()
        return EnvPreflight(
            env_id=env_id,
            exists_in_registry=True,
            can_make=True,
            obs_space=obs_space,
            act_space=act_space,
        )
    except Exception as e:  # noqa: BLE001
        return EnvPreflight(
            env_id=env_id,
            exists_in_registry=True,
            can_make=False,
            error=f"{type(e).__name__}: {e}",
        )


def make_gymnasium_env(env_id: str, *, seed: int = 0, max_episode_steps: int | None = None):
    # Keep it simple; wrappers can be added later.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        env = gym.make(env_id, **gym_make_kwargs(env_id))
    if max_episode_steps is not None:
        env = gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)
    env.reset(seed=seed)
    return env

