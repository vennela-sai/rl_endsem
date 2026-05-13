from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np
import torch
from gymnasium import spaces


def flatten_obs(obs_space: spaces.Space, obs: Any) -> np.ndarray:
    if isinstance(obs_space, spaces.Box):
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        return x
    if isinstance(obs_space, spaces.Discrete):
        n = int(obs_space.n)
        x = np.zeros((n,), dtype=np.float32)
        x[int(obs)] = 1.0
        return x
    if isinstance(obs_space, spaces.MultiDiscrete):
        parts = []
        for i, n in enumerate(obs_space.nvec):
            x = np.zeros((int(n),), dtype=np.float32)
            x[int(obs[i])] = 1.0
            parts.append(x)
        return np.concatenate(parts, axis=0)
    if isinstance(obs_space, spaces.Dict):
        parts = []
        for k, sp in obs_space.spaces.items():
            parts.append(flatten_obs(sp, obs[k]))
        return np.concatenate(parts, axis=0)
    raise NotImplementedError(f"Unsupported observation space: {obs_space}")


def obs_dim(obs_space: spaces.Space) -> int:
    dummy = obs_space.sample()
    return int(flatten_obs(obs_space, dummy).shape[0])


@dataclass(frozen=True)
class ActionAdapter:
    kind: str  # discrete|box
    act_dim: int
    low: np.ndarray | None = None
    high: np.ndarray | None = None


def make_action_adapter(act_space: spaces.Space) -> ActionAdapter:
    if isinstance(act_space, spaces.Discrete):
        return ActionAdapter(kind="discrete", act_dim=int(act_space.n))
    if isinstance(act_space, spaces.Box):
        low = np.asarray(act_space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(act_space.high, dtype=np.float32).reshape(-1)
        return ActionAdapter(kind="box", act_dim=int(low.shape[0]), low=low, high=high)
    raise NotImplementedError(
        f"Unsupported action space: {act_space}. "
        "Single-agent PPO in this platform supports Discrete and Box only "
        "(not MultiDiscrete Tuple, etc.)."
    )


def ppo_action_for_env(adapter: ActionAdapter, a: torch.Tensor) -> Any:
    """Map policy sample tensor to a Gymnasium ``env.step`` action (int or clipped Box array)."""
    if adapter.kind == "discrete":
        return int(a.item())
    act = a.detach().cpu().numpy().astype(np.float32).reshape(-1)
    return clip_box_action(adapter, act)


def clip_box_action(adapter: ActionAdapter, action: np.ndarray) -> np.ndarray:
    assert adapter.kind == "box"
    return np.clip(action, adapter.low, adapter.high).astype(np.float32)

