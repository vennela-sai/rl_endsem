from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RolloutBatch:
    obs: torch.Tensor
    global_obs: torch.Tensor
    actions: torch.Tensor
    logp: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    values: torch.Tensor


class RolloutBuffer:
    def __init__(self, *, horizon: int, obs_dim: int, global_obs_dim: int, device: torch.device):
        self.horizon = horizon
        self.obs_dim = obs_dim
        self.global_obs_dim = global_obs_dim
        self.device = device
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.obs = torch.zeros((self.horizon, self.obs_dim), device=self.device)
        self.global_obs = torch.zeros((self.horizon, self.global_obs_dim), device=self.device)
        self.actions = torch.zeros((self.horizon,), dtype=torch.long, device=self.device)
        self.logp = torch.zeros((self.horizon,), device=self.device)
        self.rewards = torch.zeros((self.horizon,), device=self.device)
        self.dones = torch.zeros((self.horizon,), dtype=torch.float32, device=self.device)
        self.values = torch.zeros((self.horizon,), device=self.device)

    def add(
        self,
        *,
        obs: torch.Tensor,
        global_obs: torch.Tensor,
        action: torch.Tensor,
        logp: torch.Tensor,
        reward: float,
        done: bool,
        value: torch.Tensor,
    ) -> None:
        if self.t >= self.horizon:
            raise RuntimeError("Buffer overflow")
        self.obs[self.t] = obs
        self.global_obs[self.t] = global_obs
        self.actions[self.t] = action
        self.logp[self.t] = logp
        self.rewards[self.t] = float(reward)
        self.dones[self.t] = 1.0 if done else 0.0
        self.values[self.t] = value
        self.t += 1

    def get(self, *, allow_partial: bool = True) -> RolloutBatch:
        """
        Returns the collected portion of the rollout. For short runs where the final
        rollout is not full, set allow_partial=True (default).
        """
        if self.t == 0:
            raise RuntimeError("Buffer empty")
        if (not allow_partial) and self.t != self.horizon:
            raise RuntimeError(f"Buffer not full: {self.t}/{self.horizon}")
        sl = slice(0, self.t)
        return RolloutBatch(
            obs=self.obs[sl],
            global_obs=self.global_obs[sl],
            actions=self.actions[sl],
            logp=self.logp[sl],
            rewards=self.rewards[sl],
            dones=self.dones[sl],
            values=self.values[sl],
        )

