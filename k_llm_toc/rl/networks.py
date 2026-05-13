from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: list[int], out_dim: int, *, activation=nn.Tanh):
        super().__init__()
        dims = [in_dim] + hidden_dims
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(a, b))
            layers.append(activation())
        layers.append(nn.Linear(dims[-1], out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DiscretePolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: list[int]):
        super().__init__()
        self.mlp = MLP(obs_dim, hidden_dims, act_dim)

    def logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(obs)

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.logits(obs)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        logp = dist.log_prob(action)
        ent = dist.entropy()
        return action, logp, ent

    def log_prob(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        logits = self.logits(obs)
        dist = torch.distributions.Categorical(logits=logits)
        return dist.log_prob(action)


class GaussianPolicy(nn.Module):
    """Diagonal Gaussian policy for Box (continuous) action spaces."""

    def __init__(self, in_dim: int, act_dim: int):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        self.mean = nn.Linear(128, act_dim)
        self.logstd = nn.Parameter(torch.zeros(act_dim))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        return self.mean(h), self.logstd

    def sample(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, logstd = self.forward(x)
        std = logstd.exp()
        dist = torch.distributions.Normal(mean, std)
        a = dist.sample()
        logp = dist.log_prob(a).sum(-1)
        ent = dist.entropy().sum(-1)
        return a, logp, ent

    def log_prob(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        mean, logstd = self.forward(x)
        std = logstd.exp()
        dist = torch.distributions.Normal(mean, std)
        return dist.log_prob(a).sum(-1)


class ValueNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: list[int]):
        super().__init__()
        self.mlp = MLP(in_dim, hidden_dims, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x).squeeze(-1)

