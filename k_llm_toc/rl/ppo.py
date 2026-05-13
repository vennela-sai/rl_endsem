from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatch_size: int = 256


def compute_gae(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    *,
    last_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_non_terminal = 1.0 - dones[t]
        next_value = last_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


def ppo_update(
    *,
    policy: nn.Module,
    value_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    obs: torch.Tensor,
    global_obs: torch.Tensor,
    actions: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    cfg: PPOConfig,
    ewc: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], float] | None = None,
) -> dict[str, float]:
    # Flatten
    n = obs.shape[0]
    idx = torch.randperm(n, device=obs.device)

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    clip_fracs = []
    total_policy_loss = 0.0
    total_value_loss = 0.0
    total_entropy = 0.0
    total_approx_kl = 0.0

    for _ in range(cfg.epochs):
        for start in range(0, n, cfg.minibatch_size):
            mb = idx[start : start + cfg.minibatch_size]
            mb_obs = obs[mb]
            mb_gobs = global_obs[mb]
            mb_actions = actions[mb]
            mb_old_logp = old_logp[mb]
            mb_adv = advantages[mb]
            mb_returns = returns[mb]

            new_logp = policy.log_prob(mb_obs, mb_actions)
            ratio = (new_logp - mb_old_logp).exp()
            with torch.no_grad():
                clip_fracs.append(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())
                # PPO-style approximate KL (mean log-ratio); same minibatch as policy loss.
                total_approx_kl += float((mb_old_logp - new_logp).mean().item())

            pg_loss1 = -mb_adv * ratio
            pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
            policy_loss = torch.max(pg_loss1, pg_loss2).mean()

            vpred = value_fn(mb_gobs)
            value_loss = 0.5 * (mb_returns - vpred).pow(2).mean()

            # Entropy: discrete (Categorical) vs continuous (e.g. GaussianPolicy in single_agent_ppo).
            if hasattr(policy, "logits"):
                logits = policy.logits(mb_obs)
                dist = torch.distributions.Categorical(logits=logits)
                entropy = dist.entropy().mean()
            else:
                mean, logstd = policy.forward(mb_obs)
                std = logstd.exp()
                dist = torch.distributions.Normal(mean, std)
                entropy = dist.entropy().sum(-1).mean()

            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy
            if ewc is not None:
                anchor, fisher, lam = ewc
                for name, p in policy.named_parameters():
                    if name not in anchor or name not in fisher:
                        continue
                    a = anchor[name].to(device=p.device, dtype=p.dtype)
                    f = fisher[name].to(device=p.device, dtype=p.dtype)
                    loss = loss + (lam / 2.0) * (f * (p - a).pow(2)).sum()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(policy.parameters()) + list(value_fn.parameters()), cfg.max_grad_norm
            )
            optimizer.step()

            total_policy_loss += float(policy_loss.item())
            total_value_loss += float(value_loss.item())
            total_entropy += float(entropy.item())

    steps = cfg.epochs * math.ceil(n / cfg.minibatch_size)
    return {
        "policy_loss": total_policy_loss / steps,
        "value_loss": total_value_loss / steps,
        "entropy": total_entropy / steps,
        "clipfrac": sum(clip_fracs) / max(1, len(clip_fracs)),
        "approx_kl": total_approx_kl / max(1, steps),
    }

