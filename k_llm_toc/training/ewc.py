"""Elastic Weight Consolidation (EWC) helpers — diagonal Fisher approximation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def estimate_fisher_diagonal(
    policy: nn.Module,
    obs: torch.Tensor,
    actions: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Diagonal Fisher ~ E[g_i^2] using gradients of negative mean log-likelihood."""
    policy.train()
    policy.zero_grad(set_to_none=True)
    logp = policy.log_prob(obs, actions)
    loss = -logp.mean()
    loss.backward()
    fisher: dict[str, torch.Tensor] = {}
    for name, p in policy.named_parameters():
        if p.grad is None:
            continue
        fisher[name] = (p.grad.detach().clone() ** 2).to(dtype=torch.float32)
    policy.zero_grad(set_to_none=True)
    return fisher


def clone_params_cpu(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone().cpu() for name, p in module.named_parameters()}


def compute_good_policy_fisher_snapshot(
    *,
    bundle: Any,
    device: torch.device,
    obs_batch_good: torch.Tensor,
    actions_batch_good: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Return (anchor weights CPU, Fisher diagonal on CPU) for ``bundle.good_policy``."""
    bundle.good_policy.to(device)
    obs_batch_good = obs_batch_good.to(device)
    actions_batch_good = actions_batch_good.to(device)
    anchor = clone_params_cpu(bundle.good_policy)
    fisher = estimate_fisher_diagonal(bundle.good_policy, obs_batch_good, actions_batch_good)
    fisher_cpu = {k: v.cpu() for k, v in fisher.items()}
    return anchor, fisher_cpu


def fisher_importance_vector(fisher: dict[str, torch.Tensor]) -> dict[str, float]:
    """Scalar importance per parameter tensor (mean Fisher diagonal) for UI heatmaps."""
    out: dict[str, float] = {}
    for name, t in fisher.items():
        out[name] = float(t.mean().item())
    return out


def snapshot_ewc_from_checkpoint(
    ckpt_path: Path,
    *,
    make_env: Any,
    max_cycles: int,
    seed: int,
    device: torch.device,
    n_steps: int = 512,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """
    Load MAPPO bundle from ``ckpt_path``, rollout ``n_steps`` with the current
    policies, and compute diagonal Fisher + anchor for ``good_policy`` only.
    """
    from k_llm_toc.rl.mappo import MAPPOAgentBundle

    bundle, _ = MAPPOAgentBundle.load(ckpt_path, device=device)
    env = make_env(max_cycles=max_cycles)
    obs, _ = env.reset(seed=seed + 1337)

    def build_global(o: dict[str, Any]) -> torch.Tensor:
        import torch

        g0 = torch.tensor(o["agent_0"], device=device, dtype=torch.float32)
        g1 = torch.tensor(o["agent_1"], device=device, dtype=torch.float32)
        a0 = torch.tensor(o["adversary_0"], device=device, dtype=torch.float32)
        return torch.cat([g0, g1, a0], dim=0)

    g0_obs: list[torch.Tensor] = []
    g0_act: list[torch.Tensor] = []
    steps = 0
    while steps < n_steps:
        g0 = torch.tensor(obs["agent_0"], device=device, dtype=torch.float32)
        g1 = torch.tensor(obs["agent_1"], device=device, dtype=torch.float32)
        a0 = torch.tensor(obs["adversary_0"], device=device, dtype=torch.float32)
        act_g0, _, _ = bundle.good_policy.sample(g0)
        act_g1, _, _ = bundle.good_policy.sample(g1)
        act_a0, _, _ = bundle.adv_policy.sample(a0)
        actions = {
            "agent_0": int(act_g0.item()),
            "agent_1": int(act_g1.item()),
            "adversary_0": int(act_a0.item()),
        }
        next_obs, _, terminations, truncations, _ = env.step(actions)
        done = any(terminations.values()) or any(truncations.values())
        g0_obs.append(g0)
        g0_act.append(act_g0.detach().float())
        steps += 1
        obs = next_obs
        if done:
            obs, _ = env.reset(seed=seed + 1337 + steps)

    import torch

    obs_t = torch.stack(g0_obs, dim=0)
    act_t = torch.stack(g0_act, dim=0).squeeze(-1) if act_t.dim() > act_t.dim() else torch.stack(g0_act, dim=0)
    act_t = torch.stack(g0_act, dim=0)
    return compute_good_policy_fisher_snapshot(bundle=bundle, device=device, obs_batch_good=obs_t, actions_batch_good=act_t)


def save_fisher_artifact(path: Path, fisher: dict[str, torch.Tensor], anchor_norms: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fisher_mean_per_param": {k: float(v.mean().item()) for k, v in fisher.items()},
        "anchor_l2_per_param": anchor_norms,
    }
    path.write_text(__import__("json").dumps(payload, indent=2), encoding="utf-8")
