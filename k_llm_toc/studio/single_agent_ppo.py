from __future__ import annotations

from dataclasses import dataclass
import threading
from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np
import torch

import torch.nn as nn

from k_llm_toc.rl.networks import DiscretePolicy, GaussianPolicy, ValueNet
from k_llm_toc.rl.ppo import PPOConfig, compute_gae, ppo_update
from k_llm_toc.utils.jsonl import write_jsonl
from k_llm_toc.studio.obs_action_adapters import ActionAdapter, clip_box_action, make_action_adapter, obs_dim, flatten_obs


@dataclass(frozen=True)
class SingleAgentPPOConfig:
    total_env_steps: int = 50_000
    rollout_horizon: int = 512
    lr: float = 3e-4
    seed: int = 0
    device: str = "cpu"
    gamma: float = 0.99
    gae_lambda: float = 0.95


def train_single_agent_ppo(
    *,
    env,
    cfg: SingleAgentPPOConfig,
    checkpoint_path: Path,
    metrics_path: Path,
    run_meta: Dict[str, Any],
    stop_event: threading.Event | None = None,
    progress_log: Callable[[str], None] | None = None,
    progress_log_interval_steps: int = 4096,
    init_checkpoint_path: Path | None = None,
) -> Dict[str, Any]:
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    raw_obs, _ = env.reset(seed=cfg.seed)
    o_dim = obs_dim(env.observation_space)
    act_adapter = make_action_adapter(env.action_space)

    if act_adapter.kind == "discrete":
        policy: nn.Module = DiscretePolicy(obs_dim=o_dim, act_dim=act_adapter.act_dim, hidden_dims=[128, 128]).to(device)
    else:
        policy = GaussianPolicy(o_dim, act_adapter.act_dim).to(device)

    value = ValueNet(in_dim=o_dim, hidden_dims=[128, 128]).to(device)
    if init_checkpoint_path is not None and init_checkpoint_path.is_file():
        try:
            blob = torch.load(init_checkpoint_path, map_location=device)
            if isinstance(blob, dict):
                if "policy" in blob:
                    policy.load_state_dict(blob["policy"], strict=False)
                if "value" in blob:
                    value.load_state_dict(blob["value"], strict=False)
        except Exception:
            pass
    opt = torch.optim.Adam(list(policy.parameters()) + list(value.parameters()), lr=cfg.lr, eps=1e-5)

    ppo_cfg = PPOConfig(gamma=cfg.gamma, gae_lambda=cfg.gae_lambda)
    write_jsonl(metrics_path, [{"record": "run_header", **run_meta}])

    # Rollout buffers
    obs_buf = torch.zeros((cfg.rollout_horizon, o_dim), dtype=torch.float32, device=device)
    act_buf = torch.zeros((cfg.rollout_horizon,), dtype=torch.long, device=device)
    act_box_buf = torch.zeros((cfg.rollout_horizon, act_adapter.act_dim), dtype=torch.float32, device=device)
    logp_buf = torch.zeros((cfg.rollout_horizon,), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((cfg.rollout_horizon,), dtype=torch.float32, device=device)
    done_buf = torch.zeros((cfg.rollout_horizon,), dtype=torch.float32, device=device)
    val_buf = torch.zeros((cfg.rollout_horizon,), dtype=torch.float32, device=device)

    global_step = 0
    last_prog_log_step = 0
    progress_first = True
    ep_ret = 0.0
    ep_len = 0
    episodes = 0
    last_ep_reward = 0.0

    obs = raw_obs
    while global_step < cfg.total_env_steps:
        if stop_event is not None and stop_event.is_set():
            break
        t = 0
        while t < cfg.rollout_horizon and global_step < cfg.total_env_steps:
            if stop_event is not None and stop_event.is_set():
                break
            o_np = flatten_obs(env.observation_space, obs)
            o = torch.tensor(o_np, device=device, dtype=torch.float32)
            with torch.no_grad():
                a, lp, _ = policy.sample(o)
                v = value(o)
            if act_adapter.kind == "discrete":
                env_action = int(a.item())
            else:
                act = a.detach().cpu().numpy().astype(np.float32).reshape(-1)
                env_action = clip_box_action(act_adapter, act)
            next_obs, reward, term, trunc, _ = env.step(env_action)
            done = bool(term or trunc)

            obs_buf[t] = o
            if act_adapter.kind == "discrete":
                act_buf[t] = torch.tensor(int(a.item()), device=device)
            else:
                act_box_buf[t] = a.detach().reshape(-1)
                act_buf[t] = 0
            logp_buf[t] = lp.detach()
            rew_buf[t] = float(reward)
            done_buf[t] = 1.0 if done else 0.0
            val_buf[t] = v.detach()

            ep_ret += float(reward)
            ep_len += 1
            global_step += 1
            t += 1

            obs = next_obs
            if done:
                episodes += 1
                last_ep_reward = float(ep_ret)
                write_jsonl(
                    metrics_path,
                    [
                        {
                            "record": "episode",
                            "global_step": global_step,
                            "episodes": episodes,
                            "ep_len": ep_len,
                            "ep_return": ep_ret,
                        }
                    ],
                )
                ep_ret = 0.0
                ep_len = 0
                obs, _ = env.reset(seed=cfg.seed + episodes)

        if stop_event is not None and stop_event.is_set():
            break

        with torch.no_grad():
            last_v = value(torch.tensor(flatten_obs(env.observation_space, obs), device=device, dtype=torch.float32))

        adv, ret = compute_gae(
            rew_buf[:t],
            done_buf[:t],
            val_buf[:t],
            last_value=last_v,
            gamma=ppo_cfg.gamma,
            gae_lambda=ppo_cfg.gae_lambda,
        )

        if act_adapter.kind == "discrete":
            stats = ppo_update(
                policy=policy,
                value_fn=value,
                optimizer=opt,
                obs=obs_buf[:t],
                global_obs=obs_buf[:t],  # single-agent critic uses local obs
                actions=act_buf[:t],
                old_logp=logp_buf[:t],
                advantages=adv,
                returns=ret,
                cfg=ppo_cfg,
            )
        else:
            # PPO update for Box actions using GaussianPolicy interface.
            stats = ppo_update(
                policy=policy,  # type: ignore[arg-type]
                value_fn=value,
                optimizer=opt,
                obs=obs_buf[:t],
                global_obs=obs_buf[:t],
                actions=act_box_buf[:t],  # type: ignore[arg-type]
                old_logp=logp_buf[:t],
                advantages=adv,
                returns=ret,
                cfg=ppo_cfg,
            )
        write_jsonl(metrics_path, [{"record": "update", "global_step": global_step, **stats}])

        if progress_log is not None and progress_log_interval_steps > 0:
            if (
                progress_first
                or global_step - last_prog_log_step >= progress_log_interval_steps
                or global_step >= cfg.total_env_steps
            ):
                progress_first = False
                last_prog_log_step = global_step
                progress_log(
                    f"PPO update step {global_step}/{cfg.total_env_steps} episodes={episodes} "
                    f"policy_loss={stats.get('policy_loss', 0.0):.4f} "
                    f"value_loss={stats.get('value_loss', 0.0):.4f} entropy={stats.get('entropy', 0.0):.4f}"
                )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    meta_out = {
        **run_meta,
        "policy_kind": "gaussian" if act_adapter.kind == "box" else "discrete",
        "obs_dim": o_dim,
        "act_dim": act_adapter.act_dim,
        "action_space_kind": act_adapter.kind,
    }
    torch.save(
        {"policy": policy.state_dict(), "value": value.state_dict(), "meta": meta_out},
        checkpoint_path,
    )
    write_jsonl(
        metrics_path,
        [{"episode": int(episodes), "final": True, "reward": float(last_ep_reward)}],
    )
    return {"global_step": global_step, "checkpoint": str(checkpoint_path)}

