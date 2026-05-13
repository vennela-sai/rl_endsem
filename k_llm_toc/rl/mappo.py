from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import torch
import torch.nn as nn

from k_llm_toc.rl.buffer import RolloutBuffer
from k_llm_toc.rl.networks import DiscretePolicy, ValueNet
from k_llm_toc.rl.ppo import PPOConfig, compute_gae, ppo_update
from k_llm_toc.training.entropy_monitor import SystemEntropyMonitor
from k_llm_toc.training.ewc import compute_good_policy_fisher_snapshot, save_fisher_artifact


@dataclass(frozen=True)
class MAPPOConfig:
    # Env
    max_cycles: int = 25
    # Training
    total_env_steps: int = 200_000
    rollout_horizon: int = 512
    lr: float = 3e-4
    seed: int = 0
    device: str = "cpu"
    # PPO
    ppo: PPOConfig = PPOConfig()
    # Optional Information Bottleneck (IB)-style regularizer (PPT novelty)
    ib_beta: float = 0.0  # 0 disables
    # Entropy stagnation trigger (joint policy entropy, factorized sum)
    entropy_stagnation_tau: float = 0.0  # <=0 disables logging/trigger
    entropy_stagnation_k: int = 3
    # EWC on good_policy when continuing from init_checkpoint (anti-forgetting)
    ewc_lambda: float = 0.0  # <=0 disables
    # Stop early when joint-policy entropy stabilizes (resource efficiency)
    entropy_early_stop_enabled: bool = False
    entropy_early_stop_window: int = 5
    entropy_early_stop_std: float = 0.03
    entropy_early_stop_min_steps: int = 2048


class MAPPOAgentBundle(nn.Module):
    """
    Minimal MAPPO-ish bundle:
    - Shared good policy for both good agents (obs 18 -> act 5)
    - Separate adversary policy (obs 16 -> act 5)
    - Centralized critics take concatenated obs (18+18+16=52)
    """

    def __init__(self, *, device: torch.device, good_obs_dim: int, adv_obs_dim: int, act_dim: int):
        super().__init__()
        self.device = device
        self.good_obs_dim = good_obs_dim
        self.adv_obs_dim = adv_obs_dim
        self.act_dim = act_dim
        global_dim = good_obs_dim + good_obs_dim + adv_obs_dim
        self.good_policy = DiscretePolicy(obs_dim=good_obs_dim, act_dim=act_dim, hidden_dims=[128, 128]).to(device)
        self.adv_policy = DiscretePolicy(obs_dim=adv_obs_dim, act_dim=act_dim, hidden_dims=[128, 128]).to(device)
        self.good_value = ValueNet(in_dim=global_dim, hidden_dims=[256, 256]).to(device)
        self.adv_value = ValueNet(in_dim=global_dim, hidden_dims=[256, 256]).to(device)

    def save(self, path: Path, *, extra: Dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Keep extras JSON-serializable to avoid torch.load safety issues.
        payload = {"state_dict": self.state_dict(), "extra": extra or {}}
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path, *, device: torch.device) -> Tuple["MAPPOAgentBundle", Dict[str, Any]]:
        # This checkpoint is created locally by this project; load trusted extras.
        payload = torch.load(path, map_location=device, weights_only=False)
        extra = payload.get("extra", {}) or {}
        dims = extra.get("obs_dims", {"good": 18, "adv": 16, "act": 5})
        bundle = cls(
            device=device,
            good_obs_dim=int(dims.get("good", 18)),
            adv_obs_dim=int(dims.get("adv", 16)),
            act_dim=int(dims.get("act", 5)),
        )
        bundle.load_state_dict(payload["state_dict"])
        return bundle, extra


def _set_seed(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_mappo(
    *,
    make_env,
    cfg: MAPPOConfig,
    checkpoint_path: Path,
    metrics_path: Path,
    run_meta: Dict[str, Any],
    init_checkpoint: Path | None = None,
    adv_override_policy: Callable[[list[float], int, Any], int] | None = None,
    train_adversary: bool = True,
    stop_event: threading.Event | None = None,
    entropy_monitor: SystemEntropyMonitor | None = None,
    progress_log: Callable[[str], None] | None = None,
    progress_log_interval_steps: int = 4096,
) -> Dict[str, Any]:
    _set_seed(cfg.seed)
    device = torch.device(cfg.device)
    env = make_env(max_cycles=cfg.max_cycles)
    obs, _ = env.reset(seed=cfg.seed)
    good_obs_dim = int(env.observation_space("agent_0").shape[0])
    adv_obs_dim = int(env.observation_space("adversary_0").shape[0])
    act_dim = int(env.action_space("agent_0").n)
    global_obs_dim = good_obs_dim + good_obs_dim + adv_obs_dim

    if init_checkpoint and init_checkpoint.exists():
        bundle, _ = MAPPOAgentBundle.load(init_checkpoint, device=device)
    else:
        bundle = MAPPOAgentBundle(
            device=device, good_obs_dim=good_obs_dim, adv_obs_dim=adv_obs_dim, act_dim=act_dim
        )
    if cfg.entropy_stagnation_tau > 0 and entropy_monitor is None:
        entropy_monitor = SystemEntropyMonitor(
            tau=cfg.entropy_stagnation_tau,
            consecutive_required=cfg.entropy_stagnation_k,
        )
    opt = torch.optim.Adam(bundle.parameters(), lr=cfg.lr, eps=1e-5)

    # Buffers per agent role (single env; treat each timestep as a sample)
    good0_buf = RolloutBuffer(
        horizon=cfg.rollout_horizon, obs_dim=good_obs_dim, global_obs_dim=global_obs_dim, device=device
    )
    good1_buf = RolloutBuffer(
        horizon=cfg.rollout_horizon, obs_dim=good_obs_dim, global_obs_dim=global_obs_dim, device=device
    )
    adv_buf = RolloutBuffer(
        horizon=cfg.rollout_horizon, obs_dim=adv_obs_dim, global_obs_dim=global_obs_dim, device=device
    )

    from k_llm_toc.utils.jsonl import write_jsonl

    rm: Dict[str, Any] = dict(run_meta)
    rm.setdefault("good_team_failure_threshold", -5.0)
    write_jsonl(metrics_path, [{"record": "run_header", **rm}])
    _train_ctx: Dict[str, Any] = {
        k: rm[k]
        for k in ("phase", "inject_round", "tactic_id")
        if k in rm and rm.get(k) is not None and str(rm.get(k)) != ""
    }
    _train_ctx["good_team_failure_threshold"] = float(rm["good_team_failure_threshold"])
    adv_rng = None
    if adv_override_policy is not None:
        import random as _random

        adv_rng = _random.Random(cfg.seed)

    global_step = 0
    last_prog_log_step = 0
    progress_first = True
    episode_return = {"agent_0": 0.0, "agent_1": 0.0, "adversary_0": 0.0}
    episode_len = 0
    episodes = 0
    ewc_pending = bool(cfg.ewc_lambda > 0 and init_checkpoint is not None and init_checkpoint.exists())
    entr_early_hist: list[float] = []
    ewc_bundle: tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], float] | None = None

    def build_global(o: Dict[str, Any]) -> torch.Tensor:
        # Stable ordering for this env
        g0 = torch.tensor(o["agent_0"], device=device, dtype=torch.float32)
        g1 = torch.tensor(o["agent_1"], device=device, dtype=torch.float32)
        a0 = torch.tensor(o["adversary_0"], device=device, dtype=torch.float32)
        return torch.cat([g0, g1, a0], dim=0)

    while global_step < cfg.total_env_steps:
        if stop_event is not None and stop_event.is_set():
            break
        good0_buf.reset()
        good1_buf.reset()
        adv_buf.reset()
        adv_action_counts = [0] * act_dim
        adv_action_oob = 0

        for _ in range(cfg.rollout_horizon):
            if stop_event is not None and stop_event.is_set():
                break
            gobs = build_global(obs)
            g0 = torch.tensor(obs["agent_0"], device=device, dtype=torch.float32)
            g1 = torch.tensor(obs["agent_1"], device=device, dtype=torch.float32)
            a0 = torch.tensor(obs["adversary_0"], device=device, dtype=torch.float32)

            # Sample actions
            act_g0, logp_g0, _ = bundle.good_policy.sample(g0)
            act_g1, logp_g1, _ = bundle.good_policy.sample(g1)
            if adv_override_policy is None:
                act_a0, logp_a0, _ = bundle.adv_policy.sample(a0)
            else:
                # No logp/entropy for scripted adversary.
                act_a0 = torch.tensor(
                    int(adv_override_policy(obs["adversary_0"].tolist(), global_step, adv_rng)),
                    device=device,
                )
                logp_a0 = torch.tensor(0.0, device=device)

            # Values
            val_g = bundle.good_value(gobs)
            val_a = bundle.adv_value(gobs)

            actions = {
                "agent_0": int(act_g0.item()),
                "agent_1": int(act_g1.item()),
                "adversary_0": int(act_a0.item()),
            }
            ai_adv = int(act_a0.item())
            if 0 <= ai_adv < act_dim:
                adv_action_counts[ai_adv] += 1
            else:
                adv_action_oob += 1
            next_obs, rewards, terminations, truncations, _ = env.step(actions)
            done = any(terminations.values()) or any(truncations.values())

            # Store
            good0_buf.add(
                obs=g0,
                global_obs=gobs,
                action=act_g0.detach(),
                logp=logp_g0.detach(),
                reward=float(rewards["agent_0"]),
                done=done,
                value=val_g.detach(),
            )
            good1_buf.add(
                obs=g1,
                global_obs=gobs,
                action=act_g1.detach(),
                logp=logp_g1.detach(),
                reward=float(rewards["agent_1"]),
                done=done,
                value=val_g.detach(),
            )
            adv_buf.add(
                obs=a0,
                global_obs=gobs,
                action=act_a0.detach(),
                logp=logp_a0.detach(),
                reward=float(rewards["adversary_0"]),
                done=done,
                value=val_a.detach(),
            )

            for k in episode_return:
                episode_return[k] += float(rewards[k])
            episode_len += 1
            global_step += 1

            obs = next_obs
            if done:
                episodes += 1
                gsum = float(episode_return["agent_0"] + episode_return["agent_1"])
                thr = float(rm.get("good_team_failure_threshold", -5.0))
                eprec: Dict[str, Any] = {
                    "record": "episode",
                    "global_step": global_step,
                    "episodes": episodes,
                    "ep_len": episode_len,
                    "ep_return_agent_0": episode_return["agent_0"],
                    "ep_return_agent_1": episode_return["agent_1"],
                    "ep_return_adversary_0": episode_return["adversary_0"],
                    "good_team_return_sum": gsum,
                    "good_team_failure_threshold": thr,
                    "goal_protected": bool(gsum >= thr),
                    **_train_ctx,
                }
                write_jsonl(metrics_path, [eprec])
                episode_return = {"agent_0": 0.0, "agent_1": 0.0, "adversary_0": 0.0}
                episode_len = 0
                obs, _ = env.reset(seed=cfg.seed + episodes)

            if global_step >= cfg.total_env_steps:
                break

        if stop_event is not None and stop_event.is_set():
            break

        hist_row: Dict[str, Any] = {
            "record": "adv_action_rollout",
            "global_step": global_step,
            "act_dim": act_dim,
            "adv_action_counts": [int(c) for c in adv_action_counts],
            "adv_actions_in_range": int(sum(adv_action_counts)),
            "adv_actions_total": int(sum(adv_action_counts) + adv_action_oob),
            "adv_action_out_of_range": int(adv_action_oob),
        }
        hist_row.update(_train_ctx)
        write_jsonl(metrics_path, [hist_row])

        # Bootstrap last value
        with torch.no_grad():
            gobs_last = build_global(obs)
            last_val_g = bundle.good_value(gobs_last)
            last_val_a = bundle.adv_value(gobs_last)

        # Update good policy (aggregate both good agents' samples)
        b0 = good0_buf.get()
        b1 = good1_buf.get()
        obs_g = torch.cat([b0.obs, b1.obs], dim=0)
        gobs_g = torch.cat([b0.global_obs, b1.global_obs], dim=0)
        acts_g = torch.cat([b0.actions, b1.actions], dim=0)
        oldlogp_g = torch.cat([b0.logp, b1.logp], dim=0)
        # Compute GAE per-buffer to keep last_value scalar per trajectory.
        adv0, ret0 = compute_gae(
            b0.rewards,
            b0.dones,
            b0.values,
            last_value=last_val_g.detach(),
            gamma=cfg.ppo.gamma,
            gae_lambda=cfg.ppo.gae_lambda,
        )
        adv1, ret1 = compute_gae(
            b1.rewards,
            b1.dones,
            b1.values,
            last_value=last_val_g.detach(),
            gamma=cfg.ppo.gamma,
            gae_lambda=cfg.ppo.gae_lambda,
        )
        adv_g = torch.cat([adv0, adv1], dim=0)
        ret_g = torch.cat([ret0, ret1], dim=0)

        # Update adversary policy
        ba = adv_buf.get()
        adv_a, ret_a = compute_gae(
            ba.rewards, ba.dones, ba.values, last_value=last_val_a.detach(), gamma=cfg.ppo.gamma, gae_lambda=cfg.ppo.gae_lambda
        )

        if ewc_pending:
            anchor, fisher = compute_good_policy_fisher_snapshot(
                bundle=bundle,
                device=device,
                obs_batch_good=obs_g[: min(512, obs_g.shape[0])],
                actions_batch_good=acts_g[: min(512, acts_g.shape[0])],
            )
            ewc_bundle = (anchor, fisher, float(cfg.ewc_lambda))
            ewc_pending = False
            try:
                norms = {k: float(v.float().norm().item()) for k, v in anchor.items()}
                save_fisher_artifact(metrics_path.parent / "fisher_importance_good.json", fisher, norms)
            except Exception:
                pass

        ewc_good = None
        if ewc_bundle is not None:
            anchor, fisher, lam = ewc_bundle
            ewc_good = (
                {k: v.to(device=device) for k, v in anchor.items()},
                {k: v.to(device=device) for k, v in fisher.items()},
                lam,
            )

        stats_g = ppo_update(
            policy=bundle.good_policy,
            value_fn=bundle.good_value,
            optimizer=opt,
            obs=obs_g,
            global_obs=gobs_g,
            actions=acts_g,
            old_logp=oldlogp_g,
            advantages=adv_g,
            returns=ret_g,
            cfg=cfg.ppo,
            ewc=ewc_good,
        )
        stats_a = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "clipfrac": 0.0, "approx_kl": None}
        if train_adversary and adv_override_policy is None:
            stats_a = ppo_update(
                policy=bundle.adv_policy,
                value_fn=bundle.adv_value,
                optimizer=opt,
                obs=ba.obs,
                global_obs=ba.global_obs,
                actions=ba.actions,
                old_logp=ba.logp,
                advantages=adv_a,
                returns=ret_a,
                cfg=cfg.ppo,
            )

        rec: Dict[str, Any] = {
            "record": "update",
            "global_step": global_step,
            "good_policy_loss": stats_g["policy_loss"],
            "good_value_loss": stats_g["value_loss"],
            "good_entropy": stats_g["entropy"],
            "good_clipfrac": stats_g.get("clipfrac"),
            "good_approx_kl": stats_g.get("approx_kl"),
            "adv_policy_loss": stats_a["policy_loss"],
            "adv_value_loss": stats_a["value_loss"],
            "adv_entropy": stats_a["entropy"],
            "adv_clipfrac": stats_a.get("clipfrac"),
            "adv_approx_kl": stats_a.get("approx_kl"),
        }
        rec.update(_train_ctx)
        if cfg.entropy_stagnation_tau > 0 and entropy_monitor is not None:
            mb = min(256, b0.obs.shape[0])
            with torch.no_grad():
                d0 = torch.distributions.Categorical(logits=bundle.good_policy.logits(b0.obs[:mb]))
                d1 = torch.distributions.Categorical(logits=bundle.good_policy.logits(b1.obs[:mb]))
                h_joint = d0.entropy().mean() + d1.entropy().mean()
                if adv_override_policy is None:
                    da = torch.distributions.Categorical(logits=bundle.adv_policy.logits(ba.obs[:mb]))
                    h_joint = h_joint + da.entropy().mean()
                h_val = float(h_joint.item())
            trig = entropy_monitor.observe(h_val)
            rec["joint_policy_entropy"] = h_val
            rec["entropy_stagnation_consecutive"] = entropy_monitor.consecutive
            rec["entropy_stagnation_triggered"] = trig
        if cfg.entropy_early_stop_enabled:
            mb2 = min(256, b0.obs.shape[0])
            with torch.no_grad():
                d0e = torch.distributions.Categorical(logits=bundle.good_policy.logits(b0.obs[:mb2]))
                d1e = torch.distributions.Categorical(logits=bundle.good_policy.logits(b1.obs[:mb2]))
                h_e = d0e.entropy().mean() + d1e.entropy().mean()
                if adv_override_policy is None:
                    dae = torch.distributions.Categorical(logits=bundle.adv_policy.logits(ba.obs[:mb2]))
                    h_e = h_e + dae.entropy().mean()
                h_early = float(h_e.item())
            entr_early_hist.append(h_early)
            w = max(2, cfg.entropy_early_stop_window)
            if len(entr_early_hist) > w:
                entr_early_hist = entr_early_hist[-w:]
            rec["joint_entropy_early_stop_series_tail"] = entr_early_hist[-3:]
            if (
                len(entr_early_hist) >= w
                and global_step >= cfg.entropy_early_stop_min_steps
            ):
                import statistics

                if statistics.pstdev(entr_early_hist) < cfg.entropy_early_stop_std:
                    rec["entropy_early_stop"] = True
                    write_jsonl(metrics_path, [rec])
                    if progress_log is not None:
                        progress_log(
                            f"MAPPO early_stop entropy_flat global_step={global_step}/{cfg.total_env_steps} "
                            f"episodes={episodes}"
                        )
                    break
        write_jsonl(metrics_path, [rec])

        if progress_log is not None and progress_log_interval_steps > 0:
            if (
                progress_first
                or global_step - last_prog_log_step >= progress_log_interval_steps
                or global_step >= cfg.total_env_steps
            ):
                progress_first = False
                last_prog_log_step = global_step
                progress_log(
                    f"MAPPO update step {global_step}/{cfg.total_env_steps} episodes={episodes} "
                    f"good_pi={stats_g['policy_loss']:.4f} good_ent={stats_g['entropy']:.4f} "
                    f"adv_pi={stats_a['policy_loss']:.4f} adv_ent={stats_a['entropy']:.4f}"
                )

        # Periodic checkpoint
        if global_step % max(10_000, cfg.rollout_horizon) < cfg.rollout_horizon:
            bundle.save(
                checkpoint_path,
                extra={
                    "global_step": global_step,
                    "cfg": {
                        "max_cycles": cfg.max_cycles,
                        "total_env_steps": cfg.total_env_steps,
                        "rollout_horizon": cfg.rollout_horizon,
                        "lr": cfg.lr,
                        "seed": cfg.seed,
                        "device": cfg.device,
                        "ppo": cfg.ppo.__dict__,
                        "ib_beta": cfg.ib_beta,
                        "entropy_stagnation_tau": cfg.entropy_stagnation_tau,
                        "entropy_stagnation_k": cfg.entropy_stagnation_k,
                        "ewc_lambda": cfg.ewc_lambda,
                    },
                    "obs_dims": {"good": good_obs_dim, "adv": adv_obs_dim, "act": act_dim},
                },
            )

    bundle.save(
        checkpoint_path,
        extra={
            "global_step": global_step,
            "cfg": {
                "max_cycles": cfg.max_cycles,
                "total_env_steps": cfg.total_env_steps,
                "rollout_horizon": cfg.rollout_horizon,
                "lr": cfg.lr,
                "seed": cfg.seed,
                "device": cfg.device,
                "ppo": cfg.ppo.__dict__,
                "ib_beta": cfg.ib_beta,
                "entropy_stagnation_tau": cfg.entropy_stagnation_tau,
                "entropy_stagnation_k": cfg.entropy_stagnation_k,
                "ewc_lambda": cfg.ewc_lambda,
            },
            "obs_dims": {"good": good_obs_dim, "adv": adv_obs_dim, "act": act_dim},
        },
    )
    out: Dict[str, Any] = {"global_step": global_step, "checkpoint": str(checkpoint_path)}
    if entropy_monitor is not None:
        out["entropy_monitor"] = {
            "consecutive": entropy_monitor.consecutive,
            "last_joint_entropy": entropy_monitor.last_joint_entropy,
        }
    return out

