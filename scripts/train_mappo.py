from __future__ import annotations

import argparse
import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Callable

from k_llm_toc.config import load_paths
from k_llm_toc.domains import registry as _registry  # registers defaults
from k_llm_toc.domains.registry import get_domain
from k_llm_toc.profiles import apply_profile_defaults, load_profile
from k_llm_toc.rl.mappo import MAPPOConfig, train_mappo
from k_llm_toc.training import build_entropy_monitor
from k_llm_toc.utils.run_id import new_run_id
from k_llm_toc.diagnostic.pipeline import DiagnosticConfig, run_full_diagnostic
from k_llm_toc.safety.policy_sandbox import load_adversary_policy
from k_llm_toc.utils.jsonl import write_jsonl
from k_llm_toc.eval.sawtooth import compute_adaptation_sawtooth
from k_llm_toc.utils.jsonl import write_json
from k_llm_toc.studio.job_runner import write_metadata


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", type=str, default=None)
    p.add_argument("--domain_id", type=str, default=None)
    p.add_argument("--domain_version", type=str, default=None)
    p.add_argument("--total_env_steps", type=int, default=None)
    p.add_argument("--rollout_horizon", type=int, default=None)
    p.add_argument("--max_cycles", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument(
        "--init-checkpoint",
        "--init_checkpoint",
        type=str,
        default=None,
        dest="init_checkpoint",
        help="Load policy/value weights from this file before training (warm start / resume).",
    )
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--use_case_label", type=str, default="baseline_train")
    # Novelty flags (wired later)
    p.add_argument("--stop_and_inject", action="store_true")
    p.add_argument("--warm_start_steps", type=int, default=None)
    p.add_argument("--inject_rounds", type=int, default=1)
    p.add_argument("--inject_train_steps", type=int, default=5000)
    p.add_argument("--llm_model", type=str, default="qwen/qwen-2.5-coder-32b-instruct")
    p.add_argument("--ib_beta", type=float, default=None)
    p.add_argument("--entropy-tau", type=float, default=0.0, help="Joint entropy stagnation threshold (0 disables).")
    p.add_argument("--entropy-k", type=int, default=3, help="Consecutive low-entropy updates before stagnation flag.")
    p.add_argument("--ewc-lambda", type=float, default=0.0, help="Elastic Weight Consolidation penalty on good policy.")
    p.add_argument(
        "--entropy-gated-diagnostic",
        action="store_true",
        help="Run LLM diagnostic only after entropy stagnation trigger (requires --entropy-tau > 0).",
    )
    p.add_argument("--human-delta", type=float, default=0.05, help="Logged human PAC/confidence δ for metadata.")
    p.add_argument("--human-epsilon", type=float, default=0.10, help="Logged statistical ε bound metadata.")
    p.add_argument(
        "--good-team-failure-threshold",
        type=float,
        default=-5.0,
        help="MARL: episode fails goal protection if good_team_return_sum < this (same rule as holdout GPR).",
    )
    p.add_argument("--output-dir", "--output_dir", type=str, default=None, dest="output_dir")
    return p


def train_mappo_main(
    args: argparse.Namespace,
    stop_event: threading.Event | None = None,
    *,
    progress_log: Callable[[str], None] | None = None,
    progress_log_interval_steps: int = 4096,
    make_env: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    paths = load_paths()

    profile = load_profile(args.profile)
    apply_profile_defaults(args, profile)

    run_id = args.run_id or new_run_id("train")
    ckpt = Path(args.checkpoint) if args.checkpoint else paths.checkpoints_dir / "mappo.pt"
    user_init: Path | None = None
    if getattr(args, "init_checkpoint", None):
        _ip = Path(str(args.init_checkpoint))
        user_init = _ip if _ip.is_file() else None
    out_dir = Path(args.output_dir) if getattr(args, "output_dir", None) else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = out_dir / "train_metrics.jsonl"
        (out_dir / "job_status.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
    else:
        metrics_path = paths.artifacts_dir / run_id / "train_metrics.jsonl"

    domain_id = args.domain_id or "posg_simple_adversary"
    domain_version = args.domain_version or "1"
    dom = get_domain(domain_id, domain_version)
    make_env_fn = make_env if make_env is not None else dom.make_env

    cfg = MAPPOConfig(
        max_cycles=int(args.max_cycles or 25),
        total_env_steps=int(args.total_env_steps or 50_000),
        rollout_horizon=int(args.rollout_horizon or 512),
        seed=int(args.seed or 0),
        device=str(args.device or "cpu"),
        ib_beta=float(args.ib_beta or 0.0),
        entropy_stagnation_tau=float(getattr(args, "entropy_tau", 0.0) or 0.0),
        entropy_stagnation_k=int(getattr(args, "entropy_k", 3) or 3),
        ewc_lambda=float(getattr(args, "ewc_lambda", 0.0) or 0.0),
    )

    run_meta = {
        "run_id": run_id,
        "domain_id": domain_id,
        "domain_version": domain_version,
        "use_case_label": args.use_case_label,
        "profile_path": str(profile.path) if profile else None,
        "llm_tactics_required": bool(getattr(args, "stop_and_inject", False)),
        "ib_beta": cfg.ib_beta,
        "phase": "inner_mappo",
        "good_team_failure_threshold": float(getattr(args, "good_team_failure_threshold", -5.0)),
    }

    try:
        if not bool(getattr(args, "stop_and_inject", False)):
            out = train_mappo(
                make_env=make_env_fn,
                cfg=cfg,
                checkpoint_path=ckpt,
                metrics_path=metrics_path,
                run_meta=run_meta,
                init_checkpoint=user_init,
                stop_event=stop_event,
                progress_log=progress_log,
                progress_log_interval_steps=progress_log_interval_steps,
            )
            write_metadata(
                run_id,
                {
                    "human_constraints": {
                        "delta": float(getattr(args, "human_delta", 0.05)),
                        "epsilon": float(getattr(args, "human_epsilon", 0.10)),
                    },
                },
            )
            print(out)
            return out

        warm = int(args.warm_start_steps or 20_000)
        inject_rounds = int(args.inject_rounds)
        inject_steps = int(args.inject_train_steps)

        em = None
        if cfg.entropy_stagnation_tau > 0:
            em = build_entropy_monitor(cfg.entropy_stagnation_tau, cfg.entropy_stagnation_k)

        warm_cfg = MAPPOConfig(**{**cfg.__dict__, "total_env_steps": warm})
        train_mappo(
            make_env=make_env_fn,
            cfg=warm_cfg,
            checkpoint_path=ckpt,
            metrics_path=metrics_path,
            run_meta={**run_meta, "phase": "warm_start"},
            init_checkpoint=user_init,
            stop_event=stop_event,
            entropy_monitor=em,
            progress_log=progress_log,
            progress_log_interval_steps=progress_log_interval_steps,
        )

        for r in range(inject_rounds):
            if stop_event is not None and stop_event.is_set():
                break
            if getattr(args, "entropy_gated_diagnostic", False):
                if em is None or not em.should_trigger():
                    write_jsonl(
                        metrics_path,
                        [
                            {
                                "record": "diagnostic_entropy_gate_skip",
                                "inject_round": r,
                                "last_joint_entropy": getattr(em, "last_joint_entropy", None),
                            }
                        ],
                    )
                    continue
                em.reset()
            diag = run_full_diagnostic(
                DiagnosticConfig(
                    domain_id=domain_id,
                    domain_version=domain_version,
                    checkpoint=ckpt,
                    device=cfg.device,
                    seed=cfg.seed + 1000 + r,
                    search_episodes=10,
                    llm_model=args.llm_model,
                    adversary_reward_threshold=999.0,
                )
            )
            pol_path = None
            inj = diag.get("level_5_inject") or diag.get("level_5")
            if isinstance(inj, dict) and inj.get("ok") and inj.get("policy_path"):
                pol_path = Path(str(inj["policy_path"]))
            else:
                write_jsonl(
                    metrics_path,
                    [
                        {
                            "record": "inject_attempt_failed",
                            "inject_round": r,
                            "diag_run_id": diag.get("run_id"),
                            "level_4": diag.get("level_4"),
                            "level_5": diag.get("level_5_inject") or diag.get("level_5"),
                        }
                    ],
                )

                lib = paths.tactics_library_dir
                existing = sorted([p for p in lib.glob("*.py") if p.is_file()])
                if existing:
                    pol_path = existing[(cfg.seed + r) % len(existing)]

            if not pol_path or not pol_path.exists():
                print({"warning": "inject skipped; no policy generated", "round": r})
                continue

            injected = load_adversary_policy(pol_path.read_text(encoding="utf-8"))
            tactic_id = hashlib.sha256(pol_path.read_bytes()).hexdigest()[:20]
            write_jsonl(
                metrics_path,
                [
                    {
                        "record": "inject_event",
                        "inject_round": r,
                        "inject_global_step": warm + (r * inject_steps),
                        "policy_path": str(pol_path),
                        "diag_run_id": diag.get("run_id"),
                        "tactic_id": tactic_id,
                    }
                ],
            )
            seg_cfg = MAPPOConfig(**{**cfg.__dict__, "total_env_steps": inject_steps, "seed": cfg.seed + 2000 + r})
            train_mappo(
                make_env=make_env_fn,
                cfg=seg_cfg,
                checkpoint_path=ckpt,
                metrics_path=metrics_path,
                run_meta={
                    **run_meta,
                    "phase": "inject_train",
                    "inject_round": r,
                    "policy_path": str(pol_path),
                    "tactic_id": tactic_id,
                },
                init_checkpoint=ckpt,
                adv_override_policy=injected,
                train_adversary=False,
                stop_event=stop_event,
                entropy_monitor=em,
                progress_log=progress_log,
                progress_log_interval_steps=progress_log_interval_steps,
            )

        try:
            saw = compute_adaptation_sawtooth(
                Path(metrics_path), rolling_window_episodes=5, recovery_return_threshold=0.0
            )
            saw_root = out_dir if out_dir else paths.artifacts_dir / run_id
            saw_root.mkdir(parents=True, exist_ok=True)
            write_json(saw_root / "adaptation_sawtooth.json", saw)
        except Exception:
            pass

        write_metadata(
            run_id,
            {
                "human_constraints": {
                    "delta": float(getattr(args, "human_delta", 0.05)),
                    "epsilon": float(getattr(args, "human_epsilon", 0.10)),
                },
            },
        )
        out = {"checkpoint": str(ckpt), "run_id": run_id}
        print(out)
        return out
    finally:
        if out_dir:
            (out_dir / "job_status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    train_mappo_main(args, stop_event=None)


if __name__ == "__main__":
    main()

