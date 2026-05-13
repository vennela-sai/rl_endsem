from __future__ import annotations

import argparse
import threading
from pathlib import Path
from typing import Any, Callable

from k_llm_toc.config import load_paths
from k_llm_toc.studio.single_agent_ppo import SingleAgentPPOConfig, train_single_agent_ppo
from k_llm_toc.studio.traffic_env import TrafficSimConfig, TrafficSignalQueueEnv
from k_llm_toc.utils.run_id import new_run_id


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--total_env_steps", type=int, default=50_000)
    p.add_argument("--rollout_horizon", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--max_steps", type=int, default=200)
    p.add_argument("--arrival_ns", type=float, default=0.25)
    p.add_argument("--arrival_ew", type=float, default=0.25)
    p.add_argument("--service_rate", type=int, default=2)
    p.add_argument(
        "--warm_checkpoint",
        type=str,
        default=None,
        help="Optional prior PPO checkpoint path to warm-start policy/value nets.",
    )
    return p


def train_traffic_main(
    args: argparse.Namespace,
    stop_event: threading.Event | None = None,
    *,
    progress_log: Callable[[str], None] | None = None,
    progress_log_interval_steps: int = 4096,
) -> dict[str, Any]:
    paths = load_paths()
    run_id = args.run_id or new_run_id("traffic")
    art = paths.artifacts_dir / run_id
    art.mkdir(parents=True, exist_ok=True)

    env = TrafficSignalQueueEnv(
        TrafficSimConfig(
            max_steps=int(args.max_steps),
            arrival_rate_ns=float(args.arrival_ns),
            arrival_rate_ew=float(args.arrival_ew),
            service_rate=int(args.service_rate),
        )
    )
    cfg = SingleAgentPPOConfig(
        total_env_steps=int(args.total_env_steps),
        rollout_horizon=int(args.rollout_horizon),
        seed=int(args.seed),
        device=str(args.device),
    )
    ckpt = paths.checkpoints_dir / f"{run_id}_traffic_ppo.pt"
    metrics = art / "train_metrics.jsonl"
    run_meta = {"run_id": run_id, "template": "traffic_signal_queue_sim"}
    warm = getattr(args, "warm_checkpoint", None) or None
    warm_path = Path(str(warm)) if warm else None
    out = train_single_agent_ppo(
        env=env,
        cfg=cfg,
        checkpoint_path=ckpt,
        metrics_path=metrics,
        run_meta=run_meta,
        stop_event=stop_event,
        progress_log=progress_log,
        progress_log_interval_steps=progress_log_interval_steps,
        init_checkpoint_path=warm_path if warm_path and warm_path.is_file() else None,
    )
    print(out)
    return dict(out)


def main() -> None:
    train_traffic_main(build_parser().parse_args(), stop_event=None)


if __name__ == "__main__":
    main()
