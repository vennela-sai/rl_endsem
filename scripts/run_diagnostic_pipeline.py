from __future__ import annotations

import argparse
from pathlib import Path

from k_llm_toc.diagnostic.pipeline import DiagnosticConfig, run_full_diagnostic


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="checkpoints/mappo.pt")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--domain_id", type=str, default="posg_simple_adversary")
    p.add_argument("--domain_version", type=str, default="1")
    p.add_argument("--max_cycles", type=int, default=25)
    p.add_argument("--trigger_mode", type=str, default="high_adversary_reward")
    p.add_argument("--adversary_reward_threshold", type=float, default=0.5)
    p.add_argument("--episode_failure_threshold", type=float, default=-5.0)
    p.add_argument("--search_episodes", type=int, default=50)
    p.add_argument("--llm_model", type=str, default="qwen/qwen-2.5-coder-32b-instruct")
    return p


def main() -> None:
    args = build_parser().parse_args()
    cfg = DiagnosticConfig(
        domain_id=args.domain_id,
        domain_version=args.domain_version,
        checkpoint=Path(args.checkpoint),
        device=args.device,
        seed=args.seed,
        max_cycles=args.max_cycles,
        trigger_mode=args.trigger_mode,  # type: ignore[arg-type]
        adversary_reward_threshold=args.adversary_reward_threshold,
        episode_failure_threshold=args.episode_failure_threshold,
        search_episodes=args.search_episodes,
        llm_model=args.llm_model,
    )
    out = run_full_diagnostic(cfg)
    print({"run_id": out["run_id"]})


if __name__ == "__main__":
    main()

