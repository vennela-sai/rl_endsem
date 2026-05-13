from __future__ import annotations

import argparse
import random
from pathlib import Path

from k_llm_toc.config import load_paths
from k_llm_toc.eval.holdout_tactics import HoldoutEvalConfig, evaluate_tactics_library
from k_llm_toc.utils.jsonl import write_json
from k_llm_toc.utils.run_id import new_run_id


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="checkpoints/mappo.pt")
    p.add_argument("--tactics-library", type=str, default="tactics_library")
    p.add_argument("--library-sample-k", type=int, default=5)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--max-cycles", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--failure-threshold", type=float, default=-5.0)
    p.add_argument("--pac-delta", type=float, default=0.05)
    p.add_argument("--run-id", type=str, default=None)
    return p


def main() -> None:
    args = build_parser().parse_args()
    paths = load_paths()
    run_id = args.run_id or new_run_id("holdout")
    art = paths.artifacts_dir / run_id
    art.mkdir(parents=True, exist_ok=True)

    lib = Path(args.tactics_library)
    tactics = sorted([p for p in lib.glob("*.py") if p.is_file()])
    if args.library_sample_k and len(tactics) > args.library_sample_k:
        rng = random.Random(args.seed)
        tactics = rng.sample(tactics, k=args.library_sample_k)

    cfg = HoldoutEvalConfig(
        checkpoint=Path(args.checkpoint),
        device=args.device,
        seed=args.seed,
        episodes=int(args.episodes),
        max_cycles=int(args.max_cycles),
        good_team_failure_threshold=float(args.failure_threshold),
        pac_delta=float(args.pac_delta),
    )
    out = evaluate_tactics_library(cfg=cfg, tactics=tactics)
    out["run_id"] = run_id
    out["tactics_library"] = str(lib)
    write_json(art / "holdout_eval.json", out)
    print({"run_id": run_id, "out_path": str(art / "holdout_eval.json")})


if __name__ == "__main__":
    main()

