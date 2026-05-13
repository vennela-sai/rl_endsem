from __future__ import annotations

# Set before numpy/torch (via k_llm_toc) load — avoids oversubscribed OpenMP/MKL on Windows.
import os as _os

for _k, _v in (
    ("OMP_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
):
    _os.environ.setdefault(_k, _v)
if _os.name == "nt":
    _os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import threading
from pathlib import Path
from typing import Any, Callable

from k_llm_toc.config import load_paths
from k_llm_toc.studio.gymnasium_provider import make_gymnasium_env, preflight_gymnasium_env
from k_llm_toc.studio.single_agent_ppo import SingleAgentPPOConfig, train_single_agent_ppo
from k_llm_toc.utils.run_id import new_run_id


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--env_id", type=str, required=True)
    p.add_argument("--total_env_steps", type=int, default=50_000)
    p.add_argument("--rollout_horizon", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--max_episode_steps", type=int, default=None)
    p.add_argument("--output-dir", "--output_dir", type=str, default=None, dest="output_dir")
    p.add_argument(
        "--init-checkpoint",
        "--init_checkpoint",
        type=str,
        default=None,
        dest="init_checkpoint",
        help="Load PPO policy/value from this .pt before training (resume).",
    )
    return p


def train_gymnasium_main(
    args: argparse.Namespace,
    stop_event: threading.Event | None = None,
    *,
    progress_log: Callable[[str], None] | None = None,
    progress_log_interval_steps: int = 4096,
) -> dict[str, Any]:
    try:
        import torch

        torch.set_num_threads(1)
        if hasattr(torch, "set_num_interop_threads"):
            torch.set_num_interop_threads(1)
    except Exception:
        pass

    pf = preflight_gymnasium_env(args.env_id)
    if not pf.can_make:
        raise RuntimeError(f"Env preflight failed: {pf.error}")

    paths = load_paths()
    run_id = args.run_id or new_run_id("gym")
    if getattr(args, "output_dir", None):
        art = Path(args.output_dir)
    else:
        art = paths.artifacts_dir / run_id
    art.mkdir(parents=True, exist_ok=True)
    (art / "job_status.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")

    env = make_gymnasium_env(args.env_id, seed=int(args.seed), max_episode_steps=args.max_episode_steps)
    cfg = SingleAgentPPOConfig(
        total_env_steps=int(args.total_env_steps),
        rollout_horizon=int(args.rollout_horizon),
        seed=int(args.seed),
        device=str(args.device),
    )
    if getattr(args, "output_dir", None):
        ckpt = art / "model.pt"
    else:
        ckpt = paths.checkpoints_dir / f"{run_id}_{args.env_id.replace('/', '_')}_ppo.pt"
    metrics = art / "train_metrics.jsonl"
    run_meta = {"run_id": run_id, "template": "gymnasium_env", "env_id": args.env_id}
    out: dict[str, Any] = {}
    init_ck: Path | None = None
    if getattr(args, "init_checkpoint", None):
        _p = Path(str(args.init_checkpoint))
        init_ck = _p if _p.is_file() else None
    try:
        out = train_single_agent_ppo(
            env=env,
            cfg=cfg,
            checkpoint_path=ckpt,
            metrics_path=metrics,
            run_meta=run_meta,
            init_checkpoint_path=init_ck,
            stop_event=stop_event,
            progress_log=progress_log,
            progress_log_interval_steps=progress_log_interval_steps,
        )
    finally:
        (art / "job_status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    print(out)
    return dict(out)


def main() -> None:
    train_gymnasium_main(build_parser().parse_args(), stop_event=None)


if __name__ == "__main__":
    main()
