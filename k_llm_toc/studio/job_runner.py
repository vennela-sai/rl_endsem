from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os

import numpy as np
import subprocess
import sys
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_TRAIN_LOGGER = logging.getLogger("k_llm_toc.studio.training")
_TRAIN_LOGGER_HANDLERS_SET = False

from k_llm_toc.config import load_paths
from k_llm_toc.diagnostic.errors import DiagnosticError
from k_llm_toc.diagnostic.platform_pipeline import run_full_pipeline
from k_llm_toc.envs.env_router import EnvRouter, EnvRoutingError
from k_llm_toc.eval.certification import build_certification_report
from k_llm_toc.studio.kllm_mapping import build_platform_kllm_mapping
from k_llm_toc.studio.failure_analysis import persist_failure_artifacts, save_studio_job_spec, write_last_checkpoint


def _load_profile_yaml(profile: str | None) -> dict[str, Any]:
    """Load ``profiles/<name>.yaml`` from project root; ``profile`` may be ``fast_debug`` or path-like."""
    import yaml

    root = Path(__file__).resolve().parents[2]
    raw = (profile or "offline_train").strip()
    raw = raw.replace("\\", "/").split("/")[-1]
    if raw.endswith(".yaml"):
        raw = raw[:-5]
    p = root / "profiles" / f"{raw}.yaml"
    if not p.is_file():
        return {}
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def _iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _train_gymnasium_subprocess_enabled() -> bool:
    """
    Run ``scripts.train_gymnasium_env`` in a subprocess so PyTorch autograd runs on that
    process's main thread (avoids Windows AVs when the job worker runs under Starlette
    TestClient + threads). Uvicorn production keeps in-process training unless env forces subprocess.

    Opt-in: ``KLLM_TOC_TRAIN_SUBPROCESS=1`` or ``KLLM_TOC_SUBPROCESS_TRAIN=1``.
    Auto: ``pytest`` is already imported (``python -m pytest ...``).
    Opt-out: set either var to ``0`` / ``false`` / ``no``.
    """
    keys = ("KLLM_TOC_TRAIN_SUBPROCESS", "KLLM_TOC_SUBPROCESS_TRAIN")
    for k in keys:
        raw = os.environ.get(k, "").strip().lower()
        if raw in ("0", "false", "no"):
            return False
    for k in keys:
        raw = os.environ.get(k, "").strip().lower()
        if raw in ("1", "true", "yes"):
            return True
    return "pytest" in sys.modules


def _environ_for_training_subprocess(*, device: str) -> dict[str, str]:
    """
    Child process env before PyTorch/MKL load. Prevents Windows AVs from oversubscribed
    BLAS/OpenMP stacks and (for CPU runs) skips CUDA init in the child.
    """
    env = os.environ.copy()
    for key, val in (
        ("OMP_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "1"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("NUMEXPR_NUM_THREADS", "1"),
        ("VECLIB_MAXIMUM_THREADS", "1"),
    ):
        env[key] = val
    if os.name == "nt":
        env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    dev = (device or "cpu").strip().lower()
    if dev == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _train_gymnasium_subprocess(job: "PlatformJob", env_id: str, total_steps: int) -> None:
    root = Path(__file__).resolve().parents[2]
    r_h = int(job.spec.get("rollout_horizon") or 512)
    seed = int(job.spec.get("seed") or 0)
    device = str(job.spec.get("device") or "cpu")
    argv = [
        sys.executable,
        "-m",
        "scripts.train_gymnasium_env",
        "--run_id",
        job.run_id,
        "--env_id",
        env_id,
        "--total_env_steps",
        str(total_steps),
        "--rollout_horizon",
        str(r_h),
        "--seed",
        str(seed),
        "--device",
        device,
    ]
    mes = job.spec.get("max_episode_steps")
    if mes is not None:
        argv.extend(["--max_episode_steps", str(int(mes))])
    wsc = job.spec.get("warm_start_checkpoint")
    if wsc and Path(str(wsc)).is_file():
        argv.extend(["--init_checkpoint", str(Path(str(wsc)).resolve())])
    log_line(
        job.run_id,
        "TRAINING subprocess (pytest or KLLM_TOC_TRAIN_SUBPROCESS / KLLM_TOC_SUBPROCESS_TRAIN): "
        + " ".join(argv[4:]),
    )
    paths = load_paths()
    sub_log = paths.artifacts_dir / job.run_id / "train_subprocess.log"
    sub_log.parent.mkdir(parents=True, exist_ok=True)
    sub_env = _environ_for_training_subprocess(device=device)
    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    with sub_log.open("w", encoding="utf-8") as flog:
        proc = subprocess.run(
            argv,
            cwd=str(root),
            check=False,
            env=sub_env,
            stdout=flog,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
    if proc.returncode != 0:
        hint = ""
        rc_u = proc.returncode & 0xFFFFFFFF
        if rc_u == 0xC0000005:
            hint = (
                " (0xC0000005 access violation — see train_subprocess.log; try CPU-only torch "
                "or update PyTorch on Windows)"
            )
        log_line(
            job.run_id,
            f"train_subprocess failed code={proc.returncode} log={sub_log}{hint}",
        )
        raise RuntimeError(
            f"train_gymnasium_env subprocess exited with code {proc.returncode}. Log: {sub_log}{hint}"
        )


@dataclass
class PlatformJob:
    job_id: str
    run_id: str
    state: str
    template_id: str
    prompt: str
    spec: dict[str, Any]
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    exit_message: str | None = None
    log_path: str | None = None
    created_at: str = field(default_factory=_iso)
    updated_at: str = field(default_factory=_iso)


_JOB_REGISTRY: dict[str, PlatformJob] = {}
_JOB_LOCK = threading.Lock()


def append_job_event(run_id: str, state: str, detail: str) -> None:
    paths = load_paths()
    p = paths.artifacts_dir / run_id / "job_events.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": _iso(), "state": state, "detail": detail}
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _ensure_training_logger() -> None:
    """Attach a stderr StreamHandler once so studio training lines show in the Uvicorn terminal."""
    global _TRAIN_LOGGER_HANDLERS_SET
    if _TRAIN_LOGGER_HANDLERS_SET:
        return
    _TRAIN_LOGGER_HANDLERS_SET = True
    if not _TRAIN_LOGGER.handlers:
        h = logging.StreamHandler()
        h.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s [k_llm_toc.train] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        _TRAIN_LOGGER.addHandler(h)
    _TRAIN_LOGGER.setLevel(logging.INFO)
    _TRAIN_LOGGER.propagate = False


def log_line(run_id: str, msg: str) -> None:
    """Append one line to ``artifacts/<run_id>/studio_job.log`` and mirror to stderr."""
    _ensure_training_logger()
    ts = _iso()
    line = f"[{ts}] {msg}"
    paths = load_paths()
    lp = paths.artifacts_dir / run_id / "studio_job.log"
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a", encoding="utf-8") as f:
        f.write(line.rstrip() + "\n")
    _TRAIN_LOGGER.info("%s | %s", run_id, msg)


def _persist_adversary_synthesis_artifacts(run_id: str, art: Path) -> str:
    """
    Save Level-4 LLM output to disk (challenger script / reward shaping).
    Full closed-loop re-training with this script is optional; artifacts enable offline red-team.
    """
    l4 = art / "level_4_llm_codegen.json"
    if not l4.is_file():
        return "Level 4: no synthesis file — skipped persistence."
    try:
        data = json.loads(l4.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "Level 4: corrupted JSON — skipped persistence."
    code = str(data.get("policy_code") or "").strip()
    if not code:
        return "Level 4: empty policy_code — nothing to save."
    ty = str(data.get("code_type") or "unknown")
    fname = (
        "synthesized_adversary_policy.py"
        if "adversary" in ty
        else "synthesized_reward_shaping.py"
    )
    dest = art / fname
    dest.write_text(code + ("\n" if not code.endswith("\n") else ""), encoding="utf-8")
    tactic_sha256 = hashlib.sha256(code.encode("utf-8")).hexdigest()
    tactic_id = tactic_sha256[:20]
    manifest = {
        "run_id": run_id,
        "code_type": ty,
        "saved_file": fname,
        "tactic_id": tactic_id,
        "tactic_sha256": tactic_sha256,
        "role": (
            "Post-training challenger synthesized by K-LLM-TOC Level 4. "
            "For MARL this is an adversary_policy; for single-agent, reward_fn shaping."
        ),
    }
    (art / "injection_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    po = art / "pipeline_output.json"
    if po.is_file():
        try:
            pld = json.loads(po.read_text(encoding="utf-8"))
            pld["adversary_artifacts_saved"] = True
            pld["adversary_saved_file"] = fname
            po.write_text(json.dumps(pld, indent=2), encoding="utf-8")
        except Exception:
            pass

    return f"Saved challenger script {fname} + injection_manifest.json"


def _load_reward_fn_from_file(py_path: Path):
    spec_m = importlib.util.spec_from_file_location("_kllm_inj_reward", py_path)
    if spec_m is None or spec_m.loader is None:
        raise RuntimeError("cannot load reward shaping module")
    mod = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(mod)
    fn = getattr(mod, "reward_fn", None)
    if callable(fn):
        return fn
    raise RuntimeError("reward_fn not found or not callable")


def _run_robustness_mappo_curriculum(
    job: PlatformJob,
    paths: Any,
    art: Path,
    *,
    domain_id: str,
    domain_version: str,
    total_steps: int,
    prof: dict[str, Any],
) -> None:
    """
    Optional second training segment: MAPPO on a registered PettingZoo-backed domain (e.g. MPE
    simple adversary: good agents + adversary + landmarks in-domain). Runs after single-agent
    Gymnasium outer loop; does **not** warm-start from the single-agent checkpoint (different
    observation / policy layout).
    """
    try:
        from k_llm_toc.domains.registry import get_domain

        get_domain(domain_id, domain_version)
    except KeyError as e:
        log_line(job.run_id, f"ROBUSTNESS_MAPPO: skipped unknown domain {domain_id}:{domain_version} ({e})")
        return

    out_dir = art / "robustness_mappo"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out = paths.checkpoints_dir / f"{job.run_id}_robust_mappo.pt"

    from scripts.train_mappo import build_parser as mp
    from scripts.train_mappo import train_mappo_main

    argv = [
        "--run_id",
        job.run_id,
        "--domain_id",
        domain_id,
        "--domain_version",
        domain_version,
        "--total_env_steps",
        str(total_steps),
        "--profile",
        str(job.spec.get("profile") or "profiles/offline_train.yaml"),
        "--checkpoint",
        str(ckpt_out),
        "--output_dir",
        str(out_dir),
        "--seed",
        str(int(job.spec.get("seed") or 0) + 97_311),
    ]
    rh = job.spec.get("rollout_horizon")
    if rh is not None:
        argv.extend(["--rollout_horizon", str(int(rh))])
    dv = job.spec.get("device")
    if dv:
        argv.extend(["--device", str(dv)])
    mc = job.spec.get("max_cycles") or prof.get("max_cycles")
    if mc is not None:
        argv.extend(["--max_cycles", str(int(mc))])

    def _progress(msg: str) -> None:
        log_line(job.run_id, msg)

    _transition(
        job,
        "ROBUSTNESS_MAPPO",
        f"MARL robustness: MAPPO {domain_id} v{domain_version}, {total_steps} steps; see artifacts/robustness_mappo/",
    )
    log_line(
        job.run_id,
        "ROBUSTNESS_MAPPO: fresh MAPPO on PettingZoo MPE domain (adversary + multi-good-agent geometry). "
        "No weight transfer from single-agent Gym checkpoint.",
    )
    summary: dict[str, Any] = {
        "domain_id": domain_id,
        "domain_version": domain_version,
        "total_env_steps": total_steps,
        "checkpoint": str(ckpt_out),
        "metrics_dir": str(out_dir),
    }
    try:
        train_mappo_main(mp().parse_args(argv), stop_event=job.stop_event, progress_log=_progress)
        summary["ok"] = True
    except Exception as e:  # noqa: BLE001
        log_line(job.run_id, f"ROBUSTNESS_MAPPO: failed ({type(e).__name__}: {e})")
        summary["ok"] = False
        summary["error"] = str(e)
    (out_dir / "phase_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if summary.get("ok"):
        log_line(job.run_id, f"ROBUSTNESS_MAPPO: complete checkpoint={ckpt_out}")


def _outer_loop_reward_shaping_train(
    job: PlatformJob,
    handle: Any,
    art: Path,
    ckpt_rel: str,
    paths: Any,
    prof: dict[str, Any],
) -> str | None:
    """
    Second training segment after Level-4 injection: PPO continues with additive reward shaping
    loaded from ``synthesized_reward_shaping.py`` (single-agent PPO job branch only).
    """
    reward_py = art / "synthesized_reward_shaping.py"
    if not reward_py.is_file():
        log_line(job.run_id, "OUTER_LOOP: no synthesized_reward_shaping.py — skipped")
        return None
    # Single-agent K-LLM-TOC: post-injection closed loop is PPO on RewardShapingWrapper for any
    # standard Gymnasium id job, same as wizard/custom — previously gymnasium was wrongly excluded.
    if handle.env_type not in (
        "gymnasium",
        "wizard",
        "user_upload",
        "custom_tabular",
        "custom_vision",
        "traffic",
    ):
        log_line(job.run_id, f"OUTER_LOOP: skipped for env_type={handle.env_type}")
        return None
    outer_steps = int(job.spec.get("outer_loop_env_steps") or prof.get("outer_loop_env_steps") or 25_000)
    if outer_steps <= 0:
        return None
    try:
        rfn = _load_reward_fn_from_file(reward_py)
    except Exception as e:
        log_line(job.run_id, f"OUTER_LOOP: load reward_fn failed: {e}")
        return None

    from k_llm_toc.envs.reward_shaping_wrapper import RewardShapingWrapper
    from k_llm_toc.studio.single_agent_ppo import SingleAgentPPOConfig, train_single_agent_ppo

    ckpt_path = Path(ckpt_rel)
    if not ckpt_path.is_file():
        ckpt_path = paths.checkpoints_dir / ckpt_path.name
    if not ckpt_path.is_file():
        log_line(job.run_id, "OUTER_LOOP: baseline checkpoint missing — skipped")
        return None

    scale = float(job.spec.get("reward_shaping_scale") or 1.0)
    base_env = handle.make_env()
    wrapped = RewardShapingWrapper(base_env, rfn, scale=scale)
    metrics_path = art / "train_metrics.jsonl"
    safe = (handle.env_id or "custom").replace("/", "_")
    out_ckpt = paths.checkpoints_dir / f"{job.run_id}_{safe}_ppo_outer.pt"

    cfg = SingleAgentPPOConfig(
        total_env_steps=outer_steps,
        rollout_horizon=int(job.spec.get("rollout_horizon") or 512),
        seed=int(job.spec.get("seed") or 0) + 911,
        device=str(job.spec.get("device") or "cpu"),
    )

    def _progress(msg: str) -> None:
        log_line(job.run_id, msg)

    train_single_agent_ppo(
        env=wrapped,
        cfg=cfg,
        checkpoint_path=out_ckpt,
        metrics_path=metrics_path,
        run_meta={
            "run_id": job.run_id,
            "env_type": handle.env_type,
            "phase": "outer_loop_reward_shaping",
        },
        stop_event=job.stop_event,
        progress_log=_progress,
        init_checkpoint_path=ckpt_path,
    )
    try:
        wrapped.close()
    except Exception:
        pass
    summary = {
        "phase": "outer_loop_reward_shaping",
        "steps": outer_steps,
        "checkpoint": str(out_ckpt),
        "reward_module": str(reward_py),
        "scale": scale,
    }
    (art / "outer_loop_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log_line(job.run_id, f"OUTER_LOOP: complete checkpoint={out_ckpt}")
    return str(out_ckpt)


def _outer_loop_traffic_ppo_continue(
    job: PlatformJob,
    handle: Any,
    art: Path,
    ckpt_rel: str,
    paths: Any,
    prof: dict[str, Any],
) -> str | None:
    """
    Second traffic PPO segment (same env as ``train_traffic_signal``), warm-started from the first checkpoint.
    Controlled by ``outer_loop_traffic_env_steps`` (job spec or profile); ``0`` skips.
    """
    tmpl = str(job.spec.get("template_id") or job.template_id or "")
    et = getattr(handle, "env_type", None)
    if tmpl != "traffic_signal_queue_sim" and et != "traffic":
        return None
    steps = int(job.spec.get("outer_loop_traffic_env_steps") or prof.get("outer_loop_traffic_env_steps") or 0)
    if steps <= 0:
        return None
    ckpt_path = Path(ckpt_rel)
    if not ckpt_path.is_file():
        ckpt_path = paths.checkpoints_dir / ckpt_path.name
    if not ckpt_path.is_file():
        log_line(job.run_id, "OUTER_LOOP traffic: checkpoint missing — skipped")
        return None

    from scripts.train_traffic_signal import build_parser as tp
    from scripts.train_traffic_signal import train_traffic_main

    argv = [
        "--run_id",
        job.run_id,
        "--total_env_steps",
        str(steps),
        "--warm_checkpoint",
        str(ckpt_path),
        "--seed",
        str(int(job.spec.get("seed") or 0) + 421),
    ]
    rh = job.spec.get("rollout_horizon")
    if rh is not None:
        argv.extend(["--rollout_horizon", str(int(rh))])
    dv = job.spec.get("device")
    if dv:
        argv.extend(["--device", str(dv)])

    def _progress(msg: str) -> None:
        log_line(job.run_id, msg)

    train_traffic_main(tp().parse_args(argv), stop_event=job.stop_event, progress_log=_progress)
    out_ckpt = paths.checkpoints_dir / f"{job.run_id}_traffic_ppo.pt"
    summary = {
        "phase": "outer_loop_traffic_ppo",
        "steps": steps,
        "checkpoint": str(out_ckpt),
        "warm_checkpoint": str(ckpt_path),
    }
    (art / "outer_loop_traffic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log_line(job.run_id, f"OUTER_LOOP traffic: continued training → {out_ckpt}")
    return str(out_ckpt)


def _resolve_mappo_make_env(handle: Any, job: PlatformJob, prof: dict[str, Any]):
    """
    Prefer the same factory as the primary train segment when the handle is PettingZoo.
    Otherwise fall back to ``get_domain`` from profile (legacy MAPPO jobs).
    """
    et = getattr(handle, "env_type", None)
    if et == "pettingzoo":
        mc_default = int(job.spec.get("max_cycles") or prof.get("max_cycles") or 25)

        def make_env(max_cycles: int | None = None):
            mc = int(max_cycles if max_cycles is not None else mc_default)
            try:
                return handle.make_env(max_cycles=mc)
            except TypeError:
                return handle.make_env()

        meta = {"source": "handle", "env_id": getattr(handle, "env_id", None)}
        return make_env, meta

    from k_llm_toc.domains.registry import get_domain

    domain_id = str(prof.get("domain_id") or job.spec.get("domain_id") or "posg_simple_adversary")
    domain_version = str(prof.get("domain_version") or job.spec.get("domain_version") or "1")
    dom = get_domain(domain_id, domain_version)
    meta = {"source": "domain_registry", "domain_id": domain_id, "domain_version": domain_version}
    return dom.make_env, meta


def _probe_parallel_adv_spaces(make_env, *, max_cycles: int) -> tuple[int, int]:
    """Return (act_dim_max inclusive upper index, adversary observation dimension)."""
    env = make_env(max_cycles=max_cycles)
    try:
        asp = env.action_space("adversary_0")
        an = int(getattr(asp, "n", 0) or int(np.prod(asp.shape)))
        osh = env.observation_space("adversary_0").shape
        odim = int(osh[0]) if osh else int(np.prod(env.observation_space("adversary_0").shape))
        return max(0, an - 1), odim
    finally:
        try:
            env.close()
        except Exception:
            pass


def _outer_loop_mappo_adversary_train(
    job: PlatformJob,
    handle: Any,
    art: Path,
    ckpt_rel: str,
    paths: Any,
    prof: dict[str, Any],
) -> str | None:
    """
    Second MAPPO segment(s) after Level-4 injection: train good agents with a fixed scripted adversary.

    Uses ``handle.make_env`` when ``env_type == pettingzoo`` so the outer loop matches the routed env.
    Otherwise uses ``get_domain`` from the profile. Optional multi-round continuation via
    ``outer_loop_inject_rounds`` / profile ``outer_loop_inject_rounds``.
    """
    adv_py = art / "synthesized_adversary_policy.py"
    if not adv_py.is_file():
        log_line(
            job.run_id,
            "OUTER_LOOP MAPPO: no synthesized_adversary_policy.py - skipped "
            "(single-agent jobs synthesize reward_fn; MAPPO adversary slot needs MARL / n_agents>1)",
        )
        return None
    if int(getattr(handle, "num_agents", 1) or 1) <= 1:
        log_line(
            job.run_id,
            "OUTER_LOOP MAPPO: skipped (n_agents<=1; scripted adversary re-train requires PettingZoo/MARL)",
        )
        return None

    outer_steps = int(
        job.spec.get("outer_loop_mappo_env_steps")
        or prof.get("outer_loop_mappo_env_steps")
        or prof.get("outer_loop_env_steps")
        or 25_000
    )
    if outer_steps <= 0:
        return None

    rounds = max(
        1,
        int(job.spec.get("outer_loop_inject_rounds") or prof.get("outer_loop_inject_rounds") or 1),
    )

    ckpt_path = Path(ckpt_rel)
    if not ckpt_path.is_file():
        ckpt_path = paths.checkpoints_dir / ckpt_path.name
    if not ckpt_path.is_file():
        log_line(job.run_id, "OUTER_LOOP MAPPO: baseline MAPPO checkpoint missing — skipped")
        return None

    make_env_fn, env_meta = _resolve_mappo_make_env(handle, job, prof)
    mc_probe = int(job.spec.get("max_cycles") or prof.get("max_cycles") or 25)
    try:
        act_max, adv_obs_dim = _probe_parallel_adv_spaces(make_env_fn, max_cycles=mc_probe)
    except Exception as e:
        log_line(job.run_id, f"OUTER_LOOP MAPPO: env probe failed (need PettingZoo parallel API): {e}")
        return None

    try:
        code = adv_py.read_text(encoding="utf-8")
        from k_llm_toc.safety.policy_sandbox import load_adversary_policy

        adv_fn = load_adversary_policy(
            code,
            act_dim_max=act_max,
            adv_obs_dim=adv_obs_dim,
            formal_verify=False,
        )
    except Exception as e:
        log_line(job.run_id, f"OUTER_LOOP MAPPO: load adversary_policy failed: {e}")
        return None

    from k_llm_toc.rl.mappo import MAPPOConfig, train_mappo

    metrics_path = art / "train_metrics.jsonl"

    def _progress(msg: str) -> None:
        log_line(job.run_id, msg)

    manifest_p = art / "injection_manifest.json"
    tactic_id: str | None = None
    if manifest_p.is_file():
        try:
            tactic_id = json.loads(manifest_p.read_text(encoding="utf-8")).get("tactic_id")
        except Exception:
            tactic_id = None
    if not tactic_id and adv_py.is_file():
        tactic_id = hashlib.sha256(adv_py.read_bytes()).hexdigest()[:20]

    cur_ckpt = ckpt_path
    round_summaries: list[dict[str, Any]] = []
    final_ckpt: Path | None = None

    for r in range(rounds):
        if job.stop_event.is_set():
            break
        cfg = MAPPOConfig(
            max_cycles=int(job.spec.get("max_cycles") or prof.get("max_cycles") or 25),
            total_env_steps=outer_steps,
            rollout_horizon=int(job.spec.get("rollout_horizon") or prof.get("rollout_horizon") or 512),
            seed=int(job.spec.get("seed") or 0) + 733 + r * 97,
            device=str(job.spec.get("device") or "cpu"),
            ib_beta=float(job.spec.get("ib_beta") or prof.get("ib_beta") or 0.0),
        )
        out_ckpt = paths.checkpoints_dir / f"{job.run_id}_mappo_outer_r{r}.pt"
        gthr = float(
            job.spec.get("episode_failure_threshold")
            if job.spec.get("episode_failure_threshold") is not None
            else prof.get("episode_failure_threshold", -5.0)
        )
        phase_meta = {
            "run_id": job.run_id,
            "phase": "outer_loop_mappo_adversary",
            "inject_round": r,
            "tactic_id": tactic_id,
            "good_team_failure_threshold": gthr,
            **env_meta,
        }
        train_mappo(
            make_env=make_env_fn,
            cfg=cfg,
            checkpoint_path=out_ckpt,
            metrics_path=metrics_path,
            run_meta=phase_meta,
            init_checkpoint=cur_ckpt,
            adv_override_policy=adv_fn,
            train_adversary=False,
            stop_event=job.stop_event,
            progress_log=_progress,
        )
        round_summaries.append(
            {
                "round": r,
                "checkpoint": str(out_ckpt),
                "steps": outer_steps,
            }
        )
        cur_ckpt = out_ckpt
        final_ckpt = out_ckpt

    if final_ckpt is None:
        return None

    summary = {
        "phase": "outer_loop_mappo_adversary",
        "rounds": round_summaries,
        "steps_per_round": outer_steps,
        "inject_rounds_total": rounds,
        "adversary_module": str(adv_py),
        "adv_obs_dim": adv_obs_dim,
        "act_dim_max_inclusive": act_max,
        "env_resolution": env_meta,
        "tactic_id": tactic_id,
    }
    (art / "outer_loop_mappo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log_line(job.run_id, f"OUTER_LOOP MAPPO: complete last checkpoint={final_ckpt}")
    return str(final_ckpt)


def write_metadata(run_id: str, meta: dict[str, Any]) -> None:
    paths = load_paths()
    p = paths.artifacts_dir / run_id / "metadata.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    prev: dict[str, Any] = {}
    if p.exists():
        try:
            prev = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prev = {}
    merged = {**prev, **meta}
    p.write_text(json.dumps(merged, indent=2), encoding="utf-8")


def list_jobs() -> list[PlatformJob]:
    with _JOB_LOCK:
        return sorted(_JOB_REGISTRY.values(), key=lambda j: j.job_id, reverse=True)


def get_job(job_id: str) -> PlatformJob:
    with _JOB_LOCK:
        if job_id not in _JOB_REGISTRY:
            raise KeyError(job_id)
        return _JOB_REGISTRY[job_id]


def get_job_by_run_id(run_id: str) -> PlatformJob | None:
    with _JOB_LOCK:
        for j in _JOB_REGISTRY.values():
            if j.run_id == run_id:
                return j
    return None


def cancel_job(job_id: str) -> dict[str, Any]:
    """Cancel a running job. Returns envelope-friendly dict."""
    j = get_job(job_id)
    prev = j.state
    if prev in ("DONE", "FAILED"):
        return {"cancelled": False, "reason": "job already complete", "previous_state": prev}
    j.stop_event.set()
    append_job_event(j.run_id, "FAILED", "user_cancelled")
    j.state = "FAILED"
    j.updated_at = _iso()
    j.exit_message = "user_cancelled"
    log_line(j.run_id, "cancel requested")
    return {"cancelled": True, "previous_state": prev}


def _cap_compute_threads_for_worker() -> None:
    """Cap BLAS / PyTorch threads so training shares the process fairly with Uvicorn on one CPU."""
    import os

    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    try:
        import torch

        torch.set_num_threads(1)
        if hasattr(torch, "set_num_interop_threads"):
            torch.set_num_interop_threads(1)
    except Exception:
        pass


def _transition(job: PlatformJob, state: str, detail: str) -> None:
    job.state = state
    job.updated_at = _iso()
    append_job_event(job.run_id, state, detail)


def _env_resolution_from_handle(handle: Any) -> dict[str, Any] | None:
    """Wizard runs only: how the environment was resolved (curated registry vs LLM codegen)."""
    meta = getattr(handle, "meta", None) or {}
    wes = meta.get("wizard_env_source")
    if wes == "curated":
        return {
            "method": "curated",
            "curated_env_id": meta.get("curated_env_id"),
            "curated_domain": meta.get("curated_domain"),
            "codegen_retries": 0,
        }
    if wes == "llm_codegen":
        return {
            "method": "llm_codegen",
            "curated_env_id": None,
            "curated_domain": None,
            "codegen_retries": int(meta.get("codegen_retries", 0)),
        }
    return None


def _save_kllm_mapping(run_id: str, mapping: dict[str, Any]) -> None:
    paths = load_paths()
    p = paths.artifacts_dir / run_id / "kllm_mapping.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(mapping, indent=2), encoding="utf-8")


def _worker(job: PlatformJob) -> None:
    paths = load_paths()
    art = paths.artifacts_dir / job.run_id
    art.mkdir(parents=True, exist_ok=True)
    job.log_path = str(art / "studio_job.log")
    save_studio_job_spec(art, job)

    try:
        _cap_compute_threads_for_worker()
        log_line(
            job.run_id,
            "worker: BLAS/torch threads capped (OMP/MKL=1) so the API stays responsive during training",
        )
        _transition(job, "BUILDING_ENV", "routing environment")
        log_line(job.run_id, "BUILDING_ENV")

        router = EnvRouter()
        try:
            handle = router.route(job.spec)
        except EnvRoutingError as e:
            _transition(job, "FAILED", str(e))
            log_line(job.run_id, f"routing failed: {e}")
            job.exit_message = str(e)
            try:
                persist_failure_artifacts(job=job, paths=paths, art=art, exit_message=str(e))
            except Exception:
                pass
            mapping = build_platform_kllm_mapping(
                run_id=job.run_id,
                user_prompt=job.prompt,
                env_type="unknown",
                algorithm="none",
                pillars_context={"error": str(e)},
            )
            _save_kllm_mapping(job.run_id, mapping)
            return

        algo = "MAPPO" if handle.num_agents > 1 else "PPO"
        er = _env_resolution_from_handle(handle)
        pillars: dict[str, Any] = {"env_id": handle.env_id}
        if er is not None:
            pillars["env_resolution"] = er
        mapping = build_platform_kllm_mapping(
            run_id=job.run_id,
            user_prompt=job.prompt,
            env_type=handle.env_type,
            algorithm=algo,
            pillars_context=pillars,
        )
        _save_kllm_mapping(job.run_id, mapping)

        try:
            from k_llm_toc.envs.domain_adapter import DomainAdapter

            fnames = handle.feature_names or [f"dim_{i}" for i in range(max(1, handle.obs_dim))]
            dad = DomainAdapter.from_feature_names(
                env_family=str(handle.env_type),
                env_id=handle.env_id,
                feature_names=list(fnames),
            )
            (art / "domain_semantic_mapping.json").write_text(
                json.dumps(dad.to_llm_schema(), indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

        if getattr(handle, "generated_code", None):
            (art / "generated_env.py").write_text(str(handle.generated_code), encoding="utf-8")

        warm_ckpt = job.spec.get("warm_start_checkpoint")
        if warm_ckpt and Path(str(warm_ckpt)).is_file():
            _transition(job, "WARM_START", f"use_checkpoint={warm_ckpt}")
        else:
            _transition(job, "WARM_START", "skipped_no_checkpoint")

        if job.stop_event.is_set():
            raise RuntimeError("cancelled")

        _transition(job, "TRAINING", f"training with {algo} on {handle.env_type}")
        log_line(job.run_id, "TRAINING")

        prof = _load_profile_yaml(job.spec.get("profile"))
        total_steps = int(job.spec.get("total_env_steps") or prof.get("total_env_steps") or 50_000)
        if prof.get("rollout_horizon") is not None:
            job.spec.setdefault("rollout_horizon", int(prof["rollout_horizon"]))
        if prof.get("seed") is not None:
            job.spec.setdefault("seed", int(prof["seed"]))
        if prof.get("device"):
            job.spec.setdefault("device", str(prof["device"]))
        ckpt_rel = ""

        tmpl = job.spec.get("template_id") or job.template_id
        train_dev = str(job.spec.get("device") or prof.get("device") or "cpu")
        train_seed = int(job.spec.get("seed") or prof.get("seed") or 0)
        log_line(
            job.run_id,
            f"TRAINING config template={tmpl} algo={algo} env_id={handle.env_id} env_type={handle.env_type} "
            f"steps={total_steps} device={train_dev} seed={train_seed} log={job.log_path}",
        )
        save_studio_job_spec(art, job)

        def _progress(msg: str) -> None:
            log_line(job.run_id, msg)

        if tmpl == "traffic_signal_queue_sim":
            from scripts.train_traffic_signal import build_parser as tp
            from scripts.train_traffic_signal import train_traffic_main

            argv = ["--run_id", job.run_id, "--total_env_steps", str(total_steps)]
            train_traffic_main(tp().parse_args(argv), stop_event=job.stop_event, progress_log=_progress)
            ckpt_rel = str(paths.checkpoints_dir / f"{job.run_id}_traffic_ppo.pt")

        elif handle.num_agents > 1:
            from scripts.train_mappo import build_parser as mp
            from scripts.train_mappo import train_mappo_main

            gthr = float(
                job.spec.get("episode_failure_threshold")
                if job.spec.get("episode_failure_threshold") is not None
                else prof.get("episode_failure_threshold", -5.0)
            )
            ckpt_name = job.spec.get("checkpoint_name") or f"{job.run_id}_mappo.pt"
            mappo_ckpt = paths.checkpoints_dir / str(ckpt_name)
            argv = [
                "--run_id",
                job.run_id,
                "--total_env_steps",
                str(total_steps),
                "--profile",
                str(job.spec.get("profile") or "profiles/offline_train.yaml"),
                "--good-team-failure-threshold",
                str(gthr),
                "--checkpoint",
                str(mappo_ckpt),
            ]
            if warm_ckpt and Path(str(warm_ckpt)).is_file():
                argv.extend(["--init_checkpoint", str(Path(str(warm_ckpt)).resolve())])
            mappo_make_env = handle.make_env if getattr(handle, "env_type", None) == "pettingzoo" else None
            train_mappo_main(
                mp().parse_args(argv),
                stop_event=job.stop_event,
                progress_log=_progress,
                make_env=mappo_make_env,
            )
            ckpt_rel = str(mappo_ckpt)

        elif handle.env_type in ("custom_vision", "custom_tabular", "wizard", "user_upload"):
            from k_llm_toc.studio.single_agent_ppo import SingleAgentPPOConfig, train_single_agent_ppo

            env = handle.make_env()
            cfg = SingleAgentPPOConfig(
                total_env_steps=total_steps,
                rollout_horizon=int(job.spec.get("rollout_horizon") or 512),
                seed=int(job.spec.get("seed") or 0),
                device=str(job.spec.get("device") or "cpu"),
            )
            safe = (handle.env_id or "custom").replace("/", "_")
            ckpt_path = paths.checkpoints_dir / f"{job.run_id}_{safe}_ppo.pt"
            metrics_path = art / "train_metrics.jsonl"
            _warm_path = Path(str(warm_ckpt)) if warm_ckpt else None
            _init_ppo = _warm_path.resolve() if _warm_path and _warm_path.is_file() else None
            train_single_agent_ppo(
                env=env,
                cfg=cfg,
                checkpoint_path=ckpt_path,
                metrics_path=metrics_path,
                run_meta={"run_id": job.run_id, "env_type": handle.env_type},
                init_checkpoint_path=_init_ppo,
                stop_event=job.stop_event,
                progress_log=_progress,
            )
            ckpt_rel = str(ckpt_path)

        else:
            env_id = handle.env_id or job.spec.get("env_id") or "CartPole-v1"
            if _train_gymnasium_subprocess_enabled():
                # Subprocess: autograd runs on that process's main thread (stable on Windows under pytest).
                _train_gymnasium_subprocess(job, env_id, total_steps)
            else:
                from scripts.train_gymnasium_env import build_parser as gp
                from scripts.train_gymnasium_env import train_gymnasium_main

                argv = [
                    "--run_id",
                    job.run_id,
                    "--env_id",
                    env_id,
                    "--total_env_steps",
                    str(total_steps),
                ]
                if warm_ckpt and Path(str(warm_ckpt)).is_file():
                    argv.extend(["--init_checkpoint", str(Path(str(warm_ckpt)).resolve())])
                train_gymnasium_main(gp().parse_args(argv), stop_event=job.stop_event, progress_log=_progress)
            ckpt_rel = str(paths.checkpoints_dir / f"{job.run_id}_{env_id.replace('/', '_')}_ppo.pt")

        if job.stop_event.is_set():
            raise RuntimeError("cancelled")

        log_line(job.run_id, f"TRAINING complete checkpoint={ckpt_rel}")
        try:
            write_last_checkpoint(art, ckpt_rel)
        except Exception:
            pass

        if handle.num_agents > 1:
            _transition(job, "TRIGGERED", "multi-agent train segment complete; monitor for curriculum triggers")
        else:
            rt_noise = float(job.spec.get("red_team_obs_noise_std") or 0.0)
            parts: list[str] = ["Single-agent training segment complete; running diagnostics next."]
            if rt_noise > 0.0:
                parts.append(f"Red-team eval will use observation noise σ={rt_noise}.")
            if int(job.spec.get("robustness_mappo_env_steps") or 0) > 0:
                rz_dom = str(job.spec.get("robustness_mappo_domain_id") or "posg_simple_adversary").strip()
                parts.append(
                    f"Optional MARL robustness follow-up scheduled on {rz_dom} "
                    f"({int(job.spec.get('robustness_mappo_env_steps'))} env steps) after this phase."
                )
            _transition(job, "TRIGGERED", " ".join(parts))

        _transition(
            job,
            "BRIDGING",
            "K-LLM-TOC bridge: running diagnostic pipeline (levels 0–6)",
        )
        log_line(job.run_id, "BRIDGING")
        ws_dict = (job.spec.get("wizard_spec") or {}) if isinstance(job.spec.get("wizard_spec"), dict) else {}
        ks = ws_dict.get("knowledge_sources") if isinstance(ws_dict, dict) else None
        if not ks:
            ks = job.spec.get("knowledge_sources") or ["wikipedia", "arxiv", "semantic_scholar", "github"]

        def _expert_clip(v: Any, n: int) -> str | None:
            if v is None:
                return None
            s = str(v).strip()
            return (s[:n] if s else None)

        es = job.spec.get("expert_spec")
        expert_codegen: dict[str, str] = {}
        if isinstance(es, dict):
            g = _expert_clip(es.get("goal_description"), 4000)
            if g:
                expert_codegen["expert_codegen_goal"] = g
            o = _expert_clip(es.get("observation_description"), 3000)
            if o:
                expert_codegen["expert_codegen_obs"] = o
            a = _expert_clip(es.get("action_description"), 3000)
            if a:
                expert_codegen["expert_codegen_actions"] = a
            r = _expert_clip(es.get("reward_shaping_intent"), 4000)
            if r:
                expert_codegen["expert_codegen_reward_intent"] = r

        diag_cfg = {
            "n_rollout_episodes": int(job.spec.get("diag_rollout_episodes", 12)),
            "failure_threshold": float(job.spec.get("failure_threshold", 0.0)),
            "device": str(job.spec.get("device", "cpu")),
            "seed": int(job.spec.get("seed", 0)),
            "max_cycles": int(job.spec.get("max_cycles", 25)),
            "adversary_reward_threshold": float(job.spec.get("adversary_reward_threshold", 0.5)),
            "episode_failure_threshold": float(job.spec.get("episode_failure_threshold", -5.0)),
            "pac_delta": float(job.spec.get("pac_delta", 0.05)),
            "n_eval_episodes": int(job.spec.get("n_eval_episodes", 30)),
            "cert_min_consecutive_eval_success": int(job.spec.get("cert_min_consecutive_eval_success", 0) or 0),
            "deterministic_synthesis": bool(job.spec.get("deterministic_synthesis", True)),
            "llm_model": str(job.spec.get("llm_model", "qwen/qwen-2.5-coder-32b-instruct")),
            "knowledge_sources": list(ks),
            "red_team_obs_noise_std": float(job.spec.get("red_team_obs_noise_std") or 0.0),
            **expert_codegen,
        }
        ckpt_path = Path(ckpt_rel)
        if not ckpt_path.is_file():
            ckpt_path = paths.checkpoints_dir / ckpt_path.name
        try:
            run_full_pipeline(
                job.run_id,
                str(ckpt_path),
                handle,
                diag_cfg,
                stop_event=job.stop_event,
            )
        except DiagnosticError as de:
            log_line(job.run_id, f"diagnostic pipeline DiagnosticError level {de.level}: {de.message}")
            raise RuntimeError(str(de)) from de

        inj_msg = _persist_adversary_synthesis_artifacts(job.run_id, art)
        log_line(job.run_id, f"INJECTING: {inj_msg}")
        _transition(job, "INJECTING", inj_msg)

        _transition(
            job,
            "OUTER_LOOP",
            "closed-loop re-train: reward shaping, traffic PPO continue, MAPPO adversary rounds",
        )
        outer_ckpt = _outer_loop_reward_shaping_train(job, handle, art, ckpt_rel, paths, prof)
        if outer_ckpt:
            ckpt_rel = outer_ckpt
        outer_traffic = _outer_loop_traffic_ppo_continue(job, handle, art, ckpt_rel, paths, prof)
        if outer_traffic:
            ckpt_rel = outer_traffic
        outer_mappo = _outer_loop_mappo_adversary_train(job, handle, art, ckpt_rel, paths, prof)
        if outer_mappo:
            ckpt_rel = outer_mappo

        rz_steps = int(job.spec.get("robustness_mappo_env_steps") or 0)
        if rz_steps > 0 and int(getattr(handle, "num_agents", 1) or 1) <= 1:
            rz_dom = str(job.spec.get("robustness_mappo_domain_id") or "posg_simple_adversary").strip()
            rz_ver = str(job.spec.get("robustness_mappo_domain_version") or "1").strip() or "1"
            _run_robustness_mappo_curriculum(
                job,
                paths,
                art,
                domain_id=rz_dom,
                domain_version=rz_ver,
                total_steps=rz_steps,
                prof=prof,
            )

        try:
            write_last_checkpoint(art, ckpt_rel)
        except Exception:
            pass

        _transition(job, "EVALUATING", "post-train certification inputs")
        _transition(job, "CERTIFYING", "building certification report")
        log_line(job.run_id, "CERTIFYING")

        import numpy as np

        metrics_path = art / "train_metrics.jsonl"
        episode_returns: list[float] = []
        if metrics_path.exists():
            for line in metrics_path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line.strip())
                except json.JSONDecodeError:
                    continue
                if row.get("record") != "episode":
                    continue
                v = row.get("return_mean")
                if v is None:
                    v = row.get("ep_return")
                if v is None and row.get("ep_return_agent_0") is not None:
                    # MAPPO / PettingZoo: aggregate mean return across good agents for certification narrative.
                    g0 = float(row.get("ep_return_agent_0") or 0.0)
                    g1 = float(row.get("ep_return_agent_1") or 0.0)
                    v = (g0 + g1) / 2.0
                if v is not None:
                    episode_returns.append(float(v))

        training_tail_mean = float(np.mean(episode_returns[-20:])) if episode_returns else 0.0
        training_tail_std = (
            float(np.std(episode_returns[-20:])) if len(episode_returns) >= 2 else 0.0
        )
        total_episodes = len(episode_returns)

        pac_path = art / "level_6_pac_eval.json"
        pac_data: dict[str, Any] = {}
        if pac_path.exists():
            pac_data = json.loads(pac_path.read_text(encoding="utf-8"))

        ev_m = pac_data.get("eval_return_mean")
        ev_s = pac_data.get("eval_return_std")
        if ev_m is not None:
            final_return_mean = float(ev_m)
            final_return_std = float(ev_s) if ev_s is not None else 0.0
        else:
            final_return_mean = training_tail_mean
            final_return_std = training_tail_std

        convergence_episode = None
        if len(episode_returns) >= 20 and training_tail_mean > 0:
            for i in range(19, len(episode_returns)):
                rm = float(np.mean(episode_returns[i - 19 : i + 1]))
                if rm > 0.8 * training_tail_mean:
                    convergence_episode = i + 1
                    break

        mapping_path = art / "kllm_mapping.json"
        kllm_mapping = {}
        if mapping_path.exists():
            kllm_mapping = json.loads(mapping_path.read_text(encoding="utf-8"))

        spec = job.spec
        if spec.get("mode") == "wizard" and spec.get("wizard_spec"):
            env_description = str(spec["wizard_spec"].get("agent_description") or "")
            n_agents_cert = int(spec["wizard_spec"].get("n_agents", 1))
        else:
            es = spec.get("expert_spec") or {}
            env_description = (
                f'{es.get("mode")}:{es.get("value")}' if es else str(job.prompt or "")
            )
            n_agents_cert = int(handle.num_agents)

        algo_cert = "MAPPO" if n_agents_cert > 1 else "PPO"

        def _pac(key: str) -> Any:
            if key in pac_data:
                return pac_data.get(key)
            return pac_data.get(key.upper())

        n_eval = int(_pac("n_eval_episodes") or _pac("n_episodes") or 0)
        emp_fr = float(_pac("empirical_failure_rate") or 0.0)
        h_ub = float(_pac("hoeffding_upper_bound") or 1.0)
        delta = float(_pac("delta") or _pac("pac_delta") or 0.05)
        zsc_m = _pac("zsc")
        if zsc_m is None:
            zsc_m = _pac("ZSC")
        if zsc_m is None and _pac("eval_success_rate") is not None:
            zsc_m = float(_pac("eval_success_rate"))
        sdi_m = _pac("sdi")
        if sdi_m is None:
            sdi_m = _pac("SDI")
        if sdi_m is None and _pac("eval_return_std") is not None:
            sdi_m = float(_pac("eval_return_std"))
        cert_min_succ = int(job.spec.get("cert_min_consecutive_eval_success", 0) or 0)
        eval_max_run = int(_pac("eval_max_consecutive_successes") or 0)

        saw_steps = None
        adap_path = art / "adaptation_sawtooth.json"
        if adap_path.exists():
            ad = json.loads(adap_path.read_text(encoding="utf-8"))
            pts = ad.get("points") or []
            rs = [p.get("recovery_steps") for p in pts if p.get("recovery_steps") is not None]
            if rs:
                saw_steps = float(np.mean(rs))

        trigger_ev = ((kllm_mapping.get("pillars") or {}).get("trigger") or {}).get("events") or []
        n_inj = len(trigger_ev)

        syn_fp_path = art / "synthesis_fingerprint.json"
        obs_syn_fp = None
        if syn_fp_path.exists():
            try:
                obs_syn_fp = json.loads(syn_fp_path.read_text(encoding="utf-8")).get("fingerprint")
            except json.JSONDecodeError:
                obs_syn_fp = None
        exp_syn_fp = job.spec.get("expected_synthesis_fingerprint")

        saliency_comparison = None
        l2_path = art / "level_2_captum_attribution.json"
        if l2_path.exists():
            try:
                l2_data = json.loads(l2_path.read_text(encoding="utf-8"))
                tops = l2_data.get("top_features") or []
                mode = str(l2_data.get("attribution_mode") or "")
                ig_rationale = (
                    "PAC-style bounds in this certificate are computed on the evaluation protocol "
                    "downstream of the diagnostic chain; Captum IG features listed here are the "
                    "attribution inputs that seeded Wikipedia RAG and LLM tactic synthesis."
                )
                if mode == "uniform_fallback":
                    ig_rationale = (
                        "Level-2 attribution mode is **uniform_fallback** (scores are not from "
                        "Integrated Gradients). PAC/eval metrics remain real. Default runs use real IG; "
                        "this appears when IG was disabled (KLLM_TOC_CAPTUM_IG=0), Captum is missing, "
                        "or IG failed. Set KLLM_TOC_STRICT_ATTRIBUTION=1 to refuse the run without real IG."
                    )
                saliency_comparison = {
                    "attribution_mode": mode or "unknown",
                    "failure_trigger_features": tops[:8],
                    "certificate_rationale": ig_rationale,
                    "post_hardening_summary": (
                        "Strict before/after saliency on an identical probe batch requires a second "
                        "Captum pass after re-training; use ZSC/SDI and return curves as empirical "
                        "evidence of robustness recovery until that second pass is recorded."
                    ),
                }
            except json.JSONDecodeError:
                saliency_comparison = None

        import hashlib

        cert_env_sha: str | None = None
        gen_env_path = art / "generated_env.py"
        if gen_env_path.is_file():
            cert_env_sha = hashlib.sha256(gen_env_path.read_bytes()).hexdigest()

        cert_metrics = {
            "total_episodes": total_episodes,
            "final_return_mean": final_return_mean,
            "final_return_std": final_return_std,
            "training_tail_return_mean": training_tail_mean,
            "training_tail_return_std": training_tail_std,
            "convergence_episode": convergence_episode,
            "cert_min_consecutive_eval_success": cert_min_succ,
            "eval_max_consecutive_successes": eval_max_run,
            "zsc": zsc_m,
            "sdi": sdi_m,
            "regret_mean": _pac("regret_mean"),
            "regret_max": _pac("regret_max"),
            "empirical_failure_rate": emp_fr,
            "hoeffding_upper_bound": h_ub,
            "pac_delta": delta,
            "n_eval_episodes": n_eval,
            "pac_warning": pac_data.get("warning"),
            "pac_bayes_upper_bound": (
                float(pac_data["pac_bayes_upper_bound"])
                if pac_data.get("pac_bayes_upper_bound") is not None
                else None
            ),
            "pac_bayes_note": (str(pac_data["pac_bayes_note"]) if pac_data.get("pac_bayes_note") else None),
            "pac_bayes_param_count": (
                int(pac_data["pac_bayes_param_count"])
                if pac_data.get("pac_bayes_param_count") is not None
                else None
            ),
            "n_injections": n_inj,
            "sawtooth_recovery_steps": saw_steps,
            "synthesis_fingerprint": obs_syn_fp,
            "expected_synthesis_fingerprint": exp_syn_fp,
            "saliency_comparison": saliency_comparison,
            "certified_env_sha256": cert_env_sha,
            "safety_gate_interval_k": int(spec.get("safety_gate_interval_k", 1)),
            "safety_gate_checked_each_k": True,
        }
        if pac_data.get("eval_red_team_return_mean") is not None:
            cert_metrics["red_team_obs_noise_std"] = pac_data.get("red_team_obs_noise_std")
            cert_metrics["eval_red_team_return_mean"] = float(pac_data["eval_red_team_return_mean"])
            cert_metrics["eval_red_team_return_std"] = float(pac_data.get("eval_red_team_return_std") or 0.0)
            cert_metrics["eval_red_team_success_rate"] = float(pac_data.get("eval_red_team_success_rate") or 0.0)

        cert_dict = build_certification_report(
            run_id=job.run_id,
            metrics=cert_metrics,
            kllm_mapping=kllm_mapping,
            env_description=env_description,
            env_source=str(getattr(handle, "source", "unknown")),
            algorithm=algo_cert,
            n_agents=n_agents_cert,
        )

        if kllm_mapping and "pillars" in kllm_mapping:
            proof = kllm_mapping["pillars"].setdefault("proof", {})
            proof["verdict"] = cert_dict.get("verdict")
            proof["verdict_reason"] = cert_dict.get("verdict_reason")
            proof["zsc"] = cert_dict.get("zsc")
            proof["sdi"] = cert_dict.get("sdi")
            proof["hoeffding_bound"] = cert_dict.get("hoeffding_upper_bound")
            proof["n_eval_episodes"] = cert_dict.get("n_eval_episodes")
            kllm_mapping["status"] = "DONE"
            kllm_mapping["job_completed_at"] = _iso()
            mapping_path.write_text(json.dumps(kllm_mapping, indent=2), encoding="utf-8")

        append_job_event(
            job.run_id,
            "CERTIFYING",
            f"Verdict: {cert_dict.get('verdict')} — {cert_dict.get('verdict_reason')}",
        )

        spec = job.spec or {}
        meta_extra: dict[str, Any] = {}
        if obs_syn_fp:
            meta_extra["synthesis_fingerprint"] = obs_syn_fp
        if exp_syn_fp:
            meta_extra["expected_synthesis_fingerprint"] = exp_syn_fp
        write_metadata(
            job.run_id,
            {
                **meta_extra,
                "run_id": job.run_id,
                "checkpoint": ckpt_rel,
                "verdict": cert_dict.get("verdict"),
                "env_id": handle.env_id,
                "algorithm": algo_cert,
                "act_dim": int(getattr(handle, "act_dim", 0) or 0),
                "human_constraints": {
                    "delta": float(
                        spec.get("human_delta") if spec.get("human_delta") is not None else spec.get("pac_delta") or 0.05
                    ),
                    "epsilon": float(
                        spec.get("human_epsilon")
                        if spec.get("human_epsilon") is not None
                        else spec.get("hoeffding_epsilon")
                        or 0.10
                    ),
                },
            },
        )

        _transition(job, "DONE", "completed")
        log_line(job.run_id, "DONE")
    except Exception as e:  # noqa: BLE001
        job.state = "FAILED"
        job.exit_message = str(e)
        job.updated_at = _iso()
        append_job_event(job.run_id, "FAILED", str(e))
        log_line(job.run_id, f"FAILED: {e}")
        try:
            persist_failure_artifacts(job=job, paths=paths, art=art, exit_message=str(e))
        except Exception:
            pass


def start_platform_job(
    *,
    template_id: str,
    prompt: str,
    run_id: str | None = None,
    job_id: str | None = None,
    **kwargs: Any,
) -> PlatformJob:
    jid = job_id or str(uuid.uuid4())
    rid = run_id or jid
    spec = {"template_id": template_id, **kwargs}
    job = PlatformJob(
        job_id=jid,
        run_id=rid,
        state="QUEUED",
        template_id=template_id,
        prompt=prompt,
        spec=spec,
    )
    append_job_event(rid, "QUEUED", "accepted")
    with _JOB_LOCK:
        _JOB_REGISTRY[jid] = job

    th = threading.Thread(target=_worker, args=(job,), daemon=False)
    job.thread = th
    th.start()
    return job

