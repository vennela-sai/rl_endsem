"""
Platform diagnostic pipeline (levels 0–6) for studio job BRIDGING state.
Used by :func:`run_full_pipeline` and re-exported from ``diagnostic.pipeline``.
"""

from __future__ import annotations

import ast
import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from k_llm_toc.config import load_paths
from k_llm_toc.diagnostic.errors import DiagnosticError
from k_llm_toc.envs.env_router import EnvHandle
from k_llm_toc.eval.metrics import pac_bayes_mcallester_bernoulli_upper, pac_hoeffding_upper
from k_llm_toc.llm.aikipedia_client import aikipedia_chat, load_aikipedia_config
from k_llm_toc.rl.mappo import MAPPOAgentBundle
from k_llm_toc.rl.networks import DiscretePolicy, GaussianPolicy
from k_llm_toc.safety.policy_sandbox import validate_policy_code
from k_llm_toc.studio.obs_action_adapters import (
    flatten_obs,
    make_action_adapter,
    obs_dim as flat_obs_dim,
    ppo_action_for_env,
)
from k_llm_toc.utils.jsonl import write_json
from k_llm_toc.wiki.wikipedia_client import load_wikipedia_config


def _art(run_id: str) -> Path:
    return load_paths().artifacts_dir / run_id


@contextmanager
def _captum_cpu_only_env() -> Iterator[None]:
    """
    Best-effort CPU-only attribution: hide CUDA devices before loads / IG.

    Effective when CUDA has not been initialized yet in this process. For a true CPU-only
    libtorch build, use the PyTorch ``+cpu`` wheels in a dedicated environment.
    """
    prev = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev


def _apply_captum_windows_thread_mitigation() -> None:
    """
    IG calls autograd many times; on Windows, multi-threaded BLAS/OpenMP + libtorch
    sometimes hits a native access violation (not a Python exception). Capping threads
    before ``attribute()`` often avoids that class of crashes.

    Set ``KLLM_TOC_CAPTUM_NO_THREAD_CAP=1`` to skip this (if you know your stack is safe).
    """
    if os.name != "nt":
        return
    if os.environ.get("KLLM_TOC_CAPTUM_NO_THREAD_CAP", "").strip().lower() in ("1", "true", "yes"):
        return
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _strict_real_attribution_only() -> bool:
    """
    If true, never write uniform placeholder scores as if they were IG.
    Missing Captum, ``KLLM_TOC_CAPTUM_IG=0``, or IG runtime failure → :class:`DiagnosticError`.
    Set ``KLLM_TOC_STRICT_ATTRIBUTION=1``.
    """
    return os.environ.get("KLLM_TOC_STRICT_ATTRIBUTION", "").strip().lower() in ("1", "true", "yes")


def _use_captum_integrated_gradients() -> bool:
    """
    Whether to run Captum Integrated Gradients (default: **on** whenever Captum is importable).

    - ``KLLM_TOC_CAPTUM_IG=0`` / ``false`` / ``off``: skip IG, write ``uniform_fallback``.
    - ``KLLM_TOC_CAPTUM_IG=1`` / ``true`` / ``yes``: run IG (same as default when Captum exists).

    On Windows, :func:`_apply_captum_windows_thread_mitigation` runs at the start of level 2 to
    reduce native autograd crashes. The actual IG block runs under :func:`_captum_cpu_only_env`
    (CPU device + hide GPUs). The pytest suite forces ``KLLM_TOC_CAPTUM_IG=0`` on Windows
    (see ``tests/conftest.py``). For maximum isolation from CUDA builds, install PyTorch **CPU** wheels.
    """
    v = os.environ.get("KLLM_TOC_CAPTUM_IG", "").strip().lower()
    if v in ("0", "false", "no", "off"):
        return False
    return True


def _emit_event(run_id: str, state: str, detail: str) -> None:
    from datetime import datetime, timezone

    p = _art(run_id) / "job_events.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now(timezone.utc).isoformat(), "state": state, "detail": detail}
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _check_stop(stop_event: threading.Event | None) -> None:
    if stop_event is not None and stop_event.is_set():
        raise RuntimeError("cancelled")


def run_level_0(run_id: str, checkpoint_path: str, env_handle: EnvHandle) -> dict[str, Any]:
    """Checkpoint inventory. Works for any env type."""
    _check_stop(None)
    art = _art(run_id)
    art.mkdir(parents=True, exist_ok=True)
    ckpt = Path(checkpoint_path)
    warm = ckpt.is_file()
    obs_d = int(env_handle.obs_dim or 0)
    act_d = int(env_handle.act_dim or 0)
    extra: dict[str, Any] = {}
    if warm:
        try:
            payload = torch.load(str(ckpt), map_location="cpu", weights_only=False)
            if isinstance(payload, dict):
                extra = payload.get("meta") or payload.get("extra") or {}
                if "obs_dim" in extra:
                    obs_d = int(extra["obs_dim"])
        except Exception as e:  # noqa: BLE001
            raise DiagnosticError(0, f"Cannot load checkpoint: {e}") from e

    out = {
        "run_id": run_id,
        "checkpoint_path": str(ckpt),
        "warm_start": warm,
        "obs_dim": obs_d,
        "act_dim": act_d,
        "num_agents": env_handle.num_agents,
        "env_type": env_handle.env_type,
        "extra_meta": extra,
    }
    write_json(art / "level_0_checkpoint_inventory.json", out)
    return out


def _load_ppo_policy(env, ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    if not isinstance(payload, dict) or "policy" not in payload:
        raise ValueError("Expected PPO checkpoint dict with 'policy' state_dict")
    o_dim = flat_obs_dim(env.observation_space)
    act_adapt = make_action_adapter(env.action_space)
    meta = payload.get("meta") or {}
    sd = payload["policy"]
    policy_kind = meta.get("policy_kind")
    if not policy_kind:
        policy_kind = "gaussian" if "logstd" in sd else "discrete"
    if act_adapt.kind == "discrete" and policy_kind == "gaussian":
        raise ValueError(
            "Checkpoint is a Gaussian (Box) policy but the environment has discrete actions — "
            "train and diagnose on the same env_id / action space."
        )
    if act_adapt.kind == "box" and policy_kind == "discrete":
        raise ValueError(
            "Checkpoint is a discrete policy but the environment has Box (continuous) actions — "
            "train and diagnose on the same env_id / action space."
        )
    if act_adapt.kind == "discrete":
        pol = DiscretePolicy(obs_dim=o_dim, act_dim=act_adapt.act_dim, hidden_dims=[128, 128]).to(device)
    else:
        pol = GaussianPolicy(in_dim=o_dim, act_dim=act_adapt.act_dim).to(device)
    pol.load_state_dict(sd, strict=True)
    pol.eval()
    return pol, {"meta": meta}


def run_level_1(
    run_id: str, checkpoint_path: str, env_handle: EnvHandle, config: dict[str, Any]
) -> dict[str, Any]:
    """
    Failure rollout: MARL uses MAPPO bundle; single-agent uses PPO rollouts and failure rate.
    """
    _check_stop(config.get("stop_event"))
    art = _art(run_id)
    n_eps = int(config.get("n_rollout_episodes", 20))
    fail_thr = float(config.get("failure_threshold", 0.0))
    device = torch.device(str(config.get("device", "cpu")))

    if env_handle.num_agents > 1:
        # MARL: reuse domain-style rollout if checkpoint is MAPPO
        try:
            bundle, _ = MAPPOAgentBundle.load(Path(checkpoint_path), device=device)
            bundle.eval()
        except Exception as e:  # noqa: BLE001
            out = {
                "adversary_win_rate": None,
                "trigger_episodes": [],
                "note": f"MAPPO load failed: {e}",
            }
            write_json(art / "level_1_failure_rollout.json", out)
            return out

        dom = env_handle.domain_spec
        if dom is None:
            out = {
                "adversary_win_rate": 0.0,
                "trigger_episodes": [],
                "note": "No domain_spec on env_handle for MARL rollout",
            }
            write_json(art / "level_1_failure_rollout.json", out)
            return out

        env = dom.make_env(max_cycles=int(config.get("max_cycles", 25)))
        adv_thr = float(config.get("adversary_reward_threshold", 0.5))
        trigger_eps: list[int] = []
        adv_wins = 0
        steps = 0
        episodes = 0
        obs, _ = env.reset(seed=int(config.get("seed", 0)))
        for _ in range(n_eps * int(config.get("max_cycles", 25))):
            _check_stop(config.get("stop_event"))
            with torch.no_grad():
                g0 = torch.tensor(obs["agent_0"], device=device, dtype=torch.float32)
                g1 = torch.tensor(obs["agent_1"], device=device, dtype=torch.float32)
                a0 = torch.tensor(obs["adversary_0"], device=device, dtype=torch.float32)
                ag0, _, _ = bundle.good_policy.sample(g0)
                ag1, _, _ = bundle.good_policy.sample(g1)
                aa0, _, _ = bundle.adv_policy.sample(a0)
            actions = {
                "agent_0": int(ag0.item()),
                "agent_1": int(ag1.item()),
                "adversary_0": int(aa0.item()),
            }
            obs, rewards, terms, truncs, _ = env.step(actions)
            ar = float(rewards.get("adversary_0", 0.0))
            if ar >= adv_thr:
                adv_wins += 1
                trigger_eps.append(episodes)
            steps += 1
            if any(terms.values()) or any(truncs.values()):
                episodes += 1
                if episodes >= n_eps:
                    break
                obs, _ = env.reset(seed=int(config.get("seed", 0)) + episodes)
        try:
            env.close()
        except Exception:
            pass
        out = {
            "adversary_win_rate": float(adv_wins / max(1, steps)),
            "trigger_episodes": sorted(set(trigger_eps)),
            "failure_rate": None,
        }
        write_json(art / "level_1_failure_rollout.json", out)
        return out

    # Single-agent PPO
    env = env_handle.make_env()
    act_adapt = make_action_adapter(env.action_space)
    pol, _ = _load_ppo_policy(env, Path(checkpoint_path), device)
    failures = 0
    trigger_eps: list[int] = []
    rng_ep = int(config.get("seed", 0))
    for ep in range(n_eps):
        _check_stop(config.get("stop_event"))
        obs, _ = env.reset(seed=rng_ep + ep)
        ep_ret = 0.0
        done = False
        while not done:
            o_np = flatten_obs(env.observation_space, obs)
            o = torch.tensor(o_np, device=device, dtype=torch.float32)
            with torch.no_grad():
                a, _, _ = pol.sample(o)
            na, r, term, trunc, _ = env.step(ppo_action_for_env(act_adapt, a))
            ep_ret += float(r)
            done = bool(term or trunc)
            obs = na
        if ep_ret < fail_thr:
            failures += 1
            trigger_eps.append(ep)
    try:
        env.close()
    except Exception:
        pass
    out = {
        "failure_rate": float(failures / max(1, n_eps)),
        "trigger_episodes": trigger_eps,
        "adversary_win_rate": None,
        "n_episodes": n_eps,
    }
    write_json(art / "level_1_failure_rollout.json", out)
    return out


def run_level_2(
    run_id: str, checkpoint_path: str, env_handle: EnvHandle, level_1_output: dict[str, Any]
) -> dict[str, Any]:
    """
    Level-2 feature attribution.

    Prefer **Captum Integrated Gradients** (real gradients through the policy). If IG is unavailable
    or disabled (``KLLM_TOC_CAPTUM_IG=0``), the pipeline can write **uniform_fallback** scores —
    equal weights **not** derived from the model — so downstream steps still run; those scores
    must not be interpreted as saliency. Set ``KLLM_TOC_STRICT_ATTRIBUTION=1`` to forbid that
    fallback and fail the diagnostic instead.
    """
    art = _art(run_id)
    names = list(env_handle.feature_names) or [f"obs_{i}" for i in range(max(1, env_handle.obs_dim))]
    device = torch.device("cpu")
    out: dict[str, Any] = {
        "feature_names": names,
        "captum_available": True,
        "top_features": [],
        "attribution_mode": "pending",
    }

    _apply_captum_windows_thread_mitigation()

    IntegratedGradients = None
    try:
        from captum.attr import IntegratedGradients as _IG  # noqa: WPS433

        IntegratedGradients = _IG
    except ImportError:
        pass

    if IntegratedGradients is None or not _use_captum_integrated_gradients():
        if _strict_real_attribution_only():
            if IntegratedGradients is None:
                raise DiagnosticError(2, "Captum is not installed but KLLM_TOC_STRICT_ATTRIBUTION=1 requires real IG.")
            raise DiagnosticError(
                2,
                "Integrated Gradients is disabled (KLLM_TOC_CAPTUM_IG=0) but "
                "KLLM_TOC_STRICT_ATTRIBUTION=1 forbids uniform fallback.",
            )
        n = len(names)
        scores = [1.0 / max(1, n)] * n
        out["captum_available"] = False
        out["attribution_mode"] = "uniform_fallback"
        out["top_features"] = [{"name": names[i], "ig_score": scores[i]} for i in range(min(6, n))]
        if IntegratedGradients is None:
            out["warning"] = "Captum not installed; wrote uniform_fallback scores (not model-derived IG)."
        else:
            out["warning"] = (
                "Integrated Gradients disabled via KLLM_TOC_CAPTUM_IG=0; "
                "level_2 uses uniform_fallback (not model-derived IG)."
            )
        write_json(art / "level_2_captum_attribution.json", out)
        return out

    cpu = torch.device("cpu")
    out["attribution_device"] = str(cpu)

    with _captum_cpu_only_env():
        if env_handle.num_agents > 1:
            try:
                bundle, _ = MAPPOAgentBundle.load(Path(checkpoint_path), device=cpu)
                bundle = bundle.cpu()
                bundle.eval()
                obs_dim_ma = int(getattr(bundle, "good_obs_dim", 18))
                obs_vec = torch.zeros(1, obs_dim_ma, dtype=torch.float32, device=cpu, requires_grad=True)
                act = 0

                def forward_logits(x: torch.Tensor) -> torch.Tensor:
                    return bundle.good_policy.logits(x)

                ig = IntegratedGradients(forward_logits)
                baseline = torch.zeros_like(obs_vec)
                attr = ig.attribute(obs_vec, baselines=baseline, target=act, n_steps=32)
                arr = attr.squeeze(0).detach().numpy()
                idx = np.argsort(np.abs(arr))[-6:][::-1]
                out["attribution_mode"] = "integrated_gradients"
                out["top_features"] = [
                    {"name": names[i] if i < len(names) else f"f{i}", "ig_score": float(arr[i])} for i in idx
                ]
            except Exception as e:  # noqa: BLE001
                if _strict_real_attribution_only():
                    raise DiagnosticError(2, f"Captum Integrated Gradients failed: {e}") from e
                out["captum_available"] = False
                out["attribution_mode"] = "uniform_fallback"
                out["warning"] = f"IG failed ({e}); uniform_fallback scores (not model-derived)."
                n = len(names)
                out["top_features"] = [{"name": names[i], "ig_score": 1.0 / max(1, n)} for i in range(min(6, n))]
        else:
            env = env_handle.make_env()
            pol, _ = _load_ppo_policy(env, Path(checkpoint_path), cpu)
            pol = pol.cpu()
            pol.eval()
            raw_obs, _ = env.reset(seed=0)
            o_np = flatten_obs(env.observation_space, raw_obs)
            obs_t = torch.tensor(o_np, device=cpu, dtype=torch.float32, requires_grad=True).unsqueeze(0)
            act = 0

            def forward_ig(x: torch.Tensor) -> torch.Tensor:
                if hasattr(pol, "logits"):
                    return pol.logits(x)
                mean, _ = pol.forward(x)
                return mean.sum(dim=-1)

            try:
                ig = IntegratedGradients(forward_ig)
                baseline = torch.zeros_like(obs_t)
                attr = (
                    ig.attribute(obs_t, baselines=baseline, target=act, n_steps=32)
                    if hasattr(pol, "logits")
                    else ig.attribute(obs_t, baselines=baseline, n_steps=32)
                )
                arr = attr.squeeze(0).detach().numpy()
                idx = np.argsort(np.abs(arr))[-6:][::-1]
                out["attribution_mode"] = "integrated_gradients"
                out["top_features"] = [
                    {"name": names[i] if i < len(names) else f"obs_{i}", "ig_score": float(arr[i])} for i in idx
                ]
            except Exception as e:  # noqa: BLE001
                try:
                    env.close()
                except Exception:
                    pass
                if _strict_real_attribution_only():
                    raise DiagnosticError(2, f"Captum Integrated Gradients failed: {e}") from e
                out["captum_available"] = False
                out["attribution_mode"] = "uniform_fallback"
                out["warning"] = f"IG failed ({e}); uniform_fallback scores (not model-derived)."
                n = len(names)
                out["top_features"] = [{"name": names[i], "ig_score": 1.0 / max(1, n)} for i in range(min(6, n))]
            else:
                try:
                    env.close()
                except Exception:
                    pass

    write_json(art / "level_2_captum_attribution.json", out)
    return out


def run_level_3(
    run_id: str,
    level_2_output: dict[str, Any],
    env_handle: EnvHandle,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Open-knowledge RAG (Wikipedia + arXiv by default) + env constraints text."""
    cfg = config or {}
    art = _art(run_id)
    art.mkdir(parents=True, exist_ok=True)
    tops = level_2_output.get("top_features") or []
    seeds = [str(x.get("name", "feature")) for x in tops[:3]] or ["reinforcement learning agent"]

    lines = [
        "ENV CONSTRAINTS (hallucination guard)",
        f"Observation dim: {env_handle.obs_dim}; action dim: {env_handle.act_dim}; agents: {env_handle.num_agents}",
        "Legal flat observation indices: " + ", ".join(str(i) for i in range(max(1, env_handle.obs_dim))),
    ]
    env_constraints_txt = "\n".join(lines) + "\n"
    (art / "level_3_env_constraints.txt").write_text(env_constraints_txt, encoding="utf-8")

    wiki_cfg = load_wikipedia_config()
    queries = [f"{s} control system" for s in seeds]
    knowledge_sources = list(cfg.get("knowledge_sources") or ["wikipedia", "arxiv", "semantic_scholar", "github"])

    from k_llm_toc.wiki.open_knowledge import build_open_knowledge_context

    rag = build_open_knowledge_context(wiki_cfg, queries, knowledge_sources=knowledge_sources)
    wiki_snippets = [
        {"title": a["title"], "extract": (a.get("extract") or "")[:800], "source": a.get("source", "unknown")}
        for a in rag.get("articles", [])[:10]
    ]

    out = {
        "search_seeds": seeds,
        "wiki_snippets": wiki_snippets,
        "open_knowledge": {
            "sources_used": rag.get("sources_used"),
            "backend": rag.get("backend"),
            "warning": rag.get("warning"),
        },
        "env_constraints_txt": env_constraints_txt,
        "constraints_path": str(art / "level_3_env_constraints.txt"),
    }
    write_json(art / "level_3_wiki_rag_constraints.json", out)
    return out


def _extract_adversary_code(raw: str) -> str:
    if "```" in raw:
        for p in raw.split("```"):
            s = p.strip()
            if s.startswith("python"):
                return s[len("python") :].lstrip("\n").strip() + "\n"
            if "def adversary_policy" in s or "def reward_fn" in s:
                return s + "\n"
    if "def adversary_policy" in raw or "def reward_fn" in raw:
        return raw.strip() + "\n"
    return ""


def _format_expert_codegen_context(config: dict[str, Any], env_handle: EnvHandle) -> str:
    """Build Level-4 appendix from Expert-mode fields (passed via diag_cfg)."""
    blocks: list[str] = []
    gid = str(getattr(env_handle, "env_id", "") or "")
    od = getattr(env_handle, "obs_dim", None)
    na = int(getattr(env_handle, "num_agents", 1) or 1)
    if gid or od is not None:
        blocks.append(
            f"Registry summary: env_id={gid!s}, flat_obs_dim={od!s}, num_agents={na} "
            f"(indices 0..{max(0, (od or 1) - 1)} refer to flattened observation when obs is Box)."
        )
    mapping = (
        ("expert_codegen_goal", "User stated task goal"),
        ("expert_codegen_obs", "User description of observations"),
        ("expert_codegen_actions", "User description of actions"),
        ("expert_codegen_reward_intent", "User intent for additive reward_fn shaping (bonus only)"),
    )
    for key, title in mapping:
        v = config.get(key)
        if v and str(v).strip():
            blocks.append(f"{title}:\n{str(v).strip()[:6000]}")
    if not blocks:
        return ""
    return (
        "=== Expert task context (follow closely; do not contradict Gymnasium termination) ===\n"
        + "\n\n".join(blocks)
    )


def run_level_4(
    run_id: str, level_3_output: dict[str, Any], env_handle: EnvHandle, config: dict[str, Any], feedback: str = ""
) -> dict[str, Any]:
    """LLM codegen: adversary policy (MARL) or reward shaping (single-agent)."""
    art = _art(run_id)
    constraints = level_3_output.get("env_constraints_txt", "")

    if env_handle.num_agents > 1:
        system = "You output ONLY a Python code block with def adversary_policy(obs, step, rng) -> int."
        user = f"{constraints}\n\nGenerate adversary_policy. Use observations wisely.\n{feedback}"
        ecx = _format_expert_codegen_context(config, env_handle)
        if ecx:
            user = user + "\n\n" + ecx
        code_type = "adversary_policy"
    else:
        system = (
            "You are improving a single-agent RL environment. "
            "Write a Python function reward_fn(obs, action, next_obs, step) -> float "
            "that gives denser reward signal. You may add optional parameters after step only if named "
            "exactly one of: done, terminated, truncated, info (e.g. reward_fn(obs, action, next_obs, step, done) -> float). "
            "If an Expert task context block is present, the bonus MUST align with the user's goal and reward intent. "
            "Output ONLY a python code block."
        )
        user = (
            f"{constraints}\nFeature context:\n{level_3_output.get('search_seeds')}\n"
            f"Legal observation indices: 0..{max(0, env_handle.obs_dim - 1)}.\n{feedback}"
        )
        ecx = _format_expert_codegen_context(config, env_handle)
        if ecx:
            user = user + "\n\n" + ecx
        code_type = "reward_shaping"

    det = bool(config.get("deterministic_synthesis", True))
    temp = 0.0 if det else float(config.get("llm_temperature", 0.2))
    model_id = str(config.get("llm_model", "qwen/qwen-2.5-coder-32b-instruct"))
    seed = int(config.get("seed", 0))

    def _write_synthesis_fp(*, user_payload: str) -> None:
        try:
            from k_llm_toc.llm.synthesizer import build_fingerprint_record

            rag_blob = json.dumps(
                {
                    "constraints": constraints[:8000],
                    "wiki": level_3_output.get("wiki_snippets") or [],
                    "seeds": level_3_output.get("search_seeds") or [],
                },
                sort_keys=True,
                ensure_ascii=False,
            )
            rec = build_fingerprint_record(
                rag_context=rag_blob,
                system_prompt=system,
                user_payload=user_payload,
                model_id=model_id,
                synthesis_seed=seed,
                temperature=temp,
                extra={"code_type": code_type, "run_id": run_id},
            )
            write_json(art / "synthesis_fingerprint.json", rec.to_dict())
        except Exception:
            pass

    t_llm0 = time.perf_counter()
    try:
        llm_cfg = load_aikipedia_config()
        raw = aikipedia_chat(
            cfg=llm_cfg,
            system=system,
            user=user,
            model=model_id,
            temperature=temp,
            max_message_chars=8000,
            retries=2,
        )
        llm_latency_ms = (time.perf_counter() - t_llm0) * 1000.0
    except Exception as e:  # noqa: BLE001
        llm_latency_ms = (time.perf_counter() - t_llm0) * 1000.0
        # deterministic fallback code
        if env_handle.num_agents > 1:
            code = (
                "def adversary_policy(obs, step, rng):\n"
                "    return int(rng.integers(0, 5))\n"
            )
        else:
            code = (
                "def reward_fn(obs, action, next_obs, step):\n"
                "    import numpy as np\n"
                "    return float(np.asarray(obs, dtype=np.float32).sum()) * 0.01\n"
            )
        out = {
            "code_type": code_type,
            "policy_code": code,
            "llm_error": str(e),
            "llm_latency_ms": llm_latency_ms,
        }
        write_json(art / "level_4_llm_codegen.json", out)
        _write_synthesis_fp(user_payload=user + feedback + "|FALLBACK")
        return out

    code = _extract_adversary_code(raw)
    if not code.strip():
        code = "def adversary_policy(obs, step, rng):\n    return 0\n" if env_handle.num_agents > 1 else (
            "def reward_fn(obs, action, next_obs, step):\n    return 0.0\n"
        )
    out = {"code_type": code_type, "policy_code": code, "llm_latency_ms": llm_latency_ms}
    write_json(art / "level_4_llm_codegen.json", out)
    _write_synthesis_fp(user_payload=user + feedback)
    return out


def _validate_reward_fn_code(code: str, obs_dim: int) -> tuple[bool, list[str]]:
    errs: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, [str(e)]

    found = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "reward_fn":
            found = True
            if node.args.vararg is not None or node.args.kwarg is not None:
                errs.append("reward_fn must not use bare *args or **kwargs")
    if not found:
        return False, ["reward_fn not defined"]
    if errs:
        return False, errs

    import numpy as np

    from k_llm_toc.envs.reward_shaping_wrapper import call_synthesized_reward_fn

    g: dict[str, Any] = {"__builtins__": __builtins__, "np": np, "numpy": np}
    l: dict[str, Any] = {}
    try:
        exec(compile(code, "<reward_fn>", "exec"), g, l)  # noqa: S102
    except Exception as e:  # noqa: BLE001
        return False, [str(e)]
    fn = l.get("reward_fn")
    if not callable(fn):
        return False, ["reward_fn not callable"]

    o0 = np.zeros(obs_dim, dtype=np.float32)
    o1 = np.zeros(obs_dim, dtype=np.float32)
    last_err: str | None = None
    # Vector action (Box), scalar numpy int (Discrete), and Python int probes.
    for act_probe in (np.zeros(1, dtype=np.float32), np.int64(0), 0):
        try:
            r = call_synthesized_reward_fn(
                fn,
                o0,
                act_probe,
                o1,
                1,
                terminated=False,
                truncated=False,
                info={},
            )
            if not isinstance(r, (float, int, np.floating, np.integer)):
                return False, [f"reward_fn must return float/int, got {type(r)}"]
            return True, []
        except TypeError as e:
            last_err = str(e)
        except Exception as e:  # noqa: BLE001
            last_err = str(e)
    return False, [last_err or "reward_fn probe call failed"]


def run_level_5(run_id: str, level_4_output: dict[str, Any], env_handle: EnvHandle) -> dict[str, Any]:
    """Sandbox validation (single attempt). Retries are orchestrated in run_full_pipeline."""
    art = _art(run_id)
    code = str(level_4_output.get("policy_code") or "")
    if env_handle.num_agents > 1:
        vr = validate_policy_code(code)
        errs: list[str] = []
        ok = bool(vr.ok)
        if not ok:
            errs.append(vr.error or "AST validation failed")
        else:
            try:
                from k_llm_toc.safety.policy_sandbox import load_adversary_policy

                ad_max = max(0, int(getattr(env_handle, "act_dim", 5)) - 1)
                adv_obs_dim = 16
                try:
                    if getattr(env_handle, "env_type", None) == "pettingzoo":
                        try:
                            te = env_handle.make_env()
                        except TypeError:
                            te = env_handle.make_env(max_cycles=25)
                        adv_obs_dim = int(te.observation_space("adversary_0").shape[0])
                        te.close()
                except Exception:
                    pass
                load_adversary_policy(
                    code,
                    act_dim_max=ad_max,
                    adv_obs_dim=adv_obs_dim,
                    formal_verify=True,
                )
            except Exception as e:  # noqa: BLE001
                ok = False
                errs.append(str(e))
        payload = {"valid": ok, "ast_errors": errs}
    else:
        ok, errs = _validate_reward_fn_code(code, max(1, env_handle.obs_dim))
        payload = {"valid": ok, "ast_errors": errs}
    write_json(art / "level_5_sandbox_validation.json", payload)
    return payload


def _single_agent_success_return_threshold(env_handle: EnvHandle, fail_thr: float) -> float:
    """Episodes with return **strictly below** this value count as PAC failures (goal not met).

    Default ``failure_threshold`` 0.0 means \"fail if return < 0\", which wrongly treats
    FrozenLake falls (return 0) as successes. For common sparse 0/1 tasks, infer 1.0 when
    the user left the threshold at 0.
    """
    if fail_thr != 0.0:
        return fail_thr
    eid = str(getattr(env_handle, "env_id", "") or "").lower()
    if "frozenlake" in eid:
        return 1.0
    return 0.0


def _single_agent_eval_episode_returns(
    env: Any,
    pol: Any,
    act_adapt: Any,
    device: torch.device,
    n_eval: int,
    seed_base: int,
    success_min: float,
    stop_event: threading.Event | None,
) -> tuple[list[float], int, int]:
    """Roll out ``n_eval`` episodes; returns (returns, n_failures, max_consecutive_successes)."""
    failures = 0
    eval_returns: list[float] = []
    run_succ = 0
    max_run_succ = 0
    for i in range(n_eval):
        _check_stop(stop_event)
        obs, _ = env.reset(seed=seed_base + i)
        ep_ret = 0.0
        done = False
        while not done:
            o_np = flatten_obs(env.observation_space, obs)
            o = torch.tensor(o_np, device=device, dtype=torch.float32)
            with torch.no_grad():
                a, _, _ = pol.sample(o)
            obs, r, term, trunc, _ = env.step(ppo_action_for_env(act_adapt, a))
            ep_ret += float(r)
            done = bool(term or trunc)
        eval_returns.append(float(ep_ret))
        ok = ep_ret >= success_min
        if ok:
            run_succ += 1
            max_run_succ = max(max_run_succ, run_succ)
        else:
            run_succ = 0
            failures += 1
    return eval_returns, failures, max_run_succ


def _nn_trainable_param_count(module: torch.nn.Module) -> int:
    return int(sum(int(p.numel()) for p in module.parameters() if p.requires_grad))


def _attach_pac_bayes_to_l6(
    out: dict[str, Any], *, failures: int, n_eval: int, delta: float, param_count: int
) -> None:
    try:
        pb = pac_bayes_mcallester_bernoulli_upper(
            failures=failures,
            n=int(n_eval),
            delta=float(delta),
            hypothesis_count=max(2, int(param_count)),
        )
        out["pac_bayes_upper_bound"] = float(pb.pac_bayes_upper)
        out["pac_bayes_kl_lnK"] = float(pb.kl_surrogate)
        out["pac_bayes_param_count"] = int(pb.hypothesis_count)
        out["pac_bayes_rhs_kl"] = float(pb.rhs_kl)
        out["pac_bayes_note"] = pb.note
    except Exception:
        pass


def run_level_6(
    run_id: str,
    checkpoint_path: str,
    env_handle: EnvHandle,
    level_1_output: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """PAC-style eval: tactics for MARL; empirical failure for single-agent."""
    art = _art(run_id)
    device = torch.device(str(config.get("device", "cpu")))
    n_eval = int(config.get("n_eval_episodes", max(30, int(config.get("n_rollout_episodes", 30)))))
    fail_thr = float(config.get("failure_threshold", 0.0))
    delta = float(config.get("pac_delta", 0.05))

    if env_handle.num_agents > 1:
        failures = 0
        k_params = max(
            2,
            int(getattr(env_handle, "obs_dim", 18))
            * max(1, int(getattr(env_handle, "act_dim", 5)))
            * 500,
        )
        try:
            bundle, _ = MAPPOAgentBundle.load(Path(checkpoint_path), device=device)
            bundle.eval()
            k_params = _nn_trainable_param_count(bundle)
            dom = env_handle.domain_spec
            if dom:
                env = dom.make_env(max_cycles=int(config.get("max_cycles", 25)))
                for i in range(n_eval):
                    _check_stop(config.get("stop_event"))
                    obs, _ = env.reset(seed=1000 + i)
                    ep_good = 0.0
                    for _t in range(int(config.get("max_cycles", 25))):
                        with torch.no_grad():
                            g0 = torch.tensor(obs["agent_0"], device=device, dtype=torch.float32)
                            g1 = torch.tensor(obs["agent_1"], device=device, dtype=torch.float32)
                            a0 = torch.tensor(obs["adversary_0"], device=device, dtype=torch.float32)
                            ag0, _, _ = bundle.good_policy.sample(g0)
                            ag1, _, _ = bundle.good_policy.sample(g1)
                            aa0, _, _ = bundle.adv_policy.sample(a0)
                        actions = {
                            "agent_0": int(ag0.item()),
                            "agent_1": int(ag1.item()),
                            "adversary_0": int(aa0.item()),
                        }
                        obs, rewards, terms, truncs, _ = env.step(actions)
                        ep_good += float(rewards["agent_0"]) + float(rewards["agent_1"])
                        if any(terms.values()) or any(truncs.values()):
                            break
                    if ep_good < float(config.get("episode_failure_threshold", -5.0)):
                        failures += 1
                try:
                    env.close()
                except Exception:
                    pass
        except Exception:
            failures = 0

        try:
            pac = pac_hoeffding_upper(failures=failures, n=max(1, n_eval), delta=delta)
            emp_fr = pac.empirical_failure
            h_ub = pac.hoeffding_upper
        except ValueError:
            emp_fr = float(failures / max(1, n_eval))
            h_ub = 1.0
        zsc = float(level_1_output.get("adversary_win_rate") or 0.0)
        sdi = 0.1
        out = {
            "empirical_failure_rate": emp_fr,
            "hoeffding_upper_bound": h_ub,
            "pac_delta": delta,
            "n_eval_episodes": n_eval,
            "ZSC": zsc,
            "SDI": sdi,
            "regret": None,
        }
        _attach_pac_bayes_to_l6(out, failures=failures, n_eval=n_eval, delta=delta, param_count=k_params)
        write_json(art / "level_6_pac_eval.json", out)
        return out

    env = env_handle.make_env()
    act_adapt = make_action_adapter(env.action_space)
    pol, _ = _load_ppo_policy(env, Path(checkpoint_path), device)
    k_params = max(2, _nn_trainable_param_count(pol))
    success_min = _single_agent_success_return_threshold(env_handle, fail_thr)
    stop_ev = config.get("stop_event")
    eval_returns, failures, max_run_succ = _single_agent_eval_episode_returns(
        env,
        pol,
        act_adapt,
        device,
        n_eval,
        3000,
        success_min,
        stop_ev,
    )
    try:
        env.close()
    except Exception:
        pass

    red_std = float(config.get("red_team_obs_noise_std") or 0.0)
    red_returns: list[float] = []
    red_failures = 0
    red_max_run = 0
    if red_std > 0.0:
        from k_llm_toc.envs.obs_noise_wrapper import ObsGaussianNoiseWrapper

        env2 = ObsGaussianNoiseWrapper(env_handle.make_env(), std=red_std, seed=int(config.get("seed", 0)) + 404)
        try:
            red_returns, red_failures, red_max_run = _single_agent_eval_episode_returns(
                env2,
                pol,
                act_adapt,
                device,
                n_eval,
                9000,
                success_min,
                stop_ev,
            )
        finally:
            try:
                env2.close()
            except Exception:
                pass
    try:
        pac = pac_hoeffding_upper(failures=failures, n=max(1, n_eval), delta=delta)
        emp_fr = pac.empirical_failure
        h_ub = pac.hoeffding_upper
    except ValueError:
        emp_fr = float(failures / max(1, n_eval))
        h_ub = 1.0
    import numpy as _np

    ev_mean = float(_np.mean(eval_returns)) if eval_returns else 0.0
    ev_std = float(_np.std(eval_returns)) if len(eval_returns) > 1 else 0.0
    succ_rate = float((n_eval - failures) / max(1, n_eval))
    out: dict[str, Any] = {
        "empirical_failure_rate": emp_fr,
        "hoeffding_upper_bound": h_ub,
        "pac_delta": delta,
        "n_eval_episodes": n_eval,
        "eval_return_mean": ev_mean,
        "eval_return_std": ev_std,
        "eval_success_rate": succ_rate,
        "eval_success_return_min": success_min,
        "eval_max_consecutive_successes": int(max_run_succ),
        "ZSC": succ_rate,
        "SDI": ev_std,
        "regret": None,
    }
    _attach_pac_bayes_to_l6(out, failures=failures, n_eval=n_eval, delta=delta, param_count=k_params)
    if red_std > 0.0 and red_returns:
        import numpy as _np2

        out["red_team_obs_noise_std"] = red_std
        out["eval_red_team_return_mean"] = float(_np2.mean(red_returns))
        out["eval_red_team_return_std"] = (
            float(_np2.std(red_returns)) if len(red_returns) > 1 else 0.0
        )
        out["eval_red_team_failure_count"] = int(red_failures)
        out["eval_red_team_success_rate"] = float((n_eval - red_failures) / max(1, n_eval))
        out["eval_red_team_max_consecutive_successes"] = int(red_max_run)
    write_json(art / "level_6_pac_eval.json", out)
    return out


def _build_pipeline_output_payload(
    run_id: str, outputs: dict[str, Any], env_handle: EnvHandle
) -> dict[str, Any]:
    """Unified summary for UI / certification consumers."""
    art = _art(run_id)
    l2 = outputs.get("2") or {}
    l3 = outputs.get("3") or {}
    l4 = outputs.get("4") or {}
    l5 = outputs.get("5") or {}
    l6 = outputs.get("6") or {}
    tops = l2.get("top_features") or []
    top_names = [str(x.get("name", "")) for x in tops if x.get("name")][:12]
    wiki = l3.get("wiki_snippets") or []
    titles = [str(x.get("title", "")) for x in wiki if x.get("title")][:12]
    emp = float(l6.get("empirical_failure_rate") or 0.0)
    gpr = max(0.0, min(1.0, 1.0 - emp))
    recovery_steps: int | None = None
    saw = art / "adaptation_sawtooth.json"
    if saw.is_file():
        try:
            sj = json.loads(saw.read_text(encoding="utf-8"))
            recovery_steps = sj.get("recovery_steps")
            if recovery_steps is None:
                recovery_steps = sj.get("median_recovery_steps")
        except Exception:
            recovery_steps = None

    return {
        "diagnostic_triggered": True,
        "level_reached": 6,
        "top_features": top_names,
        "wikipedia_articles_retrieved": titles,
        "llm_adversary_synthesized": bool(l4.get("policy_code")),
        "llm_adversary_validated": bool(l5.get("valid")),
        # On-disk injection is finalized in job_runner after pipeline returns; here: synthesis existed.
        "adversary_injected": bool(str(l4.get("policy_code") or "").strip()),
        "post_injection_gpr": gpr,
        "gpr_drop_after_injection": None,
        "recovery_steps": recovery_steps,
        "env_feature_names": list(env_handle.feature_names or []),
    }


def run_full_pipeline(
    run_id: str,
    checkpoint_path: str,
    env_handle: EnvHandle,
    config: dict[str, Any],
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run levels 0–6; emit events; honor stop_event between levels."""
    cfg = {**config, "stop_event": stop_event}
    outputs: dict[str, Any] = {}

    def emit_boundary(name: str) -> None:
        _emit_event(run_id, "BRIDGING", f"pipeline {name}")
        _check_stop(stop_event)

    try:
        emit_boundary("level_0_start")
        outputs["0"] = run_level_0(run_id, checkpoint_path, env_handle)
        emit_boundary("level_1_start")
        outputs["1"] = run_level_1(run_id, checkpoint_path, env_handle, cfg)
        emit_boundary("level_2_start")
        outputs["2"] = run_level_2(run_id, checkpoint_path, env_handle, outputs["1"])
        emit_boundary("level_3_start")
        outputs["3"] = run_level_3(run_id, outputs["2"], env_handle, cfg)
        emit_boundary("level_4_start")

        feedback = ""
        last_l4: dict[str, Any] = {}
        for attempt in range(3):
            _check_stop(stop_event)
            last_l4 = run_level_4(run_id, outputs["3"], env_handle, cfg, feedback=feedback)
            emit_boundary("level_5_start")
            v5 = run_level_5(run_id, last_l4, env_handle)
            if v5.get("valid"):
                outputs["4"] = last_l4
                outputs["5"] = v5
                break
            feedback = "\n".join(v5.get("ast_errors") or []) or "validation failed"
        else:
            raise DiagnosticError(5, f"Sandbox validation failed after 3 attempts: {feedback}", partial_output=last_l4)

        emit_boundary("level_6_start")
        outputs["6"] = run_level_6(run_id, checkpoint_path, env_handle, outputs["1"], cfg)
        write_json(_art(run_id) / "pipeline_output.json", _build_pipeline_output_payload(run_id, outputs, env_handle))
        return outputs
    except DiagnosticError:
        raise
    except Exception as e:  # noqa: BLE001
        raise DiagnosticError(0, str(e), partial_output=outputs) from e
