from __future__ import annotations

import io
import json
import threading
import time
import uuid
from dataclasses import asdict
import warnings
import yaml
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from pathlib import Path
from typing import Any, Iterator

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse

from k_llm_toc.api.dashboard_analytics import build_training_analytics, read_level4_meta, read_level6_pac
from k_llm_toc.api.envelope import err, ok
from k_llm_toc.api.run_bundle import build_bundle_zip_bytes
from k_llm_toc.api.run_catalog import list_run_summaries
from k_llm_toc.config import load_paths
from k_llm_toc.studio.job_runner import cancel_job as cancel_platform_job
from k_llm_toc.studio.job_runner import get_job as get_platform_job
from k_llm_toc.studio.job_runner import get_job_by_run_id as get_platform_job_by_run_id
from k_llm_toc.safety.policy_sandbox import validate_env_code
from k_llm_toc.envs.env_builder import EnvBuilder
from k_llm_toc.studio.jobs import list_jobs, start_job
from k_llm_toc.studio.kllm_mapping import build_kllm_mapping
from k_llm_toc.studio.gymnasium_provider import (
    gym_make_kwargs,
    list_gymnasium_env_ids,
    preflight_gymnasium_env,
)
from k_llm_toc.studio.pettingzoo_provider import list_pettingzoo_envs, preflight_pettingzoo_env
from k_llm_toc.studio.templates_registry import infer_gymnasium_env_id, list_templates, route_prompt_to_template
from k_llm_toc.upload.handlers import (
    save_env_schema,
    store_csv_tabular_slice1,
    store_vision_dataset_zip_slice1,
)
from k_llm_toc.upload.schemas import EnvSchema, VisionTaskSpec
from k_llm_toc.utils.run_id import new_run_id

router = APIRouter()


def _json_err(status_code: int, msg: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=err(msg))


def _infer_pillar(detail: str) -> str | None:
    d = detail.lower()
    if "captum" in d:
        return "bridge"
    if "trigger" in d:
        return "trigger"
    if "script" in d or "codegen" in d:
        return "script"
    if "pac" in d or "cert" in d or "eval" in d:
        return "proof"
    return None


def _normalize_metric_rows(episodes: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    out: list[dict[str, Any]] = []
    for rec in episodes:
        row = dict(rec)
        if "return_mean" not in row and "ep_return" in row:
            row["return_mean"] = row.get("ep_return")
        if "return_std" not in row and "ep_return_std" in row:
            row["return_std"] = row.get("ep_return_std")
        if "episode" not in row:
            row["episode"] = row.get("ep", len(out))
        out.append(row)
    return out, len(out)


def _env_description_from_job(j: Any) -> str:
    spec = getattr(j, "spec", {}) or {}
    if spec.get("mode") == "wizard" and spec.get("wizard_spec"):
        ws = spec["wizard_spec"]
        if isinstance(ws, dict):
            return str(ws.get("agent_description") or "")
        return str(getattr(ws, "agent_description", "") or "")
    if spec.get("mode") == "expert" and spec.get("expert_spec"):
        es = spec["expert_spec"]
        if isinstance(es, dict):
            return f'{es.get("mode")}:{es.get("value")}'
    return str(getattr(j, "prompt", "") or "")


def _preflight_gym_id(env_id: str, *, timeout: float = 2.0) -> dict[str, Any]:
    import gymnasium as gym

    from k_llm_toc.studio.expert_env_risk_hints import hints_for_gym_id
    from k_llm_toc.studio.obs_action_adapters import obs_dim as odim

    def work() -> tuple[Any, Any, str, str]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            e = gym.make(env_id, **gym_make_kwargs(env_id))
        o = odim(e.observation_space)
        ad = getattr(e.action_space, "n", None) or int(getattr(e.action_space, "shape", [1])[0])
        oss = str(e.observation_space)
        ass = str(e.action_space)
        e.close()
        return o, ad, oss, ass

    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(work)
        try:
            o, ad, oss, ass = fut.result(timeout=timeout)
            return {
                "ok": True,
                "obs_dim": int(o) if o is not None else None,
                "act_dim": int(ad) if ad is not None else None,
                "n_agents": 1,
                "obs_space_str": oss,
                "act_space_str": ass,
                "error": None,
                "risk_hints": hints_for_gym_id(env_id),
            }
        except FuturesTimeout:
            return {
                "ok": False,
                "obs_dim": None,
                "act_dim": None,
                "n_agents": None,
                "obs_space_str": "",
                "act_space_str": "",
                "error": "timeout",
                "risk_hints": hints_for_gym_id(env_id),
            }
        except Exception as e:  # noqa: BLE001
            return {
                "ok": False,
                "obs_dim": None,
                "act_dim": None,
                "n_agents": None,
                "obs_space_str": "",
                "act_space_str": "",
                "error": str(e),
                "risk_hints": hints_for_gym_id(env_id),
            }


def _preflight_pz_id(env_id: str, *, timeout: float = 5.0) -> dict[str, Any]:
    def work() -> tuple[Any, Any, int | None, str, str]:
        import importlib

        if "." not in env_id:
            raise ValueError("invalid pz env_id")
        sp, mod = env_id.split(".", 1)
        m = importlib.import_module(f"pettingzoo.{sp}.{mod}")
        if hasattr(m, "parallel_env"):
            env = m.parallel_env()
        elif hasattr(m, "env"):
            env = m.env()
        else:
            raise RuntimeError("cannot construct env")
        agents = getattr(env, "possible_agents", None) or getattr(env, "agents", []) or []
        n_agents = len(agents) if agents else None
        # Best-effort space strings
        oss = str(getattr(env, "observation_spaces", ""))[:2000]
        ass = str(getattr(env, "action_spaces", ""))[:2000]
        try:
            env.close()
        except Exception:
            pass
        return None, None, n_agents, oss, ass

    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(work)
        try:
            _o, _a, n_agents, oss, ass = fut.result(timeout=timeout)
            return {
                "ok": True,
                "obs_dim": None,
                "act_dim": None,
                "n_agents": n_agents,
                "obs_space_str": oss,
                "act_space_str": ass,
                "error": None,
            }
        except FuturesTimeout:
            return {
                "ok": False,
                "obs_dim": None,
                "act_dim": None,
                "n_agents": None,
                "obs_space_str": "",
                "act_space_str": "",
                "error": "timeout",
            }
        except Exception as e:  # noqa: BLE001
            return {
                "ok": False,
                "obs_dim": None,
                "act_dim": None,
                "n_agents": None,
                "obs_space_str": "",
                "act_space_str": "",
                "error": str(e),
            }


@router.get("/health")
def health() -> dict[str, Any]:
    return ok(
        {
            "version": "2.0.0",
            "pillars": ["trigger", "bridge", "script", "proof"],
            "modes": ["wizard", "expert"],
        }
    )


@router.get("/", response_class=HTMLResponse)
def dashboard():
    p = Path(__file__).resolve().parents[1] / "web" / "templates" / "index.html"
    return HTMLResponse(p.read_text(encoding="utf-8"))


def _artifact_root() -> Path:
    return load_paths().artifacts_dir


@router.get("/runs")
def list_runs() -> dict[str, Any]:
    return ok(list_run_summaries())


@router.get("/runs/{run_id}/meta")
def run_meta(run_id: str) -> dict[str, Any]:
    root = _artifact_root() / run_id
    if not root.exists():
        return _json_err(404, "run not found")
    kind = "unknown"
    if run_id.startswith("train_"):
        kind = "train"
    if run_id.startswith("diag_"):
        kind = "diag"
    if run_id.startswith("holdout_"):
        kind = "holdout"
    return ok({"run_id": run_id, "kind": kind})


@router.get("/runs/{run_id}/files")
def run_files(run_id: str) -> dict[str, Any]:
    root = _artifact_root() / run_id
    if not root.exists():
        return _json_err(404, "run not found")
    files = [p.name for p in root.iterdir() if p.is_file()]
    files.sort()
    return ok(files)


@router.get("/runs/{run_id}/file")
def run_file(run_id: str, name: str):
    root = _artifact_root() / run_id
    p = (root / name).resolve()
    if root.resolve() not in p.parents:
        return _json_err(400, "invalid path")
    if not p.exists():
        return _json_err(404, "file not found")
    return FileResponse(str(p))


@router.get("/runs/{run_id}/json")
def run_json(run_id: str, name: str) -> dict[str, Any]:
    root = _artifact_root() / run_id
    p = (root / name).resolve()
    if root.resolve() not in p.parents:
        return _json_err(400, "invalid path")
    if not p.exists():
        return _json_err(404, "file not found")
    try:
        return ok(json.loads(p.read_text(encoding="utf-8")))
    except Exception as e:  # noqa: BLE001
        return _json_err(400, f"not json: {e}")


@router.get("/runs/{run_id}/train_metrics")
def train_metrics(run_id: str) -> dict[str, Any]:
    root = _artifact_root() / run_id
    p = root / "train_metrics.jsonl"
    if not p.exists():
        return ok({"metrics": [], "n_episodes": 0})
    episodes: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if rec.get("record") == "episode":
            episodes.append(rec)
    metrics, n = _normalize_metric_rows(episodes)
    return ok({"metrics": metrics, "n_episodes": n})


@router.get("/studio/templates")
def studio_templates() -> dict[str, Any]:
    return ok(
        [
            {
                "template_id": t.template_id,
                "display_name": t.display_name,
                "description": t.description,
                "keywords": t.keywords,
            }
            for t in list_templates()
        ]
    )


@router.post("/studio/route")
def studio_route(payload: dict[str, Any]) -> dict[str, Any]:
    prompt = str(payload.get("prompt", "")).strip()
    if not prompt:
        return _json_err(400, "prompt is required")
    t = route_prompt_to_template(prompt)
    mapping = build_kllm_mapping(prompt, template_id=(t.template_id if t else None))
    inferred: dict[str, Any] = {}
    if t and t.template_id == "gymnasium_env":
        inferred_env_id = infer_gymnasium_env_id(prompt)
        if inferred_env_id:
            inferred["env_id"] = inferred_env_id
    return ok(
        {
            "prompt": prompt,
            "matched": None
            if t is None
            else {
                "template_id": t.template_id,
                "display_name": t.display_name,
                "description": t.description,
            },
            "inferred": inferred or None,
            "fallback_mode": "custom_env_from_structured_uploads" if t is None else "template",
            "kllm_mapping": mapping,
        }
    )


@router.get("/studio/jobs")
def studio_jobs() -> dict[str, Any]:
    return ok([j.__dict__ for j in list_jobs()])


@router.post("/studio/start")
def studio_start(payload: dict[str, Any]) -> dict[str, Any]:
    prompt = str(payload.get("prompt", "")).strip()
    template_id = str(payload.get("template_id", "")).strip()
    if not prompt:
        return _json_err(400, "prompt is required")
    if not template_id:
        # auto-route
        t = route_prompt_to_template(prompt)
        template_id = t.template_id if t else "custom_env_from_structured_uploads"
    env_id = str(payload.get("env_id", "")).strip() or None
    if template_id == "gymnasium_env":
        # If env_id wasn't explicitly provided, infer from prompt and attach.
        env_id = env_id or infer_gymnasium_env_id(prompt)

    run_id = payload.get("run_id") or new_run_id("studio")
    job_id = payload.get("job_id") or new_run_id("job")

    paths = load_paths()
    art = paths.artifacts_dir / run_id
    art.mkdir(parents=True, exist_ok=True)
    mapping = build_kllm_mapping(prompt, template_id=template_id)
    (art / "kllm_mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")

    params: dict[str, Any] = {}
    if env_id:
        params["env_id"] = env_id
    if "total_env_steps" in payload:
        params["total_env_steps"] = int(payload["total_env_steps"])
    passthrough_keys = (
        "warm_start_checkpoint",
        "profile",
        "checkpoint_name",
        "rollout_horizon",
        "seed",
        "device",
    )
    for key in passthrough_keys:
        if key in payload and payload[key] is not None:
            params[key] = payload[key]
    job = start_job(job_id=job_id, run_id=run_id, template_id=template_id, prompt=prompt, params=params)
    return ok({"job_id": job.job_id, "run_id": job.run_id, "state": job.status})


@router.post("/studio/resume")
def studio_resume(payload: dict[str, Any]) -> dict[str, Any]:
    """Warm-start a new job for the same ``run_id`` using ``studio_job_spec.json`` and a discovered checkpoint."""
    from k_llm_toc.studio.failure_analysis import find_resume_checkpoint
    from k_llm_toc.studio.job_runner import start_platform_job

    run_id = str(payload.get("run_id") or "").strip()
    if not run_id:
        return _json_err(400, "run_id is required")

    paths = load_paths()
    art = paths.artifacts_dir / run_id
    spec_path = art / "studio_job_spec.json"
    if not spec_path.is_file():
        return _json_err(404, "no studio_job_spec.json for this run; cannot resume")

    try:
        data = json.loads(spec_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return _json_err(400, "invalid studio_job_spec.json")

    spec = dict(data.get("spec") or {})
    ckpt = find_resume_checkpoint(
        paths=paths,
        run_id=run_id,
        spec=spec,
        log_path=art / "studio_job.log",
        art=art,
    )
    if ckpt is None or not ckpt.is_file():
        return _json_err(
            409,
            "No resumable checkpoint found for this run (need a .pt under checkpoints or last_checkpoint.json).",
        )

    new_job_id = str(payload.get("job_id") or new_run_id("job"))
    prompt = str(data.get("prompt") or "resume")
    spec["warm_start_checkpoint"] = str(ckpt.resolve())
    tid = str(spec.pop("template_id", None) or data.get("template_id") or "platform_job")

    job = start_platform_job(
        template_id=tid,
        prompt=prompt,
        run_id=run_id,
        job_id=new_job_id,
        **spec,
    )
    return ok(
        {
            "job_id": job.job_id,
            "run_id": job.run_id,
            "state": job.state,
            "resume_checkpoint": str(ckpt.resolve()),
        }
    )


@router.get("/runs/{run_id}/tail")
def tail_file(run_id: str, name: str, max_bytes: int = 50000) -> dict[str, Any]:
    root = _artifact_root() / run_id
    p = (root / name).resolve()
    if root.resolve() not in p.parents:
        return _json_err(400, "invalid path")
    if not p.exists():
        return _json_err(404, "file not found")
    data = p.read_bytes()
    if len(data) > max_bytes:
        data = data[-max_bytes:]
    text = data.decode("utf-8", errors="replace")
    return ok({"run_id": run_id, "name": name, "text": text, "bytes": len(data)})


def _gym_catalog_row(env_id: str) -> dict[str, Any]:
    r = _preflight_gym_id(env_id, timeout=2.0)
    if r["ok"]:
        return {
            "env_id": env_id,
            "preflight_status": "ok",
            "obs_dim": r["obs_dim"],
            "act_dim": r["act_dim"],
            "error": None,
        }
    return {
        "env_id": env_id,
        "preflight_status": "error",
        "obs_dim": None,
        "act_dim": None,
        "error": r.get("error"),
    }


def _pz_catalog_row(env_id: str) -> dict[str, Any]:
    r = _preflight_pz_id(env_id, timeout=2.0)
    if r["ok"]:
        return {
            "env_id": env_id,
            "preflight_status": "ok",
            "obs_dim": r["obs_dim"],
            "act_dim": r["act_dim"],
            "error": None,
        }
    return {
        "env_id": env_id,
        "preflight_status": "error",
        "obs_dim": None,
        "act_dim": None,
        "error": r.get("error"),
    }


@router.get("/envs/gymnasium/list")
def gym_list() -> dict[str, Any]:
    return ok({"env_ids": list_gymnasium_env_ids()})


@router.get("/envs/gymnasium/preflight")
def gym_preflight(env_id: str) -> dict[str, Any]:
    from k_llm_toc.studio.expert_env_risk_hints import hints_for_gym_id

    p = preflight_gymnasium_env(env_id).__dict__
    p["risk_hints"] = hints_for_gym_id(env_id)
    return ok(p)


@router.get("/envs/gymnasium")
def gymnasium_catalog(
    search: str = "",
    limit: int = 50,
    offset: int = 0,
    only_ok: bool = False,
) -> dict[str, Any]:
    ids = list(list_gymnasium_env_ids())
    if search.strip():
        s = search.lower()
        ids = [i for i in ids if s in i.lower()]
    total_ids = len(ids)
    lim = max(1, min(int(limit), 200))
    start = max(0, min(int(offset), total_ids))

    if not only_ok:
        page = ids[start : start + lim]
        envs = [_gym_catalog_row(eid) for eid in page]
        return ok(
            {
                "envs": envs,
                "total": total_ids,
                "limit": lim,
                "offset": start,
                "only_ok": False,
            }
        )

    envs: list[dict[str, Any]] = []
    i = start
    while i < total_ids and len(envs) < lim:
        row = _gym_catalog_row(ids[i])
        if row["preflight_status"] == "ok":
            envs.append(row)
        i += 1
    return ok(
        {
            "envs": envs,
            "total": total_ids,
            "limit": lim,
            "offset": start,
            "only_ok": True,
            "next_scan_offset": i,
            "exhausted": i >= total_ids,
        }
    )


@router.get("/envs/pettingzoo/list")
def pz_list() -> dict[str, Any]:
    specs = list_pettingzoo_envs()
    return ok({"envs": [s.__dict__ for s in specs]})


@router.get("/envs/pettingzoo/preflight")
def pz_preflight(env_id: str) -> dict[str, Any]:
    return ok(preflight_pettingzoo_env(env_id).__dict__)


@router.get("/envs/pettingzoo")
def pettingzoo_catalog(
    search: str = "",
    limit: int = 50,
    offset: int = 0,
    only_ok: bool = False,
) -> dict[str, Any]:
    specs = list_pettingzoo_envs()
    ids = [s.env_id for s in specs]
    if search.strip():
        s = search.lower()
        ids = [i for i in ids if s in i.lower()]
    total_ids = len(ids)
    lim = max(1, min(int(limit), 200))
    start = max(0, min(int(offset), total_ids))

    if not only_ok:
        page = ids[start : start + lim]
        envs = [_pz_catalog_row(eid) for eid in page]
        return ok(
            {
                "envs": envs,
                "total": total_ids,
                "limit": lim,
                "offset": start,
                "only_ok": False,
            }
        )

    envs: list[dict[str, Any]] = []
    i = start
    while i < total_ids and len(envs) < lim:
        row = _pz_catalog_row(ids[i])
        if row["preflight_status"] == "ok":
            envs.append(row)
        i += 1
    return ok(
        {
            "envs": envs,
            "total": total_ids,
            "limit": lim,
            "offset": start,
            "only_ok": True,
            "next_scan_offset": i,
            "exhausted": i >= total_ids,
        }
    )


@router.get("/profiles")
def api_profiles() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2] / "profiles"
    out: list[dict[str, Any]] = []
    if root.exists():
        for p in sorted(root.glob("*.yaml")):
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            out.append({"name": p.stem, "path": str(p.as_posix()), "config": raw})
    return ok({"profiles": out})


@router.get("/studio/jobs/{job_id}")
def studio_job_detail(job_id: str) -> dict[str, Any]:
    try:
        j = get_platform_job(job_id)
    except KeyError:
        return _json_err(404, "unknown job_id")
    paths = load_paths()
    log_text = ""
    lp = paths.artifacts_dir / j.run_id / "studio_job.log"
    if lp.exists():
        log_text = lp.read_text(encoding="utf-8", errors="replace")[-8000:]
    lines = log_text.splitlines()[-50:] if log_text else []
    return ok({"job": j.__dict__, "log_tail": "\n".join(lines)})


@router.post("/studio/jobs/{job_id}/cancel")
def studio_job_cancel(job_id: str) -> dict[str, Any]:
    try:
        result = cancel_platform_job(job_id)
    except KeyError:
        return _json_err(404, "unknown job_id")
    return ok(result)


@router.get("/runs/{run_id}/metrics")
def run_metrics_alias(run_id: str) -> dict[str, Any]:
    return train_metrics(run_id)


@router.get("/runs/{run_id}/certification")
def run_cert_json(run_id: str) -> dict[str, Any]:
    root = _artifact_root() / run_id / "certification_report.json"
    if not root.exists():
        return _json_err(404, "Certification not yet generated for this run")
    return ok(json.loads(root.read_text(encoding="utf-8")))


@router.get("/runs/{run_id}/certification/html", response_class=HTMLResponse)
def run_cert_html(run_id: str):
    root = _artifact_root() / run_id / "certification_report.html"
    if not root.exists():
        raise HTTPException(status_code=404)
    return HTMLResponse(root.read_text(encoding="utf-8"))


@router.get("/runs/{run_id}/download/checkpoint")
def dl_ckpt(run_id: str):
    art = _artifact_root() / run_id
    if not art.is_dir():
        return _json_err(404, "run not found")
    pts = sorted(art.glob("*.pt"))
    if pts:
        return FileResponse(str(pts[0]), filename="model.pt", media_type="application/octet-stream")
    meta = art / "metadata.json"
    if meta.exists():
        try:
            m = json.loads(meta.read_text(encoding="utf-8"))
            p = Path(str(m.get("checkpoint", "")))
            if p.exists():
                return FileResponse(str(p), filename="model.pt", media_type="application/octet-stream")
        except json.JSONDecodeError:
            pass
    return _json_err(404, "checkpoint not found")


@router.get("/runs/{run_id}/download/metrics")
def dl_metrics(run_id: str):
    p = _artifact_root() / run_id / "train_metrics.jsonl"
    if not p.exists():
        return _json_err(404, "train_metrics.jsonl not found")
    return FileResponse(str(p), filename="train_metrics.jsonl")


@router.post("/upload/dataset")
async def upload_dataset(file: UploadFile = File(...), task_spec: str = Form("{}")) -> dict[str, Any]:
    body = await file.read()
    try:
        vt = VisionTaskSpec.model_validate(json.loads(task_spec) if task_spec else {})
        info = await store_vision_dataset_zip_slice1(body, vt)
    except ValueError as e:
        return _json_err(422, str(e))
    except json.JSONDecodeError as e:
        return _json_err(422, f"task_spec JSON: {e}")
    except Exception as e:  # noqa: BLE001
        return _json_err(422, str(e))
    return ok(info)


@router.post("/upload/env_schema")
async def upload_env_schema(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        schema = EnvSchema.model_validate(payload)
        info = await save_env_schema(schema)
    except Exception as e:  # noqa: BLE001
        return _json_err(422, str(e))
    return ok(info)


@router.post("/jobs/start")
def api_jobs_start(payload: dict[str, Any]) -> dict[str, Any]:
    """Start a job from a structured :class:`~k_llm_toc.models.JobSpec`."""
    from k_llm_toc.models import JobSpec
    from k_llm_toc.studio.job_runner import start_platform_job
    from k_llm_toc.utils.run_id import new_run_id

    if payload.get("prompt") and not payload.get("mode"):
        try:
            from k_llm_toc.models import ActionSpec, ObsField, WizardSpec

            prompt = str(payload["prompt"]).strip()
            ep = int(payload.get("episodes") or 30)
            total_env_steps = int(payload.get("total_env_steps") or max(5000, ep * 800))
            ws = WizardSpec(
                agent_description=prompt[:1000],
                observations=[
                    ObsField(name=f"s{i}", type="continuous", low=-10.0, high=10.0) for i in range(8)
                ],
                actions=ActionSpec(type="discrete", n=8),
                success_description="Maximize episodic return.",
                failure_description="Truncation or poor return.",
                episode_length=min(1000, max(50, ep * 10)),
                n_agents=1,
            )
            rid = payload.get("run_id") or new_run_id("job")
            jid = payload.get("job_id") or rid
            job = start_platform_job(
                template_id="platform_job",
                prompt=prompt,
                run_id=str(rid),
                job_id=str(jid),
                mode="wizard",
                wizard_spec=ws.model_dump(),
                total_env_steps=total_env_steps,
                profile=str(payload.get("profile") or "offline_train"),
            )
            preview = {"pillars": ["trigger", "bridge", "script", "proof"], "profile": payload.get("profile")}
            return ok({"job_id": job.job_id, "run_id": job.run_id, "state": job.state, "kllm_mapping_preview": preview})
        except Exception as e:  # noqa: BLE001
            return JSONResponse(status_code=422, content=err(str(e)))

    try:
        js = JobSpec.model_validate(payload)
    except Exception as e:  # noqa: BLE001
        return JSONResponse(status_code=422, content=err(str(e)))

    hp = dict(js.custom_hyperparams or {})
    kw: dict[str, Any] = {"mode": js.mode, "profile": js.profile, **hp}
    if js.human_delta is not None:
        kw["human_delta"] = float(js.human_delta)
    if js.human_epsilon is not None:
        kw["human_epsilon"] = float(js.human_epsilon)
    _exp_fp = (js.expected_synthesis_fingerprint or "").strip()
    if _exp_fp:
        kw["expected_synthesis_fingerprint"] = _exp_fp
    if js.cert_min_consecutive_eval_success is not None:
        kw["cert_min_consecutive_eval_success"] = int(js.cert_min_consecutive_eval_success)
    if js.n_eval_episodes is not None:
        kw["n_eval_episodes"] = int(js.n_eval_episodes)
    if js.failure_threshold is not None:
        kw["failure_threshold"] = float(js.failure_threshold)
    if js.red_team_obs_noise_std is not None:
        kw["red_team_obs_noise_std"] = float(js.red_team_obs_noise_std)
    if js.robustness_mappo_env_steps is not None:
        kw["robustness_mappo_env_steps"] = int(js.robustness_mappo_env_steps)
    if js.robustness_mappo_domain_id is not None:
        kw["robustness_mappo_domain_id"] = str(js.robustness_mappo_domain_id).strip()
    if js.robustness_mappo_domain_version is not None:
        kw["robustness_mappo_domain_version"] = str(js.robustness_mappo_domain_version).strip()
    if js.wizard_spec is not None:
        kw["wizard_spec"] = js.wizard_spec.model_dump()
    if js.expert_spec is not None:
        kw["expert_spec"] = js.expert_spec.model_dump()

    prompt = "K-LLM-TOC platform job"
    if js.mode == "wizard" and js.wizard_spec is not None:
        prompt = js.wizard_spec.agent_description
    elif js.mode == "expert" and js.expert_spec is not None:
        prompt = f"{js.expert_spec.mode}:{js.expert_spec.value!s}"

    rid = payload.get("run_id")
    jid = payload.get("job_id")
    job = start_platform_job(
        template_id="platform_job",
        prompt=str(prompt)[:2000],
        run_id=str(rid) if rid else None,
        job_id=str(jid) if jid else None,
        **kw,
    )
    preview = {"pillars": ["trigger", "bridge", "script", "proof"], "profile": js.profile}
    return ok({"job_id": job.job_id, "run_id": job.run_id, "state": job.state, "kllm_mapping_preview": preview})


@router.get("/jobs")
def api_jobs_list() -> dict[str, Any]:
    """Alias of studio job registry (same envelope)."""
    return studio_jobs()


@router.post("/envs/preflight")
def envs_preflight_post(payload: dict[str, Any]) -> dict[str, Any]:
    env_id = str(payload.get("env_id", "")).strip()
    mode = str(payload.get("mode", "gym_id")).strip()
    if mode == "gym_id":
        return ok(_preflight_gym_id(env_id, timeout=5.0))
    if mode == "pz_id":
        return ok(_preflight_pz_id(env_id, timeout=5.0))
    return _json_err(422, "mode must be gym_id or pz_id")


# --- Wizard ---


@router.post("/wizard/validate")
def wizard_validate(payload: dict[str, Any]) -> dict[str, Any]:
    from k_llm_toc.models import WizardSpec

    try:
        spec = WizardSpec.model_validate(payload)
    except Exception as e:  # noqa: BLE001
        return _json_err(422, str(e))
    algo = "PPO" if spec.n_agents == 1 else "MAPPO"
    return ok({"valid": True, "n_obs": len(spec.observations), "algorithm": algo})


@router.post("/wizard/preview_env")
def wizard_preview_env(payload: dict[str, Any]) -> dict[str, Any]:
    from k_llm_toc.envs.env_builder import EnvBuildError
    from k_llm_toc.models import WizardSpec

    try:
        spec = WizardSpec.model_validate(payload)
    except Exception as e:  # noqa: BLE001
        return _json_err(422, str(e))

    out: dict[str, Any] = {}
    err_holder: list[str] = []

    def run() -> None:
        try:
            be = EnvBuilder().build_from_wizard(spec)
            out["be"] = be
        except EnvBuildError as e:
            err_holder.append(str(e))
        except Exception as e:  # noqa: BLE001
            err_holder.append(str(e))

    th = threading.Thread(target=run)
    th.start()
    # Wizard codegen can take several minutes when Aikipedia is slow; 120s falsely blamed “Wikipedia”.
    th.join(timeout=360.0)
    if th.is_alive():
        return ok(
            {
                "valid": False,
                "env_source": None,
                "curated_env_id": None,
                "curated_domain": None,
                "env_notes": None,
                "install_hint": None,
                "codegen_retries": None,
                "preview_code": None,
                "errors": [
                    "Environment resolution timed out (LLM/codegen still running or server too slow). "
                    "For self-driving style prompts, install `pip install highway-env` so the app can use "
                    "the curated Highway env without calling the remote coder. Or use Expert mode with a "
                    "known Gymnasium env ID.",
                ],
                "obs_dim": None,
                "act_dim": None,
            }
        )
    if err_holder:
        return ok(
            {
                "valid": False,
                "env_source": None,
                "curated_env_id": None,
                "curated_domain": None,
                "env_notes": None,
                "install_hint": None,
                "codegen_retries": None,
                "preview_code": None,
                "errors": err_holder,
                "obs_dim": None,
                "act_dim": None,
            }
        )

    be = out.get("be")
    meta = getattr(be, "meta", None) or {}
    wes = meta.get("wizard_env_source")
    env_source = "curated" if wes == "curated" else "llm_codegen" if wes == "llm_codegen" else None

    code = str(getattr(be, "generated_code", None) or "")
    preview = "\n".join(code.splitlines()[:50]) if code.strip() else None

    obs_d = int(getattr(be, "obs_dim", 0) or 0) if be else None
    act_d = int(getattr(be, "act_dim", 0) or 0) if be else None
    retries = int(meta.get("codegen_retries", 0)) if wes == "llm_codegen" else 0

    return ok(
        {
            "valid": True,
            "env_source": env_source,
            "curated_env_id": meta.get("curated_env_id"),
            "curated_domain": meta.get("curated_domain"),
            "env_notes": meta.get("env_notes"),
            "install_hint": meta.get("install_hint"),
            "codegen_retries": retries,
            "preview_code": preview,
            "errors": [],
            "obs_dim": obs_d,
            "act_dim": act_d,
        }
    )


# --- Upload extras ---


@router.get("/upload/{upload_id}/status")
def upload_status(upload_id: str) -> dict[str, Any]:
    paths = load_paths()
    p = paths.artifacts_dir / "uploads" / upload_id / "status.json"
    feat = paths.artifacts_dir / "uploads" / upload_id / "features.npy"
    if not p.exists():
        return ok(
            {
                "status": "pending",
                "n_features_extracted": None,
                "error": None,
                "features_path": str(feat) if feat.exists() else None,
            }
        )
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        data = {"status": "pending", "error": None, "n_features_extracted": None}
    data = {**data, "features_path": str(feat) if feat.exists() else None}
    return ok(data)


@router.post("/upload/dataset_tabular")
async def upload_dataset_tabular(file: UploadFile = File(...)) -> dict[str, Any]:
    body = await file.read()
    try:
        info = await store_csv_tabular_slice1(body)
    except ValueError as e:
        return _json_err(422, str(e))
    except Exception as e:  # noqa: BLE001
        return _json_err(422, str(e))
    return ok(info)


@router.post("/upload/env_file")
async def upload_env_file(file: UploadFile = File(...)) -> dict[str, Any]:
    body = (await file.read()).decode("utf-8", errors="replace")
    upload_id = str(uuid.uuid4())
    paths = load_paths()
    root = paths.artifacts_dir / "uploads" / upload_id
    root.mkdir(parents=True, exist_ok=True)
    (root / "env.py").write_text(body, encoding="utf-8")
    vr = validate_env_code(body)
    val = {
        "valid": bool(vr.valid),
        "ast_errors": list(vr.ast_errors),
        "runtime_test_passed": bool(vr.runtime_test_passed),
        "error": vr.error,
    }
    (root / "validation.json").write_text(json.dumps(val, indent=2), encoding="utf-8")
    return ok({"upload_id": upload_id, "validation": val})


# --- Jobs (platform paths) ---


@router.get("/jobs/{job_id}")
def api_job_detail(job_id: str) -> dict[str, Any]:
    try:
        j = get_platform_job(job_id)
    except KeyError:
        return _json_err(404, "job not found")

    paths = load_paths()
    lp = paths.artifacts_dir / j.run_id / "studio_job.log"
    log_tail: list[str] = []
    if lp.exists():
        log_tail = lp.read_text(encoding="utf-8", errors="replace").splitlines()[-50:]

    km_path = paths.artifacts_dir / j.run_id / "kllm_mapping.json"
    kmap = None
    if km_path.exists():
        try:
            kmap = json.loads(km_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            kmap = None

    algo = "PPO"
    spec = j.spec or {}
    if spec.get("mode") == "wizard":
        algo = "MAPPO" if (spec.get("wizard_spec") or {}).get("n_agents", 1) > 1 else "PPO"
    elif spec.get("expert_spec"):
        es = spec.get("expert_spec") or {}
        algo = "MAPPO" if es.get("mode") == "pz_id" else "PPO"

    payload = {
        "job_id": j.job_id,
        "run_id": j.run_id,
        "state": j.state,
        "created_at": j.created_at,
        "updated_at": j.updated_at,
        "env_description": _env_description_from_job(j),
        "algorithm": algo,
        "log_tail": log_tail,
        "kllm_mapping": kmap,
        "error": j.exit_message if j.state == "FAILED" else None,
    }
    if j.state == "FAILED":
        fa_path = paths.artifacts_dir / j.run_id / "failure_analysis.json"
        if fa_path.is_file():
            try:
                failure = json.loads(fa_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                failure = None
            else:
                payload["failure_brief"] = failure.get("likely_cause")
                payload["failure_llm_ok"] = bool(failure.get("llm_ok"))
                rs = failure.get("resume_checkpoint")
                can = bool(rs and Path(str(rs)).is_file())
                payload["can_resume"] = can
                payload["resume_checkpoint"] = str(rs) if can else None
        else:
            payload["failure_brief"] = None
            payload["failure_llm_ok"] = False
            payload["can_resume"] = False
            payload["resume_checkpoint"] = None
    return ok(payload)


@router.get("/jobs/{job_id}/log")
def api_job_log(job_id: str):
    try:
        j = get_platform_job(job_id)
    except KeyError:
        return _json_err(404, "job not found")

    paths = load_paths()
    lp = paths.artifacts_dir / j.run_id / "studio_job.log"

    if j.state in ("DONE", "FAILED"):
        if lp.exists():
            return PlainTextResponse(lp.read_text(encoding="utf-8", errors="replace"))
        return PlainTextResponse("")

    def gen() -> Iterator[str]:
        pos = 0
        if lp.exists():
            pos = lp.stat().st_size
        while True:
            try:
                jj = get_platform_job(job_id)
            except KeyError:
                break
            if jj.state in ("DONE", "FAILED"):
                if lp.exists():
                    yield lp.read_text(encoding="utf-8", errors="replace")
                break
            if lp.exists():
                text = lp.read_text(encoding="utf-8", errors="replace")
                if len(text) > pos:
                    yield text[pos:]
                    pos = len(text)
            time.sleep(1.0)

    return StreamingResponse(gen(), media_type="text/plain")


@router.get("/jobs/{job_id}/events")
def api_job_events(job_id: str) -> dict[str, Any]:
    try:
        j = get_platform_job(job_id)
    except KeyError:
        return _json_err(404, "job not found")

    paths = load_paths()
    evp = paths.artifacts_dir / j.run_id / "job_events.jsonl"
    events: list[dict[str, Any]] = []
    if evp.exists():
        for line in evp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            detail = str(rec.get("detail", ""))
            events.append(
                {
                    "ts": rec.get("ts"),
                    "state": rec.get("state"),
                    "detail": detail,
                    "pillar": _infer_pillar(detail),
                }
            )
    return ok({"events": events})


@router.post("/jobs/{job_id}/cancel")
def api_job_cancel(job_id: str) -> dict[str, Any]:
    try:
        j = get_platform_job(job_id)
    except KeyError:
        return _json_err(404, "job not found")
    if j.state in ("DONE", "FAILED"):
        return ok({"cancelled": False, "reason": "job already complete"})
    result = cancel_platform_job(job_id)
    return ok(result)


# --- Runs extras ---


@router.get("/runs/{run_id}/fisher_importance")
def run_fisher_importance(run_id: str) -> dict[str, Any]:
    """Diagonal Fisher / EWC importance snapshot for good-policy weights (if present)."""
    p = _artifact_root() / run_id / "fisher_importance_good.json"
    if not p.exists():
        return _json_err(404, "fisher_importance_good.json not found (run MAPPO inject with --ewc-lambda > 0)")
    return ok(json.loads(p.read_text(encoding="utf-8")))


@router.get("/runs/{run_id}/kllm_mapping")
def run_kllm_mapping(run_id: str) -> dict[str, Any]:
    p = _artifact_root() / run_id / "kllm_mapping.json"
    if not p.exists():
        return _json_err(404, "kllm_mapping.json not found")
    return ok(json.loads(p.read_text(encoding="utf-8")))


@router.get("/runs/{run_id}/download/env_code")
def dl_env_code(run_id: str):
    p = _artifact_root() / run_id / "generated_env.py"
    if not p.exists():
        return _json_err(
            404,
            "No generated env code for this run (expert mode with pre-existing env)",
        )
    return FileResponse(str(p), filename="env.py", media_type="text/x-python")


@router.get("/runs/{run_id}/download/bundle")
def dl_bundle(run_id: str):
    raw, errmsg = build_bundle_zip_bytes(run_id)
    if raw is None:
        if errmsg == "run not found":
            return _json_err(404, errmsg)
        return _json_err(404, errmsg or "bundle unavailable")
    name = f"kllm_toc_bundle_{run_id[:8]}.zip"
    return StreamingResponse(
        io.BytesIO(raw),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


# --- Dream Platform (wizard resolve + run_id aliases) ---


def _dream_bad(msg: str, suggestions: list[str] | None = None) -> JSONResponse:
    body = {"success": False, "error": msg}
    if suggestions:
        body["suggestions"] = suggestions
    return JSONResponse(status_code=422, content=body)


def _dream_ok(payload: dict[str, Any]) -> dict[str, Any]:
    return {"success": True, **payload}


@router.post("/wizard/resolve")
def api_wizard_resolve(payload: dict[str, Any]):
    from k_llm_toc.envs.env_resolver import resolve_environment
    from k_llm_toc.utils.run_id import new_run_id

    try:
        prompt = str(payload.get("prompt", "")).strip()
        if not prompt:
            return _dream_bad("prompt is required")
        run_id = str(payload.get("run_id") or new_run_id("resolve"))
        expert = str(payload.get("expert_gym_id") or "").strip() or None
        upload = str(payload.get("uploaded_file_path") or "").strip() or None
        auto = bool(payload.get("auto_install_packages", True))
        r = resolve_environment(
            prompt,
            run_id=run_id,
            uploaded_file_path=upload or None,
            expert_gym_id=expert,
            auto_install_packages=auto,
        )
        return _dream_ok({"resolution": asdict(r), "run_id": run_id})
    except Exception as e:  # noqa: BLE001
        return _dream_bad(str(e), suggestions=["Retry with a simpler prompt", "Use Expert mode gym ID"])


@router.post("/wizard/acknowledge")
def api_wizard_acknowledge(payload: dict[str, Any]):
    try:
        run_id = str(payload.get("run_id", "")).strip()
        if not run_id:
            return _dream_bad("run_id is required")
        paths = load_paths()
        root = paths.artifacts_dir / run_id
        root.mkdir(parents=True, exist_ok=True)
        rec = {
            "acknowledged": True,
            "ts": time.time(),
            "checkbox": bool(payload.get("understood_limitations")),
        }
        (root / "user_acknowledgment.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        return _dream_ok({"run_id": run_id, "saved": str(root / "user_acknowledgment.json")})
    except Exception as e:  # noqa: BLE001
        return _dream_bad(str(e))


def _metrics_rows(run_root: Path) -> list[dict[str, Any]]:
    p = run_root / "train_metrics.jsonl"
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


@router.get("/jobs/{run_id}/status")
def api_jobs_status_by_run_id(run_id: str):
    job = get_platform_job_by_run_id(run_id)
    paths = load_paths()
    root = paths.artifacts_dir / run_id
    metrics = _metrics_rows(root)
    last_ep = 0
    last_reward = None
    for row in reversed(metrics):
        if row.get("record") == "episode":
            last_ep = int(row.get("episodes") or row.get("episode") or 0)
            last_reward = row.get("ep_return") or row.get("return_mean")
            break
        if row.get("final") is True:
            last_reward = row.get("reward")
            break
    if job is None:
        return _dream_ok(
            {
                "run_id": run_id,
                "state": "UNKNOWN",
                "episode": last_ep,
                "last_reward": last_reward,
                "note": "job record missing (server restart?) — metrics may still exist",
            }
        )
    return _dream_ok(
        {
            "run_id": job.run_id,
            "job_id": job.job_id,
            "state": job.state,
            "episode": last_ep,
            "last_reward": last_reward,
            "error": job.exit_message if job.state == "FAILED" else None,
        }
    )


@router.get("/jobs/{run_id}/metrics")
def api_jobs_metrics_by_run_id(run_id: str):
    paths = load_paths()
    rows = _metrics_rows(paths.artifacts_dir / run_id)
    return _dream_ok({"run_id": run_id, "metrics": rows})


@router.get("/jobs/{run_id}/dashboard")
def api_jobs_dashboard(run_id: str) -> dict[str, Any]:
    """Aggregate real artifacts: injection manifest, outer-loop summary, pipeline excerpt, metric counts."""
    paths = load_paths()
    root = paths.artifacts_dir / run_id
    inj_p = root / "injection_manifest.json"
    outer_p = root / "outer_loop_summary.json"
    outer_mappo_p = root / "outer_loop_mappo_summary.json"
    outer_traffic_p = root / "outer_loop_traffic_summary.json"
    pipe_p = root / "pipeline_output.json"
    ok_meta = root / "metadata.json"
    tm_p = root / "train_metrics.jsonl"
    out: dict[str, Any] = {"run_id": run_id}
    if inj_p.is_file():
        try:
            out["injection"] = json.loads(inj_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            out["injection"] = {"error": "invalid JSON"}
    else:
        out["injection"] = None
    if outer_p.is_file():
        try:
            out["outer_loop"] = json.loads(outer_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            out["outer_loop"] = {"error": "invalid JSON"}
    else:
        out["outer_loop"] = None
    if outer_mappo_p.is_file():
        try:
            out["outer_loop_mappo"] = json.loads(outer_mappo_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            out["outer_loop_mappo"] = {"error": "invalid JSON"}
    else:
        out["outer_loop_mappo"] = None
    if outer_traffic_p.is_file():
        try:
            out["outer_loop_traffic"] = json.loads(outer_traffic_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            out["outer_loop_traffic"] = {"error": "invalid JSON"}
    else:
        out["outer_loop_traffic"] = None
    if pipe_p.is_file():
        try:
            pld = json.loads(pipe_p.read_text(encoding="utf-8"))
            out["pipeline"] = {
                "adversary_injected": pld.get("adversary_injected"),
                "llm_adversary_synthesized": pld.get("llm_adversary_synthesized"),
                "level_reached": pld.get("level_reached"),
                "top_features": (pld.get("top_features") or [])[:8],
            }
        except json.JSONDecodeError:
            out["pipeline"] = None
    else:
        out["pipeline"] = None
    l3p = root / "level_3_wiki_rag_constraints.json"
    if l3p.is_file():
        try:
            l3d = json.loads(l3p.read_text(encoding="utf-8"))
            ok = l3d.get("open_knowledge")
            snip = l3d.get("wiki_snippets") or []
            if isinstance(ok, dict):
                out["bridge_open_knowledge"] = {
                    "sources_used": ok.get("sources_used"),
                    "n_snippets": len(snip) if isinstance(snip, list) else 0,
                }
        except json.JSONDecodeError:
            pass
    n_metric_lines = 0
    n_episodes = 0
    if tm_p.is_file():
        for line in tm_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            n_metric_lines += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("record") == "episode":
                n_episodes += 1
    out["train_metrics"] = {"lines": n_metric_lines, "episode_records": n_episodes}
    if ok_meta.is_file():
        try:
            out["job_metadata"] = json.loads(ok_meta.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            out["job_metadata"] = None
    else:
        out["job_metadata"] = None
    rows = _metrics_rows(root)
    out["training_analytics"] = build_training_analytics(rows)
    out["level6_pac"] = read_level6_pac(root)
    l4m = read_level4_meta(root)
    inj = out.get("injection")
    if isinstance(inj, dict) and inj.get("tactic_id"):
        if isinstance(l4m, dict):
            l4m = {**l4m, "manifest_tactic_id": inj.get("tactic_id")}
        else:
            l4m = {
                "code_type": inj.get("code_type"),
                "manifest_tactic_id": inj.get("tactic_id"),
                "llm_latency_ms": None,
                "llm_error": None,
            }
    out["level4_llm"] = l4m
    return _dream_ok(out)


@router.get("/jobs/{run_id}/pipeline")
def api_jobs_pipeline_by_run_id(run_id: str):
    paths = load_paths()
    p = paths.artifacts_dir / run_id / "pipeline_output.json"
    if not p.exists():
        return _dream_bad("pipeline_output.json not found", suggestions=["Wait for BRIDGING to finish"])
    try:
        return _dream_ok({"run_id": run_id, "pipeline": json.loads(p.read_text(encoding="utf-8"))})
    except Exception as e:  # noqa: BLE001
        return _dream_bad(str(e))


@router.get("/jobs/{run_id}/certificate")
def api_jobs_certificate_by_run_id(run_id: str):
    paths = load_paths()
    p = paths.artifacts_dir / run_id / "certification.json"
    if not p.exists():
        p2 = paths.artifacts_dir / run_id / "certification_report.json"
        if p2.exists():
            try:
                return _dream_ok({"run_id": run_id, "certificate": json.loads(p2.read_text(encoding="utf-8"))})
            except Exception as e:  # noqa: BLE001
                return _dream_bad(str(e))
        return _dream_bad("certification.json not found")
    try:
        return _dream_ok({"run_id": run_id, "certificate": json.loads(p.read_text(encoding="utf-8"))})
    except Exception as e:  # noqa: BLE001
        return _dream_bad(str(e))


@router.get("/jobs/{run_id}/download")
def api_jobs_download_by_run_id(run_id: str):
    raw, errmsg = build_bundle_zip_bytes(run_id)
    if raw is None:
        return _dream_bad(errmsg or "bundle unavailable")
    name = f"kllm_toc_bundle_{run_id[:8]}.zip"
    return StreamingResponse(
        io.BytesIO(raw),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


@router.get("/jobs/{run_id}/env_code")
def api_jobs_env_code_by_run_id(run_id: str):
    paths = load_paths()
    p = paths.artifacts_dir / run_id / "generated_env.py"
    if not p.exists():
        return _dream_bad("No generated_env.py for this run")
    return FileResponse(str(p), filename="generated_env.py", media_type="text/x-python")


@router.post("/upload/csv")
async def api_upload_csv(file: UploadFile = File(...)):
    paths = load_paths()
    uid = uuid.uuid4().hex[:12]
    root = paths.artifacts_dir / "uploads" / uid
    root.mkdir(parents=True, exist_ok=True)
    body = await file.read()
    dst = root / "data.csv"
    dst.write_bytes(body)
    try:
        from k_llm_toc.envs.custom_tabular_env import TabularCustomEnv

        env, err = TabularCustomEnv.from_upload(str(dst))
        if err or env is None:
            return _dream_bad(err or "invalid csv")
        schema = env.get_schema_summary()
        try:
            env.close()
        except Exception:
            pass
        return _dream_ok({"upload_id": uid, "path": str(dst), "schema": schema})
    except Exception as e:  # noqa: BLE001
        return _dream_bad(str(e))


@router.post("/upload/env")
async def api_upload_env_alias(file: UploadFile = File(...)):
    return await upload_env_file(file)


@router.post("/upload/vision")
async def api_upload_vision_alias(file: UploadFile = File(...)):
    body = await file.read()
    paths = load_paths()
    uid = uuid.uuid4().hex[:12]
    root = paths.artifacts_dir / "uploads" / uid
    root.mkdir(parents=True, exist_ok=True)
    ext = Path(file.filename or "blob").suffix.lower() or ".bin"
    dst = root / f"upload{ext}"
    dst.write_bytes(body)
    return _dream_ok({"upload_id": uid, "path": str(dst)})


@router.get("/envs/curated")
def api_envs_curated() -> dict[str, Any]:
    from k_llm_toc.envs.curated_library_dict import CURATED_LIBRARY

    return _dream_ok({"envs": CURATED_LIBRARY, "n": len(CURATED_LIBRARY)})


@router.get("/envs/gymnasium")
def api_envs_gymnasium_alias():
    return ok({"env_ids": list_gymnasium_env_ids()})

