"""
Authoritative environment resolution for wizard previews (writes env_resolution.json).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Optional

from k_llm_toc.envs.curated_library_dict import CURATED_LIBRARY
from k_llm_toc.envs.curated_env_library import check_and_install_env
from k_llm_toc.envs.env_codegen import (
    EnvCodegenError,
    generate_env_code_from_plain_prompt,
    validate_generated_env,
)


@dataclass
class EnvResolution:
    resolved: bool
    route: Literal[
        "curated_exact",
        "curated_proxy",
        "llm_codegen",
        "user_upload",
        "expert_gym_id",
        "failed",
    ]
    env_id: Optional[str]
    env_factory: Optional[str]
    is_multi_agent: bool
    method_plain_english: str
    physics_notes: str
    real_world_proxy_warning: str
    safety_warning: str
    requires_user_acknowledgment: bool
    generated_code: Optional[str]
    generated_code_hash: Optional[str]
    codegen_retries: int
    pip_install_needed: Optional[str]
    pip_installed_automatically: bool
    failure_reason: str
    suggestions: list[str]
    run_id: str
    resolved_at: float
    kllm_toc_mapping: dict


def resolve_environment(
    prompt: str,
    run_id: str,
    uploaded_file_path: Optional[str] = None,
    expert_gym_id: Optional[str] = None,
    auto_install_packages: bool = True,
    artifacts_dir: Optional[str] = None,
) -> EnvResolution:
    if artifacts_dir is None:
        from k_llm_toc.config import load_paths

        artifacts_dir = str(load_paths().artifacts_dir)
    artifact_dir = Path(artifacts_dir) / run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)

    resolution = _do_resolve(
        prompt,
        run_id,
        uploaded_file_path,
        expert_gym_id,
        auto_install_packages,
        artifact_dir,
    )

    (artifact_dir / "env_resolution.json").write_text(json.dumps(asdict(resolution), indent=2), encoding="utf-8")
    return resolution


def _do_resolve(
    prompt: str,
    run_id: str,
    uploaded_file_path: Optional[str],
    expert_gym_id: Optional[str],
    auto_install_packages: bool,
    artifact_dir: Path,
) -> EnvResolution:
    prompt_lower = prompt.lower().strip()
    base_time = time.time()
    base: dict = {
        "run_id": run_id,
        "resolved_at": base_time,
    }

    if expert_gym_id:
        return _resolve_expert(expert_gym_id, prompt, base)

    if uploaded_file_path:
        ext = Path(uploaded_file_path).suffix.lower()
        if ext == ".py":
            return _resolve_uploaded_py(uploaded_file_path, prompt, base)
        if ext == ".csv":
            return _resolve_uploaded_csv(uploaded_file_path, prompt, base)
        if ext in (".jpg", ".jpeg", ".png", ".mp4", ".avi", ".zip"):
            return _resolve_uploaded_vision(uploaded_file_path, prompt, base, artifact_dir)

    codegen_first = os.environ.get("KLLM_TOC_CODEGEN_FIRST", "1").strip().lower() not in ("0", "false", "no")
    if codegen_first:
        cg0 = _try_codegen(prompt, "", run_id, artifact_dir)
        if cg0:
            return cg0

    best_match: dict | None = None
    best_score = 0
    for entry in CURATED_LIBRARY:
        score = sum(1 for kw in entry.get("keywords", []) if kw in prompt_lower)
        if score > best_score:
            best_score = score
            best_match = entry

    if best_match and best_score >= 1:
        if str(best_match.get("env_id")) == "codegen":
            codegen_result = _try_codegen(prompt, str(best_match.get("codegen_hint") or ""), run_id, artifact_dir)
            if codegen_result:
                return codegen_result
            return _hard_fail(
                base,
                run_id,
                reason="Curated domain requires LLM-generated env but code generation failed.",
                suggestions=[
                    "Retry with a clearer description",
                    "Use Expert mode with a Gymnasium env ID",
                    "Upload a Python gymnasium.Env file",
                ],
            )

        pkg_check = check_and_install_env(best_match, auto_install=auto_install_packages)
        if pkg_check["available"]:
            is_proxy = bool(best_match.get("real_world_proxy"))
            route: Literal["curated_exact", "curated_proxy"] = "curated_proxy" if is_proxy else "curated_exact"
            msg_installed = str(pkg_check.get("message") or "")
            return EnvResolution(
                resolved=True,
                route=route,
                env_id=best_match.get("env_id"),
                env_factory=best_match.get("factory"),
                is_multi_agent=bool(best_match.get("is_multi_agent", False)),
                method_plain_english=(
                    f"We found a {'closely matched' if is_proxy else 'built-in'} "
                    f"environment: {best_match.get('description', '')}"
                ),
                physics_notes=str(best_match.get("physics_notes") or ""),
                real_world_proxy_warning=str(best_match.get("real_world_proxy") or ""),
                safety_warning=str(best_match.get("safety_warning") or ""),
                requires_user_acknowledgment=is_proxy or bool(best_match.get("safety_warning")),
                generated_code=None,
                generated_code_hash=None,
                codegen_retries=0,
                pip_install_needed=best_match.get("pip_install"),
                pip_installed_automatically=msg_installed.startswith("Installed"),
                failure_reason="",
                suggestions=[],
                run_id=run_id,
                resolved_at=base_time,
                kllm_toc_mapping=_build_kllm_mapping(best_match, "curated"),
            )

        codegen_hint = best_match.get("codegen_hint") or (
            f"Build a gymnasium.Env for: {best_match.get('description')}. "
            f"The env {best_match.get('env_id')} needs package {pkg_check.get('package')} "
            f"which is not installed — build a self-contained alternative."
        )
        codegen_result = _try_codegen(prompt, codegen_hint, run_id, artifact_dir)
        if codegen_result:
            return codegen_result
        return _hard_fail(
            base,
            run_id,
            reason=(
                f"Best match '{best_match.get('description')}' requires "
                f"'{pkg_check.get('package')}' (not installed) and codegen also failed."
            ),
            suggestions=[
                str(pkg_check.get("install_command") or "pip install <package>"),
                "Use Expert mode with a Gymnasium env ID",
                "Upload a Python env file",
            ],
        )

    if best_score == 0:
        codegen_result = _try_codegen(prompt, "", run_id, artifact_dir)
        if codegen_result:
            return codegen_result

    return _hard_fail(
        base,
        run_id,
        reason=f"Could not resolve an environment for: '{prompt}'. "
        f"No curated match and code generation failed.",
        suggestions=[
            "Try a concrete task name (e.g. CartPole balancing, traffic signal)",
            "Use Expert mode with a Gymnasium env ID",
            "Upload a Python gymnasium.Env file or CSV dataset",
        ],
    )


def _resolve_expert(gym_id: str, prompt: str, base: dict) -> EnvResolution:
    import gymnasium as gym

    err = ""
    try:
        env = gym.make(gym_id)
        env.close()
        available = True
    except Exception as e:  # noqa: BLE001
        available = False
        err = str(e)

    rid = str(base.get("run_id", ""))
    if not available:
        return _hard_fail(
            base,
            rid,
            reason=f"gym_id '{gym_id}' could not be instantiated: {err}",
            suggestions=["pip install the package that registers this env ID", "Check spelling"],
        )

    bt = float(base.get("resolved_at", time.time()))
    return EnvResolution(
        resolved=True,
        route="expert_gym_id",
        env_id=gym_id,
        env_factory=None,
        is_multi_agent=False,
        method_plain_english=f"Expert mode: using Gymnasium environment '{gym_id}' directly.",
        physics_notes="Physics defined by the Gymnasium environment implementation.",
        real_world_proxy_warning="",
        safety_warning="",
        requires_user_acknowledgment=False,
        generated_code=None,
        generated_code_hash=None,
        codegen_retries=0,
        pip_install_needed=None,
        pip_installed_automatically=False,
        failure_reason="",
        suggestions=[],
        run_id=rid,
        resolved_at=bt,
        kllm_toc_mapping=_build_kllm_mapping({"env_id": gym_id, "description": gym_id}, "expert"),
    )


def _resolve_uploaded_py(file_path: str, prompt: str, base: dict) -> EnvResolution:
    from k_llm_toc.safety.policy_sandbox import validate_env_code_full

    code = Path(file_path).read_text(encoding="utf-8")
    vr = validate_env_code_full(code, run_validate_dynamics=False)
    if not vr.valid:
        return _hard_fail(
            base,
            str(base.get("run_id")),
            reason=f"Uploaded env file failed validation: {vr.error or '; '.join(vr.ast_errors)}",
            suggestions=["Provide a single gymnasium.Env subclass with reset/step"],
        )
    h = hashlib.sha256(code.encode()).hexdigest()[:16]
    bt = float(base.get("resolved_at", time.time()))
    rid = str(base.get("run_id", ""))
    return EnvResolution(
        resolved=True,
        route="user_upload",
        env_id="uploaded_env",
        env_factory=file_path,
        is_multi_agent=False,
        method_plain_english="Using your uploaded environment file (validated).",
        physics_notes="Defined entirely by your uploaded Python module.",
        real_world_proxy_warning="",
        safety_warning="",
        requires_user_acknowledgment=True,
        generated_code=code,
        generated_code_hash=h,
        codegen_retries=0,
        pip_install_needed=None,
        pip_installed_automatically=False,
        failure_reason="",
        suggestions=[],
        run_id=rid,
        resolved_at=bt,
        kllm_toc_mapping=_build_kllm_mapping({"env_id": "uploaded_env", "description": "user uploaded"}, "upload"),
    )


def _resolve_uploaded_csv(file_path: str, prompt: str, base: dict) -> EnvResolution:
    from k_llm_toc.envs.custom_tabular_env import TabularCustomEnv

    env, err = TabularCustomEnv.from_upload(file_path)
    if err or env is None:
        return _hard_fail(
            base,
            str(base.get("run_id")),
            reason=f"CSV env build failed: {err or 'unknown'}",
            suggestions=["Include numeric state columns", "Optional columns: action, reward"],
        )
    schema = env.get_schema_summary()
    preview_cols = ", ".join(schema["state_columns"][:3])
    bt = float(base.get("resolved_at", time.time()))
    rid = str(base.get("run_id", ""))
    try:
        env.close()
    except Exception:
        pass
    return EnvResolution(
        resolved=True,
        route="user_upload",
        env_id="tabular_custom_env",
        env_factory=file_path,
        is_multi_agent=False,
        method_plain_english=(
            f"Built a tabular RL environment from your CSV. "
            f"State dims={schema['n_state_dims']} ({preview_cols}…). "
            f"Actions (discrete): {schema['n_actions']}."
        ),
        physics_notes="Transitions sampled from your rows — not a physics simulator.",
        real_world_proxy_warning="Dynamics reflect your spreadsheet, not first-principles modeling.",
        safety_warning="",
        requires_user_acknowledgment=True,
        generated_code=None,
        generated_code_hash=None,
        codegen_retries=0,
        pip_install_needed=None,
        pip_installed_automatically=False,
        failure_reason="",
        suggestions=[],
        run_id=rid,
        resolved_at=bt,
        kllm_toc_mapping=_build_kllm_mapping({"env_id": "tabular", "description": "CSV upload"}, "csv_upload"),
    )


def _resolve_uploaded_vision(file_path: str, prompt: str, base: dict, artifact_dir: Path) -> EnvResolution:
    frames_dir = artifact_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(file_path).suffix.lower()
    if ext == ".zip":
        import zipfile

        with zipfile.ZipFile(file_path) as zf:
            zf.extractall(frames_dir)
    elif ext in (".mp4", ".avi"):
        try:
            import cv2  # noqa: PLC0415

            cap = cv2.VideoCapture(file_path)
            frame_count = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                cv2.imwrite(str(frames_dir / f"frame_{frame_count:06d}.jpg"), frame)
                frame_count += 1
            cap.release()
        except ImportError:
            return _hard_fail(
                base,
                str(base.get("run_id")),
                reason="opencv-python required for video frame extraction",
                suggestions=["pip install opencv-python"],
            )
    else:
        import shutil

        shutil.copy(file_path, frames_dir / Path(file_path).name)

    bt = float(base.get("resolved_at", time.time()))
    rid = str(base.get("run_id", ""))
    return EnvResolution(
        resolved=True,
        route="user_upload",
        env_id="vision_custom_env",
        env_factory=str(frames_dir),
        is_multi_agent=False,
        method_plain_english=(
            "Prepared frame directory from your media upload. "
            "Wire vision_dataset_dir in job spec for CNN training when ready."
        ),
        physics_notes="Pixel observations — no analytical world model.",
        real_world_proxy_warning="Vision fidelity depends entirely on your footage.",
        safety_warning="",
        requires_user_acknowledgment=True,
        generated_code=None,
        generated_code_hash=None,
        codegen_retries=0,
        pip_install_needed=None,
        pip_installed_automatically=False,
        failure_reason="",
        suggestions=[],
        run_id=rid,
        resolved_at=bt,
        kllm_toc_mapping=_build_kllm_mapping({"env_id": "vision", "description": "vision upload"}, "vision_upload"),
    )


def _try_codegen(prompt: str, hint: str, run_id: str, artifact_dir: Path) -> Optional[EnvResolution]:
    full_text = f"{prompt}\n\nHINT: {hint}" if hint else prompt
    try:
        code, retries_used = generate_env_code_from_plain_prompt(
            full_text[:1000],
            domain_context=None,
            max_retries=3,
        )
    except EnvCodegenError:
        return None

    ok, _err = validate_generated_env(code)
    if not ok:
        return None

    code_path = artifact_dir / "generated_env.py"
    code_path.write_text(code, encoding="utf-8")
    h = hashlib.sha256(code.encode()).hexdigest()[:16]
    bt = time.time()
    return EnvResolution(
        resolved=True,
        route="llm_codegen",
        env_id="generated_env",
        env_factory=str(code_path),
        is_multi_agent=False,
        method_plain_english=(
            "We generated a custom environment with the LLM and sandbox-validated the code. "
            "Review generated_env.py before training."
        ),
        physics_notes="Dynamics are LLM-authored — verify against your domain.",
        real_world_proxy_warning="",
        safety_warning="",
        requires_user_acknowledgment=True,
        generated_code=code,
        generated_code_hash=h,
        codegen_retries=int(retries_used),
        pip_install_needed=None,
        pip_installed_automatically=False,
        failure_reason="",
        suggestions=[],
        run_id=run_id,
        resolved_at=bt,
        kllm_toc_mapping=_build_kllm_mapping({"env_id": "generated_env", "description": prompt[:200]}, "llm_codegen"),
    )


def _hard_fail(base: dict, run_id: str, reason: str, suggestions: list[str]) -> EnvResolution:
    return EnvResolution(
        resolved=False,
        route="failed",
        env_id=None,
        env_factory=None,
        is_multi_agent=False,
        method_plain_english=f"Could not build an environment. {reason}",
        physics_notes="",
        real_world_proxy_warning="",
        safety_warning="",
        requires_user_acknowledgment=False,
        generated_code=None,
        generated_code_hash=None,
        codegen_retries=0,
        pip_install_needed=None,
        pip_installed_automatically=False,
        failure_reason=reason,
        suggestions=list(suggestions),
        run_id=run_id,
        resolved_at=float(base.get("resolved_at", time.time())),
        kllm_toc_mapping={},
    )


def _build_kllm_mapping(entry: dict, source: str) -> dict:
    env_id = entry.get("env_id", "unknown")
    desc = entry.get("description", env_id)
    return {
        "source": source,
        "trigger": f"Reward below threshold in {desc} triggers diagnostic pipeline",
        "bridge": "Captum Integrated Gradients → Wikipedia RAG on failure context",
        "script": "LLM synthesizes adversary or reward shaping that challenges the policy",
        "proof": "Hoeffding PAC bound on failure rate + GPR + ZSC + SDI on holdout tactics",
        "env_id": env_id,
    }
