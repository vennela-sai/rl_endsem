"""
LLM-based Gymnasium env generation from WizardSpec (validated sandbox, no template fallback).
"""

from __future__ import annotations

import ast
import logging
import os
import re
from typing import Optional

from k_llm_toc.models import WizardSpec
from k_llm_toc.safety.policy_sandbox import validate_env_code_full

logger = logging.getLogger(__name__)

STATE_OBS_MAPPING_INSTRUCTION = """
STATE → OBSERVATION MAPPING (follow this structure in code; no extra “mapping network” in MAPPO):
1) Latent state s: maintain every scalar the simulator actually updates each step in fixed order (e.g. numpy array self._state or clearly named fields). reset() and step() must update the same variables with causal dynamics.
2) Good-agent view f_g(s): build the observation vector as a deterministic function of s (and step count only if the task truly requires it). Do NOT resample the whole observation_space i.i.d. each step. Match observation_space dtype/shape exactly = G floats if the spec implies a length-G vector.
3) Ordering: self.feature_names[i] MUST describe obs[i]. Document engineered terms (sin/cos of angles, normalized positions, distances, one-hots) in fixed order in the class docstring.
4) If the task implies an adversary with a shorter or masked view (length A < G): still emit a single Gym vector for this class if only one observation_space exists; document in the docstring which indices are “privileged” (e.g. goal id) vs “public”, and which slice would correspond to f_a(s) (e.g. zero or omit privileged entries in that slice). If you instead emit multiple roles, you must still satisfy the single Env API requested below.
5) Rewards: map (s, action, s') to scalars per the task; not arbitrary constants.

Bottom line: pick s, implement fixed formulas from s to the observation vector every reset/step, align feature_names with indices.
"""

ANTI_TEMPLATE_INSTRUCTION = """
CRITICAL — violations cause rejection:
1. Do NOT use numpy.random or random.random for observations each step unless the domain genuinely needs stochastic resets.
   Do NOT sample observations i.i.d. from the observation_space each step unless the task is explicitly a bandit.
   Maintain internal state; observations must follow transition dynamics.
2. Reward must reflect the stated success/failure criteria — not constant, not uniform random.
3. step() must update state from the action; no-op dynamics are not acceptable.
4. Do NOT import: os, sys, subprocess, socket, requests, urllib.

CRITICAL REQUIREMENTS for the generated environment:
1. State transitions must be causally realistic — the next state follows from the current state and action using real domain logic (physics equations, queue models, economic models, etc.).
2. Rewards must be computed from domain-relevant quantities — NOT hardcoded constants unrelated to state, NOT arbitrary random rewards each step.
3. Include feature_names = [...] listing what each observation dimension means (or assign self.feature_names in __init__).
4. The environment must be self-contained — no external data files, no uncommon pip packages beyond numpy/gymnasium.
5. reset signature: def reset(self, seed=None, options=None) or Gymnasium style reset(self, *, seed=None, options=None).
6. step must return (obs, reward, terminated, truncated, info).
7. Include physics_notes in the class docstring explaining what real-world model the dynamics approximate.
"""

CODEGEN_SYSTEM_PROMPT = """You are an expert RL engineer. Write one complete gymnasium.Env subclass with real dynamics.
Implement explicit latent state, then deterministic observation = fixed function of that state (aligned feature_names).
Follow ALL CRITICAL REQUIREMENTS in the user prompt and anti-template rules.
Output ONLY Python source. No markdown fences, no explanation."""


class EnvCodegenError(Exception):
    """LLM codegen failed all retries or API unavailable."""


def build_codegen_prompt(spec: WizardSpec, domain_context: str | None = None) -> str:
    obs_lines = []
    for o in spec.observations:
        if o.type == "continuous":
            obs_lines.append(f"  - {o.name}: continuous in [{o.low}, {o.high}]")
        elif o.type == "discrete":
            obs_lines.append(f"  - {o.name}: discrete with {o.n_values} values")
        else:
            obs_lines.append(f"  - {o.name}: image (use low-D Box placeholder matching spec bounds)")
    obs_desc = "\n".join(obs_lines) or "  (none)"

    if spec.actions.type == "discrete":
        act_desc = f"Discrete({spec.actions.n})"
    else:
        act_desc = f"Box low={spec.actions.low} high={spec.actions.high} shape={spec.actions.shape}"

    domain_hint = f"\nDomain context: {domain_context}\n" if domain_context else ""

    return f"""Implement class WizardGeneratedEnv(gymnasium.Env) for this task.

TASK: {spec.agent_description}
SUCCESS: {spec.success_description}
FAILURE: {spec.failure_description}

OBSERVATIONS:
{obs_desc}

ACTION SPACE: {act_desc}
EPISODE LENGTH (max steps before truncated=True): {spec.episode_length}
N_AGENTS: {spec.n_agents}
{f"- Multi-agent: observation/action semantics MUST support at least {spec.n_agents} decision-makers when N_AGENTS>=2 (stacked obs for cooperative/competitive roles, or independent channels per agent per Gymnasium API)." if spec.n_agents >= 2 else "- Single-agent Gymnasium.Env."}
{domain_hint}
{STATE_OBS_MAPPING_INSTRUCTION}
{ANTI_TEMPLATE_INSTRUCTION}

Requirements:
- Imports: numpy, gymnasium, gymnasium.spaces only.
- Class name exactly: WizardGeneratedEnv
- __init__, reset(self, seed=None, options=None), step(self, action)
- terminated when natural task end; truncated when step count >= {spec.episode_length}
- Observation vectors must match observation_space dtype/shape.
- Set self.feature_names to a list of strings (use observation field names where possible).
- Class docstring must include physics_notes describing the real domain model you approximate."""


def extract_python_code(raw: str) -> str:
    raw = re.sub(r"```python\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"```\s*", "", raw)
    return raw.strip()


def validate_codegen_basics(code: str) -> list[str]:
    errors: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"SyntaxError: {e}"]

    class_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    if "WizardGeneratedEnv" not in class_names:
        errors.append("Class 'WizardGeneratedEnv' not found")

    for cls in ast.walk(tree):
        if isinstance(cls, ast.ClassDef) and cls.name == "WizardGeneratedEnv":
            methods = [n.name for n in cls.body if isinstance(n, ast.FunctionDef)]
            for req in ("__init__", "reset", "step"):
                if req not in methods:
                    errors.append(f"Missing method: {req}")

    banned = {"os", "sys", "subprocess", "socket", "requests", "urllib"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in banned:
                    errors.append(f"Banned import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if root in banned:
                errors.append(f"Banned import: {mod}")

    return errors


def generate_env_code(
    spec: WizardSpec,
    *,
    domain_context: str | None = None,
    max_retries: int = 3,
) -> tuple[str, int]:
    from k_llm_toc.llm.aikipedia_client import aikipedia_chat, load_aikipedia_config

    try:
        cfg = load_aikipedia_config()
    except Exception as e:  # noqa: BLE001
        raise EnvCodegenError(
            f"LLM configuration missing ({e}). Set AIKIPEDIA_USER_ID in .env, or use Expert mode with a Gym env ID."
        ) from e

    model = os.environ.get("KLLM_TOC_WIZARD_MODEL", "qwen/qwen-2.5-coder-32b-instruct")
    user = build_codegen_prompt(spec, domain_context)
    last_error: str | None = None
    last_code = ""

    for attempt in range(max_retries):
        if last_error and attempt > 0:
            user = (
                build_codegen_prompt(spec, domain_context)
                + f"\n\nPrevious attempt failed:\n{last_error}\nRewrite the full class.\n{ANTI_TEMPLATE_INSTRUCTION}"
            )
        try:
            raw = aikipedia_chat(
                cfg=cfg,
                system=CODEGEN_SYSTEM_PROMPT,
                user=user,
                model=model,
                temperature=0.12,
                max_message_chars=18_000,
                retries=2,
            )
        except Exception as e:  # noqa: BLE001
            last_error = f"{type(e).__name__}: {e}"
            logger.warning("Codegen LLM call failed: %s", last_error)
            # Avoid stacking identical remote timeouts into multi-minute waits during preview/training.
            name = type(e).__name__
            if name in ("ReadTimeout", "ConnectTimeout") or "ReadTimeout" in str(e):
                break
            continue

        try:
            code = extract_python_code(raw)
        except Exception as e:  # noqa: BLE001
            last_error = str(e)
            continue

        last_code = code
        basics = validate_codegen_basics(code)
        if basics:
            last_error = "\n".join(basics)
            logger.warning("Codegen AST basics failed: %s", last_error)
            continue

        vr = validate_env_code_full(code, run_validate_dynamics=False)
        if vr.valid and vr.runtime_test_passed:
            logger.info("Codegen succeeded on attempt %s", attempt + 1)
            return code, attempt

        last_error = vr.error or "; ".join(vr.ast_errors)
        logger.warning("Codegen sandbox failed: %s", last_error)

    raise EnvCodegenError(
        f"LLM failed to generate a valid env after {max_retries} attempts. Last error: {last_error or 'unknown'}"
    )


def generate_env_code_from_plain_prompt(
    agent_description: str,
    *,
    domain_context: str | None = None,
    max_retries: int = 3,
) -> tuple[str, int]:
    """Build a minimal WizardSpec from free text and call :func:`generate_env_code`."""
    from k_llm_toc.models import ActionSpec, ObsField, WizardSpec

    spec = WizardSpec(
        agent_description=agent_description[:1000],
        observations=[
            ObsField(name=f"obs_{i}", type="continuous", low=-100.0, high=100.0) for i in range(8)
        ],
        actions=ActionSpec(type="discrete", n=8),
        success_description="Maximize cumulative reward defined by the environment dynamics.",
        failure_description="Episode ends when truncated or task-specific failure occurs.",
        episode_length=256,
        n_agents=2,
    )
    return generate_env_code(spec, domain_context=domain_context, max_retries=max_retries)


def validate_generated_env(code: str) -> tuple[bool, str]:
    vr = validate_env_code_full(code, run_validate_dynamics=False)
    if vr.valid and vr.runtime_test_passed:
        return True, ""
    return False, (vr.error or "; ".join(vr.ast_errors)) or "validation failed"
