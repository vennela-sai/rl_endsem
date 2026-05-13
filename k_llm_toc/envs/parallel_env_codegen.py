"""
LLM codegen for PettingZoo ParallelEnv with the MAPPO contract:
  agent_0, agent_1: Box(18,), adversary_0: Box(16,), Discrete(5) actions each.
"""

from __future__ import annotations

import ast
import logging
import os
import re
from typing import Optional

from k_llm_toc.envs.env_codegen import (
    EnvCodegenError,
    STATE_OBS_MAPPING_INSTRUCTION,
    extract_python_code,
)
from k_llm_toc.envs.mpe_obs18_16_wrapper import ADV_FEATURE_NAMES_16, GOOD_FEATURE_NAMES_18
from k_llm_toc.models import WizardSpec
from k_llm_toc.safety.policy_sandbox import (
    PARALLEL_ACT_N,
    PARALLEL_ADV_OBS_DIM,
    PARALLEL_GOOD_OBS_DIM,
    validate_parallel_env_code_full,
)

logger = logging.getLogger(__name__)

PARALLEL_ANTI_TEMPLATE = """
CRITICAL — violations cause rejection:
1. Do NOT sample observations i.i.d. from observation_space each step. Observations = deterministic functions of latent state.
2. Reward dict entries must reflect the stated success/failure criteria — not all zeros, not uniform random each step.
3. step(actions) must update latent state from all agents' actions; no-op dynamics are not acceptable.
4. Do NOT import: os, sys, subprocess, socket, requests, urllib.
5. Use PettingZoo ParallelEnv dict API for reset/step (not gymnasium.Env scalar reward return shape).
"""

PARALLEL_API_INSTRUCTION = f"""
PETTINGZOO PARALLEL API (strict — violations cause rejection):
- Class name exactly: WizardGeneratedParallelEnv
- Base class: pettingzoo.utils.env.ParallelEnv (import: from pettingzoo.utils.env import ParallelEnv)
- possible_agents must be exactly ["agent_0", "agent_1", "adversary_0"] (same order recommended).
- On reset(seed=None, options=None): set self.agents = list(self.possible_agents); return (obs_dict, infos_dict)
  where obs_dict and infos_dict contain every agent in self.agents; each obs is np.float32 vector.
- observation_space(agent): agent_0 and agent_1 -> gymnasium.spaces.Box(-inf, inf, shape=({PARALLEL_GOOD_OBS_DIM},), float32);
  adversary_0 -> Box shape=({PARALLEL_ADV_OBS_DIM},), float32.
- action_space(agent): gymnasium.spaces.Discrete({PARALLEL_ACT_N}) for all three agents.
- step(actions: dict): actions maps each active agent -> int in 0..{PARALLEL_ACT_N - 1}.
  Return (obs, rewards, terminations, truncations, infos) — each a dict keyed by agents present in self.agents.
- Truncation: set truncated=True for all agents when step count for the episode reaches max_cycles (constructor arg).
- Include def validate_dynamics(self): a short smoke test (reset + a few steps) raising on broken shapes.
- Include @property def feature_names(self) -> list[str]: return the {PARALLEL_GOOD_OBS_DIM} good-agent names (same semantics as project baseline); use this list:
{GOOD_FEATURE_NAMES_18!r}
- Adversary view should omit privileged goal-identity channels present in the good agents' last dimensions; align names with:
{ADV_FEATURE_NAMES_16!r}
- Imports allowed: numpy, gymnasium / gymnasium.spaces, pettingzoo.utils.env — no os/sys/subprocess/socket/requests/urllib.
- Optional: def render(self): return None  and def close(self): pass if you have nothing to clean up.
"""

PARALLEL_SYSTEM_PROMPT = """You are an expert multi-agent RL engineer. Output ONE complete Python module defining
WizardGeneratedParallelEnv(pettingzoo.utils.env.ParallelEnv) with real dynamics and the exact observation/action
contract in the user prompt. Implement explicit latent state, then deterministic obs = f_agent(state).
Output ONLY Python source. No markdown fences, no explanation."""


def build_parallel_codegen_prompt(spec: WizardSpec, domain_context: str | None = None) -> str:
    obs_lines = []
    for o in spec.observations:
        if o.type == "continuous":
            obs_lines.append(f"  - {o.name}: continuous in [{o.low}, {o.high}]")
        elif o.type == "discrete":
            obs_lines.append(f"  - {o.name}: discrete with {o.n_values} values")
        else:
            obs_lines.append(f"  - {o.name}: image (low-D Box if needed)")
    obs_desc = "\n".join(obs_lines) or "  (none)"
    domain_hint = f"\nDomain context: {domain_context}\n" if domain_context else ""

    return f"""Implement WizardGeneratedParallelEnv for cooperative good agents vs one adversary.

TASK: {spec.agent_description}
SUCCESS: {spec.success_description}
FAILURE: {spec.failure_description}

WIZARD OBS HINTS (use to name latent state / features where relevant; final vectors MUST still be lengths
{PARALLEL_GOOD_OBS_DIM} for agent_0/agent_1 and {PARALLEL_ADV_OBS_DIM} for adversary_0):
{obs_desc}

EPISODE / horizon: max_cycles constructor argument (default {spec.episode_length}) — episode truncates when internal
step counter reaches max_cycles. N_AGENTS (wizard): {spec.n_agents} (semantic only; the env always has 3 controllers).
{domain_hint}
{STATE_OBS_MAPPING_INSTRUCTION}
{PARALLEL_API_INSTRUCTION}

Dynamics and rewards:
- Maintain a latent state vector updated in step() from all three actions (physics, game rules, or domain logic).
- Rewards: dict with float values for each agent; not constant zeros; reflect success/failure descriptions.
- Do NOT sample observations i.i.d. from observation_space each step.

{PARALLEL_ANTI_TEMPLATE}
"""


def validate_parallel_codegen_basics(code: str) -> list[str]:
    errors: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"SyntaxError: {e}"]

    if "WizardGeneratedParallelEnv" not in [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        errors.append("Class 'WizardGeneratedParallelEnv' not found")

    for cls in ast.walk(tree):
        if isinstance(cls, ast.ClassDef) and cls.name == "WizardGeneratedParallelEnv":
            methods = [n.name for n in cls.body if isinstance(n, ast.FunctionDef)]
            for req in ("__init__", "reset", "step", "observation_space", "action_space", "validate_dynamics"):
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


def generate_parallel_env_code(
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
    user = build_parallel_codegen_prompt(spec, domain_context)
    last_error: str | None = None
    last_code = ""

    for attempt in range(max_retries):
        if last_error and attempt > 0:
            user = (
                build_parallel_codegen_prompt(spec, domain_context)
                + f"\n\nPrevious attempt failed:\n{last_error}\nRewrite the full class.\n{PARALLEL_API_INSTRUCTION}"
            )
        try:
            raw = aikipedia_chat(
                cfg=cfg,
                system=PARALLEL_SYSTEM_PROMPT,
                user=user,
                model=model,
                temperature=0.12,
                max_message_chars=22_000,
                retries=2,
            )
        except Exception as e:  # noqa: BLE001
            last_error = f"{type(e).__name__}: {e}"
            logger.warning("Parallel codegen LLM call failed: %s", last_error)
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
        basics = validate_parallel_codegen_basics(code)
        if basics:
            last_error = "\n".join(basics)
            logger.warning("Parallel codegen AST basics failed: %s", last_error)
            continue

        vr = validate_parallel_env_code_full(code, run_validate_dynamics=False)
        if vr.valid and vr.runtime_test_passed:
            logger.info("Parallel codegen succeeded on attempt %s", attempt + 1)
            return code, attempt

        last_error = vr.error or "; ".join(vr.ast_errors)
        logger.warning("Parallel codegen sandbox failed: %s", last_error)

    raise EnvCodegenError(
        f"LLM failed to generate a valid ParallelEnv after {max_retries} attempts. "
        f"Last error: {last_error or 'unknown'}"
    )


def validate_generated_parallel_env(code: str) -> tuple[bool, str]:
    vr = validate_parallel_env_code_full(code, run_validate_dynamics=False)
    if vr.valid and vr.runtime_test_passed:
        return True, ""
    return False, (vr.error or "; ".join(vr.ast_errors)) or "validation failed"
