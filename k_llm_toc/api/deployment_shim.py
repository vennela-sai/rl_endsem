"""Fail-safe deployment contract + ``agent_runtime.py`` generator for model bundles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_deployment_contract(run_root: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    mp = run_root / "metadata.json"
    if mp.is_file():
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    cert: dict[str, Any] = {}
    cp = run_root / "certification_report.json"
    if cp.is_file():
        try:
            cert = json.loads(cp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    act_n = int(meta.get("act_dim") or meta.get("discrete_action_n") or 2)
    forbidden = list(meta.get("forbidden_actions") or [])
    return {
        "schema_version": "kllm_deployment_contract_v1",
        "discrete_action_n": max(act_n, 1),
        "forbidden_actions": forbidden,
        "force_exit_code": 1,
        "run_id": str(meta.get("run_id") or run_root.name),
        "verdict": cert.get("verdict"),
        "hoeffding_upper_bound": cert.get("hoeffding_upper_bound"),
    }


def render_agent_runtime() -> str:
    return '''"""
K-LLM-TOC fail-safe deployment shim.

Loads ``deployment_contract.json`` next to this file. Any discrete action outside
``[0, discrete_action_n)`` or listed in ``forbidden_actions`` terminates the
process via ``os._exit`` (fail-closed).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

_CONTRACT_PATH = Path(__file__).resolve().parent / "deployment_contract.json"


def _load_contract() -> dict:
    raw = _CONTRACT_PATH.read_text(encoding="utf-8")
    return json.loads(raw)


_CONTRACT = _load_contract()


def assert_safe_discrete_action(action: int) -> int:
    n = int(_CONTRACT.get("discrete_action_n", 0))
    forbidden = {int(x) for x in _CONTRACT.get("forbidden_actions", [])}
    code = int(_CONTRACT.get("force_exit_code", 1))
    a = int(action)
    if n <= 0 or a < 0 or a >= n or a in forbidden:
        os._exit(code)
    return a


def guard_policy_act(policy_fn, obs):
    """Wrap a policy callable that returns a raw discrete action index."""
    a = policy_fn(obs)
    return assert_safe_discrete_action(a)
'''


def ensure_deployment_shims(run_root: Path) -> tuple[Path, Path]:
    """Write ``deployment_contract.json`` and ``agent_runtime.py`` under the run directory."""
    contract = build_deployment_contract(run_root)
    cpath = run_root / "deployment_contract.json"
    rpath = run_root / "agent_runtime.py"
    cpath.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    rpath.write_text(render_agent_runtime(), encoding="utf-8")
    return rpath, cpath
