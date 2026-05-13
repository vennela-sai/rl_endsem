from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Any

import pettingzoo


@dataclass(frozen=True)
class PZEnvSpec:
    env_id: str
    module: str
    kind: str  # parallel|aec|unknown


@dataclass(frozen=True)
class PZPreflight:
    env_id: str
    module: str | None
    can_import: bool
    can_make: bool
    error: str | None = None


def list_pettingzoo_envs(max_per_pkg: int = 200) -> list[PZEnvSpec]:
    """
    Best-effort listing of PettingZoo env modules installed.
    PettingZoo doesn't have a single global registry like Gymnasium, so we enumerate
    top-level subpackages and look for *_vN modules.
    """
    specs: list[PZEnvSpec] = []
    subpkgs = [m.name for m in pkgutil.iter_modules(pettingzoo.__path__)]
    for sp in subpkgs:
        if sp in {"utils", "test"}:
            continue
        try:
            pkg = importlib.import_module(f"pettingzoo.{sp}")
        except Exception:
            continue
        if not hasattr(pkg, "__path__"):
            continue
        count = 0
        for m in pkgutil.iter_modules(pkg.__path__):
            name = m.name
            if not (name.endswith("_v0") or name.endswith("_v1") or name.endswith("_v2") or name.endswith("_v3") or name.endswith("_v4") or name.endswith("_v5")):
                continue
            env_id = f"{sp}.{name}"
            module = f"pettingzoo.{sp}.{name}"
            specs.append(PZEnvSpec(env_id=env_id, module=module, kind="unknown"))
            count += 1
            if count >= max_per_pkg:
                break
    specs.sort(key=lambda s: s.env_id)
    return specs


def preflight_pettingzoo_env(env_id: str) -> PZPreflight:
    """
    env_id format: '<subpackage>.<module>' e.g. 'mpe.simple_adversary_v3'
    """
    try:
        if "." not in env_id:
            return PZPreflight(env_id=env_id, module=None, can_import=False, can_make=False, error="env_id must be like 'mpe.simple_adversary_v3'")
        sp, mod = env_id.split(".", 1)
        module = f"pettingzoo.{sp}.{mod}"
        m = importlib.import_module(module)
        can_make = False
        # Try common constructors
        if hasattr(m, "parallel_env"):
            _ = m.parallel_env()
            can_make = True
        elif hasattr(m, "env"):
            _ = m.env()
            can_make = True
        return PZPreflight(env_id=env_id, module=module, can_import=True, can_make=can_make)
    except Exception as e:  # noqa: BLE001
        return PZPreflight(env_id=env_id, module=None, can_import=False, can_make=False, error=f"{type(e).__name__}: {e}")

