from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

from pettingzoo.utils.env import ParallelEnv


@dataclass(frozen=True)
class DomainSpec:
    domain_id: str
    version: str
    display_name: str
    make_env: Callable[..., ParallelEnv]


_REGISTRY: Dict[str, DomainSpec] = {}


def register_domain(spec: DomainSpec) -> None:
    key = f"{spec.domain_id}:{spec.version}"
    if key in _REGISTRY:
        raise ValueError(f"Domain already registered: {key}")
    _REGISTRY[key] = spec


def list_domains() -> List[DomainSpec]:
    return [v for _, v in sorted(_REGISTRY.items(), key=lambda kv: kv[0])]


def get_domain(domain_id: str, version: str) -> DomainSpec:
    key = f"{domain_id}:{version}"
    if key not in _REGISTRY:
        raise KeyError(f"Unknown domain: {key}")
    return _REGISTRY[key]

