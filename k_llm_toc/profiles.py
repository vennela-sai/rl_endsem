from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass(frozen=True)
class Profile:
    raw: Dict[str, Any]
    path: Path


def load_profile(path: str | Path | None) -> Profile | None:
    if path is None:
        return None
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Profile YAML must be a mapping at top-level.")
    return Profile(raw=raw, path=p)


def apply_profile_defaults(args: Any, profile: Profile | None) -> None:
    if profile is None:
        return
    for k, v in profile.raw.items():
        if not hasattr(args, k):
            continue
        if getattr(args, k) is None:
            setattr(args, k, v)

