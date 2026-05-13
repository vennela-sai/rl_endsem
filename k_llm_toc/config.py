from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class PathsConfig:
    artifacts_dir: Path
    checkpoints_dir: Path
    tactics_library_dir: Path


def get_artifacts_dir() -> str:
    """Absolute path to artifacts root (string, for legacy call sites)."""
    return str(load_paths().artifacts_dir)


def load_paths() -> PathsConfig:
    # Load project-root .env if present.
    load_dotenv(override=False)

    def p(env: str, default: str) -> Path:
        return Path(os.getenv(env, default)).resolve()

    return PathsConfig(
        artifacts_dir=p("KLLM_TOC_ARTIFACTS_DIR", "artifacts"),
        checkpoints_dir=p("KLLM_TOC_CHECKPOINTS_DIR", "checkpoints"),
        tactics_library_dir=p("KLLM_TOC_TACTICS_LIBRARY_DIR", "tactics_library"),
    )

