"""
Auto-Env: schema inference from unstructured time-series / tabular logs → Gymnasium env source.

Patent narrative: automatic synthesis of executable RL environments from raw logs via
semantic schema inference, with a formal verifier gate and dynamics smoke test.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from k_llm_toc.safety.policy_sandbox import EnvValidationResult, gate_synthesized_env_for_training


@dataclass
class InferredColumn:
    name: str
    kind: str  # "numeric" | "categorical_stub"
    sample_min: float | None = None
    sample_max: float | None = None


@dataclass
class InferredSchema:
    """Semantic schema over log columns (feature vector + optional reward target)."""

    feature_columns: list[InferredColumn]
    reward_column: str | None = None
    time_column: str | None = None
    row_count_hint: int = 0
    source_path: str | None = None
    notes: list[str] = field(default_factory=list)


def _snake(s: str) -> str:
    x = "".join(ch if ch.isalnum() else "_" for ch in s.strip())
    while "__" in x:
        x = x.replace("__", "_")
    return x.lower().strip("_") or "col"


def infer_schema_from_csv(
    path: str | Path,
    *,
    reward_column: str | None = None,
    time_column: str | None = None,
    max_rows_scan: int = 2048,
) -> InferredSchema:
    """Read a CSV header + numeric inference sample for schema synthesis."""
    p = Path(path)
    notes: list[str] = []
    with p.open(newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("CSV has no header row.")
        fields = [str(h) for h in reader.fieldnames]
        rows: list[dict[str, str]] = []
        for i, row in enumerate(reader):
            if i >= max_rows_scan:
                break
            rows.append({k: (row.get(k) or "").strip() for k in fields})

    cols: list[InferredColumn] = []
    for name in fields:
        if reward_column and name == reward_column:
            continue
        if time_column and name == time_column:
            continue
        numeric_vals: list[float] = []
        for r in rows:
            raw = r.get(name, "")
            if raw == "":
                continue
            try:
                numeric_vals.append(float(raw))
            except ValueError:
                break
        if len(numeric_vals) >= max(3, len(rows) // 4):
            cols.append(
                InferredColumn(
                    name=name,
                    kind="numeric",
                    sample_min=min(numeric_vals),
                    sample_max=max(numeric_vals),
                )
            )
        else:
            cols.append(InferredColumn(name=name, kind="categorical_stub", sample_min=None, sample_max=None))
            notes.append(f"Column {name!r} treated as non-numeric stub (hash embedding simplified).")

    if not cols:
        raise ValueError("No feature columns after excluding reward/time.")

    return InferredSchema(
        feature_columns=cols,
        reward_column=reward_column,
        time_column=time_column,
        row_count_hint=len(rows),
        source_path=str(p.resolve()),
        notes=notes,
    )


def infer_schema_from_records(
    records: Sequence[Mapping[str, Any]],
    *,
    reward_column: str | None = None,
    time_column: str | None = None,
) -> InferredSchema:
    """Infer schema from an in-memory list of row dicts (e.g. traffic API payloads)."""
    if not records:
        raise ValueError("records is empty")
    keys = list(records[0].keys())
    # reuse CSV path by writing minimal logic
    lines = [",".join(keys)]
    for r in records[:2048]:
        lines.append(",".join(str(r.get(k, "")) for k in keys))
    import tempfile

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8") as tf:
        tf.write("\n".join(lines))
        tmp = tf.name
    try:
        return infer_schema_from_csv(tmp, reward_column=reward_column, time_column=time_column)
    finally:
        Path(tmp).unlink(missing_ok=True)


def synthesize_gym_env_source(
    schema: InferredSchema,
    *,
    class_name: str = "TabularLogEnv",
    episode_length: int = 64,
) -> str:
    """
    Emit Gymnasium env source: each step advances one row; reward from ``reward_column`` or proxy.
    Includes ``validate_dynamics()`` (100 random steps, NaN / non-finite reward checks).
    """
    n_feat = len(schema.feature_columns)
    lows: list[float] = []
    highs: list[float] = []
    for c in schema.feature_columns:
        if c.kind == "numeric" and c.sample_min is not None and c.sample_max is not None:
            span = max(abs(c.sample_max - c.sample_min), 1e-6)
            lows.append(float(c.sample_min - 0.1 * span))
            highs.append(float(c.sample_max + 0.1 * span))
        else:
            lows.append(-1.0)
            highs.append(1.0)

    reward_col = schema.reward_column
    feat_names = [_snake(c.name) for c in schema.feature_columns]
    names_literal = repr(feat_names)
    meta_json = json.dumps(
        {
            "utl_hint": "tabular_log",
            "source": schema.source_path,
            "reward_column": reward_col,
            "time_column": schema.time_column,
            "notes": schema.notes[:8],
        },
        indent=2,
    )

    # Data tensor built at reset from a synthetic walk if no file — user replaces load_rows()
    src = f'''\
import json
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces


_SCHEMA_META = json.loads({meta_json!r})


class {class_name}(gym.Env):
    """
    Auto-generated environment from tabular / time-series schema inference.
    Replace ``load_feature_matrix`` with a loader that maps your logs to a (T, n_features) float32 array.
    """

    metadata = {{"render_modes": []}}

    def __init__(self):
        super().__init__()
        self._episode_length = int({episode_length})
        self._n = int({n_feat})
        low = np.array({lows!r}, dtype=np.float32)
        high = np.array({highs!r}, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, shape=(self._n,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)
        self._t = 0
        self._rows = self.load_feature_matrix()
        self._rewards = self.load_reward_vector()
        self.feature_names = list({names_literal})

    def load_feature_matrix(self):
        """Override: return shape (T, n_features) float32 path through logs."""
        t = max(self._episode_length * 10, 128)
        rng = np.random.default_rng(0)
        return rng.normal(size=(t, self._n)).astype(np.float32)

    def load_reward_vector(self):
        """Override: return shape (T,) rewards aligned with rows; default proxy."""
        t = self._rows.shape[0]
        r = np.zeros((t,), dtype=np.float32)
        if self._n > 0:
            r = np.tanh(self._rows[:, 0].astype(np.float64)).astype(np.float32)
        return r

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._t = 0
        if seed is not None:
            self._rows = self.load_feature_matrix()
            self._rewards = self.load_reward_vector()
        max_start = max(0, self._rows.shape[0] - self._episode_length - 1)
        self._start = int(self.np_random.integers(0, max_start + 1)) if max_start > 0 else 0
        obs = self._rows[self._start].astype(np.float32)
        return obs, {{}}

    def step(self, action):
        self._t += 1
        idx = self._start + self._t
        idx = min(idx, self._rows.shape[0] - 1)
        obs = self._rows[idx].astype(np.float32)
        reward = float(self._rewards[idx])
        terminated = self._t >= self._episode_length
        return obs, reward, terminated, False, {{}}

    def validate_dynamics(self, n_steps: int = 100, seed: int = 42):
        """Patent-facing dynamics certification: random rollouts, no NaN / inf rewards."""
        self.reset(seed=seed)
        for i in range(n_steps):
            a = int(self.action_space.sample())
            obs, r, term, trunc, _ = self.step(a)
            oa = np.asarray(obs, dtype=np.float64)
            if not np.isfinite(oa).all():
                raise ValueError("Non-finite observation detected in validate_dynamics")
            if math.isnan(r) or not math.isfinite(r):
                raise ValueError("NaN or non-finite reward detected in validate_dynamics")
            if term or trunc:
                self.reset(seed=seed + i + 1)


def schema_meta():
    return _SCHEMA_META
'''
    return src


def gate_auto_env_for_training(code: str) -> EnvValidationResult:
    """Formal + sandbox gate before any training job may import generated env code."""
    return gate_synthesized_env_for_training(code, require_validate_dynamics=True)
