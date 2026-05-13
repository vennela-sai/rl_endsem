from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from k_llm_toc.envs.dataset_sampler import TabularCSVDatasetEnv, load_tabular_csv


def test_csv_load_and_env_shape() -> None:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as f:
        f.write("a,b,c\n0.0,1.0,2.0\n3.0,4.0,5.0\n")
        p = Path(f.name)
    try:
        mat, names = load_tabular_csv(p)
        assert mat.shape == (2, 3)
        assert names == ["a", "b", "c"]
        env = TabularCSVDatasetEnv(p, episode_length=2)
        obs, _ = env.reset(seed=0)
        assert obs.shape == (3,)
        obs2, _, term, _, _ = env.step(0)
        assert obs2.shape == (3,)
        assert isinstance(term, bool)
    finally:
        p.unlink(missing_ok=True)


def test_load_tabular_numpy_types() -> None:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as f:
        f.write("f1\n1.5\n")
        p = Path(f.name)
    try:
        mat, _ = load_tabular_csv(p)
        assert mat.dtype == np.float32
    finally:
        p.unlink(missing_ok=True)
