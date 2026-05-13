from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass(frozen=True)
class TabularDatasetInfo:
    n_rows: int
    n_features: int
    feature_names: list[str]
    path: Path


def load_tabular_csv(path: Path) -> tuple[np.ndarray, list[str]]:
    """Return float matrix (rows x cols) and header names."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = []
        for row in reader:
            if not row:
                continue
            rows.append([float(x) for x in row])
    if not rows:
        raise ValueError("CSV has no data rows.")
    return np.asarray(rows, dtype=np.float32), header


class TabularCSVDatasetEnv(gym.Env):
    """
    Single-agent env: each row is one possible observation vector.
    reset() picks random row; step() advances or resamples depending on policy.
    Reward must be supplied via wrapper or subclass — default 0 (API tests override).
    """

    metadata = {"render_modes": []}

    def __init__(self, csv_path: Path, *, episode_length: int = 20):
        super().__init__()
        self._data, names = load_tabular_csv(csv_path)
        self._feat_names = names
        self._episode_length = int(episode_length)
        n = self._data.shape[1]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(n,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)
        self._rng = np.random.default_rng(0)
        self._row = 0
        self._t = 0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._t = 0
        self._row = int(self._rng.integers(0, len(self._data)))
        return self._data[self._row].copy(), {}

    def step(self, action):
        self._t += 1
        terminated = self._t >= self._episode_length
        self._row = int(self._rng.integers(0, len(self._data)))
        obs = self._data[self._row].copy()
        return obs, 0.0, terminated, False, {}

    @property
    def feature_names(self) -> list[str]:
        return list(self._feat_names)


def extract_vision_features_to_disk(
    dataset_root: Path,
    out_npy: Path,
    *,
    device: str = "cpu",
    image_size: int = 84,
) -> TabularDatasetInfo:
    """
    ImageFolder root → ResNet-18 embeddings (512-D) saved as .npy [N, 512].
    Also suitable for Captum on feature vectors.
    """
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
    from torchvision.datasets import ImageFolder

    root = Path(dataset_root)
    ds = ImageFolder(
        str(root),
        transform=transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        ),
    )
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    m = models.resnet18(weights=weights)
    feat = nn.Sequential(*(list(m.children())[:-1])).to(device)
    feat.eval()
    for p in feat.parameters():
        p.requires_grad = False

    dev = torch.device(device)
    zs: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(len(ds)):
            img, _ = ds[i]
            x = img.unsqueeze(0).to(dev)
            z = feat(x).squeeze(-1).squeeze(-1).squeeze(-1)
            zs.append(z.cpu().numpy().astype(np.float32).reshape(-1))
    stacked = np.stack(zs, axis=0)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, stacked)
    return TabularDatasetInfo(
        n_rows=stacked.shape[0],
        n_features=stacked.shape[1],
        feature_names=[f"resnet_feat_{i}" for i in range(stacked.shape[1])],
        path=out_npy,
    )


def load_cached_vision_features(npy_path: Path) -> np.ndarray:
    return np.load(Path(npy_path))
