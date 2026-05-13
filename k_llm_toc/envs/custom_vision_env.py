from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from PIL import Image
from torchvision import models, transforms
from torchvision.datasets import ImageFolder


class VisionClassificationEnv(gym.Env):
    """
    Single-agent classification RL: observation is 512-D ResNet-18 features (frozen, pretrained).
    Reward +1 when discrete action matches image label.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        dataset_root: Path,
        *,
        episode_length: int = 50,
        device: str = "cpu",
        image_size: int = 224,
    ):
        super().__init__()
        self._root = Path(dataset_root)
        self._episode_length = int(episode_length)
        self._device = torch.device(device)
        self._ds = ImageFolder(str(self._root), transform=transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()]))
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        m = models.resnet18(weights=weights)
        self._feat = nn.Sequential(*(list(m.children())[:-1])).to(self._device)
        self._feat.eval()
        for p in self._feat.parameters():
            p.requires_grad = False

        n_cls = len(self._ds.classes)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(512,), dtype=np.float32)
        self.action_space = spaces.Discrete(n_cls)
        self._classes = self._ds.classes
        self._rng = np.random.default_rng(0)
        self._idx = 0
        self._label = 0
        self._step_i = 0
        self.feature_names = [f"resnet_feat_{i}" for i in range(512)]

    def _sample_pair(self):
        self._idx = int(self._rng.integers(0, len(self._ds)))
        img, lab = self._ds[self._idx]
        self._label = int(lab)
        return img

    def _embed(self, pil_tensor: torch.Tensor) -> np.ndarray:
        x = pil_tensor.unsqueeze(0).to(self._device)
        with torch.no_grad():
            z = self._feat(x).squeeze(-1).squeeze(-1).squeeze(-1)
        return z.cpu().numpy().astype(np.float32).reshape(-1)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step_i = 0
        img = self._sample_pair()
        obs = self._embed(img)
        return obs, {}

    def step(self, action):
        correct = int(action) == self._label
        reward = 1.0 if correct else 0.0
        self._step_i += 1
        terminated = self._step_i >= self._episode_length
        truncated = False
        if terminated:
            return np.zeros((512,), dtype=np.float32), float(reward), True, truncated, {"correct": correct}
        img = self._sample_pair()
        obs = self._embed(img)
        return obs, float(reward), terminated, truncated, {"correct": correct, "label": self._label}


def build_vision_env(upload_root: Path, task_spec: dict[str, Any]) -> VisionClassificationEnv:
    ep_len = int(task_spec.get("episode_length", 50))
    return VisionClassificationEnv(upload_root, episode_length=ep_len)
