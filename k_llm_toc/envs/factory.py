"""
Universal environment / modality factory: vision vs vector backbones and latent key rotation.

AdaptiveBackboneSelector routes image-like observations to a patch-style vision encoder
and numeric vectors to an MLP (Secret-Slot–compatible flat encoder). StochasticKeyRotator
applies the same permutation semantics in latent space for both pathways.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn

BackboneKind = Literal["vision", "vector", "fusion"]


def _is_image_array(x: Any) -> bool:
    if not isinstance(x, np.ndarray):
        return False
    return x.ndim >= 3 and x.shape[-1] in (1, 3, 4) or (x.ndim == 3 and x.shape[0] in (1, 3, 4))


def observation_modality_hint(obs: Any) -> BackboneKind:
    """
    Heuristic routing from a single-agent reset observation.
    Supports ``Box(H,W,C)``, ``Dict`` with ``image`` / ``pixels``, or flat vectors.
    """
    if isinstance(obs, dict):
        for k in ("image", "pixels", "rgb", "frame"):
            v = obs.get(k)
            if v is not None and _is_image_array(np.asarray(v)):
                return "fusion" if len(obs) > 1 else "vision"
        return "vector"
    arr = np.asarray(obs)
    if _is_image_array(arr):
        return "vision"
    return "vector"


@dataclass(frozen=True)
class AdaptiveBackboneSelector:
    """
    Declares which encoder head to attach before the policy trunk.

    Call :meth:`from_observation` on the first reset observation, or
    :meth:`from_space` when a Gymnasium space is available.
    """

    kind: BackboneKind

    @classmethod
    def from_observation(cls, obs: Any) -> AdaptiveBackboneSelector:
        return cls(kind=observation_modality_hint(obs))

    @classmethod
    def from_space(cls, observation_space: Any) -> AdaptiveBackboneSelector:
        try:
            from gymnasium.spaces import Box, Dict

            if isinstance(observation_space, Dict):
                keys = set(observation_space.spaces.keys())
                if keys & {"image", "pixels", "rgb", "frame"}:
                    return cls("fusion" if len(keys) > 1 else "vision")
                return cls("vector")
            if isinstance(observation_space, Box):
                shp = tuple(observation_space.shape)
                if len(shp) >= 3 and shp[-1] in (1, 3, 4):
                    return cls("vision")
                if len(shp) == 3 and shp[0] in (1, 3, 4):
                    return cls("vision")
        except Exception:
            pass
        return cls("vector")


class StochasticKeyRotator(nn.Module):
    """
    Shuffles a fixed subset of latent dimensions ("secret channel" slots).
    Buffers are seeded for reproducibility; use different construction seeds per agent
    for multi-agent key separation.
    """

    def __init__(self, latent_dim: int, n_secret: int, *, seed: int = 0) -> None:
        super().__init__()
        if n_secret > latent_dim:
            raise ValueError("n_secret must be <= latent_dim")
        g = torch.Generator()
        g.manual_seed(int(seed))
        perm = torch.randperm(latent_dim, generator=g)[:n_secret]
        order = torch.randperm(n_secret, generator=g)
        self.register_buffer("secret_idx", perm.long())
        self.register_buffer("shuffle_order", order.long())

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        d = z.shape[-1]
        if int(self.secret_idx.max().item()) >= d:
            raise ValueError("latent dim mismatch for StochasticKeyRotator")
        y = z.clone()
        sec = z[..., self.secret_idx]
        y[..., self.secret_idx] = sec[..., self.shuffle_order]
        return y


class PatchViTEncoder(nn.Module):
    """
    Compact convolutional patch encoder (ViT-class surrogate for platform routing).
    Replace with a full ViT backbone when ``torchvision`` / custom weights are available.
    """

    def __init__(self, in_channels: int = 3, emb_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LazyConv2d(32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.LazyConv2d(64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.LazyLinear(emb_dim),
            nn.Tanh(),
        )
        self._in_channels = in_channels
        self.emb_dim = emb_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.permute(2, 0, 1).unsqueeze(0)
        if x.dim() == 4 and x.shape[-1] in (1, 3, 4):
            x = x.permute(0, 3, 1, 2)
        return self.net(x)


class MLPSecretSlotEncoder(nn.Module):
    """Flat observation encoder compatible with secret-slot latent rotation."""

    def __init__(self, in_dim: int, emb_dim: int = 128, hidden: tuple[int, ...] = (256, 256)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers.extend([nn.Linear(d, h), nn.Tanh()])
            d = h
        layers.append(nn.Linear(d, emb_dim))
        layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)
        self.emb_dim = emb_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FusionEncoder(nn.Module):
    """Vision + vector fusion: encodes image and state then concatenates."""

    def __init__(
        self,
        *,
        state_dim: int,
        in_channels: int = 3,
        emb_dim: int = 128,
        rotator_seed: int = 0,
        n_secret: int = 16,
    ) -> None:
        super().__init__()
        self.vision = PatchViTEncoder(in_channels=in_channels, emb_dim=emb_dim)
        self.vector = MLPSecretSlotEncoder(state_dim, emb_dim=emb_dim)
        self.rotator = StochasticKeyRotator(emb_dim * 2, min(n_secret, emb_dim * 2), seed=rotator_seed)

    def forward(self, image: torch.Tensor, state_vec: torch.Tensor) -> torch.Tensor:
        z_img = self.vision(image)
        z_st = self.vector(state_vec)
        z = torch.cat([z_img, z_st], dim=-1)
        return self.rotator(z)
