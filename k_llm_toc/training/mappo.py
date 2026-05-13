"""
Training-facing MAPPO surface.

Re-exports core MARL trainer and configuration; patent extensions (EWC, entropy)
live in :mod:`k_llm_toc.rl.mappo` / :mod:`k_llm_toc.training` helpers.
"""

from __future__ import annotations

from k_llm_toc.rl.mappo import MAPPOAgentBundle, MAPPOConfig, train_mappo

__all__ = ["MAPPOConfig", "MAPPOAgentBundle", "train_mappo"]
