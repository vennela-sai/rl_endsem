from __future__ import annotations

from typing import Any

from pettingzoo.mpe import simple_adversary_v3
from pettingzoo.utils.env import ParallelEnv

from k_llm_toc.envs.mpe_obs18_16_wrapper import MPEObs18v16Wrapper


def make_simple_adversary_env(
    *,
    max_cycles: int = 25,
    continuous_actions: bool = False,
    render_mode: str | None = None,
    **kwargs: Any,
) -> ParallelEnv:
    # PettingZoo Parallel API env.
    env = simple_adversary_v3.parallel_env(
        max_cycles=max_cycles,
        continuous_actions=continuous_actions,
        render_mode=render_mode,
        **kwargs,
    )
    return MPEObs18v16Wrapper(env)

