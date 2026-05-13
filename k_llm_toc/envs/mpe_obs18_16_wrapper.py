from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
from gymnasium import spaces
from pettingzoo.utils.env import ParallelEnv


GOOD_AGENTS = ("agent_0", "agent_1")
ADV_AGENT = "adversary_0"

GOOD_FEATURE_NAMES_18 = [
    "self_vel_x",
    "self_vel_y",
    "self_pos_x",
    "self_pos_y",
    "lm0_rel_x",
    "lm0_rel_y",
    "lm1_rel_x",
    "lm1_rel_y",
    "teammate_rel_x",
    "teammate_rel_y",
    "adv_rel_x",
    "adv_rel_y",
    "teammate_rel_vel_x",
    "teammate_rel_vel_y",
    "adv_rel_vel_x",
    "adv_rel_vel_y",
    "goal_is_lm0",
    "goal_is_lm1",
]

ADV_FEATURE_NAMES_16 = [
    "self_vel_x",
    "self_vel_y",
    "self_pos_x",
    "self_pos_y",
    "lm0_rel_x",
    "lm0_rel_y",
    "lm1_rel_x",
    "lm1_rel_y",
    "g0_rel_x",
    "g0_rel_y",
    "g1_rel_x",
    "g1_rel_y",
    "g0_rel_vel_x",
    "g0_rel_vel_y",
    "g1_rel_vel_x",
    "g1_rel_vel_y",
]


def _onehot(i: int, n: int) -> np.ndarray:
    v = np.zeros((n,), dtype=np.float32)
    v[i] = 1.0
    return v


def _goal_landmark_index(world) -> int:
    """
    MPE simple_adversary encodes the goal landmark via color (green-ish).
    We pick the landmark with the highest green channel as the goal.
    """
    greens = []
    for lm in world.landmarks:
        c = np.asarray(getattr(lm, "color", np.zeros(3)), dtype=np.float32)
        greens.append(float(c[1]) if c.shape[0] >= 2 else 0.0)
    return int(np.argmax(greens)) if greens else 0


@dataclass(frozen=True)
class ObsSpec:
    good_dim: int = 18
    adv_dim: int = 16
    n_actions: int = 5


class MPEObs18v16Wrapper(ParallelEnv):
    """
    Enforces the project’s observation asymmetry:
    - good agents: 18-D (includes 2-D secret goal one-hot)
    - adversary: 16-D (no goal identity)

    Features are computed from the underlying MPE world state (positions/velocities).
    """

    metadata = {"name": "mpe_obs18v16_wrapper"}

    def __init__(self, env: ParallelEnv, *, spec: ObsSpec = ObsSpec()):
        self.env = env
        self.spec = spec
        self.agents = list(env.possible_agents)
        self.possible_agents = list(env.possible_agents)

        self._obs_spaces: Dict[str, spaces.Box] = {}
        for a in self.possible_agents:
            dim = spec.adv_dim if a == ADV_AGENT else spec.good_dim
            self._obs_spaces[a] = spaces.Box(
                low=-np.inf, high=np.inf, shape=(dim,), dtype=np.float32
            )

        self._act_spaces = {a: env.action_space(a) for a in self.possible_agents}

    def observation_space(self, agent: str):
        return self._obs_spaces[agent]

    def action_space(self, agent: str):
        return self._act_spaces[agent]

    def reset(self, seed: int | None = None, options: dict | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._transform_obs(), info

    def step(self, actions: Dict[str, Any]):
        _obs, rewards, terminations, truncations, infos = self.env.step(actions)
        return self._transform_obs(), rewards, terminations, truncations, infos

    def render(self):
        return self.env.render()

    def close(self):
        return self.env.close()

    @property
    def feature_names(self) -> list[str]:
        """Good-agent observation semantics (18-D) for K-LLM-TOC / Captum."""
        return list(GOOD_FEATURE_NAMES_18)

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def state(self):
        # Optional global state
        if hasattr(self.env, "state"):
            return self.env.state()
        return None

    def _transform_obs(self) -> Dict[str, np.ndarray]:
        w = self.env.unwrapped.world
        agents = {ag.name: ag for ag in w.agents}
        landmarks = list(w.landmarks)
        goal_idx = _goal_landmark_index(w)

        def rel(a, b) -> np.ndarray:
            return np.asarray(b.state.p_pos - a.state.p_pos, dtype=np.float32)

        def rel_vel(a, b) -> np.ndarray:
            return np.asarray(b.state.p_vel - a.state.p_vel, dtype=np.float32)

        out: Dict[str, np.ndarray] = {}

        # Good agents: [self_vel(2), self_pos(2), lm0_rel(2), lm1_rel(2),
        #              teammate_rel_pos(2), adv_rel_pos(2), teammate_rel_vel(2), adv_rel_vel(2),
        #              goal_onehot(2)] = 18
        for ga in GOOD_AGENTS:
            a = agents[ga]
            teammate = agents[GOOD_AGENTS[1] if ga == GOOD_AGENTS[0] else GOOD_AGENTS[0]]
            adv = agents[ADV_AGENT]

            feats = [
                np.asarray(a.state.p_vel, dtype=np.float32),
                np.asarray(a.state.p_pos, dtype=np.float32),
                rel(a, landmarks[0]),
                rel(a, landmarks[1]),
                rel(a, teammate),
                rel(a, adv),
                rel_vel(a, teammate),
                rel_vel(a, adv),
                _onehot(goal_idx, 2),
            ]
            out[ga] = np.concatenate(feats, axis=0).astype(np.float32)

        # Adversary: [self_vel(2), self_pos(2), lm0_rel(2), lm1_rel(2),
        #            g0_rel_pos(2), g1_rel_pos(2), g0_rel_vel(2), g1_rel_vel(2)] = 16
        a = agents[ADV_AGENT]
        g0 = agents[GOOD_AGENTS[0]]
        g1 = agents[GOOD_AGENTS[1]]
        feats = [
            np.asarray(a.state.p_vel, dtype=np.float32),
            np.asarray(a.state.p_pos, dtype=np.float32),
            rel(a, landmarks[0]),
            rel(a, landmarks[1]),
            rel(a, g0),
            rel(a, g1),
            rel_vel(a, g0),
            rel_vel(a, g1),
        ]
        out[ADV_AGENT] = np.concatenate(feats, axis=0).astype(np.float32)

        # Keep dict order stable
        return {k: out[k] for k in self.possible_agents}
