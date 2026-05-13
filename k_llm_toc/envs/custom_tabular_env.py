from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Type

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from k_llm_toc.llm.aikipedia_client import aikipedia_chat, load_aikipedia_config


def _extract_python_code(raw: str) -> str:
    fence = "```"
    if fence in raw:
        parts = raw.split(fence)
        for p in parts:
            s = p.strip()
            if s.startswith("python"):
                return s[len("python") :].lstrip("\n").strip() + "\n"
        for p in parts:
            s = p.strip()
            if "class " in s and "Env" in s:
                return s + "\n"
    if "class " in raw and "Env" in raw:
        return raw.strip() + "\n"
    raise ValueError("No Python env code found in LLM response.")


def _pick_env_subclass(ns: dict[str, Any]) -> Type[gym.Env] | None:
    for v in ns.values():
        if isinstance(v, type):
            try:
                if issubclass(v, gym.Env) and v is not gym.Env:
                    return v
            except TypeError:
                continue
    return None


def instantiate_generated_env(code: str) -> Type[gym.Env]:
    ns: dict[str, Any] = {
        "gymnasium": gym,
        "gym": gym,
        "np": np,
        "numpy": np,
        "__builtins__": __builtins__,
    }
    exec(compile(code, "<tabular_env>", "exec"), ns, ns)  # noqa: S102
    cls = _pick_env_subclass(ns)
    if cls is None:
        raise ValueError("No Gymnasium Env subclass found in generated code.")
    return cls


def generate_tabular_env_class(schema: Any, *, model: str = "qwen/qwen-2.5-coder-32b-instruct") -> Type[gym.Env]:
    """
    Ask LLM to emit a Gymnasium Env; validate AST + runtime; retry up to 3 times.
    """
    from k_llm_toc.upload.schemas import EnvSchema

    if isinstance(schema, dict):
        schema = EnvSchema(**schema)
    blob = schema.model_dump_json(indent=2)

    last_err = ""
    for _attempt in range(3):
        sys_p = (
            "You output ONLY one Python module defining ONE class named GeneratedTabularEnv inheriting gymnasium.Env.\n"
            "Allowed imports: gymnasium, gymnasium.spaces, numpy.\n"
            "Implement __init__, reset, step. Match observation_space and action_space to the schema.\n"
            "Use reward_fn_description for reward. Episode ends after episode_length steps.\n"
        )
        user_p = f"Schema JSON:\n{blob}\n"
        if last_err:
            user_p += f"\nPrevious error:\n{last_err}\n"

        try:
            cfg = load_aikipedia_config()
            raw = aikipedia_chat(
                cfg=cfg,
                system=sys_p,
                user=user_p,
                model=model,
                temperature=0.1,
                max_message_chars=14_000,
                retries=2,
            )
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            continue

        try:
            code = _extract_python_code(raw)
        except Exception as e:  # noqa: BLE001
            last_err = str(e)
            continue

        from k_llm_toc.safety.policy_sandbox import validate_env_code_full

        vr = validate_env_code_full(code)
        if not vr.valid or not vr.runtime_test_passed:
            last_err = vr.error or "; ".join(vr.ast_errors)
            continue

        try:
            return instantiate_generated_env(code)
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            continue

    raise RuntimeError(f"tabular env codegen failed after retries: {last_err}")


def save_generated_env_code(run_dir: Path, code: str) -> Path:
    p = run_dir / "generated_tabular_env.py"
    p.write_text(code, encoding="utf-8")
    return p


class TabularCustomEnv(gym.Env):
    """
    Minimal tabular MDP built from CSV rows (bootstrap transitions).
    Honest limitation: dynamics are sampled from the dataset, not first-principles physics.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        states: np.ndarray,
        rewards: np.ndarray,
        *,
        state_columns: list[str],
        n_actions: int,
        seed: int | None = None,
    ):
        super().__init__()
        self._states = np.asarray(states, dtype=np.float32)
        self._rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
        self._state_columns = list(state_columns)
        self._rng = np.random.default_rng(seed)
        self._idx = 0
        n_feat = int(self._states.shape[1])
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_feat,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(int(max(1, n_actions)))
        self.feature_names = list(state_columns)

    @classmethod
    def from_upload(cls, path: str) -> tuple["TabularCustomEnv | None", str | None]:
        try:
            with Path(path).open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            if not rows:
                return None, "CSV is empty"
            keys = list(rows[0].keys())
            skip = {"reward", "r", "done", "terminal"}
            action_keys = {"action", "a", "act"}
            reward_keys = {"reward", "r", "return"}
            ak = next((k for k in keys if k.lower() in action_keys), None)
            rk = next((k for k in keys if k.lower() in reward_keys), None)
            state_cols = [
                k
                for k in keys
                if k.lower() not in skip
                and k != ak
                and k.lower() not in reward_keys
            ]
            if not state_cols:
                state_cols = [k for k in keys if k != ak]

            def _to_float(row: dict[str, Any], k: str) -> float:
                v = row.get(k, "0")
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return 0.0

            states = np.array(
                [[_to_float(row, k) for k in state_cols] for row in rows],
                dtype=np.float32,
            )
            rewards = np.array(
                [_to_float(row, rk) if rk else 0.0 for row in rows],
                dtype=np.float32,
            )
            if ak:
                acts = [_to_float(row, ak) for row in rows]
                n_actions = int(max(acts) + 1) if acts else 4
            else:
                n_actions = 4
            env = cls(states, rewards, state_columns=state_cols, n_actions=max(2, n_actions))
            return env, None
        except Exception as e:  # noqa: BLE001
            return None, str(e)

    def get_schema_summary(self) -> dict[str, Any]:
        return {
            "n_state_dims": int(self._states.shape[1]),
            "state_columns": list(self._state_columns),
            "n_actions": int(self.action_space.n),
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._idx = int(self._rng.integers(0, len(self._states)))
        return self._states[self._idx].copy(), {}

    def step(self, action: int):
        _ = int(action)
        self._idx = int(self._rng.integers(0, len(self._states)))
        obs = self._states[self._idx].copy()
        r = float(self._rewards[self._idx])
        return obs, r, False, False, {}

    def render(self):
        return None
