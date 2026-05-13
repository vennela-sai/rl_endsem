from __future__ import annotations

import os
from pathlib import Path
import gymnasium as gym
import pytest
import torch

from k_llm_toc.diagnostic.errors import DiagnosticError
from k_llm_toc.diagnostic.pipeline import (
    DiagnosticConfig,
    level0_checkpoint_inventory,
    run_full_pipeline,
    run_level_0,
    run_level_1,
    run_level_2,
    run_level_3,
    run_level_4,
    run_level_5,
    run_level_6,
)
from k_llm_toc.diagnostic.platform_pipeline import MAPPOAgentBundle
from k_llm_toc.envs.env_router import EnvHandle
from k_llm_toc.rl.networks import DiscretePolicy


def _cartpole_handle() -> EnvHandle:
    def make_env(**_: object):
        return gym.make("CartPole-v1")

    return EnvHandle(
        env_type="gymnasium",
        make_env=make_env,
        feature_names=[f"f{i}" for i in range(4)],
        domain_spec=None,
        num_agents=1,
        env_id="CartPole-v1",
        obs_dim=4,
        act_dim=2,
        source="gym_registry",
    )


def _write_ppo_ckpt(path: Path) -> None:
    pol = DiscretePolicy(obs_dim=4, act_dim=2, hidden_dims=[128, 128])
    torch.save({"policy": pol.state_dict(), "value": {}, "meta": {"run_id": "t"}}, path)


def test_level0_inventory_json_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    cfg = DiagnosticConfig(run_id="dl_smoke", checkpoint=Path("nonexistent.pt"))
    meta = level0_checkpoint_inventory(cfg)
    root = tmp_path / "artifacts" / meta["run_id"]
    inv = root / "level_0_checkpoint_inventory.json"
    assert inv.exists()
    assert "obs_dim" in inv.read_text(encoding="utf-8")


def test_diagnostic_error_wraps_level() -> None:
    e = DiagnosticError(3, "wiki failed")
    assert e.level == 3
    assert "wiki" in str(e)


def test_run_level_0_with_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    ck = tmp_path / "ck.pt"
    _write_ppo_ckpt(ck)
    h = _cartpole_handle()
    out = run_level_0("rl0", str(ck), h)
    assert out["warm_start"] is True
    assert out["checkpoint_path"] == str(ck)


def test_run_level_1_single_cartpole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    ck = tmp_path / "ck.pt"
    _write_ppo_ckpt(ck)
    cfg = {"n_rollout_episodes": 3, "failure_threshold": 5000.0, "device": "cpu", "seed": 0}
    out = run_level_1("rl1sa", str(ck), _cartpole_handle(), cfg)
    assert "failure_rate" in out
    assert 0.0 <= out["failure_rate"] <= 1.0
    assert isinstance(out["trigger_episodes"], list)
    assert out["adversary_win_rate"] is None


def test_run_level_1_marl_mock_bundle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))

    class _B:
        def eval(self) -> None:
            return None

        class _P:
            def sample(self, x: torch.Tensor):
                return torch.tensor(0), torch.tensor(0.0), torch.tensor(0.0)

        good_policy = _P()
        adv_policy = _P()

    def _fake_load(cls: type, path: Path, *, device: torch.device):
        return _B(), {}

    monkeypatch.setattr(MAPPOAgentBundle, "load", classmethod(_fake_load))

    class _Dom:
        def make_env(self, max_cycles: int = 25):
            return _FakeMARL()

    h = EnvHandle(
        env_type="pettingzoo",
        make_env=lambda **_: gym.make("CartPole-v1"),
        feature_names=["a"] * 18,
        domain_spec=_Dom(),
        num_agents=2,
        env_id="mpe",
        obs_dim=18,
        act_dim=5,
        source="pz_registry",
    )
    ck = tmp_path / "m.pt"
    ck.write_bytes(b"dummy")
    out = run_level_1("rl1m", str(ck), h, {"n_rollout_episodes": 2, "device": "cpu", "seed": 0, "max_cycles": 3})
    assert out["adversary_win_rate"] is not None
    assert isinstance(out["adversary_win_rate"], float)


class _FakeMARL:
    def reset(self, seed: int = 0):
        import numpy as np

        self._t = 0
        obs = {
            "agent_0": np.zeros(18, dtype=np.float32),
            "agent_1": np.zeros(18, dtype=np.float32),
            "adversary_0": np.zeros(16, dtype=np.float32),
        }
        return obs, {}

    def step(self, actions: dict[str, int]):
        import numpy as np

        self._t += 1
        rew = {"agent_0": 0.0, "agent_1": 0.0, "adversary_0": 1.0}
        obs = {
            "agent_0": np.zeros(18, dtype=np.float32),
            "agent_1": np.zeros(18, dtype=np.float32),
            "adversary_0": np.zeros(16, dtype=np.float32),
        }
        done = self._t >= 2
        terms = {k: done for k in rew}
        truncs = {k: False for k in rew}
        return obs, rew, terms, truncs, {}


@pytest.mark.skipif(os.name == "nt", reason="Windows pytest forces KLLM_TOC_CAPTUM_IG=0 in conftest")
def test_level_2_cartpole_uses_integrated_gradients(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real Captum IG path (non-Windows CI / dev)."""
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.delenv("KLLM_TOC_CAPTUM_IG", raising=False)
    ck = tmp_path / "ck.pt"
    _write_ppo_ckpt(ck)
    out = run_level_2("l2ig", str(ck), _cartpole_handle(), {})
    assert out.get("attribution_mode") == "integrated_gradients"
    assert out.get("captum_available") is True
    assert out["top_features"]
    # IG-derived scores should not be all exactly equal (uniform fallback)
    scores = [float(x["ig_score"]) for x in out["top_features"]]
    assert max(scores) - min(scores) > 1e-9


def test_level_2_captum_import_error_is_graceful(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When captum.attr cannot be imported, run_level_2 returns uniform_fallback (not IG-derived)."""
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    orig_import = __import__

    def _imp(
        name: str,
        globals_arg: dict | None = None,
        locals_arg: dict | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ):
        if name == "captum.attr" or name.startswith("captum.attr"):
            raise ImportError("blocked for test")
        return orig_import(name, globals_arg, locals_arg, fromlist, level)

    monkeypatch.setattr("builtins.__import__", _imp)

    ck = tmp_path / "ck.pt"
    _write_ppo_ckpt(ck)
    l1 = {"failure_rate": 0.1}
    out = run_level_2("l2", str(ck), _cartpole_handle(), l1)
    assert out.get("captum_available") is False
    assert out.get("attribution_mode") == "uniform_fallback"
    assert out["top_features"]


def test_level_2_strict_requires_real_ig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("KLLM_TOC_STRICT_ATTRIBUTION", "1")
    orig_import = __import__

    def _imp(
        name: str,
        globals_arg: dict | None = None,
        locals_arg: dict | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ):
        if name == "captum.attr" or name.startswith("captum.attr"):
            raise ImportError("blocked for test")
        return orig_import(name, globals_arg, locals_arg, fromlist, level)

    monkeypatch.setattr("builtins.__import__", _imp)
    ck = tmp_path / "ck.pt"
    _write_ppo_ckpt(ck)
    with pytest.raises(DiagnosticError) as ei:
        run_level_2("l2s", str(ck), _cartpole_handle(), {})
    assert ei.value.level == 2


def test_run_level_3_constraints_nonempty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    l2 = {"top_features": [{"name": "speed", "ig_score": 1.0}]}
    out = run_level_3("l3", l2, _cartpole_handle())
    assert out["env_constraints_txt"].strip()
    assert "wiki_snippets" in out


def test_run_level_4_single_agent_expert_context_in_llm_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    captured: dict[str, str] = {}

    def fake_chat(*, user: str, **_k: object) -> str:
        captured["user"] = user
        return "```python\ndef reward_fn(obs, action, next_obs, step):\n    return 0.0\n```"

    monkeypatch.setattr("k_llm_toc.diagnostic.platform_pipeline.aikipedia_chat", fake_chat)
    l3 = {"env_constraints_txt": "c", "search_seeds": ["s"]}
    cfg = {"expert_codegen_goal": "Swing second link upright", "deterministic_synthesis": True}
    out = run_level_4("l4ctx", l3, _cartpole_handle(), cfg)
    assert out["code_type"] == "reward_shaping"
    assert "Swing second link upright" in captured.get("user", "")


def test_run_level_4_single_reward_shaping_mock_llm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setattr(
        "k_llm_toc.diagnostic.platform_pipeline.aikipedia_chat",
        lambda **_: "```python\n"
        "import numpy as np\n"
        "def reward_fn(obs, action, next_obs, step):\n"
        "    return float(np.mean(obs))\n```",
    )
    l3 = {"env_constraints_txt": "c", "search_seeds": ["x"]}
    out = run_level_4("l4", l3, _cartpole_handle(), {})
    assert out["code_type"] == "reward_shaping"
    assert "reward_fn" in out["policy_code"]


def test_run_level_5_reward_fn_wrong_signature(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    l4 = {"policy_code": "def reward_fn(x):\n    return 1.0\n", "code_type": "reward_shaping"}
    v = run_level_5("l5", l4, _cartpole_handle())
    assert v["valid"] is False


def test_run_level_5_reward_fn_accepts_optional_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    l4 = {
        "policy_code": (
            "import numpy as np\n"
            "def reward_fn(obs, action, next_obs, step, done):\n"
            "    return float(np.mean(obs)) * (0.01 if done else 0.02)\n"
        ),
        "code_type": "reward_shaping",
    }
    v = run_level_5("l5d", l4, _cartpole_handle())
    assert v["valid"] is True


def test_run_level_6_single_agent_rates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    ck = tmp_path / "ck.pt"
    _write_ppo_ckpt(ck)
    out = run_level_6(
        "l6",
        str(ck),
        _cartpole_handle(),
        {},
        {"n_eval_episodes": 5, "failure_threshold": 5000.0, "device": "cpu"},
    )
    assert 0.0 <= out["empirical_failure_rate"] <= 1.0
    assert out["ZSC"] == out.get("eval_success_rate")
    assert out["SDI"] == out.get("eval_return_std")


def test_run_level_6_single_agent_red_team_noise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    ck = tmp_path / "ck.pt"
    _write_ppo_ckpt(ck)
    out = run_level_6(
        "l6rt",
        str(ck),
        _cartpole_handle(),
        {},
        {
            "n_eval_episodes": 4,
            "failure_threshold": 5000.0,
            "device": "cpu",
            "red_team_obs_noise_std": 0.05,
            "seed": 1,
        },
    )
    assert out["eval_return_mean"] is not None
    assert out["red_team_obs_noise_std"] == 0.05
    assert "eval_red_team_return_mean" in out
    assert out["eval_red_team_failure_count"] >= 0


def test_full_pipeline_cartpole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    ck = tmp_path / "ck.pt"
    _write_ppo_ckpt(ck)
    monkeypatch.setattr(
        "k_llm_toc.diagnostic.platform_pipeline.aikipedia_chat",
        lambda **_: "```python\n"
        "def reward_fn(obs, action, next_obs, step):\n"
        "    import numpy as np\n"
        "    return float(np.mean(obs))\n```",
    )
    out = run_full_pipeline(
        "full1",
        str(ck),
        _cartpole_handle(),
        {
            "n_rollout_episodes": 2,
            "failure_threshold": 5000.0,
            "n_eval_episodes": 5,
            "device": "cpu",
        },
        stop_event=None,
    )
    assert set(out.keys()) >= {"0", "1", "2", "3", "4", "5", "6"}
