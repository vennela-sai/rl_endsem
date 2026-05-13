from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
from gymnasium.envs.registration import registry

from k_llm_toc.domains.registry import DomainSpec, get_domain
from k_llm_toc.envs.mpe_obs18_16_wrapper import GOOD_FEATURE_NAMES_18
from k_llm_toc.studio.gymnasium_provider import make_gymnasium_env
from k_llm_toc.studio.obs_action_adapters import obs_dim as flat_obs_dim

logger = logging.getLogger(__name__)


class EnvRoutingError(Exception):
    """Human-readable routing failure."""


@dataclass
class EnvHandle:
    env_type: str
    make_env: Callable[..., gym.Env | Any]
    feature_names: list[str]
    domain_spec: DomainSpec | None
    num_agents: int
    env_id: str | None = None
    meta: dict[str, Any] | None = None
    source: str = "gym_registry"
    obs_dim: int = 0
    act_dim: int = 0
    generated_code: str | None = None


def _fn_gym(env_id: str, *, seed: int = 0, max_episode_steps: int | None = None) -> Callable[..., gym.Env]:
    def _mk(**_: Any) -> gym.Env:
        return make_gymnasium_env(env_id, seed=seed, max_episode_steps=max_episode_steps)

    return _mk


class EnvRouter:
    def _built_to_handle(self, be: Any) -> EnvHandle:
        from k_llm_toc.envs.env_builder import BuiltEnv

        assert isinstance(be, BuiltEnv)
        return EnvHandle(
            env_type=be.env_type,
            make_env=be.make_env,
            feature_names=be.feature_names,
            domain_spec=be.domain_spec,
            num_agents=be.num_agents,
            env_id=be.env_id,
            meta=be.meta,
            source=be.source,
            obs_dim=be.obs_dim,
            act_dim=be.act_dim,
            generated_code=be.generated_code,
        )

    def route(self, job_spec: dict[str, Any]) -> EnvHandle:
        """
        Routing priority:
          0. JobSpec-style ``mode`` == wizard | expert (generalized intake)
          1. Explicit template (mpe_simple_adversary, traffic_signal_queue_sim)
          2. Gymnasium env_id in registry
          3. PettingZoo-style env hint (module.fn string)
          4. Custom tabular schema upload
          5. Vision dataset upload
        """
        mode = str(job_spec.get("mode") or "").strip()
        if mode == "wizard":
            from k_llm_toc.envs.env_builder import EnvBuildError, EnvBuilder
            from k_llm_toc.models import WizardSpec

            raw = job_spec.get("wizard_spec") or job_spec.get("wizard")
            if raw is None:
                raise EnvRoutingError("wizard_spec is required when mode is wizard.")
            ws = WizardSpec.model_validate(raw)
            try:
                be = EnvBuilder().build_from_wizard(ws)
            except EnvBuildError as e:
                logger.warning("wizard env build failed: %s", e)
                raise EnvRoutingError(str(e)) from e
            except Exception as e:  # noqa: BLE001
                # gym.make / generated __init__ often raises plain errors (e.g. MuJoCo missing).
                msg = str(e)
                logger.warning("wizard env build failed (non-EnvBuildError): %s", msg)
                if "mujoco" in msg.lower() or "MuJoCo" in msg:
                    raise EnvRoutingError(
                        "This environment needs MuJoCo, which is not installed.\n"
                        'Install: pip install "gymnasium[mujoco]"\n'
                        "For self-driving demos without MuJoCo, run: pip install highway-env "
                        "so the wizard can use the curated Highway env instead of LLM-generated code."
                    ) from e
                raise EnvRoutingError(
                    "Could not build or instantiate the wizard environment.\n" + msg
                ) from e
            handle = self._built_to_handle(be)
            wes = (handle.meta or {}).get("wizard_env_source")
            if wes:
                logger.info("wizard env resolution: %s env_id=%s", wes, handle.env_id)
            return handle

        if mode == "expert":
            from k_llm_toc.envs.env_builder import EnvBuilder
            from k_llm_toc.models import ExpertSpec

            raw = job_spec.get("expert_spec") or job_spec.get("expert")
            if raw is None:
                raise EnvRoutingError("expert_spec is required when mode is expert.")
            es = ExpertSpec.model_validate(raw)
            be = EnvBuilder().build_from_expert(es, job_spec)
            return self._built_to_handle(be)

        template = str(job_spec.get("template_id") or "").strip()
        env_id = str(job_spec.get("env_id") or "").strip()
        seed = int(job_spec.get("seed", 0))
        max_eps = job_spec.get("max_episode_steps")

        if template == "mpe_simple_adversary":
            dom = get_domain("posg_simple_adversary", "1")

            def make_parallel(**_: Any):
                return dom.make_env(max_cycles=int(job_spec.get("max_cycles", 25)))

            return EnvHandle(
                env_type="pettingzoo",
                make_env=make_parallel,
                feature_names=list(GOOD_FEATURE_NAMES_18),
                domain_spec=dom,
                num_agents=3,
                env_id="mpe.simple_adversary_v3",
                meta={"template": template},
            )

        if template == "traffic_signal_queue_sim":
            from k_llm_toc.studio.traffic_env import TrafficSignalQueueEnv

            def make_traffic(**_: Any) -> gym.Env:
                return TrafficSignalQueueEnv()

            _te = TrafficSignalQueueEnv()
            _tnames = list(getattr(_te, "feature_names", []) or [])
            _te.close()

            return EnvHandle(
                env_type="traffic",
                make_env=make_traffic,
                feature_names=_tnames,
                domain_spec=None,
                num_agents=1,
                env_id="traffic_signal_queue_sim",
                meta={"template": template},
            )

        if env_id and env_id in registry:
            pf_env = make_gymnasium_env(env_id, seed=seed, max_episode_steps=max_eps)
            od = flat_obs_dim(pf_env.observation_space)
            ad = int(getattr(pf_env.action_space, "n", 0) or getattr(pf_env.action_space, "shape", [1])[0])
            pf_env.close()
            names = [f"obs_{i}" for i in range(od)]
            return EnvHandle(
                env_type="gymnasium",
                make_env=_fn_gym(env_id, seed=seed, max_episode_steps=max_eps),
                feature_names=names,
                domain_spec=None,
                num_agents=1,
                env_id=env_id,
                meta={"registry": True},
                source="gym_registry",
                obs_dim=od,
                act_dim=ad,
            )

        pz_hint = str(job_spec.get("pettingzoo_env_id") or "").strip()
        if pz_hint == "mpe.simple_adversary_v3" or (env_id.startswith("mpe.") and "adversary" in env_id):
            dom = get_domain("posg_simple_adversary", "1")

            def make_parallel(**_: Any):
                return dom.make_env(max_cycles=int(job_spec.get("max_cycles", 25)))

            return EnvHandle(
                env_type="pettingzoo",
                make_env=make_parallel,
                feature_names=list(GOOD_FEATURE_NAMES_18),
                domain_spec=dom,
                num_agents=3,
                env_id=pz_hint or env_id,
                meta={"pettingzoo": True},
            )

        schema_path = job_spec.get("tabular_schema_path")
        if schema_path:
            from k_llm_toc.envs.custom_tabular_env import generate_tabular_env_class
            from k_llm_toc.upload.schemas import EnvSchema

            p = Path(str(schema_path))
            schema = EnvSchema.model_validate_json(p.read_text(encoding="utf-8"))
            cls = generate_tabular_env_class(schema)
            _inst = cls()
            od = flat_obs_dim(_inst.observation_space)
            try:
                _inst.close()
            except Exception:
                pass
            names = [f"obs_{i}" for i in range(od)]

            def make_tab(**_: Any) -> gym.Env:
                return cls()

            return EnvHandle(
                env_type="custom_tabular",
                make_env=make_tab,
                feature_names=names,
                domain_spec=None,
                num_agents=int(schema.num_agents),
                env_id=schema.env_name,
                meta={"tabular": True},
            )

        vision_root = job_spec.get("vision_dataset_dir")
        if vision_root:
            from k_llm_toc.envs.custom_vision_env import build_vision_env

            root = Path(str(vision_root))
            ts = job_spec.get("vision_task_spec") or {}
            env_built = build_vision_env(root, ts)

            def make_vis(**_: Any) -> gym.Env:
                return build_vision_env(root, ts)

            return EnvHandle(
                env_type="custom_vision",
                make_env=make_vis,
                feature_names=list(env_built.feature_names),
                domain_spec=None,
                num_agents=1,
                env_id="vision_classification",
                meta={"vision": True},
            )

        raise EnvRoutingError(
            "Could not route job to an environment. Provide template_id + env_id (Gymnasium), "
            "pettingzoo_env_id for MPE, tabular_schema_path, or vision_dataset_dir."
        )
