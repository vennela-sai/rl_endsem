from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Type

import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import registry

from k_llm_toc.domains.registry import DomainSpec, get_domain
from k_llm_toc.envs.curated_env_library import (
    CuratedEnvEntry,
    check_env_installed,
    is_internal_env,
    is_pettingzoo_env,
    list_curated_matches,
)
from k_llm_toc.envs.custom_tabular_env import generate_tabular_env_class
from k_llm_toc.envs.env_codegen import EnvCodegenError, generate_env_code
from k_llm_toc.envs.mpe_obs18_16_wrapper import GOOD_FEATURE_NAMES_18
from k_llm_toc.envs.parallel_env_codegen import generate_parallel_env_code
from k_llm_toc.models import EnvSchema, ExpertSpec, WizardSpec
from k_llm_toc.safety.policy_sandbox import validate_env_code_full
from k_llm_toc.studio.gymnasium_provider import make_gymnasium_env
from k_llm_toc.studio.obs_action_adapters import obs_dim as flat_obs_dim

logger = logging.getLogger(__name__)


class EnvBuildError(Exception):
    """User-facing: wizard could not resolve a real environment."""


def _pad_feature_names(names: list[str], obs_dim: int) -> list[str]:
    out = list(names)[:obs_dim]
    if len(out) < obs_dim:
        out.extend(f"obs_{i}" for i in range(len(out), obs_dim))
    return out


def _pick_gym_env_class(ns: dict[str, Any]) -> Type[gym.Env] | None:
    for v in ns.values():
        if isinstance(v, type):
            try:
                if issubclass(v, gym.Env) and v is not gym.Env:
                    return v
            except TypeError:
                continue
    return None


@dataclass
class BuiltEnv:
    env_type: str
    make_env: Callable[..., gym.Env | Any]
    feature_names: list[str]
    domain_spec: DomainSpec | None
    num_agents: int
    env_id: str | None = None
    source: str = "gym_registry"
    obs_dim: int = 0
    act_dim: int = 0
    generated_code: str | None = None
    meta: dict[str, Any] | None = None


class EnvBuilder:
    def _build_from_curated(self, entry: CuratedEnvEntry, spec: WizardSpec) -> BuiltEnv:
        ep_clamped = max(entry.min_episode_length, min(spec.episode_length, entry.max_episode_length))
        meta_base: dict[str, Any] = {
            "wizard_env_source": "curated",
            "curated_env_id": entry.env_id,
            "curated_domain": entry.domain,
            "install_hint": entry.install_hint,
            "env_notes": entry.notes,
            "episode_length_clamped": ep_clamped,
        }

        if is_internal_env(entry):
            from k_llm_toc.envs.drone_hover_env import DroneHoverEnv
            from k_llm_toc.envs.energy_storage_env import EnergyStorageEnv
            from k_llm_toc.envs.hvac_env import HVACEnv
            from k_llm_toc.envs.inventory_env import InventoryEnv
            from k_llm_toc.envs.robotic_arm_env import RoboticArmEnv
            from k_llm_toc.studio.traffic_env import TrafficSignalQueueEnv, TrafficSimConfig

            eid = str(entry.env_id or "")

            def make_internal(**_: Any) -> gym.Env:
                if eid == "traffic_signal_queue_sim":
                    return TrafficSignalQueueEnv(TrafficSimConfig())
                if eid == "hvac":
                    return HVACEnv()
                if eid == "energy_storage":
                    return EnergyStorageEnv()
                if eid == "inventory":
                    return InventoryEnv()
                if eid == "robotic_arm":
                    return RoboticArmEnv()
                if eid == "drone_hover":
                    return DroneHoverEnv()
                raise EnvBuildError(f"Unknown internal curated env_id: {eid}")

            test = make_internal()
            od = flat_obs_dim(test.observation_space)
            ad = int(getattr(test.action_space, "n", 0) or int(np.prod(test.action_space.shape)))
            fnames = list(getattr(test, "feature_names", []) or []) or list(entry.obs_feature_names or [])
            test.close()
            env_type = "traffic" if eid == "traffic_signal_queue_sim" else "gymnasium"
            return BuiltEnv(
                env_type=env_type,
                make_env=make_internal,
                feature_names=_pad_feature_names(fnames, od),
                domain_spec=None,
                num_agents=entry.n_agents,
                env_id=entry.env_id,
                source="internal_registry",
                obs_dim=od,
                act_dim=ad,
                generated_code=None,
                meta=meta_base,
            )

        if is_pettingzoo_env(entry):
            dom = get_domain("posg_simple_adversary", "1")

            def make_pz(**_: Any):
                return dom.make_env(max_cycles=int(ep_clamped))

            test = make_pz()
            od = flat_obs_dim(test.observation_space("agent_0"))
            asp = test.action_space("agent_0")
            ad = int(getattr(asp, "n", 0) or int(np.prod(asp.shape)))
            test.close()
            fnames = list(GOOD_FEATURE_NAMES_18) if len(GOOD_FEATURE_NAMES_18) == od else _pad_feature_names(
                entry.obs_feature_names or [], od
            )
            return BuiltEnv(
                env_type="pettingzoo",
                make_env=make_pz,
                feature_names=_pad_feature_names(fnames, od),
                domain_spec=dom,
                num_agents=entry.n_agents,
                env_id=f"mpe.{entry.env_id}",
                source="pz_registry",
                obs_dim=od,
                act_dim=ad,
                generated_code=None,
                meta=meta_base,
            )

        env_id = str(entry.env_id)
        max_eps = ep_clamped

        def make_gym(**_: Any) -> gym.Env:
            return make_gymnasium_env(env_id, seed=0, max_episode_steps=max_eps)

        test = make_gym()
        od = flat_obs_dim(test.observation_space)
        asp = test.action_space
        ad = int(getattr(asp, "n", 0) or int(np.prod(asp.shape)))
        test.close()
        return BuiltEnv(
            env_type="gymnasium",
            make_env=make_gym,
            feature_names=_pad_feature_names(entry.obs_feature_names, od),
            domain_spec=None,
            num_agents=entry.n_agents,
            env_id=env_id,
            source="gym_registry",
            obs_dim=od,
            act_dim=ad,
            generated_code=None,
            meta=meta_base,
        )

    @staticmethod
    def _curated_supports_spec(entry: CuratedEnvEntry, spec: WizardSpec) -> bool:
        need = int(spec.n_agents)
        have = int(entry.n_agents or 1)
        if need <= 1:
            return True
        return have >= need

    def _built_from_llm_code(
        self,
        spec: WizardSpec,
        code: str,
        n_retries: int,
        domain_context: str | None,
        attempt: int,
    ) -> BuiltEnv:
        gbin: dict[str, Any] = {
            "__builtins__": __builtins__,
            "gymnasium": gym,
            "spaces": gym.spaces,
            "np": np,
            "numpy": np,
        }
        exec(compile(code, "<wizard_llm_env>", "exec"), gbin)  # noqa: S102
        cls = gbin.get("WizardGeneratedEnv") or _pick_gym_env_class(gbin)
        if cls is None:
            raise EnvBuildError("LLM code did not define a usable gym.Env subclass.")

        try:
            inst = cls()
        except Exception as e:  # noqa: BLE001
            msg_l = str(e).lower()
            if "mujoco" in msg_l:
                raise EnvBuildError(
                    "Generated environment requires MuJoCo (not installed).\n"
                    'Install: pip install "gymnasium[mujoco]"\n'
                    "Or avoid MuJoCo-only templates: use Expert mode with CartPole-v1, "
                    "or `pip install highway-env` and a self-driving description so the curated Highway env is used."
                ) from e
            raise
        od = flat_obs_dim(inst.observation_space)
        asp = inst.action_space
        ad = int(getattr(asp, "n", 0) or int(np.prod(asp.shape)))
        fn_attr = getattr(inst, "feature_names", None)
        if isinstance(fn_attr, list) and fn_attr:
            feature_names = _pad_feature_names([str(x) for x in fn_attr], od)
        else:
            feature_names = _pad_feature_names([o.name for o in spec.observations], od)
        try:
            inst.close()
        except Exception:
            pass

        def make_llm(**_: Any) -> gym.Env:
            return cls()

        return BuiltEnv(
            env_type="wizard",
            make_env=make_llm,
            feature_names=feature_names,
            domain_spec=None,
            num_agents=int(spec.n_agents),
            env_id="wizard_generated",
            source="wizard_generated",
            obs_dim=od,
            act_dim=ad,
            generated_code=code,
            meta={
                "attempt": attempt,
                "wizard_env_source": "llm_codegen",
                "codegen_retries": n_retries,
                "domain_context": domain_context,
            },
        )

    def _built_from_llm_parallel_code(
        self,
        spec: WizardSpec,
        code: str,
        n_retries: int,
        domain_context: str | None,
        attempt: int,
    ) -> BuiltEnv:
        gbin: dict[str, Any] = {
            "__builtins__": __builtins__,
            "gymnasium": gym,
            "spaces": gym.spaces,
            "np": np,
            "numpy": np,
        }
        exec(compile(code, "<wizard_llm_parallel_env>", "exec"), gbin)  # noqa: S102
        cls = gbin.get("WizardGeneratedParallelEnv")
        if cls is None:
            raise EnvBuildError("LLM code did not define WizardGeneratedParallelEnv.")

        max_init = max(10, min(int(spec.episode_length), 500))
        try:
            inst = cls(max_cycles=max_init)
        except Exception as e:  # noqa: BLE001
            raise EnvBuildError(f"Could not instantiate WizardGeneratedParallelEnv: {e}") from e

        try:
            for a in ("agent_0", "agent_1", "adversary_0"):
                if a not in (inst.possible_agents or []):
                    raise EnvBuildError(f"Parallel env missing possible_agent {a!r}.")
            o0 = int(inst.observation_space("agent_0").shape[0])
            o1 = int(inst.observation_space("agent_1").shape[0])
            oa = int(inst.observation_space("adversary_0").shape[0])
            if o0 != 18 or o1 != 18 or oa != 16:
                raise EnvBuildError(
                    f"Parallel env observation dims must be 18+18+16 for MAPPO; got {o0}, {o1}, {oa}."
                )
            for a in ("agent_0", "agent_1", "adversary_0"):
                ad = int(getattr(inst.action_space(a), "n", 0) or 0)
                if ad != 5:
                    raise EnvBuildError(f"action_space({a!r}).n must be 5 for MAPPO; got {ad}.")
        finally:
            try:
                inst.close()
            except Exception:
                pass

        def make_pe(max_cycles: int | None = None, **_extra: Any) -> Any:
            mc = int(max_cycles if max_cycles is not None else spec.episode_length)
            return cls(max_cycles=mc)

        fnames = _pad_feature_names(list(GOOD_FEATURE_NAMES_18), 18)
        return BuiltEnv(
            env_type="pettingzoo",
            make_env=make_pe,
            feature_names=fnames,
            domain_spec=None,
            num_agents=3,
            env_id="wizard_generated_parallel",
            source="wizard_generated_parallel",
            obs_dim=18,
            act_dim=5,
            generated_code=code,
            meta={
                "attempt": attempt,
                "wizard_env_source": "llm_parallel_codegen",
                "codegen_retries": n_retries,
                "domain_context": domain_context,
            },
        )

    def build_from_wizard(self, spec: WizardSpec, *, feedback_suffix: str = "", attempt: int = 0) -> BuiltEnv:  # noqa: ARG002
        """Resolve wizard intake: installed **curated** env first (fast, no LLM), then LLM codegen."""
        prefer_multi = int(spec.n_agents) > 1
        matches = list_curated_matches(spec.agent_description, prefer_multi_agent=prefer_multi)
        entry = matches[0] if matches else None
        domain_context: str | None = None
        if entry is not None:
            domain_context = (
                f"Domain: {entry.domain}. Typical features: {', '.join(entry.obs_feature_names[:8])}. "
                f"Notes: {entry.notes}"
            )

        for cand in matches:
            if cand.env_id is None:
                continue
            if not self._curated_supports_spec(cand, spec):
                continue
            installed, _install_msg = check_env_installed(cand)
            if installed:
                return self._build_from_curated(cand, spec)

        if int(spec.n_agents) >= 2 and bool(getattr(spec, "pettingzoo_parallel_codegen", True)):
            for ctx in (None, domain_context):
                try:
                    code, n_retries = generate_parallel_env_code(spec, domain_context=ctx, max_retries=3)
                    return self._built_from_llm_parallel_code(spec, code, n_retries, ctx, attempt)
                except EnvCodegenError as e:
                    logger.info("Wizard parallel PettingZoo codegen skipped or failed: %s", e)
                    continue

        try:
            code, n_retries = generate_env_code(spec, domain_context=None, max_retries=3)
            return self._built_from_llm_code(spec, code, n_retries, None, attempt)
        except EnvCodegenError:
            pass

        try:
            code, n_retries = generate_env_code(spec, domain_context=domain_context, max_retries=3)
            return self._built_from_llm_code(spec, code, n_retries, domain_context, attempt)
        except EnvCodegenError as e:
            tip = ""
            supporting = []
            for c in matches:
                if c.env_id is None or not self._curated_supports_spec(c, spec):
                    continue
                inst_ok, _ = check_env_installed(c)
                if not inst_ok:
                    supporting.append(c)
            if supporting:
                hints = "; ".join(
                    f"{c.env_id}: {c.install_hint}" if c.install_hint else str(c.env_id)
                    for c in supporting[:4]
                )
                if hints:
                    tip = (
                        "\n\nTip: Your wording matches bundled environments that are not installed yet — "
                        f"{hints}. Install one to skip LLM codegen for this domain, or use Expert mode."
                    )
            raise EnvBuildError(
                "We could not build a valid environment for your description.\n"
                f"Reason: {e}\n\n"
                "Please try Expert mode with a specific Gymnasium env ID, "
                "upload environment code, or install optional packages "
                "(see install hints for curated domains)."
                f"{tip}"
            ) from e

    def build_from_expert(self, spec: ExpertSpec, job_spec: dict[str, Any]) -> BuiltEnv:
        if spec.mode == "gym_id":
            env_id = str(spec.value)
            if env_id not in registry:
                raise ValueError(f"Unknown Gymnasium env id: {env_id}")
            seed = int(job_spec.get("seed", 0))
            max_eps = job_spec.get("max_episode_steps")

            def make_gym(**_: Any) -> gym.Env:
                return make_gymnasium_env(env_id, seed=seed, max_episode_steps=max_eps)

            env = make_gym()
            od = flat_obs_dim(env.observation_space)
            ad = int(getattr(env.action_space, "n", 0) or env.action_space.shape[0])
            env.close()
            return BuiltEnv(
                env_type="gymnasium",
                make_env=make_gym,
                feature_names=[f"obs_{i}" for i in range(od)],
                domain_spec=None,
                num_agents=1,
                env_id=env_id,
                source="gym_registry",
                obs_dim=od,
                act_dim=ad,
                generated_code=None,
                meta={"registry": True},
            )

        if spec.mode == "pz_id":
            dom = get_domain("posg_simple_adversary", "1")

            def make_pz(**_: Any):
                return dom.make_env(max_cycles=int(job_spec.get("max_cycles", 25)))

            return BuiltEnv(
                env_type="pettingzoo",
                make_env=make_pz,
                feature_names=list(GOOD_FEATURE_NAMES_18),
                domain_spec=dom,
                num_agents=3,
                env_id=str(spec.value),
                source="pz_registry",
                obs_dim=18,
                act_dim=5,
                generated_code=None,
                meta={"pettingzoo": True},
            )

        if spec.mode == "file_upload":
            code = spec.file_content or ""
            if not code.strip():
                raise ValueError("file_content required for file_upload expert mode.")
            vr = validate_env_code_full(code)
            if not vr.valid or not vr.runtime_test_passed:
                raise ValueError(vr.error or "; ".join(vr.ast_errors))

            gbin2: dict[str, Any] = {
                "__builtins__": __builtins__,
                "gymnasium": gym,
                "spaces": gym.spaces,
                "np": np,
                "numpy": np,
            }
            exec(compile(code, "<uploaded_env>", "exec"), gbin2)  # noqa: S102
            cls2 = None
            for v in gbin2.values():
                if isinstance(v, type):
                    try:
                        if issubclass(v, gym.Env) and v is not gym.Env:
                            cls2 = v
                            break
                    except TypeError:
                        continue
            if cls2 is None:
                raise RuntimeError("No gym.Env subclass found in uploaded file.")
            inst2 = cls2()
            od = flat_obs_dim(inst2.observation_space)
            ad = int(getattr(inst2.action_space, "n", 0) or 1)
            try:
                inst2.close()
            except Exception:
                pass

            def make_fu(**_: Any) -> gym.Env:
                return cls2()

            return BuiltEnv(
                env_type="user_upload",
                make_env=make_fu,
                feature_names=[f"obs_{i}" for i in range(od)],
                domain_spec=None,
                num_agents=1,
                env_id="user_uploaded",
                source="user_uploaded",
                obs_dim=od,
                act_dim=ad,
                generated_code=code,
                meta={"upload": True},
            )

        if spec.mode == "json_schema":
            schema_dict = spec.value if isinstance(spec.value, dict) else {}
            schema = EnvSchema.model_validate(schema_dict)
            cls3 = generate_tabular_env_class(schema)
            inst3 = cls3()
            od = flat_obs_dim(inst3.observation_space)
            ad = int(getattr(inst3.action_space, "n", 0) or 1)
            try:
                inst3.close()
            except Exception:
                pass

            def make_js(**_: Any) -> gym.Env:
                return cls3()

            return BuiltEnv(
                env_type="custom_tabular",
                make_env=make_js,
                feature_names=[f"obs_{i}" for i in range(od)],
                domain_spec=None,
                num_agents=int(schema.num_agents),
                env_id=schema.env_name,
                source="schema_generated",
                obs_dim=od,
                act_dim=ad,
                generated_code=None,
                meta={"schema": True},
            )

        raise ValueError(f"Unsupported expert mode: {spec.mode}")
