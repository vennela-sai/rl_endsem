"""
Curated domain → real Gymnasium / PettingZoo / internal env mapping.

Match order: primary keywords (substring) → alternative keywords (word-aware) → None.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class CuratedEnvEntry:
    keywords: list[str]
    env_id: str | None
    install_hint: str
    obs_feature_names: list[str]
    domain: str
    min_episode_length: int
    max_episode_length: int
    n_agents: int
    notes: str
    alternative_keywords: list[str] = field(default_factory=list)


CURATED_CATALOG: list[CuratedEnvEntry] = [
    CuratedEnvEntry(
        keywords=[
            "self-driving",
            "self driving",
            "autonomous car",
            "autonomous vehicle",
            "autonomous driving",
            "highway driving",
            "lane keeping",
            "lane change",
        ],
        # Include "cars" — word-boundary match for "car" does not match "cars".
        alternative_keywords=["highway", "merge", "freeway", "car", "cars", "road", "vehicle", "driving"],
        env_id="highway-v0",
        install_hint="pip install highway-env",
        obs_feature_names=[
            "presence",
            "x",
            "y",
            "vx",
            "vy",
            "cos_h",
            "sin_h",
        ],
        domain="Autonomous Driving",
        min_episode_length=40,
        max_episode_length=200,
        n_agents=2,
        notes=(
            "highway-env: ego vehicle on a multi-lane highway. "
            "n_agents>=2 matches multi-agent wizard defaults (single controller)."
        ),
    ),
    CuratedEnvEntry(
        keywords=["parking", "autonomous parking", "park a car"],
        alternative_keywords=[],
        env_id="parking-v0",
        install_hint="pip install highway-env",
        obs_feature_names=["x", "y", "vx", "vy", "cos_h", "sin_h"],
        domain="Autonomous Driving",
        min_episode_length=50,
        max_episode_length=100,
        n_agents=1,
        notes="highway-env: parking task.",
    ),
    CuratedEnvEntry(
        keywords=[
            "traffic light",
            "traffic signal",
            "traffic control",
            "signal control",
            "queue",
            "intersection control",
        ],
        alternative_keywords=["congestion", "traffic flow"],
        env_id="traffic_signal_queue_sim",
        install_hint="",
        obs_feature_names=[
            *[f"queue_lane_{i}" for i in range(4)],
            *[f"phase_active_{i}" for i in range(4)],
            "yellow_countdown",
        ],
        domain="Traffic Control",
        min_episode_length=100,
        max_episode_length=1000,
        n_agents=2,
        notes=(
            "Built-in TrafficSignalQueueEnv: 4-way intersection signal controller. "
            "n_agents>=2 so multi-agent wizard defaults remain compatible (single controller env)."
        ),
    ),
    CuratedEnvEntry(
        keywords=[
            "hvac",
            "building temperature",
            "thermostat",
            "heating",
            "cooling",
            "comfort",
            "building climate",
        ],
        alternative_keywords=["temperature"],
        env_id="hvac",
        install_hint="",
        obs_feature_names=[
            "indoor_temp_normalized",
            "outdoor_temp_normalized",
            "hour_sin",
            "hour_cos",
            "occupancy",
        ],
        domain="Buildings",
        min_episode_length=48,
        max_episode_length=96,
        n_agents=1,
        notes="Newton law of cooling lumped model — not TRNSYS/EnergyPlus.",
    ),
    CuratedEnvEntry(
        keywords=[
            "inventory",
            "replenishment",
            "warehouse",
            "stock",
            "supply chain",
            "order quantity",
        ],
        alternative_keywords=[],
        env_id="inventory",
        install_hint="",
        obs_feature_names=[
            "inventory_level_normalized",
            "lead_time_timer_normalized",
            "pipeline_order_normalized",
            "episode_progress",
        ],
        domain="Operations",
        min_episode_length=100,
        max_episode_length=365,
        n_agents=1,
        notes="Poisson demand, lead time, holding/stockout costs.",
    ),
    CuratedEnvEntry(
        keywords=[
            "battery",
            "energy storage",
            "electricity price",
            "arbitrage",
            "buy low",
            "sell high",
            "storage arbitrage",
        ],
        alternative_keywords=["energy arbitrage"],
        env_id="energy_storage",
        install_hint="",
        obs_feature_names=["soc", "price_normalized", "hour_sin", "hour_cos", "price_forecast_1h"],
        domain="Energy",
        min_episode_length=24,
        max_episode_length=48,
        n_agents=1,
        notes="Li-ion SOC model with efficiencies; structured daily price curve.",
    ),
    CuratedEnvEntry(
        keywords=["intersection", "roundabout"],
        alternative_keywords=[],
        env_id="intersection-v0",
        install_hint="pip install highway-env",
        obs_feature_names=["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
        domain="Autonomous Driving",
        min_episode_length=30,
        max_episode_length=150,
        n_agents=1,
        notes="highway-env: intersection navigation.",
    ),
    CuratedEnvEntry(
        keywords=[
            "robotic arm",
            "robot arm",
            "manipulator",
            "reach",
            "end effector",
            "joint",
            "2dof",
            "planar robot",
            "pick and place",
            "pick up",
            "grasp",
            "reacher",
        ],
        alternative_keywords=[],
        env_id="robotic_arm",
        install_hint="",
        obs_feature_names=[
            "theta1_normalized",
            "theta2_normalized",
            "theta1_dot_normalized",
            "theta2_dot_normalized",
            "target_x_normalized",
            "target_y_normalized",
            "ee_x_normalized",
            "ee_y_normalized",
            "distance_to_target_normalized",
        ],
        domain="Robotics",
        min_episode_length=50,
        max_episode_length=200,
        n_agents=1,
        notes="Built-in 2-DOF planar arm: forward kinematics + torque dynamics (not MuJoCo).",
    ),
    CuratedEnvEntry(
        keywords=["half cheetah", "cheetah", "running robot", "bipedal run", "locomotion", "gait"],
        alternative_keywords=["run", "walk"],
        env_id="HalfCheetah-v4",
        install_hint="pip install mujoco gymnasium[mujoco]",
        obs_feature_names=[f"halfcheetah_obs_{i}" for i in range(17)],
        domain="Robotics",
        min_episode_length=200,
        max_episode_length=1000,
        n_agents=1,
        notes="MuJoCo HalfCheetah.",
    ),
    CuratedEnvEntry(
        keywords=["ant", "quadruped", "four leg", "4-leg"],
        alternative_keywords=[],
        env_id="Ant-v4",
        install_hint="pip install mujoco gymnasium[mujoco]",
        obs_feature_names=[f"ant_obs_{i}" for i in range(27)],
        domain="Robotics",
        min_episode_length=200,
        max_episode_length=1000,
        n_agents=1,
        notes="MuJoCo Ant.",
    ),
    CuratedEnvEntry(
        keywords=["humanoid", "biped", "two leg", "2-leg", "walking humanoid"],
        alternative_keywords=[],
        env_id="Humanoid-v4",
        install_hint="pip install mujoco gymnasium[mujoco]",
        obs_feature_names=[f"humanoid_obs_{i}" for i in range(348)],
        domain="Robotics",
        min_episode_length=200,
        max_episode_length=1000,
        n_agents=1,
        notes="MuJoCo Humanoid.",
    ),
    CuratedEnvEntry(
        keywords=["pusher", "push object", "push block"],
        alternative_keywords=[],
        env_id="Pusher-v4",
        install_hint="pip install mujoco gymnasium[mujoco]",
        obs_feature_names=[f"pusher_obs_{i}" for i in range(23)],
        domain="Robotics",
        min_episode_length=100,
        max_episode_length=500,
        n_agents=1,
        notes="MuJoCo Pusher.",
    ),
    CuratedEnvEntry(
        keywords=[
            "cartpole",
            "cart pole",
            "balance pole",
            "balance a pole",
            "pole on a cart",
            "inverted pendulum",
            "pole balancing",
        ],
        alternative_keywords=[],
        env_id="CartPole-v1",
        install_hint="",
        obs_feature_names=["cart_position", "cart_velocity", "pole_angle", "pole_angular_velocity"],
        domain="Classic Control",
        min_episode_length=50,
        max_episode_length=500,
        n_agents=1,
        notes="CartPole-v1.",
    ),
    CuratedEnvEntry(
        keywords=["mountain car", "mountaincar", "car hill", "hill climb"],
        alternative_keywords=[],
        env_id="MountainCarContinuous-v0",
        install_hint="",
        obs_feature_names=["position", "velocity"],
        domain="Classic Control",
        min_episode_length=100,
        max_episode_length=999,
        n_agents=1,
        notes="MountainCar continuous.",
    ),
    CuratedEnvEntry(
        keywords=["pendulum", "swing up", "swingup"],
        alternative_keywords=[],
        env_id="Pendulum-v1",
        install_hint="",
        obs_feature_names=["cos_theta", "sin_theta", "theta_dot"],
        domain="Classic Control",
        min_episode_length=50,
        max_episode_length=200,
        n_agents=1,
        notes="Pendulum-v1.",
    ),
    CuratedEnvEntry(
        keywords=["acrobot", "double pendulum"],
        alternative_keywords=[],
        env_id="Acrobot-v1",
        install_hint="",
        obs_feature_names=["cos_theta1", "sin_theta1", "cos_theta2", "sin_theta2", "dtheta1", "dtheta2"],
        domain="Classic Control",
        min_episode_length=50,
        max_episode_length=500,
        n_agents=1,
        notes="Acrobot-v1.",
    ),
    CuratedEnvEntry(
        keywords=["maze", "navigation", "find goal", "navigate grid", "path finding", "pathfinding"],
        alternative_keywords=[],
        env_id="FrozenLake-v1",
        install_hint="",
        obs_feature_names=["discrete_state"],
        domain="Navigation",
        min_episode_length=10,
        max_episode_length=100,
        n_agents=1,
        notes="FrozenLake-v1.",
    ),
    CuratedEnvEntry(
        keywords=["taxi", "passenger pickup", "pickup dropoff"],
        alternative_keywords=[],
        env_id="Taxi-v3",
        install_hint="",
        obs_feature_names=["encoded_state"],
        domain="Navigation",
        min_episode_length=50,
        max_episode_length=200,
        n_agents=1,
        notes="Taxi-v3.",
    ),
    CuratedEnvEntry(
        keywords=["drone", "quadrotor", "uav", "aerial", "fly", "flight control", "hover", "quadcopter"],
        alternative_keywords=[],
        env_id="drone_hover",
        install_hint="",
        obs_feature_names=[
            "x_normalized",
            "z_normalized",
            "roll_normalized",
            "x_dot_normalized",
            "z_dot_normalized",
            "roll_dot_normalized",
            "target_x_normalized",
            "target_z_normalized",
            "distance_to_target_normalized",
        ],
        domain="Aerial",
        min_episode_length=100,
        max_episode_length=500,
        n_agents=1,
        notes="2D vertical-plane Newton–Euler proxy — not 3D quadrotor or PyBullet.",
    ),
    CuratedEnvEntry(
        keywords=["smart grid", "microgrid", "renewable", "load balancing", "power grid"],
        alternative_keywords=[],
        env_id=None,
        install_hint="",
        obs_feature_names=["load", "generation", "storage", "price", "time_of_day"],
        domain="Energy",
        min_episode_length=24,
        max_episode_length=8760,
        n_agents=1,
        notes="No bundled first-principles grid env — LLM codegen uses this domain hint.",
    ),
    CuratedEnvEntry(
        keywords=["stock", "trading", "portfolio", "finance", "market", "buy sell", "crypto"],
        alternative_keywords=[],
        env_id=None,
        install_hint="",
        obs_feature_names=["price", "volume", "momentum", "position", "cash"],
        domain="Finance",
        min_episode_length=50,
        max_episode_length=252,
        n_agents=1,
        notes="No standard Gym env — LLM codegen will use this domain hint.",
    ),
    CuratedEnvEntry(
        keywords=[
            "multi-agent",
            "multiagent",
            "cooperative",
            "team",
            "adversarial",
            "predator prey",
            "pursuit",
        ],
        alternative_keywords=[],
        env_id="simple_adversary_v3",
        install_hint="pip install pettingzoo==1.24.3",
        obs_feature_names=[f"mpe_obs_{i}" for i in range(18)],
        domain="Multi-Agent",
        min_episode_length=25,
        max_episode_length=200,
        n_agents=3,
        notes="PettingZoo MPE simple_adversary (MAPPO path).",
    ),
]


def _alt_keyword_match(desc: str, kw: str) -> bool:
    """Avoid matching 'car' inside 'cart' etc."""
    kw = kw.strip().lower()
    if not kw:
        return False
    if " " in kw:
        return kw in desc
    return re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", desc) is not None


def list_curated_matches(agent_description: str, *, prefer_multi_agent: bool = False) -> list[CuratedEnvEntry]:
    """Return every catalog entry whose keywords match the description (primary, then secondary).

    Used by :class:`EnvBuilder` to pick an installed env that also satisfies ``WizardSpec.n_agents``.
    """
    desc = (agent_description or "").lower()
    catalog = list(CURATED_CATALOG)
    if prefer_multi_agent:
        catalog.sort(key=lambda e: (0 if getattr(e, "n_agents", 1) > 1 else 1, -getattr(e, "n_agents", 1)))

    out: list[CuratedEnvEntry] = []
    seen: set[int] = set()

    for entry in catalog:
        if any(_alt_keyword_match(desc, kw) for kw in entry.keywords):
            ek = id(entry)
            if ek not in seen:
                seen.add(ek)
                out.append(entry)
                logger.info("Curated primary match: %s for %r", entry.env_id, agent_description[:80])

    for entry in catalog:
        if not entry.alternative_keywords:
            continue
        if any(_alt_keyword_match(desc, kw) for kw in entry.alternative_keywords):
            ek = id(entry)
            if ek not in seen:
                seen.add(ek)
                out.append(entry)
                logger.info("Curated secondary match: %s for %r", entry.env_id, agent_description[:80])

    if not out:
        logger.info("No curated match for %r — LLM codegen", agent_description[:80])
    return out


def match_curated_env(agent_description: str, *, prefer_multi_agent: bool = False) -> Optional[CuratedEnvEntry]:
    matches = list_curated_matches(agent_description, prefer_multi_agent=prefer_multi_agent)
    return matches[0] if matches else None


PZ_IDS = frozenset({"simple_adversary_v3"})
INTERNAL_IDS = frozenset(
    {
        "traffic_signal_queue_sim",
        "hvac",
        "energy_storage",
        "inventory",
        "robotic_arm",
        "drone_hover",
    }
)


def is_pettingzoo_env(entry: CuratedEnvEntry) -> bool:
    return entry.env_id in PZ_IDS


def is_internal_env(entry: CuratedEnvEntry) -> bool:
    return entry.env_id in INTERNAL_IDS


def check_env_installed(entry: CuratedEnvEntry) -> tuple[bool, str]:
    if entry.env_id is None:
        return False, "No standard env for this domain — LLM codegen"
    if is_internal_env(entry):
        return True, ""

    if is_pettingzoo_env(entry):
        try:
            from k_llm_toc.domains.registry import get_domain

            dom = get_domain("posg_simple_adversary", "1")
            e = dom.make_env(max_cycles=25)
            e.close()
            return True, ""
        except Exception as e:  # noqa: BLE001
            return False, f"{entry.install_hint} ({type(e).__name__}: {e})[:120]"

    import gymnasium as gym

    try:
        if entry.env_id and "highway" in entry.env_id:
            try:
                import highway_env  # noqa: F401
            except ImportError:
                return False, entry.install_hint or "pip install highway-env"
        gym.spec(entry.env_id)
    except Exception:  # noqa: BLE001
        pass

    try:
        e = gym.make(entry.env_id)
        e.close()
        return True, ""
    except Exception as e:  # noqa: BLE001
        hint = entry.install_hint or "See Gymnasium docs for optional dependencies"
        return False, f"{hint} ({type(e).__name__}: {str(e)[:120]})"


def check_and_install_env(entry: dict[str, Any], auto_install: bool = False) -> dict[str, Any]:
    """
    Check if the env's pip package is installed.
    If auto_install=True: attempt pip install and return result.
    """
    pip_pkg = entry.get("pip_install")
    if not pip_pkg:
        return {"available": True, "package": None, "install_command": None, "message": "No extra package needed"}

    import_map = {
        "highway-env": "highway_env",
        "mujoco": "mujoco",
        "gymnasium-robotics": "gymnasium_robotics",
        "box2d-py": "Box2D",
        "gym-pybullet-drones": "gym_pybullet_drones",
        "pettingzoo": "pettingzoo",
    }
    import_name = import_map.get(pip_pkg, pip_pkg.replace("-", "_"))

    available = importlib.util.find_spec(import_name) is not None

    if available:
        return {"available": True, "package": pip_pkg, "install_command": None, "message": f"{pip_pkg} is installed"}

    if auto_install:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", pip_pkg],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return {
                "available": True,
                "package": pip_pkg,
                "install_command": None,
                "message": f"Installed {pip_pkg} successfully",
            }
        return {
            "available": False,
            "package": pip_pkg,
            "install_command": f"pip install {pip_pkg}",
            "message": f"Auto-install failed: {result.stderr[:200]}",
        }

    return {
        "available": False,
        "package": pip_pkg,
        "install_command": f"pip install {pip_pkg}",
        "message": f"Package {pip_pkg} not installed. Run: pip install {pip_pkg}",
    }
