"""
Curated prompt→environment mapping (dict rows) for resolve_environment().

Kept in a separate module to avoid bloating curated_env_library.py.
Existing CuratedEnvEntry catalog remains authoritative for EnvBuilder.match_curated_env;
this list drives keyword scoring in env_resolver and API listing.
"""

from __future__ import annotations

# Full dataset from Dream Platform spec — extend without removing prior rows.
CURATED_LIBRARY: list[dict] = [
    {
        "keywords": [
            "traffic",
            "traffic light",
            "traffic signal",
            "intersection",
            "signal control",
            "queue",
            "throughput",
            "congestion",
        ],
        "env_id": "traffic_signal_queue_sim",
        "factory": "k_llm_toc.studio.traffic_env:TrafficSignalQueueEnv",
        "description": (
            "4-way intersection traffic signal controller. "
            "State: queue lengths per lane. Action: which phase to activate. "
            "Reward: negative total queue length (minimize waiting)."
        ),
        "is_multi_agent": False,
        "obs_dim": 9,
        "action_dim": 4,
        "physics_notes": (
            "Discrete time steps. Vehicles arrive via Poisson process. "
            "Green phase clears vehicles at saturation flow rate. "
            "Yellow phase fixed duration. Not a continuous fluid model. "
            "Queue-theoretic model — not SUMO/VISSIM; suitable for RL learning, "
            "not civil engineering sign-off."
        ),
    },
    {
        "keywords": [
            "highway",
            "lane change",
            "merging",
            "autonomous driving",
            "self-driving",
            "car",
            "vehicle speed",
        ],
        "env_id": "highway-v0",
        "pip_install": "highway-env",
        "description": "Highway driving with lane changes. Kinematic bicycle model.",
        "is_multi_agent": False,
        "physics_notes": "Kinematic bicycle model. Not full vehicle dynamics.",
        "real_world_proxy": (
            "Simplified highway. Good for policy learning, not for "
            "full autonomous vehicle certification."
        ),
    },
    {
        "keywords": ["parking", "park a car", "parking lot"],
        "env_id": "parking-v0",
        "pip_install": "highway-env",
        "description": "Autonomous parking with continuous control.",
        "is_multi_agent": False,
    },
    {
        "keywords": ["roundabout"],
        "env_id": "roundabout-v0",
        "pip_install": "highway-env",
        "description": "Roundabout navigation.",
        "is_multi_agent": False,
    },
    {
        "keywords": ["balance", "pole", "cartpole", "inverted pendulum"],
        "env_id": "CartPole-v1",
        "description": "Classic cart-pole balancing. Discrete actions: push left/right.",
        "is_multi_agent": False,
        "obs_dim": 4,
        "action_dim": 2,
        "physics_notes": (
            "Rigid pole. Linear cart dynamics. No friction. "
            "Episode ends when pole angle > 12 degrees."
        ),
    },
    {
        "keywords": ["pendulum", "swing up", "continuous pendulum"],
        "env_id": "Pendulum-v1",
        "description": "Pendulum swing-up with continuous torque control.",
        "is_multi_agent": False,
        "physics_notes": "Rigid pendulum. Continuous control. cos/sin/angular velocity state.",
    },
    {
        "keywords": [
            "robotic arm",
            "robot arm",
            "reach",
            "reach target",
            "robot reach",
            "manipulation",
            "pick and place",
            "gripper",
            "end effector",
            "planar robot",
        ],
        "env_id": "robotic_arm",
        "factory": "k_llm_toc.envs.robotic_arm_env:RoboticArmEnv",
        "description": "2-DOF planar arm reach: forward kinematics + torque dynamics.",
        "is_multi_agent": False,
        "physics_notes": "DH kinematics, damped joint dynamics. 2D only — not MuJoCo.",
    },
    {
        "keywords": ["fetch reach", "openai fetch", "goal conditioned fetch", "ros fetch"],
        "env_id": "FetchReach-v2",
        "pip_install": "gymnasium-robotics",
        "description": "MuJoCo Fetch reach (goal-conditioned arm).",
        "is_multi_agent": False,
        "physics_notes": "MuJoCo physics. Requires MuJoCo.",
    },
    {
        "keywords": ["ant", "walking ant", "quadruped"],
        "env_id": "Ant-v4",
        "pip_install": "mujoco",
        "description": "Ant quadruped locomotion.",
        "is_multi_agent": False,
        "physics_notes": "MuJoCo rigid body dynamics.",
    },
    {
        "keywords": ["hopper", "one-leg", "hop"],
        "env_id": "Hopper-v4",
        "pip_install": "mujoco",
        "description": "Single-legged hopper locomotion.",
        "is_multi_agent": False,
    },
    {
        "keywords": ["humanoid", "bipedal humanoid", "walking human"],
        "env_id": "Humanoid-v4",
        "pip_install": "mujoco",
        "description": "Full humanoid locomotion.",
        "is_multi_agent": False,
    },
    {
        "keywords": ["walker", "biped", "two-legged", "walking robot"],
        "env_id": "Walker2d-v4",
        "pip_install": "mujoco",
        "description": "2D bipedal walker.",
        "is_multi_agent": False,
    },
    {
        "keywords": ["cheetah", "half cheetah", "fast running"],
        "env_id": "HalfCheetah-v4",
        "pip_install": "mujoco",
        "description": "Half-cheetah locomotion. Fastest Gym locomotion baseline.",
        "is_multi_agent": False,
    },
    {
        "keywords": ["drone", "quadrotor", "uav", "flying", "hover", "quadcopter", "aerial"],
        "env_id": "drone_hover",
        "factory": "k_llm_toc.envs.drone_hover_env:DroneHoverEnv",
        "description": "2D vertical-plane quadrotor hover proxy (Newton–Euler dynamics).",
        "is_multi_agent": False,
        "real_world_proxy": (
            "2D vertical-plane only; not 3D quadrotor aerodynamics. "
            "For high-fidelity drones install gym-pybullet-drones."
        ),
        "physics_notes": "Rigid-body Newton–Euler in x–z; differential thrust for roll. No drag model.",
    },
    {
        "keywords": ["acrobot", "double pendulum", "two link"],
        "env_id": "Acrobot-v1",
        "description": "Two-link pendulum swing-up.",
        "is_multi_agent": False,
    },
    {
        "keywords": ["mountain car", "uphill", "mountain"],
        "env_id": "MountainCar-v0",
        "description": "Car must build momentum to reach hilltop.",
        "is_multi_agent": False,
    },
    {
        "keywords": ["continuous mountain car", "continuous control car"],
        "env_id": "MountainCarContinuous-v0",
        "description": "Mountain car with continuous force control.",
        "is_multi_agent": False,
    },
    {
        "keywords": ["bipedal walker", "bipedal", "walking on rough terrain"],
        "env_id": "BipedalWalker-v3",
        "pip_install": "box2d-py",
        "description": "2D bipedal walker on varied terrain.",
        "is_multi_agent": False,
        "physics_notes": "Box2D. Not MuJoCo. Simpler joint model.",
    },
    {
        "keywords": ["taxi", "pickup", "dropoff", "grid navigation"],
        "env_id": "Taxi-v3",
        "description": "Taxi pickup and dropoff in grid world.",
        "is_multi_agent": False,
    },
    {
        "keywords": ["frozen lake", "ice", "slippery", "grid world"],
        "env_id": "FrozenLake-v1",
        "description": "Navigate a frozen lake without falling.",
        "is_multi_agent": False,
    },
    {
        "keywords": ["cliff", "cliff walking", "cliff edge"],
        "env_id": "CliffWalking-v0",
        "description": "Grid world with cliff edge penalty.",
        "is_multi_agent": False,
    },
    {
        "keywords": ["blackjack", "card game", "casino"],
        "env_id": "Blackjack-v1",
        "description": "Blackjack card game.",
        "is_multi_agent": False,
    },
    {
        "keywords": ["lunar lander", "moon landing", "lander", "spacecraft landing"],
        "env_id": "LunarLander-v2",
        "description": "Lunar lander guidance. Discrete or continuous control.",
        "is_multi_agent": False,
        "physics_notes": "Box2D. 2D. Not real orbital mechanics.",
    },
    {
        "keywords": [
            "multi agent",
            "multiagent",
            "cooperative",
            "adversarial",
            "team",
            "pursuit",
            "predator prey",
            "competitive",
        ],
        "env_id": "simple_adversary_v3",
        "factory": "k_llm_toc.domains:make_simple_adversary_env",
        "pip_install": "pettingzoo",
        "description": (
            "PettingZoo MPE simple adversary. 2 good agents + 1 adversary. "
            "Good agents: 18-dim obs (secret goal hint). Adversary: 16-dim. "
            "MAPPO training."
        ),
        "is_multi_agent": True,
        "physics_notes": (
            "Continuous 2D space. Physics-like velocity updates. "
            "No collision forces. Landmark positions fixed."
        ),
    },
    {
        "keywords": ["swarm", "fleet", "multiple robots", "formation"],
        "env_id": "pettingzoo.mpe.simple_spread_v3",
        "pip_install": "pettingzoo",
        "description": "PettingZoo MPE simple spread. N agents cover N landmarks.",
        "is_multi_agent": True,
    },
    {
        "keywords": [
            "inventory",
            "stock",
            "supply chain",
            "order quantity",
            "warehouse",
            "replenishment",
        ],
        "env_id": "inventory",
        "factory": "k_llm_toc.envs.inventory_env:InventoryEnv",
        "description": "Inventory replenishment. Poisson demand, lead time, holding/stockout costs.",
        "is_multi_agent": False,
        "physics_notes": "Stochastic demand (Poisson). OR cost structure — not a full ERP simulator.",
    },
    {
        "keywords": ["scheduling", "job scheduling", "task allocation", "resource"],
        "env_id": "codegen",
        "codegen_hint": (
            "Build a gymnasium.Env for job scheduling. "
            "State: queue of waiting jobs (arrival time, duration, priority). "
            "Action: which job to schedule next (discrete). "
            "Reward: -total_waiting_time."
        ),
        "description": "Job/task scheduling optimization.",
        "is_multi_agent": False,
    },
    {
        "keywords": [
            "battery",
            "energy storage",
            "storage",
            "electricity price",
            "arbitrage",
            "buy low",
            "sell high",
        ],
        "env_id": "energy_storage",
        "factory": "k_llm_toc.envs.energy_storage_env:EnergyStorageEnv",
        "description": "Battery arbitrage with Li-ion SOC dynamics and daily price curve.",
        "is_multi_agent": False,
        "physics_notes": "Charge/discharge efficiencies; structured price curve + noise.",
    },
    {
        "keywords": ["smart grid", "renewable energy", "demand response", "microgrid", "grid balancing"],
        "env_id": "codegen",
        "codegen_hint": (
            "Build a gymnasium.Env for simplified smart-grid dispatch. "
            "State: net load, renewable forecast, storage SOC, wholesale price. "
            "Action: discrete dispatch levels. Reward: cost + reliability penalty."
        ),
        "description": "Smart grid / renewables dispatch (no bundled first-principles env).",
        "is_multi_agent": False,
        "physics_notes": "LLM-authored unless you install a domain-specific simulator.",
    },
    {
        "keywords": [
            "hvac",
            "temperature",
            "cooling",
            "heating",
            "building",
            "thermostat",
            "comfort",
        ],
        "env_id": "hvac",
        "factory": "k_llm_toc.envs.hvac_env:HVACEnv",
        "description": "HVAC control using Newton's law of cooling (lumped thermal model).",
        "is_multi_agent": False,
        "physics_notes": "First-order thermal ODE. Not EnergyPlus/TRNSYS.",
    },
    {
        "keywords": [
            "trading",
            "stock",
            "portfolio",
            "investment",
            "finance",
            "buy sell",
            "market",
        ],
        "env_id": "codegen",
        "codegen_hint": (
            "Build a gymnasium.Env for stock trading. "
            "State: last N closing prices (normalized), current position, cash. "
            "Action: buy / hold / sell (discrete: 3). "
            "Reward: change in portfolio value. "
            "Price: GBM simulation or user-provided CSV. Episode: 252 days."
        ),
        "description": "Stock trading / portfolio optimization.",
        "is_multi_agent": False,
        "real_world_proxy": "GBM price model. Not real market microstructure.",
    },
    {
        "keywords": [
            "medication",
            "dosing",
            "drug",
            "treatment",
            "clinical",
            "patient",
            "sepsis",
            "glucose",
            "insulin",
        ],
        "env_id": "codegen",
        "codegen_hint": (
            "Build a gymnasium.Env for medication dosing. "
            "State: patient vitals (heart rate, blood pressure, temperature, lab values). "
            "Action: medication dose level (discrete: 0=none, 1=low, 2=medium, 3=high). "
            "Reward: +1 per step patient is stable, -10 on adverse event. "
            "Transition: simplified PK/PD model (first-order absorption, linear elimination). "
            "Episode: 72 hours (hospital stay)."
        ),
        "description": "Clinical dosing / treatment policy optimization.",
        "is_multi_agent": False,
        "physics_notes": "Simplified PK/PD. Not validated for clinical use.",
        "safety_warning": (
            "This env is for RL research only. "
            "NEVER use the resulting policy for real clinical decisions."
        ),
    },
    {
        "keywords": ["irrigation", "crop", "farm", "water", "agriculture"],
        "env_id": "codegen",
        "codegen_hint": (
            "Build a gymnasium.Env for irrigation scheduling. "
            "State: soil moisture level, weather forecast (rain probability), crop growth stage. "
            "Action: irrigate / do not irrigate (binary). "
            "Reward: crop yield proxy - water cost. "
            "Physics: simple soil water balance model. Episode: 90 days (growing season)."
        ),
        "description": "Irrigation scheduling optimization.",
        "is_multi_agent": False,
    },
]
