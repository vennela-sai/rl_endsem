from __future__ import annotations

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Wizard / expert intake
# ---------------------------------------------------------------------------


class ObsField(BaseModel):
    name: str
    type: Literal["continuous", "discrete", "image"]
    low: float = -1.0
    high: float = 1.0
    n_values: int = 2


class ActionSpec(BaseModel):
    type: Literal["discrete", "continuous"]
    n: int = 2
    low: float = -1.0
    high: float = 1.0
    shape: list[int] = Field(default_factory=lambda: [1])


class WizardSpec(BaseModel):
    agent_description: str = Field(..., max_length=1000)
    observations: list[ObsField] = Field(..., min_length=1, max_length=50)
    actions: ActionSpec
    success_description: str = Field(..., max_length=500)
    failure_description: str = Field(..., max_length=500)
    episode_length: int = Field(..., ge=10, le=10000)
    # Wizard intake: at least two agents (multi-agent–first; use Expert mode for single-agent gym IDs).
    n_agents: int = Field(2, ge=2, le=10)
    agent_names: list[str] = Field(default_factory=list)
    dataset_upload_id: Optional[str] = None
    knowledge_sources: list[str] = Field(
        default_factory=lambda: ["wikipedia", "arxiv", "semantic_scholar", "github"],
        description="Level 3 retrieval: wikipedia, arxiv, semantic_scholar, github.",
    )
    pettingzoo_parallel_codegen: bool = Field(
        default=True,
        description=(
            "When true and n_agents>=2, after curated miss try LLM PettingZoo ParallelEnv "
            f"(MAPPO contract: agent_0/agent_1 obs dim 18, adversary_0 obs dim 16, Discrete(5) actions) "
            "before single Gymnasium.Env codegen."
        ),
    )

    @field_validator("knowledge_sources", mode="before")
    @classmethod
    def _normalize_knowledge_sources(cls, v: Any) -> list[str]:
        allowed = frozenset({"wikipedia", "arxiv", "semantic_scholar", "github"})
        default = ["wikipedia", "arxiv", "semantic_scholar", "github"]
        if v is None:
            return default
        if not isinstance(v, list):
            return default
        out = [str(x).strip().lower() for x in v if str(x).strip().lower() in allowed]
        return out or default


class ExpertSpec(BaseModel):
    mode: Literal["gym_id", "pz_id", "file_upload", "json_schema"]
    value: Union[str, dict[str, Any]]
    file_content: Optional[str] = None
    # Optional human context for Level-4 reward shaping (single-agent); improves LLM codegen vs env-id alone.
    goal_description: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="What “good” behavior means for this agent (success / safety / horizon).",
    )
    observation_description: Optional[str] = Field(
        default=None,
        max_length=1500,
        description="How to interpret observations (coordinates, angles, normalized ranges, etc.).",
    )
    action_description: Optional[str] = Field(
        default=None,
        max_length=1500,
        description="What each action dimension or discrete label does in this env.",
    )
    reward_shaping_intent: Optional[str] = Field(
        default=None,
        max_length=2000,
        description=(
            "What the additive reward_fn bonus should encourage or penalize (dense shaping only; "
            "do not contradict Gymnasium termination/truncation)."
        ),
    )


class JobSpec(BaseModel):
    mode: Literal["wizard", "expert"]
    wizard_spec: Optional[WizardSpec] = None
    expert_spec: Optional[ExpertSpec] = None
    profile: str = "offline_train"
    custom_hyperparams: dict[str, Any] = Field(default_factory=dict)
    # Certification / post-train PAC eval (optional; see Build → Expert)
    cert_min_consecutive_eval_success: Optional[int] = Field(
        default=None,
        ge=0,
        le=5000,
        description="Require this many consecutive successful held-out eval episodes for a strong cert; 0 disables.",
    )
    n_eval_episodes: Optional[int] = Field(
        default=None,
        ge=1,
        le=10_000,
        description="Post-train evaluation episode count for PAC block (default 30 in worker).",
    )
    failure_threshold: Optional[float] = Field(
        default=None,
        description="Episode fails PAC if return < this (expert). Leave unset for env-specific defaults (e.g. FrozenLake→1).",
    )
    red_team_obs_noise_std: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description=(
            "Single-agent Gymnasium: extra held-out eval with Gaussian obs noise (σ). "
            "0 or unset = off. Classic control has no second agent; this is the supported in-loop stress test."
        ),
    )
    # After single-agent Gym pipeline: optional MAPPO on a registered MARL domain (adversary + MPE geometry).
    robustness_mappo_env_steps: Optional[int] = Field(
        default=None,
        ge=0,
        le=5_000_000,
        description=(
            "If >0 and primary env is single-agent: run a second MAPPO training segment on "
            "``robustness_mappo_domain_id`` (default posg_simple_adversary). No weight transfer from the Gym checkpoint."
        ),
    )
    robustness_mappo_domain_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Registered domain id for follow-up MAPPO (e.g. posg_simple_adversary).",
    )
    robustness_mappo_domain_version: Optional[str] = Field(
        default=None,
        max_length=32,
        description="Domain version string, default 1.",
    )
    # Human-declared statistical constraints (logged to metadata.json; not model-invented)
    human_delta: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    human_epsilon: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    expected_synthesis_fingerprint: Optional[str] = Field(
        default=None,
        description="If set, mismatch with observed synthesis_fingerprint marks experimental path.",
    )

    @model_validator(mode="after")
    def _require_spec(self) -> JobSpec:
        if self.mode == "wizard" and self.wizard_spec is None:
            raise ValueError("wizard_spec is required when mode is wizard")
        if self.mode == "expert" and self.expert_spec is None:
            raise ValueError("expert_spec is required when mode is expert")
        return self


# ---------------------------------------------------------------------------
# Structured env upload (JSON schema) — shared with upload API
# ---------------------------------------------------------------------------


class EnvSchema(BaseModel):
    obs_space: dict[str, Any]
    act_space: dict[str, Any]
    reward_fn_description: str = Field(..., max_length=500)
    episode_length: int = Field(..., ge=10, le=10000)
    num_agents: int = Field(default=1, ge=1, le=64)
    agent_names: list[str] = Field(default_factory=list)
    env_name: str = Field(..., min_length=1, max_length=128)

    @field_validator("reward_fn_description")
    @classmethod
    def strip_reward(cls, v: str) -> str:
        return v.strip()

    @model_validator(mode="after")
    def agents_when_multi(self) -> EnvSchema:
        if self.num_agents > 1 and len(self.agent_names) < self.num_agents:
            raise ValueError("agent_names length must be >= num_agents when num_agents > 1")
        return self


class VisionTaskSpec(BaseModel):
    task: Literal["classification", "detection"] = "classification"
    reward_shaping: str = ""
    episode_length: int = Field(default=50, ge=1, le=10_000)


# ---------------------------------------------------------------------------
# Validation / API envelopes
# ---------------------------------------------------------------------------


class ValidationResult(BaseModel):
    valid: bool
    ast_errors: list[str] = Field(default_factory=list)
    runtime_test_passed: bool = False
    error: Optional[str] = None


class EnvHandleModel(BaseModel):
    """Serializable subset of an EnvHandle (no callables)."""

    source: Literal["wizard_generated", "gym_registry", "pz_registry", "user_uploaded", "schema_generated"]
    obs_dim: int
    act_dim: int
    feature_names: list[str]
    generated_code: Optional[str] = None
    env_id: Optional[str] = None
    num_agents: int = 1
