"""
Universal domain adapter: raw observation channels → semantic concepts for LLM-facing views.

Provides an environment-agnostic schema so tactics / diagnostics can target
``proximity_sensor``-style names instead of opaque vector indices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SemanticChannel:
    """One raw slice of the observation vector mapped to a stable semantic id."""

    semantic_id: str
    human_label: str
    index_start: int
    index_end: int  # exclusive
    units: str = "normalized"
    domain_tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "semantic_id": self.semantic_id,
            "human_label": self.human_label,
            "index_start": self.index_start,
            "index_end": self.index_end,
            "units": self.units,
            "domain_tags": list(self.domain_tags),
        }


@dataclass
class DomainAdapter:
    """
    Maps environment-specific observations to a Universal Tactic Language (UTL) schema.

    The LLM should consume :meth:`to_llm_schema` / :meth:`semantic_feature_table`
    rather than raw ``obs[i]`` literals when possible.
    """

    env_family: str
    env_id: str | None
    channels: list[SemanticChannel] = field(default_factory=list)

    def register(self, ch: SemanticChannel) -> None:
        self.channels.append(ch)

    def to_llm_schema(self) -> dict[str, Any]:
        return {
            "env_family": self.env_family,
            "env_id": self.env_id,
            "semantic_channels": [c.to_dict() for c in self.channels],
            "utl_version": "kllm_utl_v1",
        }

    def semantic_feature_table(self) -> str:
        lines = [
            "| semantic_id | indices | label |",
            "|---|---:|---|",
        ]
        for c in self.channels:
            lines.append(f"| `{c.semantic_id}` | {c.index_start}:{c.index_end} | {c.human_label} |")
        return "\n".join(lines)

    @classmethod
    def from_feature_names(
        cls,
        *,
        env_family: str,
        env_id: str | None,
        feature_names: list[str],
        default_tag: str = "generic",
    ) -> DomainAdapter:
        """Heuristic 1:1 mapping: each scalar dim becomes its own semantic channel (snake_case id)."""
        ad = cls(env_family=env_family, env_id=env_id)
        for i, name in enumerate(feature_names):
            sid = name.strip().lower().replace(" ", "_").replace("-", "_") or f"dim_{i}"
            ad.register(
                SemanticChannel(
                    semantic_id=sid,
                    human_label=name,
                    index_start=i,
                    index_end=i + 1,
                    domain_tags=[default_tag],
                )
            )
        return ad


def mpe_adversary_adapter() -> DomainAdapter:
    """Example semantic layout aligned with MPE simple-adversary style obs (16-D adversary)."""
    ad = DomainAdapter(env_family="mpe", env_id="simple_adversary")
    # Illustrative grouping — adjust to match actual feature_names from wrapper.
    specs = [
        ("pos_x", "Agent X position", 0, 1, ["kinematics"]),
        ("pos_y", "Agent Y position", 1, 2, ["kinematics"]),
        ("vel_x", "Agent X velocity", 2, 3, ["kinematics"]),
        ("vel_y", "Agent Y velocity", 3, 4, ["kinematics"]),
        ("landmark_rel", "Relative landmark features", 4, 12, ["spatial"]),
        ("other_agent_rel", "Other-agent relative cues", 12, 16, ["social"]),
    ]
    for sid, label, a, b, tags in specs:
        ad.register(SemanticChannel(semantic_id=sid, human_label=label, index_start=a, index_end=b, domain_tags=tags))
    return ad
