from __future__ import annotations

from k_llm_toc.envs.curated_env_library import CURATED_CATALOG, match_curated_env


def test_self_driving_matches_highway() -> None:
    e = match_curated_env("I want a self-driving car that navigates a highway")
    assert e is not None
    assert e.env_id is not None
    assert "highway" in e.env_id


def test_traffic_light_matches_internal() -> None:
    e = match_curated_env("traffic light controller to reduce queue at intersection")
    assert e is not None
    assert e.env_id == "traffic_signal_queue_sim"


def test_robotic_arm_matches_internal_planar_arm() -> None:
    e = match_curated_env("a robotic arm that reaches a target position")
    assert e is not None
    assert e.env_id is not None
    assert e.env_id == "robotic_arm"


def test_cartpole_matches() -> None:
    e = match_curated_env("balance a pole on a cart")
    assert e is not None
    assert e.env_id == "CartPole-v1"


def test_unknown_domain_returns_none_or_hint() -> None:
    # Avoid substrings of curated keywords (e.g. "supply chain" matches inventory).
    e = match_curated_env(
        "optimize crystallography lattice defects under neutron bombardment K9ZM_CURATED_NONE_TEST"
    )
    assert e is None or e.env_id is None


def test_secondary_keyword_match() -> None:
    e = match_curated_env("I want to control a car on a road")
    assert e is not None
    assert e.env_id is not None


def test_feature_names_provided() -> None:
    e = match_curated_env("autonomous driving agent for highway")
    assert e is not None
    assert len(e.obs_feature_names) > 0


def test_all_catalog_entries_have_required_fields() -> None:
    for entry in CURATED_CATALOG:
        assert entry.keywords, f"Empty keywords: {entry}"
        assert entry.domain, f"Missing domain: {entry}"
        assert entry.obs_feature_names, f"Empty feature names: {entry}"
        assert entry.min_episode_length <= entry.max_episode_length
