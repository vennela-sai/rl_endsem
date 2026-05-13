from __future__ import annotations

from k_llm_toc.envs.env_router import EnvRouter


def test_route_cartpole() -> None:
    r = EnvRouter()
    h = r.route({"template_id": "gymnasium_env", "env_id": "CartPole-v1"})
    assert h.env_type == "gymnasium"
    assert h.env_id == "CartPole-v1"
