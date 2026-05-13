"""Register first-party K-LLM-TOC environments with Gymnasium (used by training + preflight)."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_DONE = False

_INTERNAL_SPECS: tuple[tuple[str, str], ...] = (
    ("traffic_signal_queue_sim", "k_llm_toc.studio.traffic_env:TrafficSignalQueueEnv"),
    ("hvac", "k_llm_toc.envs.hvac_env:HVACEnv"),
    ("energy_storage", "k_llm_toc.envs.energy_storage_env:EnergyStorageEnv"),
    ("inventory", "k_llm_toc.envs.inventory_env:InventoryEnv"),
    ("robotic_arm", "k_llm_toc.envs.robotic_arm_env:RoboticArmEnv"),
    ("drone_hover", "k_llm_toc.envs.drone_hover_env:DroneHoverEnv"),
)


def ensure_internal_envs_registered() -> None:
    global _DONE
    if _DONE:
        return
    import gymnasium as gym

    for env_id, entry_point in _INTERNAL_SPECS:
        if env_id not in gym.registry:
            try:
                gym.register(id=env_id, entry_point=entry_point)
            except Exception as e:  # noqa: BLE001
                logger.warning("Could not register env %s: %s", env_id, e)
    _DONE = True
