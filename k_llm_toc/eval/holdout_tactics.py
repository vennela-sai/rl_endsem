from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch

from k_llm_toc.domains import registry as _registry  # noqa: F401
from k_llm_toc.domains.registry import get_domain
from k_llm_toc.eval.metrics import PacBoundResult, hoeffding_upper_bound, sdi_from_action_histograms
from k_llm_toc.rl.mappo import MAPPOAgentBundle
from k_llm_toc.safety.policy_sandbox import load_adversary_policy


@dataclass(frozen=True)
class HoldoutEvalConfig:
    domain_id: str = "posg_simple_adversary"
    domain_version: str = "1"
    checkpoint: Path = Path("checkpoints/mappo.pt")
    device: str = "cpu"
    seed: int = 0
    episodes: int = 20
    max_cycles: int = 25

    # Success/failure rule for "Goal Protection Rate" (GPR).
    # We treat an episode as failed if good team return < failure_threshold.
    good_team_failure_threshold: float = -5.0

    pac_delta: float = 0.05


@dataclass(frozen=True)
class EpisodeResult:
    ep: int
    good_return: float
    adv_return: float
    failed: bool
    adv_action_hist: list[int]  # length 5


def _run_episode(
    *,
    env,
    bundle: MAPPOAgentBundle,
    device: torch.device,
    seed: int,
    max_cycles: int,
    injected_adv_policy: Optional[Callable[[list[float], int, Any], int]] = None,
) -> EpisodeResult:
    obs, _ = env.reset(seed=seed)
    ep_good = 0.0
    ep_adv = 0.0
    adv_hist = np.zeros((5,), dtype=np.int64)
    rng = random.Random(seed)

    for t in range(max_cycles):
        with torch.no_grad():
            g0 = torch.tensor(obs["agent_0"], device=device, dtype=torch.float32)
            g1 = torch.tensor(obs["agent_1"], device=device, dtype=torch.float32)
            a0 = torch.tensor(obs["adversary_0"], device=device, dtype=torch.float32)
            ag0, _, _ = bundle.good_policy.sample(g0)
            ag1, _, _ = bundle.good_policy.sample(g1)
            if injected_adv_policy is None:
                aa0, _, _ = bundle.adv_policy.sample(a0)
                adv_action = int(aa0.item())
            else:
                adv_action = int(injected_adv_policy(obs["adversary_0"].tolist(), t, rng))

        actions = {"agent_0": int(ag0.item()), "agent_1": int(ag1.item()), "adversary_0": adv_action}
        adv_hist[adv_action] += 1
        obs, rewards, terms, truncs, _ = env.step(actions)
        ep_good += float(rewards["agent_0"]) + float(rewards["agent_1"])
        ep_adv += float(rewards["adversary_0"])
        if any(terms.values()) or any(truncs.values()):
            break

    return EpisodeResult(ep=seed, good_return=ep_good, adv_return=ep_adv, failed=False, adv_action_hist=adv_hist.tolist())


def evaluate_tactics_library(
    *,
    cfg: HoldoutEvalConfig,
    tactics: list[Path],
) -> dict[str, Any]:
    tactics = sorted({Path(p).resolve() for p in tactics if str(p).endswith(".py") and Path(p).is_file()})
    device = torch.device(cfg.device)
    bundle, _ = MAPPOAgentBundle.load(cfg.checkpoint, device=device)
    bundle.eval()

    dom = get_domain(cfg.domain_id, cfg.domain_version)
    env = dom.make_env(max_cycles=cfg.max_cycles)

    rng = random.Random(cfg.seed)

    per_tactic: list[dict[str, Any]] = []
    tactic_hists: list[np.ndarray] = []
    all_failed = 0
    all_eps = 0
    exploitability_scores: list[float] = []

    # Baseline adversary (learned) for regret proxy: compare adv_return under injected vs learned on same seed range.
    baseline_adv_returns: list[float] = []
    for i in range(cfg.episodes):
        ep = _run_episode(env=env, bundle=bundle, device=device, seed=cfg.seed + 10_000 + i, max_cycles=cfg.max_cycles)
        baseline_adv_returns.append(ep.adv_return)

    for tpath in tactics:
        code = tpath.read_text(encoding="utf-8")
        injected = load_adversary_policy(code)
        episodes: list[EpisodeResult] = []
        failures = 0
        good_returns = []
        adv_returns = []
        hist = np.zeros((5,), dtype=np.float64)

        for i in range(cfg.episodes):
            seed = cfg.seed + i
            ep = _run_episode(
                env=env,
                bundle=bundle,
                device=device,
                seed=seed,
                max_cycles=cfg.max_cycles,
                injected_adv_policy=injected,
            )
            failed = ep.good_return < cfg.good_team_failure_threshold
            failures += int(failed)
            good_returns.append(ep.good_return)
            adv_returns.append(ep.adv_return)
            hist += np.asarray(ep.adv_action_hist, dtype=np.float64)
            episodes.append(
                EpisodeResult(
                    ep=i,
                    good_return=ep.good_return,
                    adv_return=ep.adv_return,
                    failed=failed,
                    adv_action_hist=ep.adv_action_hist,
                )
            )

        hist = hist / max(1.0, float(hist.sum()))
        tactic_hists.append(hist)
        all_failed += failures
        all_eps += cfg.episodes

        # Regret/exploitability proxy: how much more adversary return vs baseline learned adversary.
        base = float(np.mean(baseline_adv_returns))
        adv_mean = float(np.mean(adv_returns))
        regret = adv_mean - base
        exploitability_scores.append(regret)

        per_tactic.append(
            {
                "tactic_file": str(tpath),
                "episodes": cfg.episodes,
                "failures": failures,
                "gpr": float(1.0 - failures / cfg.episodes),
                "good_return_mean": float(np.mean(good_returns)),
                "adv_return_mean": adv_mean,
                "adv_action_dist": hist.tolist(),
                "regret_proxy_vs_learned_adv": float(regret),
            }
        )

    zsc = float(np.mean([t["gpr"] for t in per_tactic])) if per_tactic else 0.0
    if len(tactic_hists) >= 2:
        sdi = float(sdi_from_action_histograms(tactic_hists))
    else:
        sdi = 0.0
    pac: PacBoundResult | None = None
    pac_skipped = False
    try:
        pac = hoeffding_upper_bound(failures=all_failed, n=max(1, all_eps), delta=cfg.pac_delta)
    except ValueError:
        pac_skipped = True

    return {
        "episodes_per_tactic": cfg.episodes,
        "n_tactics": len(tactics),
        "ZSC": zsc,
        "SDI_JSD_action_dist": sdi,
        "regret_proxy_mean": float(np.mean(exploitability_scores)) if exploitability_scores else 0.0,
        "regret_proxy_max": float(np.max(exploitability_scores)) if exploitability_scores else 0.0,
        "pac_bound": pac.__dict__ if pac else {"skipped": pac_skipped, "reason": "n<30_or_invalid"},
        "per_tactic": per_tactic,
    }

