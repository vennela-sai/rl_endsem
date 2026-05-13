"""
Build a detailed academic PowerPoint for K-LLM-TOC (minimum 23 body slides + title).

Content: inner loop vs outer loop, MARL MAPPO, PPO, RAG, Captum, curriculum injection,
GPR, SDI, PAC — all explained technically. No file names, paths, or code filenames in slide text.

Requires: pip install python-pptx

Usage:
  python scripts/build_k_llm_toc_presentation.py --out report/K_LLM_TOC_Full.pptx
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _add_bullets(slide, title: str, bullets: list[str]) -> None:
    slide.shapes.title.text = title
    body = slide.placeholders[1]
    tf = body.text_frame
    tf.clear()
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = b
        p.level = 0


def main() -> None:
    try:
        from pptx import Presentation  # type: ignore[import-untyped]
    except ImportError as e:  # pragma: no cover
        raise SystemExit("Install python-pptx: pip install python-pptx") from e

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("report") / "K_LLM_TOC_Full.pptx")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    prs = Presentation()
    title_layout = prs.slide_layouts[0]
    bullet_layout = prs.slide_layouts[1]

    # --- Slide 1: Title ---
    s = prs.slides.add_slide(title_layout)
    s.shapes.title.text = "K-LLM-TOC: Knowledge-Driven LLM Curriculum for Robust MARL"
    s.placeholders[1].text = (
        "A bi-level architecture coupling reinforcement learning (inner loop) with a large-language-model "
        "semantic curriculum (outer loop), extended with open retrieval and saliency-guided attribution.\n\n"
        "This deck explains how cooperative agents are trained and how adversarial stress is synthesized, "
        "validated, and measured — without relying on opaque single-loop training alone."
    )

    # Each tuple: (slide_title, bullet_strings) — 23+ slides after title
    deck: list[tuple[str, list[str]]] = [
        (
            "Roadmap (how to read this deck)",
            [
                "Part A — Problem and MDP: states, actions, rewards, transitions, asymmetry.",
                "Part B — Inner loop: how RL agents (good team + adversary) are updated from experience.",
                "Part C — Outer loop: how an LLM curriculum proposes new stressors and shaping.",
                "Part D — Bridge: neural attribution to semantic retrieval and back into code generation.",
                "Part E — Proof layer: goal protection, diversity of adversary behavior, statistical risk bounds.",
                "Part F — Scope, limitations, and what counts as evidence of robustness.",
            ],
        ),
        (
            "Problem: brittle multi-agent policies under unseen tactics",
            [
                "Standard MARL often trains against a fixed or narrow distribution of opponents.",
                "At deployment, adversaries or environmental edge cases may differ from training — zero-shot gaps appear.",
                "We need a principled way to stress the team while keeping stressors auditable and revisable.",
                "K-LLM-TOC treats curriculum generation as a first-class outer process, not an afterthought.",
            ],
        ),
        (
            "MDP view — cooperative team vs adversary (MARL track)",
            [
                "State: each agent observes a vector; good agents see strictly more task-relevant structure than the adversary (information asymmetry).",
                "Action: discrete joint control each timestep; all agents act in parallel (synchronous multi-agent step).",
                "Reward: environment-defined team returns for good agents and adversary; shaping bonuses may be added only where the interface allows additive bonuses.",
                "Transition: physics-like motion in a continuous 2-D workspace with termination when horizons or success rules fire.",
            ],
        ),
        (
            "MDP view — single-agent track (same architecture, different inner algorithm)",
            [
                "State: single vector observation from a standard control or navigation benchmark.",
                "Action: discrete or continuous, depending on the resolved environment interface.",
                "Reward: native sparse or dense return; outer loop may supply additive shaping aligned with user intent.",
                "Transition: standard Markov dynamics; outer loop does not replace termination logic.",
            ],
        ),
        (
            "Inner loop — what it is (technical definition)",
            [
                "The inner loop is any procedure that improves numeric policies from trajectories: collect rollouts, estimate advantages, apply a trust-region or clipped policy update.",
                "In MARL here, two cooperative agents share the same good-policy parameterization while a separate head models the adversary when it is trainable.",
                "In single-agent mode, one policy and one value function are trained with the same family of updates.",
                "The inner loop never invents tactics in language — it only reacts to numeric rewards and observations.",
            ],
        ),
        (
            "Inner loop — MAPPO-style multi-agent training (mechanics)",
            [
                "Rollouts fill per-role buffers: each timestep stores observation, global state embedding, action, log-probability, reward, value estimate, and done flag.",
                "Generalized advantage estimation backs up returns along partial trajectories inside each rollout window.",
                "Good agents' samples are aggregated so one shared policy sees both teammates' transitions.",
                "Centralized critics consume a concatenation of all agents' observations so value estimates are team-aware.",
            ],
        ),
        (
            "Inner loop — PPO update (clipped surrogate, stability)",
            [
                "Policy loss compares new versus old action probabilities with a clip to prevent destructively large steps.",
                "Value loss regresses predicted returns to targets built from advantages and bootstrap from the last value.",
                "Entropy bonus encourages exploration; approximate KL summaries help detect overly aggressive updates.",
                "Multiple epochs over shuffled minibatches reuse the same rollout data before the environment advances further.",
            ],
        ),
        (
            "Inner loop — adversary: learned vs curriculum-fixed",
            [
                "When the adversary is trainable, its head receives gradients from adversary rewards through the same PPO machinery.",
                "After outer-loop injection, the adversary may be replaced by a deterministic scripted policy compiled from generated code; good agents continue training against that fixed stressor.",
                "Freezing the adversary turns the problem into robustification of the team against a known functional opponent.",
                "Switching between learned and scripted modes is how the system encodes curriculum phases without relabeling the environment API.",
            ],
        ),
        (
            "Outer loop — what it is (semantic curriculum)",
            [
                "The outer loop is anything that proposes new executable structure the inner loop did not derive from gradients alone: new opponent logic or additive reward shaping.",
                "A large language model reads constraints and emits a single callable artifact (adversary policy or shaping function).",
                "That artifact is validated in a restricted execution environment, then wired into training or evaluation.",
                "The outer loop closes when measured robustness or certification criteria stabilize or when budgets are exhausted.",
            ],
        ),
        (
            "Outer loop — how the LLM writes RL-facing code",
            [
                "The model is prompted with environment constraints, legal observation indices, and optional expert natural-language intent.",
                "For multi-agent, the contract is a pure function mapping adversary observation, timestep, and a seeded random number generator to an integer action.",
                "For single-agent, the contract is a bonus mapping current observation, action, successor observation, and step index to a scalar.",
                "Temperature and determinism flags trade exploration in synthesis against repeatability for grading and ablations.",
            ],
        ),
        (
            "Outer loop — open retrieval (RAG) as knowledge grounding",
            [
                "Retrieval supplies short evidence passages from encyclopedic and archival sources to ground tactics in widely shared human priors.",
                "Search seeds are derived from bottleneck features and text templates so queries are tied to observed failure modes rather than generic prompts.",
                "Retrieved text is fused into the constraint block the LLM must respect, reducing hallucinated mechanics that violate observation bounds.",
                "RAG does not replace simulation — it narrows the hypothesis space before code is tested in the real simulator.",
            ],
        ),
        (
            "Bridge — Captum-style saliency to semantic queries",
            [
                "Integrated gradients attribute which input dimensions most influence the good policy's decision margin.",
                "High-magnitude features become lexical hints for retrieval (e.g., relative velocity channels map to pursuit vocabulary).",
                "The bridge is the explicit pipeline from tensor space to token space; without it, the LLM would be unconstrained by what the network actually uses.",
                "Attribution is recomputed as policies shift so each curriculum round reacts to the current weakness surface.",
            ],
        ),
        (
            "Bridge — end-to-end information flow",
            [
                "Rollouts expose states where the team underperforms or entropy stagnates — triggers for diagnosis.",
                "Attribution highlights channels; retrieval expands them into tactical prose; the LLM compiles prose into code.",
                "Validated code alters either opponent behavior or reward landscape; inner loop data distributions shift accordingly.",
                "Thus the outer loop is not independent storytelling — it is closed by measurable distributional change in rollouts.",
            ],
        ),
        (
            "Validation — why a sandbox gate exists",
            [
                "Generated code is executed only after static checks and small probe calls with bounded tensors.",
                "Disallowed constructs and out-of-range actions are rejected before any long training run consumes budget.",
                "Failures return structured errors back into optional retry prompts so the model can revise.",
                "This gate is what makes curriculum injection safe enough for automated studio jobs.",
            ],
        ),
        (
            "Injection — how challenger code becomes training pressure",
            [
                "Once validated, adversary logic is loaded as a callable used at every adversary decision during rollouts.",
                "A persistent manifest records a stable tactic identifier derived from a cryptographic hash of the accepted source text.",
                "Single-agent shaping is wrapped so base dynamics and termination remain authoritative.",
                "Multi-round jobs may chain several outer iterations, each continuing from the latest inner checkpoint.",
            ],
        ),
        (
            "Logging — tying metrics to curriculum context",
            [
                "Each training record can carry phase labels, injection round indices, and tactic identifiers when the outer loop is active.",
                "Per-rollout histograms count adversary actions so empirical action distributions can be compared across tactics.",
                "Per-episode goal protection flags mark whether the cooperative return met a declared scalar survival threshold.",
                "Dashboards aggregate only fields that actually appeared in logs — absent fields are not fabricated.",
            ],
        ),
        (
            "Metric — Goal Protection Rate (GPR)",
            [
                "Define the cooperative episode return as the sum of good agents' rewards over the episode.",
                "Declare a scalar failure threshold; an episode fails protection if the sum falls strictly below it.",
                "GPR is the empirical frequency of non-failure episodes; it can be averaged globally or per tactic context.",
                "Threshold choice is part of the problem contract and should be stated whenever GPR is reported.",
            ],
        ),
        (
            "Metric — Strategic Diversity Index (SDI) via action histograms",
            [
                "For each tactic context, normalize accumulated adversary action counts into a probability vector.",
                "When at least two comparable vectors exist (same action cardinality), pairwise Jensen–Shannon divergences are averaged.",
                "Higher SDI means injected tactics explore meaningfully different action modes, not trivial renamings.",
                "If only one tactic has been logged, SDI is undefined — reporting silence is preferable to inventing a number.",
            ],
        ),
        (
            "Metric — PAC-style failure reporting",
            [
                "Held-out rollouts estimate an empirical failure rate against declared success rules.",
                "A Hoeffding-style upper confidence term quantifies how pessimistic the true failure rate might be given finite samples.",
                "This is statistical evidence, not a physical safety certificate, but it gives reviewers a conservative risk readout.",
                "Optional extra stress blocks (e.g., noisy observations) add a second empirical column without changing the inner optimizer.",
            ],
        ),
        (
            "Inner vs outer — responsibility split (summary table in prose)",
            [
                "Inner loop: credit assignment, exploration–exploitation, representation of value under the current code and dynamics.",
                "Outer loop: hypothesis generation about what might break the team, expressed as code or shaping, grounded by retrieval and saliency.",
                "Neither replaces the other: inner alone misses novel semantics; outer alone never integrates gradients across millions of steps.",
                "Together they instantiate LLM-TOC as an operational training system rather than a diagram-only idea.",
            ],
        ),
        (
            "Building good RL agents under this architecture",
            [
                "Good agents start from random or warm-started policies and improve only through on-policy or near-on-policy data under the current adversary or environment.",
                "Centralized critics and teammate aggregation encode coordination inductive bias appropriate for small-team continuous pursuit tasks.",
                "Optional elastic consolidation penalties can mitigate catastrophic forgetting when continuing from earlier checkpoints after curriculum shifts.",
                "Success is judged not only by average return but by protection rate and PAC summaries under held-out stress.",
            ],
        ),
        (
            "Building adversarial stress under this architecture",
            [
                "Early training may co-train a learned adversary so gradients shape a competent opponent.",
                "Later, scripted adversaries from the outer loop impose interpretable tactical pressure traceable to a tactic identifier.",
                "Histogram logging makes the adversary's empirical policy visible rather than hiding inside opaque logits.",
                "Regret-like proxies can compare injected adversaries to the learned baseline on matched seeds for narrative analysis.",
            ],
        ),
        (
            "Conceptual link — theory of mind and asymmetry",
            [
                "Good agents effectively possess privileged goal information in their observations; the adversary does not.",
                "The LLM outer loop approximates a theory-of-mind actor: it must infer stress that hurts agents who know more than it can see from raw vectors alone.",
                "Language is the natural medium for that inference because tactics are historically documented in text.",
                "The architecture therefore aligns computational roles with informational roles rather than bolting an LLM on post hoc.",
            ],
        ),
        (
            "Ablations reviewers should expect",
            [
                "Retrieval off versus on: does grounding reduce invalid or out-of-bounds generated tactics?",
                "Learned adversary only versus scripted curriculum rounds: does outer injection change GPR or action diversity?",
                "Single-agent shaping only versus MARL follow-up phase: does geometry shift require separate training (no weight transfer)?",
                "Threshold sensitivity for goal protection: show how fragile conclusions are to the declared scalar contract.",
            ],
        ),
        (
            "Limitations (state honestly in defense and grading)",
            [
                "Scalar goal protection is not a full geometric predicate of physical task success unless the simulator exposes such predicates.",
                "LLM synthesis quality depends on model capability, rate limits, and prompt coverage — failures must be logged, not hidden.",
                "Statistical PAC statements do not certify real-world safety; they bound empirical failure under the declared evaluation protocol.",
                "Computational budgets cap how many outer rounds can be explored compared to massive inner-only training.",
            ],
        ),
        (
            "Conclusions — what K-LLM-TOC contributes",
            [
                "A concrete, repeatable coupling: numeric RL inner loop plus grounded LLM outer loop with attribution and retrieval.",
                "Measurable curriculum analytics: goal protection, action-distribution diversity, and PAC-style summaries tied to tactic context.",
                "A single studio narrative that covers both cooperative MARL and single-agent control under one methodological umbrella.",
                "Future work: tighter physical success predicates per domain, richer tactic libraries, and PAC-Bayes style bounds where data supports them.",
            ],
        ),
    ]

    for title, bullets in deck:
        slide = prs.slides.add_slide(bullet_layout)
        _add_bullets(slide, title, bullets)

    prs.save(str(args.out))
    n = len(prs.slides)
    print(f"Wrote {args.out.resolve()} with {n} slides (minimum 23 body slides requested; title + {len(deck)} = {n}).")


if __name__ == "__main__":
    main()
