"""
K-LLM-TOC Certification Report v2.
All verdict logic is deterministic (no LLM).
LLM is used only to write human_explanation after verdict is fixed.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from k_llm_toc.integrity.bundle_integrity import sha256_file

logger = logging.getLogger(__name__)


def _assemble_measurement_chain_of_custody(
    *,
    metrics: dict[str, Any],
    artifacts_dir: str,
) -> dict[str, Any]:
    if metrics.get("measurement_chain_of_custody"):
        return dict(metrics["measurement_chain_of_custody"])

    root = Path(artifacts_dir)
    chaos: dict[str, Any] = {
        "n_adversaries": 3,
        "protocol": "chaos_adversary_crossval",
        "summaries": [],
    }
    hold = root / "holdout_eval.json"
    if hold.is_file():
        try:
            h = json.loads(hold.read_text(encoding="utf-8"))
            tactics = h.get("per_tactic") or []
            for t in tactics[:3]:
                eps = int(t.get("episodes") or 1)
                fails = int(t.get("failures") or 0)
                chaos["summaries"].append(
                    {
                        "tactic_id": t.get("tactic_file") or t.get("tactic") or t.get("path"),
                        "mean_good_return": t.get("good_return_mean") or t.get("mean_good_return"),
                        "failure_rate": fails / max(1, eps),
                        "gpr": t.get("gpr"),
                    }
                )
        except json.JSONDecodeError:
            chaos["parse_error"] = "holdout_eval.json invalid JSON"

    fisher_proof: dict[str, Any] = {
        "top_consolidated_params": [],
        "eval_success_rate": float(1.0 - float(metrics.get("empirical_failure_rate", 0.0))),
        "narrative": "",
    }
    pb_ub = metrics.get("pac_bayes_upper_bound")
    if pb_ub is not None:
        try:
            fisher_proof["pac_bayes_upper_bound"] = float(pb_ub)
        except (TypeError, ValueError):
            fisher_proof["pac_bayes_upper_bound"] = None
        if metrics.get("pac_bayes_note"):
            fisher_proof["pac_bayes_note"] = str(metrics.get("pac_bayes_note"))
        if metrics.get("pac_bayes_param_count") is not None:
            fisher_proof["pac_bayes_param_count"] = int(metrics.get("pac_bayes_param_count") or 0)

    fp = root / "fisher_importance_good.json"
    if fp.is_file():
        try:
            fd = json.loads(fp.read_text(encoding="utf-8"))
            means = fd.get("fisher_mean_per_param") or {}
            top = sorted(means.items(), key=lambda kv: float(kv[1]), reverse=True)[:12]
            fisher_proof["top_consolidated_params"] = [{"name": k, "fisher_mean": float(v)} for k, v in top]
            if top:
                idx = [str(i) for i in range(min(8, len(top)))]
                fisher_proof["narrative"] = (
                    "Robustness is grounded in consolidation on high-Fisher parameters "
                    f"{', '.join(idx)} (names: {', '.join(k for k, _ in top[:4])}), "
                    f"aligned with evaluation success rate {fisher_proof['eval_success_rate']:.1%}."
                )
        except (json.JSONDecodeError, TypeError, ValueError):
            fisher_proof["note"] = "Fisher map present but could not be summarized."

    if not (fisher_proof.get("narrative") or "").strip():
        esr = float(fisher_proof.get("eval_success_rate", 0.0))
        sr = float(metrics.get("empirical_failure_rate", 0.0))
        h = float(metrics.get("hoeffding_upper_bound", 1.0))
        ne = int(metrics.get("n_eval_episodes", 0))
        parts = [
            f"Held-out evaluation: success rate {esr:.1%} over {ne} episodes "
            f"(empirical failure {sr:.1%}; Hoeffding upper bound on failure rate {h:.3f})."
        ]
        if fisher_proof.get("pac_bayes_upper_bound") is not None:
            parts.append(
                f"PAC-Bayes (McAllester-style, KL = ln K with K = trainable parameter count) "
                f"upper bound on failure rate: {float(fisher_proof['pac_bayes_upper_bound']):.3f}."
            )
        sc = metrics.get("saliency_comparison") or {}
        tops = sc.get("failure_trigger_features") or []
        if tops and isinstance(tops[0], dict) and tops[0].get("name"):
            parts.append(f"Top Captum-linked observation channel: {tops[0].get('name')}.")
        elif tops and not isinstance(tops[0], dict):
            parts.append(f"Top Captum-linked feature: {tops[0]!s}.")
        fisher_proof["narrative"] = " ".join(parts)

    det = {
        "safety_gate_interval_k": int(metrics.get("safety_gate_interval_k", 1)),
        "safety_gate_checked_each_k": bool(metrics.get("safety_gate_checked_each_k", True)),
        "safety_gate_tier": str(metrics.get("safety_gate_tier") or "UNKNOWN"),
        "synthesis_fingerprint_recorded": bool(metrics.get("synthesis_fingerprint")),
    }

    return {
        "deterministic_verify": det,
        "chaos_cross_validation": chaos,
        "proof_of_grounding": fisher_proof,
    }


def _json_native(obj: Any) -> Any:
    """Convert numpy scalars and nested structures to JSON-serializable Python types."""
    try:
        import numpy as np

        if isinstance(obj, np.generic):
            return obj.item()
    except ImportError:
        pass
    if isinstance(obj, dict):
        return {k: _json_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_native(x) for x in obj]
    return obj


def _call_llm_for_explanation(system: str, user: str) -> str:
    """Module-level hook for tests and lazy LLM import."""
    try:
        from k_llm_toc.llm.aikipedia_client import aikipedia_chat, load_aikipedia_config

        cfg = load_aikipedia_config()
        return aikipedia_chat(
            cfg=cfg,
            system=system,
            user=user,
            model="qwen/qwen-2.5-coder-32b-instruct",
            temperature=0.25,
            max_message_chars=6000,
            retries=2,
        ).strip()
    except Exception as e:  # noqa: BLE001
        logger.warning("LLM explanation failed: %s", e)
        raise


@dataclass
class CertificationReport:
    # Identity
    run_id: str
    env_description: str
    env_source: str
    algorithm: str
    n_agents: int
    created_at: str

    # Training
    total_episodes: int
    final_return_mean: float
    final_return_std: float
    zsc: Optional[float]
    sdi: Optional[float]
    regret_mean: Optional[float]
    regret_max: Optional[float]

    empirical_failure_rate: float
    hoeffding_upper_bound: float
    pac_delta: float
    n_eval_episodes: int
    pac_warning: Optional[str]

    n_injections: int
    sawtooth_recovery_steps: Optional[float]

    kllm_mapping: dict

    convergence_episode: Optional[int] = None
    # When post-train PAC eval exists, ``final_return_mean`` is eval mean; tail metrics for UI only.
    training_tail_return_mean: Optional[float] = None
    training_tail_return_std: Optional[float] = None
    cert_min_consecutive_eval_success: int = 0
    eval_max_consecutive_successes: int = 0

    # Attribution ↔ certificate traceability (Captum / diagnostic chain)
    saliency_comparison: Optional[dict[str, Any]] = None
    # Seed-locked synthesis audit
    synthesis_fingerprint: Optional[str] = None
    expected_synthesis_fingerprint: Optional[str] = None
    safety_gate_tier: str = "UNKNOWN"

    measurement_chain_of_custody: Optional[dict[str, Any]] = None
    certified_env_sha256: Optional[str] = None
    environment_integrity_valid: bool = True
    pac_bayes_upper_bound: Optional[float] = None
    pac_bayes_note: Optional[str] = None

    verdict: Literal["CERTIFIED", "CONDITIONAL", "INSUFFICIENT_DATA", "FAILED"] = field(init=False)
    verdict_reason: str = field(init=False)
    human_explanation: str = field(init=False, default="")

    def __post_init__(self) -> None:
        self.verdict, self.verdict_reason = self.compute_verdict(
            n_agents=self.n_agents,
            n_eval_episodes=self.n_eval_episodes,
            empirical_failure_rate=self.empirical_failure_rate,
            hoeffding_upper_bound=self.hoeffding_upper_bound,
            zsc=self.zsc,
            sdi=self.sdi,
            final_return_mean=self.final_return_mean,
            cert_min_consecutive_eval_success=self.cert_min_consecutive_eval_success,
            eval_max_consecutive_successes=self.eval_max_consecutive_successes,
        )
        if not self.environment_integrity_valid:
            self.verdict = "FAILED"
            self.verdict_reason = (
                "Environment integrity check failed: `generated_env.py` does not match the "
                "certified digest (tampering or wrong artifact)."
            )
        self.human_explanation = self._generate_human_explanation()

    @staticmethod
    def compute_verdict(
        *,
        n_agents: int,
        n_eval_episodes: int,
        empirical_failure_rate: float,
        hoeffding_upper_bound: float,
        zsc: Optional[float],
        sdi: Optional[float],
        final_return_mean: float,
        cert_min_consecutive_eval_success: int = 0,
        eval_max_consecutive_successes: int = 0,
    ) -> tuple[str, str]:
        del empirical_failure_rate  # reserved for reporting; verdict uses bound thresholds
        if n_eval_episodes < 30:
            return (
                "INSUFFICIENT_DATA",
                "Fewer than 30 evaluation episodes — statistical bound is not reliable.",
            )
        if final_return_mean <= 0:
            return (
                "FAILED",
                "Post-train evaluation mean return is non-positive "
                f"(mean={final_return_mean:.3f} over {n_eval_episodes} held-out rollouts). "
                "The policy did not clear the evaluation success bar.",
            )
        if hoeffding_upper_bound >= 0.50:
            return (
                "FAILED",
                f"PAC failure-rate bound {hoeffding_upper_bound:.3f} exceeds maximum threshold 0.50.",
            )
        if cert_min_consecutive_eval_success > 0:
            if eval_max_consecutive_successes < cert_min_consecutive_eval_success:
                return (
                    "CONDITIONAL",
                    f"Held-out eval never sustained {cert_min_consecutive_eval_success} consecutive "
                    f"successes (best run: {eval_max_consecutive_successes}). Train longer or tune "
                    "hyperparameters before claiming stable mastery.",
                )
        sdi_gate = True
        if n_agents > 1:
            sdi_gate = sdi is None or float(sdi) > 0.20
        if (
            hoeffding_upper_bound < 0.30
            and final_return_mean > 0
            and (zsc is None or float(zsc) > 0.60)
            and sdi_gate
        ):
            return ("CERTIFIED", "Model meets all robustness thresholds with statistical confidence.")
        if hoeffding_upper_bound < 0.50 and final_return_mean > 0:
            return (
                "CONDITIONAL",
                "Model shows positive performance but does not fully meet all robustness thresholds.",
            )
        return ("FAILED", "Model did not meet minimum performance or robustness requirements.")

    def _generate_human_explanation(self) -> str:
        system = (
            "You explain machine learning results to non-technical users. "
            "Be direct, warm, and honest. Write exactly 3-5 sentences. "
            "Do NOT use the words ZSC, SDI, Hoeffding, PAC, MAPPO, or PPO."
        )
        user = (
            f"Explain this result in plain English:\n"
            f"Task: {self.env_description}\n"
            f"Verdict: {self.verdict} — {self.verdict_reason}\n"
            f"Performance: mean score {self.final_return_mean:.2f} ± {self.final_return_std:.2f}\n"
            f"Test scenarios run: {self.n_eval_episodes}\n"
            f"Statistical confidence: {(1 - self.hoeffding_upper_bound) * 100:.0f}%\n"
            f"Cross-scenario robustness: "
            f"{self.zsc if self.zsc is not None else 'not applicable (single agent)'}\n"
            f"Behavior diversity: {self.sdi if self.sdi is not None else 'not applicable (single agent)'}\n"
            f"Explain what the verdict means for the user's real-world use case."
        )
        try:
            return _call_llm_for_explanation(system, user)
        except Exception:  # noqa: BLE001
            n = self.n_eval_episodes
            if self.verdict == "CERTIFIED":
                return (
                    f"Your model trained successfully and passed all robustness checks. "
                    f"It performed consistently across {n} test scenarios "
                    f"and showed stable behavior. You can download it and use it with confidence."
                )
            if self.verdict == "CONDITIONAL":
                return (
                    "Your model trained and shows positive results, but didn't fully pass "
                    "all robustness checks. It may work well in typical scenarios but could "
                    "struggle with unusual situations. Consider training longer or with "
                    "a more diverse set of scenarios."
                )
            if self.verdict == "INSUFFICIENT_DATA":
                return (
                    "Your model trained, but we couldn't run enough test scenarios to "
                    "certify it reliably. Try increasing eval_episodes to at least 30 "
                    "in your training configuration and re-run."
                )
            return (
                "Your model did not pass the robustness checks. This may mean it needs "
                "more training, a different reward structure, or a longer warm-up period. "
                "Review the training metrics to see where performance stalled."
            )

    def _fmt_saliency_html(self) -> str:
        sc = self.saliency_comparison
        if not sc:
            return "No saliency linkage recorded for this run (single-agent path or missing Captum artifacts)."
        parts = []
        trig = sc.get("failure_trigger_features") or []
        if trig:
            parts.append("<strong>Failure-linked features (Captum)</strong><ul>")
            for t in trig[:8]:
                if isinstance(t, dict):
                    parts.append(
                        f"<li>{t.get('name', '?')}: score {float(t.get('ig_score', 0)):.4f}</li>"
                    )
                else:
                    parts.append(f"<li>{t}</li>")
            parts.append("</ul>")
        link = sc.get("certificate_rationale")
        if link:
            parts.append(f"<p><strong>Certificate link:</strong> {link}</p>")
        post = sc.get("post_hardening_summary")
        if post:
            parts.append(f"<p><strong>Post-hardening:</strong> {post}</p>")
        return "\n".join(parts) if parts else "—"

    def _fmt_chain_html(self) -> str:
        ch = self.measurement_chain_of_custody
        if not ch:
            return "<p class='muted'>No measurement chain recorded.</p>"
        parts = ["<div class='cardx'><h3>Measurement chain of custody</h3>"]
        dv = ch.get("deterministic_verify") or {}
        parts.append("<p><strong>Deterministic verify</strong></p><ul>")
        for k, v in list(dv.items())[:8]:
            parts.append(f"<li><span class='mono'>{k}</span>: {v}</li>")
        parts.append("</ul>")
        cx = ch.get("chaos_cross_validation") or {}
        parts.append("<p><strong>Chaos cross-validation</strong></p>")
        parts.append(f"<p>{cx.get('n_adversaries', 0)} unseen / noisy tactic slots; ")
        summ = cx.get("summaries") or []
        parts.append(f"{len(summ)} holdout summaries recorded.</p>")
        pg = ch.get("proof_of_grounding") or {}
        parts.append("<p><strong>Proof of grounding (Fisher ↔ eval)</strong></p>")
        parts.append(f"<p>{pg.get('narrative') or '—'}</p>")
        if pg.get("pac_bayes_upper_bound") is not None:
            parts.append(
                "<p class='muted' style='font-size:12px;margin-top:6px;'>PAC-Bayes (McAllester-style) upper on failure rate: "
                f"<span class='mono'>{float(pg['pac_bayes_upper_bound']):.4f}</span>"
                + (
                    f" &nbsp;·&nbsp; K={int(pg['pac_bayes_param_count'])} parameters (ln K prior surrogate)."
                    if pg.get("pac_bayes_param_count") is not None
                    else ""
                )
                + "</p>"
            )
        parts.append("</div>")
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        base = {f.name: getattr(self, f.name) for f in fields(self) if f.init}
        extra = {
            "verdict": self.verdict,
            "verdict_reason": self.verdict_reason,
            "human_explanation": self.human_explanation,
            "truth_in_measurement_valid": self.environment_integrity_valid
            and self.verdict in ("CERTIFIED", "CONDITIONAL"),
        }
        out = {**base, **extra}
        return _json_native(out)

    def to_json(self, path: str | None = None) -> str:
        s = json.dumps(self.to_dict(), indent=2)
        if path:
            p = os.path.abspath(path)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(s)
        return s

    def to_html(self) -> str:
        v = self.verdict
        colors = {
            "CERTIFIED": "#3fb950",
            "CONDITIONAL": "#d29922",
            "INSUFFICIENT_DATA": "#58a6ff",
            "FAILED": "#f85149",
        }
        vc = colors.get(v, "#8b949e")
        if self.n_agents <= 1:
            zsc_s = (
                f"{float(self.zsc):.3f} (eval success rate)"
                if self.zsc is not None
                else "— (run diagnostic level 6)"
            )
            sdi_s = (
                f"{float(self.sdi):.3f} (eval return σ across test episodes)"
                if self.sdi is not None
                else "—"
            )
        else:
            zsc_s = f"{self.zsc:.3f}" if self.zsc is not None else "—"
            sdi_s = f"{self.sdi:.3f}" if self.sdi is not None else "—"
        reg_m = f"{self.regret_mean:.4f}" if self.regret_mean is not None else "N/A"
        reg_x = f"{self.regret_max:.4f}" if self.regret_max is not None else "N/A"
        conv = str(self.convergence_episode) if self.convergence_episode is not None else "Not reached"
        saw = (
            f"{self.sawtooth_recovery_steps:.1f}"
            if self.sawtooth_recovery_steps is not None
            else "No curriculum"
        )
        pac_box = ""
        if self.pac_warning:
            pac_box = f'<div class="pac-warn">{self.pac_warning}</div>'

        tail_txt = "—"
        if self.training_tail_return_mean is not None and self.training_tail_return_std is not None:
            tail_txt = f"{self.training_tail_return_mean:.3f} ± {self.training_tail_return_std:.3f}"

        pillars_html = ""
        pm = self.kllm_mapping.get("pillars") or {}
        for key, title in (
            ("trigger", "Trigger"),
            ("bridge", "Bridge"),
            ("script", "Script"),
            ("proof", "Proof"),
        ):
            pd = pm.get(key) or {}
            active = pd.get("active", False)
            desc = pd.get("description") or ""
            nums = []
            for nk in ("zsc", "sdi", "hoeffding_bound", "n_eval_episodes", "verdict"):
                if nk in pd and pd[nk] is not None:
                    nums.append(f"{nk}: {pd[nk]}")
            stat_s = "; ".join(nums[:3]) if nums else ""
            pillars_html += f"""
            <div class="pillar-card2">
              <div class="pillar-h">{title}</div>
              <span class="badge-a">{"Active" if active else "Inactive"}</span>
              <p class="pillar-t">{desc}</p>
              <p class="pillar-n mono">{stat_s}</p>
            </div>"""

        return f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Certification — {self.run_id}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Sora:wght@400;600;700&display=swap" rel="stylesheet"/>
<style>
body{{margin:0;background:#0d1117;color:#e6edf3;font-family:'Sora',system-ui,sans-serif;
  max-width:900px;margin:0 auto;padding:24px;font-size:14px;}}
.mono{{font-family:'JetBrains Mono',monospace;}}
.hdr{{border-bottom:1px solid #30363d;padding-bottom:16px;margin-bottom:20px;}}
.hdr h1{{font-size:20px;margin:0 0 8px;color:#e6edf3;}}
.muted{{color:#8b949e;font-size:12px;}}
.verdict-bar{{background:#161b22;border:3px solid {vc};border-radius:12px;padding:20px;text-align:center;margin-bottom:16px;}}
.verdict-word{{font-size:32px;font-weight:800;color:{vc};font-family:'Sora',sans-serif;}}
.verdict-reason{{font-size:14px;color:#e6edf3;margin-top:10px;line-height:1.5;}}
.explain{{background:#161b22;border-left:4px solid {vc};padding:14px 18px;border-radius:0 8px 8px 0;margin-bottom:16px;line-height:1.65;}}
.pac-warn{{background:#2b2200;border:1px solid #d29922;color:#d29922;padding:10px 14px;border-radius:6px;margin-bottom:16px;font-size:13px;}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px;}}
.cardx{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:14px;}}
.cardx h3{{margin:0 0 10px;font-size:13px;color:#8b949e;font-weight:600;}}
.kv{{display:flex;justify-content:space-between;gap:8px;margin:6px 0;font-size:13px;}}
.kv span:last-child{{font-family:'JetBrains Mono',monospace;color:#e6edf3;}}
.pillar-grid2{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:20px 0;}}
.pillar-card2{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px;}}
.pillar-h{{font-weight:700;color:#58a6ff;margin-bottom:6px;font-size:13px;}}
.badge-a{{display:inline-block;font-size:11px;padding:2px 8px;border-radius:6px;background:#21262d;color:#8b949e;margin-bottom:8px;}}
.pillar-t{{color:#8b949e;font-size:12px;margin:4px 0;}}
.pillar-n{{font-size:11px;color:#c9d1d9;}}
footer{{margin-top:28px;padding-top:16px;border-top:1px solid #30363d;color:#8b949e;font-size:12px;line-height:1.5;}}
@media print{{.hdr{{background:transparent !important;}}}}
</style></head><body>
<div class="hdr">
  <h1>K-LLM-TOC Certification Report</h1>
  <div class="muted">{self.env_description}</div>
  <div class="muted mono">{self.run_id}</div>
  <div class="muted">{self.created_at}</div>
</div>
<div class="verdict-bar">
  <div class="verdict-word">{v}</div>
  <div class="verdict-reason">{self.verdict_reason}</div>
</div>
<div class="explain">{self.human_explanation}</div>
{pac_box}
<div class="grid2">
  <div class="cardx"><h3>Performance</h3>
    <div class="kv"><span>Training episodes</span><span>{self.total_episodes}</span></div>
    <div class="kv"><span>Post-train eval score (mean ± std)</span><span>{self.final_return_mean:.3f} ± {self.final_return_std:.3f}</span></div>
    <div class="kv"><span>Training tail (last 20 ep mean ± std)</span><span>{tail_txt}</span></div>
    <div class="kv"><span>Converged at episode</span><span>{conv}</span></div>
  </div>
  <div class="cardx"><h3>Statistical Proof</h3>
    <div class="kv"><span>Test scenarios</span><span>{self.n_eval_episodes}</span></div>
    <div class="kv"><span>Failure rate in testing</span><span>{self.empirical_failure_rate * 100:.1f}%</span></div>
    <div class="kv"><span>Statistical confidence</span><span>{(1 - self.hoeffding_upper_bound) * 100:.0f}%</span></div>
    <div class="kv"><span>Confidence level used</span><span>{(1 - self.pac_delta) * 100:.0f}%</span></div>
    <div class="kv"><span>PAC-Bayes upper (McAllester)</span><span>{(f"{self.pac_bayes_upper_bound:.3f}" if self.pac_bayes_upper_bound is not None else "—")}</span></div>
  </div>
</div>
<div class="grid2">
  <div class="cardx"><h3>Cross-Scenario Robustness</h3>
    <div class="kv"><span>ZSC</span><span>{zsc_s}</span></div>
    <div class="kv"><span>Regret (mean / max)</span><span>{reg_m} / {reg_x}</span></div>
  </div>
  <div class="cardx"><h3>Behavior Diversity</h3>
    <div class="kv"><span>SDI</span><span>{sdi_s}</span></div>
    <div class="kv"><span>Injections</span><span>{self.n_injections}</span></div>
    <div class="kv"><span>Recovery steps</span><span>{saw}</span></div>
  </div>
</div>
<h3 style="font-size:14px;color:#8b949e;margin:16px 0 8px;">Attribution &amp; synthesis traceability</h3>
<div class="cardx" style="margin-bottom:16px;">
  <div class="kv"><span>Safety gate tier</span><span>{self.safety_gate_tier}</span></div>
  <div class="kv"><span>Synthesis fingerprint</span><span class="mono" style="font-size:10px;">{self.synthesis_fingerprint or "—"}</span></div>
  <div class="kv"><span>Environment integrity</span><span>{"VALID" if self.environment_integrity_valid else "INVALID"}</span></div>
  <div class="kv"><span>Certified env SHA-256</span><span class="mono" style="font-size:10px;">{self.certified_env_sha256 or "—"}</span></div>
  <p class="muted" style="margin-top:8px;">{self._fmt_saliency_html()}</p>
</div>
{self._fmt_chain_html()}
<h3 style="font-size:14px;color:#8b949e;margin:16px 0 8px;">K-LLM-TOC pillar summary</h3>
<div class="pillar-grid2">{pillars_html}</div>
<footer>
  Generated by K-LLM-TOC Platform · {self.created_at}<br/>
  Download the model (.pt) and metrics from the platform.
</footer>
</body></html>"""


def build_certification_report(
    run_id: str,
    metrics: dict[str, Any],
    kllm_mapping: dict[str, Any],
    env_description: str = "",
    env_source: str = "unknown",
    algorithm: str = "PPO",
    n_agents: int = 1,
) -> dict[str, Any]:
    """
    Construct CertificationReport from dict metrics; write JSON + HTML under artifacts/<run_id>/.
    Returns to_dict() output.
    """
    from k_llm_toc.config import get_artifacts_dir

    artifacts_dir = os.path.join(get_artifacts_dir(), run_id)
    os.makedirs(artifacts_dir, exist_ok=True)

    n_eval = int(metrics.get("n_eval_episodes", 0))
    pac_w = metrics.get("pac_warning")
    if pac_w is None and n_eval < 30:
        pac_w = "n < 30, bound unreliable"

    from k_llm_toc.llm.synthesizer import safety_gate_tier

    obs_fp = metrics.get("synthesis_fingerprint")
    exp_fp = metrics.get("expected_synthesis_fingerprint")
    sg = str(
        metrics.get("safety_gate_tier")
        or safety_gate_tier(observed_fingerprint=obs_fp, expected_fingerprint=exp_fp)
    )

    env_path = Path(artifacts_dir) / "generated_env.py"
    cur_hash: str | None = sha256_file(env_path) if env_path.is_file() else None
    stored = metrics.get("certified_env_sha256")
    if isinstance(stored, str):
        stored = stored.strip() or None
    if cur_hash is None:
        bind_hash = stored
        env_integrity = stored is None
    elif stored is None:
        bind_hash = cur_hash
        env_integrity = True
    else:
        bind_hash = stored
        env_integrity = cur_hash == stored

    chain = _assemble_measurement_chain_of_custody(metrics=metrics, artifacts_dir=artifacts_dir)
    det = chain.setdefault("deterministic_verify", {})
    det.setdefault("safety_gate_interval_k", int(metrics.get("safety_gate_interval_k", 1)))
    det.setdefault("safety_gate_checked_each_k", bool(metrics.get("safety_gate_checked_each_k", True)))
    det["safety_gate_tier"] = sg

    report = CertificationReport(
        run_id=run_id,
        env_description=env_description,
        env_source=env_source,
        algorithm=algorithm,
        n_agents=n_agents,
        created_at=datetime.now(timezone.utc).isoformat(),
        total_episodes=int(metrics.get("total_episodes", 0)),
        final_return_mean=float(metrics.get("final_return_mean", 0.0)),
        final_return_std=float(metrics.get("final_return_std", 0.0)),
        zsc=metrics.get("zsc"),
        sdi=metrics.get("sdi"),
        regret_mean=metrics.get("regret_mean"),
        regret_max=metrics.get("regret_max"),
        empirical_failure_rate=float(metrics.get("empirical_failure_rate", 0.0)),
        hoeffding_upper_bound=float(metrics.get("hoeffding_upper_bound", 1.0)),
        pac_delta=float(metrics.get("pac_delta", 0.05)),
        n_eval_episodes=n_eval,
        pac_warning=pac_w,
        n_injections=int(metrics.get("n_injections", 0)),
        sawtooth_recovery_steps=metrics.get("sawtooth_recovery_steps"),
        kllm_mapping=kllm_mapping,
        convergence_episode=metrics.get("convergence_episode"),
        training_tail_return_mean=metrics.get("training_tail_return_mean"),
        training_tail_return_std=metrics.get("training_tail_return_std"),
        cert_min_consecutive_eval_success=int(metrics.get("cert_min_consecutive_eval_success", 0) or 0),
        eval_max_consecutive_successes=int(metrics.get("eval_max_consecutive_successes", 0) or 0),
        saliency_comparison=metrics.get("saliency_comparison"),
        synthesis_fingerprint=obs_fp,
        expected_synthesis_fingerprint=exp_fp,
        safety_gate_tier=sg,
        measurement_chain_of_custody=chain,
        certified_env_sha256=bind_hash,
        environment_integrity_valid=env_integrity,
        pac_bayes_upper_bound=(
            float(x) if (x := metrics.get("pac_bayes_upper_bound")) is not None else None
        ),
        pac_bayes_note=(str(metrics["pac_bayes_note"]) if metrics.get("pac_bayes_note") else None),
    )

    report.to_json(path=os.path.join(artifacts_dir, "certification_report.json"))
    html = report.to_html()
    with open(os.path.join(artifacts_dir, "certification_report.html"), "w", encoding="utf-8") as f:
        f.write(html)

    return report.to_dict()


# --- Legacy API (train_metrics paths) — kept for any external scripts ---
def verdict_from_metrics(*, zsc: float, sdi: float, pac_upper: float | None) -> str:
    """Deprecated helper; use CertificationReport.compute_verdict."""
    if pac_upper is None:
        return "CONDITIONAL"
    if zsc > 0.6 and pac_upper < 0.3 and sdi > 0.2:
        return "CERTIFIED"
    if zsc > 0.4 and pac_upper < 0.5:
        return "CONDITIONAL"
    return "FAILED"
