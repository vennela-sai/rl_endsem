"""
K-LLM-TOC Streamlit cockpit: Fisher map, domain semantic health, integrity manifest.

Usage (from repo root):
  streamlit run scripts/streamlit_fisher_dashboard.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st

try:
    import plotly.express as px
except ImportError:
    px = None


def _artifacts_root() -> Path:
    return Path(os.environ.get("KLLM_TOC_ARTIFACTS_DIR", Path("artifacts").resolve()))


def _tab_fisher(root: Path, run_id: str) -> None:
    st.subheader("Fisher importance (EWC diagonal)")
    fp = root / run_id / "fisher_importance_good.json"
    if not fp.is_file():
        st.info(
            "No `fisher_importance_good.json`. Run MAPPO inject with `--ewc-lambda > 0` "
            "and `init_checkpoint` to generate EWC diagnostics."
        )
        return
    data = json.loads(fp.read_text(encoding="utf-8"))
    means = data.get("fisher_mean_per_param") or {}
    if not means:
        st.warning("Empty Fisher map.")
        return
    names = list(means.keys())
    vals = [float(means[k]) for k in names]
    st.caption("Higher → stronger consolidation toward the pre-slot anchor.")
    if px is not None:
        fig = px.bar(x=names, y=vals, labels={"x": "Parameter", "y": "Mean diagonal Fisher"}, height=480)
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart({"param": names, "fisher_mean": vals})


def _tab_domain_health(root: Path, run_id: str) -> None:
    st.subheader("Domain health — raw → semantic (UTL)")
    dm = root / run_id / "domain_semantic_mapping.json"
    if not dm.is_file():
        st.info(
            "No `domain_semantic_mapping.json` yet. It is emitted when a platform job "
            "routes an environment with `feature_names` (see `DomainAdapter`)."
        )
        return
    schema = json.loads(dm.read_text(encoding="utf-8"))
    st.json(schema)
    chans = schema.get("semantic_channels") or []
    if chans and px is not None:
        labels = [c.get("semantic_id", "?") for c in chans]
        widths = [max(1, int(c.get("index_end", 0)) - int(c.get("index_start", 0))) for c in chans]
        fig = px.bar(x=labels, y=widths, labels={"x": "semantic_id", "y": "obs width (dims)"}, height=400)
        fig.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)


def _tab_download_safety(root: Path, run_id: str) -> None:
    st.subheader("Model download & safety report")
    certp = root / run_id / "certification_report.json"
    if not certp.is_file():
        st.info("No `certification_report.json` for this run yet (job not certified).")
        return
    cert = json.loads(certp.read_text(encoding="utf-8"))
    hb = float(cert.get("hoeffding_upper_bound", 1.0))
    vd = cert.get("verdict", "")
    st.markdown(f"**Verdict:** `{vd}` · **Hoeffding failure bound:** `{hb:.4f}`")
    thr = st.slider(
        "Allow download only if failure bound is below (user ε)",
        min_value=0.0,
        max_value=0.5,
        value=0.30,
        step=0.01,
        help="Comparable to the PAC-style risk level used in the certificate; tighten for stricter release.",
    )
    integrity_ok = bool(cert.get("environment_integrity_valid", True))
    if not integrity_ok:
        st.error("Environment integrity INVALID — `generated_env.py` no longer matches the certified hash.")
    gate_ok = hb < thr and vd in ("CERTIFIED", "CONDITIONAL") and integrity_ok
    if not gate_ok:
        st.warning(
            "Download disabled: require verdict CERTIFIED or CONDITIONAL, "
            "intact environment hash, and Hoeffding bound strictly below your ε threshold."
        )
        return
    try:
        from k_llm_toc.api.run_bundle import build_bundle_zip_bytes
    except ImportError as e:
        st.error(f"Bundle helper unavailable: {e}")
        return
    blob, err = build_bundle_zip_bytes(run_id)
    if err or not blob:
        st.error(err or "Bundle build failed (missing artifacts).")
        return
    st.download_button(
        label="Download certified model bundle (ZIP)",
        data=blob,
        file_name=f"{run_id}_kllm_bundle.zip",
        mime="application/zip",
    )


def _tab_integrity(root: Path, run_id: str) -> None:
    st.subheader("Bundle integrity")
    ip = root / run_id / "integrity_fingerprint.json"
    if not ip.is_file():
        st.info("Download a bundle once or call `write_integrity_fingerprint` to generate this file.")
        return
    st.json(json.loads(ip.read_text(encoding="utf-8")))
    sp = root / run_id / "synthesis_fingerprint.json"
    if sp.is_file():
        st.markdown("**Synthesis fingerprint (deterministic codegen audit)**")
        st.json(json.loads(sp.read_text(encoding="utf-8")))


def main() -> None:
    st.set_page_config(page_title="K-LLM-TOC Platform", layout="wide")
    st.title("K-LLM-TOC — platform cockpit")
    root = _artifacts_root()
    if not root.is_dir():
        st.error(f"Artifacts directory not found: {root}")
        return
    runs = sorted([p.name for p in root.iterdir() if p.is_dir()])
    run_id = st.selectbox("Run ID", runs)
    if not run_id:
        return
    t1, t2, t3, t4 = st.tabs(["Fisher map", "Domain health", "Integrity", "Download & safety"])
    with t1:
        _tab_fisher(root, run_id)
    with t2:
        _tab_domain_health(root, run_id)
    with t3:
        _tab_integrity(root, run_id)
    with t4:
        _tab_download_safety(root, run_id)


if __name__ == "__main__":
    main()
