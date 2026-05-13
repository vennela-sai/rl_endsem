"""Pytest hooks: keep Windows test runs stable (Captum IG can AV on some Torch builds)."""

from __future__ import annotations

import os


def pytest_configure(config) -> None:  # noqa: ARG001
    # Production / Streamlit / API runs do not load this module.
    if os.name == "nt":
        # IMPORTANT: use assignment, not setdefault. If the user previously ran
        #   $env:KLLM_TOC_CAPTUM_IG = "1"
        # in the same PowerShell session, setdefault would leave it at "1", Captum would
        # still run under pytest, and Windows can hit a native access violation.
        os.environ["KLLM_TOC_CAPTUM_IG"] = "0"
