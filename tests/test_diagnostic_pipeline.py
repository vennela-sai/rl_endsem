from __future__ import annotations

from pathlib import Path

import pytest

from k_llm_toc.diagnostic.errors import DiagnosticError
from k_llm_toc.diagnostic.pipeline import DiagnosticConfig, build_rag_context, level0_checkpoint_inventory
from k_llm_toc.wiki.wikipedia_client import load_wikipedia_config


def test_level0_writes_canonical_and_legacy_artifacts(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    cfg = DiagnosticConfig(run_id="diag_unit_x", checkpoint=tmp_path / "none.pt")
    meta = level0_checkpoint_inventory(cfg)
    root = tmp_path / "artifacts" / "diag_unit_x"
    assert (root / "level_0_checkpoint_inventory.json").is_file()
    assert (root / "level_0_setup.json").is_file()
    assert meta["warm_start"] is False
    assert meta["run_id"] == "diag_unit_x"


def test_missing_checkpoint_inventory_raises_diagnostic_error(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KLLM_TOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    bad = tmp_path / "corrupt.pt"
    bad.write_bytes(b"not a torch file")
    cfg = DiagnosticConfig(run_id="diag_bad_ckpt", checkpoint=bad)
    with pytest.raises(DiagnosticError) as ei:
        level0_checkpoint_inventory(cfg)
    assert ei.value.level == 0


def test_build_rag_marks_wikipedia_api_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "k_llm_toc.wiki.wikipedia_client.wikipedia_search",
        lambda cfg, q, limit=3: [],
    )
    cfg = load_wikipedia_config()
    rag = build_rag_context(cfg, ["decoy tactics"])
    assert rag["backend"] == "wikipedia-api"
    assert rag["articles"] == []
