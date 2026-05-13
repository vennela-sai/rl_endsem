from __future__ import annotations

import numpy as np
import pytest

from k_llm_toc.eval.metrics import hoeffding_upper_bound, js_divergence, sdi_from_action_histograms


def test_hoeffding_requires_n30() -> None:
    with pytest.raises(ValueError):
        hoeffding_upper_bound(failures=1, n=10, delta=0.05)


def test_sdi_requires_two_histograms() -> None:
    with pytest.raises(ValueError):
        sdi_from_action_histograms([np.array([1.0, 0.0])])


def test_jsd_smoothing() -> None:
    p = np.array([0.0, 1.0, 0.0])
    q = np.array([1.0, 0.0, 0.0])
    v = js_divergence(p, q)
    assert v >= 0.0
