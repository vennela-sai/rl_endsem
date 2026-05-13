"""PAC-Bayes (McAllester-style) helpers on Bernoulli failure rates."""

from k_llm_toc.eval.metrics import (
    binary_kl_bernoulli,
    invert_kl_bernoulli_upper,
    pac_bayes_mcallester_bernoulli_upper,
)


def test_binary_kl_symmetric_small():
    assert binary_kl_bernoulli(0.5, 0.5) < 1e-9


def test_invert_kl_monotone():
    q = 0.1
    rhs = 0.05
    p = invert_kl_bernoulli_upper(q, rhs)
    assert p >= q
    assert binary_kl_bernoulli(q, p) <= rhs + 1e-6


def test_pac_bayes_upper_ge_empirical():
    pb = pac_bayes_mcallester_bernoulli_upper(
        failures=2, n=50, delta=0.05, hypothesis_count=10_000
    )
    assert pb.pac_bayes_upper >= pb.empirical_failure - 1e-9
    assert 0.0 <= pb.pac_bayes_upper <= 1.0
