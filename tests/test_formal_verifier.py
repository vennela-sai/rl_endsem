from __future__ import annotations

from k_llm_toc.llm.formal_verifier import verify_symbolic_contract


def test_contract_ok_minimal() -> None:
    code = """
def adversary_policy(obs, step, rng):
    return 0
"""
    r = verify_symbolic_contract(code, act_dim_max=4)
    assert r.ok


def test_contract_rejects_bad_action_literal() -> None:
    code = """
def adversary_policy(obs, step, rng):
    return 99
"""
    r = verify_symbolic_contract(code, act_dim_max=4)
    assert not r.ok


def test_contract_allows_while_true_with_break() -> None:
    code = """
def adversary_policy(obs, step, rng):
    while True:
        break
    return 0
"""
    r = verify_symbolic_contract(code, act_dim_max=4)
    assert r.ok


def test_contract_rejects_while_true_no_break() -> None:
    code = """
def adversary_policy(obs, step, rng):
    while True:
        x = 1
    return 0
"""
    r = verify_symbolic_contract(code, act_dim_max=4)
    assert not r.ok


def test_contract_rejects_trainer_ref() -> None:
    code = """
def adversary_policy(obs, step, rng):
    y = trainer
    return 0
"""
    r = verify_symbolic_contract(code, act_dim_max=4)
    assert not r.ok
