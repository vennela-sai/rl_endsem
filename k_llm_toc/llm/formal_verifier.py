"""
Symbolic execution contracts for LLM-generated adversary policies.

Formal boundary checks (AST-only, pre-exec) complement runtime sandboxing:
action-space bounds, isolation from privileged trainer symbols, and basic
termination/recursion guards — satisfying a verification gate before hot-swap.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FormalContractResult:
    ok: bool
    errors: tuple[str, ...] = ()


FORBIDDEN_NAMES_EXTENDED = frozenset(
    {
        "trainer",
        "Trainer",
        "RolloutBuffer",
        "optimizer",
        "cuda",
        "open",
        "exec",
        "eval",
        "__import__",
        "compile",
        "globals",
        "locals",
        "getattr",
        "setattr",
        "delattr",
    }
)

MAX_NESTED_FUNCTIONS = 8


def verify_symbolic_contract(code: str, *, act_dim_max: int, max_nested_functions: int = MAX_NESTED_FUNCTIONS) -> FormalContractResult:
    """
    Formal boundary tests before exec-based hot-swap:

    1. Action-space bound: numeric literals used as ``return`` values must lie in [0, act_dim_max].
       (Conservative static check on ``return`` statements inside ``adversary_policy``.)
    2. Variable isolation: forbid trainer/privileged identifiers and ``self.*`` attribute chains.
    3. Deterministic termination: flag obvious infinite loops (``while True`` without ``break``).
    4. Recursion depth: nested function defs deeper than ``max_depth`` (stack blow-up guard).
    """
    errs: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return FormalContractResult(ok=False, errors=(f"SyntaxError: {e}",))

    adv_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "adversary_policy":
            adv_fn = node
            break
    if adv_fn is None:
        errs.append("Missing adversary_policy(obs, step, rng) definition.")
        return FormalContractResult(ok=False, errors=tuple(errs))

    nested = sum(1 for n in ast.walk(adv_fn) if isinstance(n, ast.FunctionDef)) - 1
    if nested > max_nested_functions:
        errs.append(f"Too many nested functions ({nested} > {max_nested_functions}).")

    # --- Variable isolation (whole module + inside adversary_policy body) ---
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                errs.append(f"Line {node.lineno}: attribute on 'self' is forbidden (isolation).")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES_EXTENDED:
            errs.append(f"Line {node.lineno}: forbidden identifier '{node.id}'")

    # --- Action bounds & termination inside adversary_policy ---
    for sub in ast.walk(adv_fn):
        if isinstance(sub, ast.Return) and sub.value is not None:
            if isinstance(sub.value, ast.Constant) and isinstance(sub.value.value, (int, float)):
                v = int(sub.value.value)
                if v < 0 or v > act_dim_max:
                    errs.append(
                        f"Line {sub.lineno}: return value {v} outside action bound [0, {act_dim_max}]"
                    )
        if isinstance(sub, ast.While):
            if isinstance(sub.test, ast.Constant) and sub.test.value is True:
                has_break = any(isinstance(x, ast.Break) for x in ast.walk(sub))
                if not has_break:
                    errs.append(f"Line {sub.lineno}: while True without break (non-termination risk).")

    ok = len(errs) == 0
    return FormalContractResult(ok=ok, errors=tuple(errs))


def verify_synthesized_env_contract(code: str) -> FormalContractResult:
    """
    Formal gate for LLM- or schema-synthesized Gymnasium environments (Auto-Env path).

    Requires a single ``gym.Env`` subclass and a ``validate_dynamics()`` method
    (runtime smoke test with 100 steps is enforced separately in the sandbox).
    """
    errs: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return FormalContractResult(ok=False, errors=(f"SyntaxError: {e}",))

    env_classes: list[ast.ClassDef] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for base in node.bases:
            if isinstance(base, ast.Name) and base.id == "Env":
                env_classes.append(node)
            elif isinstance(base, ast.Attribute) and base.attr == "Env":
                env_classes.append(node)
    if len(env_classes) != 1:
        errs.append(
            "Expected exactly one class inheriting from Env; "
            f"found {len(env_classes)} candidate(s)."
        )
        return FormalContractResult(ok=False, errors=tuple(errs))

    cls = env_classes[0]
    methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    if "validate_dynamics" not in methods:
        errs.append(f"Class {cls.name} must define validate_dynamics() for dynamics certification.")

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES_EXTENDED:
            errs.append(f"Line {node.lineno}: forbidden identifier '{node.id}' in env module")

    ok = len(errs) == 0
    return FormalContractResult(ok=ok, errors=tuple(errs))


def verify_synthesized_parallel_env_contract(code: str) -> FormalContractResult:
    """
    Formal gate for LLM-generated PettingZoo ParallelEnv (wizard parallel path).

    Requires exactly one ``ParallelEnv`` subclass and a ``validate_dynamics()`` method.
    """
    errs: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return FormalContractResult(ok=False, errors=(f"SyntaxError: {e}",))

    def _is_parallel_base(base: ast.expr) -> bool:
        if isinstance(base, ast.Name) and base.id == "ParallelEnv":
            return True
        if isinstance(base, ast.Attribute) and base.attr == "ParallelEnv":
            return True
        return False

    p_classes: list[ast.ClassDef] = []
    gym_env_classes: list[ast.ClassDef] = []
    seen_p: set[str] = set()
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for base in node.bases:
            if isinstance(base, ast.Name) and base.id == "Env":
                gym_env_classes.append(node)
            elif isinstance(base, ast.Attribute) and base.attr == "Env":
                gym_env_classes.append(node)
            if _is_parallel_base(base) and node.name not in seen_p:
                p_classes.append(node)
                seen_p.add(node.name)

    if gym_env_classes:
        errs.append(
            "Parallel wizard env must not subclass gymnasium.Env; "
            f"remove Env subclass(es): {[c.name for c in gym_env_classes]}"
        )
    if len(p_classes) != 1:
        errs.append(
            "Expected exactly one class inheriting from ParallelEnv; "
            f"found {len(p_classes)} candidate(s)."
        )
    if errs:
        return FormalContractResult(ok=False, errors=tuple(errs))

    cls = p_classes[0]
    methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    if "validate_dynamics" not in methods:
        errs.append(f"Class {cls.name} must define validate_dynamics() for dynamics certification.")

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES_EXTENDED:
            errs.append(f"Line {node.lineno}: forbidden identifier '{node.id}' in env module")

    ok = len(errs) == 0
    return FormalContractResult(ok=ok, errors=tuple(errs))
