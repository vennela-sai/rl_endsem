from __future__ import annotations

import ast
import builtins
import multiprocessing
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Set


ALLOWED_BUILTINS = {
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "range": range,
    "float": float,
    "int": int,
    "bool": bool,
    "tuple": tuple,
    "list": list,
    "enumerate": enumerate,
    "zip": zip,
    "round": round,
    "print": print,  # env debug (subprocess only)
}

FORBIDDEN_NAMES = {
    "open",
    "exec",
    "eval",
    "__import__",
    "compile",
    "globals",
    "locals",
    "input",
}

FORBIDDEN_IMPORT_MODULES = {
    "os",
    "sys",
    "subprocess",
    "socket",
    "requests",
    "urllib",
    "ctypes",
    "importlib",
    "shutil",
    "pathlib",
    "multiprocessing",
    "threading",
}

ALLOWED_IMPORT_MODULES: Set[str] = {
    "gymnasium",
    "gym",
    "gymnasium.spaces",
    "gym.spaces",
    "numpy",
    "np",
    "json",
    "math",
    "pettingzoo",
}


@dataclass(frozen=True)
class PolicyValidationResult:
    ok: bool
    error: str | None = None


@dataclass(frozen=True)
class EnvValidationResult:
    valid: bool
    ast_errors: list[str]
    error: str | None = None
    runtime_test_passed: bool = False
    class_name: str | None = None


def validate_policy_code(code: str) -> PolicyValidationResult:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return PolicyValidationResult(ok=False, error=f"SyntaxError: {e}")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return PolicyValidationResult(ok=False, error="Imports are not allowed in injected policy code.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_NAMES:
            return PolicyValidationResult(ok=False, error=f"Forbidden call: {node.func.id}()")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return PolicyValidationResult(ok=False, error="Dunder attribute access is not allowed.")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return PolicyValidationResult(ok=False, error=f"Forbidden name: {node.id}")

    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not any(fn.name == "adversary_policy" for fn in fns):
        return PolicyValidationResult(ok=False, error="Code must define a function named adversary_policy(obs, step, rng).")

    return PolicyValidationResult(ok=True)


def load_adversary_policy(
    code: str,
    *,
    act_dim_max: int = 4,
    adv_obs_dim: int = 16,
    formal_verify: bool = True,
) -> Callable[[list[float], int, Any], int]:
    """
    Loads the generated policy into a constrained globals dict.
    The policy must be: ``adversary_policy(obs, step, rng) -> int`` with
    ``len(obs) == adv_obs_dim`` and action in ``[0, act_dim_max]`` (inclusive).

    When ``formal_verify`` is True, runs :mod:`k_llm_toc.llm.formal_verifier` symbolic contracts
    before execution (action bounds, isolation, termination heuristics).
    """
    vr = validate_policy_code(code)
    if not vr.ok:
        raise ValueError(vr.error or "Invalid policy code")

    if formal_verify:
        from k_llm_toc.llm.formal_verifier import verify_symbolic_contract

        fc = verify_symbolic_contract(code, act_dim_max=act_dim_max)
        if not fc.ok:
            raise ValueError("Formal contract failed: " + "; ".join(fc.errors))

    g: Dict[str, Any] = {"__builtins__": ALLOWED_BUILTINS}
    l: Dict[str, Any] = {}
    exec(compile(code, "<adversary_policy>", "exec"), g, l)  # noqa: S102
    fn = l.get("adversary_policy") or g.get("adversary_policy")
    if not callable(fn):
        raise ValueError("adversary_policy not found after execution.")

    def wrapped(obs: list[float], step: int, rng: Any) -> int:
        a = int(fn(obs, step, rng))
        if a < 0 or a > act_dim_max:
            raise ValueError(f"Invalid action {a}; expected 0..{act_dim_max} inclusive.")
        if len(obs) != adv_obs_dim:
            raise ValueError(f"Invalid obs length {len(obs)}; expected {adv_obs_dim}.")
        return a

    return wrapped


def _import_allowed(node: ast.Import | ast.ImportFrom) -> bool:
    if isinstance(node, ast.Import):
        for alias in node.names:
            base = alias.name.split(".")[0]
            if base in FORBIDDEN_IMPORT_MODULES:
                return False
            if base not in ALLOWED_IMPORT_MODULES and base not in {"numpy"}:
                return False
        return True
    assert isinstance(node, ast.ImportFrom)
    if node.module is None:
        return False
    base = node.module.split(".")[0]
    if base in FORBIDDEN_IMPORT_MODULES:
        return False
    if base in ALLOWED_IMPORT_MODULES or base == "numpy":
        return True
    return False


def _is_env_base(base: ast.expr) -> bool:
    if isinstance(base, ast.Name) and base.id == "Env":
        return True
    if isinstance(base, ast.Attribute) and base.attr == "Env":
        return True
    return False


def _is_parallel_env_base(base: ast.expr) -> bool:
    if isinstance(base, ast.Name) and base.id == "ParallelEnv":
        return True
    if isinstance(base, ast.Attribute) and base.attr == "ParallelEnv":
        return True
    return False


ENV_FORBIDDEN_NAMES = FORBIDDEN_NAMES - {"open"}


def _unsafe_open_call(node: ast.Call) -> bool:
    if not (isinstance(node.func, ast.Name) and node.func.id == "open"):
        return False
    mode = "r"
    if node.keywords:
        for kw in node.keywords:
            if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                mode = kw.value.value
    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
        mode = node.args[1].value
    return any(m in mode for m in ("w", "a", "+"))


def _env_required_methods(
    tree: ast.Module, cls_name: str, *, extra: tuple[str, ...] = ()
) -> list[str]:
    errs: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            names = {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
            for req in ("__init__", "reset", "step"):
                if req not in names:
                    errs.append(f"Env class must define {req}(); missing in {cls_name}")
            for req in extra:
                if req not in names:
                    errs.append(f"Env class must define {req}(); missing in {cls_name}")
            break
    return errs


def _parallel_env_required_methods(
    tree: ast.Module, cls_name: str, *, extra: tuple[str, ...] = ()
) -> list[str]:
    errs: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            names = {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
            for req in ("__init__", "reset", "step", "observation_space", "action_space"):
                if req not in names:
                    errs.append(f"ParallelEnv class must define {req}(); missing in {cls_name}")
            for req in extra:
                if req not in names:
                    errs.append(f"ParallelEnv class must define {req}(); missing in {cls_name}")
            break
    return errs


def _find_env_class(tree: ast.Module) -> tuple[str | None, str | None]:
    env_names: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any(_is_env_base(b) for b in node.bases):
            env_names.append(node.name)
    if len(env_names) == 1:
        return env_names[0], None
    if len(env_names) == 0:
        return None, "No class inheriting from Env found."
    return None, f"Multiple Env subclasses found: {env_names}; expected exactly one."


def _find_parallel_env_class(tree: ast.Module) -> tuple[str | None, str | None]:
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any(_is_parallel_env_base(b) for b in node.bases):
            names.append(node.name)
    if len(names) == 1:
        return names[0], None
    if len(names) == 0:
        return None, "No class inheriting from ParallelEnv found."
    return None, f"Multiple ParallelEnv subclasses found: {names}; expected exactly one."


def validate_env_code(
    code: str,
    *,
    extra_required_methods: tuple[str, ...] = (),
) -> EnvValidationResult:
    ast_errors: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return EnvValidationResult(valid=False, ast_errors=[str(e)], error=f"SyntaxError: {e}")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if not _import_allowed(node):
                ast_errors.append(f"Forbidden or disallowed import: {ast.dump(node)}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_NAMES and node.func.id != "open":
                ast_errors.append(f"Forbidden call: {node.func.id}()")
            elif _unsafe_open_call(node):
                ast_errors.append("open() with write/append mode is not allowed in env code.")
        if isinstance(node, ast.Name) and node.id in ENV_FORBIDDEN_NAMES:
            ast_errors.append(f"Forbidden name: {node.id}")

    cls_name, cls_err = _find_env_class(tree)
    if cls_err:
        ast_errors.append(cls_err)
    elif cls_name:
        ast_errors.extend(_env_required_methods(tree, cls_name, extra=extra_required_methods))

    if ast_errors:
        return EnvValidationResult(valid=False, ast_errors=ast_errors, error="; ".join(ast_errors))

    return EnvValidationResult(valid=True, ast_errors=[], error=None, class_name=cls_name)


def validate_parallel_env_code(
    code: str,
    *,
    extra_required_methods: tuple[str, ...] = (),
) -> EnvValidationResult:
    """AST validation for PettingZoo :class:`~pettingzoo.utils.env.ParallelEnv` codegen (not gym.Env)."""
    ast_errors: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return EnvValidationResult(valid=False, ast_errors=[str(e)], error=f"SyntaxError: {e}")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if not _import_allowed(node):
                ast_errors.append(f"Forbidden or disallowed import: {ast.dump(node)}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_NAMES and node.func.id != "open":
                ast_errors.append(f"Forbidden call: {node.func.id}()")
            elif _unsafe_open_call(node):
                ast_errors.append("open() with write/append mode is not allowed in env code.")
        if isinstance(node, ast.Name) and node.id in ENV_FORBIDDEN_NAMES:
            ast_errors.append(f"Forbidden name: {node.id}")

    cls_name, cls_err = _find_parallel_env_class(tree)
    if cls_err:
        ast_errors.append(cls_err)
    elif cls_name:
        ast_errors.extend(_parallel_env_required_methods(tree, cls_name, extra=extra_required_methods))

    if ast_errors:
        return EnvValidationResult(valid=False, ast_errors=ast_errors, error="; ".join(ast_errors))

    return EnvValidationResult(valid=True, ast_errors=[], error=None, class_name=cls_name)


PARALLEL_ENV_AGENT_KEYS = frozenset({"agent_0", "agent_1", "adversary_0"})
PARALLEL_GOOD_OBS_DIM = 18
PARALLEL_ADV_OBS_DIM = 16
PARALLEL_ACT_N = 5


def _runtime_worker_parallel(
    code_path: str,
    class_name: str,
    q: multiprocessing.Queue,
    run_validate_dynamics: bool,
) -> None:
    try:
        ns: dict[str, Any] = {"__builtins__": builtins}
        exec(compile(Path(code_path).read_text(encoding="utf-8"), "<parallel_env_gen>", "exec"), ns, ns)  # noqa: S102
        cls = ns.get(class_name)
        if cls is None:
            q.put(("err", f"class {class_name} not found"))
            return
        env = cls(max_cycles=20)
        if set(getattr(env, "possible_agents", []) or []) != PARALLEL_ENV_AGENT_KEYS:
            q.put(
                (
                    "err",
                    f"possible_agents must be exactly {{{', '.join(sorted(PARALLEL_ENV_AGENT_KEYS))}}}; "
                    f"got {getattr(env, 'possible_agents', None)}",
                )
            )
            return
        obs, _infos = env.reset(seed=0)
        if set(obs.keys()) != PARALLEL_ENV_AGENT_KEYS:
            q.put(("err", f"reset obs keys {set(obs.keys())} != required {PARALLEL_ENV_AGENT_KEYS}"))
            return
        import numpy as np

        for ga in ("agent_0", "agent_1"):
            o = np.asarray(obs[ga], dtype=np.float32)
            if o.shape != (PARALLEL_GOOD_OBS_DIM,):
                q.put(("err", f"obs[{ga!r}] shape {o.shape} != ({PARALLEL_GOOD_OBS_DIM},)"))
                return
        oa = np.asarray(obs["adversary_0"], dtype=np.float32)
        if oa.shape != (PARALLEL_ADV_OBS_DIM,):
            q.put(("err", f"obs['adversary_0'] shape {oa.shape} != ({PARALLEL_ADV_OBS_DIM},)"))
            return
        for a in PARALLEL_ENV_AGENT_KEYS:
            sp = env.action_space(a)
            n = int(getattr(sp, "n", 0) or 0)
            if n != PARALLEL_ACT_N:
                q.put(("err", f"action_space({a!r}).n must be {PARALLEL_ACT_N}, got {n}"))
                return
        actions = {a: int(env.action_space(a).sample()) for a in env.possible_agents}
        obs2, _rew, _term, _trunc, _inf2 = env.step(actions)
        if set(obs2.keys()) != PARALLEL_ENV_AGENT_KEYS:
            q.put(("err", f"step obs keys {set(obs2.keys())} != required"))
            return
        for ga in ("agent_0", "agent_1"):
            o2 = np.asarray(obs2[ga], dtype=np.float32)
            if o2.shape != (PARALLEL_GOOD_OBS_DIM,):
                q.put(("err", f"post-step obs[{ga!r}] shape {o2.shape} != ({PARALLEL_GOOD_OBS_DIM},)"))
                return
        o2a = np.asarray(obs2["adversary_0"], dtype=np.float32)
        if o2a.shape != (PARALLEL_ADV_OBS_DIM,):
            q.put(("err", f"post-step obs['adversary_0'] shape {o2a.shape} != ({PARALLEL_ADV_OBS_DIM},)"))
            return
        if run_validate_dynamics:
            vd = getattr(env, "validate_dynamics", None)
            if not callable(vd):
                q.put(("err", "validate_dynamics is missing or not callable"))
                return
            vd()
        try:
            env.close()
        except Exception:
            pass
        q.put(("ok", None))
    except Exception as e:  # noqa: BLE001
        q.put(("err", f"{type(e).__name__}: {e}"))


def _runtime_worker(
    code_path: str,
    class_name: str,
    q: multiprocessing.Queue,
    run_validate_dynamics: bool,
) -> None:
    try:
        # Full builtins so gymnasium/numpy can import submodules inside subprocess smoke-test.
        ns: dict[str, Any] = {"__builtins__": builtins}
        exec(compile(Path(code_path).read_text(encoding="utf-8"), "<env_gen>", "exec"), ns, ns)  # noqa: S102
        cls = ns.get(class_name)
        if cls is None:
            q.put(("err", f"class {class_name} not found"))
            return
        env = cls()
        env.reset()
        a = env.action_space.sample()
        env.step(a)
        if run_validate_dynamics:
            vd = getattr(env, "validate_dynamics", None)
            if not callable(vd):
                q.put(("err", "validate_dynamics is missing or not callable"))
                return
            vd()
        q.put(("ok", None))
    except Exception as e:  # noqa: BLE001
        q.put(("err", f"{type(e).__name__}: {e}"))


def runtime_test_env_code(
    code: str,
    *,
    class_name: str | None,
    timeout_sec: float = 10.0,
    run_validate_dynamics: bool = False,
    extra_required_methods: tuple[str, ...] = (),
) -> EnvValidationResult:
    vr = validate_env_code(code, extra_required_methods=extra_required_methods)
    if not vr.valid:
        return vr
    cname = class_name or vr.class_name
    if not cname:
        return EnvValidationResult(
            valid=False,
            ast_errors=vr.ast_errors,
            error="Could not determine Env class name.",
            runtime_test_passed=False,
        )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        path = f.name

    q: multiprocessing.Queue = multiprocessing.Queue()
    proc = multiprocessing.Process(
        target=_runtime_worker,
        args=(path, cname, q, run_validate_dynamics),
    )
    proc.start()
    proc.join(timeout=timeout_sec)
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass

    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=2)
        return EnvValidationResult(
            valid=False,
            ast_errors=[],
            error="Runtime timeout after 10s",
            runtime_test_passed=False,
            class_name=cname,
        )

    if q.empty():
        return EnvValidationResult(
            valid=False,
            ast_errors=[],
            error="Runtime check produced no result",
            runtime_test_passed=False,
            class_name=cname,
        )

    kind, msg = q.get()
    if kind == "ok":
        return EnvValidationResult(valid=True, ast_errors=[], error=None, runtime_test_passed=True, class_name=cname)
    return EnvValidationResult(valid=False, ast_errors=[], error=str(msg), runtime_test_passed=False, class_name=cname)


def runtime_test_parallel_env_code(
    code: str,
    *,
    class_name: str | None,
    timeout_sec: float = 10.0,
    run_validate_dynamics: bool = False,
    extra_required_methods: tuple[str, ...] = (),
) -> EnvValidationResult:
    vr = validate_parallel_env_code(code, extra_required_methods=extra_required_methods)
    if not vr.valid:
        return vr
    cname = class_name or vr.class_name
    if not cname:
        return EnvValidationResult(
            valid=False,
            ast_errors=vr.ast_errors,
            error="Could not determine ParallelEnv class name.",
            runtime_test_passed=False,
        )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        path = f.name

    q: multiprocessing.Queue = multiprocessing.Queue()
    proc = multiprocessing.Process(
        target=_runtime_worker_parallel,
        args=(path, cname, q, run_validate_dynamics),
    )
    proc.start()
    proc.join(timeout=timeout_sec)
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass

    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=2)
        return EnvValidationResult(
            valid=False,
            ast_errors=[],
            error="ParallelEnv runtime timeout after 10s",
            runtime_test_passed=False,
            class_name=cname,
        )

    if q.empty():
        return EnvValidationResult(
            valid=False,
            ast_errors=[],
            error="ParallelEnv runtime check produced no result",
            runtime_test_passed=False,
            class_name=cname,
        )

    kind, msg = q.get()
    if kind == "ok":
        return EnvValidationResult(valid=True, ast_errors=[], error=None, runtime_test_passed=True, class_name=cname)
    return EnvValidationResult(valid=False, ast_errors=[], error=str(msg), runtime_test_passed=False, class_name=cname)


def validate_env_code_full(
    code: str,
    *,
    extra_required_methods: tuple[str, ...] = (),
    run_validate_dynamics: bool = False,
) -> EnvValidationResult:
    """AST validate + subprocess runtime test (10s timeout)."""
    vr = validate_env_code(code, extra_required_methods=extra_required_methods)
    if not vr.valid:
        return vr
    return runtime_test_env_code(
        code,
        class_name=vr.class_name,
        run_validate_dynamics=run_validate_dynamics,
        extra_required_methods=extra_required_methods,
    )


def validate_parallel_env_code_full(
    code: str,
    *,
    extra_required_methods: tuple[str, ...] = (),
    run_validate_dynamics: bool = False,
) -> EnvValidationResult:
    """AST validate + subprocess runtime smoke test for PettingZoo ParallelEnv codegen."""
    vr = validate_parallel_env_code(code, extra_required_methods=extra_required_methods)
    if not vr.valid:
        return vr
    return runtime_test_parallel_env_code(
        code,
        class_name=vr.class_name,
        run_validate_dynamics=run_validate_dynamics,
        extra_required_methods=extra_required_methods,
    )


def gate_synthesized_env_for_training(
    code: str,
    *,
    require_validate_dynamics: bool = True,
) -> EnvValidationResult:
    """
    Zero-hallucination guard: formal AST contract + sandbox + optional 100-step dynamics check.
    """
    from k_llm_toc.llm.formal_verifier import verify_synthesized_env_contract

    fc = verify_synthesized_env_contract(code)
    if not fc.ok:
        return EnvValidationResult(
            valid=False,
            ast_errors=list(fc.errors),
            error="Formal env contract failed: " + "; ".join(fc.errors),
            runtime_test_passed=False,
        )
    extra = ("validate_dynamics",) if require_validate_dynamics else ()
    return validate_env_code_full(
        code,
        extra_required_methods=extra,
        run_validate_dynamics=require_validate_dynamics,
    )


def gate_synthesized_parallel_env_for_training(
    code: str,
    *,
    require_validate_dynamics: bool = True,
) -> EnvValidationResult:
    """Formal + sandbox gate for LLM-generated PettingZoo ParallelEnv (18/16 MAPPO contract)."""
    from k_llm_toc.llm.formal_verifier import verify_synthesized_parallel_env_contract

    fc = verify_synthesized_parallel_env_contract(code)
    if not fc.ok:
        return EnvValidationResult(
            valid=False,
            ast_errors=list(fc.errors),
            error="Formal parallel env contract failed: " + "; ".join(fc.errors),
            runtime_test_passed=False,
        )
    extra = ("validate_dynamics",) if require_validate_dynamics else ()
    return validate_parallel_env_code_full(
        code,
        extra_required_methods=extra,
        run_validate_dynamics=require_validate_dynamics,
    )
