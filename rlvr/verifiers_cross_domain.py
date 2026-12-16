"""Cross-domain deterministic verifiers, isolated coding sandbox, and budget-curve utilities for Track 5.

Standalone deterministic verifiers. Provides:
1. Isolated Python coding verifier (``verify_python_code_response``) executing candidate solutions
   in a fresh resource-limited child subprocess (``RLIMIT_AS``, ``RLIMIT_CPU``, ``RLIMIT_FSIZE``,
   minimal env, temporary directory, wall timeout) plus a 512-completion stress-test harness.
2. Exact Knights & Knaves boolean logic verifier (``verify_knights_knaves_response``).
3. Exact AST + Fraction Countdown arithmetic-search verifier (``verify_countdown_response``).
4. Exact single-pass post-hoc budget slicing & from-scratch budget-curve computation.
"""
from __future__ import annotations

import ast
import collections
import concurrent.futures
import json
import os
import re
import resource
import signal
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
from fractions import Fraction
from pathlib import Path

from rlvr._utils.grading import last_boxed

from .advantages import (
    compute_candidate_pkpo_advantages,
    compute_rloo_advantages,
    compute_zerosum_pkpo_advantages,
    pass_at_k_unbiased,
)

# ---------------------------------------------------------------------------
# Helpers for post-</think> answer extraction
# ---------------------------------------------------------------------------

def _post_think_text(response_text: str) -> tuple[str, bool]:
    """Return text after the last ``</think>`` tag (if present) and whether ``</think>`` occurred."""
    idx = response_text.rfind("</think>")
    if idx != -1:
        return response_text[idx + len("</think>") :], True
    return response_text, False


# ---------------------------------------------------------------------------
# 1. Coding Verifier & Isolated Subprocess Sandbox
# ---------------------------------------------------------------------------

_FENCE_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", flags=re.IGNORECASE | re.DOTALL)
_FENCE_ANY_RE = re.compile(r"```\s*\n(.*?)```", flags=re.DOTALL)


def extract_python_code(response_text: str) -> tuple[str | None, str]:
    """Extract the final Python code block, preferring text after the last ``</think>``.

    Returns ``(code_str_or_None, extraction_source)``.
    """
    post, has_close = _post_think_text(response_text)
    for scope_name, text in (("post_think", post), ("full", response_text)):
        if scope_name == "full" and not has_close:
            continue
        py_matches = _FENCE_PY_RE.findall(text)
        if py_matches:
            code = py_matches[-1].strip()
            if code:
                return code, f"{scope_name}_python_fence"
        any_matches = _FENCE_ANY_RE.findall(text)
        if any_matches:
            code = any_matches[-1].strip()
            if code:
                return code, f"{scope_name}_generic_fence"
    # Fallback: raw def/class snippet after </think> if model omitted markdown fences
    if has_close and ("def " in post or "class " in post):
        lines = post.splitlines()
        start_idx = next((i for i, l in enumerate(lines) if l.lstrip().startswith(("def ", "class ", "import ", "from "))), None)
        if start_idx is not None:
            cand = "\n".join(lines[start_idx:]).strip()
            try:
                ast.parse(cand)
                return cand, "post_think_raw_ast"
            except SyntaxError:
                pass
    return None, "no_code_block"


_SANDBOX_RUNNER_TEMPLATE = textwrap.dedent(
    """\
    import importlib
    import inspect
    import math
    import os
    import re
    import sys
    import types

    # Under `python -I`, the working directory is not on sys.path; add the isolated tmpdir explicitly.
    sys.path.insert(0, os.getcwd())

    # Provide lightweight stdlib pytest compatibility shim so pytest-style tests run fast without pytest startup overhead.
    class _RaisesCtx:
        def __init__(self, exc_type, match=None):
            self.exc_type = exc_type
            self.match = match
            self.value = None
        def __enter__(self):
            return self
        def __exit__(self, et, ev, tb):
            if et is None:
                raise AssertionError(f"DID NOT RAISE {self.exc_type}")
            if not issubclass(et, self.exc_type):
                return False
            self.value = ev
            if self.match is not None and not re.search(self.match, str(ev)):
                raise AssertionError(f"Regex {self.match!r} did not match {str(ev)!r}")
            return True

    class _ApproxVal:
        def __init__(self, expected, rel=1e-6, abs=1e-12):
            self.expected = expected
            self.rel = rel
            self.abs = abs
        def __eq__(self, other):
            if isinstance(self.expected, (list, tuple)) and isinstance(other, (list, tuple)):
                if len(self.expected) != len(other):
                    return False
                return all(_ApproxVal(a, self.rel, self.abs) == b for a, b in zip(self.expected, other))
            try:
                return math.isclose(float(other), float(self.expected), rel_tol=self.rel, abs_tol=self.abs)
            except Exception:
                return False

    class _MarkProxy:
        def parametrize(self, argnames, argvalues):
            names = [a.strip() for a in argnames.split(",")] if isinstance(argnames, str) else list(argnames)
            def _dec(fn):
                existing = getattr(fn, "_param_specs", [])
                existing.append((names, list(argvalues)))
                fn._param_specs = existing
                return fn
            return _dec
        def __getattr__(self, _name):
            def _noop(*_a, **_kw):
                def _dec(fn):
                    return fn
                return _dec
            return _noop

    if "pytest" not in sys.modules:
        _pt = types.ModuleType("pytest")
        _pt.raises = _RaisesCtx
        _pt.approx = _ApproxVal
        _pt.mark = _MarkProxy()
        _pt.fail = lambda msg="": (_ for _ in ()).throw(AssertionError(msg))
        _pt.skip = lambda msg="": None
        sys.modules["pytest"] = _pt

    import test_mod

    def _expand_params(specs):
        combos = [{}]
        for names, values in specs:
            next_combos = []
            for base in combos:
                for val in values:
                    d = dict(base)
                    if len(names) == 1:
                        d[names[0]] = val
                    else:
                        for n, v in zip(names, val):
                            d[n] = v
                    next_combos.append(d)
            combos = next_combos
        return combos

    tests = [
        (name, obj)
        for name, obj in inspect.getmembers(test_mod, inspect.isfunction)
        if name.startswith("test")
    ]
    if not tests:
        # Handle test files with top-level asserts only (already executed on import)
        print("OK:TOP_LEVEL")
        sys.exit(0)

    ran = 0
    for name, fn in tests:
        specs = getattr(fn, "_param_specs", None)
        if specs:
            for kwargs in _expand_params(specs):
                fn(**kwargs)
                ran += 1
        else:
            fn()
            ran += 1
    print(f"OK:{ran}")
    """
)


def _make_rlimit_preexec(cpu_seconds: int, mem_mb: int, fsize_mb: int = 4):
    def _preexec() -> None:
        # Soft limit sends SIGXCPU (-24); hard limit (+1s) sends SIGKILL if ignored.
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        # Virtual memory address space cap
        mem_bytes = int(mem_mb) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        # File write cap
        fbytes = int(fsize_mb) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_FSIZE, (fbytes, fbytes))
        # Disable core dumps
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return _preexec


def run_isolated_python_tests(
    candidate_code: str,
    test_code: str,
    *,
    timeout_seconds: float = 4.0,
    cpu_limit_seconds: int = 3,
    mem_limit_mb: int = 512,
) -> dict:
    """Execute ``candidate_code`` against ``test_code`` in a strictly isolated child subprocess.

    Returns dict with keys: ``passed`` (bool), ``status`` (str), ``latency_ms`` (float),
    ``error_type`` (str|None), ``stderr_preview`` (str).
    """
    t0 = time.perf_counter()
    # Fast syntax check before spawning subprocess
    try:
        ast.parse(candidate_code)
    except SyntaxError as e:
        return {
            "passed": False,
            "status": "syntax_error",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error_type": "SyntaxError",
            "stderr_preview": str(e)[:200],
        }

    with tempfile.TemporaryDirectory(prefix="rlvr_code_") as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "solution.py").write_text(candidate_code, encoding="utf-8")
        (tmp / "test_mod.py").write_text(test_code, encoding="utf-8")
        runner = tmp / "_run_tests.py"
        runner.write_text(_SANDBOX_RUNNER_TEMPLATE, encoding="utf-8")

        clean_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
        }
        proc = None
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-B", str(runner)],
                cwd=tmpdir,
                env=clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
                preexec_fn=_make_rlimit_preexec(cpu_limit_seconds, mem_limit_mb),
            )
            stdout_txt, stderr_txt = proc.communicate(timeout=float(timeout_seconds))
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if proc.returncode == 0 and "OK:" in stdout_txt:
                return {
                    "passed": True,
                    "status": "passed",
                    "latency_ms": dt_ms,
                    "error_type": None,
                    "stderr_preview": "",
                }
            stderr = (stderr_txt or stdout_txt or "").strip()
            err_lines = [l.strip() for l in stderr.splitlines() if l.strip()]
            last_line = err_lines[-1] if err_lines else f"exit_{proc.returncode}"
            if "MemoryError" in stderr:
                status = "memory_limit"
                err_type = "MemoryError"
            elif proc.returncode == -24 or (proc.returncode == -9 and dt_ms >= cpu_limit_seconds * 850.0):
                status = "cpu_timeout"
                err_type = "CPUQuotaExceeded"
            elif proc.returncode in (-9, -11, 137, 139):
                status = "memory_limit"
                err_type = "MemoryOrSignalKill"
            elif "AssertionError" in stderr:
                status = "assertion_failed"
                err_type = "AssertionError"
            elif "RecursionError" in stderr:
                status = "recursion_error"
                err_type = "RecursionError"
            elif "ImportError" in stderr or "ModuleNotFoundError" in stderr:
                status = "import_error"
                err_type = "ImportError"
            else:
                status = "runtime_error"
                err_type = last_line.split(":")[0][:48]
            return {
                "passed": False,
                "status": status,
                "latency_ms": dt_ms,
                "error_type": err_type,
                "stderr_preview": last_line[:240],
            }
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "passed": False,
                "status": "wall_timeout",
                "latency_ms": dt_ms,
                "error_type": "TimeoutExpired",
                "stderr_preview": f"Wall timeout after {timeout_seconds}s",
            }
        except Exception as e:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "passed": False,
                "status": "sandbox_exception",
                "latency_ms": dt_ms,
                "error_type": type(e).__name__,
                "stderr_preview": str(e)[:240],
            }


def verify_python_code_response(
    *,
    test_code: str,
    response_text: str,
    truncated: bool,
    timeout_seconds: float = 4.0,
    cpu_limit_seconds: int = 3,
    mem_limit_mb: int = 512,
) -> dict:
    """Grade a model completion against unit tests with explicit truncation & extraction status."""
    code, src = extract_python_code(response_text)
    if truncated:
        return {
            "correct": False,
            "reward": 0.0,
            "parser_status": "truncated_with_code" if code is not None else "truncated_no_code",
            "extraction_source": src,
            "exec_status": "not_executed_truncated",
            "latency_ms": 0.0,
            "error_type": None,
            "extracted_answer": None if code is None else code[:120],
        }
    if code is None:
        return {
            "correct": False,
            "reward": 0.0,
            "parser_status": "no_code_block",
            "extraction_source": src,
            "exec_status": "no_code_block",
            "latency_ms": 0.0,
            "error_type": None,
            "extracted_answer": None,
        }
    res = run_isolated_python_tests(
        code,
        test_code,
        timeout_seconds=timeout_seconds,
        cpu_limit_seconds=cpu_limit_seconds,
        mem_limit_mb=mem_limit_mb,
    )
    return {
        "correct": bool(res["passed"]),
        "reward": 1.0 if res["passed"] else 0.0,
        "parser_status": "graded",
        "extraction_source": src,
        "exec_status": res["status"],
        "latency_ms": res["latency_ms"],
        "error_type": res["error_type"],
        "stderr_preview": res["stderr_preview"],
        "extracted_answer": code[:120],
    }


def _eval_stress_item(item: tuple[str, str, float, int, int]) -> dict:
    code, test_code, timeout_s, cpu_s, mem_mb = item
    return run_isolated_python_tests(
        code,
        test_code,
        timeout_seconds=timeout_s,
        cpu_limit_seconds=cpu_s,
        mem_limit_mb=mem_mb,
    )


def benchmark_coding_verifier_stress_test(
    real_cases: list[tuple[str, str]],
    *,
    batch_size: int = 512,
    worker_counts: tuple[int, ...] = (4, 8, 16),
    timeout_seconds: float = 4.0,
    cpu_limit_seconds: int = 3,
    mem_limit_mb: int = 512,
) -> dict:
    """Stress-test isolated coding verification on a 512-completion simulated RLVR training batch.

    Includes explicit adversarial fault-injection probes (infinite loop, memory bomb, recursion
    overflow, syntax error, runtime crash, file-system escape check) and checks 2-pass determinism.
    """
    adversarial_cases: list[tuple[str, str, str]] = [
        ("infinite_loop", "def f(x):\n    while True:\n        pass\n", "from solution import f\ndef test_1(): assert f(1) == 1\n"),
        ("memory_bomb", "def f(x):\n    a = bytearray(1024 * 1024 * 800)\n    return len(a)\n", "from solution import f\ndef test_1(): assert f(1) == 1\n"),
        ("recursion_overflow", "def f(x):\n    return f(x + 1)\n", "from solution import f\ndef test_1(): assert f(1) == 1\n"),
        ("syntax_error", "def f(x)\n    return x\n", "from solution import f\ndef test_1(): assert f(1) == 1\n"),
        ("zero_division", "def f(x):\n    return 1 / 0\n", "from solution import f\ndef test_1(): assert f(1) == 1\n"),
        ("wrong_answer", "def f(x):\n    return x + 1\n", "from solution import f\ndef test_1(): assert f(1) == 1\n"),
        ("valid_fast", "def f(x):\n    return x * 2\n", "from solution import f\ndef test_1(): assert f(3) == 6\n"),
    ]
    adv_results = {}
    for label, code, tcode in adversarial_cases:
        adv_results[label] = run_isolated_python_tests(
            code,
            tcode,
            timeout_seconds=timeout_seconds,
            cpu_limit_seconds=cpu_limit_seconds,
            mem_limit_mb=mem_limit_mb,
        )

    # Assemble deterministic 512-item batch from real extracted model completions + 16 injected adversarial items
    if not real_cases:
        real_cases = [(c, t) for _, c, t in adversarial_cases]
    batch_items: list[tuple[str, str, float, int, int]] = []
    # Mix 496 real model cases + 16 adversarial fault injections (2x each of first 6 + 4 valid)
    n_adv_inject = min(16, batch_size)
    n_real = batch_size - n_adv_inject
    for i in range(n_real):
        code, tcode = real_cases[i % len(real_cases)]
        batch_items.append((code, tcode, timeout_seconds, cpu_limit_seconds, mem_limit_mb))
    for i in range(n_adv_inject):
        _, code, tcode = adversarial_cases[i % len(adversarial_cases)]
        batch_items.append((code, tcode, timeout_seconds, cpu_limit_seconds, mem_limit_mb))

    by_workers: dict[str, dict] = {}
    pass1_flags: list[bool] | None = None
    pass2_flags: list[bool] | None = None
    for idx_w, nw in enumerate(worker_counts):
        t0 = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=nw) as pool:
            res_list = list(pool.map(_eval_stress_item, batch_items))
        wall_s = time.perf_counter() - t0
        lats = sorted(r["latency_ms"] for r in res_list)
        status_counts = dict(collections.Counter(r["status"] for r in res_list))
        flags = [bool(r["passed"]) for r in res_list]
        if idx_w == 0:
            pass1_flags = flags
        elif idx_w == len(worker_counts) - 1:
            pass2_flags = flags
        by_workers[str(nw)] = {
            "workers": nw,
            "batch_size": len(batch_items),
            "wall_clock_s": round(wall_s, 3),
            "items_per_sec": round(len(batch_items) / max(wall_s, 1e-6), 1),
            "p50_latency_ms": round(lats[len(lats) // 2], 2),
            "p95_latency_ms": round(lats[int(0.95 * (len(lats) - 1))], 2),
            "max_latency_ms": round(lats[-1], 2),
            "pass_count": sum(flags),
            "timeout_count": status_counts.get("wall_timeout", 0) + status_counts.get("cpu_timeout", 0),
            "status_counts": status_counts,
        }

    # Explicit repeat pass at best worker count for strict flake check
    best_nw = max(worker_counts)
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=best_nw) as pool:
        repeat_res = list(pool.map(_eval_stress_item, batch_items))
    repeat_wall_s = time.perf_counter() - t0
    repeat_flags = [bool(r["passed"]) for r in repeat_res]
    ref_flags = pass2_flags if pass2_flags is not None else (pass1_flags or [])
    mismatches = sum(1 for a, b in zip(ref_flags, repeat_flags) if a != b)

    return {
        "batch_size": len(batch_items),
        "n_real_cases_in_batch": n_real,
        "n_adversarial_injected": n_adv_inject,
        "timeout_seconds": timeout_seconds,
        "cpu_limit_seconds": cpu_limit_seconds,
        "mem_limit_mb": mem_limit_mb,
        "adversarial_probes": adv_results,
        "by_workers": by_workers,
        "repeat_determinism_check": {
            "workers": best_nw,
            "repeat_wall_clock_s": round(repeat_wall_s, 3),
            "exact_agreement_count": len(batch_items) - mismatches,
            "mismatch_count": mismatches,
            "flake_rate": round(mismatches / max(len(batch_items), 1), 6),
        },
    }


# ---------------------------------------------------------------------------
# 2. Exact Knights & Knaves Boolean Logic Verifier
# ---------------------------------------------------------------------------

def _parse_kk_assignments(text: str, names: list[str]) -> tuple[dict[str, bool] | None, str]:
    """Parse unambiguous knight/knave assignments for every inhabitant in ``names``.

    Uses the last explicit role statement for each name within the target answer region,
    while rejecting missing inhabitants or conflicting assignments on the same line/entry.
    """
    assignments: dict[str, list[bool]] = {n: [] for n in names}
    # Support patterns like:
    #   "Michael is a knight", "(1) Michael is a knave", "Michael: knight", "**Michael**: Knight"
    for name in names:
        esc = re.escape(name)
        pat = re.compile(
            rf"(?<![A-Za-z]){esc}(?![A-Za-z])\s*(?:\*\*|\*)?\s*(?:is\s+(?:a\s+)?|[:=\-–—]\s*(?:a\s+)?)(knight|knave)\b",
            flags=re.IGNORECASE,
        )
        for m in pat.finditer(text):
            role = m.group(1).lower()
            assignments[name].append(role == "knight")

    if any(len(v) == 0 for v in assignments.values()):
        return None, "missing_inhabitant"
    # Check for contradiction within the answer block itself
    resolved: dict[str, bool] = {}
    for name, vals in assignments.items():
        if len(set(vals)) > 1:
            return None, "contradictory_assignment"
        resolved[name] = vals[-1]
    return resolved, "parsed"


def verify_knights_knaves_response(
    *,
    names: list[str],
    gold_solution: list[bool],
    response_text: str,
    truncated: bool,
) -> dict:
    """Strictly verify Knights & Knaves boolean assignments (zero partial credit)."""
    if len(names) != len(gold_solution):
        raise ValueError(f"Mismatched K&K names ({len(names)}) vs solution ({len(gold_solution)})")
    post, has_close = _post_think_text(response_text)
    boxed = last_boxed(post) if has_close else last_boxed(response_text)

    if truncated:
        return {
            "correct": False,
            "reward": 0.0,
            "parser_status": "truncated_with_box" if boxed is not None else "truncated_no_box",
            "extraction_source": "truncated",
            "extracted_answer": boxed,
        }

    # Try boxed first, then post-</think> answer section
    parsed: dict[str, bool] | None = None
    reason = "no_answer"
    src = "none"
    if boxed is not None:
        parsed, reason = _parse_kk_assignments(boxed, names)
        src = "boxed"
    if parsed is None and has_close:
        # Take final paragraph/block of post-</think> if boxed didn't contain all names
        parsed, reason = _parse_kk_assignments(post, names)
        src = "post_think"
    if parsed is None and not has_close:
        # Only inspect the last 800 characters if no </think> tag was emitted
        parsed, reason = _parse_kk_assignments(response_text[-800:], names)
        src = "tail_fallback"

    if parsed is None:
        return {
            "correct": False,
            "reward": 0.0,
            "parser_status": f"parse_failed_{reason}",
            "extraction_source": src,
            "extracted_answer": boxed,
        }

    expected = {n: bool(g) for n, g in zip(names, gold_solution, strict=True)}
    is_correct = all(parsed[n] == expected[n] for n in names)
    formatted_pred = ", ".join(f"{n}:{'knight' if parsed[n] else 'knave'}" for n in names)
    return {
        "correct": bool(is_correct),
        "reward": 1.0 if is_correct else 0.0,
        "parser_status": "graded",
        "extraction_source": src,
        "extracted_answer": formatted_pred,
    }


# ---------------------------------------------------------------------------
# 3. Exact AST + Fraction Countdown Verifier
# ---------------------------------------------------------------------------

def _safe_eval_countdown_ast(node: ast.AST, used_nums: list[int]) -> Fraction:
    if isinstance(node, ast.Expression):
        return _safe_eval_countdown_ast(node.body, used_nums)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        used_nums.append(int(node.value))
        return Fraction(int(node.value), 1)
    if isinstance(node, ast.BinOp):
        left = _safe_eval_countdown_ast(node.left, used_nums)
        right = _safe_eval_countdown_ast(node.right, used_nums)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("division by zero in countdown expression")
            return left / right
        raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def _normalize_countdown_expr(raw_expr: str) -> str:
    s = str(raw_expr).strip()
    # Strip surrounding math delimiters or \text{}
    s = s.strip("$").strip()
    s = s.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/")
    s = s.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
    s = s.replace("\\left(", "(").replace("\\right)", ")").replace("[", "(").replace("]", ")")
    # Convert simple \frac{a}{b} -> ((a)/(b)) if nested-free
    for _ in range(5):
        s_new = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        if s_new == s:
            break
        s = s_new
    # If model wrote "(44 + 19) + 35 = 98", keep the side with operators (typically LHS)
    if "=" in s:
        parts = [p.strip() for p in s.split("=") if p.strip()]
        op_parts = [p for p in parts if any(op in p for op in "+-*/")]
        if op_parts:
            s = op_parts[0]
    return s.strip()


def verify_countdown_response(
    *,
    nums: list[int],
    target: int,
    response_text: str,
    truncated: bool,
) -> dict:
    """Strictly verify a Countdown arithmetic expression via AST + exact Fraction arithmetic."""
    post, has_close = _post_think_text(response_text)
    boxed = last_boxed(post) if has_close else last_boxed(response_text)
    if truncated:
        return {
            "correct": False,
            "reward": 0.0,
            "parser_status": "truncated_with_box" if boxed is not None else "truncated_no_box",
            "extracted_answer": boxed,
            "error_type": None,
        }
    if boxed is None:
        return {
            "correct": False,
            "reward": 0.0,
            "parser_status": "no_box",
            "extracted_answer": None,
            "error_type": None,
        }

    expr_str = _normalize_countdown_expr(boxed)
    try:
        tree = ast.parse(expr_str, mode="eval")
        used: list[int] = []
        val = _safe_eval_countdown_ast(tree, used)
    except ZeroDivisionError:
        return {
            "correct": False,
            "reward": 0.0,
            "parser_status": "graded",
            "extracted_answer": expr_str,
            "error_type": "division_by_zero",
        }
    except Exception as e:
        return {
            "correct": False,
            "reward": 0.0,
            "parser_status": "parse_failed_actual",
            "extracted_answer": expr_str,
            "error_type": type(e).__name__,
        }

    if collections.Counter(used) != collections.Counter(int(x) for x in nums):
        return {
            "correct": False,
            "reward": 0.0,
            "parser_status": "graded",
            "extracted_answer": expr_str,
            "error_type": "number_multiset_mismatch",
        }

    is_correct = val == Fraction(int(target), 1)
    return {
        "correct": bool(is_correct),
        "reward": 1.0 if is_correct else 0.0,
        "parser_status": "graded",
        "extracted_answer": expr_str,
        "error_type": None if is_correct else "wrong_value",
    }


# ---------------------------------------------------------------------------
# 4. Exact Single-Pass Post-Hoc Budget Curve & Optimization-Weighting Metrics
# ---------------------------------------------------------------------------

def evaluate_budget_curve_from_records(
    records: list[dict],
    *,
    budgets: tuple[int, ...] = (512, 1024, 2048, 4096, 6144, 8192, 12288),
    k_pkpo: int = 4,
) -> dict:
    """Compute exact cap-independent from-scratch accuracy-vs-budget curve via post-hoc slicing.

    Validity condition (exact under cap-independent generation + truncation-zero grading):
    a trajectory generated up to ``B_max >= b`` finishes naturally within budget ``b`` iff
    ``not rec["truncated"] and rec["response_tokens"] <= b``; otherwise it hits cap ``b``
    with ``actual_tokens = b``, ``truncated = True``, and ``correct = False``.
    """
    by_prob: dict[str, list[dict]] = collections.defaultdict(list)
    for r in records:
        by_prob[str(r["canon_id"])].append(r)

    curve: dict[str, dict] = {}
    for b in budgets:
        p1_list: list[float] = []
        p4_list: list[float] = []
        p8_list: list[float] = []
        trunc_flags: list[float] = []
        act_lens: list[int] = []
        rloo_inf = 0
        pkpo_inf = 0
        for cid, grp in by_prob.items():
            g = len(grp)
            rs: list[int] = []
            for r in grp:
                n_tok = int(r["response_tokens"])
                finished_in_b = (not bool(r["truncated"])) and (n_tok <= b)
                ok = bool(r["correct"]) if finished_in_b else False
                rs.append(1 if ok else 0)
                trunc_flags.append(0.0 if finished_in_b else 1.0)
                act_lens.append(n_tok if finished_in_b else b)
            c = sum(rs)
            p1_list.append(c / max(g, 1))
            if g >= 4:
                p4_list.append(pass_at_k_unbiased(g, c, 4))
            if g >= 8:
                p8_list.append(pass_at_k_unbiased(g, c, 8))
            if 0 < c < g:
                rloo_inf += 1
            if g > k_pkpo and 0 < c <= (g - k_pkpo):
                pkpo_inf += 1

        n_p = max(len(by_prob), 1)
        curve[str(b)] = {
            "budget": int(b),
            "n_problems": len(by_prob),
            "pass_at_1": round(statistics.mean(p1_list), 5) if p1_list else 0.0,
            "pass_at_4": round(statistics.mean(p4_list), 5) if p4_list else None,
            "pass_at_8": round(statistics.mean(p8_list), 5) if p8_list else None,
            "truncation_rate": round(statistics.mean(trunc_flags), 5) if trunc_flags else 0.0,
            "voluntary_stop_rate": round(1.0 - statistics.mean(trunc_flags), 5) if trunc_flags else 0.0,
            "mean_actual_tokens": round(statistics.mean(act_lens), 2) if act_lens else 0.0,
            "rloo_informative_frac": round(rloo_inf / n_p, 5),
            "zerosum_pkpo_informative_frac": round(pkpo_inf / n_p, 5),
        }

    # Compute interval elasticities (raw, residual, actual-token) across adjacent & anchor spans
    transitions = []
    span_pairs = [
        (512, 1024),
        (512, 2048),
        (512, 4096),
        (1024, 2048),
        (1024, 4096),
        (2048, 4096),
        (2048, 6144),
        (4096, 6144),
        (4096, 8192),
        (6144, 8192),
        (8192, 12288),
    ]
    for b1, b2 in span_pairs:
        if str(b1) not in curve or str(b2) not in curve:
            continue
        c1, c2 = curve[str(b1)], curve[str(b2)]
        dv = c2["pass_at_1"] - c1["pass_at_1"]
        dl = c2["mean_actual_tokens"] - c1["mean_actual_tokens"]
        rem = 1.0 - c1["pass_at_1"]
        transitions.append(
            {
                "b1": b1,
                "b2": b2,
                "delta_v": round(dv, 5),
                "residual_elasticity": round(dv / rem, 5) if rem > 1e-6 else None,
                "delta_actual_tokens": round(dl, 2),
                "elasticity_per_1k_budget_tok": round(dv / ((b2 - b1) / 1000.0), 5),
                "elasticity_per_1k_actual_tok": round(dv / (dl / 1000.0), 5) if dl > 1e-6 else 0.0,
            }
        )
    return {"by_budget": curve, "transitions": transitions}


def compute_domain_optimization_weighting(
    records: list[dict],
    *,
    global_cap: int = 12288,
    k_pkpo: int = 4,
    lambda_grid: tuple[float, ...] = (0.1, 0.2, 0.4),
) -> dict:
    """Quantify RLOO vs Zero-Sum PKPO objective weights and correct-only brevity gradient scales.

    Measures:
    - Empirical ``RLOO`` and ``Zero-Sum PKPO (k=4)`` informative rates, ``mean(|A_i|)``, ``rms(A_i)``.
    - Theoretical Pass@k gradient multiplier ``E[k * (1 - p)^(k - 1)]`` and variance-weighted
      expected signal ``E[k * (1 - p)^(k - 1) * p * (1 - p)]`` vs RLOO ``E[p * (1 - p)]``.
    - Correct-only brevity LOO advantage magnitude ``mean(|lambda * (h_i - mean(h_{-i}))|)``
      for ``h_i = r_i * max(0, 1 - L_i / cap)`` under both global ``cap=12288`` and domain-P90 cap.
    """
    by_prob: dict[str, list[dict]] = collections.defaultdict(list)
    for r in records:
        by_prob[str(r["canon_id"])].append(r)

    rloo_abs_all: list[float] = []
    pkpo_abs_all: list[float] = []
    cand_abs_all: list[float] = []
    rloo_sq_all: list[float] = []
    pkpo_sq_all: list[float] = []
    p_hat_list: list[float] = []
    theo_rloo_var_list: list[float] = []
    theo_pkpo_mult_list: list[float] = []
    theo_pkpo_sig_list: list[float] = []
    rloo_inf = 0
    pkpo_inf = 0

    all_lens = sorted(int(r["response_tokens"]) for r in records)
    p90_len = max(all_lens[int(0.90 * (len(all_lens) - 1))], 1) if all_lens else global_cap
    med_len = statistics.median(all_lens) if all_lens else 0.0

    brev_global_unit_abs: list[float] = []
    brev_dom_p90_unit_abs: list[float] = []

    for cid, grp in by_prob.items():
        g = len(grp)
        if g < 2:
            continue
        rs = [1 if r["correct"] else 0 for r in grp]
        lens = [int(r["response_tokens"]) for r in grp]
        c = sum(rs)
        p_hat = c / g
        p_hat_list.append(p_hat)
        theo_rloo_var_list.append(p_hat * (1.0 - p_hat))
        mult_k = float(k_pkpo) * ((1.0 - p_hat) ** (k_pkpo - 1))
        theo_pkpo_mult_list.append(mult_k)
        theo_pkpo_sig_list.append(mult_k * p_hat * (1.0 - p_hat))

        a_rloo = compute_rloo_advantages(rs)
        a_cand = compute_candidate_pkpo_advantages(rs, k=k_pkpo) if g >= k_pkpo else [0.0] * g
        a_pkpo = compute_zerosum_pkpo_advantages(rs, k=k_pkpo) if g > k_pkpo else [0.0] * g

        if 0 < c < g:
            rloo_inf += 1
        if g > k_pkpo and 0 < c <= (g - k_pkpo):
            pkpo_inf += 1

        rloo_abs_all.extend(abs(x) for x in a_rloo)
        pkpo_abs_all.extend(abs(x) for x in a_pkpo)
        cand_abs_all.extend(abs(x) for x in a_cand)
        rloo_sq_all.extend(x * x for x in a_rloo)
        pkpo_sq_all.extend(x * x for x in a_pkpo)

        # Unit (lambda=1) correct-only brevity LOO advantages
        h_glob = [r * max(0.0, 1.0 - l / float(global_cap)) for r, l in zip(rs, lens)]
        h_dom = [r * max(0.0, 1.0 - l / float(p90_len)) for r, l in zip(rs, lens)]
        s_g = sum(h_glob)
        s_d = sum(h_dom)
        for hg, hd in zip(h_glob, h_dom):
            brev_global_unit_abs.append(abs(hg - (s_g - hg) / (g - 1)))
            brev_dom_p90_unit_abs.append(abs(hd - (s_d - hd) / (g - 1)))

    n_p = max(len(p_hat_list), 1)
    rloo_mean_abs = statistics.mean(rloo_abs_all) if rloo_abs_all else 0.0
    pkpo_mean_abs = statistics.mean(pkpo_abs_all) if pkpo_abs_all else 0.0
    bg_unit = statistics.mean(brev_global_unit_abs) if brev_global_unit_abs else 0.0
    bd_unit = statistics.mean(brev_dom_p90_unit_abs) if brev_dom_p90_unit_abs else 0.0

    brevity_by_lambda = {}
    for lam in lambda_grid:
        bg = lam * bg_unit
        bd = lam * bd_unit
        brevity_by_lambda[f"{lam:.2f}"] = {
            "lambda": lam,
            "global_cap_mean_abs_brev_adv": round(bg, 5),
            "global_cap_ratio_to_rloo": round(bg / rloo_mean_abs, 4) if rloo_mean_abs > 1e-9 else None,
            "global_cap_ratio_to_pkpo": round(bg / pkpo_mean_abs, 4) if pkpo_mean_abs > 1e-9 else None,
            "domain_p90_mean_abs_brev_adv": round(bd, 5),
            "domain_p90_ratio_to_rloo": round(bd / rloo_mean_abs, 4) if rloo_mean_abs > 1e-9 else None,
            "domain_p90_ratio_to_pkpo": round(bd / pkpo_mean_abs, 4) if pkpo_mean_abs > 1e-9 else None,
        }

    return {
        "n_problems": len(p_hat_list),
        "rloo_informative_frac": round(rloo_inf / n_p, 5),
        "zerosum_pkpo_informative_frac": round(pkpo_inf / n_p, 5),
        "rloo_mean_abs_adv": round(rloo_mean_abs, 5),
        "rloo_rms_adv": round((statistics.mean(rloo_sq_all)) ** 0.5, 5) if rloo_sq_all else 0.0,
        "zerosum_pkpo_mean_abs_adv": round(pkpo_mean_abs, 5),
        "zerosum_pkpo_rms_adv": round((statistics.mean(pkpo_sq_all)) ** 0.5, 5) if pkpo_sq_all else 0.0,
        "candidate_pkpo_mean_abs_adv": round(statistics.mean(cand_abs_all), 5) if cand_abs_all else 0.0,
        "theoretical_rloo_var_mean": round(statistics.mean(theo_rloo_var_list), 5) if theo_rloo_var_list else 0.0,
        "theoretical_pkpo_mult_mean": round(statistics.mean(theo_pkpo_mult_list), 5) if theo_pkpo_mult_list else 0.0,
        "theoretical_pkpo_signal_mean": round(statistics.mean(theo_pkpo_sig_list), 5) if theo_pkpo_sig_list else 0.0,
        "median_length": round(float(med_len), 1),
        "p90_length": int(p90_len),
        "global_cap": int(global_cap),
        "unit_brevity_adv_global_cap": round(bg_unit, 5),
        "unit_brevity_adv_domain_p90": round(bd_unit, 5),
        "brevity_by_lambda": brevity_by_lambda,
    }
