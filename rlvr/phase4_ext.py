"""Phase 4-Extension Evaluators & Erroneous-State Bank Builders (Stages 4X.A -> 4X.C).

Closes the cross-domain causal recovery and independent coding benchmark gaps
without retraining any checkpoint (all 13 Stage-2 checkpoints remain frozen):
  - Block 1: Countdown 4_nums s_err recovery bank & 13-checkpoint K=16 evaluator
             (disjoint unseen 4_nums problems; verified active arithmetic/constraint errors).
  - Block 2: HumanEval+ (164 problems, EvalPlus 80x expanded tests, G=8) independent
             external coding benchmark with isolated subprocess execution.
  - Block 3: Coding (KodCode) s_err recovery bank & 13-checkpoint K=16 evaluator
             (disjoint gold-verified KodCode problems; mid-think unit-test-failing drafts
             and manually audited active-bug prefixes).

Follows the exact Stage 4A Trajectory Persistence & Round-Trip Contract:
  - Full continuation/response text and token_ids persisted per rollout.
  - Exact pure-CPU round-trip summary reconstruction asserted after every run.
  - Identical decoding contract: T=0.80, top_p=1.00, top_k=-1, cap=12,288, --enforce-eager.
"""
from __future__ import annotations

import argparse
import ast
import collections
import concurrent.futures
import json
import multiprocessing
import os
import random
import re
import resource
import signal
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

from rlvr._utils.data import DecontaminationPolicy, OverlapIndex, decontam_tokenize, tokenize
from rlvr._utils.metrics import compute_repetition_rate

from rlvr.e0d_datasets import canonical_id_from_text
from rlvr.e0e_endpoints import make_pilot_seed
from rlvr.e0f_cross_domain import (
    _build_coding_holdout_index,
    _gold_code_check_worker,
    _is_coding_contaminated,
    build_coding_prompt_text,
    build_countdown_prompt_text,
)
from rlvr.phase4_eval import (
    BUDGET_BUCKETS,
    REP4_PRIMARY_THRESHOLD,
    _CJK_RE,
    _outcome_4way_rates,
    build_benchmark_summary_from_rows,
    classify_outcome_4way,
    parse_checkpoint_identity,
    reconstruct_benchmark_summary,
    stat_vec,
)
from rlvr.prompting import render_and_verify_prompt, resolve_e0a_stop_tokens, verify_stop_token_ids
from rlvr.train_data import load_jsonl, sha256_file, write_jsonl
from rlvr.verifiers_cross_domain import (
    _normalize_countdown_expr,
    _post_think_text,
    _safe_eval_countdown_ast,
    extract_python_code,
    run_isolated_python_tests,
    verify_countdown_response,
    verify_python_code_response,
)

PHASE4_EXT_VERSION = "phase4_ext_v1.0"
HUMANEVAL_PLUS_GRADER_VERSION = "humaneval_plus_grader_v1.0"
CONT_BUDGET_BUCKETS: tuple[int, ...] = (2048, 4096, 6144, 8192, 12288)

_HE32_BROKEN_LINE = "assert _poly(*candidate(*inp), inp) <= 0.0001"
_HE32_FIXED_LINE = "assert abs(_poly(*inp, candidate(*inp))) <= 1e-4"

# ---------------------------------------------------------------------------
# 1. HumanEval+ Prompt Builder, Code Assembly & Isolated Grader
# ---------------------------------------------------------------------------


def patch_humaneval_plus_test(task_id: str, test_code: str) -> str:
    """Fix the known HF evalplus/humanevalplus HumanEval/32 test bug cleanly."""
    if task_id == "HumanEval/32":
        if _HE32_BROKEN_LINE not in test_code:
            raise ValueError(f"Expected known HF HumanEval/32 bug line not found in {task_id}")
        return test_code.replace(_HE32_BROKEN_LINE, _HE32_FIXED_LINE, 1)
    return test_code


def extract_prompt_preamble(prompt: str, entry_point: str) -> str:
    """Return all lines of HumanEval+ prompt strictly before ``def <entry_point>(``."""
    pat = re.compile(rf"^def\s+{re.escape(entry_point)}\s*\(", flags=re.M)
    m = pat.search(prompt)
    if m is None:
        return ""
    return prompt[: m.start()].rstrip()


def build_humaneval_plus_prompt_text(prompt: str, entry_point: str) -> str:
    """Build native DeepSeek-R1 coding prompt matching our KodCode evaluation style."""
    return (
        "Complete the following Python 3 function according to its specification:\n"
        f"```python\n{prompt.rstrip()}\n```\n\n"
        f"Please reason step by step and then provide your complete, self-contained Python 3 implementation "
        f"(including the exact function definition `{entry_point}` and any required imports) "
        "inside a single ```python ... ``` code block. Do not include test code or extra print statements."
    )


def assemble_humaneval_plus_candidate(prompt: str, entry_point: str, extracted_code: str) -> str:
    """Combine prompt imports/helpers with extracted model code cleanly."""
    code = extracted_code.strip("\n")
    has_def = bool(re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.M))
    if has_def:
        preamble = extract_prompt_preamble(prompt, entry_point)
        if preamble:
            return preamble + "\n\n" + code + "\n"
        return code + "\n"
    # Fallback: model emitted only a function body without signature
    first_nonempty = next((ln for ln in code.splitlines() if ln.strip()), "")
    if first_nonempty and not first_nonempty.startswith((" ", "\t")):
        body = textwrap.indent(code, "    ")
    else:
        body = code
    return prompt.rstrip() + "\n" + body + "\n"


def _make_heplus_preexec(cpu_seconds: int, mem_mb: int, fsize_mb: int = 16):
    def _preexec() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        mem_bytes = int(mem_mb) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        fbytes = int(fsize_mb) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_FSIZE, (fbytes, fbytes))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return _preexec


def run_humaneval_plus_tests(
    candidate_code: str,
    test_code: str,
    entry_point: str,
    *,
    timeout_seconds: float = 15.0,
    cpu_limit_seconds: int = 12,
    mem_limit_mb: int = 4096,
) -> dict[str, Any]:
    """Execute a HumanEval+ candidate against the 80x expanded EvalPlus check(candidate) suite."""
    t0 = time.perf_counter()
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

    with tempfile.TemporaryDirectory(prefix="rlvr_heplus_") as tmpdir:
        tmp = Path(tmpdir)
        script = (
            candidate_code
            + "\n\n"
            + test_code
            + f"\n\nif __name__ == '__main__':\n    check({entry_point})\n    print('OK:HEPLUS')\n"
        )
        run_path = tmp / "run_heplus.py"
        run_path.write_text(script, encoding="utf-8")

        clean_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
        }
        proc = None
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-B", str(run_path)],
                cwd=tmpdir,
                env=clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
                preexec_fn=_make_heplus_preexec(cpu_limit_seconds, mem_limit_mb),
            )
            stdout_txt, stderr_txt = proc.communicate(timeout=float(timeout_seconds))
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if proc.returncode == 0 and "OK:HEPLUS" in stdout_txt:
                return {
                    "passed": True,
                    "status": "passed",
                    "latency_ms": dt_ms,
                    "error_type": None,
                    "stderr_preview": "",
                }
            stderr = (stderr_txt or stdout_txt or "").strip()
            err_lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
            last_line = err_lines[-1] if err_lines else f"exit_{proc.returncode}"
            if "MemoryError" in stderr:
                status, err_type = "memory_limit", "MemoryError"
            elif proc.returncode == -24 or (proc.returncode == -9 and dt_ms >= cpu_limit_seconds * 850.0):
                status, err_type = "cpu_timeout", "CPUQuotaExceeded"
            elif proc.returncode in (-9, -11, 137, 139):
                status, err_type = "memory_limit", "MemoryOrSignalKill"
            elif "AssertionError" in stderr:
                status, err_type = "assertion_failed", "AssertionError"
            elif "RecursionError" in stderr:
                status, err_type = "recursion_error", "RecursionError"
            elif "ImportError" in stderr or "ModuleNotFoundError" in stderr:
                status, err_type = "import_error", "ImportError"
            else:
                status, err_type = "runtime_error", last_line.split(":")[0][:48]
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
            return {
                "passed": False,
                "status": "wall_timeout",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error_type": "TimeoutExpired",
                "stderr_preview": f"Wall timeout after {timeout_seconds}s",
            }
        except Exception as e:
            return {
                "passed": False,
                "status": "sandbox_exception",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error_type": type(e).__name__,
                "stderr_preview": str(e)[:240],
            }


def verify_humaneval_plus_response(
    *,
    prompt: str,
    entry_point: str,
    test_code: str,
    response_text: str,
    truncated: bool,
    timeout_seconds: float = 15.0,
    cpu_limit_seconds: int = 12,
    mem_limit_mb: int = 4096,
) -> dict[str, Any]:
    """Grade a single model completion against HumanEval+."""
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
            "grader_version": HUMANEVAL_PLUS_GRADER_VERSION,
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
            "grader_version": HUMANEVAL_PLUS_GRADER_VERSION,
        }
    assembled = assemble_humaneval_plus_candidate(prompt, entry_point, code)
    res = run_humaneval_plus_tests(
        assembled,
        test_code,
        entry_point,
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
        "grader_version": HUMANEVAL_PLUS_GRADER_VERSION,
    }


def _heplus_worker(item: tuple[int, str, str, str, str, bool]) -> tuple[int, dict[str, Any]]:
    idx, prompt, ep, test_code, text, trunc = item
    return idx, verify_humaneval_plus_response(
        prompt=prompt,
        entry_point=ep,
        test_code=test_code,
        response_text=text,
        truncated=trunc,
    )


def _kodcode_worker(item: tuple[int, str, str, bool]) -> tuple[int, dict[str, Any]]:
    idx, test_code, text, trunc = item
    return idx, verify_python_code_response(
        test_code=test_code,
        response_text=text,
        truncated=trunc,
        timeout_seconds=5.0,
        cpu_limit_seconds=4,
        mem_limit_mb=512,
    )


def build_humaneval_plus_manifest(
    *,
    output_path: Path,
    train_coding_path: Path,
    track5_coding_path: Path,
    workers: int = 16,
) -> dict[str, Any]:
    """Build & validate the frozen HumanEval+ (164) manifest with 164/164 gold & negative checks."""
    from datasets import load_dataset

    ds = load_dataset("evalplus/humanevalplus", split="test")
    rows: list[dict[str, Any]] = []
    for idx, r in enumerate(ds):
        tid = str(r["task_id"])
        prompt = str(r["prompt"])
        ep = str(r["entry_point"])
        canon = str(r["canonical_solution"])
        test_fixed = patch_humaneval_plus_test(tid, str(r["test"]))
        ptxt = build_humaneval_plus_prompt_text(prompt, ep)
        rows.append(
            {
                "dataset": "humaneval_plus",
                "domain_key": "coding_humaneval_plus",
                "benchmark": "humaneval_plus",
                "canon_id": f"heplus_{idx:03d}_{ep}",
                "task_id": tid,
                "entry_point": ep,
                "stratum": "humaneval_plus",
                "prompt": prompt,
                "prompt_text": ptxt,
                "answer_format": "raw",
                "canonical_solution": canon,
                "test_code": test_fixed,
                "grader_version": HUMANEVAL_PLUS_GRADER_VERSION,
            }
        )

    # 1. Verify 164/164 canonical gold pass (2-pass determinism check) + 0/164 trivial wrong pass
    gold_work = [
        (i, r["prompt"], r["entry_point"], r["test_code"], f"```python\n{r['prompt']}{r['canonical_solution']}\n```", False)
        for i, r in enumerate(rows)
    ]
    neg_work = [
        (i, r["prompt"], r["entry_point"], r["test_code"], f"```python\ndef {r['entry_point']}(*args, **kwargs):\n    return None\n```", False)
        for i, r in enumerate(rows)
    ]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        gold_p1 = dict(ex.map(_heplus_worker, gold_work))
        gold_p2 = dict(ex.map(_heplus_worker, gold_work))
        neg_res = dict(ex.map(_heplus_worker, neg_work))

    gold_pass1 = sum(1 for v in gold_p1.values() if v["correct"])
    gold_pass2 = sum(1 for v in gold_p2.values() if v["correct"])
    gold_flakes = sum(1 for i in range(len(rows)) if gold_p1[i]["correct"] != gold_p2[i]["correct"])
    neg_fp = sum(1 for v in neg_res.values() if v["correct"])

    bad_gold = [rows[i]["task_id"] for i in range(len(rows)) if not gold_p1[i]["correct"]]
    # Official EvalPlus v0.1.10 also fails HumanEval/32's Newton canonical on extreme high-degree plus_inputs
    # (163/164 canonical pass under exact official `abs(_poly(*inp, out)) <= 1e-4`).
    unexpected_bad = [tid for tid in bad_gold if tid != "HumanEval/32"]
    if unexpected_bad or gold_flakes != 0 or gold_pass1 != gold_pass2:
        raise RuntimeError(
            f"HumanEval+ gold verification failed: p1={gold_pass1}, p2={gold_pass2}, "
            f"flakes={gold_flakes}, unexpected_bad={unexpected_bad[:10]}"
        )
    if neg_fp != 0:
        bad = [rows[i]["task_id"] for i in range(len(rows)) if neg_res[i]["correct"]]
        raise RuntimeError(f"HumanEval+ trivial-None negative check had false positives: {bad[:10]}")

    # 2. RL-stage overlap audit against train_coding_kodcode (600) + track5/dev coding (48)
    rl_rows: list[tuple[str, str, str]] = []
    rl_exact: set[str] = set()
    for src_name, p in (("train_kodcode", train_coding_path), ("dev_kodcode", track5_coding_path)):
        for r in load_jsonl(p):
            q = str(r.get("problem") or r.get("question") or "")
            if q.strip():
                rl_rows.append((src_name, str(r["canon_id"]), q))
                rl_exact.add(" ".join(tokenize(q)))
    oi = OverlapIndex(rl_rows)
    overlaps = [r["task_id"] for r in rows if _is_coding_contaminated(r["prompt"], oi, rl_exact)]
    if overlaps:
        raise RuntimeError(f"RL-stage overlap detected in HumanEval+: {overlaps}")

    sha = write_jsonl(output_path, rows)
    audit = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest_path": str(output_path),
        "sha256": sha,
        "n_problems": len(rows),
        "grader_version": HUMANEVAL_PLUS_GRADER_VERSION,
        "gold_pass_pass1": gold_pass1,
        "gold_pass_pass2": gold_pass2,
        "gold_flake_count": gold_flakes,
        "trivial_none_false_positives": neg_fp,
        "rl_train_dev_overlaps": len(overlaps),
        "scope_note": "Independent external coding benchmark (0 RL-stage overlaps; pretraining/distillation exposure not excluded).",
    }
    return audit


# ---------------------------------------------------------------------------
# 2. Disjoint Candidate Pool Builders (Countdown 4_nums & KodCode)
# ---------------------------------------------------------------------------


def build_disjoint_countdown_candidates(
    *,
    output_path: Path,
    exclude_paths: list[Path],
    target_n: int = 128,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Build strictly disjoint unseen 4_nums Countdown problems (0 ID & 0 signature overlaps)."""
    from datasets import load_dataset

    excl_cids: set[str] = set()
    excl_sigs: set[tuple[tuple[int, ...], int]] = set()
    for p in exclude_paths:
        if not p.exists():
            continue
        for r in load_jsonl(p):
            if r.get("canon_id"):
                excl_cids.add(str(r["canon_id"]))
            if r.get("nums") is not None and r.get("target") is not None:
                excl_sigs.add((tuple(sorted(int(x) for x in r["nums"])), int(r["target"])))

    ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train")
    pool: list[dict[str, Any]] = []
    seen_sigs: set[tuple[tuple[int, ...], int]] = set(excl_sigs)
    scan_limit = min(80_000, len(ds))
    for idx in range(scan_limit):
        row = ds[idx]
        nums = [int(x) for x in row["nums"]]
        if len(nums) != 4:
            continue
        target = int(row["target"])
        sig = (tuple(sorted(nums)), target)
        if sig in seen_sigs:
            continue
        cid = canonical_id_from_text(f"countdown_{nums}_{target}")
        if cid in excl_cids:
            continue
        seen_sigs.add(sig)
        ptxt = build_countdown_prompt_text(nums, target)
        pool.append(
            {
                "dataset": "logic_countdown",
                "domain_key": "logic_countdown",
                "canon_id": cid,
                "source_id": str(idx),
                "difficulty_stratum": "4_nums",
                "problem": ptxt,
                "prompt_text": ptxt,
                "answer_format": "raw",
                "nums": nums,
                "target": target,
                "split": "phase4_ext_err_candidate",
                "decontaminated": True,
            }
        )

    pool.sort(key=lambda x: x["canon_id"])
    random.Random(seed).shuffle(pool)
    selected = pool[:target_n]
    if len(selected) < target_n:
        raise RuntimeError(f"Only found {len(selected)} < {target_n} disjoint 4_nums Countdown candidates")

    # Double-check zero overlap
    sel_cids = {r["canon_id"] for r in selected}
    sel_sigs = {(tuple(sorted(r["nums"])), int(r["target"])) for r in selected}
    assert not (sel_cids & excl_cids)
    assert not (sel_sigs & excl_sigs)

    sha = write_jsonl(output_path, selected)
    return {
        "output_path": str(output_path),
        "sha256": sha,
        "n_candidates": len(selected),
        "excluded_cids": len(excl_cids),
        "excluded_sigs": len(excl_sigs),
        "overlap_verified_zero": True,
    }


def build_disjoint_kodcode_candidates(
    *,
    output_path: Path,
    existing_heldout_path: Path,
    exclude_paths: list[Path],
    extra_per_diff: int = 16,
    seed: int = 20261220,
    workers: int = 16,
) -> dict[str, Any]:
    """Combine verified disjoint eval_coding_kodcode_heldout (96) + fresh gold-verified KodCode (+48 = 144)."""
    from datasets import load_dataset

    excl_cids: set[str] = set()
    excl_norms: set[str] = set()
    for p in exclude_paths:
        if not p.exists():
            continue
        for r in load_jsonl(p):
            if r.get("canon_id"):
                excl_cids.add(str(r["canon_id"]))
            q = str(r.get("problem") or r.get("question") or "")
            if q.strip():
                excl_norms.add(" ".join(tokenize(q)))

    base_heldout = load_jsonl(existing_heldout_path)
    # Assert zero overlap of existing_heldout against exclude_paths!
    for r in base_heldout:
        cid = str(r["canon_id"])
        nq = " ".join(tokenize(str(r.get("problem") or "")))
        if cid in excl_cids or nq in excl_norms:
            raise RuntimeError(f"Overlap detected in existing_heldout_path for {cid}")
        excl_cids.add(cid)
        excl_norms.add(nq)

    code_oi, code_exact, _ = _build_coding_holdout_index()
    kc_ds = load_dataset("KodCode/KodCode-Light-RL-10K", split="train")
    by_diff: dict[str, list[dict[str, Any]]] = {"easy": [], "medium": [], "hard": []}
    for idx, row in enumerate(kc_ds):
        diff = str(row.get("gpt_difficulty", "")).strip().lower()
        if diff not in by_diff:
            continue
        q = str(row.get("question", "")).strip()
        sol = str(row.get("solution", "")).strip()
        tst = str(row.get("test", "")).strip()
        if not q or not sol or not tst:
            continue
        nq = " ".join(tokenize(q))
        cid = canonical_id_from_text(q)
        if cid in excl_cids or nq in excl_norms:
            continue
        if _is_coding_contaminated(q, code_oi, code_exact):
            continue
        excl_cids.add(cid)
        excl_norms.add(nq)
        by_diff[diff].append(
            {
                "canon_id": cid,
                "source_id": str(row.get("question_id", idx)),
                "subset": str(row.get("subset", "")),
                "difficulty_stratum": diff,
                "question": q,
                "gold_solution": sol,
                "test_code": tst,
                "test_info": row.get("test_info") or [],
            }
        )

    rng = random.Random(seed)
    extra_items: list[dict[str, Any]] = []
    ctx = multiprocessing.get_context("spawn")
    for diff in ("easy", "medium", "hard"):
        pool = sorted(by_diff[diff], key=lambda x: x["canon_id"])
        rng.shuffle(pool)
        picked: list[dict[str, Any]] = []
        cursor = 0
        while len(picked) < extra_per_diff and cursor < len(pool):
            chunk = pool[cursor : cursor + max(32, (extra_per_diff - len(picked)) * 2)]
            cursor += len(chunk)
            work = [(i, c["gold_solution"], c["test_code"]) for i, c in enumerate(chunk)]
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                res_map = dict(ex.map(_gold_code_check_worker, work))
            for i, c in enumerate(chunk):
                if res_map[i]["passed"] and len(picked) < extra_per_diff:
                    picked.append(
                        {
                            "dataset": "coding_kodcode",
                            "domain_key": "coding_kodcode",
                            "canon_id": c["canon_id"],
                            "source_id": c["source_id"],
                            "subset": c["subset"],
                            "difficulty_stratum": diff,
                            "problem": c["question"],
                            "prompt_text": build_coding_prompt_text(c["question"], c["test_info"]),
                            "answer_format": "raw",
                            "gold_solution": c["gold_solution"],
                            "test_code": c["test_code"],
                            "gold_verify_latency_ms": res_map[i]["latency_ms"],
                            "decontaminated": True,
                            "split": "phase4_ext_fresh_kodcode",
                        }
                    )
        if len(picked) < extra_per_diff:
            raise RuntimeError(f"Insufficient fresh gold KodCode {diff}: {len(picked)}/{extra_per_diff}")
        extra_items.extend(picked)

    # Re-verify base_heldout gold tests as well (fast, ~2s) so 100% of candidate pool is freshly verified
    all_items = [dict(r, candidate_origin="eval_coding_kodcode_heldout_96") for r in base_heldout] + [
        dict(r, candidate_origin="fresh_disjoint_kodcode_48") for r in extra_items
    ]
    work_all = [(i, r["gold_solution"], r["test_code"]) for i, r in enumerate(all_items)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        all_res = dict(ex.map(_gold_code_check_worker, work_all))
    verified_all = [r for i, r in enumerate(all_items) if all_res[i]["passed"]]
    sha = write_jsonl(output_path, verified_all)
    return {
        "output_path": str(output_path),
        "sha256": sha,
        "n_candidates": len(verified_all),
        "n_from_heldout_96": sum(1 for r in verified_all if r["candidate_origin"] == "eval_coding_kodcode_heldout_96"),
        "n_from_fresh_48": sum(1 for r in verified_all if r["candidate_origin"] == "fresh_disjoint_kodcode_48"),
        "by_difficulty": dict(collections.Counter(r["difficulty_stratum"] for r in verified_all)),
        "overlap_verified_zero": True,
    }


# ---------------------------------------------------------------------------
# 3. Strict Active-Error Prefix Detectors (Correction A + Cut-Point Guard)
# ---------------------------------------------------------------------------

_HYPOTHETICAL_RE = re.compile(
    r"\b(?:want|need|if|target|goal|trying|try|suppose|assume|wish|seek|reach|to\s+get|to\s+make|equals?\s+to|could|would|should|must|can\s+we|let's\s+check\s+if)\b|\?",
    flags=re.IGNORECASE,
)

_PRECEDING_WORD_OP_RE = re.compile(
    r"(?:divided\s+by|multiplied\s+by|times|plus|minus|subtracted\s+from|over|approx|≈)\s*$",
    flags=re.IGNORECASE,
)

# Match explicit arithmetic statements like "-167 + 77 = -90" or "(83 - 29) / 2 = 28".
# Captures optional leading unary minus and prevents backtracking into decimals/chained ops.
_ARITH_EQ_RE = re.compile(
    r"(?<![A-Za-z0-9_./])"
    r"(?P<lhs>-?(?:\(?\s*-?\d+\s*\)?\s*[+\-*/×÷]\s*)+\(?\s*-?\d+\s*\)?(?:\s*\))*)"
    r"\s*=\s*"
    r"(?P<rhs>-?\d+(?:\.\d+)?(?:/\d+)?)"
    r"(?![0-9/\w])(?!\.\d)(?!\s*[+\-*/×÷])"
)

_CAND_EXPR_RE = re.compile(
    r"(?<![A-Za-z0-9_./])"
    r"((?:\(*\s*\d+\s*\)*\s*[+\-*/×÷]\s*){3}\(*\s*\d+\s*\)*)"
    r"(?![A-Za-z0-9_./])"
)


def _safe_eval_signed_ast(node: ast.AST, used_nums: list[int]) -> Fraction:
    if isinstance(node, ast.Expression):
        return _safe_eval_signed_ast(node.body, used_nums)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _safe_eval_signed_ast(node.operand, used_nums)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        if isinstance(node.value, int):
            used_nums.append(int(node.value))
            return Fraction(int(node.value), 1)
        return Fraction(str(node.value))
    if isinstance(node, ast.BinOp):
        left = _safe_eval_signed_ast(node.left, used_nums)
        right = _safe_eval_signed_ast(node.right, used_nums)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("division by zero")
            return left / right
        raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")
    raise ValueError(f"Unsupported AST node: {type(node.op).__name__}")


def _eval_simple_arith(expr: str) -> tuple[Fraction | None, list[int]]:
    norm = _normalize_countdown_expr(expr)
    if norm.count("(") != norm.count(")"):
        return None, []
    try:
        tree = ast.parse(norm, mode="eval")
        used: list[int] = []
        val = _safe_eval_signed_ast(tree, used)
        return val, used
    except Exception:
        return None, []


def _parse_rhs_fraction(rhs: str) -> Fraction | None:
    try:
        return Fraction(rhs)
    except Exception:
        return None


def prefix_has_countdown_solution(prefix_text: str, nums: list[int], target: int) -> bool:
    """Return True if any 4-number arithmetic expression in prefix_text already solves (nums, target)."""
    expected = collections.Counter(int(x) for x in nums)
    target_f = Fraction(int(target), 1)
    for m in _CAND_EXPR_RE.finditer(prefix_text):
        val, used = _eval_simple_arith(m.group(1))
        if val is not None and val == target_f and collections.Counter(used) == expected:
            return True
    return False


def find_countdown_explicit_error_cut(
    *,
    response_text: str,
    nums: list[int],
    target: int,
    tokenizer,
    min_prefix_tokens: int = 128,
    max_prefix_tokens: int = 3072,
    max_prefix_rep4: float = 0.40,
) -> dict[str, Any] | None:
    """Locate an explicit, active arithmetic/constraint error inside <think> and cut right after it.

    Guarantees:
      1. Cut is strictly inside <think> (before </think>) with tokens in [min_prefix_tokens, max_prefix_tokens].
      2. Explicit machine-verified error occurs on the final line of the prefix (before any self-correction).
      3. Zero valid solution to (nums, target) appears anywhere in the prefix.
      4. Prefix is non-repetitive (prefix_rep4 < max_prefix_rep4).
    """
    end_think = response_text.find("</think>")
    think_text = response_text[:end_think] if end_think != -1 else response_text
    expected_counts = collections.Counter(int(x) for x in nums)
    target_f = Fraction(int(target), 1)

    # Walk line-by-line keeping exact char offsets so we can cut right after the error line.
    lines = think_text.splitlines(keepends=True)
    offset = 0
    best_candidate: dict[str, Any] | None = None

    for line in lines:
        line_start = offset
        line_end = offset + len(line)
        offset = line_end
        stripped = line.strip()
        if not stripped or len(stripped) < 5:
            continue

        err_info: dict[str, Any] | None = None

        # Check all arithmetic equations on this line
        for m in _ARITH_EQ_RE.finditer(line):
            clause_before = line[max(0, m.start() - 60) : m.start()]
            clause_after = line[m.end() : min(len(line), m.end() + 25)]
            if _HYPOTHETICAL_RE.search(clause_before) or "?" in clause_after:
                continue
            if _PRECEDING_WORD_OP_RE.search(clause_before):
                continue
            # Reject chained left-side operators/equals like "96 - 155 = -59" or "2 * (3 + 4)" truncated LHS
            if clause_before.rstrip().endswith(("=", "+", "-", "*", "/", "×", "÷", "(")):
                continue
            # Reject ellipsis rounding like "12.888..." or "≈"
            if clause_after.lstrip().startswith(("...", "…")) or "≈" in clause_before[-12:]:
                continue
            lhs_raw = m.group("lhs").strip()
            rhs_raw = m.group("rhs").strip()
            val, used = _eval_simple_arith(lhs_raw)
            rhs_val = _parse_rhs_fraction(rhs_raw)
            if val is None or rhs_val is None:
                continue

            # Error Type 1: Explicit arithmetic miscalculation (LHS != RHS!)
            if val != rhs_val:
                # Ignore reasonable decimal rounding displays (e.g., 10 / 3 = 3.33)
                if "." in rhs_raw and abs(float(val) - float(rhs_val)) <= 0.15:
                    continue
                err_info = {
                    "err_type": "arithmetic_miscalculation",
                    "err_expression": f"{lhs_raw} = {rhs_raw}",
                    "err_detail": f"True value of ({lhs_raw}) is {val}, claimed {rhs_val}",
                    "err_line": stripped[:240],
                }
                break

            # Error Type 2: Invalid 4-number candidate claiming to equal target with wrong number multiset!
            if len(used) >= 4 and rhs_val == target_f and collections.Counter(used) != expected_counts:
                err_info = {
                    "err_type": "invalid_number_usage_claim",
                    "err_expression": f"{lhs_raw} = {rhs_raw}",
                    "err_detail": f"Used numbers {sorted(used)} != allowed {sorted(nums)} while claiming target {target}",
                    "err_line": stripped[:240],
                }
                break

        if err_info is None:
            continue

        prefix_text = think_text[:line_end]
        # Verify token bounds
        pref_ids = [int(x) for x in tokenizer(prefix_text, add_special_tokens=False).input_ids]
        n_tok = len(pref_ids)
        if n_tok < min_prefix_tokens:
            continue
        if n_tok > max_prefix_tokens:
            break

        # Verify zero solution leakage anywhere in prefix
        if prefix_has_countdown_solution(prefix_text, nums, target):
            break

        # Verify non-repetitive prefix
        rep4_val = compute_repetition_rate(pref_ids, n=4)
        rep4 = round(float(rep4_val if rep4_val is not None else 0.0), 5)
        if rep4 >= max_prefix_rep4:
            continue

        # Prefer an error occurring in the sweet spot (400..2400 tokens) — genuine mid-search mistake
        cand = {
            "prefix_text": prefix_text,
            "prefix_token_ids": pref_ids,
            "prefix_tokens": n_tok,
            "prefix_rep4": rep4,
            "cut_char_offset": line_end,
            "context_tail": prefix_text[-450:],
            **err_info,
        }
        if best_candidate is None:
            best_candidate = cand
        elif best_candidate["prefix_tokens"] < 350 and n_tok >= 350:
            best_candidate = cand
            break
        else:
            break

    return best_candidate


_CODE_FENCE_MATCH_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", flags=re.IGNORECASE | re.DOTALL)


def extract_mid_think_code_drafts(think_text: str) -> list[tuple[str, int, str]]:
    """Extract both fenced and un-fenced Python function/class drafts inside <think> with exact end offsets.

    Returns list of ``(draft_code, end_char_offset, source_kind)`` sorted by ``end_char_offset``.
    """
    drafts: list[tuple[str, int, str]] = []
    seen_spans: list[tuple[int, int]] = []

    # 1. Fenced code blocks inside <think>
    for m in _CODE_FENCE_MATCH_RE.finditer(think_text):
        code = m.group(1).strip()
        if code and ("def " in code or "class " in code):
            drafts.append((code, m.end(), "fenced_draft"))
            seen_spans.append((m.start(), m.end()))

    # 2. Un-fenced contiguous Python function/class blocks inside <think>
    lines = think_text.splitlines(keepends=True)
    offsets: list[tuple[int, int, str]] = []
    pos = 0
    for ln in lines:
        offsets.append((pos, pos + len(ln), ln))
        pos += len(ln)

    i = 0
    n = len(offsets)
    while i < n:
        s_off, _e_off, ln = offsets[i]
        # Skip lines inside an already-captured fenced block
        if any(a <= s_off < b for a, b in seen_spans):
            i += 1
            continue
        stripped = ln.lstrip()
        indent = len(ln) - len(stripped)
        if indent <= 4 and stripped.startswith(("def ", "class ", "from ", "import ")):
            # If starting with import/from, only treat as draft if a def/class appears within 6 lines
            if stripped.startswith(("from ", "import ")):
                lookahead = "".join(offsets[k][2] for k in range(i, min(n, i + 7)))
                if "def " not in lookahead and "class " not in lookahead:
                    i += 1
                    continue
            start_i = i
            j = i + 1
            last_code_j = i
            while j < n:
                _, _, nxt = offsets[j]
                ns = nxt.strip()
                if not ns:
                    j += 1
                    continue
                nxt_indent = len(nxt) - len(nxt.lstrip())
                if nxt_indent > indent or (nxt_indent == indent and ns.startswith(("def ", "class ", "from ", "import ", "@", "#"))):
                    last_code_j = j
                    j += 1
                    continue
                break
            raw_block = "".join(offsets[k][2] for k in range(start_i, last_code_j + 1))
            cand_code = textwrap.dedent(raw_block).strip()
            if ("def " in cand_code or "class " in cand_code) and len(cand_code.splitlines()) >= 2:
                try:
                    ast.parse(cand_code)
                    end_off = offsets[last_code_j][1]
                    drafts.append((cand_code, end_off, "unfenced_def_draft"))
                except SyntaxError:
                    pass
            i = last_code_j + 1
        else:
            i += 1

    drafts.sort(key=lambda x: x[1])
    return drafts


def find_coding_erroneous_prefix_cut(
    *,
    response_text: str,
    test_code: str,
    tokenizer,
    min_prefix_tokens: int = 128,
    max_prefix_tokens: int = 3072,
    max_prefix_rep4: float = 0.40,
) -> dict[str, Any] | None:
    """Locate an active erroneous state inside <think> of a failing Coding rollout.

    Tier 1 (programmatically unit-test-verified): A Python code draft (fenced or un-fenced)
      inside <think> (<= max_prefix_tokens) that executes in the isolated sandbox and FAILS
      unit tests (assertion_failed / runtime_error / recursion_error / timeout), with zero
      earlier passing drafts in the prefix. Cut immediately after that draft.
    Tier 2 (end-of-think active-bug candidate for manual verification): Entire <think>
      ends within [min_prefix_tokens, max_prefix_tokens] on a rollout whose final code
      failed unit tests; cut immediately before </think> (still inside <think>).
    """
    end_think = response_text.find("</think>")
    think_text = response_text[:end_think] if end_think != -1 else response_text

    # --- Tier 1: Unit-test-failing draft code (fenced or un-fenced) inside <think> ---
    drafts = extract_mid_think_code_drafts(think_text)
    for draft_code, end_off, draft_kind in drafts:
        prefix_text = think_text[:end_off]
        pref_ids = [int(x) for x in tokenizer(prefix_text, add_special_tokens=False).input_ids]
        n_tok = len(pref_ids)
        if n_tok < min_prefix_tokens:
            continue
        if n_tok > max_prefix_tokens:
            break
        rep4_val = compute_repetition_rate(pref_ids, n=4)
        rep4 = round(float(rep4_val if rep4_val is not None else 0.0), 5)
        if rep4 >= max_prefix_rep4:
            continue
        # Provide common typing imports only if draft omitted them so legitimate type annotations execute
        code_to_test = draft_code
        if any(t in draft_code for t in ("List[", "Dict[", "Tuple[", "Optional[", "Set[")) and "from typing import" not in draft_code:
            code_to_test = "from typing import Any, Dict, List, Optional, Set, Tuple\n" + draft_code
        res = run_isolated_python_tests(code_to_test, test_code, timeout_seconds=4.0, cpu_limit_seconds=3, mem_limit_mb=512)
        if res["passed"]:
            # Draft already passes unit tests -> leaked valid solution, reject this rollout
            return None
        if res["status"] in ("assertion_failed", "runtime_error", "recursion_error", "wall_timeout", "cpu_timeout"):
            return {
                "prefix_text": prefix_text,
                "prefix_token_ids": pref_ids,
                "prefix_tokens": n_tok,
                "prefix_rep4": rep4,
                "err_evidence_tier": "tier1_mid_think_draft_failed_tests",
                "draft_kind": draft_kind,
                "draft_exec_status": res["status"],
                "draft_error_type": res["error_type"],
                "draft_stderr_preview": res["stderr_preview"],
                "draft_code_preview": draft_code[:400],
                "context_tail": prefix_text[-500:],
            }

    # --- Tier 2: Complete <think> <= max_prefix_tokens from a completed_wrong rollout ---
    if end_think != -1:
        prefix_text = think_text.rstrip()
        pref_ids = [int(x) for x in tokenizer(prefix_text, add_special_tokens=False).input_ids]
        n_tok = len(pref_ids)
        if min_prefix_tokens <= n_tok <= max_prefix_tokens:
            rep4_val = compute_repetition_rate(pref_ids, n=4)
            rep4 = round(float(rep4_val if rep4_val is not None else 0.0), 5)
            if rep4 < max_prefix_rep4:
                for dc, _, _ in drafts:
                    code_chk = dc
                    if any(t in dc for t in ("List[", "Dict[", "Tuple[", "Optional[", "Set[")) and "from typing import" not in dc:
                        code_chk = "from typing import Any, Dict, List, Optional, Set, Tuple\n" + dc
                    r_chk = run_isolated_python_tests(code_chk, test_code, timeout_seconds=4.0, cpu_limit_seconds=3, mem_limit_mb=512)
                    if r_chk["passed"]:
                        return None
                return {
                    "prefix_text": prefix_text,
                    "prefix_token_ids": pref_ids,
                    "prefix_tokens": n_tok,
                    "prefix_rep4": rep4,
                    "err_evidence_tier": "tier2_end_of_think_failing_plan",
                    "draft_kind": None,
                    "draft_exec_status": None,
                    "draft_error_type": None,
                    "draft_stderr_preview": None,
                    "draft_code_preview": None,
                    "context_tail": prefix_text[-600:],
                }
    return None


# ---------------------------------------------------------------------------
# 4. Pure-CPU Summary Builder & Round-Trip Audit for Domain s_err Recovery
# ---------------------------------------------------------------------------


def build_domain_err_summary_from_rows(
    *,
    domain: str,
    label: str,
    model_path: str,
    bank_entries: list[dict[str, Any]],
    bank_path: str,
    bank_sha256: str,
    err_rows: list[dict[str, Any]],
    decoding_config: dict[str, Any],
    elapsed_s: float = 0.0,
) -> dict[str, Any]:
    """Deterministically compute complete domain s_err recovery summary from persisted rollout rows."""
    arm, train_seed = parse_checkpoint_identity(label)
    by_cid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in err_rows:
        by_cid[str(r["canon_id"])].append(r)

    per_problem: list[dict[str, Any]] = []
    for entry in bank_entries:
        cid = str(entry["canon_id"])
        if cid not in by_cid:
            continue
        rs = by_cid[cid]
        n = len(rs)
        r6 = statistics.fmean(1.0 if r["solved_by_6k"] else 0.0 for r in rs)
        r12 = statistics.fmean(1.0 if r["solved_by_12k"] else 0.0 for r in rs)
        rc6 = statistics.fmean(1.0 if r["cont_solved_by_6k"] else 0.0 for r in rs)
        rc12 = statistics.fmean(1.0 if r["cont_solved_by_12k"] else 0.0 for r in rs)
        per_problem.append(
            {
                "canon_id": cid,
                "err_type": str(entry.get("err_type") or entry.get("err_evidence_tier") or "verified_error"),
                "difficulty_stratum": str(entry.get("difficulty_stratum", domain)),
                "err_prefix_tokens": int(entry["erroneous_prefix_tokens"]),
                "recovery_12k": round(statistics.fmean(1.0 if r["correct"] else 0.0 for r in rs), 4),
                "solved_by_2k": round(statistics.fmean(1.0 if r["solved_by_2k"] else 0.0 for r in rs), 4),
                "solved_by_4k": round(statistics.fmean(1.0 if r["solved_by_4k"] else 0.0 for r in rs), 4),
                "solved_by_6k": round(r6, 4),
                "solved_by_8k": round(statistics.fmean(1.0 if r["solved_by_8k"] else 0.0 for r in rs), 4),
                "solved_by_12k": round(r12, 4),
                "late_recovery_gain_12k_minus_6k": round(r12 - r6, 4),
                "cont_solved_by_2k": round(statistics.fmean(1.0 if r["cont_solved_by_2k"] else 0.0 for r in rs), 4),
                "cont_solved_by_4k": round(statistics.fmean(1.0 if r["cont_solved_by_4k"] else 0.0 for r in rs), 4),
                "cont_solved_by_6k": round(rc6, 4),
                "cont_solved_by_8k": round(statistics.fmean(1.0 if r["cont_solved_by_8k"] else 0.0 for r in rs), 4),
                "cont_solved_by_12k": round(rc12, 4),
                "late_cont_gain_12k_minus_6k": round(rc12 - rc6, 4),
                "mean_cont_tokens": round(statistics.fmean(r["cont_tokens"] for r in rs), 1),
                "mean_total_tokens": round(statistics.fmean(r["total_tokens"] for r in rs), 1),
                "trunc_rate": round(statistics.fmean(1.0 if r["truncated"] else 0.0 for r in rs), 4),
                "recovered_rate": round(statistics.fmean(1.0 if r["outcome_4way"] == "recovered" else 0.0 for r in rs), 4),
                "completed_incorrect_rate": round(
                    statistics.fmean(1.0 if r["outcome_4way"] == "completed_incorrect" else 0.0 for r in rs), 4
                ),
                "repetitive_truncation_rate": round(
                    statistics.fmean(1.0 if r["outcome_4way"] == "repetitive_truncation" else 0.0 for r in rs), 4
                ),
                "non_repetitive_truncation_rate": round(
                    statistics.fmean(1.0 if r["outcome_4way"] == "non_repetitive_truncation" else 0.0 for r in rs), 4
                ),
                "cjk_rate": round(statistics.fmean(1.0 if r["has_cjk"] else 0.0 for r in rs), 4),
                "rep4_mean": round(statistics.fmean(float(r["rep4"]) for r in rs), 4),
            }
        )

    def _summarize(rows: list[dict[str, Any]], raw_subset: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(rows),
            "recovery_12k": stat_vec([r["recovery_12k"] for r in rows]),
            "solved_by_2k": stat_vec([r["solved_by_2k"] for r in rows]),
            "solved_by_4k": stat_vec([r["solved_by_4k"] for r in rows]),
            "solved_by_6k": stat_vec([r["solved_by_6k"] for r in rows]),
            "solved_by_8k": stat_vec([r["solved_by_8k"] for r in rows]),
            "solved_by_12k": stat_vec([r["solved_by_12k"] for r in rows]),
            "late_recovery_gain_12k_minus_6k": stat_vec([r["late_recovery_gain_12k_minus_6k"] for r in rows]),
            "cont_solved_by_2k": stat_vec([r["cont_solved_by_2k"] for r in rows]),
            "cont_solved_by_4k": stat_vec([r["cont_solved_by_4k"] for r in rows]),
            "cont_solved_by_6k": stat_vec([r["cont_solved_by_6k"] for r in rows]),
            "cont_solved_by_8k": stat_vec([r["cont_solved_by_8k"] for r in rows]),
            "cont_solved_by_12k": stat_vec([r["cont_solved_by_12k"] for r in rows]),
            "late_cont_gain_12k_minus_6k": stat_vec([r["late_cont_gain_12k_minus_6k"] for r in rows]),
            "mean_cont_tokens": stat_vec([r["mean_cont_tokens"] for r in rows], 1),
            "mean_total_tokens": stat_vec([r["mean_total_tokens"] for r in rows], 1),
            "trunc_rate": stat_vec([r["trunc_rate"] for r in rows]),
            "completed_incorrect_rate": stat_vec([r["completed_incorrect_rate"] for r in rows]),
            "repetitive_truncation_rate": stat_vec([r["repetitive_truncation_rate"] for r in rows]),
            "non_repetitive_truncation_rate": stat_vec([r["non_repetitive_truncation_rate"] for r in rows]),
            "rollout_4way": _outcome_4way_rates(raw_subset, positive_label="recovered"),
        }

    by_type_cids: dict[str, set[str]] = collections.defaultdict(set)
    for r in per_problem:
        by_type_cids[r["err_type"]].add(r["canon_id"])

    return {
        "evaluator_version": PHASE4_EXT_VERSION,
        "rep4_primary_threshold": REP4_PRIMARY_THRESHOLD,
        "domain": domain,
        "label": label,
        "arm": arm,
        "train_seed": train_seed,
        "model_path": model_path,
        "bank_path": str(bank_path),
        "bank_sha256": bank_sha256,
        "decoding_config": decoding_config,
        "elapsed_s": round(elapsed_s, 1),
        "recovery": {
            "all_valid": _summarize(per_problem, err_rows),
            "by_err_type": {
                t: _summarize(
                    [r for r in per_problem if r["err_type"] == t],
                    [r for r in err_rows if r["canon_id"] in by_type_cids[t]],
                )
                for t in sorted(by_type_cids.keys())
            },
        },
        "per_problem_err": sorted(per_problem, key=lambda x: x["canon_id"]),
    }


def reconstruct_domain_err_summary(
    *,
    summary_path: Path,
    traj_path: Path,
    bank_path: Path,
) -> dict[str, Any]:
    """Reload persisted domain s_err JSONL trajectories and assert exact summary reconstruction."""
    orig = json.loads(summary_path.read_text(encoding="utf-8"))
    bank_entries = load_jsonl(bank_path)
    err_rows = load_jsonl(traj_path)
    rebuilt = build_domain_err_summary_from_rows(
        domain=orig["domain"],
        label=orig["label"],
        model_path=orig["model_path"],
        bank_entries=bank_entries,
        bank_path=orig["bank_path"],
        bank_sha256=orig["bank_sha256"],
        err_rows=err_rows,
        decoding_config=orig["decoding_config"],
        elapsed_s=orig["elapsed_s"],
    )
    for key in ("recovery", "per_problem_err"):
        if rebuilt[key] != orig[key]:
            raise AssertionError(f"Round-trip mismatch in {orig['domain']} s_err section '{key}' for {orig['label']}")
    return rebuilt


# ---------------------------------------------------------------------------
# 5. GPU Harvesting (pi_0 only) & Evaluation Runners
# ---------------------------------------------------------------------------


def run_pi0_harvest(args: argparse.Namespace) -> Path:
    """Run pi_0 eager harvesting (G=4, cap=12,288) on disjoint Countdown or KodCode candidates."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams, TokensPrompt
    from rlvr.inference import shutdown_vllm_engine

    t0 = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    items = load_jsonl(args.manifest_path)
    if args.limit_problems > 0:
        items = items[: args.limit_problems]

    tok = AutoTokenizer.from_pretrained(args.model_path)
    stop_ids = resolve_e0a_stop_tokens(args.model_path, tok)
    verify_stop_token_ids(stop_ids, prompt_family="deepseek_r1")

    tag_off = 151 if args.domain == "countdown" else 163
    prompts, params, meta = [], [], []
    for idx, it in enumerate(items):
        rendered = render_and_verify_prompt(
            tok,
            str(it["prompt_text"]),
            prompt_family="deepseek_r1",
            enforce_thinking_prefix=True,
            answer_format=str(it.get("answer_format", "raw")),
            max_prompt_tokens=4096,
        )
        p_ids = [int(x) for x in rendered.token_ids]
        for s_idx in range(args.group_size):
            seed = make_pilot_seed(707, 1, idx, s_idx, tag_offset=tag_off)
            prompts.append(TokensPrompt(prompt_token_ids=p_ids))
            params.append(
                SamplingParams(
                    temperature=float(args.temperature),
                    top_p=1.0,
                    top_k=-1,
                    min_p=0.0,
                    max_tokens=int(args.max_new_tokens),
                    stop_token_ids=stop_ids,
                    seed=seed,
                    detokenize=True,
                    skip_special_tokens=False,
                )
            )
            meta.append((idx, s_idx, seed, it, p_ids))

    print(
        f"[HARVEST-{args.domain.upper()}] Generating {len(prompts)} pi_0 rollouts ({len(items)} probs x G={args.group_size})...",
        flush=True,
    )
    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        max_model_len=16384,
        gpu_memory_utilization=float(args.gpu_memory_utilization),
        max_num_seqs=int(args.max_num_seqs),
        enable_prefix_caching=True,
        enforce_eager=bool(args.enforce_eager),
        trust_remote_code=False,
    )
    try:
        outs = llm.generate(prompts, params, use_tqdm=False)
    finally:
        shutdown_vllm_engine(llm)

    # Verify rollouts (parallel sandbox for coding)
    if args.domain == "coding":
        work = [
            (i, str(meta[i][3]["test_code"]), str(outs[i].outputs[0].text), outs[i].outputs[0].finish_reason == "length")
            for i in range(len(meta))
        ]
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            ver_map = dict(ex.map(_kodcode_worker, work))
    else:
        ver_map = {
            i: verify_countdown_response(
                nums=[int(x) for x in meta[i][3]["nums"]],
                target=int(meta[i][3]["target"]),
                response_text=str(outs[i].outputs[0].text),
                truncated=outs[i].outputs[0].finish_reason == "length",
            )
            for i in range(len(meta))
        }

    out_path = args.output_dir / f"harvest_{args.domain}_pi0_rollouts.jsonl"
    n_corr = 0
    n_wrong_comp = 0
    n_trunc = 0
    with out_path.open("w", encoding="utf-8") as f:
        for i, ((idx, s_idx, seed, it, p_ids), out) in enumerate(zip(meta, outs, strict=True)):
            (comp,) = out.outputs
            tok_ids = [int(x) for x in comp.token_ids]
            trunc = comp.finish_reason == "length"
            text = str(comp.text)
            ver = ver_map[i]
            ok = bool(ver["correct"])
            if ok:
                n_corr += 1
            elif trunc:
                n_trunc += 1
            else:
                n_wrong_comp += 1
            rep4_val = compute_repetition_rate(tok_ids, n=4)
            rep4 = round(float(rep4_val if rep4_val is not None else 0.0), 5)
            row = {
                "domain": args.domain,
                "canon_id": str(it["canon_id"]),
                "difficulty_stratum": str(it.get("difficulty_stratum", args.domain)),
                "sample_idx": s_idx,
                "sampling_seed": seed,
                "prompt_token_ids": p_ids,
                "response_text": text,
                "token_ids": tok_ids,
                "response_tokens": len(tok_ids),
                "truncated": trunc,
                "finish_reason": str(comp.finish_reason),
                "correct": ok,
                "rep4": rep4,
                "verifier_result": ver,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[HARVEST-{args.domain.upper()} DONE] {out_path}: n={len(meta)}, corr={n_corr}, "
        f"wrong_comp={n_wrong_comp}, trunc={n_trunc} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return out_path


def run_domain_s_err_eval(args: argparse.Namespace) -> Path:
    """Evaluate a checkpoint on frozen Countdown or Coding s_err bank (K=16, cap=12,288, eager)."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams, TokensPrompt
    from rlvr.inference import shutdown_vllm_engine

    t0 = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bank = load_jsonl(args.bank_path)
    if args.limit_problems > 0:
        bank = bank[: args.limit_problems]
    bank_sha = sha256_file(args.bank_path)
    arm, train_seed = parse_checkpoint_identity(args.label)
    decoding_config = {
        "temperature": float(args.temperature),
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "max_total_tokens": int(args.max_total_tokens),
        "k_samples": int(args.k_samples),
        "enforce_eager": bool(args.enforce_eager),
    }

    tok = AutoTokenizer.from_pretrained(args.model_path)
    stop_ids = resolve_e0a_stop_tokens(args.model_path, tok)
    verify_stop_token_ids(stop_ids, prompt_family="deepseek_r1")

    tag_off = 111 if args.domain == "countdown" else 127
    prompts, params, meta = [], [], []
    for idx, entry in enumerate(bank):
        cid = str(entry["canon_id"])
        err_ids = list(entry["erroneous_prefix_token_ids"])
        rem = max(256, int(args.max_total_tokens) - len(err_ids))
        full_ids = list(entry["prompt_token_ids"]) + err_ids
        for s_idx in range(args.k_samples):
            seed = make_pilot_seed(808, 1, idx, s_idx, tag_offset=tag_off)
            prompts.append(TokensPrompt(prompt_token_ids=full_ids))
            params.append(
                SamplingParams(
                    temperature=float(args.temperature),
                    top_p=1.0,
                    top_k=-1,
                    min_p=0.0,
                    max_tokens=rem,
                    stop_token_ids=stop_ids,
                    seed=seed,
                    detokenize=True,
                    skip_special_tokens=False,
                )
            )
            meta.append((idx, s_idx, seed, entry, len(err_ids)))

    print(
        f"[PHASE4-EXT {args.domain.upper()}_S_ERR {args.label}] Generating {len(prompts)} rollouts "
        f"({len(bank)} prefixes x K={args.k_samples})...",
        flush=True,
    )
    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        max_model_len=16384,
        gpu_memory_utilization=float(args.gpu_memory_utilization),
        max_num_seqs=int(args.max_num_seqs),
        enable_prefix_caching=True,
        enforce_eager=bool(args.enforce_eager),
        trust_remote_code=False,
    )
    try:
        t_gen = time.perf_counter()
        outs = llm.generate(prompts, params, use_tqdm=False)
        print(f"[PHASE4-EXT {args.domain.upper()}_S_ERR {args.label}] Gen done in {time.perf_counter()-t_gen:.1f}s", flush=True)
    finally:
        shutdown_vllm_engine(llm)

    # Grade continuations (parallel subprocess sandbox for coding)
    if args.domain == "coding":
        work = [
            (
                i,
                str(meta[i][3]["test_code"]),
                str(meta[i][3]["erroneous_prefix_text"]) + str(outs[i].outputs[0].text),
                outs[i].outputs[0].finish_reason == "length",
            )
            for i in range(len(meta))
        ]
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            ver_map = dict(ex.map(_kodcode_worker, work))
    else:
        ver_map = {
            i: verify_countdown_response(
                nums=[int(x) for x in meta[i][3]["nums"]],
                target=int(meta[i][3]["target"]),
                response_text=str(meta[i][3]["erroneous_prefix_text"]) + str(outs[i].outputs[0].text),
                truncated=outs[i].outputs[0].finish_reason == "length",
            )
            for i in range(len(meta))
        }

    err_rows: list[dict[str, Any]] = []
    traj_path = args.output_dir / f"{args.domain}_s_err_{args.label}_trajs.jsonl"
    with traj_path.open("w", encoding="utf-8") as tf:
        for i, ((idx, s_idx, seed, entry, pref_len), out) in enumerate(zip(meta, outs, strict=True)):
            (comp,) = out.outputs
            tok_ids = [int(x) for x in comp.token_ids]
            cont_toks = len(tok_ids)
            tot_toks = pref_len + cont_toks
            trunc = comp.finish_reason == "length"
            cont_txt = str(comp.text)
            ver = ver_map[i]
            ok = bool(ver["correct"])
            rep4_val = compute_repetition_rate(tok_ids, n=4)
            rep4 = round(float(rep4_val if rep4_val is not None else 0.0), 5)
            row = {
                "stage": f"recover_{args.domain}_s_err",
                "domain": args.domain,
                "canon_id": str(entry["canon_id"]),
                "err_type": str(entry.get("err_type") or entry.get("err_evidence_tier") or "verified_error"),
                "difficulty_stratum": str(entry.get("difficulty_stratum", args.domain)),
                "prefix_tokens": pref_len,
                "checkpoint": args.label,
                "arm": arm,
                "train_seed": train_seed,
                "sampling_seed": seed,
                "sample_idx": s_idx,
                "cont_text": cont_txt,
                "token_ids": tok_ids,
                "cont_tokens": cont_toks,
                "total_tokens": tot_toks,
                "natural_completion": not trunc,
                "truncated": trunc,
                "finish_reason": str(comp.finish_reason),
                "correct": ok,
                "extracted_answer": ver.get("extracted_answer"),
                "verifier_result": {
                    "parser_status": ver.get("parser_status"),
                    "exec_status": ver.get("exec_status"),
                    "error_type": ver.get("error_type"),
                },
                "rep4": rep4,
                "has_cjk": bool(_CJK_RE.search(cont_txt)),
                "outcome_4way": classify_outcome_4way(correct=ok, truncated=trunc, rep4=rep4, positive_label="recovered"),
                "solved_by_2k": ok and (not trunc) and tot_toks <= 2048,
                "solved_by_4k": ok and (not trunc) and tot_toks <= 4096,
                "solved_by_6k": ok and (not trunc) and tot_toks <= 6144,
                "solved_by_8k": ok and (not trunc) and tot_toks <= 8192,
                "solved_by_12k": ok and (not trunc) and tot_toks <= 12288,
                "cont_solved_by_2k": ok and (not trunc) and cont_toks <= 2048,
                "cont_solved_by_4k": ok and (not trunc) and cont_toks <= 4096,
                "cont_solved_by_6k": ok and (not trunc) and cont_toks <= 6144,
                "cont_solved_by_8k": ok and (not trunc) and cont_toks <= 8192,
                "cont_solved_by_12k": ok and (not trunc) and cont_toks <= 12288,
                "decoding_config": decoding_config,
                "evaluator_version": PHASE4_EXT_VERSION,
            }
            tf.write(json.dumps(row, ensure_ascii=False) + "\n")
            err_rows.append(row)

    summary = build_domain_err_summary_from_rows(
        domain=args.domain,
        label=args.label,
        model_path=args.model_path,
        bank_entries=bank,
        bank_path=str(args.bank_path),
        bank_sha256=bank_sha,
        err_rows=err_rows,
        decoding_config=decoding_config,
        elapsed_s=time.perf_counter() - t0,
    )
    summary["created_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_path = args.output_dir / f"{args.domain}_s_err_{args.label}.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Automatic round-trip check
    reconstruct_domain_err_summary(summary_path=out_path, traj_path=traj_path, bank_path=args.bank_path)
    av = summary["recovery"]["all_valid"]
    print(
        f"[PHASE4-EXT {args.domain.upper()}_S_ERR DONE + ROUNDTRIP OK] {args.label}: "
        f"R(12K)={av['recovery_12k']['mean']*100:.2f}% Rc(2K)={av['cont_solved_by_2k']['mean']*100:.2f}% "
        f"cont_tok={av['mean_cont_tokens']['mean']:.0f} trunc={av['trunc_rate']['mean']*100:.1f}% "
        f"rep_tr={av['repetitive_truncation_rate']['mean']*100:.1f}%",
        flush=True,
    )
    return out_path


def run_humaneval_plus_eval(args: argparse.Namespace) -> Path:
    """Evaluate a checkpoint on frozen HumanEval+ (164 problems, G=8, cap=12,288, eager)."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams, TokensPrompt
    from rlvr.inference import shutdown_vllm_engine

    t0 = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    items = load_jsonl(args.manifest_path)
    if args.limit_problems > 0:
        items = items[: args.limit_problems]
    manifest_sha = sha256_file(args.manifest_path)
    arm, train_seed = parse_checkpoint_identity(args.label)
    decoding_config = {
        "temperature": float(args.temperature),
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "max_new_tokens": int(args.max_new_tokens),
        "group_size": int(args.group_size),
        "enforce_eager": bool(args.enforce_eager),
    }

    tok = AutoTokenizer.from_pretrained(args.model_path)
    stop_ids = resolve_e0a_stop_tokens(args.model_path, tok)
    verify_stop_token_ids(stop_ids, prompt_family="deepseek_r1")

    prompts, params, meta = [], [], []
    for idx, it in enumerate(items):
        rendered = render_and_verify_prompt(
            tok,
            str(it["prompt_text"]),
            prompt_family="deepseek_r1",
            enforce_thinking_prefix=True,
            answer_format="raw",
            max_prompt_tokens=4096,
        )
        p_ids = [int(x) for x in rendered.token_ids]
        for s_idx in range(args.group_size):
            seed = make_pilot_seed(909, 1, idx, s_idx, tag_offset=139)
            prompts.append(TokensPrompt(prompt_token_ids=p_ids))
            params.append(
                SamplingParams(
                    temperature=float(args.temperature),
                    top_p=1.0,
                    top_k=-1,
                    min_p=0.0,
                    max_tokens=int(args.max_new_tokens),
                    stop_token_ids=stop_ids,
                    seed=seed,
                    detokenize=True,
                    skip_special_tokens=False,
                )
            )
            meta.append((idx, s_idx, seed, it))

    print(
        f"[PHASE4-EXT HUMANEVAL_PLUS {args.label}] Generating {len(prompts)} rollouts ({len(items)} probs x G={args.group_size})...",
        flush=True,
    )
    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        max_model_len=16384,
        gpu_memory_utilization=float(args.gpu_memory_utilization),
        max_num_seqs=int(args.max_num_seqs),
        enable_prefix_caching=True,
        enforce_eager=bool(args.enforce_eager),
        trust_remote_code=False,
    )
    try:
        t_gen = time.perf_counter()
        outs = llm.generate(prompts, params, use_tqdm=False)
        print(f"[PHASE4-EXT HUMANEVAL_PLUS {args.label}] Gen done in {time.perf_counter()-t_gen:.1f}s", flush=True)
    finally:
        shutdown_vllm_engine(llm)

    # Parallel isolated EvalPlus grading
    t_gr = time.perf_counter()
    work = [
        (
            i,
            str(meta[i][3]["prompt"]),
            str(meta[i][3]["entry_point"]),
            str(meta[i][3]["test_code"]),
            str(outs[i].outputs[0].text),
            outs[i].outputs[0].finish_reason == "length",
        )
        for i in range(len(meta))
    ]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        ver_map = dict(ex.map(_heplus_worker, work))
    print(f"[PHASE4-EXT HUMANEVAL_PLUS {args.label}] Graded {len(work)} rollouts in {time.perf_counter()-t_gr:.1f}s", flush=True)

    traj_rows: list[dict[str, Any]] = []
    traj_path = args.output_dir / f"humaneval_plus_{args.label}_trajs.jsonl"
    with traj_path.open("w", encoding="utf-8") as tf:
        for i, ((idx, s_idx, seed, it), out) in enumerate(zip(meta, outs, strict=True)):
            (comp,) = out.outputs
            tok_ids = [int(x) for x in comp.token_ids]
            n_tok = len(tok_ids)
            trunc = comp.finish_reason == "length"
            text = str(comp.text)
            ver = ver_map[i]
            ok = bool(ver["correct"])
            rep4_val = compute_repetition_rate(tok_ids, n=4)
            rep4 = round(float(rep4_val if rep4_val is not None else 0.0), 5)
            row = {
                "suite": "humaneval_plus",
                "canon_id": str(it["canon_id"]),
                "task_id": str(it["task_id"]),
                "stratum": "humaneval_plus",
                "benchmark": "humaneval_plus",
                "checkpoint": args.label,
                "arm": arm,
                "train_seed": train_seed,
                "sampling_seed": seed,
                "rollout_index": s_idx,
                "response_text": text,
                "token_ids": tok_ids,
                "response_tokens": n_tok,
                "natural_completion": not trunc,
                "truncated": trunc,
                "finish_reason": str(comp.finish_reason),
                "correct": ok,
                "extracted_answer": ver.get("extracted_answer"),
                "verifier_result": {
                    "parser_status": ver.get("parser_status"),
                    "exec_status": ver.get("exec_status"),
                    "error_type": ver.get("error_type"),
                    "grader_version": ver.get("grader_version"),
                },
                "rep4": rep4,
                "has_cjk": bool(_CJK_RE.search(text)),
                "outcome_4way": classify_outcome_4way(correct=ok, truncated=trunc, rep4=rep4, positive_label="correct"),
                "decoding_config": decoding_config,
                "evaluator_version": PHASE4_EXT_VERSION,
            }
            tf.write(json.dumps(row, ensure_ascii=False) + "\n")
            traj_rows.append(row)

    summary = build_benchmark_summary_from_rows(
        suite="humaneval_plus",
        label=args.label,
        model_path=args.model_path,
        manifest_path=str(args.manifest_path),
        manifest_sha256=manifest_sha,
        rows=traj_rows,
        decoding_config=decoding_config,
        elapsed_s=time.perf_counter() - t0,
    )
    summary["created_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_path = args.output_dir / f"humaneval_plus_{args.label}.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Automatic round-trip check
    reconstruct_benchmark_summary(out_path, traj_path)
    ov = summary["overall"]
    print(
        f"[PHASE4-EXT HUMANEVAL_PLUS DONE + ROUNDTRIP OK] {args.label}: "
        f"p@1={ov['pass_at_1']*100:.2f}% p@4={ov.get('pass_at_4', 0)*100:.2f}% "
        f"p@8={ov.get('pass_at_8', 0)*100:.2f}% tok={ov['mean_tokens']:.0f} "
        f"tr={ov['trunc_rate']*100:.1f}% c/1M={ov['correct_per_1m_tokens']:.1f}",
        flush=True,
    )
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    ph = sub.add_parser("build-humaneval", help="Build and verify frozen HumanEval+ (164) manifest.")
    ph.add_argument("--output-path", type=Path, required=True)
    ph.add_argument("--train-coding-path", type=Path, required=True)
    ph.add_argument("--track5-coding-path", type=Path, required=True)
    ph.add_argument("--workers", type=int, default=16)

    pc = sub.add_parser("build-candidates", help="Build disjoint Countdown & KodCode s_err candidate pools.")
    pc.add_argument("--output-dir", type=Path, required=True)
    pc.add_argument("--repo-root", type=Path, default=Path("."))
    pc.add_argument("--workers", type=int, default=16)

    pv = sub.add_parser("harvest", help="Run pi_0 eager candidate harvesting on Countdown or Coding.")
    pv.add_argument("--domain", choices=["countdown", "coding"], required=True)
    pv.add_argument("--model-path", type=str, required=True)
    pv.add_argument("--manifest-path", type=Path, required=True)
    pv.add_argument("--output-dir", type=Path, required=True)
    pv.add_argument("--group-size", type=int, default=4)
    pv.add_argument("--temperature", type=float, default=0.80)
    pv.add_argument("--max-new-tokens", type=int, default=12288)
    pv.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    pv.add_argument("--max-num-seqs", type=int, default=128)
    pv.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=True)
    pv.add_argument("--workers", type=int, default=16)
    pv.add_argument("--limit-problems", type=int, default=0)

    pe = sub.add_parser("eval-s-err", help="Run frozen Countdown or Coding s_err recovery evaluation.")
    pe.add_argument("--domain", choices=["countdown", "coding"], required=True)
    pe.add_argument("--model-path", type=str, required=True)
    pe.add_argument("--label", type=str, required=True)
    pe.add_argument("--bank-path", type=Path, required=True)
    pe.add_argument("--output-dir", type=Path, required=True)
    pe.add_argument("--k-samples", type=int, default=16)
    pe.add_argument("--temperature", type=float, default=0.80)
    pe.add_argument("--max-total-tokens", type=int, default=12288)
    pe.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    pe.add_argument("--max-num-seqs", type=int, default=128)
    pe.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=True)
    pe.add_argument("--workers", type=int, default=16)
    pe.add_argument("--limit-problems", type=int, default=0)

    pb = sub.add_parser("eval-humaneval", help="Run frozen HumanEval+ (164, G=8) evaluation.")
    pb.add_argument("--model-path", type=str, required=True)
    pb.add_argument("--label", type=str, required=True)
    pb.add_argument("--manifest-path", type=Path, required=True)
    pb.add_argument("--output-dir", type=Path, required=True)
    pb.add_argument("--group-size", type=int, default=8)
    pb.add_argument("--temperature", type=float, default=0.80)
    pb.add_argument("--max-new-tokens", type=int, default=12288)
    pb.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    pb.add_argument("--max-num-seqs", type=int, default=128)
    pb.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=True)
    pb.add_argument("--workers", type=int, default=16)
    pb.add_argument("--limit-problems", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "build-humaneval":
        audit = build_humaneval_plus_manifest(
            output_path=args.output_path,
            train_coding_path=args.train_coding_path,
            track5_coding_path=args.track5_coding_path,
            workers=args.workers,
        )
        audit_path = args.output_path.with_name("humaneval_plus_manifest_audit.json")
        audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(audit, indent=2))
    elif args.cmd == "build-candidates":
        root = args.repo_root
        args.output_dir.mkdir(parents=True, exist_ok=True)
        cd_audit = build_disjoint_countdown_candidates(
            output_path=args.output_dir / "countdown_err_candidates_128.jsonl",
            exclude_paths=[
                root / "outputs/rlvr/manifests/train_3domain_v1/train_logic_countdown_4num.jsonl",
                root / "outputs/rlvr/e0f/e0f_cross_domain_v1/manifests/logic_countdown_48.jsonl",
                root / "outputs/rlvr/phase4/manifests/fresh_countdown_96.jsonl",
            ],
            target_n=128,
        )
        kc_audit = build_disjoint_kodcode_candidates(
            output_path=args.output_dir / "coding_err_candidates_144.jsonl",
            existing_heldout_path=root / "outputs/rlvr/manifests/train_3domain_v1/eval_coding_kodcode_heldout.jsonl",
            exclude_paths=[
                root / "outputs/rlvr/manifests/train_3domain_v1/train_coding_kodcode.jsonl",
                root / "outputs/rlvr/e0f/e0f_cross_domain_v1/manifests/coding_kodcode_48.jsonl",
            ],
            extra_per_diff=16,
            workers=args.workers,
        )
        full_audit = {"countdown_candidates": cd_audit, "coding_candidates": kc_audit}
        (args.output_dir / "candidate_pools_audit.json").write_text(json.dumps(full_audit, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(full_audit, indent=2))
    elif args.cmd == "harvest":
        run_pi0_harvest(args)
    elif args.cmd == "eval-s-err":
        run_domain_s_err_eval(args)
    elif args.cmd == "eval-humaneval":
        run_humaneval_plus_eval(args)


if __name__ == "__main__":
    main()
