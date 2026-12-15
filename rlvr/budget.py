"""E0-B Response Budget Qualification: resumable prefix continuation, equivalence validation,
budget curves, marginal efficiency, and truncation attribution.

Exploits an existing E0-A run read-only (never mutating source files) by feeding exact
``TokensPrompt(prompt_token_ids=prompt_ids + prefix_resp_ids)`` into vLLM, preserving
native token sequences, stop token IDs, ``top_p``, and ``logprobs_mode="raw_logprobs"``.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from rlvr._utils.metrics import compute_repetition_rate

from .advantages import (
    compute_candidate_pkpo_advantages,
    compute_rloo_advantages,
    compute_zerosum_pkpo_advantages,
    pass_at_k_unbiased,
)
from .config import (
    collect_environment,
    dump_yaml,
    resolve_git_revision,
    resolve_model_revision,
)
from .diagnostics import _percentile, paired_bootstrap_ci
from .inference import (
    GPUSampler,
    _extract_sampled_logprobs,
    _save_token_npz,
    _write_trajectories_atomic,
    load_completed_trajectories,
)
from .prompting import compute_mode_think_answer_tokens, resolve_e0a_stop_tokens, resolve_think_token_ids
from .verifier import verify_response

ATTRIBUTION_BUCKETS = (
    "solved_post_solution_overthinking",
    "solved_genuine_budget_progress",
    "completed_wrong_math_difficulty",
    "still_truncated_repetitive",
    "still_truncated_nonrepetitive",
)

_CONCLUSION_PATTERNS = [
    re.compile(
        r"\b(?:final\s+answer|the\s+answer|answer|total\s+number|total|result|value|sum|product|"
        r"area|volume|perimeter|length|remainder|probability|maximum|minimum|ratio|count)\s*"
        r"(?:is|should\s+be|would\s+be|must\s+be|will\s+be|equals|=|:)\s*(?:\\?\$|\$)?\s*"
        r"([^\n.,;!?]{1,48})",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:therefore|thus|hence|so),?\s+(?:the\s+)?(?:final\s+)?(?:answer|result|value|it|"
        r"number|sum|area|total)\s*(?:is|should\s+be|must\s+be|equals|=)\s*(?:\\?\$|\$)?\s*"
        r"([^\n.,;!?]{1,48})",
        flags=re.IGNORECASE,
    ),
    re.compile(r"(?m)^\s*Answer\s*:\s*([^\n]{1,48})", flags=re.IGNORECASE),
]


@dataclass
class E0BConfig:
    experiment_id: str = "e0b_budget_qualification"
    run_id: str = "e0b_deepseek_budget_v1"
    e0a_source_dir: str = "outputs/rlvr/e0a/e0a_deepseek_r1_1p5b_v1"
    output_dir: str = "outputs/rlvr/e0b"

    # Model & inference
    model_checkpoint: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    model_local_dir: str = "/workspace/data/models/DeepSeek-R1-Distill-Qwen-1.5B"
    model_revision: str = "resolve_and_pin"
    prompt_family: str = "deepseek_r1"
    dtype: str = "bfloat16"
    gpu_memory_utilization: float = 0.85
    max_model_len_16k: int = 17408
    max_model_len_20k: int = 21504
    max_num_seqs_16k: int = 16
    max_num_seqs_20k: int = 12
    enable_prefix_caching: bool = True
    enforce_eager: bool = False
    logprobs_mode: str = "raw_logprobs"

    # Bounded Track 1 sweep (T=0.60 and T=1.00 only)
    target_temperatures: list[float] = field(default_factory=lambda: [0.6, 1.0])
    reference_e0a_temperatures: list[float] = field(default_factory=lambda: [0.4, 0.8])
    base_budget: int = 8192
    prefix_eval_budgets: list[int] = field(default_factory=lambda: [4096, 6144, 8192])
    stage_budgets: list[int] = field(default_factory=lambda: [12288, 16384])
    conditional_stage_budget: int | None = 20480
    plateau_min_pass1_gain_pp: float = 1.5
    plateau_min_trunc_solve_rate: float = 0.10

    # Sampling parameters matching E0-A
    top_p: float = 0.95
    top_k: int = -1
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    seed: int = 42
    rollouts_per_problem: int = 8
    k_pkpo: int = 4
    verifier_timeout_seconds: int = 10
    reward_correct: float = 1.0
    reward_incorrect: float = 0.0

    # Part A Equivalence validation
    greedy_check_problem_indices: list[int] = field(default_factory=lambda: [0, 12, 18, 22])
    greedy_check_split: int = 2048
    greedy_check_total: int = 4096
    stochastic_check_problem_indices: list[int] = field(
        default_factory=lambda: [0, 2, 12, 15, 18, 19, 21, 22]
    )
    stochastic_check_rollouts: int = 4
    stochastic_check_temperature: float = 1.0
    stochastic_check_budget: int = 16384

    # Safety guardrail
    max_wall_clock_seconds: float = 5400.0

    def to_nested_dict(self) -> dict:
        return {"e0b": asdict(self)}


# ---------------------------------------------------------------------------
# Pure statistical helpers (zero scipy dependency)
# ---------------------------------------------------------------------------

def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's exact test p-value for a 2x2 table [[a, b], [c, d]]."""
    if min(a, b, c, d) < 0:
        raise ValueError(f"Negative cell count in 2x2 table: {(a, b, c, d)}")
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    if n == 0:
        return 1.0

    def _pmf(x: int) -> float:
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / math.comb(n, c1)

    p_obs = _pmf(a)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_val = sum(_pmf(x) for x in range(lo, hi + 1) if _pmf(x) <= p_obs + 1e-12)
    return min(1.0, max(0.0, float(p_val)))


def ks_2samp_test(
    x: list[float] | np.ndarray,
    y: list[float] | np.ndarray,
    *,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict:
    """Two-sample Kolmogorov-Smirnov test (exact D, asymptotic p-value, and permutation p-value)."""
    xa = np.sort(np.asarray(x, dtype=np.float64))
    ya = np.sort(np.asarray(y, dtype=np.float64))
    n1, n2 = xa.size, ya.size
    if n1 == 0 or n2 == 0:
        return {"statistic": 0.0, "p_asymptotic": 1.0, "p_permutation": 1.0, "n1": int(n1), "n2": int(n2)}

    def _ks_stat(a_sorted: np.ndarray, b_sorted: np.ndarray) -> float:
        grid = np.concatenate([a_sorted, b_sorted])
        cdf1 = np.searchsorted(a_sorted, grid, side="right") / a_sorted.size
        cdf2 = np.searchsorted(b_sorted, grid, side="right") / b_sorted.size
        return float(np.max(np.abs(cdf1 - cdf2)))

    d_obs = _ks_stat(xa, ya)
    n_eff = (n1 * n2) / (n1 + n2)
    lam = (math.sqrt(n_eff) + 0.12 + 0.11 / math.sqrt(n_eff)) * d_obs
    if lam <= 0.0:
        p_asym = 1.0
    else:
        s = 0.0
        for k in range(1, 101):
            term = (-1) ** (k - 1) * math.exp(-2.0 * (k * k) * (lam * lam))
            s += term
            if abs(term) < 1e-12:
                break
        p_asym = min(1.0, max(0.0, 2.0 * s))

    pooled = np.concatenate([xa, ya])
    rng = np.random.default_rng(seed)
    ge_count = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        d_p = _ks_stat(np.sort(perm[:n1]), np.sort(perm[n1:]))
        if d_p >= d_obs - 1e-12:
            ge_count += 1
    p_perm = (ge_count + 1) / (n_perm + 1)
    return {
        "statistic": round(d_obs, 6),
        "p_asymptotic": round(p_asym, 6),
        "p_permutation": round(p_perm, 6),
        "n1": int(n1),
        "n2": int(n2),
    }


def mann_whitney_u_test(
    x: list[float] | np.ndarray,
    y: list[float] | np.ndarray,
    *,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict:
    """Two-sided Mann-Whitney U test (tie-corrected normal approximation + permutation p-value)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n1, n2 = xa.size, ya.size
    if n1 == 0 or n2 == 0:
        return {"u_stat": 0.0, "p_normal": 1.0, "p_permutation": 1.0, "n1": int(n1), "n2": int(n2)}

    pooled = np.concatenate([xa, ya])
    n = n1 + n2
    order = np.argsort(pooled, kind="mergesort")
    sorted_vals = pooled[order]
    ranks = np.empty(n, dtype=np.float64)
    tie_sum = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        t = j - i
        if t > 1:
            tie_sum += t * t * t - t
        i = j

    r1 = float(ranks[:n1].sum())
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    var_denom = n * (n - 1)
    tie_corr = 1.0 - (tie_sum / (n * n * n - n)) if n > 1 else 1.0
    var = (n1 * n2 * (n + 1) / 12.0) * max(tie_corr, 0.0) if var_denom > 0 else 0.0
    if var <= 0.0:
        p_norm = 1.0
    else:
        z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
        z = max(0.0, z)
        p_norm = math.erfc(z / math.sqrt(2.0))

    # Permutation p-value on |R1 - E[R1]| using fixed ranks (fast & exact for ties!)
    dev_obs = abs(r1 - (mu + n1 * (n1 + 1) / 2.0))
    rng = np.random.default_rng(seed)
    ge_count = 0
    exp_r1 = mu + n1 * (n1 + 1) / 2.0
    for _ in range(n_perm):
        idx = rng.choice(n, size=n1, replace=False)
        if abs(float(ranks[idx].sum()) - exp_r1) >= dev_obs - 1e-12:
            ge_count += 1
    p_perm = (ge_count + 1) / (n_perm + 1)
    return {
        "u_stat": round(u1, 2),
        "p_normal": round(min(1.0, max(0.0, p_norm)), 6),
        "p_permutation": round(p_perm, 6),
        "n1": int(n1),
        "n2": int(n2),
    }


# ---------------------------------------------------------------------------
# Prefix concatenation, post-hoc slicing, and pre-8192 answer detection
# ---------------------------------------------------------------------------

def make_extension_seed(
    base_seed: int,
    problem_idx: int,
    temp_idx: int,
    rollout_idx: int,
    stage_budget: int,
) -> int:
    """Deterministic distinct seed for each (problem, temp, rollout, extension stage)."""
    stage_code = int(stage_budget) // 1024
    return int(base_seed + 10_000_000 + stage_code * 1_000_000 + temp_idx * 100_000 + problem_idx * 100 + rollout_idx)


def concatenate_extension(
    prefix_resp_ids: list[int],
    prefix_logprobs: list[float],
    ext_resp_ids: list[int],
    ext_logprobs: list[float],
) -> tuple[list[int], list[float]]:
    """Concatenate prefix and continuation token IDs & logprobs with strict length invariants."""
    if len(prefix_resp_ids) != len(prefix_logprobs):
        raise ValueError(
            f"Prefix length mismatch: {len(prefix_resp_ids)} tokens vs {len(prefix_logprobs)} logprobs"
        )
    if len(ext_resp_ids) != len(ext_logprobs):
        raise ValueError(
            f"Extension length mismatch: {len(ext_resp_ids)} tokens vs {len(ext_logprobs)} logprobs"
        )
    full_ids = list(prefix_resp_ids) + list(ext_resp_ids)
    full_lps = [float(x) for x in prefix_logprobs] + [float(x) for x in ext_logprobs]
    if len(full_ids) != len(full_lps):
        raise RuntimeError("Concatenated token and logprob lengths diverged")
    return full_ids, full_lps


def compute_think_answer_counts(
    resp_ids: list[int],
    raw_text: str,
    tokenizer,
    end_think_tok_id: int | None,
    *,
    prompt_family: str = "deepseek_r1",
    think_open_tok_id: int | None = None,
) -> tuple[bool, int, int]:
    """Compute (has_end_think, think_tokens, answer_tokens) via shared mode-aware helper."""
    ta = compute_mode_think_answer_tokens(
        resp_ids,
        raw_text,
        prompt_family=prompt_family,
        think_open_tok_id=think_open_tok_id,
        think_close_tok_id=end_think_tok_id,
        tokenizer=tokenizer,
    )
    return bool(ta["has_end_think"]), int(ta["think_tokens"]), int(ta["answer_tokens"])


def slice_trajectory_at_budget(
    record: dict,
    resp_ids: list[int],
    sampled_logprobs: list[float],
    budget: int,
    tokenizer,
    stop_ids: list[int],
    end_think_tok_id: int | None,
    *,
    reward_correct: float = 1.0,
    reward_incorrect: float = 0.0,
    verifier_timeout_seconds: int = 10,
) -> dict:
    """Exact post-hoc evaluation of a trajectory under response token cap ``budget``.

    Invariants:
    - If ``len(resp_ids) > budget``: slices to ``[:budget]`` with ``finish_reason="length"``,
      ``truncated=True``, ``ended_with_eos=False``, and reward ``0.0`` (strict truncation contract).
    - If ``len(resp_ids) <= budget``: keeps full ``resp_ids`` and preserves original
      ``finish_reason`` (``"stop"`` when cleanly terminated, ``"length"`` if already capped).
    """
    if budget <= 0:
        raise ValueError(f"budget must be positive, got {budget}")
    if len(resp_ids) != len(sampled_logprobs):
        raise ValueError(f"Token/logprob length mismatch: {len(resp_ids)} vs {len(sampled_logprobs)}")

    orig_finish = str(record["finish_reason"])
    if len(resp_ids) > budget:
        used_ids = resp_ids[:budget]
        used_lps = sampled_logprobs[:budget]
        finish_reason = "length"
        truncated = True
        ended_with_eos = False
    else:
        used_ids = list(resp_ids)
        used_lps = list(sampled_logprobs)
        finish_reason = orig_finish
        truncated = finish_reason == "length"
        ended_with_eos = (len(used_ids) > 0 and used_ids[-1] in stop_ids) or (finish_reason == "stop")

    raw_text = tokenizer.decode(used_ids, skip_special_tokens=False)
    clean_text = tokenizer.decode(used_ids, skip_special_tokens=True)
    ver = verify_response(
        gold=record["gold_answer"],
        response_text=clean_text,
        truncated=truncated,
        reward_correct=reward_correct,
        reward_incorrect=reward_incorrect,
        timeout_seconds=verifier_timeout_seconds,
    )
    has_end_think, think_toks, answer_toks = compute_think_answer_counts(
        used_ids,
        raw_text,
        tokenizer,
        end_think_tok_id,
        prompt_family=record.get("prompt_family", "deepseek_r1"),
        think_open_tok_id=resolve_think_token_ids(tokenizer)[0] if tokenizer is not None else None,
    )
    rep4 = compute_repetition_rate(used_ids, n=4)
    seq_lp = float(sum(used_lps))
    mean_lp = float(seq_lp / max(len(used_lps), 1))

    return {
        "request_id": record["request_id"],
        "canon_id": record["canon_id"],
        "problem_index": int(record["problem_index"]),
        "temperature": float(record["temperature"]),
        "rollout_index": int(record["rollout_index"]),
        "budget": int(budget),
        "response_tokens": len(used_ids),
        "think_tokens": think_toks,
        "answer_tokens": answer_toks,
        "has_end_think": has_end_think,
        "ended_with_eos": ended_with_eos,
        "finish_reason": finish_reason,
        "truncated": truncated,
        "gold_answer": record["gold_answer"],
        "reward": ver["reward"],
        "correct": ver["correct"],
        "extracted_answer": ver["extracted_answer"],
        "has_boxed_answer": ver["has_boxed_answer"],
        "box_location": ver["box_location"],
        "parser_status": ver["parser_status"],
        "failure_category": ver["failure_category"],
        "boxed_matches_if_truncated": ver["boxed_matches_if_truncated"],
        "rep4": round(float(rep4), 6) if rep4 is not None else 0.0,
        "mean_token_surprisal_nats": round(-mean_lp, 6),
    }


def extract_all_boxed(text: str) -> list[tuple[int, str]]:
    """Return all balanced ``\\boxed{...}`` expressions with their character start offsets."""
    results: list[tuple[int, str]] = []
    search_from = 0
    marker = "\\boxed"
    while True:
        idx = text.find(marker, search_from)
        if idx == -1:
            break
        j = idx + len(marker)
        while j < len(text) and text[j].isspace():
            j += 1
        if j >= len(text) or text[j] != "{":
            search_from = idx + len(marker)
            continue
        depth = 0
        k = j
        end_brace = -1
        while k < len(text):
            ch = text[k]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_brace = k
                    break
            k += 1
        if end_brace != -1:
            results.append((idx, text[j + 1 : end_brace].strip()))
            search_from = end_brace + 1
        else:
            search_from = idx + len(marker)
    return results


def _math_verify_equiv(gold: str, cand: str, timeout_seconds: int = 5) -> bool:
    """Safe Math-Verify equivalence check for pre-8192 candidate expressions."""
    from math_verify import LatexExtractionConfig, parse, verify

    clean_gold = str(gold).strip().strip("$").strip()
    clean_cand = str(cand).strip().strip("$").strip()
    if not clean_cand or len(clean_cand) > 64:
        return False
    if re.sub(r"\s+", "", clean_cand) == re.sub(r"\s+", "", clean_gold):
        return True
    try:
        extract = [LatexExtractionConfig()]
        target = parse(f"${clean_gold}$", extract, fallback_mode="no_fallback")
        actual = parse(f"${clean_cand}$", extract, fallback_mode="no_fallback")
        if not target or not actual:
            return False
        return bool(verify(target, actual))
    except Exception:
        return False


def detect_pre_8192_correct_answer(
    prefix_text_8192: str,
    gold_answer: str,
    tokenizer=None,
) -> dict:
    """Detect whether the <=8,192 prefix already contained the correct answer.

    Checks two explicit signals in order of strength:
    1. Any balanced ``\\boxed{...}`` in ``prefix_text_8192`` that verifies equal to ``gold_answer``.
    2. An explicit conclusion statement (e.g., ``the answer is ...``, ``therefore the value = ...``)
       whose extracted expression verifies equal to ``gold_answer``.
    """
    cache: dict[str, bool] = {}

    def _matches(cand: str) -> bool:
        key = cand.strip()
        if key not in cache:
            cache[key] = _math_verify_equiv(gold_answer, key)
        return cache[key]

    def _tok_offset(char_pos: int) -> int | None:
        if tokenizer is None:
            return None
        return len(tokenizer(prefix_text_8192[:char_pos], add_special_tokens=False).input_ids)

    # Tier 1: Any boxed answer inside <= 8,192 prefix
    for char_pos, expr in extract_all_boxed(prefix_text_8192):
        if _matches(expr):
            return {
                "found": True,
                "method": "boxed_before_8192",
                "matched_expression": expr,
                "char_offset": int(char_pos),
                "approx_token_offset": _tok_offset(char_pos),
                "context_snippet": prefix_text_8192[max(0, char_pos - 80) : char_pos + 120],
            }

    # Tier 2: Explicit conclusion phrases inside <= 8,192 prefix
    for pat in _CONCLUSION_PATTERNS:
        for m in pat.finditer(prefix_text_8192):
            raw_cand = m.group(1).strip()
            # Clean trailing markdown/punctuation and extract concise math expression
            cand = re.sub(r"[\*`\"']+|\.$", "", raw_cand).strip()
            cand = cand.split("$")[0].strip() if cand.count("$") == 1 else cand.strip("$").strip()
            # If phrase continues with explanatory words, take leading math/number token if present
            parts = [cand]
            m_lead = re.match(r"^([+-]?\d+(?:/\d+|\.\d+)?|\\frac\{[^}]+\}\{[^}]+\}|[+-]?\\sqrt\{[^}]+\})", cand)
            if m_lead:
                parts.append(m_lead.group(1))
            for piece in parts:
                if piece and _matches(piece):
                    char_pos = m.start()
                    return {
                        "found": True,
                        "method": "conclusion_phrase_before_8192",
                        "matched_expression": piece,
                        "char_offset": int(char_pos),
                        "approx_token_offset": _tok_offset(char_pos),
                        "context_snippet": prefix_text_8192[max(0, char_pos - 60) : m.end() + 80],
                    }

    return {
        "found": False,
        "method": "none",
        "matched_expression": None,
        "char_offset": None,
        "approx_token_offset": None,
        "context_snippet": None,
    }


def classify_truncation_attribution(
    truncated_8192_records: list[dict],
    prefix_text_by_req_id: dict[str, str],
    tokenizer=None,
) -> dict:
    """Assign every 8,192-truncated trajectory to exactly one mutually exclusive attribution bucket."""
    per_item: list[dict] = []
    overall_counts = {b: 0 for b in ATTRIBUTION_BUCKETS}
    by_temp_counts: dict[str, dict[str, int]] = {}

    for rec in truncated_8192_records:
        req_id = rec["request_id"]
        t_key = f"{float(rec['temperature']):.2f}"
        if t_key not in by_temp_counts:
            by_temp_counts[t_key] = {b: 0 for b in ATTRIBUTION_BUCKETS}

        final_truncated = bool(rec["truncated"])
        final_correct = bool(rec["correct"])
        final_rep4 = float(rec.get("rep4", 0.0))

        pre_check = {"found": False, "method": "not_checked_unsolved", "matched_expression": None, "char_offset": None, "approx_token_offset": None, "context_snippet": None}
        if final_correct and not final_truncated:
            pre_check = detect_pre_8192_correct_answer(
                prefix_text_by_req_id[req_id],
                rec["gold_answer"],
                tokenizer=tokenizer,
            )
            bucket = (
                "solved_post_solution_overthinking"
                if pre_check["found"]
                else "solved_genuine_budget_progress"
            )
        elif not final_truncated:
            bucket = "completed_wrong_math_difficulty"
        elif final_rep4 > 0.60:
            bucket = "still_truncated_repetitive"
        else:
            bucket = "still_truncated_nonrepetitive"

        assert bucket in ATTRIBUTION_BUCKETS
        overall_counts[bucket] += 1
        by_temp_counts[t_key][bucket] += 1

        per_item.append(
            {
                "request_id": req_id,
                "temperature": float(rec["temperature"]),
                "problem_index": int(rec["problem_index"]),
                "canon_id": rec["canon_id"],
                "rollout_index": int(rec["rollout_index"]),
                "gold_answer": rec["gold_answer"],
                "final_response_tokens": int(rec["response_tokens"]),
                "final_truncated": final_truncated,
                "final_correct": final_correct,
                "final_extracted_answer": rec["extracted_answer"],
                "final_parser_status": rec["parser_status"],
                "final_rep4": round(final_rep4, 6),
                "bucket": bucket,
                "pre_8192_detection": pre_check,
            }
        )

    total = len(truncated_8192_records)
    assert sum(overall_counts.values()) == total, "Attribution partition invariant violated!"
    return {
        "total_8192_truncated": total,
        "overall_counts": overall_counts,
        "overall_fracs": {b: round(overall_counts[b] / max(1, total), 4) for b in ATTRIBUTION_BUCKETS},
        "by_temperature": {
            tk: {
                "total": sum(cnts.values()),
                "counts": cnts,
                "fracs": {b: round(cnts[b] / max(1, sum(cnts.values())), 4) for b in ATTRIBUTION_BUCKETS},
            }
            for tk, cnts in sorted(by_temp_counts.items())
        },
        "items": per_item,
    }


def compute_marginal_budget_metrics(budget_rows: list[dict]) -> list[dict]:
    """Attach cumulative & incremental token/accuracy/marginal-efficiency metrics across sorted budgets."""
    ordered = sorted(budget_rows, key=lambda r: int(r["budget"]))
    out: list[dict] = []
    prev: dict | None = None
    for row in ordered:
        r = dict(row)
        tot_tok = int(r["total_tokens"])
        tot_corr = int(r["total_correct"])
        r["overall_correct_per_1m_tokens"] = round(tot_corr / max(tot_tok / 1_000_000.0, 1e-9), 2)
        if prev is None:
            r["delta_tokens_from_prev"] = None
            r["delta_correct_from_prev"] = None
            r["delta_pass_at_1_pp"] = None
            r["marginal_correct_per_1m_tokens"] = None
        else:
            d_tok = tot_tok - int(prev["total_tokens"])
            d_corr = tot_corr - int(prev["total_correct"])
            d_p1_pp = (float(r["pass_at_1"]) - float(prev["pass_at_1"])) * 100.0
            r["delta_tokens_from_prev"] = int(d_tok)
            r["delta_correct_from_prev"] = int(d_corr)
            r["delta_pass_at_1_pp"] = round(d_p1_pp, 2)
            r["marginal_correct_per_1m_tokens"] = (
                round(d_corr / (d_tok / 1_000_000.0), 2) if d_tok > 0 else 0.0
            )
        out.append(r)
        prev = r
    return out


def should_extend_beyond_16k(
    curves_by_temp: dict[str, list[dict]],
    *,
    min_pass1_gain_pp: float = 1.5,
    min_trunc_solve_rate: float = 0.10,
) -> dict:
    """Evaluate stopping criterion at 12,288 -> 16,384 to decide whether to step to 20,480."""
    per_temp: dict[str, dict] = {}
    any_not_plateaued = False
    for tk, rows in sorted(curves_by_temp.items()):
        by_b = {int(r["budget"]): r for r in rows}
        if 12288 not in by_b or 16384 not in by_b:
            continue
        r12 = by_b[12288]
        r16 = by_b[16384]
        gain_pp = (float(r16["pass_at_1"]) - float(r12["pass_at_1"])) * 100.0
        n_trunc_12 = int(r12["n_truncated"])
        d_corr = int(r16["total_correct"]) - int(r12["total_correct"])
        trunc_solve_rate = d_corr / max(1, n_trunc_12)
        not_plateaued = (gain_pp > min_pass1_gain_pp) or (trunc_solve_rate > min_trunc_solve_rate)
        if not_plateaued:
            any_not_plateaued = True
        per_temp[tk] = {
            "pass_at_1_12k": r12["pass_at_1"],
            "pass_at_1_16k": r16["pass_at_1"],
            "pass_at_1_gain_pp": round(gain_pp, 2),
            "n_truncated_at_12k": n_trunc_12,
            "delta_correct_12k_to_16k": d_corr,
            "trunc_solve_rate_12k_to_16k": round(trunc_solve_rate, 4),
            "exceeds_pass1_threshold": gain_pp > min_pass1_gain_pp,
            "exceeds_trunc_solve_threshold": trunc_solve_rate > min_trunc_solve_rate,
            "not_plateaued": not_plateaued,
        }
    return {
        "should_extend_to_20480": any_not_plateaued,
        "min_pass1_gain_pp_threshold": min_pass1_gain_pp,
        "min_trunc_solve_rate_threshold": min_trunc_solve_rate,
        "by_temperature": per_temp,
    }


def summarize_budget_slice(
    sliced_records: list[dict],
    temperature: float,
    budget: int,
    *,
    n_problems: int = 32,
    rollouts_per_problem: int = 8,
    k_pkpo: int = 4,
) -> dict:
    """Compute all E0-B metrics for one (temperature, budget) slice."""
    by_p: dict[int, list[dict]] = defaultdict(list)
    for r in sliced_records:
        by_p[int(r["problem_index"])].append(r)

    p1_vals, p4_vals, p8_vals = [], [], []
    rloo_inf = cand_inf = zsum_inf = 0
    for p_idx in range(n_problems):
        grp = sorted(by_p[p_idx], key=lambda x: x["rollout_index"])
        rewards = [int(bool(x["correct"])) for x in grp]
        c = sum(rewards)
        g = len(grp)
        p1_vals.append(pass_at_k_unbiased(g, c, 1))
        if g >= 4:
            p4_vals.append(pass_at_k_unbiased(g, c, 4))
        p8_vals.append(pass_at_k_unbiased(g, c, g))
        rloo_inf += int(any(abs(a) > 1e-12 for a in compute_rloo_advantages(rewards)))
        cand_inf += int(any(abs(a) > 1e-12 for a in compute_candidate_pkpo_advantages(rewards, k=k_pkpo)))
        zsum_inf += int(any(abs(a) > 1e-12 for a in compute_zerosum_pkpo_advantages(rewards, k=k_pkpo)))

    n_trajs = len(sliced_records)
    n_trunc = sum(1 for x in sliced_records if x["truncated"])
    n_comp = n_trajs - n_trunc
    n_corr = sum(1 for x in sliced_records if x["correct"])
    lens = sorted(int(x["response_tokens"]) for x in sliced_records)
    rep4s = [float(x["rep4"]) for x in sliced_records]
    trunc_rep4s = [float(x["rep4"]) for x in sliced_records if x["truncated"]]

    return {
        "temperature": float(temperature),
        "budget": int(budget),
        "n_problems": int(n_problems),
        "n_trajectories": int(n_trajs),
        "n_completed": int(n_comp),
        "n_truncated": int(n_trunc),
        "total_correct": int(n_corr),
        "total_tokens": int(sum(lens)),
        "pass_at_1": round(statistics.mean(p1_vals), 4),
        "pass_at_4": round(statistics.mean(p4_vals), 4) if p4_vals else None,
        "pass_at_8": round(statistics.mean(p8_vals), 4),
        "completed_accuracy": round(
            sum(1 for x in sliced_records if x["correct"] and not x["truncated"]) / max(1, n_comp),
            4,
        ),
        "truncation_rate": round(n_trunc / max(1, n_trajs), 4),
        "end_think_rate": round(sum(1 for x in sliced_records if x["has_end_think"]) / max(1, n_trajs), 4),
        "eos_rate": round(sum(1 for x in sliced_records if x["ended_with_eos"]) / max(1, n_trajs), 4),
        "rloo_informative_frac": round(rloo_inf / max(1, n_problems), 4),
        "candidate_pkpo_informative_frac": round(cand_inf / max(1, n_problems), 4),
        "zerosum_pkpo_informative_frac": round(zsum_inf / max(1, n_problems), 4),
        "length_mean": round(statistics.mean(lens), 1) if lens else 0.0,
        "length_median": round(_percentile(lens, 0.50), 1) if lens else 0.0,
        "length_p90": round(_percentile(lens, 0.90), 1) if lens else 0.0,
        "mean_rep4": round(statistics.mean(rep4s), 4) if rep4s else 0.0,
        "severe_rep4_gt_080_rate": round(sum(1 for v in rep4s if v > 0.80) / max(1, n_trajs), 4),
        "trunc_rep4_gt_060_rate": round(
            sum(1 for v in trunc_rep4s if v > 0.60) / max(1, len(trunc_rep4s)), 4
        )
        if trunc_rep4s
        else 0.0,
    }


# ---------------------------------------------------------------------------
# vLLM engine lifecycle & resumable prefix-extension execution
# ---------------------------------------------------------------------------

def _load_e0a_source(e0a_dir: Path) -> tuple[list[dict], dict[str, dict]]:
    manifest = [
        json.loads(line)
        for line in (e0a_dir / "dataset_manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]
    trajs_list = [
        json.loads(line)
        for line in (e0a_dir / "trajectories.jsonl").read_text().splitlines()
        if line.strip()
    ]
    trajs_by_id = {t["request_id"]: t for t in trajs_list}
    return manifest, trajs_by_id


def _load_tokens_for_record(rec: dict, e0a_dir: Path, run_dir: Path) -> tuple[list[int], list[int], list[float]]:
    local_npz = run_dir / "token_data" / f"{rec['request_id']}.npz"
    src_path = local_npz if local_npz.exists() else (e0a_dir / rec["token_data_path"])
    arr = np.load(src_path)
    return (
        arr["prompt_token_ids"].tolist(),
        arr["response_token_ids"].tolist(),
        arr["sampled_token_logprobs"].astype(np.float64).tolist(),
    )


def _create_vllm_engine(cfg: E0BConfig, max_model_len: int, max_num_seqs: int):
    from vllm import LLM

    t0 = time.perf_counter()
    llm = LLM(
        model=cfg.model_local_dir,
        dtype=cfg.dtype,
        kv_cache_dtype="auto",
        logprobs_mode=cfg.logprobs_mode,
        generation_config="vllm",
        enable_prefix_caching=cfg.enable_prefix_caching,
        enforce_eager=cfg.enforce_eager,
        tensor_parallel_size=1,
        max_model_len=int(max_model_len),
        max_num_seqs=int(max_num_seqs),
        gpu_memory_utilization=float(cfg.gpu_memory_utilization),
        max_logprobs=20,
        async_scheduling=False,
    )
    init_s = time.perf_counter() - t0
    print(
        f"[E0-B] vLLM engine ready in {init_s:.1f}s "
        f"(max_model_len={max_model_len}, max_num_seqs={max_num_seqs}, gmu={cfg.gpu_memory_utilization})",
        flush=True,
    )
    return llm, init_s


def _shutdown_vllm_engine(llm) -> None:
    try:
        if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
            llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def extend_requests_to_budget(
    llm,
    cfg: E0BConfig,
    target_req_ids: list[str],
    target_budget: int,
    state_by_id: dict[str, dict],
    e0a_dir: Path,
    run_dir: Path,
    tokenizer,
    stop_ids: list[int],
    end_think_tok_id: int | None,
    max_model_len: int,
    stage_label: str,
) -> dict:
    """Resumably extend any still-truncated requests in ``target_req_ids`` up to ``target_budget``."""
    from vllm import SamplingParams, TokensPrompt

    token_dir = run_dir / "token_data"
    token_dir.mkdir(parents=True, exist_ok=True)
    ext_jsonl_path = run_dir / "extended_trajectories.jsonl"
    bos_id = getattr(tokenizer, "bos_token_id", None)

    pending: list[dict] = []
    for req_id in target_req_ids:
        rec = state_by_id[req_id]
        if not rec["truncated"]:
            continue
        if int(rec["response_tokens"]) >= int(target_budget):
            continue
        p_ids, r_ids, lps = _load_tokens_for_record(rec, e0a_dir=e0a_dir, run_dir=run_dir)
        if len(r_ids) >= target_budget:
            continue
        delta = int(target_budget) - len(r_ids)
        combined = p_ids + r_ids
        if len(combined) + delta > max_model_len:
            raise ValueError(
                f"{req_id}: combined_len({len(combined)}) + delta({delta}) > max_model_len({max_model_len})"
            )
        if bos_id is not None and combined.count(bos_id) != 1:
            raise ValueError(f"{req_id}: expected exactly 1 BOS token in prefix, got {combined.count(bos_id)}")
        if any(s in r_ids for s in stop_ids):
            raise ValueError(f"{req_id}: stop token already present inside truncated prefix!")
        pending.append(
            {
                "request_id": req_id,
                "record": rec,
                "prompt_ids": p_ids,
                "prefix_resp_ids": r_ids,
                "prefix_logprobs": lps,
                "delta": delta,
                "combined_ids": combined,
            }
        )

    if not pending:
        print(f"[E0-B] {stage_label} (-> {target_budget}): 0 pending (all cached/completed).", flush=True)
        return {"stage": stage_label, "target_budget": target_budget, "n_extended": 0, "wall_clock_s": 0.0}

    temp_idx_map = {round(float(t), 2): idx for idx, t in enumerate(sorted(cfg.target_temperatures))}
    prompts_flat = [TokensPrompt(prompt_token_ids=item["combined_ids"]) for item in pending]
    params_flat = [
        SamplingParams(
            temperature=float(item["record"]["temperature"]),
            top_p=float(cfg.top_p),
            top_k=int(cfg.top_k),
            min_p=float(cfg.min_p),
            repetition_penalty=float(cfg.repetition_penalty),
            frequency_penalty=float(cfg.frequency_penalty),
            presence_penalty=float(cfg.presence_penalty),
            max_tokens=int(item["delta"]),
            min_tokens=0,
            seed=make_extension_seed(
                cfg.seed,
                int(item["record"]["problem_index"]),
                temp_idx_map.get(round(float(item["record"]["temperature"]), 2), 0),
                int(item["record"]["rollout_index"]),
                int(target_budget),
            ),
            ignore_eos=False,
            stop_token_ids=stop_ids,
            logprobs=1,
            detokenize=False,
        )
        for item in pending
    ]

    print(
        f"[E0-B] {stage_label} (-> {target_budget}): extending {len(pending)} trajectories...",
        flush=True,
    )
    sampler = GPUSampler(interval_s=1.0)
    sampler.start()
    t0 = time.perf_counter()
    outputs = llm.generate(prompts_flat, params_flat, use_tqdm=True)
    wall_s = time.perf_counter() - t0
    gpu_stats = sampler.stop()

    added_tokens_total = 0
    prefill_tokens_total = 0
    newly_completed = 0
    newly_solved = 0

    for item, out in zip(pending, outputs, strict=True):
        (comp,) = out.outputs
        ext_ids = list(comp.token_ids)
        ext_lps = _extract_sampled_logprobs(comp, ext_ids)
        full_ids, full_lps = concatenate_extension(
            item["prefix_resp_ids"],
            item["prefix_logprobs"],
            ext_ids,
            ext_lps,
        )
        added_tokens_total += len(ext_ids)
        prefill_tokens_total += len(item["combined_ids"])

        raw_text = tokenizer.decode(full_ids, skip_special_tokens=False)
        clean_text = tokenizer.decode(full_ids, skip_special_tokens=True)
        finish_reason = str(comp.finish_reason)
        truncated = finish_reason == "length"
        ended_with_eos = (len(full_ids) > 0 and full_ids[-1] in stop_ids) or (finish_reason == "stop")

        ver = verify_response(
            gold=item["record"]["gold_answer"],
            response_text=clean_text,
            truncated=truncated,
            reward_correct=cfg.reward_correct,
            reward_incorrect=cfg.reward_incorrect,
            timeout_seconds=cfg.verifier_timeout_seconds,
        )
        think_open_tok_id, _ = resolve_think_token_ids(tokenizer)
        pf = item["record"].get("prompt_family", getattr(cfg, "prompt_family", "deepseek_r1"))
        ta = compute_mode_think_answer_tokens(
            full_ids,
            raw_text,
            prompt_family=pf,
            think_open_tok_id=think_open_tok_id,
            think_close_tok_id=end_think_tok_id,
            tokenizer=tokenizer,
        )
        has_end_think = ta["has_end_think"]
        think_toks = ta["think_tokens"]
        answer_toks = ta["answer_tokens"]
        rep4 = compute_repetition_rate(full_ids, n=4)
        seq_lp = float(sum(full_lps))
        mean_lp = float(seq_lp / max(len(full_lps), 1))

        token_rel = _save_token_npz(
            token_dir=token_dir,
            request_id=item["request_id"],
            prompt_ids=item["prompt_ids"],
            response_ids=full_ids,
            sampled_logprobs=full_lps,
        )

        if not truncated:
            newly_completed += 1
        if ver["correct"]:
            newly_solved += 1

        updated = dict(item["record"])
        history = list(updated.get("extension_stages", []))
        history.append(
            {
                "stage": stage_label,
                "target_budget": int(target_budget),
                "prefix_tokens": len(item["prefix_resp_ids"]),
                "added_tokens": len(ext_ids),
                "total_response_tokens": len(full_ids),
                "finish_reason": finish_reason,
                "truncated": truncated,
                "correct": ver["correct"],
                "batch_wall_clock_s": round(wall_s, 3),
            }
        )
        updated.update(
            {
                "extended_from_e0a": True,
                "was_truncated_at_8192": True,
                "extension_stages": history,
                "max_budget_attempted": int(target_budget),
                "response_tokens": len(full_ids),
                "think_tokens": think_toks,
                "answer_tokens": answer_toks,
                "has_end_think": has_end_think,
                "ended_with_eos": ended_with_eos,
                "finish_reason": finish_reason,
                "truncated": truncated,
                "stop_reason": getattr(comp, "stop_reason", None),
                "reward": ver["reward"],
                "correct": ver["correct"],
                "extracted_answer": ver["extracted_answer"],
                "has_boxed_answer": ver["has_boxed_answer"],
                "box_location": ver["box_location"],
                "has_unclosed_boxed": ver["has_unclosed_boxed"],
                "fallback_answer_line": ver["fallback_answer_line"],
                "parser_status": ver["parser_status"],
                "failure_category": ver["failure_category"],
                "ungradable": ver["ungradable"],
                "verifier_error": ver["error_message"],
                "boxed_matches_if_truncated": ver["boxed_matches_if_truncated"],
                "rep4": round(float(rep4), 6) if rep4 is not None else 0.0,
                "sequence_logprob": round(seq_lp, 6),
                "mean_token_logprob": round(mean_lp, 6),
                "mean_token_surprisal_nats": round(-mean_lp, 6),
                "token_data_path": token_rel,
                "raw_text": raw_text,
            }
        )
        state_by_id[item["request_id"]] = updated

    # Persist all extended records atomically after every batch for crash-safe resumption.
    extended_only = [
        r for r in sorted(state_by_id.values(), key=lambda x: (x["temperature"], x["problem_index"], x["rollout_index"]))
        if r.get("extended_from_e0a")
    ]
    _write_trajectories_atomic(ext_jsonl_path, extended_only)

    tok_s = added_tokens_total / max(wall_s, 1e-6)
    print(
        f"[E0-B] {stage_label} done: {len(pending)} ext, +{added_tokens_total:,} tok in {wall_s:.1f}s "
        f"({tok_s:.0f} gen tok/s), newly_completed={newly_completed}, newly_solved={newly_solved}, "
        f"peak_vram={gpu_stats.get('peak_vram_mb')} MB",
        flush=True,
    )
    return {
        "stage": stage_label,
        "target_budget": int(target_budget),
        "n_extended": len(pending),
        "prefill_tokens_total": int(prefill_tokens_total),
        "added_tokens_total": int(added_tokens_total),
        "newly_completed": int(newly_completed),
        "newly_solved": int(newly_solved),
        "wall_clock_s": round(wall_s, 2),
        "aggregate_gen_tok_s": round(tok_s, 1),
        "gpu": gpu_stats,
    }


# ---------------------------------------------------------------------------
# Part A: Equivalence Validation (Check A1 Greedy + Check A2 Stochastic)
# ---------------------------------------------------------------------------

def run_equivalence_validation(
    llm,
    cfg: E0BConfig,
    manifest: list[dict],
    state_by_id: dict[str, dict],
    e0a_dir: Path,
    run_dir: Path,
    tokenizer,
    stop_ids: list[int],
    end_think_tok_id: int | None,
) -> tuple[dict, dict]:
    """Run Check A1 (greedy sanity check) and Check A2 (n=32 stochastic distributional check)."""
    from vllm import SamplingParams, TokensPrompt

    equiv_path = run_dir / "equivalence_validation.json"
    unint_path = run_dir / "equivalence_uninterrupted.jsonl"
    profile_entries: dict[str, dict] = {}

    # Helper to load canonical prompt token IDs from E0-A token_data (exact match!)
    def _get_prompt_ids(problem_index: int) -> tuple[dict, list[int]]:
        prob = manifest[problem_index]
        sample_req = f"{prob['canon_id']}__T1.00__r00"
        p_ids, _, _ = _load_tokens_for_record(state_by_id[sample_req], e0a_dir=e0a_dir, run_dir=run_dir)
        return prob, p_ids

    # ---- Check A1: Brief Greedy Sanity Check (4 prompts, 0->4096 vs 0->2048+2048) ----
    print("[E0-B] Check A1: Greedy (T=0.0) uninterrupted vs split-resumed sanity check...", flush=True)
    a1_probs = [_get_prompt_ids(idx) for idx in cfg.greedy_check_problem_indices]
    a1_sampler = GPUSampler(interval_s=1.0)
    a1_sampler.start()
    t0 = time.perf_counter()

    # Pass 1: Uninterrupted 0 -> 4096
    unint_prompts = [TokensPrompt(prompt_token_ids=list(p_ids)) for _, p_ids in a1_probs]
    unint_params = [
        SamplingParams(
            temperature=0.0,
            max_tokens=int(cfg.greedy_check_total),
            stop_token_ids=stop_ids,
            logprobs=1,
            detokenize=False,
        )
        for _ in a1_probs
    ]
    unint_outs = llm.generate(unint_prompts, unint_params, use_tqdm=False)

    # Pass 2: Resume from split prefix (exact first greedy_check_split tokens)
    resume_items = []
    for (prob, p_ids), out in zip(a1_probs, unint_outs, strict=True):
        (comp,) = out.outputs
        full_ids = list(comp.token_ids)
        full_lps = _extract_sampled_logprobs(comp, full_ids)
        split_at = min(int(cfg.greedy_check_split), len(full_ids) // 2 if len(full_ids) <= cfg.greedy_check_split else int(cfg.greedy_check_split))
        rem_budget = int(cfg.greedy_check_total) - split_at
        resume_items.append(
            {
                "prob": prob,
                "prompt_ids": p_ids,
                "unint_ids": full_ids,
                "unint_lps": full_lps,
                "unint_finish": str(comp.finish_reason),
                "split_at": split_at,
                "rem_budget": rem_budget,
            }
        )

    res_prompts = [
        TokensPrompt(prompt_token_ids=list(it["prompt_ids"]) + list(it["unint_ids"][: it["split_at"]]))
        for it in resume_items
    ]
    res_params = [
        SamplingParams(
            temperature=0.0,
            max_tokens=int(it["rem_budget"]),
            stop_token_ids=stop_ids,
            logprobs=1,
            detokenize=False,
        )
        for it in resume_items
    ]
    res_outs = llm.generate(res_prompts, res_params, use_tqdm=False)
    a1_wall_s = time.perf_counter() - t0
    a1_gpu = a1_sampler.stop()

    bos_id = getattr(tokenizer, "bos_token_id", None)
    a1_per_prompt = []
    all_matched_lp_diffs: list[float] = []
    total_second_half_tokens = 0
    total_second_half_exact_matches = 0
    total_prefix_matches = 0

    for it, rout in zip(resume_items, res_outs, strict=True):
        (rcomp,) = rout.outputs
        ext_ids = list(rcomp.token_ids)
        ext_lps = _extract_sampled_logprobs(rcomp, ext_ids)
        split_at = it["split_at"]
        u_tail_ids = it["unint_ids"][split_at:]
        u_tail_lps = it["unint_lps"][split_at:]

        min_len = min(len(u_tail_ids), len(ext_ids))
        first_div = None
        for idx in range(min_len):
            if u_tail_ids[idx] != ext_ids[idx]:
                first_div = idx
                break
        if first_div is None and len(u_tail_ids) != len(ext_ids):
            first_div = min_len

        prefix_match_len = min_len if first_div is None else first_div
        pos_matches = sum(1 for i in range(min_len) if u_tail_ids[i] == ext_ids[i])
        denom = max(len(u_tail_ids), len(ext_ids), 1)

        lp_diffs_prefix = [abs(u_tail_lps[i] - ext_lps[i]) for i in range(prefix_match_len)]
        all_matched_lp_diffs.extend(lp_diffs_prefix)
        total_second_half_tokens += denom
        total_second_half_exact_matches += pos_matches
        total_prefix_matches += prefix_match_len

        res_full_ids = it["unint_ids"][:split_at] + ext_ids
        u_ver = verify_response(
            it["prob"]["answer"],
            tokenizer.decode(it["unint_ids"], skip_special_tokens=True),
            truncated=(it["unint_finish"] == "length"),
        )
        r_ver = verify_response(
            it["prob"]["answer"],
            tokenizer.decode(res_full_ids, skip_special_tokens=True),
            truncated=(str(rcomp.finish_reason) == "length"),
        )
        combined_prefix = it["prompt_ids"] + it["unint_ids"][:split_at]
        a1_per_prompt.append(
            {
                "problem_index": int(it["prob"]["sample_index"]),
                "canon_id": it["prob"]["canon_id"],
                "split_at": int(split_at),
                "crossed_2048_boundary": len(it["unint_ids"]) > int(cfg.greedy_check_split),
                "unint_len": len(it["unint_ids"]),
                "resumed_len": len(res_full_ids),
                "unint_finish_reason": it["unint_finish"],
                "resumed_finish_reason": str(rcomp.finish_reason),
                "bos_count_in_prefix": combined_prefix.count(bos_id) if bos_id is not None else None,
                "second_half_exact_match_rate": round(pos_matches / denom, 5),
                "prefix_contiguous_match_tokens": int(prefix_match_len),
                "first_divergence_offset_after_split": first_div,
                "matched_prefix_lp_mae": round(float(np.mean(lp_diffs_prefix)), 6) if lp_diffs_prefix else None,
                "matched_prefix_lp_max": round(float(np.max(lp_diffs_prefix)), 6) if lp_diffs_prefix else None,
                "unint_extracted": u_ver["extracted_answer"],
                "resumed_extracted": r_ver["extracted_answer"],
                "unint_correct": u_ver["correct"],
                "resumed_correct": r_ver["correct"],
                "final_answer_agree": u_ver["extracted_answer"] == r_ver["extracted_answer"],
                "final_correct_agree": u_ver["correct"] == r_ver["correct"],
            }
        )

    check_a1 = {
        "n_prompts": len(a1_per_prompt),
        "split_position": int(cfg.greedy_check_split),
        "total_budget": int(cfg.greedy_check_total),
        "all_bos_count_eq_1": all(x["bos_count_in_prefix"] == 1 for x in a1_per_prompt),
        "n_crossed_2048_boundary": sum(1 for x in a1_per_prompt if x["crossed_2048_boundary"]),
        "aggregate_second_half_match_rate": round(
            total_second_half_exact_matches / max(1, total_second_half_tokens), 5
        ),
        "aggregate_contiguous_prefix_match_tokens": int(total_prefix_matches),
        "matched_tokens_lp_mae": round(float(np.mean(all_matched_lp_diffs)), 6) if all_matched_lp_diffs else None,
        "matched_tokens_lp_max": round(float(np.max(all_matched_lp_diffs)), 6) if all_matched_lp_diffs else None,
        "final_correct_agreement_rate": round(
            sum(1 for x in a1_per_prompt if x["final_correct_agree"]) / max(1, len(a1_per_prompt)), 4
        ),
        "wall_clock_s": round(a1_wall_s, 2),
        "per_prompt": a1_per_prompt,
    }
    profile_entries["check_a1_greedy"] = {"wall_clock_s": round(a1_wall_s, 2), "gpu": a1_gpu}
    print(
        f"[E0-B] Check A1 done in {a1_wall_s:.1f}s: match_rate={check_a1['aggregate_second_half_match_rate']}, "
        f"lp_mae={check_a1['matched_tokens_lp_mae']}, lp_max={check_a1['matched_tokens_lp_max']}, "
        f"bos_ok={check_a1['all_bos_count_eq_1']}",
        flush=True,
    )

    # ---- Check A2: Primary Stochastic Distributional Equivalence (T=1.0, n=32) ----
    # 1. Extend the matched r00..r03 split-resumed trajectories on the 8 selected problems first
    #    (cached straight into E0-B state_by_id & token_data/ so Part B skips them!).
    a2_req_ids = []
    for p_idx in cfg.stochastic_check_problem_indices:
        cid = manifest[p_idx]["canon_id"]
        for r_idx in range(cfg.stochastic_check_rollouts):
            a2_req_ids.append(f"{cid}__T{cfg.stochastic_check_temperature:.2f}__r{r_idx:02d}")

    p_b1_a2 = extend_requests_to_budget(
        llm=llm,
        cfg=cfg,
        target_req_ids=a2_req_ids,
        target_budget=12288,
        state_by_id=state_by_id,
        e0a_dir=e0a_dir,
        run_dir=run_dir,
        tokenizer=tokenizer,
        stop_ids=stop_ids,
        end_think_tok_id=end_think_tok_id,
        max_model_len=cfg.max_model_len_16k,
        stage_label="check_a2_split_8k_to_12k",
    )
    p_b2_a2 = extend_requests_to_budget(
        llm=llm,
        cfg=cfg,
        target_req_ids=a2_req_ids,
        target_budget=16384,
        state_by_id=state_by_id,
        e0a_dir=e0a_dir,
        run_dir=run_dir,
        tokenizer=tokenizer,
        stop_ids=stop_ids,
        end_think_tok_id=end_think_tok_id,
        max_model_len=cfg.max_model_len_16k,
        stage_label="check_a2_split_12k_to_16k",
    )
    profile_entries["check_a2_split_8k_to_12k"] = p_b1_a2
    profile_entries["check_a2_split_12k_to_16k"] = p_b2_a2

    # 2. Generate (or reload cached) 32 fresh uninterrupted 0 -> 16,384 rollouts at T=1.0
    cached_unint = load_completed_trajectories(unint_path)
    pending_unint = []
    for p_idx in cfg.stochastic_check_problem_indices:
        prob, p_ids = _get_prompt_ids(p_idx)
        for r_idx in range(cfg.stochastic_check_rollouts):
            u_req_id = f"unint__{prob['canon_id']}__T{cfg.stochastic_check_temperature:.2f}__r{r_idx:02d}"
            if u_req_id in cached_unint:
                continue
            pending_unint.append(
                {
                    "request_id": u_req_id,
                    "problem": prob,
                    "problem_index": p_idx,
                    "rollout_index": r_idx,
                    "prompt_ids": p_ids,
                    "seed": int(cfg.seed + 9_000_000 + p_idx * 100 + r_idx),
                }
            )

    if pending_unint:
        print(
            f"[E0-B] Check A2: generating {len(pending_unint)} fresh uninterrupted T=1.0 trajectories (0->16384)...",
            flush=True,
        )
        u_sampler = GPUSampler(interval_s=1.0)
        u_sampler.start()
        t0 = time.perf_counter()
        u_prompts = [TokensPrompt(prompt_token_ids=list(it["prompt_ids"])) for it in pending_unint]
        u_params = [
            SamplingParams(
                temperature=float(cfg.stochastic_check_temperature),
                top_p=float(cfg.top_p),
                top_k=int(cfg.top_k),
                min_p=float(cfg.min_p),
                repetition_penalty=float(cfg.repetition_penalty),
                frequency_penalty=float(cfg.frequency_penalty),
                presence_penalty=float(cfg.presence_penalty),
                max_tokens=int(cfg.stochastic_check_budget),
                min_tokens=0,
                seed=int(it["seed"]),
                ignore_eos=False,
                stop_token_ids=stop_ids,
                logprobs=1,
                detokenize=False,
            )
            for it in pending_unint
        ]
        u_outs = llm.generate(u_prompts, u_params, use_tqdm=True)
        u_wall_s = time.perf_counter() - t0
        u_gpu = u_sampler.stop()

        u_gen_toks = 0
        for it, out in zip(pending_unint, u_outs, strict=True):
            (comp,) = out.outputs
            resp_ids = list(comp.token_ids)
            lps = _extract_sampled_logprobs(comp, resp_ids)
            u_gen_toks += len(resp_ids)
            raw_text = tokenizer.decode(resp_ids, skip_special_tokens=False)
            clean_text = tokenizer.decode(resp_ids, skip_special_tokens=True)
            finish_reason = str(comp.finish_reason)
            truncated = finish_reason == "length"
            ended_with_eos = (len(resp_ids) > 0 and resp_ids[-1] in stop_ids) or (finish_reason == "stop")
            ver = verify_response(
                gold=it["problem"]["answer"],
                response_text=clean_text,
                truncated=truncated,
                reward_correct=cfg.reward_correct,
                reward_incorrect=cfg.reward_incorrect,
                timeout_seconds=cfg.verifier_timeout_seconds,
            )
            has_end_think, think_toks, answer_toks = compute_think_answer_counts(
                resp_ids, raw_text, tokenizer, end_think_tok_id
            )
            rep4 = compute_repetition_rate(resp_ids, n=4)
            tail_lps = lps[cfg.base_budget :] if len(lps) > cfg.base_budget else []
            cached_unint[it["request_id"]] = {
                "request_id": it["request_id"],
                "canon_id": it["problem"]["canon_id"],
                "problem_index": int(it["problem_index"]),
                "temperature": float(cfg.stochastic_check_temperature),
                "rollout_index": int(it["rollout_index"]),
                "response_tokens": len(resp_ids),
                "think_tokens": think_toks,
                "answer_tokens": answer_toks,
                "has_end_think": has_end_think,
                "ended_with_eos": ended_with_eos,
                "finish_reason": finish_reason,
                "truncated": truncated,
                "gold_answer": it["problem"]["answer"],
                "correct": ver["correct"],
                "extracted_answer": ver["extracted_answer"],
                "parser_status": ver["parser_status"],
                "rep4": round(float(rep4), 6) if rep4 is not None else 0.0,
                "mean_token_surprisal_nats": round(-float(sum(lps) / max(len(lps), 1)), 6),
                "tail_gt_8192_surprisal_nats": round(-float(sum(tail_lps) / len(tail_lps)), 6) if tail_lps else None,
            }

        _write_trajectories_atomic(
            unint_path,
            sorted(cached_unint.values(), key=lambda x: (x["problem_index"], x["rollout_index"])),
        )
        profile_entries["check_a2_uninterrupted_0_to_16k"] = {
            "n_generated": len(pending_unint),
            "generated_tokens_total": int(u_gen_toks),
            "wall_clock_s": round(u_wall_s, 2),
            "aggregate_gen_tok_s": round(u_gen_toks / max(u_wall_s, 1e-6), 1),
            "gpu": u_gpu,
        }
        print(
            f"[E0-B] Check A2 uninterrupted done: {u_gen_toks:,} tok in {u_wall_s:.1f}s "
            f"({u_gen_toks / max(u_wall_s, 1e-6):.0f} tok/s), peak_vram={u_gpu.get('peak_vram_mb')} MB",
            flush=True,
        )

    # Assemble exact paired n=32 arrays (uninterrupted vs split-resumed at 16,384)
    unint_recs = []
    split_recs = []
    for p_idx in cfg.stochastic_check_problem_indices:
        cid = manifest[p_idx]["canon_id"]
        for r_idx in range(cfg.stochastic_check_rollouts):
            u_id = f"unint__{cid}__T{cfg.stochastic_check_temperature:.2f}__r{r_idx:02d}"
            s_id = f"{cid}__T{cfg.stochastic_check_temperature:.2f}__r{r_idx:02d}"
            unint_recs.append(cached_unint[u_id])
            s_rec = state_by_id[s_id]
            # Compute tail >8192 surprisal for split-resumed as well
            _, r_ids, lps = _load_tokens_for_record(s_rec, e0a_dir=e0a_dir, run_dir=run_dir)
            tail_lps = lps[cfg.base_budget :] if len(lps) > cfg.base_budget else []
            s_copy = dict(s_rec)
            s_copy["tail_gt_8192_surprisal_nats"] = (
                round(-float(sum(tail_lps) / len(tail_lps)), 6) if tail_lps else None
            )
            split_recs.append(s_copy)

    def _arm_stats(recs: list[dict]) -> dict:
        lens = sorted(int(r["response_tokens"]) for r in recs)
        by_p = defaultdict(list)
        for r in recs:
            by_p[int(r["problem_index"])].append(r)
        p1_by_p = [sum(x["correct"] for x in by_p[p]) / len(by_p[p]) for p in cfg.stochastic_check_problem_indices]
        p4_by_p = [
            pass_at_k_unbiased(len(by_p[p]), sum(x["correct"] for x in by_p[p]), min(4, len(by_p[p])))
            for p in cfg.stochastic_check_problem_indices
        ]
        gt8k = [r for r in recs if int(r["response_tokens"]) > cfg.base_budget]
        gt8k_lens = sorted(int(r["response_tokens"]) for r in gt8k)
        tail_surps = [r["tail_gt_8192_surprisal_nats"] for r in gt8k if r.get("tail_gt_8192_surprisal_nats") is not None]
        return {
            "n_trajectories": len(recs),
            "pass_at_1": round(statistics.mean(p1_by_p), 4),
            "pass_at_4": round(statistics.mean(p4_by_p), 4),
            "n_correct": sum(1 for r in recs if r["correct"]),
            "completion_rate": round(sum(1 for r in recs if not r["truncated"]) / len(recs), 4),
            "truncation_rate": round(sum(1 for r in recs if r["truncated"]) / len(recs), 4),
            "end_think_rate": round(sum(1 for r in recs if r["has_end_think"]) / len(recs), 4),
            "length_mean": round(statistics.mean(lens), 1),
            "length_median": round(_percentile(lens, 0.50), 1),
            "length_p90": round(_percentile(lens, 0.90), 1),
            "mean_surprisal_nats": round(statistics.mean(float(r["mean_token_surprisal_nats"]) for r in recs), 5),
            "gt_8192": {
                "n_trajectories": len(gt8k),
                "frac_of_arm": round(len(gt8k) / len(recs), 4),
                "n_completed": sum(1 for r in gt8k if not r["truncated"]),
                "completion_rate": round(sum(1 for r in gt8k if not r["truncated"]) / max(1, len(gt8k)), 4),
                "n_correct": sum(1 for r in gt8k if r["correct"]),
                "accuracy": round(sum(1 for r in gt8k if r["correct"]) / max(1, len(gt8k)), 4),
                "length_mean": round(statistics.mean(gt8k_lens), 1) if gt8k_lens else 0.0,
                "length_median": round(_percentile(gt8k_lens, 0.50), 1) if gt8k_lens else 0.0,
                "tail_mean_surprisal_nats": round(statistics.mean(tail_surps), 5) if tail_surps else None,
            },
            "per_problem_acc": {str(p): round(v, 4) for p, v in zip(cfg.stochastic_check_problem_indices, p1_by_p, strict=True)},
        }

    u_arm = _arm_stats(unint_recs)
    s_arm = _arm_stats(split_recs)

    paired_acc_diffs = [
        s_arm["per_problem_acc"][str(p)] - u_arm["per_problem_acc"][str(p)]
        for p in cfg.stochastic_check_problem_indices
    ]
    ci_lo, ci_hi = paired_bootstrap_ci(paired_acc_diffs, n_resamples=5000, alpha=0.05, seed=42)

    u_gt = [r for r in unint_recs if int(r["response_tokens"]) > cfg.base_budget]
    s_gt = [r for r in split_recs if int(r["response_tokens"]) > cfg.base_budget]

    check_a2 = {
        "n_problems": len(cfg.stochastic_check_problem_indices),
        "problem_indices": list(cfg.stochastic_check_problem_indices),
        "rollouts_per_problem": int(cfg.stochastic_check_rollouts),
        "n_trajectories_per_arm": len(unint_recs),
        "temperature": float(cfg.stochastic_check_temperature),
        "budget": int(cfg.stochastic_check_budget),
        "uninterrupted_0_to_16k": u_arm,
        "split_resumed_8k_to_16k": s_arm,
        "statistical_tests": {
            "overall_accuracy_diff_split_minus_unint": round(s_arm["pass_at_1"] - u_arm["pass_at_1"], 4),
            "paired_problem_acc_diff_bootstrap_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
            "overall_accuracy_fisher_p": round(
                fisher_exact_two_sided(
                    s_arm["n_correct"],
                    len(split_recs) - s_arm["n_correct"],
                    u_arm["n_correct"],
                    len(unint_recs) - u_arm["n_correct"],
                ),
                5,
            ),
            "overall_truncation_fisher_p": round(
                fisher_exact_two_sided(
                    sum(1 for r in split_recs if r["truncated"]),
                    sum(1 for r in split_recs if not r["truncated"]),
                    sum(1 for r in unint_recs if r["truncated"]),
                    sum(1 for r in unint_recs if not r["truncated"]),
                ),
                5,
            ),
            "overall_end_think_fisher_p": round(
                fisher_exact_two_sided(
                    sum(1 for r in split_recs if r["has_end_think"]),
                    sum(1 for r in split_recs if not r["has_end_think"]),
                    sum(1 for r in unint_recs if r["has_end_think"]),
                    sum(1 for r in unint_recs if not r["has_end_think"]),
                ),
                5,
            ),
            "overall_length_ks_2samp": ks_2samp_test(
                [r["response_tokens"] for r in split_recs],
                [r["response_tokens"] for r in unint_recs],
            ),
            "overall_length_mann_whitney_u": mann_whitney_u_test(
                [r["response_tokens"] for r in split_recs],
                [r["response_tokens"] for r in unint_recs],
            ),
            "cond_gt_8192_completion_fisher_p": round(
                fisher_exact_two_sided(
                    s_arm["gt_8192"]["n_completed"],
                    len(s_gt) - s_arm["gt_8192"]["n_completed"],
                    u_arm["gt_8192"]["n_completed"],
                    len(u_gt) - u_arm["gt_8192"]["n_completed"],
                ),
                5,
            ),
            "cond_gt_8192_accuracy_fisher_p": round(
                fisher_exact_two_sided(
                    s_arm["gt_8192"]["n_correct"],
                    len(s_gt) - s_arm["gt_8192"]["n_correct"],
                    u_arm["gt_8192"]["n_correct"],
                    len(u_gt) - u_arm["gt_8192"]["n_correct"],
                ),
                5,
            ),
            "cond_gt_8192_length_mann_whitney_u": mann_whitney_u_test(
                [r["response_tokens"] for r in s_gt],
                [r["response_tokens"] for r in u_gt],
            ),
        },
    }

    result = {
        "check_a1_greedy_sanity": check_a1,
        "check_a2_stochastic_distributional": check_a2,
    }
    equiv_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result, profile_entries


# ---------------------------------------------------------------------------
# Part C: Budget curves, attribution, qualitative excerpts, and report.md
# ---------------------------------------------------------------------------

def build_budget_curves_and_artifacts(
    cfg: E0BConfig,
    manifest: list[dict],
    e0a_by_id: dict[str, dict],
    state_by_id: dict[str, dict],
    e0a_dir: Path,
    run_dir: Path,
    tokenizer,
    stop_ids: list[int],
    end_think_tok_id: int | None,
    achieved_budgets: list[int],
    equivalence_result: dict,
    plateau_decision: dict,
    gpu_profile: dict,
    git_rev: str,
    model_rev: str,
) -> dict:
    """Compute full budget curves, parquet export, attribution, and report.md."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    all_budgets = sorted(set(cfg.prefix_eval_budgets + achieved_budgets))
    print(f"[E0-B] Computing exact budget curves across B={all_budgets} for T={cfg.target_temperatures}...", flush=True)

    curves_by_temp: dict[str, list[dict]] = {}
    flat_rows: list[dict] = []

    for temp in cfg.target_temperatures:
        t_key = f"{temp:.2f}"
        t_recs = [
            state_by_id[f"{prob['canon_id']}__T{temp:.2f}__r{r_idx:02d}"]
            for prob in manifest
            for r_idx in range(cfg.rollouts_per_problem)
        ]
        # Preload token arrays once per trajectory
        loaded_tokens = {}
        for rec in t_recs:
            _, r_ids, lps = _load_tokens_for_record(rec, e0a_dir=e0a_dir, run_dir=run_dir)
            loaded_tokens[rec["request_id"]] = (r_ids, lps)

        raw_rows = []
        for b in all_budgets:
            sliced = [
                slice_trajectory_at_budget(
                    record=rec,
                    resp_ids=loaded_tokens[rec["request_id"]][0],
                    sampled_logprobs=loaded_tokens[rec["request_id"]][1],
                    budget=b,
                    tokenizer=tokenizer,
                    stop_ids=stop_ids,
                    end_think_tok_id=end_think_tok_id,
                    reward_correct=cfg.reward_correct,
                    reward_incorrect=cfg.reward_incorrect,
                    verifier_timeout_seconds=cfg.verifier_timeout_seconds,
                )
                for rec in t_recs
            ]
            raw_rows.append(
                summarize_budget_slice(
                    sliced,
                    temperature=temp,
                    budget=b,
                    n_problems=len(manifest),
                    rollouts_per_problem=cfg.rollouts_per_problem,
                    k_pkpo=cfg.k_pkpo,
                )
            )
        enriched = compute_marginal_budget_metrics(raw_rows)
        curves_by_temp[t_key] = enriched
        for row in enriched:
            flat_rows.append({"extended_beyond_8192": True, **row})

    # Reference prefix-only curves (4096, 6144, 8192) for E0-A's non-extended temperatures (0.40, 0.80)
    e0a_ref_curves: dict[str, list[dict]] = {}
    for temp in cfg.reference_e0a_temperatures:
        t_key = f"{temp:.2f}"
        t_recs = [
            e0a_by_id[f"{prob['canon_id']}__T{temp:.2f}__r{r_idx:02d}"]
            for prob in manifest
            for r_idx in range(cfg.rollouts_per_problem)
        ]
        loaded_tokens = {}
        for rec in t_recs:
            _, r_ids, lps = _load_tokens_for_record(rec, e0a_dir=e0a_dir, run_dir=run_dir)
            loaded_tokens[rec["request_id"]] = (r_ids, lps)
        raw_rows = []
        for b in cfg.prefix_eval_budgets:
            sliced = [
                slice_trajectory_at_budget(
                    record=rec,
                    resp_ids=loaded_tokens[rec["request_id"]][0],
                    sampled_logprobs=loaded_tokens[rec["request_id"]][1],
                    budget=b,
                    tokenizer=tokenizer,
                    stop_ids=stop_ids,
                    end_think_tok_id=end_think_tok_id,
                    reward_correct=cfg.reward_correct,
                    reward_incorrect=cfg.reward_incorrect,
                    verifier_timeout_seconds=cfg.verifier_timeout_seconds,
                )
                for rec in t_recs
            ]
            raw_rows.append(
                summarize_budget_slice(
                    sliced,
                    temperature=temp,
                    budget=b,
                    n_problems=len(manifest),
                    rollouts_per_problem=cfg.rollouts_per_problem,
                    k_pkpo=cfg.k_pkpo,
                )
            )
        e0a_ref_curves[t_key] = compute_marginal_budget_metrics(raw_rows)

    budget_curves_obj = {
        "target_temperatures": [float(t) for t in cfg.target_temperatures],
        "evaluated_budgets": all_budgets,
        "by_temperature": curves_by_temp,
        "e0a_reference_prefix_curves": e0a_ref_curves,
    }
    (run_dir / "budget_curves.json").write_text(json.dumps(budget_curves_obj, indent=2, ensure_ascii=False) + "\n")
    pq.write_table(pa.Table.from_pylist(flat_rows), run_dir / "budget_curves.parquet")

    # ---- Truncation Attribution of all 8,192-truncated trajectories in T in {0.60, 1.00} ----
    trunc_8192_recs = []
    prefix_text_map: dict[str, str] = {}
    for temp in cfg.target_temperatures:
        for prob in manifest:
            for r_idx in range(cfg.rollouts_per_problem):
                req_id = f"{prob['canon_id']}__T{temp:.2f}__r{r_idx:02d}"
                e0a_rec = e0a_by_id[req_id]
                if not e0a_rec["truncated"]:
                    continue
                final_rec = state_by_id[req_id]
                # Ensure rep4 is computed on final token sequence
                if "rep4" not in final_rec or final_rec["rep4"] is None:
                    _, r_ids, _ = _load_tokens_for_record(final_rec, e0a_dir=e0a_dir, run_dir=run_dir)
                    rep4 = compute_repetition_rate(r_ids, n=4)
                    final_rec["rep4"] = round(float(rep4), 6) if rep4 is not None else 0.0
                trunc_8192_recs.append(final_rec)
                # Use exact clean <=8192 prefix text decoded from E0-A token IDs
                _, e0a_r_ids, _ = _load_tokens_for_record(e0a_rec, e0a_dir=e0a_dir, run_dir=e0a_dir)
                prefix_text_map[req_id] = tokenizer.decode(e0a_r_ids[: cfg.base_budget], skip_special_tokens=True)

    attribution = classify_truncation_attribution(
        trunc_8192_recs,
        prefix_text_by_req_id=prefix_text_map,
        tokenizer=tokenizer,
    )

    # Extract qualitative excerpts around the 8,192 boundary & ending for at least 2 representatives/bucket
    qualitative_samples: dict[str, list[dict]] = {}
    for bucket in ATTRIBUTION_BUCKETS:
        items_b = [it for it in attribution["items"] if it["bucket"] == bucket]
        # Prefer showing both T=1.00 and T=0.60 when available
        picked = []
        for want_t in (1.0, 0.6):
            cand = next((x for x in items_b if abs(x["temperature"] - want_t) < 1e-6 and x not in picked), None)
            if cand is not None:
                picked.append(cand)
        for x in items_b:
            if len(picked) >= 2:
                break
            if x not in picked:
                picked.append(x)

        excerpts = []
        for it in picked:
            rec = state_by_id[it["request_id"]]
            _, r_ids, _ = _load_tokens_for_record(rec, e0a_dir=e0a_dir, run_dir=run_dir)
            around_8k = tokenizer.decode(
                r_ids[max(0, cfg.base_budget - 160) : min(len(r_ids), cfg.base_budget + 160)],
                skip_special_tokens=False,
            )
            ending = tokenizer.decode(r_ids[max(0, len(r_ids) - 180) :], skip_special_tokens=False)
            excerpts.append(
                {
                    "request_id": it["request_id"],
                    "temperature": it["temperature"],
                    "problem_index": it["problem_index"],
                    "gold_answer": it["gold_answer"],
                    "final_extracted_answer": it["final_extracted_answer"],
                    "final_response_tokens": it["final_response_tokens"],
                    "final_rep4": it["final_rep4"],
                    "pre_8192_detection": it["pre_8192_detection"],
                    "boundary_8192_excerpt": around_8k,
                    "ending_excerpt": ending,
                }
            )
        qualitative_samples[bucket] = excerpts

    attribution["qualitative_representatives"] = qualitative_samples
    (run_dir / "truncation_attribution.json").write_text(
        json.dumps(attribution, indent=2, ensure_ascii=False) + "\n"
    )

    summary = {
        "experiment_id": cfg.experiment_id,
        "run_id": cfg.run_id,
        "git_revision": git_rev.strip(),
        "model_checkpoint": cfg.model_checkpoint,
        "model_revision": model_rev,
        "e0a_source_dir": str(e0a_dir),
        "target_temperatures": [float(t) for t in cfg.target_temperatures],
        "evaluated_budgets": all_budgets,
        "max_budget_reached": max(all_budgets),
        "plateau_decision": plateau_decision,
        "equivalence_validation": equivalence_result,
        "budget_curves": curves_by_temp,
        "e0a_reference_prefix_curves": e0a_ref_curves,
        "truncation_attribution_summary": {
            "total_8192_truncated": attribution["total_8192_truncated"],
            "overall_counts": attribution["overall_counts"],
            "overall_fracs": attribution["overall_fracs"],
            "by_temperature": attribution["by_temperature"],
        },
        "gpu_profile": gpu_profile,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (run_dir / "report.md").write_text(_render_e0b_report(cfg, summary, attribution))
    return summary


def _render_e0b_report(cfg: E0BConfig, summary: dict, attribution: dict) -> str:
    eq = summary["equivalence_validation"]
    a1 = eq.get("check_a1_greedy_sanity", {})
    a2 = eq.get("check_a2_stochastic_distributional", {})
    plat = summary["plateau_decision"]

    lines = [
        f"# E0-B Response Budget Qualification Report (`{summary['run_id']}`)",
        "",
        f"- **Model:** `{summary['model_checkpoint']}` @ `{summary['model_revision']}` (`{cfg.dtype}`)",
        f"- **Source E0-A Run (read-only):** `{summary['e0a_source_dir']}`",
        f"- **Bounded Target Temperatures:** `{summary['target_temperatures']}` (`234` truncated E0-A trajectories: `119` at `T=0.60`, `115` at `T=1.00`)",
        f"- **Evaluated Budgets:** `{summary['evaluated_budgets']}` (max budget reached: `{summary['max_budget_reached']}`)",
        f"- **16K -> 20K Stopping Criterion:** `should_extend_to_20480={plat.get('should_extend_to_20480')}` (`{plat.get('by_temperature')}`)",
        "",
        "## Part A: Resumed-vs-Uninterrupted Generation Equivalence Validation",
        "",
        "### Check A1 — Deterministic Greedy Sanity Check (`T = 0.0`, `0 -> 4096` vs `0 -> 2048 + 2048`)",
        f"- **Prompts:** `{a1.get('n_prompts')}` (`{cfg.greedy_check_problem_indices}`), crossed `2048` boundary: `{a1.get('n_crossed_2048_boundary')}/{a1.get('n_prompts')}`, single-BOS invariant: `{a1.get('all_bos_count_eq_1')}`",
        f"- **Second-half exact token match rate:** `{a1.get('aggregate_second_half_match_rate')}` | **Matched-prefix logprob MAE / Max:** `{a1.get('matched_tokens_lp_mae')}` / `{a1.get('matched_tokens_lp_max')}` nats",
        f"- **Final correctness agreement:** `{a1.get('final_correct_agreement_rate')}` | **Wall clock:** `{a1.get('wall_clock_s')} s`",
        "",
    ]

    if a1.get("per_prompt"):
        lines.extend(
            [
                "| Problem | Split | Unint Len | Resumed Len | Exact Match Rate | First Div Offset | Matched LP MAE | Unint / Resumed Finish | Ans Agree |",
                "|---:|---:|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for p in a1["per_prompt"]:
            lines.append(
                f"| P{p['problem_index']:02d} | {p['split_at']} | {p['unint_len']} | {p['resumed_len']} | "
                f"{p['second_half_exact_match_rate']:.4f} | {p['first_divergence_offset_after_split']} | "
                f"{p['matched_prefix_lp_mae']} | `{p['unint_finish_reason']}` / `{p['resumed_finish_reason']}` | {p['final_answer_agree']} |"
            )
        lines.append("")

    if a2:
        u = a2["uninterrupted_0_to_16k"]
        s = a2["split_resumed_8k_to_16k"]
        st = a2["statistical_tests"]
        lines.extend(
            [
                f"### Check A2 — Stochastic Distributional Equivalence (`T = {a2['temperature']:.2f}`, `n = {a2['n_trajectories_per_arm']}` per arm across 8 high-truncation problems × 4 rollouts)",
                "",
                "| Metric | Uninterrupted (`0->16K`) | Split-Resumed (`8K->16K`) | Test / p-value |",
                "|---|---:|---:|---|",
                f"| Pass@1 (Accuracy) | {u['pass_at_1']*100:.2f}% ({u['n_correct']}/{u['n_trajectories']}) | {s['pass_at_1']*100:.2f}% ({s['n_correct']}/{s['n_trajectories']}) | Fisher p={st['overall_accuracy_fisher_p']:.4f}; paired diff={st['overall_accuracy_diff_split_minus_unint']:+.4f} (95% CI `{st['paired_problem_acc_diff_bootstrap_ci95']}`) |",
                f"| Pass@4 (8 problems) | {u['pass_at_4']*100:.2f}% | {s['pass_at_4']*100:.2f}% | — |",
                f"| Completion / Truncation Rate | {u['completion_rate']*100:.1f}% / {u['truncation_rate']*100:.1f}% | {s['completion_rate']*100:.1f}% / {s['truncation_rate']*100:.1f}% | Fisher p={st['overall_truncation_fisher_p']:.4f} |",
                f"| `</think>` Rate | {u['end_think_rate']*100:.1f}% | {s['end_think_rate']*100:.1f}% | Fisher p={st['overall_end_think_fisher_p']:.4f} |",
                f"| Length Mean / Median / P90 | {u['length_mean']:.0f} / {u['length_median']:.0f} / {u['length_p90']:.0f} | {s['length_mean']:.0f} / {s['length_median']:.0f} / {s['length_p90']:.0f} | KS D={st['overall_length_ks_2samp']['statistic']:.3f} (p_perm={st['overall_length_ks_2samp']['p_permutation']:.4f}); MWU p_perm={st['overall_length_mann_whitney_u']['p_permutation']:.4f} |",
                f"| Mean Token Surprisal (nats) | {u['mean_surprisal_nats']:.4f} | {s['mean_surprisal_nats']:.4f} | Tail `>8K`: {u['gt_8192']['tail_mean_surprisal_nats']} vs {s['gt_8192']['tail_mean_surprisal_nats']} |",
                f"| **Cond. `L > 8,192`:** Count | {u['gt_8192']['n_trajectories']}/{u['n_trajectories']} | {s['gt_8192']['n_trajectories']}/{s['n_trajectories']} | — |",
                f"| **Cond. `L > 8,192`:** Completion Rate | {u['gt_8192']['completion_rate']*100:.1f}% ({u['gt_8192']['n_completed']}/{u['gt_8192']['n_trajectories']}) | {s['gt_8192']['completion_rate']*100:.1f}% ({s['gt_8192']['n_completed']}/{s['gt_8192']['n_trajectories']}) | Fisher p={st['cond_gt_8192_completion_fisher_p']:.4f} |",
                f"| **Cond. `L > 8,192`:** Accuracy | {u['gt_8192']['accuracy']*100:.1f}% ({u['gt_8192']['n_correct']}/{u['gt_8192']['n_trajectories']}) | {s['gt_8192']['accuracy']*100:.1f}% ({s['gt_8192']['n_correct']}/{s['gt_8192']['n_trajectories']}) | Fisher p={st['cond_gt_8192_accuracy_fisher_p']:.4f} |",
                f"| **Cond. `L > 8,192`:** Length Mean / Median | {u['gt_8192']['length_mean']:.0f} / {u['gt_8192']['length_median']:.0f} | {s['gt_8192']['length_mean']:.0f} / {s['gt_8192']['length_median']:.0f} | MWU p_perm={st['cond_gt_8192_length_mann_whitney_u']['p_permutation']:.4f} |",
                "",
            ]
        )

    lines.extend(["## Part B & C: Response Budget Curves & Marginal Token Efficiency", ""])
    for tk, rows in sorted(summary["budget_curves"].items()):
        lines.extend(
            [
                f"### Temperature `T = {tk}` (`32` problems × `8` rollouts = `256` trajectories)",
                "",
                "| Budget | Pass@1 | Pass@4 | Pass@8 | Comp Acc | Trunc | `</think>` | RLOO Inf | Cand PKPO Inf | ZSum PKPO Inf | Len Mean / Med / P90 | Rep4 Mean / Trunc>0.6 | Total Tok | +Delta Tok | +Solved | Marg Corr/+1M Tok |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in rows:
            dt = f"+{r['delta_tokens_from_prev']:,}" if r["delta_tokens_from_prev"] is not None else "—"
            dc = f"+{r['delta_correct_from_prev']}" if r["delta_correct_from_prev"] is not None else "—"
            mc = f"{r['marginal_correct_per_1m_tokens']:.1f}" if r["marginal_correct_per_1m_tokens"] is not None else "—"
            lines.append(
                f"| {r['budget']:,} | {r['pass_at_1']*100:.2f}% | {(r['pass_at_4'] or 0)*100:.2f}% | {r['pass_at_8']*100:.2f}% | "
                f"{r['completed_accuracy']*100:.1f}% | {r['truncation_rate']*100:.1f}% | {r['end_think_rate']*100:.1f}% | "
                f"{r['rloo_informative_frac']*100:.1f}% | {r['candidate_pkpo_informative_frac']*100:.1f}% | {r['zerosum_pkpo_informative_frac']*100:.1f}% | "
                f"{r['length_mean']:.0f} / {r['length_median']:.0f} / {r['length_p90']:.0f} | "
                f"{r['mean_rep4']:.3f} / {r['trunc_rep4_gt_060_rate']*100:.1f}% | "
                f"{r['total_tokens']:,} | {dt} | {dc} | {mc} |"
            )
        lines.append("")

    # Attribution table
    lines.extend(
        [
            f"## Truncation Attribution of All `{attribution['total_8192_truncated']}` `8,192`-Truncated Trajectories (at `B = {summary['max_budget_reached']:,}`)",
            "",
            "| Attribution Bucket | Total Count | Total % | `T = 0.60` | `T = 1.00` |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    by_t = attribution["by_temperature"]
    for b in ATTRIBUTION_BUCKETS:
        tot_c = attribution["overall_counts"][b]
        tot_f = attribution["overall_fracs"][b] * 100.0
        c06 = by_t.get("0.60", {}).get("counts", {}).get(b, 0)
        f06 = by_t.get("0.60", {}).get("fracs", {}).get(b, 0.0) * 100.0
        c10 = by_t.get("1.00", {}).get("counts", {}).get(b, 0)
        f10 = by_t.get("1.00", {}).get("fracs", {}).get(b, 0.0) * 100.0
        lines.append(f"| `{b}` | {tot_c} | {tot_f:.1f}% | {c06} ({f06:.1f}%) | {c10} ({f10:.1f}%) |")
    lines.append("")

    # Qualitative excerpts
    lines.extend(["## Qualitative Trajectory Inspection (Around Token `8,192` & Final Ending)", ""])
    qrep = attribution.get("qualitative_representatives", {})
    for b in ATTRIBUTION_BUCKETS:
        items = qrep.get(b, [])
        lines.append(f"### Bucket: `{b}`")
        if not items:
            lines.append("- *(0 trajectories in this bucket)*")
            lines.append("")
            continue
        for ex in items:
            pre = ex["pre_8192_detection"]
            b_snip = ex["boundary_8192_excerpt"].replace("\n", " ").strip()[:320]
            e_snip = ex["ending_excerpt"].replace("\n", " ").strip()[-320:]
            lines.append(
                f"- **`{ex['request_id']}`** (P{ex['problem_index']:02d}, T={ex['temperature']:.2f}, "
                f"gold=`{ex['gold_answer']}`, extracted=`{ex['final_extracted_answer']}`, "
                f"final_len=`{ex['final_response_tokens']}`, rep4=`{ex['final_rep4']:.3f}`, "
                f"pre8k=`{pre.get('method')}` @ tok `{pre.get('approx_token_offset')}`)"
            )
            lines.append(f"  - *Around 8,192:* `{b_snip}`")
            lines.append(f"  - *Ending:* `{e_snip}`")
        lines.append("")

    # Systems & GPU profile
    gp = summary["gpu_profile"]
    lines.extend(
        [
            "## Systems & Compute Profile",
            "",
            f"- **Total Wall Clock:** `{gp.get('total_wall_clock_s')} s` | **Total Generated Tokens:** `{gp.get('total_generated_tokens', 0):,}` | **Peak VRAM:** `{gp.get('peak_vram_mb')} MB`",
            "",
            "| Stage | N | Gen Tokens | Wall Clock (s) | Gen Tok/s | Peak VRAM (MB) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for st_name, st_info in gp.get("stages", {}).items():
        n_val = st_info.get("n_extended", st_info.get("n_generated", "—"))
        toks = st_info.get("added_tokens_total", st_info.get("generated_tokens_total", "—"))
        toks_str = f"{toks:,}" if isinstance(toks, int) else str(toks)
        lines.append(
            f"| `{st_name}` | {n_val} | {toks_str} | {st_info.get('wall_clock_s', '—')} | "
            f"{st_info.get('aggregate_gen_tok_s', '—')} | {st_info.get('gpu', {}).get('peak_vram_mb', '—')} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# End-to-end orchestrator
# ---------------------------------------------------------------------------

def run_e0b(cfg: E0BConfig, repo_dir: Path, part: str = "all") -> dict:
    from transformers import AutoTokenizer

    run_t0 = time.perf_counter()
    e0a_dir = Path(cfg.e0a_source_dir)
    if not e0a_dir.is_absolute():
        e0a_dir = repo_dir / e0a_dir
    out_root = Path(cfg.output_dir)
    if not out_root.is_absolute():
        out_root = repo_dir / out_root
    run_dir = out_root / cfg.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "token_data").mkdir(parents=True, exist_ok=True)

    model_dir = Path(cfg.model_local_dir)
    model_rev = resolve_model_revision(model_dir, cfg.model_checkpoint)
    cfg.model_revision = model_rev
    git_rev = resolve_git_revision(repo_dir)

    dump_yaml(cfg.to_nested_dict(), run_dir / "resolved_config.yaml")
    (run_dir / "environment.json").write_text(json.dumps(collect_environment(), indent=2) + "\n")
    (run_dir / "git_revision.txt").write_text(git_rev)

    manifest, e0a_by_id = _load_e0a_source(e0a_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    stop_ids = resolve_e0a_stop_tokens(cfg.model_local_dir, tokenizer)
    end_think_ids = tokenizer("</think>", add_special_tokens=False).input_ids
    end_think_tok_id = end_think_ids[0] if len(end_think_ids) == 1 else None

    # Initialize state from E0-A read-only, overlaid with any previously persisted E0-B extensions.
    state_by_id: dict[str, dict] = {}
    for req_id, rec in e0a_by_id.items():
        copy_rec = dict(rec)
        copy_rec.setdefault("extended_from_e0a", False)
        copy_rec.setdefault("was_truncated_at_8192", bool(rec["truncated"]))
        copy_rec.setdefault("extension_stages", [])
        state_by_id[req_id] = copy_rec

    ext_path = run_dir / "extended_trajectories.jsonl"
    cached_ext = load_completed_trajectories(ext_path, token_dir=run_dir / "token_data")
    for req_id, rec in cached_ext.items():
        state_by_id[req_id] = rec
    print(f"[E0-B] Loaded {len(e0a_by_id)} E0-A trajectories; {len(cached_ext)} cached E0-B extensions.", flush=True)

    gpu_profile_path = run_dir / "gpu_profile.json"
    gpu_profile = (
        json.loads(gpu_profile_path.read_text())
        if gpu_profile_path.exists()
        else {"stop_token_ids": stop_ids, "logprobs_mode": cfg.logprobs_mode, "stages": {}}
    )

    equiv_path = run_dir / "equivalence_validation.json"
    equivalence_result = json.loads(equiv_path.read_text()) if equiv_path.exists() else {}

    do_a = part in ("all", "a")
    do_b = part in ("all", "b", "bc")
    do_c = part in ("all", "c", "bc")

    # ---- Phase 1 Engine (max_model_len=17408, max_num_seqs=16) for Part A + Stage B1 + Stage B2 ----
    if do_a or do_b:
        llm, init_s = _create_vllm_engine(cfg, cfg.max_model_len_16k, cfg.max_num_seqs_16k)
        gpu_profile["engine_16k_init_s"] = round(init_s, 2)
        try:
            if do_a:
                equivalence_result, a_prof = run_equivalence_validation(
                    llm=llm,
                    cfg=cfg,
                    manifest=manifest,
                    state_by_id=state_by_id,
                    e0a_dir=e0a_dir,
                    run_dir=run_dir,
                    tokenizer=tokenizer,
                    stop_ids=stop_ids,
                    end_think_tok_id=end_think_tok_id,
                )
                gpu_profile["stages"].update(a_prof)
                gpu_profile_path.write_text(json.dumps(gpu_profile, indent=2) + "\n")

            if do_b:
                for stage_budget in cfg.stage_budgets:
                    for temp in cfg.target_temperatures:
                        t_reqs = [
                            f"{prob['canon_id']}__T{temp:.2f}__r{r_idx:02d}"
                            for prob in manifest
                            for r_idx in range(cfg.rollouts_per_problem)
                            if e0a_by_id[f"{prob['canon_id']}__T{temp:.2f}__r{r_idx:02d}"]["truncated"]
                        ]
                        st_label = f"stage_to_{stage_budget}_T{temp:.2f}"
                        st_prof = extend_requests_to_budget(
                            llm=llm,
                            cfg=cfg,
                            target_req_ids=t_reqs,
                            target_budget=int(stage_budget),
                            state_by_id=state_by_id,
                            e0a_dir=e0a_dir,
                            run_dir=run_dir,
                            tokenizer=tokenizer,
                            stop_ids=stop_ids,
                            end_think_tok_id=end_think_tok_id,
                            max_model_len=cfg.max_model_len_16k,
                            stage_label=st_label,
                        )
                        if st_prof["n_extended"] > 0 or st_label not in gpu_profile["stages"]:
                            gpu_profile["stages"][st_label] = st_prof
                            gpu_profile_path.write_text(json.dumps(gpu_profile, indent=2) + "\n")
        finally:
            _shutdown_vllm_engine(llm)

    if not (do_b or do_c):
        return {"part": part, "equivalence_validation": equivalence_result, "gpu_profile": gpu_profile}

    # Evaluate 12K -> 16K plateau decision gate
    achieved_budgets = list(cfg.stage_budgets)
    curves_16k_check: dict[str, list[dict]] = {}
    for temp in cfg.target_temperatures:
        t_key = f"{temp:.2f}"
        t_recs = [
            state_by_id[f"{prob['canon_id']}__T{temp:.2f}__r{r_idx:02d}"]
            for prob in manifest
            for r_idx in range(cfg.rollouts_per_problem)
        ]
        rows_chk = []
        for b in (12288, 16384):
            sliced = []
            for rec in t_recs:
                _, r_ids, lps = _load_tokens_for_record(rec, e0a_dir=e0a_dir, run_dir=run_dir)
                sliced.append(
                    slice_trajectory_at_budget(
                        record=rec,
                        resp_ids=r_ids,
                        sampled_logprobs=lps,
                        budget=b,
                        tokenizer=tokenizer,
                        stop_ids=stop_ids,
                        end_think_tok_id=end_think_tok_id,
                        reward_correct=cfg.reward_correct,
                        reward_incorrect=cfg.reward_incorrect,
                        verifier_timeout_seconds=cfg.verifier_timeout_seconds,
                    )
                )
            rows_chk.append(
                summarize_budget_slice(
                    sliced,
                    temperature=temp,
                    budget=b,
                    n_problems=len(manifest),
                    rollouts_per_problem=cfg.rollouts_per_problem,
                    k_pkpo=cfg.k_pkpo,
                )
            )
        curves_16k_check[t_key] = rows_chk

    plateau_decision = should_extend_beyond_16k(
        curves_16k_check,
        min_pass1_gain_pp=cfg.plateau_min_pass1_gain_pp,
        min_trunc_solve_rate=cfg.plateau_min_trunc_solve_rate,
    )
    print(f"[E0-B] 12K->16K Plateau Check: {json.dumps(plateau_decision)}", flush=True)

    # ---- Optional Conditional Stage B3 (16,384 -> 20,480) ----
    elapsed_so_far = time.perf_counter() - run_t0
    if (
        do_b
        and cfg.conditional_stage_budget is not None
        and plateau_decision["should_extend_to_20480"]
        and elapsed_so_far < cfg.max_wall_clock_seconds
    ):
        print(
            f"[E0-B] Not plateaued at 16K (elapsed {elapsed_so_far:.0f}s < {cfg.max_wall_clock_seconds:.0f}s); "
            f"launching conditional Stage B3 -> {cfg.conditional_stage_budget}...",
            flush=True,
        )
        llm20, init20_s = _create_vllm_engine(cfg, cfg.max_model_len_20k, cfg.max_num_seqs_20k)
        gpu_profile["engine_20k_init_s"] = round(init20_s, 2)
        try:
            for temp in cfg.target_temperatures:
                t_reqs = [
                    f"{prob['canon_id']}__T{temp:.2f}__r{r_idx:02d}"
                    for prob in manifest
                    for r_idx in range(cfg.rollouts_per_problem)
                    if e0a_by_id[f"{prob['canon_id']}__T{temp:.2f}__r{r_idx:02d}"]["truncated"]
                ]
                st_label = f"stage_to_{cfg.conditional_stage_budget}_T{temp:.2f}"
                st_prof = extend_requests_to_budget(
                    llm=llm20,
                    cfg=cfg,
                    target_req_ids=t_reqs,
                    target_budget=int(cfg.conditional_stage_budget),
                    state_by_id=state_by_id,
                    e0a_dir=e0a_dir,
                    run_dir=run_dir,
                    tokenizer=tokenizer,
                    stop_ids=stop_ids,
                    end_think_tok_id=end_think_tok_id,
                    max_model_len=cfg.max_model_len_20k,
                    stage_label=st_label,
                )
                if st_prof["n_extended"] > 0 or st_label not in gpu_profile["stages"]:
                    gpu_profile["stages"][st_label] = st_prof
                    gpu_profile_path.write_text(json.dumps(gpu_profile, indent=2) + "\n")
        finally:
            _shutdown_vllm_engine(llm20)
        achieved_budgets.append(int(cfg.conditional_stage_budget))
    elif any(int(r.get("max_budget_attempted", 0)) >= int(cfg.conditional_stage_budget or 0) for r in state_by_id.values()) and cfg.conditional_stage_budget:
        # Preserve 20480 in Part C re-analysis if already cached on disk
        achieved_budgets.append(int(cfg.conditional_stage_budget))

    # Aggregate GPU profile totals
    stage_vals = list(gpu_profile.get("stages", {}).values())
    gpu_profile["total_wall_clock_s"] = round(
        sum(float(v.get("wall_clock_s", 0.0)) for v in stage_vals)
        + float(gpu_profile.get("engine_16k_init_s", 0.0))
        + float(gpu_profile.get("engine_20k_init_s", 0.0)),
        2,
    )
    gpu_profile["total_generated_tokens"] = int(
        sum(int(v.get("added_tokens_total", v.get("generated_tokens_total", 0))) for v in stage_vals)
    )
    peaks = [
        float(v["gpu"]["peak_vram_mb"])
        for v in stage_vals
        if isinstance(v.get("gpu"), dict) and v["gpu"].get("peak_vram_mb") is not None
    ]
    gpu_profile["peak_vram_mb"] = round(max(peaks), 1) if peaks else None
    gpu_profile_path.write_text(json.dumps(gpu_profile, indent=2) + "\n")

    if do_c:
        return build_budget_curves_and_artifacts(
            cfg=cfg,
            manifest=manifest,
            e0a_by_id=e0a_by_id,
            state_by_id=state_by_id,
            e0a_dir=e0a_dir,
            run_dir=run_dir,
            tokenizer=tokenizer,
            stop_ids=stop_ids,
            end_think_tok_id=end_think_tok_id,
            achieved_budgets=achieved_budgets,
            equivalence_result=equivalence_result,
            plateau_decision=plateau_decision,
            gpu_profile=gpu_profile,
            git_rev=git_rev,
            model_rev=model_rev,
        )
    return {"part": part, "equivalence_validation": equivalence_result, "gpu_profile": gpu_profile}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run E0-B Response Budget Qualification.")
    ap.add_argument("--part", choices=["all", "a", "b", "c", "bc"], default="all")
    ap.add_argument("--run-id", default="e0b_deepseek_budget_v1")
    ap.add_argument("--e0a-source-dir", default="outputs/rlvr/e0a/e0a_deepseek_r1_1p5b_v1")
    ap.add_argument("--output-dir", default="outputs/rlvr/e0b")
    ap.add_argument("--max-num-seqs-16k", type=int, default=16)
    ap.add_argument("--max-num-seqs-20k", type=int, default=12)
    args = ap.parse_args()

    cfg = E0BConfig(
        run_id=args.run_id,
        e0a_source_dir=args.e0a_source_dir,
        output_dir=args.output_dir,
        max_num_seqs_16k=args.max_num_seqs_16k,
        max_num_seqs_20k=args.max_num_seqs_20k,
    )
    repo_dir = Path(__file__).resolve().parent.parent
    run_e0b(cfg, repo_dir=repo_dir, part=args.part)


if __name__ == "__main__":
    main()
