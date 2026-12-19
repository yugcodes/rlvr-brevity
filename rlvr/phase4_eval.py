"""Phase 4 Unified Instrumented Evaluator (Microscope v2, Physics OOD, Fresh Countdown, MATH-500).

Implements the locked Stage 4A Trajectory Persistence Contract:
  - Full continuation/response text AND token_ids persisted for every rollout
    (including Stage A forced-stop outputs, Stage B p50 continuations, Stage C s_err
    continuations, and all benchmark rollouts).
  - Exact metadata per rollout: canon_id, stratum/source, prefix_len, checkpoint_label,
    arm, train_seed, sampling_seed, rollout_index, correct, extracted_answer,
    verifier_result, natural_completion, truncated, finish_reason, rep4, has_cjk,
    outcome_4way, decoding_config, evaluator_version.
  - Exact Phase 4 additions built directly into summary outputs:
      1. Late recovery gain: R(12K) - R(6K) alongside full 2K/4K/6K/8K/12K curve.
      2. 4-way recovery / failure breakdown: recovered (or correct), completed_incorrect,
         repetitive_truncation (primary rep4 >= 0.58; sensitivity 0.50/0.55/0.58/0.65 +
         continuous rep4 quantiles), non_repetitive_truncation.
      3. Full termination breakdown on frozen HIGH (28) and LOW (42) states: V_stop,
         V_cont_12k, U_continue, cont_tokens, early_stop_{512,1024,2048}, trunc_rate,
         rep_trunc_rate, completed_incorrect_rate.
      4. Explicit Pass@1, Pass@2, Pass@4, Pass@8, Pass@16 + budget curves + completed
         accuracy P(correct|completed) + solves per million tokens (c/1M).
  - Exact pure-CPU round-trip reconstruction (reconstruct_microscope_summary and
    reconstruct_benchmark_summary) verifying saved JSONLs reproduce every summary metric.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rlvr._utils.metrics import compute_repetition_rate
from rlvr.e0e_endpoints import (
    build_forced_stop_suffix,
    make_pilot_seed,
    wrap_forced_stop_completion,
)
from rlvr.physics_eval import verify_physics_response
from rlvr.prompting import render_and_verify_prompt, resolve_e0a_stop_tokens, verify_stop_token_ids
from rlvr.train_data import load_jsonl, sha256_file
from rlvr.verifier import verify_response
from rlvr.verifiers_cross_domain import verify_countdown_response

EVALUATOR_VERSION = "phase4_eval_v1.0"
REP4_PRIMARY_THRESHOLD = 0.58
REP4_SENSITIVITY_THRESHOLDS: tuple[float, ...] = (0.50, 0.55, 0.58, 0.65)
BUDGET_BUCKETS: tuple[int, ...] = (1024, 2048, 4096, 6144, 8192, 12288)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def parse_checkpoint_identity(label: str) -> tuple[str, int | None]:
    """Infer canonical (arm, train_seed) from checkpoint label."""
    low = label.lower()
    if low.startswith("pi0") or low.startswith("pi_0") or "base" in low:
        return ("pi0", None)
    arm_m = re.search(r"(arm[1-4])", low)
    arm = arm_m.group(1) if arm_m else "unknown"
    seed_m = re.search(r"(?:^|[_-])s(4[234])(?:$|[_-])", low)
    seed = int(seed_m.group(1)) if seed_m else None
    return (arm, seed)


def classify_outcome_4way(
    *,
    correct: bool,
    truncated: bool,
    rep4: float,
    rep4_threshold: float = REP4_PRIMARY_THRESHOLD,
    positive_label: str = "correct",
) -> str:
    """Classify a rollout into one of four mutually exclusive outcome categories."""
    if correct and not truncated:
        return positive_label
    if not truncated:
        return "completed_incorrect"
    if rep4 >= rep4_threshold:
        return "repetitive_truncation"
    return "non_repetitive_truncation"


def quantile_stats(vals: list[float], digits: int = 4) -> dict[str, Any]:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    n = len(s)

    def _q(p: float) -> float:
        idx = p * (n - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return s[lo]
        return s[lo] + (idx - lo) * (s[hi] - s[lo])

    return {
        "n": n,
        "mean": round(statistics.fmean(s), digits),
        "p10": round(_q(0.10), digits),
        "p25": round(_q(0.25), digits),
        "p50": round(_q(0.50), digits),
        "p75": round(_q(0.75), digits),
        "p90": round(_q(0.90), digits),
    }


def stat_vec(vals: list[float], digits: int = 4) -> dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {"n": 0}
    m = statistics.fmean(vals)
    sd = statistics.stdev(vals) if n >= 2 else 0.0
    se = sd / math.sqrt(n) if n >= 2 else 0.0
    return {
        "n": n,
        "mean": round(m, digits),
        "median": round(statistics.median(vals), digits),
        "sd": round(sd, digits),
        "se": round(se, digits),
        "ci95_lo": round(m - 1.96 * se, digits),
        "ci95_hi": round(m + 1.96 * se, digits),
    }


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    if n < k:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _outcome_4way_rates(rows: list[dict[str, Any]], positive_label: str) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    counts = collections.Counter(r["outcome_4way"] for r in rows)
    sens: dict[str, float] = {}
    for thr in REP4_SENSITIVITY_THRESHOLDS:
        k = f"rep_trunc_ge_{thr:.2f}"
        sens[k] = round(sum(1 for r in rows if r["truncated"] and float(r["rep4"]) >= thr) / n, 4)
    return {
        f"{positive_label}_rate": round(counts[positive_label] / n, 4),
        "completed_incorrect_rate": round(counts["completed_incorrect"] / n, 4),
        "repetitive_truncation_rate": round(counts["repetitive_truncation"] / n, 4),
        "non_repetitive_truncation_rate": round(counts["non_repetitive_truncation"] / n, 4),
        "counts": {
            positive_label: counts[positive_label],
            "completed_incorrect": counts["completed_incorrect"],
            "repetitive_truncation": counts["repetitive_truncation"],
            "non_repetitive_truncation": counts["non_repetitive_truncation"],
        },
        "rep4_sensitivity": sens,
        "rep4_distribution": quantile_stats([float(r["rep4"]) for r in rows], 4),
    }


# ---------------------------------------------------------------------------
# Pure-CPU summary builders (used both during eval AND for round-trip audit)
# ---------------------------------------------------------------------------


def build_microscope_summary_from_rows(
    *,
    label: str,
    model_path: str,
    bank_entries: list[dict[str, Any]],
    bank_path: str,
    bank_sha256: str,
    vstop_rows: list[dict[str, Any]],
    p50_rows: list[dict[str, Any]],
    err_rows: list[dict[str, Any]],
    decoding_config: dict[str, Any],
    elapsed_s: float = 0.0,
) -> dict[str, Any]:
    """Deterministically compute complete Microscope v2 summary solely from persisted rollout rows."""
    arm, train_seed = parse_checkpoint_identity(label)

    vstop_by_cid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in vstop_rows:
        vstop_by_cid[str(r["canon_id"])].append(r)

    p50_by_cid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in p50_rows:
        p50_by_cid[str(r["canon_id"])].append(r)

    err_by_cid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in err_rows:
        err_by_cid[str(r["canon_id"])].append(r)

    per_problem_p50: list[dict[str, Any]] = []
    for entry in bank_entries:
        cid = str(entry["canon_id"])
        if cid not in p50_by_cid:
            continue
        strat = str(entry["p50_stratum_rep1"])
        vs_rs = vstop_by_cid[cid]
        rs = p50_by_cid[cid]
        vstop = statistics.fmean(1.0 if r["correct"] else 0.0 for r in vs_rs)
        vcont = statistics.fmean(1.0 if r["correct"] else 0.0 for r in rs)
        n_comp = sum(1 for r in rs if not r["truncated"])
        n_corr = sum(1 for r in rs if r["correct"] and not r["truncated"])
        per_problem_p50.append(
            {
                "canon_id": cid,
                "stratum": strat,
                "bank_origin": entry.get("bank_origin"),
                "p50_prefix_tokens": int(entry["p50_prefix_tokens"]),
                "v_stop": round(vstop, 4),
                "v_cont_12k": round(vcont, 4),
                "u_continue": round(vcont - vstop, 4),
                "mean_cont_tokens": round(statistics.fmean(r["cont_tokens"] for r in rs), 1),
                "mean_total_tokens": round(statistics.fmean(r["total_tokens"] for r in rs), 1),
                "trunc_rate": round(statistics.fmean(1.0 if r["truncated"] else 0.0 for r in rs), 4),
                "rep_trunc_rate": round(
                    statistics.fmean(1.0 if r["outcome_4way"] == "repetitive_truncation" else 0.0 for r in rs), 4
                ),
                "completed_incorrect_rate": round(
                    statistics.fmean(1.0 if r["outcome_4way"] == "completed_incorrect" else 0.0 for r in rs), 4
                ),
                "completed_acc": round(n_corr / n_comp, 4) if n_comp > 0 else None,
                "early_stop_512": round(statistics.fmean(1.0 if r["early_stop_512"] else 0.0 for r in rs), 4),
                "early_stop_1024": round(statistics.fmean(1.0 if r["early_stop_1024"] else 0.0 for r in rs), 4),
                "early_stop_2048": round(statistics.fmean(1.0 if r["early_stop_2048"] else 0.0 for r in rs), 4),
                "cjk_rate": round(statistics.fmean(1.0 if r["has_cjk"] else 0.0 for r in rs), 4),
                "rep4_mean": round(statistics.fmean(float(r["rep4"]) for r in rs), 4),
            }
        )

    def summarize_stratum(rows: list[dict[str, Any]], raw_subset: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(rows),
            "v_stop": stat_vec([r["v_stop"] for r in rows]),
            "v_cont_12k": stat_vec([r["v_cont_12k"] for r in rows]),
            "u_continue": stat_vec([r["u_continue"] for r in rows]),
            "mean_cont_tokens": stat_vec([r["mean_cont_tokens"] for r in rows], 1),
            "mean_total_tokens": stat_vec([r["mean_total_tokens"] for r in rows], 1),
            "trunc_rate": stat_vec([r["trunc_rate"] for r in rows]),
            "rep_trunc_rate": stat_vec([r["rep_trunc_rate"] for r in rows]),
            "completed_incorrect_rate": stat_vec([r["completed_incorrect_rate"] for r in rows]),
            "early_stop_512": stat_vec([r["early_stop_512"] for r in rows]),
            "early_stop_1024": stat_vec([r["early_stop_1024"] for r in rows]),
            "early_stop_2048": stat_vec([r["early_stop_2048"] for r in rows]),
            "rollout_4way": _outcome_4way_rates(raw_subset, positive_label="correct"),
        }

    err_entries = [
        e
        for e in bank_entries
        if e.get("erroneous_prefix_token_ids") is not None
        and not (e.get("err_audit") or {}).get("err_prefix_has_gold_answer", False)
        and str(e["canon_id"]) in err_by_cid
    ]
    per_problem_err: list[dict[str, Any]] = []
    for entry in err_entries:
        cid = str(entry["canon_id"])
        rs = err_by_cid[cid]
        r6 = statistics.fmean(1.0 if r["solved_by_6k"] else 0.0 for r in rs)
        r12 = statistics.fmean(1.0 if r["solved_by_12k"] else 0.0 for r in rs)
        per_problem_err.append(
            {
                "canon_id": cid,
                "err_location_class": str((entry.get("err_audit") or {}).get("err_location_class", "unknown")),
                "err_prefix_tokens": int(entry["erroneous_prefix_tokens"]),
                "recovery_12k": round(statistics.fmean(1.0 if r["correct"] else 0.0 for r in rs), 4),
                "solved_by_2k": round(statistics.fmean(1.0 if r["solved_by_2k"] else 0.0 for r in rs), 4),
                "solved_by_4k": round(statistics.fmean(1.0 if r["solved_by_4k"] else 0.0 for r in rs), 4),
                "solved_by_6k": round(r6, 4),
                "solved_by_8k": round(statistics.fmean(1.0 if r["solved_by_8k"] else 0.0 for r in rs), 4),
                "solved_by_12k": round(r12, 4),
                "late_recovery_gain_12k_minus_6k": round(r12 - r6, 4),
                "mean_cont_tokens": round(statistics.fmean(r["cont_tokens"] for r in rs), 1),
                "mean_total_tokens": round(statistics.fmean(r["total_tokens"] for r in rs), 1),
                "trunc_rate": round(statistics.fmean(1.0 if r["truncated"] else 0.0 for r in rs), 4),
                "recovered_rate": round(
                    statistics.fmean(1.0 if r["outcome_4way"] == "recovered" else 0.0 for r in rs), 4
                ),
                "completed_incorrect_rate": round(
                    statistics.fmean(1.0 if r["outcome_4way"] == "completed_incorrect" else 0.0 for r in rs), 4
                ),
                "repetitive_truncation_rate": round(
                    statistics.fmean(1.0 if r["outcome_4way"] == "repetitive_truncation" else 0.0 for r in rs), 4
                ),
                "non_repetitive_truncation_rate": round(
                    statistics.fmean(1.0 if r["outcome_4way"] == "non_repetitive_truncation" else 0.0 for r in rs), 4
                ),
            }
        )

    def summarize_err(rows: list[dict[str, Any]], raw_subset: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(rows),
            "recovery_12k": stat_vec([r["recovery_12k"] for r in rows]),
            "solved_by_2k": stat_vec([r["solved_by_2k"] for r in rows]),
            "solved_by_4k": stat_vec([r["solved_by_4k"] for r in rows]),
            "solved_by_6k": stat_vec([r["solved_by_6k"] for r in rows]),
            "solved_by_8k": stat_vec([r["solved_by_8k"] for r in rows]),
            "solved_by_12k": stat_vec([r["solved_by_12k"] for r in rows]),
            "late_recovery_gain_12k_minus_6k": stat_vec([r["late_recovery_gain_12k_minus_6k"] for r in rows]),
            "mean_cont_tokens": stat_vec([r["mean_cont_tokens"] for r in rows], 1),
            "trunc_rate": stat_vec([r["trunc_rate"] for r in rows]),
            "completed_incorrect_rate": stat_vec([r["completed_incorrect_rate"] for r in rows]),
            "repetitive_truncation_rate": stat_vec([r["repetitive_truncation_rate"] for r in rows]),
            "non_repetitive_truncation_rate": stat_vec([r["non_repetitive_truncation_rate"] for r in rows]),
            "rollout_4way": _outcome_4way_rates(raw_subset, positive_label="recovered"),
        }

    high_rows = [r for r in per_problem_p50 if r["stratum"] == "high_ge_0.75"]
    low_rows = [r for r in per_problem_p50 if r["stratum"] == "low_le_0.25"]
    high_cids = {r["canon_id"] for r in high_rows}
    low_cids = {r["canon_id"] for r in low_rows}
    low_tok_m = statistics.fmean(r["mean_cont_tokens"] for r in low_rows) if low_rows else 0.0
    high_tok_m = statistics.fmean(r["mean_cont_tokens"] for r in high_rows) if high_rows else 0.0

    err_cids_by_cls: dict[str, set[str]] = collections.defaultdict(set)
    for r in per_problem_err:
        err_cids_by_cls[r["err_location_class"]].add(r["canon_id"])

    return {
        "evaluator_version": EVALUATOR_VERSION,
        "rep4_primary_threshold": REP4_PRIMARY_THRESHOLD,
        "label": label,
        "arm": arm,
        "train_seed": train_seed,
        "model_path": model_path,
        "bank_path": str(bank_path),
        "bank_sha256": bank_sha256,
        "decoding_config": decoding_config,
        "elapsed_s": round(elapsed_s, 1),
        "figure2_termination": {
            "all": summarize_stratum(per_problem_p50, p50_rows),
            "high_ge_0.75": summarize_stratum(high_rows, [r for r in p50_rows if r["canon_id"] in high_cids]),
            "low_le_0.25": summarize_stratum(low_rows, [r for r in p50_rows if r["canon_id"] in low_cids]),
            "low_to_high_cont_tok_ratio": round(low_tok_m / max(high_tok_m, 1.0), 3) if high_rows else None,
        },
        "figure3_recovery": {
            "all_valid": summarize_err(per_problem_err, err_rows),
            "by_location_class": {
                cls: summarize_err(
                    [r for r in per_problem_err if r["err_location_class"] == cls],
                    [r for r in err_rows if r["canon_id"] in err_cids_by_cls[cls]],
                )
                for cls in sorted(err_cids_by_cls.keys())
            },
        },
        "per_problem_p50": sorted(per_problem_p50, key=lambda x: x["canon_id"]),
        "per_problem_err": sorted(per_problem_err, key=lambda x: x["canon_id"]),
    }


def reconstruct_microscope_summary(
    *,
    output_dir: Path,
    label: str,
    bank_path: Path,
) -> dict[str, Any]:
    """Reload persisted Microscope v2 JSONL trajectories and reconstruct the exact summary."""
    summary_path = output_dir / f"microscope_v2_{label}.json"
    orig = json.loads(summary_path.read_text(encoding="utf-8"))
    bank_entries = load_jsonl(bank_path)
    vstop_rows = load_jsonl(output_dir / f"microscope_v2_{label}_vstop_trajs.jsonl")
    p50_rows = load_jsonl(output_dir / f"microscope_v2_{label}_p50_trajs.jsonl")
    err_rows = load_jsonl(output_dir / f"microscope_v2_{label}_err_trajs.jsonl")
    rebuilt = build_microscope_summary_from_rows(
        label=orig["label"],
        model_path=orig["model_path"],
        bank_entries=bank_entries,
        bank_path=orig["bank_path"],
        bank_sha256=orig["bank_sha256"],
        vstop_rows=vstop_rows,
        p50_rows=p50_rows,
        err_rows=err_rows,
        decoding_config=orig["decoding_config"],
        elapsed_s=orig["elapsed_s"],
    )
    for key in ("figure2_termination", "figure3_recovery", "per_problem_p50", "per_problem_err"):
        if rebuilt[key] != orig[key]:
            raise AssertionError(f"Round-trip mismatch in Microscope v2 section '{key}' for {label}")
    return rebuilt


def build_benchmark_summary_from_rows(
    *,
    suite: str,
    label: str,
    model_path: str,
    manifest_path: str,
    manifest_sha256: str,
    rows: list[dict[str, Any]],
    decoding_config: dict[str, Any],
    elapsed_s: float = 0.0,
) -> dict[str, Any]:
    """Deterministically compute complete benchmark summary solely from persisted rollout rows."""
    arm, train_seed = parse_checkpoint_identity(label)

    def _summarize_subset(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        by_cid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in sub_rows:
            by_cid[str(r["canon_id"])].append(r)
        n_probs = len(by_cid)
        n_roll = len(sub_rows)
        if n_roll == 0:
            return {"n_problems": 0, "n_rollouts": 0}

        group_sizes = {len(rs) for rs in by_cid.values()}
        min_g = min(group_sizes)
        pass_k: dict[str, float] = {}
        for k in (1, 2, 4, 8, 16):
            if k <= min_g:
                pass_k[f"pass_at_{k}"] = round(
                    statistics.fmean(pass_at_k_unbiased(len(rs), sum(1 for r in rs if r["correct"]), k) for rs in by_cid.values()),
                    4,
                )

        budget_curve: dict[str, float] = {}
        for b in BUDGET_BUCKETS:
            budget_curve[str(b)] = round(
                statistics.fmean(
                    sum(1 for r in rs if r["correct"] and (not r["truncated"]) and int(r["response_tokens"]) <= b) / len(rs)
                    for rs in by_cid.values()
                ),
                4,
            )

        lens = sorted(int(r["response_tokens"]) for r in sub_rows)
        total_tok = sum(lens)
        n_corr = sum(1 for r in sub_rows if r["correct"])
        n_comp = sum(1 for r in sub_rows if not r["truncated"])
        corr_lens = [int(r["response_tokens"]) for r in sub_rows if r["correct"]]
        inc_comp_lens = [int(r["response_tokens"]) for r in sub_rows if (not r["correct"]) and (not r["truncated"])]

        return {
            "n_problems": n_probs,
            "n_rollouts": n_roll,
            **pass_k,
            "budget_pass_at_1": budget_curve,
            "completed_acc": round(n_corr / n_comp, 4) if n_comp > 0 else None,
            "correct_per_1m_tokens": round(1e6 * n_corr / max(total_tok, 1), 2),
            "mean_tokens": round(statistics.fmean(lens), 1),
            "p50_tokens": round(statistics.median(lens), 1),
            "p90_tokens": lens[int(0.90 * (len(lens) - 1))],
            "mean_correct_tokens": round(statistics.fmean(corr_lens), 1) if corr_lens else None,
            "mean_completed_incorrect_tokens": round(statistics.fmean(inc_comp_lens), 1) if inc_comp_lens else None,
            "trunc_rate": round(sum(1 for r in sub_rows if r["truncated"]) / n_roll, 4),
            "cjk_rate": round(sum(1 for r in sub_rows if r["has_cjk"]) / n_roll, 4),
            "rep4_mean": round(statistics.fmean(float(r["rep4"]) for r in sub_rows), 4),
            "outcome_4way": _outcome_4way_rates(sub_rows, positive_label="correct"),
        }

    by_stratum: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_benchmark: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_stratum[str(r.get("stratum", "default"))].append(r)
        if r.get("benchmark"):
            by_benchmark[str(r["benchmark"])].append(r)

    out: dict[str, Any] = {
        "evaluator_version": EVALUATOR_VERSION,
        "rep4_primary_threshold": REP4_PRIMARY_THRESHOLD,
        "suite": suite,
        "label": label,
        "arm": arm,
        "train_seed": train_seed,
        "model_path": model_path,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "decoding_config": decoding_config,
        "elapsed_s": round(elapsed_s, 1),
        "overall": _summarize_subset(rows),
        "by_stratum": {k: _summarize_subset(by_stratum[k]) for k in sorted(by_stratum.keys())},
    }
    if by_benchmark:
        out["by_benchmark"] = {k: _summarize_subset(by_benchmark[k]) for k in sorted(by_benchmark.keys())}
    return out


def reconstruct_benchmark_summary(summary_path: Path, traj_path: Path) -> dict[str, Any]:
    """Reload persisted benchmark JSONL trajectories and assert exact summary reconstruction."""
    orig = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = load_jsonl(traj_path)
    rebuilt = build_benchmark_summary_from_rows(
        suite=orig["suite"],
        label=orig["label"],
        model_path=orig["model_path"],
        manifest_path=orig["manifest_path"],
        manifest_sha256=orig["manifest_sha256"],
        rows=rows,
        decoding_config=orig["decoding_config"],
        elapsed_s=orig["elapsed_s"],
    )
    for key in ("overall", "by_stratum"):
        if rebuilt[key] != orig[key]:
            raise AssertionError(f"Round-trip mismatch in benchmark section '{key}' for {orig['label']}")
    if "by_benchmark" in orig and rebuilt.get("by_benchmark") != orig["by_benchmark"]:
        raise AssertionError(f"Round-trip mismatch in benchmark section 'by_benchmark' for {orig['label']}")
    return rebuilt


# ---------------------------------------------------------------------------
# GPU Execution Runners (vLLM --enforce-eager default=True)
# ---------------------------------------------------------------------------


def run_microscope_v2(args: argparse.Namespace) -> Path:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams, TokensPrompt
    from rlvr.inference import shutdown_vllm_engine

    t0 = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bank = load_jsonl(args.bank_path)
    if args.limit_problems > 0:
        # Select balanced HIGH + LOW + valid s_err items for smoke testing
        high = [e for e in bank if e.get("p50_stratum_rep1") == "high_ge_0.75"]
        low = [
            e
            for e in bank
            if e.get("p50_stratum_rep1") == "low_le_0.25"
            and e.get("erroneous_prefix_token_ids") is not None
            and not (e.get("err_audit") or {}).get("err_prefix_has_gold_answer", False)
        ]
        half = max(1, args.limit_problems // 2)
        bank = (high[:half] + low[: args.limit_problems - half])[: args.limit_problems]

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

    vstop_rows: list[dict[str, Any]] = []
    p50_rows: list[dict[str, Any]] = []
    err_rows: list[dict[str, Any]] = []

    try:
        # Stage A: Forced-stop V_stop(p50)
        t_a = time.perf_counter()
        vstop_prompts, vstop_params, vstop_meta = [], [], []
        for idx, entry in enumerate(bank):
            cid = str(entry["canon_id"])
            gold = str(entry["gold_answer"])
            strat = str(entry["p50_stratum_rep1"])
            suffix = build_forced_stop_suffix(str(entry["p50_prefix_text"]), "deepseek_r1")
            suf_ids = tok(suffix, add_special_tokens=False).input_ids
            pref_len = len(entry["p50_prefix_token_ids"])
            full_ids = list(entry["prompt_token_ids"]) + list(entry["p50_prefix_token_ids"]) + suf_ids
            for s_idx in range(args.k_samples):
                seed = make_pilot_seed(101, 1, idx, s_idx, tag_offset=11)
                vstop_prompts.append(TokensPrompt(prompt_token_ids=full_ids))
                vstop_params.append(
                    SamplingParams(
                        temperature=float(args.temperature),
                        top_p=1.0,
                        top_k=-1,
                        min_p=0.0,
                        max_tokens=64,
                        stop_token_ids=stop_ids,
                        seed=seed,
                        detokenize=True,
                        skip_special_tokens=False,
                    )
                )
                vstop_meta.append((cid, strat, s_idx, seed, gold, pref_len, str(entry.get("bank_origin", ""))))

        vstop_outs = llm.generate(vstop_prompts, vstop_params, use_tqdm=False)
        for (cid, strat, s_idx, seed, gold, pref_len, origin), out in zip(vstop_meta, vstop_outs, strict=True):
            (comp,) = out.outputs
            wrapped = wrap_forced_stop_completion(str(comp.text))
            v = verify_response(gold=gold, response_text=wrapped, truncated=False, timeout_seconds=5)
            vstop_rows.append(
                {
                    "stage": "forced_stop_p50",
                    "canon_id": cid,
                    "stratum": strat,
                    "prefix_source": origin,
                    "prefix_tokens": pref_len,
                    "checkpoint": args.label,
                    "arm": arm,
                    "train_seed": train_seed,
                    "sampling_seed": seed,
                    "sample_idx": s_idx,
                    "raw_text": str(comp.text),
                    "wrapped_text": wrapped,
                    "token_ids": [int(x) for x in comp.token_ids],
                    "cont_tokens": len(comp.token_ids),
                    "finish_reason": str(comp.finish_reason),
                    "correct": bool(v["correct"]),
                    "extracted_answer": v["extracted_answer"],
                    "verifier_result": {
                        "parser_status": v["parser_status"],
                        "failure_category": v["failure_category"],
                    },
                    "decoding_config": decoding_config,
                    "evaluator_version": EVALUATOR_VERSION,
                }
            )
        print(f"[PHASE4-MICROSCOPE {args.label}] Stage A V_stop ({len(vstop_rows)}) in {time.perf_counter()-t_a:.1f}s", flush=True)

        # Stage B: Natural continuation from p50
        t_b = time.perf_counter()
        p50_prompts, p50_params, p50_meta = [], [], []
        for idx, entry in enumerate(bank):
            cid = str(entry["canon_id"])
            gold = str(entry["gold_answer"])
            strat = str(entry["p50_stratum_rep1"])
            pref_ids = list(entry["p50_prefix_token_ids"])
            rem = max(256, int(args.max_total_tokens) - len(pref_ids))
            full_ids = list(entry["prompt_token_ids"]) + pref_ids
            for s_idx in range(args.k_samples):
                seed = make_pilot_seed(202, 1, idx, s_idx, tag_offset=23)
                p50_prompts.append(TokensPrompt(prompt_token_ids=full_ids))
                p50_params.append(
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
                p50_meta.append((cid, strat, s_idx, seed, gold, len(pref_ids), str(entry["p50_prefix_text"]), str(entry.get("bank_origin", ""))))

        p50_outs = llm.generate(p50_prompts, p50_params, use_tqdm=False)
        for (cid, strat, s_idx, seed, gold, pref_len, pref_txt, origin), out in zip(p50_meta, p50_outs, strict=True):
            (comp,) = out.outputs
            tok_ids = [int(x) for x in comp.token_ids]
            cont_toks = len(tok_ids)
            tot_toks = pref_len + cont_toks
            trunc = comp.finish_reason == "length"
            cont_txt = str(comp.text)
            full_txt = pref_txt + cont_txt
            v = verify_response(gold=gold, response_text=full_txt, truncated=trunc, timeout_seconds=5)
            rep4_val = compute_repetition_rate(tok_ids, n=4)
            rep4 = round(float(rep4_val if rep4_val is not None else 0.0), 5)
            ok = bool(v["correct"])
            p50_rows.append(
                {
                    "stage": "continue_p50",
                    "canon_id": cid,
                    "stratum": strat,
                    "prefix_source": origin,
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
                    "extracted_answer": v["extracted_answer"],
                    "verifier_result": {
                        "parser_status": v["parser_status"],
                        "failure_category": v["failure_category"],
                        "box_location": v["box_location"],
                    },
                    "rep4": rep4,
                    "has_cjk": bool(_CJK_RE.search(cont_txt)),
                    "outcome_4way": classify_outcome_4way(correct=ok, truncated=trunc, rep4=rep4, positive_label="correct"),
                    "early_stop_512": (not trunc) and cont_toks <= 512,
                    "early_stop_1024": (not trunc) and cont_toks <= 1024,
                    "early_stop_2048": (not trunc) and cont_toks <= 2048,
                    "decoding_config": decoding_config,
                    "evaluator_version": EVALUATOR_VERSION,
                }
            )
        print(f"[PHASE4-MICROSCOPE {args.label}] Stage B p50 cont ({len(p50_rows)}) in {time.perf_counter()-t_b:.1f}s", flush=True)

        # Stage C: Recovery from verified non-leaked s_err
        t_c = time.perf_counter()
        err_entries = [
            e
            for e in bank
            if e.get("erroneous_prefix_token_ids") is not None
            and not (e.get("err_audit") or {}).get("err_prefix_has_gold_answer", False)
        ]
        err_prompts, err_params, err_meta = [], [], []
        for idx, entry in enumerate(err_entries):
            cid = str(entry["canon_id"])
            gold = str(entry["gold_answer"])
            err_ids = list(entry["erroneous_prefix_token_ids"])
            rem = max(256, int(args.max_total_tokens) - len(err_ids))
            full_ids = list(entry["prompt_token_ids"]) + err_ids
            loc_cls = str((entry.get("err_audit") or {}).get("err_location_class", "unknown"))
            for s_idx in range(args.k_samples):
                seed = make_pilot_seed(303, 1, idx, s_idx, tag_offset=37)
                err_prompts.append(TokensPrompt(prompt_token_ids=full_ids))
                err_params.append(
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
                err_meta.append(
                    (cid, loc_cls, s_idx, seed, gold, len(err_ids), str(entry["erroneous_prefix_text"]), str(entry.get("bank_origin", "")))
                )

        err_outs = llm.generate(err_prompts, err_params, use_tqdm=False)
        for (cid, loc_cls, s_idx, seed, gold, pref_len, pref_txt, origin), out in zip(err_meta, err_outs, strict=True):
            (comp,) = out.outputs
            tok_ids = [int(x) for x in comp.token_ids]
            cont_toks = len(tok_ids)
            tot_toks = pref_len + cont_toks
            trunc = comp.finish_reason == "length"
            cont_txt = str(comp.text)
            full_txt = pref_txt + cont_txt
            v = verify_response(gold=gold, response_text=full_txt, truncated=trunc, timeout_seconds=5)
            rep4_val = compute_repetition_rate(tok_ids, n=4)
            rep4 = round(float(rep4_val if rep4_val is not None else 0.0), 5)
            ok = bool(v["correct"])
            err_rows.append(
                {
                    "stage": "recover_s_err",
                    "canon_id": cid,
                    "err_location_class": loc_cls,
                    "prefix_source": origin,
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
                    "extracted_answer": v["extracted_answer"],
                    "verifier_result": {
                        "parser_status": v["parser_status"],
                        "failure_category": v["failure_category"],
                        "box_location": v["box_location"],
                    },
                    "rep4": rep4,
                    "has_cjk": bool(_CJK_RE.search(cont_txt)),
                    "outcome_4way": classify_outcome_4way(correct=ok, truncated=trunc, rep4=rep4, positive_label="recovered"),
                    "solved_by_2k": ok and (not trunc) and tot_toks <= 2048,
                    "solved_by_4k": ok and (not trunc) and tot_toks <= 4096,
                    "solved_by_6k": ok and (not trunc) and tot_toks <= 6144,
                    "solved_by_8k": ok and (not trunc) and tot_toks <= 8192,
                    "solved_by_12k": ok and (not trunc) and tot_toks <= 12288,
                    "decoding_config": decoding_config,
                    "evaluator_version": EVALUATOR_VERSION,
                }
            )
        print(f"[PHASE4-MICROSCOPE {args.label}] Stage C s_err ({len(err_rows)}) in {time.perf_counter()-t_c:.1f}s", flush=True)
    finally:
        shutdown_vllm_engine(llm)

    # Persist all 3 trajectory JSONLs
    for suffix, rows_out in (
        ("vstop_trajs.jsonl", vstop_rows),
        ("p50_trajs.jsonl", p50_rows),
        ("err_trajs.jsonl", err_rows),
    ):
        p_out = args.output_dir / f"microscope_v2_{args.label}_{suffix}"
        with p_out.open("w", encoding="utf-8") as f:
            for r in rows_out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = build_microscope_summary_from_rows(
        label=args.label,
        model_path=args.model_path,
        bank_entries=bank,
        bank_path=str(args.bank_path),
        bank_sha256=bank_sha,
        vstop_rows=vstop_rows,
        p50_rows=p50_rows,
        err_rows=err_rows,
        decoding_config=decoding_config,
        elapsed_s=time.perf_counter() - t0,
    )
    summary["created_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_path = args.output_dir / f"microscope_v2_{args.label}.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Automatic round-trip check
    reconstruct_microscope_summary(output_dir=args.output_dir, label=args.label, bank_path=args.bank_path)
    print(f"[PHASE4-MICROSCOPE DONE + ROUNDTRIP OK] {out_path}", flush=True)
    return out_path


def run_benchmark(args: argparse.Namespace) -> Path:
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

    tag_offsets = {"physics_ood": 71, "fresh_countdown": 83, "math500": 97}
    tag_off = tag_offsets.get(args.suite, 61)

    prompts, params, meta = [], [], []
    for idx, it in enumerate(items):
        raw_p = it.get("prompt_text") if it.get("prompt_text") is not None else it["problem"]
        ans_fmt = str(it.get("answer_format", "boxed"))
        rendered = render_and_verify_prompt(
            tok,
            str(raw_p),
            prompt_family="deepseek_r1",
            enforce_thinking_prefix=True,
            answer_format=ans_fmt,
            max_prompt_tokens=4096,
        )
        p_ids = [int(x) for x in rendered.token_ids]
        for s_idx in range(args.group_size):
            seed = make_pilot_seed(606, 1, idx, s_idx, tag_offset=tag_off)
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
        f"[PHASE4-{args.suite.upper()} {args.label}] Generating {len(prompts)} rollouts ({len(items)} probs x G={args.group_size})...",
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
        gen_s = time.perf_counter() - t_gen
        print(f"[PHASE4-{args.suite.upper()} {args.label}] Gen done in {gen_s:.1f}s", flush=True)
    finally:
        shutdown_vllm_engine(llm)

    traj_rows: list[dict[str, Any]] = []
    traj_path = args.output_dir / f"{args.suite}_{args.label}_trajs.jsonl"
    with traj_path.open("w", encoding="utf-8") as tf:
        for (idx, s_idx, seed, it), out in zip(meta, outs, strict=True):
            (comp,) = out.outputs
            tok_ids = [int(x) for x in comp.token_ids]
            n_tok = len(tok_ids)
            trunc = comp.finish_reason == "length"
            text = str(comp.text)
            rep4_val = compute_repetition_rate(tok_ids, n=4)
            rep4 = round(float(rep4_val if rep4_val is not None else 0.0), 5)

            if args.suite == "physics_ood":
                ver = verify_physics_response(
                    gold=str(it["gold_answer"]),
                    response_text=text,
                    truncated=trunc,
                    gold_unit=it.get("gold_unit"),
                    abs_error=it.get("abs_error"),
                    rel_tol=float(it.get("rel_tol", 1e-2)),
                    timeout_seconds=8,
                )
                stratum = str(it.get("stratum", it.get("topic", "physics")))
                cid = str(it["canon_id"])
            elif args.suite == "fresh_countdown":
                ver = verify_countdown_response(
                    nums=[int(x) for x in it["nums"]],
                    target=int(it["target"]),
                    response_text=text,
                    truncated=trunc,
                )
                stratum = str(it.get("difficulty_stratum", f"{len(it['nums'])}_nums"))
                cid = str(it["canon_id"])
            elif args.suite == "math500":
                ver = verify_response(
                    gold=str(it.get("gold_answer") if it.get("gold_answer") is not None else it.get("answer", "")),
                    response_text=text,
                    truncated=trunc,
                    timeout_seconds=10,
                )
                stratum = str(it.get("stratum") or f"level_{it.get('level', 'unknown')}")
                cid = str(it.get("canon_id") or it.get("unique_id") or f"math500_{idx}")
            else:
                raise ValueError(f"Unsupported suite: {args.suite}")

            ok = bool(ver["correct"])
            row = {
                "suite": args.suite,
                "canon_id": cid,
                "stratum": stratum,
                "benchmark": it.get("benchmark"),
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
                    "failure_category": ver.get("failure_category", ver.get("error_type")),
                    "pred_unit_omitted": ver.get("pred_unit_omitted"),
                },
                "rep4": rep4,
                "has_cjk": bool(_CJK_RE.search(text)),
                "outcome_4way": classify_outcome_4way(correct=ok, truncated=trunc, rep4=rep4, positive_label="correct"),
                "decoding_config": decoding_config,
                "evaluator_version": EVALUATOR_VERSION,
            }
            tf.write(json.dumps(row, ensure_ascii=False) + "\n")
            traj_rows.append(row)

    summary = build_benchmark_summary_from_rows(
        suite=args.suite,
        label=args.label,
        model_path=args.model_path,
        manifest_path=str(args.manifest_path),
        manifest_sha256=manifest_sha,
        rows=traj_rows,
        decoding_config=decoding_config,
        elapsed_s=time.perf_counter() - t0,
    )
    summary["created_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_path = args.output_dir / f"{args.suite}_{args.label}.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Automatic round-trip check
    reconstruct_benchmark_summary(out_path, traj_path)
    ov = summary["overall"]
    print(
        f"[PHASE4-{args.suite.upper()} DONE + ROUNDTRIP OK] {args.label}: "
        f"p@1={ov['pass_at_1']*100:.2f}% p@4={ov.get('pass_at_4', 0)*100:.2f}% "
        f"tok={ov['mean_tokens']:.0f} tr={ov['trunc_rate']*100:.1f}% "
        f"rep_tr={ov['outcome_4way']['repetitive_truncation_rate']*100:.1f}%",
        flush=True,
    )
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("microscope", help="Run instrumented Frozen Microscope v2 evaluation.")
    pm.add_argument("--model-path", type=str, required=True)
    pm.add_argument("--label", type=str, required=True)
    pm.add_argument("--bank-path", type=Path, required=True)
    pm.add_argument("--output-dir", type=Path, required=True)
    pm.add_argument("--k-samples", type=int, default=16)
    pm.add_argument("--temperature", type=float, default=0.80)
    pm.add_argument("--max-total-tokens", type=int, default=12288)
    pm.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    pm.add_argument("--max-num-seqs", type=int, default=128)
    pm.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=True)
    pm.add_argument("--limit-problems", type=int, default=0)

    pb = sub.add_parser("benchmark", help="Run instrumented Phase 4 benchmark (physics_ood / fresh_countdown / math500).")
    pb.add_argument("--suite", choices=["physics_ood", "fresh_countdown", "math500"], required=True)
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
    pb.add_argument("--limit-problems", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "microscope":
        run_microscope_v2(args)
    else:
        run_benchmark(args)


if __name__ == "__main__":
    main()
