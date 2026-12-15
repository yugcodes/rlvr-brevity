"""Comprehensive E0-A diagnostics, parquet/JSONL exporters, verifier audit, and report writer."""
from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from rlvr._utils.metrics import compute_repetition_rate

from .advantages import (
    compute_candidate_pkpo_advantages,
    compute_rloo_advantages,
    compute_zerosum_pkpo_advantages,
    pass_at_k_unbiased,
    summarize_advantage_vector,
)
from .config import E0AConfig
from .prompting import compute_mode_think_answer_tokens

# Transparent regex heuristics for reflection/self-correction & strategy-switching cues.
# Reported explicitly as lexical indicators, never conflated with verified semantic strategy diversity.
_REFLECTION_RE = re.compile(
    r"\b(?:wait|hold on|let me (?:re-?check|double[- ]check|verify|check again)|"
    r"actually|oops|mistake|that's wrong|that is wrong|wait a second|wait a minute)\b",
    flags=re.IGNORECASE,
)
_STRATEGY_SWITCH_RE = re.compile(
    r"\b(?:alternatively|another way|another approach|different approach|instead,?\s+let's|"
    r"let's try (?:another|a different)|on the other hand|backtrack)\b",
    flags=re.IGNORECASE,
)


def paired_bootstrap_ci(
    diffs: list[float],
    *,
    n_resamples: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Deterministic paired bootstrap confidence interval for the mean of paired differences."""
    if not diffs:
        return 0.0, 0.0
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 1:
        val = float(arr[0])
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return lo, hi


def _percentile(sorted_vals: list[float | int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _distinct_normalized_answers(trajs: list[dict]) -> int:
    vals = {
        re.sub(r"\s+", "", str(t["extracted_answer"]))
        for t in trajs
        if t.get("extracted_answer") is not None
    }
    return len(vals)


def analyze_and_write_artifacts(
    cfg: E0AConfig,
    problems: list[dict],
    trajectories: list[dict],
    dataset_audit: dict,
    prompt_audit_sample: dict,
    gpu_profile: dict,
    entropy_audit: dict,
    run_dir: Path,
    git_rev: str,
    model_rev: str,
) -> dict:
    """Compute all Section 5 metrics and persist parquet, JSONL, summary.json, and report.md."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    token_dir = run_dir
    # Enrich each trajectory with 4-gram repetition and lexical reflection/switch indicators.
    for tr in trajectories:
        arr = np.load(token_dir / tr["token_data_path"])
        resp_ids = arr["response_token_ids"].tolist()
        rep4 = compute_repetition_rate(resp_ids, n=4)
        tr["rep4"] = round(float(rep4), 6) if rep4 is not None else 0.0
        txt = tr.get("raw_text") or ""
        think_end = txt.rfind("</think>")
        think_txt = txt[:think_end] if think_end != -1 else txt
        refl_hits = _REFLECTION_RE.findall(think_txt)
        sw_hits = _STRATEGY_SWITCH_RE.findall(think_txt)
        tr["reflection_cue_count"] = len(refl_hits)
        tr["has_reflection_cue"] = len(refl_hits) > 0
        tr["strategy_switch_cue_count"] = len(sw_hits)
        tr["has_strategy_switch_cue"] = len(sw_hits) > 0

    # Group by (temperature, problem_index).
    by_temp: dict[float, list[dict]] = defaultdict(list)
    by_temp_prob: dict[tuple[float, int], list[dict]] = defaultdict(list)
    for tr in trajectories:
        t = float(tr["temperature"])
        by_temp[t].append(tr)
        by_temp_prob[(t, int(tr["problem_index"]))].append(tr)

    group_rows: list[dict] = []
    temp_summaries: dict[str, dict] = {}
    metrics_rows: list[dict] = []

    g_size = int(cfg.rollouts_per_problem)
    k_pkpo = max(cfg.success_objectives) if cfg.success_objectives else 4
    can_pkpo = bool(cfg.calculate_candidate_pkpo_advantages) and (1 <= k_pkpo <= g_size)
    can_zerosum_pkpo = bool(cfg.calculate_zerosum_pkpo_advantages) and (1 <= k_pkpo <= g_size - 1)

    # Track per-problem solvability per temperature for paired comparisons.
    solvability_by_temp: dict[float, dict[int, float]] = {float(t): {} for t in cfg.temperatures}

    for temp in cfg.temperatures:
        t_key = f"{temp:.2f}"
        t_trajs = by_temp[float(temp)]
        c_hist = Counter()
        pass1_vals, pass4_vals, pass8_vals = [], [], []
        rloo_all_advs: list[float] = []
        cand_pkpo_all_advs: list[float] = []
        zsum_pkpo_all_advs: list[float] = []
        rloo_by_c: dict[int, list[float]] = defaultdict(list)
        cand_pkpo_by_c: dict[int, list[float]] = defaultdict(list)
        zsum_pkpo_by_c: dict[int, list[float]] = defaultdict(list)

        rloo_informative_groups = 0
        cand_pkpo_informative_groups = 0
        zsum_pkpo_informative_groups = 0
        distinct_ans_counts = []

        for p_idx, prob in enumerate(problems):
            grp = sorted(by_temp_prob[(float(temp), p_idx)], key=lambda x: x["rollout_index"])
            rewards = [int(bool(x["correct"])) for x in grp]
            c = sum(rewards)
            c_hist[c] += 1
            solv = c / len(grp)
            solvability_by_temp[float(temp)][p_idx] = solv

            p1 = pass_at_k_unbiased(len(grp), c, 1)
            p4 = pass_at_k_unbiased(len(grp), c, 4) if len(grp) >= 4 else None
            p8 = pass_at_k_unbiased(len(grp), c, len(grp))
            pass1_vals.append(p1)
            if p4 is not None:
                pass4_vals.append(p4)
            pass8_vals.append(p8)

            rloo_a = compute_rloo_advantages(rewards)
            cand_a = compute_candidate_pkpo_advantages(rewards, k=k_pkpo) if can_pkpo else [0.0] * len(grp)
            zsum_a = compute_zerosum_pkpo_advantages(rewards, k=k_pkpo) if can_zerosum_pkpo else [0.0] * len(grp)

            rloo_inf = any(abs(a) > 1e-12 for a in rloo_a)
            cand_inf = any(abs(a) > 1e-12 for a in cand_a)
            zsum_inf = any(abs(a) > 1e-12 for a in zsum_a)
            rloo_informative_groups += int(rloo_inf)
            cand_pkpo_informative_groups += int(cand_inf)
            zsum_pkpo_informative_groups += int(zsum_inf)

            rloo_all_advs.extend(rloo_a)
            cand_pkpo_all_advs.extend(cand_a)
            zsum_pkpo_all_advs.extend(zsum_a)
            rloo_by_c[c].extend(abs(a) for a in rloo_a)
            cand_pkpo_by_c[c].extend(abs(a) for a in cand_a)
            zsum_pkpo_by_c[c].extend(abs(a) for a in zsum_a)

            n_dist_ans = _distinct_normalized_answers(grp)
            distinct_ans_counts.append(n_dist_ans)

            group_rows.append(
                {
                    "temperature": float(temp),
                    "problem_index": p_idx,
                    "canon_id": prob["canon_id"],
                    "source_id": prob["source_id"],
                    "group_size": len(grp),
                    "correct_count": c,
                    "solvability": round(solv, 6),
                    "pass_at_1": round(p1, 6),
                    "pass_at_4": round(p4, 6) if p4 is not None else float("nan"),
                    "pass_at_g": round(p8, 6),
                    "rloo_informative": bool(rloo_inf),
                    "cand_pkpo_informative": bool(cand_inf),
                    "zerosum_pkpo_informative": bool(zsum_inf),
                    "rloo_mean_abs_adv": round(sum(abs(a) for a in rloo_a) / len(rloo_a), 6),
                    "cand_pkpo_mean_abs_adv": round(sum(abs(a) for a in cand_a) / len(cand_a), 6),
                    "zerosum_pkpo_mean_abs_adv": round(sum(abs(a) for a in zsum_a) / len(zsum_a), 6),
                    "cand_pkpo_sum_adv": round(sum(cand_a), 6),
                    "zerosum_pkpo_sum_adv": round(sum(zsum_a), 6),
                    "mean_response_tokens": round(statistics.mean(x["response_tokens"] for x in grp), 2),
                    "mean_think_tokens": round(statistics.mean(x["think_tokens"] for x in grp), 2),
                    "truncation_rate": round(sum(x["truncated"] for x in grp) / len(grp), 6),
                    "end_think_rate": round(sum(x["has_end_think"] for x in grp) / len(grp), 6),
                    "eos_rate": round(sum(x["ended_with_eos"] for x in grp) / len(grp), 6),
                    "mean_rep4": round(statistics.mean(x["rep4"] for x in grp), 6),
                    "distinct_extracted_answers": int(n_dist_ans),
                    "mean_surprisal_nats": round(
                        statistics.mean(x["mean_token_surprisal_nats"] for x in grp), 6
                    ),
                }
            )

        n_probs = len(problems)
        n_trajs = len(t_trajs)
        lens = sorted(x["response_tokens"] for x in t_trajs)
        think_lens = sorted(x["think_tokens"] for x in t_trajs)
        ans_lens = sorted(x["answer_tokens"] for x in t_trajs if x["has_end_think"])
        corr_lens = [x["response_tokens"] for x in t_trajs if x["correct"]]
        wrong_comp_lens = [x["response_tokens"] for x in t_trajs if (not x["correct"]) and (not x["truncated"])]

        total_gen_toks = sum(x["response_tokens"] for x in t_trajs)
        total_correct = sum(1 for x in t_trajs if x["correct"])
        correct_per_million_tok = total_correct / max(total_gen_toks / 1_000_000.0, 1e-9)

        status_counts = Counter(x["parser_status"] for x in t_trajs)
        fail_counts = Counter(x["failure_category"] for x in t_trajs)
        finish_counts = Counter(x["finish_reason"] for x in t_trajs)

        t_gpu_prof = gpu_profile.get("per_temperature", {}).get(t_key, {})
        t_ent_prof = entropy_audit.get("by_temperature", {}).get(t_key, {})

        t_sum = {
            "temperature": float(temp),
            "n_problems": n_probs,
            "n_trajectories": n_trajs,
            "competence": {
                "pass_at_1": round(statistics.mean(pass1_vals), 4),
                "pass_at_4": round(statistics.mean(pass4_vals), 4) if pass4_vals else None,
                "pass_at_g": round(statistics.mean(pass8_vals), 4),
                "correct_count_histogram": {str(k): int(c_hist[k]) for k in range(g_size + 1)},
                "all_incorrect_frac": round(c_hist[0] / n_probs, 4),
                "all_correct_frac": round(c_hist[g_size] / n_probs, 4),
                "mixed_outcome_frac": round((n_probs - c_hist[0] - c_hist[g_size]) / n_probs, 4),
                "completed_accuracy": round(
                    sum(1 for x in t_trajs if x["correct"] and not x["truncated"])
                    / max(1, sum(1 for x in t_trajs if not x["truncated"])),
                    4,
                ),
            },
            "learning_signal": {
                "rloo_informative_group_frac": round(rloo_informative_groups / n_probs, 4),
                "candidate_pkpo_informative_group_frac": round(cand_pkpo_informative_groups / n_probs, 4),
                "zerosum_pkpo_informative_group_frac": round(zsum_pkpo_informative_groups / n_probs, 4),
                "rloo_stats": {k: round(v, 5) for k, v in summarize_advantage_vector(rloo_all_advs).items()},
                "candidate_pkpo_stats": {
                    k: round(v, 5) for k, v in summarize_advantage_vector(cand_pkpo_all_advs).items()
                },
                "zerosum_pkpo_stats": {
                    k: round(v, 5) for k, v in summarize_advantage_vector(zsum_pkpo_all_advs).items()
                },
                "mean_abs_adv_by_c": {
                    str(c): {
                        "n_groups": int(c_hist[c]),
                        "rloo": round(statistics.mean(rloo_by_c[c]), 5) if rloo_by_c[c] else 0.0,
                        "candidate_pkpo": round(statistics.mean(cand_pkpo_by_c[c]), 5)
                        if cand_pkpo_by_c[c]
                        else 0.0,
                        "zerosum_pkpo": round(statistics.mean(zsum_pkpo_by_c[c]), 5)
                        if zsum_pkpo_by_c[c]
                        else 0.0,
                    }
                    for c in range(g_size + 1)
                },
            },
            "reasoning_behavior": {
                "length_mean": round(statistics.mean(lens), 1),
                "length_median": round(_percentile(lens, 0.50), 1),
                "length_p25": round(_percentile(lens, 0.25), 1),
                "length_p75": round(_percentile(lens, 0.75), 1),
                "length_p90": round(_percentile(lens, 0.90), 1),
                "length_p95": round(_percentile(lens, 0.95), 1),
                "correct_mean_len": round(statistics.mean(corr_lens), 1) if corr_lens else 0.0,
                "wrong_completed_mean_len": round(statistics.mean(wrong_comp_lens), 1) if wrong_comp_lens else 0.0,
                "think_tokens_mean": round(statistics.mean(think_lens), 1),
                "think_tokens_median": round(_percentile(think_lens, 0.50), 1),
                "answer_tokens_mean": round(statistics.mean(x["answer_tokens"] for x in t_trajs), 1),
                "answer_tokens_mean_given_end_think": round(statistics.mean(ans_lens), 1) if ans_lens else 0.0,
                "think_open_rate": round(sum(x.get("has_think_open", True) for x in t_trajs) / n_trajs, 4),
                "omitted_think_in_thinking_mode_rate": round(
                    sum(x.get("omitted_think_in_thinking_mode", False) for x in t_trajs) / n_trajs, 4
                ),
                "end_think_rate": round(sum(x["has_end_think"] for x in t_trajs) / n_trajs, 4),
                "eos_rate": round(sum(x["ended_with_eos"] for x in t_trajs) / n_trajs, 4),
                "truncation_rate": round(sum(x["truncated"] for x in t_trajs) / n_trajs, 4),
                "finish_reason_counts": dict(finish_counts),
                "mean_rep4": round(statistics.mean(x["rep4"] for x in t_trajs), 4),
                "severe_repetition_rep4_gt_080_rate": round(
                    sum(x["rep4"] > 0.80 for x in t_trajs) / n_trajs, 4
                ),
                "reflection_cue_rate": round(sum(x["has_reflection_cue"] for x in t_trajs) / n_trajs, 4),
                "reflection_cues_mean_per_traj": round(
                    statistics.mean(x["reflection_cue_count"] for x in t_trajs), 2
                ),
                "strategy_switch_cue_rate": round(
                    sum(x["has_strategy_switch_cue"] for x in t_trajs) / n_trajs, 4
                ),
                "mean_distinct_extracted_answers_per_problem": round(
                    statistics.mean(distinct_ans_counts), 2
                ),
            },
            "sampling_diagnostics": {
                "mean_token_logprob": round(statistics.mean(x["mean_token_logprob"] for x in t_trajs), 5),
                "mean_token_surprisal_nats": round(
                    statistics.mean(x["mean_token_surprisal_nats"] for x in t_trajs), 5
                ),
                "mean_sequence_logprob": round(statistics.mean(x["sequence_logprob"] for x in t_trajs), 2),
                "logprobs_semantics_verified": entropy_audit.get("verified_logprobs_semantics", {}),
                "exact_entropy_diagnostic_subset": t_ent_prof,
            },
            "verifier_reliability": {
                "extraction_success_rate": round(sum(x["has_boxed_answer"] for x in t_trajs) / n_trajs, 4),
                "completed_extraction_success_rate": round(
                    sum(x["has_boxed_answer"] for x in t_trajs if not x["truncated"])
                    / max(1, sum(1 for x in t_trajs if not x["truncated"])),
                    4,
                ),
                "ungradable_rate": round(sum(x["ungradable"] for x in t_trajs) / n_trajs, 4),
                "parser_status_counts": dict(status_counts),
                "failure_category_counts": dict(fail_counts),
                "truncated_with_correct_boxed_count": sum(
                    1 for x in t_trajs if x["truncated"] and x.get("boxed_matches_if_truncated") is True
                ),
                "timeout_count": int(status_counts.get("timeout", 0)),
                "verifier_error_count": int(status_counts.get("verifier_error", 0)),
            },
            "systems_and_compute": {
                "total_generated_tokens": int(total_gen_toks),
                "total_verified_correct": int(total_correct),
                "verified_correct_per_million_tokens": round(correct_per_million_tok, 2),
                "wall_clock_s": t_gpu_prof.get("wall_clock_s"),
                "aggregate_gen_tok_s": t_gpu_prof.get("aggregate_gen_tok_s"),
                "peak_vram_mb": t_gpu_prof.get("gpu", {}).get("peak_vram_mb"),
                "mean_gpu_util_pct": t_gpu_prof.get("gpu", {}).get("mean_gpu_util_pct"),
                "p90_gpu_util_pct": t_gpu_prof.get("gpu", {}).get("p90_gpu_util_pct"),
            },
        }
        temp_summaries[t_key] = t_sum
        metrics_rows.append({"record_type": "temperature_summary", **t_sum})

    # Paired per-problem comparisons across all temperature pairs.
    paired_comparisons = {}
    temps = [float(t) for t in cfg.temperatures]
    for i in range(len(temps)):
        for j in range(i + 1, len(temps)):
            ta, tb = temps[i], temps[j]
            diffs = [solvability_by_temp[tb][p] - solvability_by_temp[ta][p] for p in range(len(problems))]
            wins_b = sum(1 for d in diffs if d > 1e-12)
            wins_a = sum(1 for d in diffs if d < -1e-12)
            ties = len(diffs) - wins_a - wins_b
            ci_lo, ci_hi = paired_bootstrap_ci(diffs, n_resamples=5000, alpha=0.05, seed=42)
            paired_comparisons[f"T{tb:.2f}_minus_T{ta:.2f}"] = {
                "mean_solvability_diff": round(statistics.mean(diffs), 4),
                "std_diff": round(statistics.stdev(diffs), 4) if len(diffs) > 1 else 0.0,
                "std_diff_ddof": 1,
                "bootstrap_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
                "wins_higher_temp": wins_b,
                "wins_lower_temp": wins_a,
                "ties": ties,
            }

    # Write group_statistics.parquet
    table = pa.Table.from_pylist(group_rows)
    pq.write_table(table, run_dir / "group_statistics.parquet")

    # Write metrics.jsonl
    with (run_dir / "metrics.jsonl").open("w") as sink:
        for row in metrics_rows:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Build verifier_audit.jsonl: include ALL non-graded failures/edge cases + stratified sample of graded correct/incorrect
    audit_entries: list[dict] = []
    # 1. All edge cases (unboxed, malformed, parse failure, timeout, truncated_with_box, inside_think_only)
    for tr in trajectories:
        is_edge = (
            tr["parser_status"] not in ("graded", "truncated_no_box")
            or tr["box_location"] == "inside_think_only"
        )
        if is_edge:
            audit_entries.append(_make_audit_entry(tr, "edge_or_failure"))
    # 2. Deterministic sample of graded correct & graded incorrect across every temperature (up to 4 each/temp)
    for temp in cfg.temperatures:
        for want_correct, tag in ((True, "sample_graded_correct"), (False, "sample_graded_incorrect")):
            cands = [
                tr
                for tr in by_temp[float(temp)]
                if tr["parser_status"] == "graded" and tr["correct"] is want_correct
            ]
            for tr in cands[:4]:
                audit_entries.append(_make_audit_entry(tr, tag))

    with (run_dir / "verifier_audit.jsonl").open("w") as sink:
        for entry in audit_entries:
            sink.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # Select representative trajectories for report (correct, incorrect, reflective/recovered, repetitive, truncated)
    reps = _pick_representative_trajectories(trajectories)

    summary = {
        "experiment_id": cfg.experiment_id,
        "run_id": cfg.run_id,
        "git_revision": git_rev.strip(),
        "model_checkpoint": cfg.model_checkpoint,
        "model_revision": model_rev,
        "prompt_family": cfg.prompt_family,
        "sampling": {
            "temperatures": [float(t) for t in cfg.temperatures],
            "top_p": float(cfg.top_p),
            "top_k": int(cfg.top_k),
            "max_new_tokens": int(cfg.max_new_tokens),
            "rollouts_per_problem": int(cfg.rollouts_per_problem),
        },
        "dataset_audit": dataset_audit,
        "prompt_token_audit_example": prompt_audit_sample,
        "temperatures": [float(t) for t in cfg.temperatures],
        "by_temperature": temp_summaries,
        "paired_comparisons": paired_comparisons,
        "gpu_profile": gpu_profile,
        "entropy_audit": {
            "enabled": entropy_audit.get("enabled", False),
            "elapsed_s": entropy_audit.get("elapsed_s"),
            "peak_cuda_allocated_mb": entropy_audit.get("peak_cuda_allocated_mb"),
            "peak_cuda_reserved_mb": entropy_audit.get("peak_cuda_reserved_mb"),
            "verified_logprobs_semantics": entropy_audit.get("verified_logprobs_semantics"),
            "by_temperature": entropy_audit.get("by_temperature"),
        },
        "verifier_audit_entry_count": len(audit_entries),
        "representative_trajectories": reps,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (run_dir / "report.md").write_text(_render_markdown_report(cfg, summary))
    return summary


def _make_audit_entry(tr: dict, bucket: str) -> dict:
    raw = tr.get("raw_text") or ""
    return {
        "audit_bucket": bucket,
        "request_id": tr["request_id"],
        "temperature": tr["temperature"],
        "problem_index": tr["problem_index"],
        "canon_id": tr["canon_id"],
        "gold_answer": tr["gold_answer"],
        "extracted_answer": tr["extracted_answer"],
        "correct": tr["correct"],
        "parser_status": tr["parser_status"],
        "failure_category": tr["failure_category"],
        "box_location": tr["box_location"],
        "fallback_answer_line": tr["fallback_answer_line"],
        "boxed_matches_if_truncated": tr["boxed_matches_if_truncated"],
        "verifier_error": tr["verifier_error"],
        "response_tokens": tr["response_tokens"],
        "has_end_think": tr["has_end_think"],
        "tail_400_chars": raw[-400:],
    }


def _pick_representative_trajectories(trajectories: list[dict]) -> dict:
    def _brief(tr: dict | None) -> dict | None:
        if tr is None:
            return None
        raw = tr.get("raw_text") or ""
        return {
            "request_id": tr["request_id"],
            "temperature": tr["temperature"],
            "problem_index": tr["problem_index"],
            "canon_id": tr["canon_id"],
            "response_tokens": tr["response_tokens"],
            "think_tokens": tr["think_tokens"],
            "correct": tr["correct"],
            "gold_answer": tr["gold_answer"],
            "extracted_answer": tr["extracted_answer"],
            "parser_status": tr["parser_status"],
            "rep4": tr["rep4"],
            "reflection_cue_count": tr["reflection_cue_count"],
            "strategy_switch_cue_count": tr["strategy_switch_cue_count"],
            "head_350": raw[:350],
            "tail_350": raw[-350:],
        }

    correct = next((t for t in trajectories if t["correct"] and not t["truncated"]), None)
    incorrect = next((t for t in trajectories if t["parser_status"] == "graded" and not t["correct"]), None)
    recovered_cands = [t for t in trajectories if t["correct"] and t["reflection_cue_count"] >= 3]
    recovered = max(recovered_cands, key=lambda t: t["reflection_cue_count"]) if recovered_cands else None
    rep_cands = [t for t in trajectories if t["rep4"] > 0.70]
    repetitive = max(rep_cands, key=lambda t: t["rep4"]) if rep_cands else None
    truncated = next((t for t in trajectories if t["truncated"]), None)
    return {
        "correct": _brief(correct),
        "incorrect": _brief(incorrect),
        "reflective_correct": _brief(recovered),
        "repetitive": _brief(repetitive),
        "truncated": _brief(truncated),
    }


def _render_markdown_report(cfg: E0AConfig, summary: dict) -> str:
    tkeys = [f"{t:.2f}" for t in cfg.temperatures]
    bt = summary["by_temperature"]

    def row(label: str, fn) -> str:
        vals = [fn(bt[tk]) for tk in tkeys]
        return f"| {label} | " + " | ".join(vals) + " |"

    lines = [
        f"# E0-A Sampling Temperature Qualification Report (`{summary['run_id']}`)",
        "",
        f"- **Model:** `{summary['model_checkpoint']}` @ `{summary['model_revision']}` (`{cfg.dtype}`, `prompt_family={cfg.prompt_family}`)",
        f"- **Sampling:** `top_p={cfg.top_p}`, `top_k={cfg.top_k}`, `max_new_tokens={cfg.max_new_tokens}`",
        f"- **Dataset:** `{summary['dataset_audit']['repository']}` @ `{summary['dataset_audit']['revision']}` "
        f"(`{summary['dataset_audit']['sampled_unique_problems']}` unique decontaminated training candidates, seed `{cfg.sample_seed}`)",
        f"- **Matrix:** `{cfg.unique_problems}` problems × `{len(cfg.temperatures)}` temperatures × `{cfg.rollouts_per_problem}` rollouts = `{cfg.unique_problems * len(cfg.temperatures) * cfg.rollouts_per_problem}` trajectories (zero gradients applied)",
        f"- **Verified vLLM `logprobs` semantics:** `{summary['entropy_audit'].get('verified_logprobs_semantics')}`",
        "",
        "## Comparative Table Across Temperatures",
        "",
        "| Metric | " + " | ".join(f"T = {tk}" for tk in tkeys) + " |",
        "|---|" + "|".join(["---:"] * len(tkeys)) + "|",
        row("Pass@1", lambda x: f"{x['competence']['pass_at_1']*100:.2f}%"),
        row("Pass@4", lambda x: f"{(x['competence']['pass_at_4'] or 0)*100:.2f}%"),
        row(f"Pass@{cfg.rollouts_per_problem}", lambda x: f"{x['competence']['pass_at_g']*100:.2f}%"),
        row("Completed Acc (non-trunc)", lambda x: f"{x['competence']['completed_accuracy']*100:.2f}%"),
        row("All-Incorrect (`0/G`) / Mixed / All-Correct (`G/G`)", lambda x: f"{x['competence']['all_incorrect_frac']*100:.1f}% / {x['competence']['mixed_outcome_frac']*100:.1f}% / {x['competence']['all_correct_frac']*100:.1f}%"),
        row("Informative RLOO Groups", lambda x: f"{x['learning_signal']['rloo_informative_group_frac']*100:.1f}%"),
        row("Informative Candidate PKPO Groups (`1..5/8`)", lambda x: f"{x['learning_signal']['candidate_pkpo_informative_group_frac']*100:.1f}%"),
        row("Informative Zero-Sum PKPO Groups (`1..4/8`)", lambda x: f"{x['learning_signal']['zerosum_pkpo_informative_group_frac']*100:.1f}%"),
        row("RLOO Mean |A| / RMS", lambda x: f"{x['learning_signal']['rloo_stats']['mean_abs']:.4f} / {x['learning_signal']['rloo_stats']['rms']:.4f}"),
        row("Cand. PKPO Mean |A| / RMS", lambda x: f"{x['learning_signal']['candidate_pkpo_stats']['mean_abs']:.4f} / {x['learning_signal']['candidate_pkpo_stats']['rms']:.4f}"),
        row("Zero-Sum PKPO Mean |A| / RMS", lambda x: f"{x['learning_signal']['zerosum_pkpo_stats']['mean_abs']:.4f} / {x['learning_signal']['zerosum_pkpo_stats']['rms']:.4f}"),
        row("Length Mean / Median (tok)", lambda x: f"{x['reasoning_behavior']['length_mean']:.0f} / {x['reasoning_behavior']['length_median']:.0f}"),
        row("Length P25 / P75 / P90 / P95", lambda x: f"{x['reasoning_behavior']['length_p25']:.0f} / {x['reasoning_behavior']['length_p75']:.0f} / {x['reasoning_behavior']['length_p90']:.0f} / {x['reasoning_behavior']['length_p95']:.0f}"),
        row("Think Mean / Answer Mean (given `</think>`)", lambda x: f"{x['reasoning_behavior']['think_tokens_mean']:.0f} / {x['reasoning_behavior']['answer_tokens_mean_given_end_think']:.0f}"),
        row("`</think>` Rate / EOS Rate / Trunc Rate", lambda x: f"{x['reasoning_behavior']['end_think_rate']*100:.1f}% / {x['reasoning_behavior']['eos_rate']*100:.1f}% / {x['reasoning_behavior']['truncation_rate']*100:.1f}%"),
        row("Mean 4-gram Rep / Severe (`>0.80`)", lambda x: f"{x['reasoning_behavior']['mean_rep4']:.4f} / {x['reasoning_behavior']['severe_repetition_rep4_gt_080_rate']*100:.1f}%"),
        row("Reflection Cue Rate / Mean Cues", lambda x: f"{x['reasoning_behavior']['reflection_cue_rate']*100:.1f}% / {x['reasoning_behavior']['reflection_cues_mean_per_traj']:.1f}"),
        row("Strategy-Switch Cue Rate / Distinct Answers", lambda x: f"{x['reasoning_behavior']['strategy_switch_cue_rate']*100:.1f}% / {x['reasoning_behavior']['mean_distinct_extracted_answers_per_problem']:.2f}"),
        row("Mean Token Surprisal (vLLM raw nats)", lambda x: f"{x['sampling_diagnostics']['mean_token_surprisal_nats']:.4f}"),
        row("Exact Raw Entropy / Temp Entropy (subset nats)", lambda x: (
            f"{x['sampling_diagnostics']['exact_entropy_diagnostic_subset'].get('exact_raw_categorical_entropy_nats', 0):.4f} / "
            f"{x['sampling_diagnostics']['exact_entropy_diagnostic_subset'].get('exact_temp_categorical_entropy_nats', 0):.4f}"
        )),
        row("Boxed Extraction (All / Completed)", lambda x: f"{x['verifier_reliability']['extraction_success_rate']*100:.1f}% / {x['verifier_reliability']['completed_extraction_success_rate']*100:.1f}%"),
        row("Total Gen Tokens / Wall Clock (s)", lambda x: f"{x['systems_and_compute']['total_generated_tokens']:,} / {x['systems_and_compute']['wall_clock_s']}"),
        row("Throughput (tok/s) / Peak VRAM (MB)", lambda x: f"{x['systems_and_compute']['aggregate_gen_tok_s']} / {x['systems_and_compute']['peak_vram_mb']}"),
        row("Verified Correct / 1M Gen Tokens", lambda x: f"{x['systems_and_compute']['verified_correct_per_million_tokens']:.2f}"),
        "",
        "## Dataset Audit & Prompt Token Verification",
        "",
        f"- **Raw DAPO parquet rows:** `{summary['dataset_audit']['raw_row_count']:,}` (`{summary['dataset_audit']['unique_source_ids']:,}` unique source IDs, `{summary['dataset_audit']['identical_repeated_id_rows']:,}` identical repeated ID rows, `{summary['dataset_audit']['conflicting_same_id_rows']}` same-ID conflicts).",
        f"- **Normalized text deduplication:** `{summary['dataset_audit']['unique_normalized_problem_groups']:,}` unique normalized problem groups (`{summary['dataset_audit']['duplicate_text_groups']}` duplicate groups / `{summary['dataset_audit']['duplicate_text_extra_ids']}` extra duplicate IDs, `{summary['dataset_audit']['conflicting_answer_groups_count']}` conflicting-answer groups excluded, `{summary['dataset_audit']['deduped_no_conflict_count']:,}` deduplicated conflict-free records).",
        f"- **Decontaminated eligible pool:** `{summary['dataset_audit']['eligible_pool_count']:,}` problems from `{summary['dataset_audit']['eligible_pool_source']}`.",
        f"- **Explicit holdout overlap verification:** `{summary['dataset_audit'].get('holdout_overlap_verification')}`.",
        f"- **Prompt token audit (example):** `{summary['prompt_token_audit_example']}`.",
        "",
        "## Paired Per-Problem Temperature Comparisons",
        "",
        "| Pair (`T_high - T_low`) | Mean Solvability Diff | Std Diff | Wins (`T_high`) | Ties | Wins (`T_low`) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pair_key, pc in summary["paired_comparisons"].items():
        lines.append(
            f"| `{pair_key}` | {pc['mean_solvability_diff']:+.4f} | {pc['std_diff']:.4f} | "
            f"{pc['wins_higher_temp']} | {pc['ties']} | {pc['wins_lower_temp']} |"
        )

    lines.extend(
        [
            "",
            f"## Difficulty-Stratified Group Counts & Mean |A| (`c = 0..{cfg.rollouts_per_problem}`)",
            "",
            "| `c` (Correct / G) | "
            + " | ".join(f"T={tk} n_grp" for tk in tkeys)
            + " | RLOO Mean \\|A\\| | Cand. PKPO Mean \\|A\\| | Zero-Sum PKPO Mean \\|A\\| |",
            "|---|" + "|".join(["---:"] * (len(tkeys) + 3)) + "|",
        ]
    )
    for c_val in range(cfg.rollouts_per_problem + 1):
        c_str = str(c_val)
        n_cols = [str(bt[tk]["learning_signal"]["mean_abs_adv_by_c"][c_str]["n_groups"]) for tk in tkeys]
        # Analytical mean |A| depends only on (c, G, k); read from any temp with n_groups > 0 or compute exact
        r_ref = [1] * c_val + [0] * (cfg.rollouts_per_problem - c_val)
        k_pkpo = max(cfg.success_objectives) if cfg.success_objectives else 4
        rloo_m = sum(abs(a) for a in compute_rloo_advantages(r_ref)) / len(r_ref)
        cand_m = (
            sum(abs(a) for a in compute_candidate_pkpo_advantages(r_ref, k=k_pkpo)) / len(r_ref)
            if (cfg.calculate_candidate_pkpo_advantages and 1 <= k_pkpo <= cfg.rollouts_per_problem)
            else 0.0
        )
        zsum_m = (
            sum(abs(a) for a in compute_zerosum_pkpo_advantages(r_ref, k=k_pkpo)) / len(r_ref)
            if (cfg.calculate_zerosum_pkpo_advantages and 1 <= k_pkpo <= cfg.rollouts_per_problem - 1)
            else 0.0
        )
        lines.append(
            f"| `{c_val}/{cfg.rollouts_per_problem}` | "
            + " | ".join(n_cols)
            + f" | {rloo_m:.4f} | {cand_m:.4f} | {zsum_m:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Verifier Status & Failure-Category Breakdown",
            "",
            "| Temperature | Parser Status Counts | Failure Category Counts | Trunc w/ Correct Box | Timeouts / Errors |",
            "|---|---|---|---|---:|",
        ]
    )
    for tk in tkeys:
        vr = bt[tk]["verifier_reliability"]
        lines.append(
            f"| T = {tk} | `{vr['parser_status_counts']}` | `{vr['failure_category_counts']}` | "
            f"{vr['truncated_with_correct_boxed_count']} | {vr['timeout_count']} / {vr['verifier_error_count']} |"
        )

    ent = summary["entropy_audit"]
    lines.extend(
        [
            "",
            "## PyTorch Logprob-Semantics Proof & Exact Categorical Entropy Subset",
            "",
            f"- **Peak PyTorch CUDA VRAM:** allocated `{ent.get('peak_cuda_allocated_mb')} MB`, reserved `{ent.get('peak_cuda_reserved_mb')} MB`, elapsed `{ent.get('elapsed_s')} s`.",
            f"- **Verified vLLM logprob distribution:** `{ent.get('verified_logprobs_semantics')}`.",
            "",
        ]
    )
    if ent.get("by_temperature"):
        lines.extend(
            [
                "| Temperature | Audited Trajs | Audited Tokens | vLLM Surprisal (nats) | Exact Raw H(p) | Exact Temp H(p_T) | Mean |vLLM - Raw| | Mean |vLLM - Temp| | Mean |vLLM - Nucleus| |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for tk in tkeys:
            et = ent["by_temperature"].get(tk)
            if et:
                lines.append(
                    f"| T = {tk} | {et['n_trajectories']} | {et['total_audited_tokens']:,} | "
                    f"{et['vllm_mean_surprisal_nats']:.5f} | {et['exact_raw_categorical_entropy_nats']:.5f} | "
                    f"{et['exact_temp_categorical_entropy_nats']:.5f} | {et['mean_abs_diff_vllm_vs_raw_logits']:.5f} | "
                    f"{et['mean_abs_diff_vllm_vs_temp_scaled']:.5f} | {et['mean_abs_diff_vllm_vs_nucleus_chunk0']:.5f} |"
                )
        lines.append("")

    return "\n".join(lines)
