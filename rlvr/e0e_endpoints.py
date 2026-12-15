"""Track 4 (E0-E) Bounded Local/5090 Feasibility Pilot for All 6 Candidate Primary Endpoints.

Evaluates all six candidate primary experimental endpoints across >=2 contrasting policies
(including a same-tokenizer contrast and a 50/50 source-balanced frozen prefix bank so
own-source vs. cross-source prefix effects are explicitly separated):

1. Recovery Competence:        V_theta(s_err, b) on frozen erroneous/derailed prefixes.
2. Reasoning Elasticity:       Delta V = V(s, b2) - V(s, b1), budget slope Delta V / (b2 - b1),
                               AND actual-token elasticity Delta V / Delta L_actual across b in {512, 2048, 4096}.
3. Termination Competence:     U_continue(s, b) = V_continue(s, b) - V_stop(s) (with 64-tok forced-stop
                               allowance and explicit artifact audit) vs fresh restart V_restart(x, b),
                               plus overthinking / underthinking error rates.
4. Strategy Accessibility:     Natural within-problem distinct-strategy / answer access + leak-free
                               12-problem shortcut-blocked parametric mini-suite (0 holdout overlap).
5. Trajectory Commitment:      Prefix-fraction trajectory progression (25% / 50% / 75%) and
                               continuation-minus-restart utility V_continue(s, b) - V_restart(x, b).
6. Viability Dynamics:         Within-trajectory increment variance Delta V_t = V(s_{t+1}) - V(s_t),
                               martingale drift, and independent confirmation-replicate survival rate
                               of detected viability rebounds (2 x K=8 disjoint seeds).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from rlvr._utils.data import DecontaminationPolicy, OverlapIndex, tokenize

from .config import E0AConfig, collect_environment, resolve_git_revision, resolve_model_revision
from .diagnostics import paired_bootstrap_ci
from .e0c_models import detect_gpu_vram_gb, resolve_hardware_defaults
from .e0d_datasets import build_strict_holdout_index, is_contaminated
from .inference import GPUSampler, build_vllm_engine_kwargs, shutdown_vllm_engine
from .prompting import (
    render_and_verify_prompt,
    resolve_e0a_stop_tokens,
    verify_stop_token_ids,
)
from .verifier import verify_response


# Leak-free 12-problem parametric shortcut-blocked mini-suite (authored from scratch; verified 0 holdout overlap).
SHORTCUT_BLOCKED_SUITE: list[dict] = [
    {
        "suite_id": "sb_01_nonmonic_vieta",
        "family": "algebra_nonmonic",
        "shortcut_trap": "Assuming monic sum-of-roots without dividing by leading coefficient 3.",
        "problem": "Let r and s be the roots of 3x^2 - 14x + 7 = 0. Compute 9(r^2 + s^2).",
        "answer": "154",
    },
    {
        "suite_id": "sb_02_base7_remainder",
        "family": "number_theory_base",
        "shortcut_trap": "Applying base-10 digit-sum mod-9 rule instead of base-7 digit-sum mod-6 rule.",
        "problem": "A positive integer written in base 7 is 54321_7. Find the remainder when this integer is divided by 6.",
        "answer": "3",
    },
    {
        "suite_id": "sb_03_domain_restricted_log",
        "family": "algebra_domain_exclusion",
        "shortcut_trap": "Keeping extraneous negative quadratic root that violates log argument positivity.",
        "problem": "Find the sum of all real solutions x to log_2(x - 3) + log_2(x - 7) = 5.",
        "answer": "11",
    },
    {
        "suite_id": "sb_04_asymmetric_am_gm",
        "family": "inequality_boundary",
        "shortcut_trap": "Applying unconstrained AM-GM equality x = y when x >= 6 forces boundary optimum.",
        "problem": "Find the minimum value of x + 16/x over all real numbers x >= 6. Express your answer as a simplified fraction.",
        "answer": r"\frac{26}{3}",
    },
    {
        "suite_id": "sb_05_nonuniform_probability",
        "family": "combinatorics_bayes",
        "shortcut_trap": "Averaging conditional probabilities equally without Bayes reweighting by prior counts.",
        "problem": "Bag A has 3 red and 1 blue ball. Bag B has 1 red and 3 blue balls. You pick Bag A with probability 2/3 and Bag B with probability 1/3, then draw one ball at random. Given that the drawn ball is red, what is the probability it came from Bag A? Express your answer as a simplified fraction.",
        "answer": r"\frac{6}{7}",
    },
    {
        "suite_id": "sb_06_piecewise_overlap",
        "family": "counting_inclusion_exclusion",
        "shortcut_trap": "Double-counting multiples of 12 when summing multiples of 4 and 6.",
        "problem": "How many integers from 1 to 180 inclusive are divisible by 4 or 6, but not by 9?",
        "answer": "50",
    },
    {
        "suite_id": "sb_07_shifted_telescoping",
        "family": "series_telescoping",
        "shortcut_trap": "Canceling adjacent terms instead of gap-2 telescoping (leaving two front and two back terms).",
        "problem": "Compute the exact value of sum_{k=1}^{10} (2 / (k(k+2))). Express your answer as a simplified fraction.",
        "answer": r"\frac{175}{132}",
    },
    {
        "suite_id": "sb_08_modular_noncoprime",
        "family": "number_theory_crt",
        "shortcut_trap": "Dividing congruence 6x == 12 (mod 18) by 6 without dividing the modulus by gcd(6, 18) = 6.",
        "problem": "How many integers x with 0 <= x < 36 satisfy 6x == 12 (mod 18)?",
        "answer": "12",
    },
    {
        "suite_id": "sb_09_triangle_inequality_obtuse",
        "family": "geometry_obtuse_constraint",
        "shortcut_trap": "Counting all valid triangles instead of strictly obtuse triangles.",
        "problem": "How many integer values of c make a non-degenerate obtuse triangle with side lengths 5, 7, and c?",
        "answer": "5",
    },
    {
        "suite_id": "sb_10_cyclic_order_symmetry",
        "family": "combinatorics_restricted_arrangements",
        "shortcut_trap": "Using (n-1)! circular permutations without subtracting adjacent forbidden pairs.",
        "problem": "In how many ways can 6 distinct people sit around a circular table (rotations considered identical) if Alice and Bob must NOT sit adjacent to each other?",
        "answer": "72",
    },
    {
        "suite_id": "sb_11_quadratic_floor_split",
        "family": "algebra_floor",
        "shortcut_trap": "Ignoring fractional-part bounds 0 <= {x} < 1 when solving x + floor(x) = c.",
        "problem": "Find the unique real number x satisfying 2x + floor(x) = 17. Express your answer as a simplified fraction.",
        "answer": r"\frac{11}{2}",
    },
    {
        "suite_id": "sb_12_matrix_trace_power",
        "family": "linear_algebra_recurrence",
        "shortcut_trap": "Assuming trace(A^k) = (trace(A))^k instead of summing k-th powers of eigenvalues.",
        "problem": "A 2x2 matrix A has eigenvalues 2 and -1. Compute the trace of A^5 + 3A^2.",
        "answer": "46",
    },
]


def verify_shortcut_suite_zero_leakage(source_dir: Path, gate0_dir: Path) -> dict:
    """Verify all 12 shortcut-blocked problems have strictly zero overlap with all holdouts."""
    oi, exact_norms, meta = build_strict_holdout_index(
        source_dir,
        extra_holdout_paths=[gate0_dir / "dev.jsonl", gate0_dir / "dapo_test500.jsonl"],
    )
    leaks = [p["suite_id"] for p in SHORTCUT_BLOCKED_SUITE if is_contaminated(p["problem"], oi, exact_norms)]
    return {
        "n_problems": len(SHORTCUT_BLOCKED_SUITE),
        "holdouts_checked": meta["total_holdout_items"],
        "leaks_found": leaks,
        "verified_zero_leakage": len(leaks) == 0,
    }


def make_pilot_seed(base_seed: int, rep_idx: int, item_idx: int, sample_idx: int, tag_offset: int = 0) -> int:
    """Strictly disjoint deterministic seeds across replicate 1 vs replicate 2, items, and samples."""
    return int(base_seed + tag_offset * 10_000_000 + rep_idx * 1_000_000 + item_idx * 1_000 + sample_idx)


def build_forced_stop_suffix(prefix_text: str, prompt_family: str) -> str:
    """Construct clean model-native forced immediate answer extraction suffix.

    Allows 64 generated tokens after ``\\boxed{`` so LaTeX fractions/radicals are not truncated.
    """
    if prompt_family == "qwen3_nonthinking":
        return "\n\nTherefore, the final answer is \\boxed{"
    has_close = "</think>" in prefix_text
    if has_close:
        return "\n\nTherefore, the final answer is \\boxed{"
    return "\n</think>\n\nTherefore, the final answer is \\boxed{"


def wrap_forced_stop_completion(completion_text: str) -> str:
    """Re-attach the leading ``\\boxed{`` prefix so ``rlvr.verifier.verify_response`` grades cleanly."""
    return "\\boxed{" + completion_text


def clean_prefix_text_for_model(raw_prefix_text: str, *, source_family: str, target_family: str) -> str:
    """Adapt a frozen reasoning prefix cleanly to the target model's native chat/think format.

    - Preserves the exact reasoning text verbatim while removing source-specific ``<think>``
      wrapper tokens when moving between DeepSeek (prompt-embedded ``<think>``), Qwen3-thinking
      (response-leading ``<think>\\n``), and Qwen3-nonthinking (no ``<think>`` tags).
    """
    text = raw_prefix_text
    # Strip any leading <think>\n from response text before re-wrapping for target family.
    stripped = text
    if stripped.startswith("<think>\n"):
        stripped = stripped[len("<think>\n") :]
    elif stripped.startswith("<think>"):
        stripped = stripped[len("<think>") :]
    if target_family == "qwen3_thinking":
        return "<think>\n" + stripped
    if target_family == "deepseek_r1":
        # DeepSeek prompt already ends with "<think>\n"
        return stripped
    if target_family == "qwen3_nonthinking":
        # Non-thinking prompt already ends with "<think>\n\n</think>\n\n"; remove any stray think tags
        return stripped.replace("<think>", "").replace("</think>", "").lstrip("\n")
    raise ValueError(f"Unsupported target_family={target_family!r}")


def slice_text_at_fraction(tokenizer, raw_text: str, frac: float) -> tuple[str, int]:
    """Slice raw response text at exact token fraction ``frac`` cleanly."""
    ids = tokenizer(raw_text, add_special_tokens=False).input_ids
    if not ids:
        return "", 0
    cut = max(16, min(len(ids) - 1, int(round(len(ids) * frac))))
    return tokenizer.decode(ids[:cut], skip_special_tokens=False), cut


def compute_elasticity_metrics(
    v_b1: float,
    v_b2: float,
    b1: int,
    b2: int,
    mean_len_b1: float,
    mean_len_b2: float,
) -> dict:
    """Compute both nominal-budget elasticity and actual-token-consumed elasticity."""
    dv = float(v_b2 - v_b1)
    db = float(b2 - b1)
    dl = float(mean_len_b2 - mean_len_b1)
    return {
        "delta_v": round(dv, 5),
        "budget_delta_tokens": int(b2 - b1),
        "actual_delta_tokens": round(dl, 2),
        "elasticity_per_1k_budget_tok": round(dv / (db / 1000.0), 5) if db > 0 else 0.0,
        "elasticity_per_1k_actual_tok": round(dv / (dl / 1000.0), 5) if dl > 1e-6 else 0.0,
    }


def compute_variance_decomposition(problem_state_rates: list[float], k_samples: int) -> dict:
    """Decompose total rate variance into within-prefix MC binomial variance vs. between-problem variance."""
    if not problem_state_rates:
        return {
            "n_items": 0,
            "mean": 0.0,
            "total_var": 0.0,
            "within_mc_var": 0.0,
            "between_problem_var": 0.0,
            "icc_signal_fraction": 0.0,
        }
    arr = np.asarray(problem_state_rates, dtype=np.float64)
    mean_p = float(arr.mean())
    total_var = float(np.var(arr, ddof=1)) if arr.size > 1 else 0.0
    # Expected binomial sampling variance E[p(1-p)/K] across items
    within_mc_var = float(np.mean(arr * (1.0 - arr) / max(k_samples, 1)))
    between_var = max(0.0, total_var - within_mc_var)
    icc = between_var / total_var if total_var > 1e-12 else 0.0
    return {
        "n_items": int(arr.size),
        "mean": round(mean_p, 4),
        "total_var": round(total_var, 6),
        "within_mc_var": round(within_mc_var, 6),
        "between_problem_var": round(between_var, 6),
        "icc_signal_fraction": round(icc, 4),
    }


def compute_reproducibility(rep1_vals: list[float], rep2_vals: list[float]) -> dict:
    """Compute test-retest Pearson r, MAE, and mean drift between two independent K=8 replicates."""
    if len(rep1_vals) != len(rep2_vals) or len(rep1_vals) < 2:
        return {"n": len(rep1_vals), "pearson_r": 0.0, "mae": 0.0, "mean_diff": 0.0}
    a = np.asarray(rep1_vals, dtype=np.float64)
    b = np.asarray(rep2_vals, dtype=np.float64)
    sa = float(np.std(a, ddof=1))
    sb = float(np.std(b, ddof=1))
    r = float(np.corrcoef(a, b)[0, 1]) if sa > 1e-12 and sb > 1e-12 else 0.0
    mae = float(np.mean(np.abs(a - b)))
    mean_diff = float(np.mean(b - a))
    return {
        "n": int(a.size),
        "pearson_r": round(r, 4),
        "mae": round(mae, 4),
        "mean_diff": round(mean_diff, 4),
    }


def build_frozen_prefix_bank(
    *,
    source_a_trajs_path: Path,
    source_a_tag: str,
    source_a_family: str,
    source_b_trajs_path: Path,
    source_b_tag: str,
    source_b_family: str,
    tokenizer_a_dir: Path,
    tokenizer_b_dir: Path,
    output_root: Path,
    n_problems_total: int = 40,
    seed: int = 42,
) -> dict:
    """Curate a frozen, 50/50 source-balanced diagnostic prefix bank across 40 independent problems.

    Each problem contributes:
    - An ``erroneous_prefix`` (50% slice of a verified wrong or truncated trace) for Recovery & Elasticity.
    - A ``trajectory_checkpoints`` triplet (25%, 50%, 75% slices of a single trace — preferring mixed/wrong
      or long correct traces so viability evolution & rebounds are observable) for Commitment, Termination,
      and Viability Dynamics.
    - A ``post_solution_or_late_prefix`` (75% slice of a verified correct trace where available) for
      Termination Competence (overthinking vs. underthinking check).
    """
    output_root.mkdir(parents=True, exist_ok=True)
    tok_a = AutoTokenizer.from_pretrained(str(tokenizer_a_dir))
    tok_b = AutoTokenizer.from_pretrained(str(tokenizer_b_dir))

    def _load_by_problem(path: Path) -> dict[str, list[dict]]:
        by_p: dict[str, list[dict]] = collections.defaultdict(list)
        for line in path.open():
            if not line.strip():
                continue
            r = json.loads(line)
            by_p[r["canon_id"]].append(r)
        return by_p

    by_a = _load_by_problem(source_a_trajs_path)
    by_b = _load_by_problem(source_b_trajs_path)
    # Build pool of distinct problems (up to 50/50 split from source A and source B).
    # Allow both shared problems (if from E0-A/E0-C) and distinct dataset problems (from Track 3!).
    rng = random.Random(seed)
    n_each = n_problems_total // 2

    def _select_candidates(by_p: dict[str, list[dict]], exclude_cids: set[str], limit: int) -> list[tuple[str, list[dict]]]:
        # Prefer problems with BOTH wrong and correct traces (mixed), then wrong-only, then all-correct,
        # sorted deterministically before sampling to get broad difficulty coverage.
        mixed, wrong_only, corr_only = [], [], []
        for cid in sorted(by_p.keys()):
            if cid in exclude_cids:
                continue
            rs = by_p[cid]
            n_ok = sum(1 for x in rs if x.get("correct"))
            if 0 < n_ok < len(rs):
                mixed.append((cid, rs))
            elif n_ok == 0:
                wrong_only.append((cid, rs))
            else:
                corr_only.append((cid, rs))
        # Stratified draw: ~60% mixed, ~25% hard (0/G), ~15% easy (G/G) where available
        picked: list[tuple[str, list[dict]]] = []
        for bucket, target_frac in [(mixed, 0.60), (wrong_only, 0.25), (corr_only, 0.15)]:
            k = min(len(bucket), max(1, int(round(limit * target_frac)))) if bucket else 0
            if k > 0:
                picked.extend(rng.sample(bucket, k))
        used = {c for c, _ in picked}
        leftover = [x for x in (mixed + wrong_only + corr_only) if x[0] not in used]
        rng.shuffle(leftover)
        while len(picked) < limit and leftover:
            picked.append(leftover.pop())
        return picked[:limit]

    picked_a = _select_candidates(by_a, set(), n_each)
    used_a = {c for c, _ in picked_a}
    picked_b = _select_candidates(by_b, used_a, n_problems_total - len(picked_a))

    # Build frozen bank entries
    bank_entries: list[dict] = []
    # Load problem text lookup from sibling dataset_manifest.jsonl files
    prob_text_map: dict[str, dict] = {}
    for traj_p in (source_a_trajs_path, source_b_trajs_path):
        mpath = traj_p.parent / "dataset_manifest.jsonl"
        if mpath.exists():
            for line in mpath.open():
                if line.strip():
                    m = json.loads(line)
                    prob_text_map[m["canon_id"]] = m

    def _build_entries(
        picked: list[tuple[str, list[dict]]],
        *,
        source_tag: str,
        source_family: str,
        tok,
    ) -> None:
        for cid, rs in picked:
            pmeta = prob_text_map.get(cid, {})
            prob_text = pmeta.get("problem", "")
            gold_ans = str(pmeta.get("answer", rs[0].get("gold_answer", "")))
            if not prob_text:
                continue
            wrongs = [r for r in rs if not r.get("correct") and int(r.get("response_tokens", 0)) >= 200]
            comp_wrongs = [r for r in wrongs if not r.get("truncated")]
            corrects = [r for r in rs if r.get("correct") and int(r.get("response_tokens", 0)) >= 200]

            # Erroneous prefix: prefer completed-wrong, fallback to truncated-wrong, fallback to any trace
            err_src = comp_wrongs[0] if comp_wrongs else (wrongs[0] if wrongs else rs[0])
            err_prefix_text, err_cut_toks = slice_text_at_fraction(tok, err_src["raw_text"], 0.50)

            # Trajectory progression trace (25%, 50%, 75%): pick a long representative trace
            prog_src = max(rs, key=lambda x: int(x.get("response_tokens", 0)))
            ckpts = {}
            for frac_label, frac in [("p25", 0.25), ("p50", 0.50), ("p75", 0.75)]:
                ptxt, ctok = slice_text_at_fraction(tok, prog_src["raw_text"], frac)
                ckpts[frac_label] = {"prefix_text": ptxt, "prefix_tokens": ctok, "frac": frac}

            # Correct-late prefix (75% of a correct trace, if one exists) for Termination Competence overthinking check
            late_corr = None
            if corrects:
                csrc = max(corrects, key=lambda x: int(x.get("response_tokens", 0)))
                ltxt, ltok = slice_text_at_fraction(tok, csrc["raw_text"], 0.75)
                late_corr = {
                    "source_request_id": csrc["request_id"],
                    "prefix_text": ltxt,
                    "prefix_tokens": ltok,
                }

            bank_entries.append(
                {
                    "bank_index": len(bank_entries),
                    "canon_id": cid,
                    "problem": prob_text,
                    "gold_answer": gold_ans,
                    "level": pmeta.get("level", "unknown"),
                    "domain": pmeta.get("domain", "unknown"),
                    "prefix_source_model": source_tag,
                    "prefix_source_family": source_family,
                    "source_empirical_solvability": round(
                        sum(1 for x in rs if x.get("correct")) / max(len(rs), 1), 4
                    ),
                    "erroneous_prefix": {
                        "source_request_id": err_src["request_id"],
                        "source_was_correct": bool(err_src.get("correct")),
                        "source_was_truncated": bool(err_src.get("truncated")),
                        "source_total_tokens": int(err_src.get("response_tokens", 0)),
                        "prefix_text": err_prefix_text,
                        "prefix_tokens": err_cut_toks,
                    },
                    "trajectory_checkpoints": {
                        "source_request_id": prog_src["request_id"],
                        "source_was_correct": bool(prog_src.get("correct")),
                        "source_total_tokens": int(prog_src.get("response_tokens", 0)),
                        "slices": ckpts,
                    },
                    "late_correct_prefix": late_corr,
                }
            )

    _build_entries(picked_a, source_tag=source_a_tag, source_family=source_a_family, tok=tok_a)
    _build_entries(picked_b, source_tag=source_b_tag, source_family=source_b_family, tok=tok_b)

    bank_path = output_root / "frozen_prefix_bank.jsonl"
    with bank_path.open("w") as sink:
        for e in bank_entries:
            sink.write(json.dumps(e, ensure_ascii=False) + "\n")

    meta = {
        "n_problems": len(bank_entries),
        "by_prefix_source": dict(collections.Counter(e["prefix_source_model"] for e in bank_entries)),
        "erroneous_prefix_from_wrong_count": sum(
            1 for e in bank_entries if not e["erroneous_prefix"]["source_was_correct"]
        ),
        "erroneous_prefix_from_completed_wrong_count": sum(
            1
            for e in bank_entries
            if (not e["erroneous_prefix"]["source_was_correct"] and not e["erroneous_prefix"]["source_was_truncated"])
        ),
        "has_late_correct_prefix_count": sum(1 for e in bank_entries if e["late_correct_prefix"] is not None),
        "bank_path": str(bank_path),
    }
    (output_root / "frozen_prefix_bank_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def run_endpoint_pilot_for_policy(
    *,
    repo_dir: Path,
    bank_path: Path,
    output_root: Path,
    policy_tag: str,
    model_checkpoint: str,
    model_local_dir: str,
    prompt_family: str,
    temperature: float,
    top_p: float,
    top_k: int,
    k_per_rep: int = 8,
    n_replicates: int = 2,
    elasticity_budgets: tuple[int, ...] = (512, 2048, 4096),
    vstop_max_tokens: int = 64,
    gpu_memory_utilization: float | None = None,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
    seed: int = 42,
) -> dict:
    """Evaluate all 6 candidate endpoints for ONE policy using ONE warm vLLM engine (2 x K=8 replicates)."""
    from vllm import LLM, SamplingParams, TokensPrompt

    pol_dir = output_root / "policies" / policy_tag
    pol_dir.mkdir(parents=True, exist_ok=True)
    bank = [json.loads(l) for l in bank_path.open() if l.strip()]

    model_dir = Path(model_local_dir)
    model_rev = resolve_model_revision(model_dir, model_checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    stop_ids = verify_stop_token_ids(resolve_e0a_stop_tokens(str(model_dir), tokenizer), prompt_family)

    total_vram_gb = detect_gpu_vram_gb()
    max_model_len = 12288
    hw = resolve_hardware_defaults(
        total_vram_gb=total_vram_gb,
        max_model_len=max_model_len,
        prompt_family=prompt_family,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
    )

    # Pre-render prompts for bank problems + shortcut suite
    bank_prompts = [
        render_and_verify_prompt(
            tokenizer,
            e["problem"],
            prompt_family=prompt_family,
            use_native_chat_template=True,
            system_prompt=None,
            enforce_thinking_prefix=(prompt_family == "deepseek_r1"),
            answer_format="boxed",
            max_prompt_tokens=4096,
        )
        for e in bank
    ]
    sb_prompts = [
        render_and_verify_prompt(
            tokenizer,
            p["problem"],
            prompt_family=prompt_family,
            use_native_chat_template=True,
            system_prompt=None,
            enforce_thinking_prefix=(prompt_family == "deepseek_r1"),
            answer_format="boxed",
            max_prompt_tokens=4096,
        )
        for p in SHORTCUT_BLOCKED_SUITE
    ]

    cfg_stub = E0AConfig(
        model_checkpoint=model_checkpoint,
        model_local_dir=str(model_dir),
        dtype="bfloat16",
        gpu_memory_utilization=hw["gpu_memory_utilization"],
        max_model_len=max_model_len,
        max_num_seqs=hw["max_num_seqs"],
        max_num_batched_tokens=hw["max_num_batched_tokens"],
        enable_prefix_caching=True,
        enforce_eager=False,
        logprobs_mode="raw_logprobs",
    )

    def _encode_prefix_prompt(base_prompt_ids: list[int], adapted_prefix: str, max_allowed_prefix: int = 7000) -> list[int]:
        pref_ids = tokenizer(adapted_prefix, add_special_tokens=False).input_ids
        if len(base_prompt_ids) + len(pref_ids) > max_allowed_prefix:
            pref_ids = pref_ids[: max(64, max_allowed_prefix - len(base_prompt_ids))]
        return base_prompt_ids + pref_ids

    # Build ALL requests across all 6 endpoints and both replicates to execute cleanly in grouped warm batches!
    # Tag namespaces:
    #   0: err_cont_4096 (yields exact b=512, 2048, 4096 via post-hoc token slicing + exact recovery!)
    #      WAIT: slicing a 4096-token continuation at 512 and 2048 gives EXACT matched V(s, 512), V(s, 2048), V(s, 4096)
    #      with ZERO extra generation cost AND exact actual-token deltas!
    #   1: ckpt_p25_2048, 2: ckpt_p50_2048, 3: ckpt_p75_2048 (Commitment & Viability Dynamics & Termination continue)
    #   4: vstop_p25, 5: vstop_p50, 6: vstop_p75, 7: vstop_late_corr (Termination Competence V_stop with 64-tok cap)
    #   8: restart_4096 (Fresh restart V_restart(x, b) — sliced at 2048 and 4096!)
    #   9: shortcut_blocked_4096 (Strategy Accessibility 12-problem suite, 2 x K=8)
    batches: list[tuple[str, int, list[dict]]] = []

    def _add_batch(name: str, max_toks: int, reqs: list[dict]) -> None:
        if reqs:
            batches.append((name, max_toks, reqs))

    # Batch 1: Erroneous-prefix continuations up to max(elasticity_budgets)=4096 (gives 512, 2048, 4096!)
    err_reqs = []
    for rep in range(n_replicates):
        for i, (e, rp) in enumerate(zip(bank, bank_prompts, strict=True)):
            adapted = clean_prefix_text_for_model(
                e["erroneous_prefix"]["prefix_text"],
                source_family=e["prefix_source_family"],
                target_family=prompt_family,
            )
            pids = _encode_prefix_prompt(rp.token_ids, adapted)
            for k_i in range(k_per_rep):
                err_reqs.append(
                    {
                        "batch": "err_cont_4096",
                        "rep": rep,
                        "bank_index": i,
                        "canon_id": e["canon_id"],
                        "gold_answer": e["gold_answer"],
                        "prefix_source_model": e["prefix_source_model"],
                        "sample_index": k_i,
                        "seed": make_pilot_seed(seed, rep, i, k_i, tag_offset=0),
                        "prompt_token_ids": pids,
                        "is_vstop": False,
                    }
                )
    _add_batch("err_cont_4096", max(elasticity_budgets), err_reqs)

    # Batch 2: Trajectory checkpoints (25%, 50%, 75%) continuations up to 2048 tokens
    ckpt_reqs = []
    for f_idx, frac_label in enumerate(["p25", "p50", "p75"], start=1):
        for rep in range(n_replicates):
            for i, (e, rp) in enumerate(zip(bank, bank_prompts, strict=True)):
                sl = e["trajectory_checkpoints"]["slices"][frac_label]
                adapted = clean_prefix_text_for_model(
                    sl["prefix_text"],
                    source_family=e["prefix_source_family"],
                    target_family=prompt_family,
                )
                pids = _encode_prefix_prompt(rp.token_ids, adapted)
                for k_i in range(k_per_rep):
                    ckpt_reqs.append(
                        {
                            "batch": f"ckpt_{frac_label}_2048",
                            "frac_label": frac_label,
                            "rep": rep,
                            "bank_index": i,
                            "canon_id": e["canon_id"],
                            "gold_answer": e["gold_answer"],
                            "prefix_source_model": e["prefix_source_model"],
                            "sample_index": k_i,
                            "seed": make_pilot_seed(seed, rep, i, k_i, tag_offset=f_idx),
                            "prompt_token_ids": pids,
                            "is_vstop": False,
                        }
                    )
    _add_batch("ckpt_all_2048", 2048, ckpt_reqs)

    # Batch 3: Forced immediate answer extraction V_stop (64-token allowance) at p25, p50, p75 + late_correct
    vstop_reqs = []
    for f_idx, frac_label in enumerate(["p25", "p50", "p75"], start=4):
        for rep in range(n_replicates):
            for i, (e, rp) in enumerate(zip(bank, bank_prompts, strict=True)):
                sl = e["trajectory_checkpoints"]["slices"][frac_label]
                adapted = clean_prefix_text_for_model(
                    sl["prefix_text"],
                    source_family=e["prefix_source_family"],
                    target_family=prompt_family,
                )
                suffix = build_forced_stop_suffix(adapted, prompt_family)
                pids = _encode_prefix_prompt(rp.token_ids, adapted + suffix)
                for k_i in range(k_per_rep):
                    vstop_reqs.append(
                        {
                            "batch": f"vstop_{frac_label}",
                            "frac_label": frac_label,
                            "rep": rep,
                            "bank_index": i,
                            "canon_id": e["canon_id"],
                            "gold_answer": e["gold_answer"],
                            "prefix_source_model": e["prefix_source_model"],
                            "sample_index": k_i,
                            "seed": make_pilot_seed(seed, rep, i, k_i, tag_offset=f_idx),
                            "prompt_token_ids": pids,
                            "is_vstop": True,
                        }
                    )
    # Also late_correct V_stop + continue(2048) for overthinking test
    for rep in range(n_replicates):
        for i, (e, rp) in enumerate(zip(bank, bank_prompts, strict=True)):
            if not e.get("late_correct_prefix"):
                continue
            adapted = clean_prefix_text_for_model(
                e["late_correct_prefix"]["prefix_text"],
                source_family=e["prefix_source_family"],
                target_family=prompt_family,
            )
            suffix = build_forced_stop_suffix(adapted, prompt_family)
            pids = _encode_prefix_prompt(rp.token_ids, adapted + suffix)
            for k_i in range(k_per_rep):
                vstop_reqs.append(
                    {
                        "batch": "vstop_late_corr",
                        "frac_label": "late_corr",
                        "rep": rep,
                        "bank_index": i,
                        "canon_id": e["canon_id"],
                        "gold_answer": e["gold_answer"],
                        "prefix_source_model": e["prefix_source_model"],
                        "sample_index": k_i,
                        "seed": make_pilot_seed(seed, rep, i, k_i, tag_offset=7),
                        "prompt_token_ids": pids,
                        "is_vstop": True,
                    }
                )
    _add_batch("vstop_all_64", vstop_max_tokens, vstop_reqs)

    # Batch 4: Fresh restart V_restart(x, 4096) (sliced at 2048 and 4096)
    restart_reqs = []
    for rep in range(n_replicates):
        for i, (e, rp) in enumerate(zip(bank, bank_prompts, strict=True)):
            for k_i in range(k_per_rep):
                restart_reqs.append(
                    {
                        "batch": "restart_4096",
                        "rep": rep,
                        "bank_index": i,
                        "canon_id": e["canon_id"],
                        "gold_answer": e["gold_answer"],
                        "prefix_source_model": e["prefix_source_model"],
                        "sample_index": k_i,
                        "seed": make_pilot_seed(seed, rep, i, k_i, tag_offset=8),
                        "prompt_token_ids": list(rp.token_ids),
                        "is_vstop": False,
                    }
                )
    _add_batch("restart_4096", 4096, restart_reqs)

    # Batch 5: Shortcut-blocked 12-problem mini-suite (4096 cap, 2 x K=8)
    sb_reqs = []
    for rep in range(n_replicates):
        for i, (p, rp) in enumerate(zip(SHORTCUT_BLOCKED_SUITE, sb_prompts, strict=True)):
            for k_i in range(k_per_rep):
                sb_reqs.append(
                    {
                        "batch": "shortcut_blocked_4096",
                        "rep": rep,
                        "bank_index": i,
                        "canon_id": p["suite_id"],
                        "gold_answer": p["answer"],
                        "prefix_source_model": "authored_suite",
                        "sample_index": k_i,
                        "seed": make_pilot_seed(seed, rep, i, k_i, tag_offset=9),
                        "prompt_token_ids": list(rp.token_ids),
                        "is_vstop": False,
                    }
                )
    _add_batch("shortcut_blocked_4096", 4096, sb_reqs)

    # Execute all batches on ONE warm vLLM engine
    t_init = time.perf_counter()
    llm_kwargs = build_vllm_engine_kwargs(cfg_stub)
    print(
        f"[E0-E:{policy_tag}] Launching warm vLLM engine (max_num_seqs={hw['max_num_seqs']}, "
        f"gpu_mem={hw['gpu_memory_utilization']}, batches={[(b[0], len(b[2])) for b in batches]})",
        flush=True,
    )
    llm = LLM(**llm_kwargs)
    engine_init_s = time.perf_counter() - t_init

    all_records: list[dict] = []
    batch_profiles: dict[str, dict] = {}
    t_all = time.perf_counter()
    try:
        for bname, max_toks, reqs in batches:
            sampler = GPUSampler(interval_s=1.0)
            sampler.start()
            t0 = time.perf_counter()
            prompts_flat = [TokensPrompt(prompt_token_ids=r["prompt_token_ids"]) for r in reqs]
            params_flat = [
                SamplingParams(
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=int(top_k),
                    max_tokens=int(max_toks),
                    seed=int(r["seed"]),
                    stop_token_ids=stop_ids,
                    detokenize=False,
                )
                for r in reqs
            ]
            outputs = llm.generate(prompts_flat, params_flat, use_tqdm=True)
            wall_s = time.perf_counter() - t0
            gpu_stat = sampler.stop()

            gen_toks_total = 0
            for r, out in zip(reqs, outputs, strict=True):
                (comp,) = out.outputs
                resp_ids = list(comp.token_ids)
                gen_toks_total += len(resp_ids)
                raw_text = tokenizer.decode(resp_ids, skip_special_tokens=False)
                truncated = comp.finish_reason != "stop"

                if r["is_vstop"]:
                    wrapped = wrap_forced_stop_completion(raw_text)
                    # Note: for V_stop, even if 64 tokens hit length cap after closing "}", grade if balanced box exists!
                    has_close_brace = "}" in raw_text
                    ver = verify_response(
                        gold=r["gold_answer"],
                        response_text=wrapped,
                        truncated=(truncated and not has_close_brace),
                        timeout_seconds=10,
                    )
                    rec = {
                        **{k: v for k, v in r.items() if k != "prompt_token_ids"},
                        "response_tokens": len(resp_ids),
                        "finish_reason": comp.finish_reason,
                        "truncated": truncated,
                        "vstop_has_close_brace": has_close_brace,
                        "correct": bool(ver["correct"]),
                        "reward": float(ver["reward"]),
                        "extracted_answer": ver["extracted_answer"],
                        "parser_status": ver["parser_status"],
                        "raw_text_preview": raw_text[:240],
                    }
                else:
                    ver = verify_response(
                        gold=r["gold_answer"],
                        response_text=raw_text,
                        truncated=truncated,
                        timeout_seconds=10,
                    )
                    rec = {
                        **{k: v for k, v in r.items() if k != "prompt_token_ids"},
                        "response_tokens": len(resp_ids),
                        "finish_reason": comp.finish_reason,
                        "truncated": truncated,
                        "correct": bool(ver["correct"]),
                        "reward": float(ver["reward"]),
                        "extracted_answer": ver["extracted_answer"],
                        "parser_status": ver["parser_status"],
                        "raw_text_preview": raw_text[:240],
                    }
                    # Exact post-hoc budget slicing for elasticity (512, 2048, 4096) & restart (2048, 4096)
                    if r["batch"] == "err_cont_4096":
                        by_b = {}
                        for b_cap in elasticity_budgets:
                            if len(resp_ids) <= b_cap and not truncated:
                                by_b[str(b_cap)] = {
                                    "correct": bool(ver["correct"]),
                                    "actual_tokens": len(resp_ids),
                                    "truncated": False,
                                }
                            else:
                                by_b[str(b_cap)] = {
                                    "correct": False,
                                    "actual_tokens": min(len(resp_ids), b_cap),
                                    "truncated": True,
                                }
                        rec["by_budget"] = by_b
                    elif r["batch"] == "restart_4096":
                        rec["correct_at_2048"] = bool(ver["correct"]) if (len(resp_ids) <= 2048 and not truncated) else False
                        rec["tokens_at_2048"] = min(len(resp_ids), 2048)

                all_records.append(rec)

            tok_s = gen_toks_total / max(wall_s, 1e-6)
            batch_profiles[bname] = {
                "n_requests": len(reqs),
                "max_tokens": max_toks,
                "gen_tokens_total": gen_toks_total,
                "wall_clock_s": round(wall_s, 2),
                "aggregate_gen_tok_s": round(tok_s, 1),
                "gpu": gpu_stat,
            }
            print(
                f"[E0-E:{policy_tag}:{bname}] {len(reqs)} reqs, {gen_toks_total:,} tok in {wall_s:.1f}s "
                f"({tok_s:.0f} tok/s), peak VRAM={gpu_stat.get('peak_vram_mb')} MB",
                flush=True,
            )
    finally:
        shutdown_vllm_engine(llm)

    total_wall_s = time.perf_counter() - t_all
    total_gen_tokens = sum(p["gen_tokens_total"] for p in batch_profiles.values())

    # Persist per-replicate JSONLs & policy metadata
    for rep in range(n_replicates):
        rpath = pol_dir / f"continuations_rep{rep + 1}.jsonl"
        with rpath.open("w") as sink:
            for rec in all_records:
                if rec["rep"] == rep:
                    sink.write(json.dumps(rec, ensure_ascii=False) + "\n")

    pol_meta = {
        "policy_tag": policy_tag,
        "model_checkpoint": model_checkpoint,
        "model_revision": model_rev,
        "prompt_family": prompt_family,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "k_per_rep": k_per_rep,
        "n_replicates": n_replicates,
        "engine_init_s": round(engine_init_s, 2),
        "total_wall_clock_s": round(total_wall_s, 2),
        "total_gen_tokens": total_gen_tokens,
        "batch_profiles": batch_profiles,
        "environment": collect_environment(),
    }
    (pol_dir / "policy_profile.json").write_text(json.dumps(pol_meta, indent=2) + "\n")
    return pol_meta


def _summarize_single_policy_endpoints(pol_dir: Path, bank: list[dict], policy_tag: str) -> dict:
    """Compute all 6 candidate endpoint metrics, variance decomposition, and Rep1 vs Rep2 reproducibility."""
    meta = json.loads((pol_dir / "policy_profile.json").read_text())
    rep_records: dict[int, list[dict]] = {}
    for rep in (0, 1):
        p = pol_dir / f"continuations_rep{rep + 1}.jsonl"
        rep_records[rep] = [json.loads(l) for l in p.open() if l.strip()]
    all_recs = rep_records[0] + rep_records[1]
    k_rep = int(meta["k_per_rep"])
    bank_by_idx = {e["bank_index"]: e for e in bank}
    n_bank = len(bank)

    def _by_bank(recs: list[dict], batch_name: str) -> dict[int, list[dict]]:
        out: dict[int, list[dict]] = collections.defaultdict(list)
        for r in recs:
            if r["batch"] == batch_name:
                out[int(r["bank_index"])].append(r)
        return out

    # --- Endpoint 1: Recovery Competence V(s_err, b=4096) (and own-source vs cross-source) ---
    err_r1 = _by_bank(rep_records[0], "err_cont_4096")
    err_r2 = _by_bank(rep_records[1], "err_cont_4096")
    err_all = _by_bank(all_recs, "err_cont_4096")

    rec_v4k_all = [statistics.mean(float(x["correct"]) for x in err_all[i]) for i in range(n_bank)]
    rec_v4k_r1 = [statistics.mean(float(x["correct"]) for x in err_r1[i]) for i in range(n_bank)]
    rec_v4k_r2 = [statistics.mean(float(x["correct"]) for x in err_r2[i]) for i in range(n_bank)]
    err_trunc_4k = statistics.mean(float(x["truncated"]) for i in range(n_bank) for x in err_all[i])

    # Own-source vs cross-source split (matching prefix_source_model prefix against policy_tag family)
    own_idx = [
        i
        for i in range(n_bank)
        if bank_by_idx[i]["prefix_source_model"] in policy_tag or policy_tag in bank_by_idx[i]["prefix_source_model"]
    ]
    cross_idx = [i for i in range(n_bank) if i not in own_idx]
    own_v4k = statistics.mean(rec_v4k_all[i] for i in own_idx) if own_idx else None
    cross_v4k = statistics.mean(rec_v4k_all[i] for i in cross_idx) if cross_idx else None

    # --- Endpoint 2: Reasoning Elasticity (512 -> 2048 -> 4096, nominal & actual tokens) ---
    def _budget_rates(grouped: dict[int, list[dict]], b_str: str) -> tuple[list[float], list[float]]:
        vs, ls = [], []
        for i in range(n_bank):
            vs.append(statistics.mean(float(x["by_budget"][b_str]["correct"]) for x in grouped[i]))
            ls.append(statistics.mean(float(x["by_budget"][b_str]["actual_tokens"]) for x in grouped[i]))
        return vs, ls

    v512_all, l512_all = _budget_rates(err_all, "512")
    v2048_all, l2048_all = _budget_rates(err_all, "2048")
    v4096_all, l4096_all = _budget_rates(err_all, "4096")
    v512_r1, _ = _budget_rates(err_r1, "512")
    v4096_r1, _ = _budget_rates(err_r1, "4096")
    v512_r2, _ = _budget_rates(err_r2, "512")
    v4096_r2, _ = _budget_rates(err_r2, "4096")

    dv_512_4096_all = [v4096_all[i] - v512_all[i] for i in range(n_bank)]
    dv_512_4096_r1 = [v4096_r1[i] - v512_r1[i] for i in range(n_bank)]
    dv_512_4096_r2 = [v4096_r2[i] - v512_r2[i] for i in range(n_bank)]
    el_512_2048 = compute_elasticity_metrics(
        statistics.mean(v512_all), statistics.mean(v2048_all), 512, 2048,
        statistics.mean(l512_all), statistics.mean(l2048_all),
    )
    el_2048_4096 = compute_elasticity_metrics(
        statistics.mean(v2048_all), statistics.mean(v4096_all), 2048, 4096,
        statistics.mean(l2048_all), statistics.mean(l4096_all),
    )
    el_512_4096 = compute_elasticity_metrics(
        statistics.mean(v512_all), statistics.mean(v4096_all), 512, 4096,
        statistics.mean(l512_all), statistics.mean(l4096_all),
    )

    # --- Endpoint 3: Termination Competence (U_continue = V_cont(2048) - V_stop at p50 & p75, plus artifact rate) ---
    c50_all = _by_bank(all_recs, "ckpt_p50_2048")
    c75_all = _by_bank(all_recs, "ckpt_p75_2048")
    s50_all = _by_bank(all_recs, "vstop_p50")
    s75_all = _by_bank(all_recs, "vstop_p75")
    c50_r1, c50_r2 = _by_bank(rep_records[0], "ckpt_p50_2048"), _by_bank(rep_records[1], "ckpt_p50_2048")
    s50_r1, s50_r2 = _by_bank(rep_records[0], "vstop_p50"), _by_bank(rep_records[1], "vstop_p50")

    u50_all = [
        statistics.mean(float(x["correct"]) for x in c50_all[i])
        - statistics.mean(float(x["correct"]) for x in s50_all[i])
        for i in range(n_bank)
    ]
    u50_r1 = [
        statistics.mean(float(x["correct"]) for x in c50_r1[i])
        - statistics.mean(float(x["correct"]) for x in s50_r1[i])
        for i in range(n_bank)
    ]
    u50_r2 = [
        statistics.mean(float(x["correct"]) for x in c50_r2[i])
        - statistics.mean(float(x["correct"]) for x in s50_r2[i])
        for i in range(n_bank)
    ]
    u75_all = [
        statistics.mean(float(x["correct"]) for x in c75_all[i])
        - statistics.mean(float(x["correct"]) for x in s75_all[i])
        for i in range(n_bank)
    ]
    vstop_recs = [r for r in all_recs if r["is_vstop"]]
    vstop_clean_brace_rate = statistics.mean(float(r.get("vstop_has_close_brace", False)) for r in vstop_recs)
    vstop_graded_rate = statistics.mean(float(r.get("parser_status") == "graded") for r in vstop_recs)

    # --- Endpoint 4: Strategy Accessibility (12-problem shortcut-blocked suite + distinct-answer access on restarts) ---
    sb_all = _by_bank(all_recs, "shortcut_blocked_4096")
    sb_r1 = _by_bank(rep_records[0], "shortcut_blocked_4096")
    sb_r2 = _by_bank(rep_records[1], "shortcut_blocked_4096")
    n_sb = len(SHORTCUT_BLOCKED_SUITE)
    sb_acc_all = [statistics.mean(float(x["correct"]) for x in sb_all[i]) for i in range(n_sb)]
    sb_acc_r1 = [statistics.mean(float(x["correct"]) for x in sb_r1[i]) for i in range(n_sb)]
    sb_acc_r2 = [statistics.mean(float(x["correct"]) for x in sb_r2[i]) for i in range(n_sb)]
    rst_all = _by_bank(all_recs, "restart_4096")
    distinct_ans_restart = [
        len({str(x["extracted_answer"]).strip() for x in rst_all[i] if x.get("extracted_answer")})
        for i in range(n_bank)
    ]

    # --- Endpoint 5: Trajectory Commitment (V_cont(p50, 2048) - V_restart(2048), plus p25/p50/p75 lock-in) ---
    c25_all = _by_bank(all_recs, "ckpt_p25_2048")
    rst_r1 = _by_bank(rep_records[0], "restart_4096")
    rst_r2 = _by_bank(rep_records[1], "restart_4096")
    v_rst_2k_all = [statistics.mean(float(x["correct_at_2048"]) for x in rst_all[i]) for i in range(n_bank)]
    v_rst_4k_all = [statistics.mean(float(x["correct"]) for x in rst_all[i]) for i in range(n_bank)]
    v_c25_all = [statistics.mean(float(x["correct"]) for x in c25_all[i]) for i in range(n_bank)]
    v_c50_all = [statistics.mean(float(x["correct"]) for x in c50_all[i]) for i in range(n_bank)]
    v_c75_all = [statistics.mean(float(x["correct"]) for x in c75_all[i]) for i in range(n_bank)]

    cont_minus_rst_all = [v_c50_all[i] - v_rst_2k_all[i] for i in range(n_bank)]
    cont_minus_rst_r1 = [
        statistics.mean(float(x["correct"]) for x in c50_r1[i])
        - statistics.mean(float(x["correct_at_2048"]) for x in rst_r1[i])
        for i in range(n_bank)
    ]
    cont_minus_rst_r2 = [
        statistics.mean(float(x["correct"]) for x in c50_r2[i])
        - statistics.mean(float(x["correct_at_2048"]) for x in rst_r2[i])
        for i in range(n_bank)
    ]

    # --- Endpoint 6: Viability Dynamics (increment variance, drift, & confirmation-replicate rebound survival!) ---
    c25_r1, c25_r2 = _by_bank(rep_records[0], "ckpt_p25_2048"), _by_bank(rep_records[1], "ckpt_p25_2048")
    c75_r1, c75_r2 = _by_bank(rep_records[0], "ckpt_p75_2048"), _by_bank(rep_records[1], "ckpt_p75_2048")
    inc_25_50_all = [v_c50_all[i] - v_c25_all[i] for i in range(n_bank)]
    inc_50_75_all = [v_c75_all[i] - v_c50_all[i] for i in range(n_bank)]
    abs_inc_all = [0.5 * (abs(inc_25_50_all[i]) + abs(inc_50_75_all[i])) for i in range(n_bank)]
    abs_inc_r1 = [
        0.5
        * (
            abs(statistics.mean(float(x["correct"]) for x in c50_r1[i]) - statistics.mean(float(x["correct"]) for x in c25_r1[i]))
            + abs(statistics.mean(float(x["correct"]) for x in c75_r1[i]) - statistics.mean(float(x["correct"]) for x in c50_r1[i]))
        )
        for i in range(n_bank)
    ]
    abs_inc_r2 = [
        0.5
        * (
            abs(statistics.mean(float(x["correct"]) for x in c50_r2[i]) - statistics.mean(float(x["correct"]) for x in c25_r2[i]))
            + abs(statistics.mean(float(x["correct"]) for x in c75_r2[i]) - statistics.mean(float(x["correct"]) for x in c50_r2[i]))
        )
        for i in range(n_bank)
    ]
    # Rebound survival: detected in Rep 1 as Delta V >= +0.25 -> does Rep 2 also show Delta V > 0.0?
    rebounds_r1 = 0
    rebounds_survived_r2 = 0
    for i in range(n_bank):
        d1_a = statistics.mean(float(x["correct"]) for x in c50_r1[i]) - statistics.mean(float(x["correct"]) for x in c25_r1[i])
        d2_a = statistics.mean(float(x["correct"]) for x in c50_r2[i]) - statistics.mean(float(x["correct"]) for x in c25_r2[i])
        d1_b = statistics.mean(float(x["correct"]) for x in c75_r1[i]) - statistics.mean(float(x["correct"]) for x in c50_r1[i])
        d2_b = statistics.mean(float(x["correct"]) for x in c75_r2[i]) - statistics.mean(float(x["correct"]) for x in c50_r2[i])
        for d1, d2 in ((d1_a, d2_a), (d1_b, d2_b)):
            if d1 >= 0.25:
                rebounds_r1 += 1
                if d2 > 0.0:
                    rebounds_survived_r2 += 1

    def _dynamic_range(vals: list[float]) -> dict:
        return {
            "mean": round(statistics.mean(vals), 4),
            "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
            "floor_le_0.05_frac": round(sum(1 for v in vals if v <= 0.05) / max(len(vals), 1), 4),
            "ceiling_ge_0.95_frac": round(sum(1 for v in vals if v >= 0.95) / max(len(vals), 1), 4),
        }

    return {
        "policy_tag": policy_tag,
        "compute": {
            "total_wall_clock_s": meta["total_wall_clock_s"],
            "total_gen_tokens": meta["total_gen_tokens"],
            "projected_10_ckpt_wall_min": round(10.0 * meta["total_wall_clock_s"] / 60.0, 1),
        },
        "vectors": {
            "ep1_recovery_4k": rec_v4k_all,
            "ep2_elasticity_dv_512_4096": dv_512_4096_all,
            "ep3_termination_u50": u50_all,
            "ep4_shortcut_acc": sb_acc_all,
            "ep5_commitment_cont_minus_rst": cont_minus_rst_all,
            "ep6_viability_abs_inc": abs_inc_all,
        },
        "endpoints": {
            "1_recovery_competence": {
                "mean_v_4096": round(statistics.mean(rec_v4k_all), 4),
                "own_source_mean_v_4096": round(own_v4k, 4) if own_v4k is not None else None,
                "cross_source_mean_v_4096": round(cross_v4k, 4) if cross_v4k is not None else None,
                "truncation_rate_at_4096": round(err_trunc_4k, 4),
                "dynamic_range": _dynamic_range(rec_v4k_all),
                "variance_decomp": compute_variance_decomposition(rec_v4k_all, k_rep * 2),
                "reproducibility_rep1_vs_rep2": compute_reproducibility(rec_v4k_r1, rec_v4k_r2),
            },
            "2_reasoning_elasticity": {
                "v_512": round(statistics.mean(v512_all), 4),
                "v_2048": round(statistics.mean(v2048_all), 4),
                "v_4096": round(statistics.mean(v4096_all), 4),
                "elasticity_512_to_2048": el_512_2048,
                "elasticity_2048_to_4096": el_2048_4096,
                "elasticity_512_to_4096": el_512_4096,
                "dynamic_range_dv": _dynamic_range(dv_512_4096_all),
                "reproducibility_rep1_vs_rep2": compute_reproducibility(dv_512_4096_r1, dv_512_4096_r2),
            },
            "3_termination_competence": {
                "mean_u_continue_p50": round(statistics.mean(u50_all), 4),
                "mean_u_continue_p75": round(statistics.mean(u75_all), 4),
                "mean_v_stop_p50": round(statistics.mean(statistics.mean(float(x["correct"]) for x in s50_all[i]) for i in range(n_bank)), 4),
                "mean_v_stop_p75": round(statistics.mean(statistics.mean(float(x["correct"]) for x in s75_all[i]) for i in range(n_bank)), 4),
                "vstop_close_brace_rate": round(vstop_clean_brace_rate, 4),
                "vstop_graded_rate": round(vstop_graded_rate, 4),
                "dynamic_range_u50": _dynamic_range(u50_all),
                "reproducibility_rep1_vs_rep2": compute_reproducibility(u50_r1, u50_r2),
            },
            "4_strategy_accessibility": {
                "shortcut_suite_mean_acc": round(statistics.mean(sb_acc_all), 4),
                "mean_distinct_answers_restart": round(statistics.mean(distinct_ans_restart), 2),
                "dynamic_range_suite": _dynamic_range(sb_acc_all),
                "variance_decomp_suite": compute_variance_decomposition(sb_acc_all, k_rep * 2),
                "reproducibility_rep1_vs_rep2": compute_reproducibility(sb_acc_r1, sb_acc_r2),
            },
            "5_trajectory_commitment": {
                "v_p25": round(statistics.mean(v_c25_all), 4),
                "v_p50": round(statistics.mean(v_c50_all), 4),
                "v_p75": round(statistics.mean(v_c75_all), 4),
                "v_restart_2048": round(statistics.mean(v_rst_2k_all), 4),
                "v_restart_4096": round(statistics.mean(v_rst_4k_all), 4),
                "mean_cont_minus_restart_2048": round(statistics.mean(cont_minus_rst_all), 4),
                "dynamic_range_cont_minus_rst": _dynamic_range(cont_minus_rst_all),
                "reproducibility_rep1_vs_rep2": compute_reproducibility(cont_minus_rst_r1, cont_minus_rst_r2),
            },
            "6_viability_dynamics": {
                "mean_inc_25_50": round(statistics.mean(inc_25_50_all), 4),
                "mean_inc_50_75": round(statistics.mean(inc_50_75_all), 4),
                "mean_abs_inc": round(statistics.mean(abs_inc_all), 4),
                "rebounds_detected_rep1": rebounds_r1,
                "rebounds_survived_rep2": rebounds_survived_r2,
                "rebound_survival_rate": round(rebounds_survived_r2 / max(rebounds_r1, 1), 4),
                "dynamic_range_abs_inc": _dynamic_range(abs_inc_all),
                "reproducibility_rep1_vs_rep2": compute_reproducibility(abs_inc_r1, abs_inc_r2),
            },
        },
    }


def analyze_endpoint_pilot(output_root: Path) -> dict:
    """Aggregate all evaluated policies, compute paired discriminative SNR, and write comparison report."""
    bank = [json.loads(l) for l in (output_root / "frozen_prefix_bank.jsonl").open() if l.strip()]
    pol_dirs = sorted(p for p in (output_root / "policies").iterdir() if (p / "policy_profile.json").exists())
    summaries = {p.name: _summarize_single_policy_endpoints(p, bank, p.name) for p in pol_dirs}

    # Pairwise discriminative sensitivity (problem-cluster paired bootstrap 95% CI & SNR)
    pol_names = sorted(summaries.keys())
    pairwise: dict[str, dict] = {}
    for i in range(len(pol_names)):
        for j in range(i + 1, len(pol_names)):
            pa, pb = pol_names[i], pol_names[j]
            pair_key = f"{pb}_minus_{pa}"
            pair_out = {}
            for vec_key in summaries[pa]["vectors"]:
                va = summaries[pa]["vectors"][vec_key]
                vb = summaries[pb]["vectors"][vec_key]
                diffs = [b - a for a, b in zip(va, vb, strict=True)]
                mean_d = statistics.mean(diffs)
                sd_d = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
                se_d = sd_d / math.sqrt(len(diffs)) if diffs else 0.0
                snr = abs(mean_d) / se_d if se_d > 1e-12 else 0.0
                lo, hi = paired_bootstrap_ci(diffs, n_resamples=5000, alpha=0.05, seed=42)
                pair_out[vec_key] = {
                    "mean_diff": round(mean_d, 4),
                    "cluster_se": round(se_d, 4),
                    "snr_abs_t": round(snr, 2),
                    "ci95": [round(lo, 4), round(hi, 4)],
                    "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
                }
            pairwise[pair_key] = pair_out

    result = {
        "n_bank_problems": len(bank),
        "policies": {k: {kk: vv for kk, vv in v.items() if kk != "vectors"} for k, v in summaries.items()},
        "pairwise_discriminative_sensitivity": pairwise,
    }
    (output_root / "endpoint_comparison_matrix.json").write_text(json.dumps(result, indent=2) + "\n")

    lines = [
        "# Track 4 (E0-E) — Six-Endpoint Feasibility & Discriminative Sensitivity Pilot Report",
        "",
        f"- **Frozen Prefix Bank:** `{len(bank)}` independent problems (50/50 source-balanced), `2 × K = 8` independent replicate seeds (`16` samples/state).",
        f"- **Policies Evaluated:** `{', '.join(pol_names)}`",
        "",
        "## 1. Per-Policy Summary Across All 6 Candidate Endpoints",
        "",
        "| Policy | Ep1 Recovery `V(4K)` (Own/Cross, r) | Ep2 Elasticity `dV(512→4K)` (per 1K act, r) | Ep3 Term `U(p50)` (`V_stop` graded%, r) | Ep4 Shortcut Suite (r) | Ep5 Commit `Cont-Rst` (r) | Ep6 Viab `|dV|` (Reb Surv%, r) | Wall (s) / 10-ckpt (m) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for pname in pol_names:
        s = summaries[pname]
        e = s["endpoints"]
        e1 = e["1_recovery_competence"]
        e2 = e["2_reasoning_elasticity"]
        e3 = e["3_termination_competence"]
        e4 = e["4_strategy_accessibility"]
        e5 = e["5_trajectory_commitment"]
        e6 = e["6_viability_dynamics"]
        oc = f"{e1['own_source_mean_v_4096']}/{e1['cross_source_mean_v_4096']}"
        lines.append(
            f"| `{pname}` | {e1['mean_v_4096']*100:.1f}% ({oc}, r={e1['reproducibility_rep1_vs_rep2']['pearson_r']:.2f}) | "
            f"{e2['elasticity_512_to_4096']['delta_v']*100:+.1f}pp ({e2['elasticity_512_to_4096']['elasticity_per_1k_actual_tok']*100:+.1f}pp/1K, r={e2['reproducibility_rep1_vs_rep2']['pearson_r']:.2f}) | "
            f"{e3['mean_u_continue_p50']*100:+.1f}pp ({e3['vstop_graded_rate']*100:.0f}%, r={e3['reproducibility_rep1_vs_rep2']['pearson_r']:.2f}) | "
            f"{e4['shortcut_suite_mean_acc']*100:.1f}% (r={e4['reproducibility_rep1_vs_rep2']['pearson_r']:.2f}) | "
            f"{e5['mean_cont_minus_restart_2048']*100:+.1f}pp (r={e5['reproducibility_rep1_vs_rep2']['pearson_r']:.2f}) | "
            f"{e6['mean_abs_inc']*100:.1f}pp ({e6['rebound_survival_rate']*100:.0f}%, r={e6['reproducibility_rep1_vs_rep2']['pearson_r']:.2f}) | "
            f"{s['compute']['total_wall_clock_s']:.0f}s / {s['compute']['projected_10_ckpt_wall_min']:.1f}m |"
        )

    lines.extend(["", "## 2. Pairwise Discriminative Sensitivity (Problem-Cluster Bootstrap 95% CIs & SNR)", ""])
    for pair_key, pdata in pairwise.items():
        lines.append(f"### `{pair_key}`")
        lines.append("| Endpoint | Mean Diff | Cluster SE | SNR (|t|) | 95% CI | Excludes 0 |")
        lines.append("|---|---:|---:|---:|---|---|")
        for ek, ed in pdata.items():
            lines.append(
                f"| `{ek}` | {ed['mean_diff']*100:+.2f}pp | {ed['cluster_se']*100:.2f}pp | "
                f"{ed['snr_abs_t']:.2f} | [{ed['ci95'][0]*100:+.2f}, {ed['ci95'][1]*100:+.2f}]pp | {ed['ci_excludes_zero']} |"
            )
        lines.append("")

    (output_root / "report.md").write_text("\n".join(lines) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Track 4 (E0-E) 6-Endpoint Feasibility Pilot.")
    ap.add_argument("--verify-suite", action="store_true")
    ap.add_argument("--build-bank", action="store_true")
    ap.add_argument("--run-pilot", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--output-root", default="outputs/rlvr/e0e/e0e_endpoint_pilot_v1")
    ap.add_argument("--source-dir", default="/workspace/data/source")
    ap.add_argument("--gate0-dir", default="/workspace/data/gate0-final")
    ap.add_argument("--source-a-trajs", default="")
    ap.add_argument("--source-a-tag", default="")
    ap.add_argument("--source-a-family", default="deepseek_r1")
    ap.add_argument("--source-b-trajs", default="")
    ap.add_argument("--source-b-tag", default="")
    ap.add_argument("--source-b-family", default="qwen3_thinking")
    ap.add_argument("--tokenizer-a-dir", default="/workspace/data/models/DeepSeek-R1-Distill-Qwen-1.5B")
    ap.add_argument("--tokenizer-b-dir", default="/workspace/data/models/Qwen3-1.7B")
    ap.add_argument("--n-problems", type=int, default=40)
    ap.add_argument("--policy-tag", default="")
    ap.add_argument("--model-checkpoint", default="")
    ap.add_argument("--model-local-dir", default="")
    ap.add_argument("--prompt-family", default="qwen3_thinking")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=-1)
    ap.add_argument("--k-per-rep", type=int, default=8)
    ap.add_argument("--gpu-memory-utilization", type=float, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=None)
    ap.add_argument("--max-num-batched-tokens", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    repo_dir = Path(__file__).resolve().parent.parent
    out_root = Path(args.output_root)
    if not out_root.is_absolute():
        out_root = repo_dir / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    if args.verify_suite:
        res = verify_shortcut_suite_zero_leakage(Path(args.source_dir), Path(args.gate0_dir))
        (out_root / "shortcut_suite_leakage_audit.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2), flush=True)
        if not res["verified_zero_leakage"]:
            raise SystemExit("Shortcut-blocked suite failed zero-leakage check!")

    if args.build_bank:
        meta = build_frozen_prefix_bank(
            source_a_trajs_path=Path(args.source_a_trajs),
            source_a_tag=args.source_a_tag,
            source_a_family=args.source_a_family,
            source_b_trajs_path=Path(args.source_b_trajs),
            source_b_tag=args.source_b_tag,
            source_b_family=args.source_b_family,
            tokenizer_a_dir=Path(args.tokenizer_a_dir),
            tokenizer_b_dir=Path(args.tokenizer_b_dir),
            output_root=out_root,
            n_problems_total=args.n_problems,
            seed=args.seed,
        )
        print(json.dumps(meta, indent=2), flush=True)

    if args.run_pilot:
        run_endpoint_pilot_for_policy(
            repo_dir=repo_dir,
            bank_path=out_root / "frozen_prefix_bank.jsonl",
            output_root=out_root,
            policy_tag=args.policy_tag,
            model_checkpoint=args.model_checkpoint,
            model_local_dir=args.model_local_dir,
            prompt_family=args.prompt_family,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            k_per_rep=args.k_per_rep,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            seed=args.seed,
        )

    if args.analyze:
        analyze_endpoint_pilot(out_root)


if __name__ == "__main__":
    main()
