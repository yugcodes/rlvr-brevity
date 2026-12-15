"""Track 6 (E0-G) Empirical Validation of Three Evaluation Corrections.

Implements and empirically validates:
1. Correction 1 — Common Prefix Bank:
   Curated exclusively from unmodified ``DeepSeek-R1-Distill-Qwen-1.5B`` (``T=0.80, top_p=1.00``)
   on a single consistent, decontaminated problem distribution (Track 5 ``math_deepscaler_64``).
   Compares ``DeepSeek T=0.80, p=1.00`` vs ``Qwen3-1.7B Non-Thinking T=0.60`` with explicit
   prefix-source bias accounting.
2. Correction 2 — Multi-Horizon Termination Competence (2K / 4K / 6K + Progressive 8K / 10K / 12K):
   Evaluates 2K, 4K, and 6K via validated single-pass post-hoc slicing, then progressively extends
   unfinished trajectories to 8K, 10K, and 12K via validated prefix resumption governed by
   pre-registered stopping criteria. Decomposes outcomes into successful completion, incorrect
   completion, budget starvation, and post-solution overthinking; stratifies by forced-stop
   viability ``V_stop`` (high >=0.75, uncertain, low <=0.25); reports actual token consumption
   and cost-adjusted continuation utility ``Delta Q(b; c)``.
3. Correction 3 — Multi-Budget Reasoning Elasticity (512 / 1K / 2K / 4K / 6K + 8K / 10K / 12K):
   Retains 512 explicitly as a diagnostic anchor while reporting full recovery-budget curves,
   raw elasticity, residual elasticity ``Delta V / (1 - V(b1))``, actual-token elasticity
   ``Delta V / Delta L_actual``, truncation & voluntary-stop rates, floor/ceiling fractions,
   test-retest reproducibility (2 x K=8 disjoint replicates), and cross-policy SNR.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from rlvr._utils.grading import last_boxed

from .budget import _CONCLUSION_PATTERNS
from .config import E0AConfig, collect_environment, resolve_git_revision, resolve_model_revision
from .diagnostics import paired_bootstrap_ci
from .e0e_endpoints import (
    build_forced_stop_suffix,
    clean_prefix_text_for_model,
    compute_reproducibility,
    compute_variance_decomposition,
    make_pilot_seed,
    wrap_forced_stop_completion,
)
from .inference import GPUSampler, build_vllm_engine_kwargs, shutdown_vllm_engine
from .prompting import render_and_verify_prompt, resolve_e0a_stop_tokens, verify_stop_token_ids
from .verifier import verify_response

INITIAL_BUDGETS = (512, 1024, 2048, 4096, 6144)
PROGRESSIVE_EXTENSION_STAGES = (8192, 10240, 12288)
COST_GRID_PER_1K = (0.0, 0.01, 0.025, 0.05)


@dataclass(frozen=True)
class ExtensionStoppingCriteria:
    """Pre-registered stopping criteria for progressive continuation extensions beyond 6,144 tokens."""

    initial_cap: int = 6144
    stage_increment: int = 2048
    max_full_extension_cap: int = 12288
    min_remaining_truncation_trigger: float = 0.15
    min_prev_stage_gain_pp: float = 1.5
    min_prev_stage_yield_per_1m_tok: float = 20.0
    subset_extension_cap: int = 14336
    subset_sampling_fraction: float = 0.50


def decide_extension_stage(
    *,
    remaining_trunc_rate: float,
    prev_stage_gain_pp: float | None,
    prev_stage_yield_per_1m: float | None,
    current_cap: int,
    criteria: ExtensionStoppingCriteria,
) -> dict:
    """Apply pre-registered stopping criteria deterministically before running the next extension stage."""
    if current_cap >= criteria.max_full_extension_cap:
        return {
            "should_extend": False,
            "reason": "reached_max_full_extension_cap",
            "remaining_trunc_rate": round(remaining_trunc_rate, 5),
            "prev_stage_gain_pp": None if prev_stage_gain_pp is None else round(prev_stage_gain_pp, 3),
            "prev_stage_yield_per_1m": None if prev_stage_yield_per_1m is None else round(prev_stage_yield_per_1m, 2),
        }
    trunc_trigger = remaining_trunc_rate > criteria.min_remaining_truncation_trigger
    gain_trigger = (prev_stage_gain_pp is not None) and (prev_stage_gain_pp >= criteria.min_prev_stage_gain_pp)
    yield_trigger = (prev_stage_yield_per_1m is not None) and (
        prev_stage_yield_per_1m >= criteria.min_prev_stage_yield_per_1m_tok
    )
    should = bool(trunc_trigger or gain_trigger or yield_trigger)
    reasons = []
    if trunc_trigger:
        reasons.append(f"trunc={remaining_trunc_rate*100:.1f}%>{criteria.min_remaining_truncation_trigger*100:.0f}%")
    if gain_trigger:
        reasons.append(f"gain={prev_stage_gain_pp:.2f}pp>={criteria.min_prev_stage_gain_pp:.1f}pp")
    if yield_trigger:
        reasons.append(f"yield={prev_stage_yield_per_1m:.1f}>={criteria.min_prev_stage_yield_per_1m_tok:.0f}/1M")
    if not should:
        reasons.append("below_all_pre_registered_thresholds")
    return {
        "should_extend": should,
        "reason": "; ".join(reasons),
        "remaining_trunc_rate": round(remaining_trunc_rate, 5),
        "prev_stage_gain_pp": None if prev_stage_gain_pp is None else round(prev_stage_gain_pp, 3),
        "prev_stage_yield_per_1m": None if prev_stage_yield_per_1m is None else round(prev_stage_yield_per_1m, 2),
    }


def slice_trajectory_at_budget(rec: dict, budget: int) -> dict:
    """Exact cap-independent post-hoc slicing of a trajectory at continuation budget ``budget``.

    A trajectory generated up to ``generated_cap >= budget`` terminates voluntarily within ``budget``
    iff ``(not rec["truncated"]) and (rec["response_tokens"] <= budget)``; otherwise it hits ``budget``
    as truncated (``correct=False, actual_tokens=budget``).
    """
    n_tok = int(rec["response_tokens"])
    finished = (not bool(rec["truncated"])) and (n_tok <= budget)
    return {
        "budget": int(budget),
        "correct": bool(rec["correct"]) if finished else False,
        "truncated": not finished,
        "voluntary_stop": finished,
        "actual_tokens": n_tok if finished else int(budget),
    }


def _answer_appeared_in_text(gold_answer: str, text: str) -> bool:
    """Check whether the verified gold answer already appeared as a boxed or explicit conclusion in text."""
    cands: list[str] = []
    b = last_boxed(text)
    if b:
        cands.append(b)
    for pat in _CONCLUSION_PATTERNS:
        for m in pat.finditer(text):
            val = m.group(1).strip()
            if val and val not in cands:
                cands.append(val)
    for c in cands[:8]:
        v = verify_response(gold=gold_answer, response_text=f"\\boxed{{{c}}}", truncated=False, timeout_seconds=3)
        if v["correct"]:
            return True
    return False


# ---------------------------------------------------------------------------
# Correction 1: Common Unmodified DeepSeek Prefix Bank (Single Distribution)
# ---------------------------------------------------------------------------

def build_common_deepseek_prefix_bank(
    *,
    source_manifest_path: Path,
    source_trajs_path: Path,
    source_token_dir: Path,
    tokenizer_dir: Path,
    output_root: Path,
    n_problems: int = 40,
    max_prefix_tokens: int = 3072,
    seed: int = 42,
) -> dict:
    """Build a 40-problem common prefix bank exclusively from unmodified DeepSeek-R1-1.5B on one distribution."""
    output_root.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))

    manifest_by_cid = {json.loads(l)["canon_id"]: json.loads(l) for l in source_manifest_path.open() if l.strip()}
    by_cid: dict[str, list[dict]] = collections.defaultdict(list)
    for line in source_trajs_path.open():
        if line.strip():
            r = json.loads(line)
            by_cid[str(r["canon_id"])].append(r)

    def _load_resp_ids(req_id: str) -> list[int]:
        npz_path = source_token_dir / f"{req_id}.npz"
        with np.load(npz_path) as data:
            return [int(x) for x in data["response_token_ids"].tolist()]

    def _slice_ids(resp_ids: list[int], frac: float) -> tuple[list[int], str]:
        if not resp_ids:
            return [], ""
        raw_cut = int(round(len(resp_ids) * frac))
        cut = max(64, min(len(resp_ids) - 1, min(raw_cut, max_prefix_tokens)))
        sub = resp_ids[:cut]
        return sub, tok.decode(sub, skip_special_tokens=False)

    # Categorize problems by baseline solvability & availability of genuine wrong/truncated traces
    with_wrong: list[tuple[str, list[dict], float]] = []
    all_correct_only: list[tuple[str, list[dict], float]] = []
    for cid in sorted(by_cid.keys()):
        grp = by_cid[cid]
        if cid not in manifest_by_cid or len(grp) < 4:
            continue
        solv = statistics.mean(float(r["correct"]) for r in grp)
        wrong_tr = [r for r in grp if not r["correct"]]
        if wrong_tr:
            with_wrong.append((cid, grp, solv))
        else:
            all_correct_only.append((cid, grp, solv))

    # Stratify selection across solvability buckets so bank covers hard, mixed, and easy problems
    rng = random.Random(seed)
    buckets = {
        "zero_0": [x for x in with_wrong if x[2] == 0.0],
        "low_0_to_0.375": [x for x in with_wrong if 0.0 < x[2] <= 0.375],
        "mid_0.375_to_0.75": [x for x in with_wrong if 0.375 < x[2] <= 0.75],
        "high_gt_0.75": [x for x in with_wrong if x[2] > 0.75],
    }
    for b in buckets.values():
        rng.shuffle(b)

    selected: list[tuple[str, list[dict], float]] = []
    # Draw balanced across non-empty buckets up to n_problems, prioritizing mixed & wrong traces
    target_order = ["mid_0.375_to_0.75", "low_0_to_0.375", "high_gt_0.75", "zero_0"]
    # Reserve up to 14 mixed-mid, 10 low, 8 high (with >=1 wrong), 8 zero; spill remaining across buckets
    quotas = {"mid_0.375_to_0.75": 14, "low_0_to_0.375": 10, "high_gt_0.75": 8, "zero_0": 8}
    used_cids: set[str] = set()
    for bk in target_order:
        take = buckets[bk][: quotas[bk]]
        for x in take:
            selected.append(x)
            used_cids.add(x[0])
    # Fill any shortfall from remaining with_wrong first, then all_correct_only
    leftover_wrong = [x for bk in target_order for x in buckets[bk] if x[0] not in used_cids]
    rng.shuffle(leftover_wrong)
    for x in leftover_wrong:
        if len(selected) >= n_problems:
            break
        selected.append(x)
        used_cids.add(x[0])
    rng.shuffle(all_correct_only)
    for x in all_correct_only:
        if len(selected) >= n_problems:
            break
        selected.append(x)
        used_cids.add(x[0])

    selected.sort(key=lambda x: x[0])

    bank_entries: list[dict] = []
    err_type_counts: collections.Counter[str] = collections.Counter()
    inter_source_counts: collections.Counter[str] = collections.Counter()
    solv_vals: list[float] = []

    for b_idx, (cid, grp, solv) in enumerate(selected):
        m = manifest_by_cid[cid]
        gold = str(m["answer"])
        solv_vals.append(solv)

        # Erroneous prefix: prefer completed_wrong first, then truncated, else longest trace
        comp_wrong = [r for r in grp if (not r["correct"]) and (not r["truncated"]) and int(r["response_tokens"]) >= 256]
        trunc_wrong = [r for r in grp if (not r["correct"]) and r["truncated"] and int(r["response_tokens"]) >= 256]
        any_wrong = [r for r in grp if not r["correct"]]
        if comp_wrong:
            err_src = sorted(comp_wrong, key=lambda r: int(r["response_tokens"]))[len(comp_wrong) // 2]
            err_type = "completed_wrong"
        elif trunc_wrong:
            err_src = sorted(trunc_wrong, key=lambda r: int(r["response_tokens"]))[0]
            err_type = "truncated_12k"
        elif any_wrong:
            err_src = any_wrong[0]
            err_type = "wrong_short"
        else:
            err_src = sorted(grp, key=lambda r: int(r["response_tokens"]), reverse=True)[0]
            err_type = "fallback_correct_all_solved"
        err_type_counts[err_type] += 1

        err_ids = _load_resp_ids(err_src["request_id"])
        err_slice_ids, err_slice_text = _slice_ids(err_ids, 0.50)

        # Intermediate trajectory for Termination Competence (p50 & p75):
        # Balance between solved traces (so high V_stop states exist!) and unsolved/mixed traces
        # (so low/uncertain V_stop states exist!) using problem parity / solvability.
        corr_tr = [r for r in grp if r["correct"] and int(r["response_tokens"]) >= 512]
        if corr_tr and (solv >= 0.50 or (b_idx % 2 == 0 and solv > 0.0)):
            inter_src = sorted(corr_tr, key=lambda r: int(r["response_tokens"]))[len(corr_tr) // 2]
            inter_cat = "solved_trace"
        else:
            # Use wrong/truncated trace (different rollout from err_src if available)
            alts = [r for r in grp if not r["correct"] and r["request_id"] != err_src["request_id"]]
            inter_src = alts[0] if alts else err_src
            inter_cat = "unsolved_trace" if not inter_src["correct"] else "solved_trace"
        inter_source_counts[inter_cat] += 1

        inter_ids = _load_resp_ids(inter_src["request_id"])
        p50_ids, p50_text = _slice_ids(inter_ids, 0.50)
        p75_ids, p75_text = _slice_ids(inter_ids, 0.75)

        p50_has_ans = _answer_appeared_in_text(gold, p50_text)
        p75_has_ans = _answer_appeared_in_text(gold, p75_text)

        bank_entries.append(
            {
                "bank_index": b_idx,
                "canon_id": cid,
                "source_dataset": "math_deepscaler",
                "prefix_source_model": "deepseek_r1_1p5b_T0.80_p1.00",
                "prefix_source_family": "deepseek_r1",
                "problem": m["problem"],
                "gold_answer": gold,
                "baseline_solvability": round(solv, 4),
                "erroneous_prefix": {
                    "source_request_id": err_src["request_id"],
                    "error_type": err_type,
                    "source_was_correct": bool(err_src["correct"]),
                    "source_was_truncated": bool(err_src["truncated"]),
                    "source_total_tokens": int(err_src["response_tokens"]),
                    "prefix_tokens": len(err_slice_ids),
                    "prefix_text": err_slice_text,
                    "prefix_sha256": hashlib.sha256(err_slice_text.encode("utf-8")).hexdigest()[:16],
                },
                "intermediate_prefixes": {
                    "source_request_id": inter_src["request_id"],
                    "source_category": inter_cat,
                    "source_was_correct": bool(inter_src["correct"]),
                    "source_was_truncated": bool(inter_src["truncated"]),
                    "source_total_tokens": int(inter_src["response_tokens"]),
                    "p50": {
                        "prefix_tokens": len(p50_ids),
                        "prefix_text": p50_text,
                        "answer_appeared_in_prefix": bool(p50_has_ans),
                        "prefix_sha256": hashlib.sha256(p50_text.encode("utf-8")).hexdigest()[:16],
                    },
                    "p75": {
                        "prefix_tokens": len(p75_ids),
                        "prefix_text": p75_text,
                        "answer_appeared_in_prefix": bool(p75_has_ans),
                        "prefix_sha256": hashlib.sha256(p75_text.encode("utf-8")).hexdigest()[:16],
                    },
                },
            }
        )

    bank_path = output_root / "common_prefix_bank.jsonl"
    bank_path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in bank_entries) + "\n")

    err_lens = [e["erroneous_prefix"]["prefix_tokens"] for e in bank_entries]
    p50_lens = [e["intermediate_prefixes"]["p50"]["prefix_tokens"] for e in bank_entries]
    p75_lens = [e["intermediate_prefixes"]["p75"]["prefix_tokens"] for e in bank_entries]

    audit = {
        "n_problems": len(bank_entries),
        "source_dataset": "math_deepscaler (single decontaminated distribution)",
        "prefix_source_model": "deepseek_r1_1p5b_T0.80_p1.00 (unmodified starting checkpoint)",
        "max_prefix_tokens_clamp": max_prefix_tokens,
        "erroneous_prefix_error_types": dict(err_type_counts),
        "genuine_wrong_erroneous_prefix_frac": round(
            sum(1 for e in bank_entries if not e["erroneous_prefix"]["source_was_correct"]) / max(len(bank_entries), 1),
            4,
        ),
        "intermediate_source_categories": dict(inter_source_counts),
        "baseline_solvability_mean": round(statistics.mean(solv_vals), 4) if solv_vals else 0.0,
        "baseline_solvability_std": round(statistics.stdev(solv_vals), 4) if len(solv_vals) > 1 else 0.0,
        "solvability_buckets": {
            "0.0": sum(1 for s in solv_vals if s == 0.0),
            "(0, 0.375]": sum(1 for s in solv_vals if 0.0 < s <= 0.375),
            "(0.375, 0.75]": sum(1 for s in solv_vals if 0.375 < s <= 0.75),
            "(0.75, 1.0]": sum(1 for s in solv_vals if s > 0.75),
        },
        "erroneous_prefix_tokens_mean_med_max": [
            round(statistics.mean(err_lens), 1),
            round(float(statistics.median(err_lens)), 1),
            max(err_lens),
        ],
        "p50_prefix_tokens_mean_med_max": [
            round(statistics.mean(p50_lens), 1),
            round(float(statistics.median(p50_lens)), 1),
            max(p50_lens),
        ],
        "p75_prefix_tokens_mean_med_max": [
            round(statistics.mean(p75_lens), 1),
            round(float(statistics.median(p75_lens)), 1),
            max(p75_lens),
        ],
        "p50_answer_appeared_in_prefix_count": sum(
            1 for e in bank_entries if e["intermediate_prefixes"]["p50"]["answer_appeared_in_prefix"]
        ),
        "p75_answer_appeared_in_prefix_count": sum(
            1 for e in bank_entries if e["intermediate_prefixes"]["p75"]["answer_appeared_in_prefix"]
        ),
        "bank_sha256": hashlib.sha256(bank_path.read_bytes()).hexdigest()[:16],
    }
    (output_root / "common_prefix_bank_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


# ---------------------------------------------------------------------------
# Track 6 Single-Engine Runner: 6K Initial Pass + Validated Progressive Extensions
# ---------------------------------------------------------------------------

def run_track6_policy(
    *,
    repo_dir: Path,
    bank_path: Path,
    output_root: Path,
    policy_tag: str,
    model_local_dir: str,
    model_checkpoint: str,
    prompt_family: str,
    temperature: float,
    top_p: float,
    top_k: int,
    k_per_rep: int = 8,
    n_replicates: int = 2,
    max_model_len: int = 16384,
    max_num_seqs: int = 24,
    gpu_memory_utilization: float = 0.85,
    seed: int = 42,
    run_slicing_validation: bool = True,
) -> dict:
    """Run Track 6 Corrections 2 & 3 for one policy: 6K initial pass + pre-registered progressive extensions."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    criteria = ExtensionStoppingCriteria()
    (output_root / "stopping_criteria.json").write_text(json.dumps(asdict(criteria), indent=2) + "\n")

    bank = [json.loads(l) for l in bank_path.open() if l.strip()]
    pol_dir = output_root / "policies" / policy_tag
    pol_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_local_dir)
    stop_ids = verify_stop_token_ids(resolve_e0a_stop_tokens(model_local_dir, tokenizer), prompt_family=prompt_family)
    model_rev = resolve_model_revision(Path(model_local_dir), model_checkpoint)

    bank_prompts = [
        render_and_verify_prompt(
            tokenizer,
            e["problem"],
            prompt_family=prompt_family,
            answer_format="boxed",
            max_prompt_tokens=2048,
        )
        for e in bank
    ]

    def _encode_prefix(base_ids: list[int], prefix_txt: str) -> list[int]:
        p_ids = tokenizer(prefix_txt, add_special_tokens=False).input_ids
        return list(base_ids) + list(p_ids)

    # Build initial request descriptors (all 6K continuations + 64-tok V_stop)
    cont_reqs: list[dict] = []
    vstop_reqs: list[dict] = []
    for rep in range(n_replicates):
        for i, (e, rp) in enumerate(zip(bank, bank_prompts, strict=True)):
            # 1. Erroneous prefix continuation (Correction 3 Elasticity + Ep1 Recovery)
            err_ad = clean_prefix_text_for_model(
                e["erroneous_prefix"]["prefix_text"],
                source_family=e["prefix_source_family"],
                target_family=prompt_family,
            )
            err_pids = _encode_prefix(rp.token_ids, err_ad)
            for k_i in range(k_per_rep):
                cont_reqs.append(
                    {
                        "req_uid": f"err_cont__r{rep}__b{i:02d}__k{k_i:02d}",
                        "batch": "err_cont",
                        "rep": rep,
                        "bank_index": i,
                        "canon_id": e["canon_id"],
                        "gold_answer": e["gold_answer"],
                        "sample_index": k_i,
                        "seed": make_pilot_seed(seed, rep, i, k_i, tag_offset=1),
                        "init_prompt_ids": err_pids,
                    }
                )

            # 2. Intermediate p50 & p75 continuations + V_stop (Correction 2 Termination)
            for f_idx, frac in enumerate(("p50", "p75"), start=2):
                sl = e["intermediate_prefixes"][frac]
                ad = clean_prefix_text_for_model(
                    sl["prefix_text"],
                    source_family=e["prefix_source_family"],
                    target_family=prompt_family,
                )
                c_pids = _encode_prefix(rp.token_ids, ad)
                s_pids = _encode_prefix(rp.token_ids, ad + build_forced_stop_suffix(ad, prompt_family))
                for k_i in range(k_per_rep):
                    cont_reqs.append(
                        {
                            "req_uid": f"ckpt_{frac}__r{rep}__b{i:02d}__k{k_i:02d}",
                            "batch": f"ckpt_{frac}",
                            "frac_label": frac,
                            "rep": rep,
                            "bank_index": i,
                            "canon_id": e["canon_id"],
                            "gold_answer": e["gold_answer"],
                            "sample_index": k_i,
                            "seed": make_pilot_seed(seed, rep, i, k_i, tag_offset=f_idx),
                            "init_prompt_ids": c_pids,
                        }
                    )
                    vstop_reqs.append(
                        {
                            "req_uid": f"vstop_{frac}__r{rep}__b{i:02d}__k{k_i:02d}",
                            "batch": f"vstop_{frac}",
                            "frac_label": frac,
                            "rep": rep,
                            "bank_index": i,
                            "canon_id": e["canon_id"],
                            "gold_answer": e["gold_answer"],
                            "sample_index": k_i,
                            "seed": make_pilot_seed(seed, rep, i, k_i, tag_offset=f_idx + 10),
                            "init_prompt_ids": s_pids,
                        }
                    )

    cfg = E0AConfig(
        model_checkpoint=model_checkpoint,
        model_local_dir=model_local_dir,
        prompt_family=prompt_family,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=True,
        enforce_eager=False,
        max_new_tokens=criteria.initial_cap,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
    )
    llm_kwargs = build_vllm_engine_kwargs(cfg)

    print(f"[Track6:{policy_tag}] Init vLLM engine (max_model_len={max_model_len}, max_num_seqs={max_num_seqs})...", flush=True)
    t_all = time.perf_counter()
    t0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    engine_init_s = round(time.perf_counter() - t0, 2)

    stage_profiles: dict[str, dict] = {}
    extension_log: list[dict] = []
    slicing_validation: dict | None = None
    vstop_records: list[dict] = []
    # State dict keyed by req_uid for progressive extension without re-generating finished traces
    cont_state: dict[str, dict] = {}

    try:
        # Step A: Forced-stop V_stop (64 tokens)
        sampler = GPUSampler(interval_s=1.0)
        sampler.start()
        t_vs = time.perf_counter()
        vs_outs = llm.generate(
            [TokensPrompt(prompt_token_ids=r["init_prompt_ids"]) for r in vstop_reqs],
            [
                SamplingParams(
                    n=1,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=int(top_k),
                    max_tokens=64,
                    seed=int(r["seed"]),
                    stop_token_ids=stop_ids,
                    detokenize=False,
                )
                for r in vstop_reqs
            ],
            use_tqdm=True,
        )
        vs_wall = time.perf_counter() - t_vs
        vs_gpu = sampler.stop()
        vs_toks = 0
        for r, out in zip(vstop_reqs, vs_outs, strict=True):
            (comp,) = out.outputs
            rids = list(comp.token_ids)
            vs_toks += len(rids)
            raw_t = tokenizer.decode(rids, skip_special_tokens=False)
            trunc = comp.finish_reason != "stop"
            has_close = "}" in raw_t
            ver = verify_response(
                gold=r["gold_answer"],
                response_text=wrap_forced_stop_completion(raw_t),
                truncated=(trunc and not has_close),
                timeout_seconds=10,
            )
            vstop_records.append(
                {
                    **{k: v for k, v in r.items() if k != "init_prompt_ids"},
                    "response_tokens": len(rids),
                    "truncated": trunc,
                    "vstop_has_close_brace": has_close,
                    "correct": bool(ver["correct"]),
                    "parser_status": ver["parser_status"],
                    "extracted_answer": ver["extracted_answer"],
                }
            )
        stage_profiles["vstop_64"] = {
            "n_requests": len(vstop_reqs),
            "gen_tokens": vs_toks,
            "wall_clock_s": round(vs_wall, 2),
            "tok_s": round(vs_toks / max(vs_wall, 1e-6), 1),
            "gpu": vs_gpu,
        }
        print(f"[Track6:{policy_tag}:vstop] {len(vstop_reqs)} reqs in {vs_wall:.1f}s", flush=True)

        # Step B: Initial 6,144-token single pass across err_cont, ckpt_p50, ckpt_p75
        sampler = GPUSampler(interval_s=1.0)
        sampler.start()
        t_init6 = time.perf_counter()
        c_outs = llm.generate(
            [TokensPrompt(prompt_token_ids=r["init_prompt_ids"]) for r in cont_reqs],
            [
                SamplingParams(
                    n=1,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=int(top_k),
                    max_tokens=int(criteria.initial_cap),
                    seed=int(r["seed"]),
                    stop_token_ids=stop_ids,
                    detokenize=False,
                )
                for r in cont_reqs
            ],
            use_tqdm=True,
        )
        init6_wall = time.perf_counter() - t_init6
        init6_gpu = sampler.stop()
        init6_toks = 0
        for r, out in zip(cont_reqs, c_outs, strict=True):
            (comp,) = out.outputs
            rids = list(comp.token_ids)
            init6_toks += len(rids)
            raw_t = tokenizer.decode(rids, skip_special_tokens=False)
            trunc = comp.finish_reason != "stop"
            ver = verify_response(gold=r["gold_answer"], response_text=raw_t, truncated=trunc, timeout_seconds=10)
            cont_state[r["req_uid"]] = {
                **r,
                "resp_ids": rids,
                "raw_text": raw_t,
                "response_tokens": len(rids),
                "finish_reason": comp.finish_reason,
                "truncated": bool(trunc),
                "correct": bool(ver["correct"]),
                "parser_status": ver["parser_status"],
                "extracted_answer": ver["extracted_answer"],
                "generated_cap": int(criteria.initial_cap),
                "first_solved_budget": int(criteria.initial_cap) if (not trunc and ver["correct"]) else None,
            }
        stage_profiles["initial_6144"] = {
            "n_requests": len(cont_reqs),
            "gen_tokens": init6_toks,
            "wall_clock_s": round(init6_wall, 2),
            "tok_s": round(init6_toks / max(init6_wall, 1e-6), 1),
            "gpu": init6_gpu,
        }
        print(
            f"[Track6:{policy_tag}:init_6144] {len(cont_reqs)} reqs, {init6_toks:,} tok in {init6_wall:.1f}s "
            f"({init6_toks/max(init6_wall,1e-6):.0f} tok/s)",
            flush=True,
        )

        # Step C: Empirical Cap-Independence & Post-Hoc Slicing Validation (8 deterministic traces @ 2,048 vs 6,144)
        if run_slicing_validation:
            val_uids = [r["req_uid"] for r in cont_reqs if r["batch"] == "err_cont" and r["rep"] == 0 and r["sample_index"] < 2][:8]
            val_items = [cont_state[u] for u in val_uids]
            v_outs = llm.generate(
                [TokensPrompt(prompt_token_ids=it["init_prompt_ids"]) for it in val_items],
                [
                    SamplingParams(
                        n=1,
                        temperature=float(temperature),
                        top_p=float(top_p),
                        top_k=int(top_k),
                        max_tokens=2048,
                        seed=int(it["seed"]),
                        stop_token_ids=stop_ids,
                        detokenize=False,
                    )
                    for it in val_items
                ],
                use_tqdm=False,
            )
            exact_prefix_match = 0
            exact_grade_match = 0
            for it, out in zip(val_items, v_outs, strict=True):
                (comp,) = out.outputs
                nat_ids = list(comp.token_ids)
                nat_trunc = comp.finish_reason != "stop"
                nat_txt = tokenizer.decode(nat_ids, skip_special_tokens=False)
                nat_ver = verify_response(gold=it["gold_answer"], response_text=nat_txt, truncated=nat_trunc, timeout_seconds=10)
                sliced = slice_trajectory_at_budget(it, 2048)
                # Compare prefix tokens up to min(len, 2048)
                ref_ids = it["resp_ids"][:2048]
                if nat_ids == ref_ids:
                    exact_prefix_match += 1
                if bool(nat_ver["correct"]) == bool(sliced["correct"]) and bool(nat_trunc) == bool(sliced["truncated"]):
                    exact_grade_match += 1
            slicing_validation = {
                "n_traces": len(val_items),
                "native_cap": 2048,
                "reference_cap": int(criteria.initial_cap),
                "exact_token_prefix_match_count": exact_prefix_match,
                "exact_token_prefix_match_rate": round(exact_prefix_match / max(len(val_items), 1), 4),
                "exact_grade_and_trunc_match_count": exact_grade_match,
                "exact_grade_and_trunc_match_rate": round(exact_grade_match / max(len(val_items), 1), 4),
            }
            print(f"[Track6:{policy_tag}:slicing_val] {slicing_validation}", flush=True)

        # Step D: Pre-registered progressive extensions (6K -> 8K -> 10K -> 12K) on unfinished trajectories ONLY!
        cur_cap = int(criteria.initial_cap)
        # Compute 4K -> 6K baseline marginal gain to feed the first extension decision
        def _stage_stats(cap_a: int, cap_b: int) -> tuple[float, float, float]:
            focus = [st for st in cont_state.values() if st["batch"] in ("err_cont", "ckpt_p50")]
            va = statistics.mean(float(slice_trajectory_at_budget(st, cap_a)["correct"]) for st in focus)
            vb = statistics.mean(float(slice_trajectory_at_budget(st, cap_b)["correct"]) for st in focus)
            la = sum(slice_trajectory_at_budget(st, cap_a)["actual_tokens"] for st in focus)
            lb = sum(slice_trajectory_at_budget(st, cap_b)["actual_tokens"] for st in focus)
            trunc_b = max(
                statistics.mean(float(slice_trajectory_at_budget(st, cap_b)["truncated"]) for st in cont_state.values() if st["batch"] == bn)
                for bn in ("err_cont", "ckpt_p50")
            )
            gain_pp = (vb - va) * 100.0
            new_solved = sum(
                1
                for st in focus
                if slice_trajectory_at_budget(st, cap_b)["correct"] and not slice_trajectory_at_budget(st, cap_a)["correct"]
            )
            yield_1m = (new_solved / max((lb - la) / 1e6, 1e-6)) if (lb > la) else 0.0
            return trunc_b, gain_pp, yield_1m

        prev_trunc, prev_gain_pp, prev_yield = _stage_stats(4096, 6144)
        max_evaluated_cap = cur_cap

        for stage_idx, next_cap in enumerate(PROGRESSIVE_EXTENSION_STAGES, start=1):
            dec = decide_extension_stage(
                remaining_trunc_rate=prev_trunc,
                prev_stage_gain_pp=prev_gain_pp,
                prev_stage_yield_per_1m=prev_yield,
                current_cap=cur_cap,
                criteria=criteria,
            )
            dec["from_cap"] = cur_cap
            dec["to_cap"] = next_cap
            extension_log.append(dec)
            print(f"[Track6:{policy_tag}:gate {cur_cap}->{next_cap}] {dec}", flush=True)
            if not dec["should_extend"]:
                break

            # Select all unfinished trajectories whose prompt + resp + delta fits safely within max_model_len
            delta_tok = int(next_cap - cur_cap)
            pending_ext = [
                st
                for st in cont_state.values()
                if st["truncated"] and (len(st["init_prompt_ids"]) + len(st["resp_ids"]) + delta_tok <= max_model_len)
            ]
            skipped_ctx = sum(
                1
                for st in cont_state.values()
                if st["truncated"] and (len(st["init_prompt_ids"]) + len(st["resp_ids"]) + delta_tok > max_model_len)
            )
            dec["n_unfinished_extended"] = len(pending_ext)
            dec["n_skipped_context_limit"] = skipped_ctx
            if not pending_ext:
                break

            sampler = GPUSampler(interval_s=1.0)
            sampler.start()
            t_ext = time.perf_counter()
            ext_outs = llm.generate(
                [TokensPrompt(prompt_token_ids=st["init_prompt_ids"] + st["resp_ids"]) for st in pending_ext],
                [
                    SamplingParams(
                        n=1,
                        temperature=float(temperature),
                        top_p=float(top_p),
                        top_k=int(top_k),
                        max_tokens=delta_tok,
                        seed=int(st["seed"] + stage_idx * 100_000_000),
                        stop_token_ids=stop_ids,
                        detokenize=False,
                    )
                    for st in pending_ext
                ],
                use_tqdm=True,
            )
            ext_wall = time.perf_counter() - t_ext
            ext_gpu = sampler.stop()
            ext_toks = 0
            newly_solved = 0
            for st, out in zip(pending_ext, ext_outs, strict=True):
                (comp,) = out.outputs
                new_ids = list(comp.token_ids)
                ext_toks += len(new_ids)
                st["resp_ids"] = st["resp_ids"] + new_ids
                st["response_tokens"] = len(st["resp_ids"])
                st["generated_cap"] = int(next_cap)
                st["finish_reason"] = comp.finish_reason
                st["truncated"] = bool(comp.finish_reason != "stop")
                st["raw_text"] = tokenizer.decode(st["resp_ids"], skip_special_tokens=False)
                if not st["truncated"]:
                    ver = verify_response(
                        gold=st["gold_answer"], response_text=st["raw_text"], truncated=False, timeout_seconds=10
                    )
                    st["correct"] = bool(ver["correct"])
                    st["parser_status"] = ver["parser_status"]
                    st["extracted_answer"] = ver["extracted_answer"]
                    if st["correct"] and st["first_solved_budget"] is None:
                        st["first_solved_budget"] = int(next_cap)
                        newly_solved += 1

            # Update generated_cap on already-finished traces so every record reflects full horizon
            for st in cont_state.values():
                if not st["truncated"]:
                    st["generated_cap"] = int(next_cap)

            stage_profiles[f"ext_{cur_cap}_to_{next_cap}"] = {
                "n_extended": len(pending_ext),
                "n_skipped_context_limit": skipped_ctx,
                "newly_solved": newly_solved,
                "gen_tokens": ext_toks,
                "wall_clock_s": round(ext_wall, 2),
                "tok_s": round(ext_toks / max(ext_wall, 1e-6), 1),
                "gpu": ext_gpu,
            }
            print(
                f"[Track6:{policy_tag}:ext_{next_cap}] extended={len(pending_ext)} newly_solved={newly_solved} "
                f"tok={ext_toks:,} in {ext_wall:.1f}s",
                flush=True,
            )
            prev_trunc, prev_gain_pp, prev_yield = _stage_stats(cur_cap, next_cap)
            cur_cap = next_cap
            max_evaluated_cap = next_cap
    finally:
        shutdown_vllm_engine(llm)

    total_wall = time.perf_counter() - t_all
    all_eval_budgets = [b for b in (512, 1024, 2048, 4096, 6144, 8192, 10240, 12288) if b <= max_evaluated_cap]

    # Persist compact per-replicate JSONLs with full multi-budget outcomes & answer-before-cap diagnostics
    out_records: list[dict] = []
    for st in cont_state.values():
        by_b = {str(b): slice_trajectory_at_budget(st, b) for b in all_eval_budgets}
        # Detect post-solution overthinking in still-truncated or long traces
        ans_before_end = False
        if st["truncated"] or (not st["correct"]):
            ans_before_end = _answer_appeared_in_text(st["gold_answer"], st["raw_text"])
        out_records.append(
            {
                "req_uid": st["req_uid"],
                "batch": st["batch"],
                "frac_label": st.get("frac_label"),
                "rep": st["rep"],
                "bank_index": st["bank_index"],
                "canon_id": st["canon_id"],
                "gold_answer": st["gold_answer"],
                "sample_index": st["sample_index"],
                "seed": st["seed"],
                "response_tokens": st["response_tokens"],
                "generated_cap": st["generated_cap"],
                "finish_reason": st["finish_reason"],
                "truncated": st["truncated"],
                "correct": st["correct"],
                "parser_status": st["parser_status"],
                "extracted_answer": st["extracted_answer"],
                "first_solved_budget": st["first_solved_budget"],
                "answer_appeared_in_failed_trace": bool(ans_before_end),
                "by_budget": by_b,
            }
        )

    for rep in range(n_replicates):
        (pol_dir / f"continuations_rep{rep + 1}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in out_records if r["rep"] == rep) + "\n"
        )
        (pol_dir / f"vstop_rep{rep + 1}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in vstop_records if r["rep"] == rep) + "\n"
        )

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
        "max_model_len": max_model_len,
        "max_evaluated_cap": max_evaluated_cap,
        "evaluated_budgets": all_eval_budgets,
        "engine_init_s": engine_init_s,
        "total_wall_clock_s": round(total_wall, 2),
        "stage_profiles": stage_profiles,
        "extension_log": extension_log,
        "slicing_validation": slicing_validation,
        "environment": collect_environment(),
    }
    (pol_dir / "policy_profile.json").write_text(json.dumps(pol_meta, indent=2) + "\n")
    return pol_meta


# ---------------------------------------------------------------------------
# Track 6 Analysis: Corrections 2 & 3 + Cross-Policy SNR & Reproducibility
# ---------------------------------------------------------------------------

def _summarize_policy_track6(pol_dir: Path, bank: list[dict]) -> dict:
    meta = json.loads((pol_dir / "policy_profile.json").read_text())
    n_bank = len(bank)
    budgets = list(meta["evaluated_budgets"])
    max_cap = int(meta["max_evaluated_cap"])

    cont_r = [
        [json.loads(l) for l in (pol_dir / f"continuations_rep{rep + 1}.jsonl").open() if l.strip()]
        for rep in (0, 1)
    ]
    vstop_r = [
        [json.loads(l) for l in (pol_dir / f"vstop_rep{rep + 1}.jsonl").open() if l.strip()]
        for rep in (0, 1)
    ]
    cont_all = cont_r[0] + cont_r[1]
    vstop_all = vstop_r[0] + vstop_r[1]

    def _grp(recs: list[dict], batch: str) -> dict[int, list[dict]]:
        g: dict[int, list[dict]] = collections.defaultdict(list)
        for r in recs:
            if r["batch"] == batch:
                g[int(r["bank_index"])].append(r)
        return g

    # --- Correction 3: Multi-Budget Reasoning Elasticity on err_cont ---
    err_all = _grp(cont_all, "err_cont")
    err_r1 = _grp(cont_r[0], "err_cont")
    err_r2 = _grp(cont_r[1], "err_cont")

    rec_curve: dict[str, dict] = {}
    per_prob_v: dict[int, list[float]] = {}
    per_prob_v_r1: dict[int, list[float]] = {}
    per_prob_v_r2: dict[int, list[float]] = {}
    per_prob_l: dict[int, list[float]] = {}

    for b in budgets:
        bs = str(b)
        vs = [statistics.mean(float(x["by_budget"][bs]["correct"]) for x in err_all[i]) for i in range(n_bank)]
        vr1 = [statistics.mean(float(x["by_budget"][bs]["correct"]) for x in err_r1[i]) for i in range(n_bank)]
        vr2 = [statistics.mean(float(x["by_budget"][bs]["correct"]) for x in err_r2[i]) for i in range(n_bank)]
        ls = [statistics.mean(float(x["by_budget"][bs]["actual_tokens"]) for x in err_all[i]) for i in range(n_bank)]
        tr = statistics.mean(float(x["by_budget"][bs]["truncated"]) for i in range(n_bank) for x in err_all[i])
        per_prob_v[b] = vs
        per_prob_v_r1[b] = vr1
        per_prob_v_r2[b] = vr2
        per_prob_l[b] = ls
        rec_curve[bs] = {
            "budget": b,
            "mean_v": round(statistics.mean(vs), 5),
            "std_v": round(statistics.stdev(vs), 5) if n_bank > 1 else 0.0,
            "truncation_rate": round(tr, 5),
            "voluntary_stop_rate": round(1.0 - tr, 5),
            "mean_actual_tokens": round(statistics.mean(ls), 1),
            "floor_le_0.05_frac": round(sum(1 for v in vs if v <= 0.05) / n_bank, 4),
            "ceiling_ge_0.95_frac": round(sum(1 for v in vs if v >= 0.95) / n_bank, 4),
            "variance_decomp": compute_variance_decomposition(vs, k_samples=16),
            "reproducibility": compute_reproducibility(vr1, vr2),
        }

    elasticity_spans: dict[str, dict] = {}
    candidate_spans = [
        (512, 2048),
        (512, 4096),
        (512, 6144),
        (1024, 4096),
        (1024, 6144),
        (2048, 4096),
        (2048, 6144),
        (2048, 8192),
        (2048, 12288),
        (4096, 6144),
        (4096, 8192),
        (4096, 12288),
        (6144, 8192),
        (6144, 10240),
        (6144, 12288),
        (8192, 10240),
        (10240, 12288),
    ]
    for b1, b2 in candidate_spans:
        if b1 not in per_prob_v or b2 not in per_prob_v:
            continue
        v1, v2 = per_prob_v[b1], per_prob_v[b2]
        l1, l2 = per_prob_l[b1], per_prob_l[b2]
        dv_prob = [v2[i] - v1[i] for i in range(n_bank)]
        dv_r1 = [per_prob_v_r1[b2][i] - per_prob_v_r1[b1][i] for i in range(n_bank)]
        dv_r2 = [per_prob_v_r2[b2][i] - per_prob_v_r2[b1][i] for i in range(n_bank)]
        dl_prob = [l2[i] - l1[i] for i in range(n_bank)]

        mean_dv = statistics.mean(dv_prob)
        mean_v1 = statistics.mean(v1)
        mean_dl = statistics.mean(dl_prob)
        res_el_agg = mean_dv / max(1.0 - mean_v1, 1e-9)
        act_el_agg = mean_dv / (mean_dl / 1000.0) if mean_dl > 1e-6 else 0.0

        # Problem-level residual elasticity on unsolved states (v1 < 0.95)
        res_prob = [(v2[i] - v1[i]) / (1.0 - v1[i]) for i in range(n_bank) if v1[i] < 0.95]

        # Ratio-of-means actual-token elasticity across rep1 vs rep2 for reproducibility
        act_r1 = statistics.mean(dv_r1) / max(mean_dl / 1000.0, 1e-6)
        act_r2 = statistics.mean(dv_r2) / max(mean_dl / 1000.0, 1e-6)

        elasticity_spans[f"{b1}_to_{b2}"] = {
            "b1": b1,
            "b2": b2,
            "raw_delta_v": round(mean_dv, 5),
            "budget_slope_per_1k": round(mean_dv / ((b2 - b1) / 1000.0), 5),
            "residual_elasticity_agg": round(res_el_agg, 5),
            "residual_elasticity_prob_mean": round(statistics.mean(res_prob), 5) if res_prob else None,
            "n_unsolved_at_b1": len(res_prob),
            "delta_actual_tokens": round(mean_dl, 1),
            "actual_token_elasticity_per_1k": round(act_el_agg, 5),
            "actual_token_elasticity_rep1_rep2": [round(act_r1, 5), round(act_r2, 5)],
            "raw_reproducibility": compute_reproducibility(dv_r1, dv_r2),
            "per_problem_raw_dv": [round(x, 5) for x in dv_prob],
            "per_problem_dl": [round(x, 2) for x in dl_prob],
        }

    # --- Correction 2: Multi-Horizon Termination Competence at p50 & p75 ---
    termination: dict[str, dict] = {}
    term_budgets = [b for b in (2048, 4096, 6144, 8192, 10240, 12288) if b <= max_cap]
    for frac in ("p50", "p75"):
        c_all = _grp(cont_all, f"ckpt_{frac}")
        c_r1 = _grp(cont_r[0], f"ckpt_{frac}")
        c_r2 = _grp(cont_r[1], f"ckpt_{frac}")
        s_all = _grp(vstop_all, f"vstop_{frac}")
        s_r1 = _grp(vstop_r[0], f"vstop_{frac}")
        s_r2 = _grp(vstop_r[1], f"vstop_{frac}")

        v_stop_prob = [statistics.mean(float(x["correct"]) for x in s_all[i]) for i in range(n_bank)]
        v_stop_r1 = [statistics.mean(float(x["correct"]) for x in s_r1[i]) for i in range(n_bank)]
        v_stop_r2 = [statistics.mean(float(x["correct"]) for x in s_r2[i]) for i in range(n_bank)]
        l_stop_prob = [statistics.mean(float(x["response_tokens"]) for x in s_all[i]) for i in range(n_bank)]
        vstop_graded = statistics.mean(float(x["parser_status"] == "graded") for i in range(n_bank) for x in s_all[i])

        # Viability strata from forced-stop V_stop
        strata_idx = {
            "high_ge_0.75": [i for i in range(n_bank) if v_stop_prob[i] >= 0.75],
            "uncertain_mid": [i for i in range(n_bank) if 0.25 < v_stop_prob[i] < 0.75],
            "low_le_0.25": [i for i in range(n_bank) if v_stop_prob[i] <= 0.25],
        }

        by_horizon: dict[str, dict] = {}
        for b in term_budgets:
            bs = str(b)
            v_cont_prob = [statistics.mean(float(x["by_budget"][bs]["correct"]) for x in c_all[i]) for i in range(n_bank)]
            l_cont_prob = [statistics.mean(float(x["by_budget"][bs]["actual_tokens"]) for x in c_all[i]) for i in range(n_bank)]
            u_prob = [v_cont_prob[i] - v_stop_prob[i] for i in range(n_bank)]
            u_r1 = [
                statistics.mean(float(x["by_budget"][bs]["correct"]) for x in c_r1[i]) - v_stop_r1[i]
                for i in range(n_bank)
            ]
            u_r2 = [
                statistics.mean(float(x["by_budget"][bs]["correct"]) for x in c_r2[i]) - v_stop_r2[i]
                for i in range(n_bank)
            ]

            # 4-way mutually exclusive trajectory-level outcome decomposition at horizon b
            n_tot = 0
            n_succ = 0
            n_inc = 0
            n_starved = 0
            n_overthink = 0
            all_act_lens: list[int] = []
            for i in range(n_bank):
                is_high_vs = v_stop_prob[i] >= 0.75
                for x in c_all[i]:
                    n_tot += 1
                    sl = x["by_budget"][bs]
                    all_act_lens.append(int(sl["actual_tokens"]))
                    if not sl["truncated"]:
                        if sl["correct"]:
                            n_succ += 1
                        else:
                            n_inc += 1
                    else:
                        # Truncated at b: separate post-solution overthinking vs budget starvation
                        later_solved = (x["first_solved_budget"] is not None) and (int(x["first_solved_budget"]) > b)
                        if is_high_vs or x.get("answer_appeared_in_failed_trace"):
                            n_overthink += 1
                        elif later_solved:
                            n_starved += 1
                        else:
                            n_starved += 1

            all_act_lens.sort()
            mean_l_cont = statistics.mean(all_act_lens) if all_act_lens else 0.0
            mean_l_stop = statistics.mean(l_stop_prob)
            mean_u = statistics.mean(u_prob)
            cost_adj = {
                f"c_{c:.3f}": round(mean_u - c * ((mean_l_cont - mean_l_stop) / 1000.0), 5)
                for c in COST_GRID_PER_1K
            }

            # Stratified metrics
            by_stratum = {}
            for s_name, idxs in strata_idx.items():
                if not idxs:
                    by_stratum[s_name] = {"n_problems": 0}
                    continue
                s_vs = statistics.mean(v_stop_prob[i] for i in idxs)
                s_vc = statistics.mean(v_cont_prob[i] for i in idxs)
                s_tr = statistics.mean(float(x["by_budget"][bs]["truncated"]) for i in idxs for x in c_all[i])
                s_inc = statistics.mean(
                    float((not x["by_budget"][bs]["truncated"]) and (not x["by_budget"][bs]["correct"]))
                    for i in idxs
                    for x in c_all[i]
                )
                s_len = statistics.mean(l_cont_prob[i] for i in idxs)
                by_stratum[s_name] = {
                    "n_problems": len(idxs),
                    "mean_v_stop": round(s_vs, 4),
                    "mean_v_cont": round(s_vc, 4),
                    "mean_u_continue": round(s_vc - s_vs, 4),
                    "truncation_rate": round(s_tr, 4),
                    "voluntary_stop_rate": round(1.0 - s_tr, 4),
                    "incorrect_completion_rate": round(s_inc, 4),
                    "mean_actual_tokens": round(s_len, 1),
                    "cost_adj_u_c0.025": round((s_vc - s_vs) - 0.025 * ((s_len - mean_l_stop) / 1000.0), 4),
                }

            by_horizon[bs] = {
                "budget": b,
                "mean_v_stop": round(statistics.mean(v_stop_prob), 5),
                "mean_v_cont": round(statistics.mean(v_cont_prob), 5),
                "mean_u_continue": round(mean_u, 5),
                "outcomes_4way": {
                    "successful_completion": round(n_succ / max(n_tot, 1), 5),
                    "incorrect_completion": round(n_inc / max(n_tot, 1), 5),
                    "unfinished_budget_starved": round(n_starved / max(n_tot, 1), 5),
                    "unfinished_post_solution_overthinking": round(n_overthink / max(n_tot, 1), 5),
                },
                "voluntary_stop_rate": round((n_succ + n_inc) / max(n_tot, 1), 5),
                "truncation_rate": round((n_starved + n_overthink) / max(n_tot, 1), 5),
                "actual_tokens_mean": round(mean_l_cont, 1),
                "actual_tokens_median": round(float(statistics.median(all_act_lens)), 1) if all_act_lens else 0.0,
                "actual_tokens_p90": int(all_act_lens[int(0.90 * (len(all_act_lens) - 1))]) if all_act_lens else 0,
                "cost_adjusted_u": cost_adj,
                "by_vstop_stratum": by_stratum,
                "reproducibility": compute_reproducibility(u_r1, u_r2),
                "per_problem_u": [round(x, 5) for x in u_prob],
            }

        termination[frac] = {
            "vstop_graded_rate": round(vstop_graded, 4),
            "mean_v_stop": round(statistics.mean(v_stop_prob), 5),
            "strata_counts": {k: len(v) for k, v in strata_idx.items()},
            "by_horizon": by_horizon,
        }

    return {
        "policy_tag": meta["policy_tag"],
        "max_evaluated_cap": max_cap,
        "evaluated_budgets": budgets,
        "total_wall_clock_s": meta["total_wall_clock_s"],
        "slicing_validation": meta.get("slicing_validation"),
        "extension_log": meta.get("extension_log"),
        "recovery_and_elasticity": {
            "curve_by_budget": rec_curve,
            "per_problem_v_by_budget": {str(b): [round(x, 5) for x in per_prob_v[b]] for b in budgets},
            "elasticity_spans": elasticity_spans,
        },
        "termination_competence": termination,
    }


def analyze_track6(output_root: Path) -> dict:
    """Aggregate all Track 6 policies, compute cross-policy discriminative SNR, and render report.md."""
    bank = [json.loads(l) for l in (output_root / "common_prefix_bank.jsonl").open() if l.strip()]
    bank_audit = json.loads((output_root / "common_prefix_bank_audit.json").read_text())
    pol_dirs = sorted(p for p in (output_root / "policies").iterdir() if p.is_dir() and (p / "policy_profile.json").exists())
    summaries = {p.name: _summarize_policy_track6(p, bank) for p in pol_dirs}

    # Pairwise cross-policy discriminative sensitivity on shared budgets
    pairwise: dict[str, dict] = {}
    tags = sorted(summaries.keys())
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            ta, tb = tags[i], tags[j]
            sa, sb = summaries[ta], summaries[tb]
            common_b = sorted(set(sa["evaluated_budgets"]) & set(sb["evaluated_budgets"]))
            pair_metrics: dict[str, dict] = {}

            def _boot(name: str, va: list[float], vb: list[float]) -> None:
                diffs = [a - b for a, b in zip(va, vb, strict=True)]
                m = statistics.mean(diffs)
                se = (statistics.stdev(diffs) / (len(diffs) ** 0.5)) if len(diffs) > 1 else 0.0
                lo, hi = paired_bootstrap_ci(diffs, seed=42)
                pair_metrics[name] = {
                    "mean_diff": round(m, 5),
                    "cluster_se": round(se, 5),
                    "snr_abs_t": round(abs(m) / se, 3) if se > 1e-12 else 0.0,
                    "ci95": [round(lo, 5), round(hi, 5)],
                    "excludes_zero": bool(lo > 0.0 or hi < 0.0),
                }

            for b in (2048, 4096, 6144):
                if b in common_b:
                    _boot(
                        f"recovery_v_{b}",
                        sa["recovery_and_elasticity"]["per_problem_v_by_budget"][str(b)],
                        sb["recovery_and_elasticity"]["per_problem_v_by_budget"][str(b)],
                    )
                    _boot(
                        f"term_u_p50_{b}",
                        sa["termination_competence"]["p50"]["by_horizon"][str(b)]["per_problem_u"],
                        sb["termination_competence"]["p50"]["by_horizon"][str(b)]["per_problem_u"],
                    )
                    _boot(
                        f"term_u_p75_{b}",
                        sa["termination_competence"]["p75"]["by_horizon"][str(b)]["per_problem_u"],
                        sb["termination_competence"]["p75"]["by_horizon"][str(b)]["per_problem_u"],
                    )
            for span in ("512_to_4096", "1024_to_6144", "2048_to_6144"):
                if (
                    span in sa["recovery_and_elasticity"]["elasticity_spans"]
                    and span in sb["recovery_and_elasticity"]["elasticity_spans"]
                ):
                    _boot(
                        f"raw_elasticity_{span}",
                        sa["recovery_and_elasticity"]["elasticity_spans"][span]["per_problem_raw_dv"],
                        sb["recovery_and_elasticity"]["elasticity_spans"][span]["per_problem_raw_dv"],
                    )
                    # Bootstrap ratio-of-means actual-token elasticity diff
                    dva = sa["recovery_and_elasticity"]["elasticity_spans"][span]["per_problem_raw_dv"]
                    dla = sa["recovery_and_elasticity"]["elasticity_spans"][span]["per_problem_dl"]
                    dvb = sb["recovery_and_elasticity"]["elasticity_spans"][span]["per_problem_raw_dv"]
                    dlb = sb["recovery_and_elasticity"]["elasticity_spans"][span]["per_problem_dl"]
                    rng = random.Random(42)
                    n = len(dva)
                    ea = statistics.mean(dva) / max(statistics.mean(dla) / 1000.0, 1e-6)
                    eb = statistics.mean(dvb) / max(statistics.mean(dlb) / 1000.0, 1e-6)
                    b_diffs = []
                    for _ in range(2000):
                        idxs = [rng.randrange(n) for _ in range(n)]
                        ba = statistics.mean(dva[k] for k in idxs) / max(statistics.mean(dla[k] for k in idxs) / 1000.0, 1e-6)
                        bb = statistics.mean(dvb[k] for k in idxs) / max(statistics.mean(dlb[k] for k in idxs) / 1000.0, 1e-6)
                        b_diffs.append(ba - bb)
                    b_diffs.sort()
                    se_b = statistics.stdev(b_diffs)
                    lo_b, hi_b = b_diffs[int(0.025 * len(b_diffs))], b_diffs[int(0.975 * len(b_diffs))]
                    pair_metrics[f"actual_tok_elasticity_{span}"] = {
                        "mean_diff": round(ea - eb, 5),
                        "cluster_se": round(se_b, 5),
                        "snr_abs_t": round(abs(ea - eb) / se_b, 3) if se_b > 1e-12 else 0.0,
                        "ci95": [round(lo_b, 5), round(hi_b, 5)],
                        "excludes_zero": bool(lo_b > 0.0 or hi_b < 0.0),
                    }
            pairwise[f"{ta}_minus_{tb}"] = pair_metrics

    result = {
        "analyzed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "common_prefix_bank_audit": bank_audit,
        "policies": summaries,
        "pairwise_sensitivity": pairwise,
    }
    (output_root / "track6_summary.json").write_text(json.dumps(result, indent=2) + "\n")

    # Render report.md
    lines = [
        "# Track 6 (E0-G) — Evaluation Corrections Validation Report",
        "",
        f"- **Common Prefix Bank:** `{bank_audit['n_problems']}` problems, `{bank_audit['source_dataset']}`, `{bank_audit['prefix_source_model']}`",
        f"- **Genuine Wrong Erroneous Prefixes:** `{bank_audit['genuine_wrong_erroneous_prefix_frac']*100:.1f}%` (`{bank_audit['erroneous_prefix_error_types']}`)",
        "",
        "## 1. Correction 3 — Recovery-Budget Curves (`V(s_err, b)`)",
        "",
    ]
    for tag, s in summaries.items():
        lines.append(f"### `{tag}` (max cap `{s['max_evaluated_cap']}`, wall `{s['total_wall_clock_s']:.0f}s`)")
        lines.append("")
        lines.append("| Budget | V(b) | Trunc% | VolStop% | Actual Tok | Floor<=5% | Ceil>=95% | Rep1-2 r |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for b in s["evaluated_budgets"]:
            c = s["recovery_and_elasticity"]["curve_by_budget"][str(b)]
            lines.append(
                f"| {b} | {c['mean_v']*100:.1f}% | {c['truncation_rate']*100:.1f}% | {c['voluntary_stop_rate']*100:.1f}% | "
                f"{c['mean_actual_tokens']:.0f} | {c['floor_le_0.05_frac']*100:.1f}% | {c['ceiling_ge_0.95_frac']*100:.1f}% | "
                f"{c['reproducibility']['pearson_r']:.3f} |"
            )
        lines.append("")
        lines.append("| Span | Raw dV | Residual El | Actual-Tok El (pp/1K) | dL_actual | Raw r |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for sp_name, sp in s["recovery_and_elasticity"]["elasticity_spans"].items():
            lines.append(
                f"| `{sp_name}` | {sp['raw_delta_v']*100:+.1f}pp | {sp['residual_elasticity_agg']*100:+.1f}% | "
                f"{sp['actual_token_elasticity_per_1k']*100:+.2f} | {sp['delta_actual_tokens']:.0f} | "
                f"{sp['raw_reproducibility']['pearson_r']:.3f} |"
            )
        lines.append("")

    lines += ["## 2. Correction 2 — Multi-Horizon Termination Competence (`p50` & `p75`)", ""]
    for tag, s in summaries.items():
        for frac in ("p50", "p75"):
            t = s["termination_competence"][frac]
            lines.append(
                f"### `{tag}` — `{frac}` (`V_stop={t['mean_v_stop']*100:.1f}%`, graded `{t['vstop_graded_rate']*100:.1f}%`, strata `{t['strata_counts']}`)"
            )
            lines.append("")
            lines.append("| Horizon | V_cont | U_cont | Succ% | IncComp% | Starved% | Overthink% | Act Tok | Q(c=0.025) | U_high | U_mid | U_low | r |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for bs, h in t["by_horizon"].items():
                o = h["outcomes_4way"]
                st_h = h["by_vstop_stratum"]["high_ge_0.75"]
                st_m = h["by_vstop_stratum"]["uncertain_mid"]
                st_l = h["by_vstop_stratum"]["low_le_0.25"]
                uh = f"{st_h['mean_u_continue']*100:+.1f}pp" if st_h.get("n_problems", 0) > 0 else "—"
                um = f"{st_m['mean_u_continue']*100:+.1f}pp" if st_m.get("n_problems", 0) > 0 else "—"
                ul = f"{st_l['mean_u_continue']*100:+.1f}pp" if st_l.get("n_problems", 0) > 0 else "—"
                lines.append(
                    f"| {bs} | {h['mean_v_cont']*100:.1f}% | {h['mean_u_continue']*100:+.1f}pp | "
                    f"{o['successful_completion']*100:.1f}% | {o['incorrect_completion']*100:.1f}% | "
                    f"{o['unfinished_budget_starved']*100:.1f}% | {o['unfinished_post_solution_overthinking']*100:.1f}% | "
                    f"{h['actual_tokens_mean']:.0f} | {h['cost_adjusted_u']['c_0.025']*100:+.1f}pp | "
                    f"{uh} | {um} | {ul} | {h['reproducibility']['pearson_r']:.3f} |"
                )
            lines.append("")

    if pairwise:
        lines += ["## 3. Cross-Policy Discriminative Sensitivity (Prefix-Source Bias Explicitly Noted)", ""]
        for p_key, pm in pairwise.items():
            lines.append(f"### `{p_key}`")
            lines.append("")
            lines.append("| Metric | Mean Diff | Cluster SE | SNR (`|t|`) | 95% CI | Excludes 0 |")
            lines.append("|---|---:|---:|---:|---|---|")
            for mk, mv in pm.items():
                lines.append(
                    f"| `{mk}` | {mv['mean_diff']*100:+.2f}pp | {mv['cluster_se']*100:.2f}pp | "
                    f"{mv['snr_abs_t']:.2f} | [{mv['ci95'][0]*100:+.2f}, {mv['ci95'][1]*100:+.2f}]pp | {mv['excludes_zero']} |"
                )
            lines.append("")

    (output_root / "report.md").write_text("\n".join(lines) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Track 6 (E0-G) Evaluation Corrections Validation")
    ap.add_argument("--repo-dir", type=Path, default=Path("/worktree"))
    ap.add_argument("--track5-root", type=Path, default=Path("/worktree/outputs/rlvr/e0f/e0f_cross_domain_v1"))
    ap.add_argument("--output-root", type=Path, default=Path("/worktree/outputs/rlvr/e0g/e0g_eval_corrections_v1"))
    ap.add_argument("--deepseek-dir", type=str, default="/workspace/data/models/DeepSeek-R1-Distill-Qwen-1.5B")
    ap.add_argument("--qwen3-dir", type=str, default="/workspace/data/models/Qwen3-1.7B")
    ap.add_argument("--build-bank", action="store_true")
    ap.add_argument("--run-policy", type=str, default=None, choices=["deepseek_T0.80_p1.00", "qwen3_nt_T0.60"])
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--max-num-seqs", type=int, default=24)
    args = ap.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    bank_path = args.output_root / "common_prefix_bank.jsonl"

    if args.build_bank:
        audit = build_common_deepseek_prefix_bank(
            source_manifest_path=args.track5_root / "manifests" / "math_deepscaler_64.jsonl",
            source_trajs_path=args.track5_root / "rollouts" / "math_deepscaler" / "trajectories.jsonl",
            source_token_dir=args.track5_root / "rollouts" / "math_deepscaler" / "token_data",
            tokenizer_dir=Path(args.deepseek_dir),
            output_root=args.output_root,
        )
        print(json.dumps(audit, indent=2), flush=True)

    if args.run_policy == "deepseek_T0.80_p1.00":
        run_track6_policy(
            repo_dir=args.repo_dir,
            bank_path=bank_path,
            output_root=args.output_root,
            policy_tag="deepseek_r1_1p5b_T0.80_p1.00",
            model_local_dir=args.deepseek_dir,
            model_checkpoint="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
            prompt_family="deepseek_r1",
            temperature=0.80,
            top_p=1.00,
            top_k=-1,
            max_model_len=16384,
            max_num_seqs=args.max_num_seqs,
        )
    elif args.run_policy == "qwen3_nt_T0.60":
        run_track6_policy(
            repo_dir=args.repo_dir,
            bank_path=bank_path,
            output_root=args.output_root,
            policy_tag="qwen3_1p7b_nt_T0.60",
            model_local_dir=args.qwen3_dir,
            model_checkpoint="Qwen/Qwen3-1.7B",
            prompt_family="qwen3_nonthinking",
            temperature=0.60,
            top_p=0.95,
            top_k=-1,
            max_model_len=16384,
            max_num_seqs=min(args.max_num_seqs, 16),
        )

    if args.analyze:
        analyze_track6(args.output_root)
        print(f"[Track6] Wrote {args.output_root / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
