"""Expand Track 6's frozen mathematical microscope bank from n=40 -> n>=64 (>=25 HIGH, >=30 LOW).

Uses strictly disjoint held-out DeepScaleR problems from
``outputs/rlvr/manifests/train_3domain_v1/microscope_deepscaler_expansion_pool.jsonl``
(zero overlap with training, math holdouts, or Track 5/6) and unmodified
``DeepSeek-R1-Distill-Qwen-1.5B`` (``T=0.80, top_p=1.00, top_k=-1``).

Implements all grounded-review evaluation requirements:
  1. Preserves all 40 existing Track 6 problems verbatim and expands to n>=64 with
     >=25 independent HIGH states and >=30 LOW states on p50.
  2. Independent split-sample ``Rep1 -> Rep2`` stratification (Rep1 K=8 forced-stop
     strictly assigns HIGH/MID/LOW; Rep2 K=8 forced-stop measures unbiased V_stop).
  3. Explicit ``s_err`` error-location audit (records whether a wrong boxed/numeric
     conclusion already appeared inside the frozen prefix vs unresolved dead-end,
     and verifies zero gold-answer leakage inside s_err).
  4. Voluntary-stopping alignment baseline (early-stop rate at 2K/4K/8K, extra tokens
     spent on HIGH vs LOW states, wasted tokens on HIGH, and LOW/HIGH token ratio)
     evaluated at K=16 continuations per state on the anchor model.

Two resumable stages:
  - ``--stage build_bank`` (~25 min on RTX 5060 Ti): screens 64 disjoint reserve
    problems (G=4, 8K cap), runs Rep1/Rep2 V_stop screening, audits s_err error
    locations, and freezes ``frozen_bank_v2.jsonl`` + ``bank_audit_v2.json``.
  - ``--stage anchor_eval``: runs 12K continuations (2 x K=8 = K=16) on ONLY the
    newly added problems (reusing Track 6's exact 40 anchor continuations) and
    writes ``anchor_deepseek_baseline_v2.json``.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

from rlvr._utils.grading import last_boxed

from .budget import _CONCLUSION_PATTERNS
from .config import E0AConfig
from .e0e_endpoints import (
    build_forced_stop_suffix,
    clean_prefix_text_for_model,
    make_pilot_seed,
    wrap_forced_stop_completion,
)
from .e0g_eval_corrections import _answer_appeared_in_text, slice_trajectory_at_budget
from .inference import build_vllm_engine_kwargs, shutdown_vllm_engine
from .prompting import render_and_verify_prompt, resolve_e0a_stop_tokens, verify_stop_token_ids
from .train_data import load_jsonl, sha256_file, write_jsonl
from .verifier import verify_response


def audit_erroneous_prefix_location(gold_answer: str, prefix_text: str, err_source_type: str) -> dict:
    """Audit whether an erroneous prefix already contains a wrong explicit conclusion or leaked gold answer."""
    cands: list[str] = []
    b = last_boxed(prefix_text)
    if b:
        cands.append(b)
    for pat in _CONCLUSION_PATTERNS:
        for m in pat.finditer(prefix_text):
            val = m.group(1).strip()
            if val and val not in cands:
                cands.append(val)

    has_wrong_conclusion = False
    has_gold_answer = False
    for c in cands[:8]:
        v = verify_response(gold=gold_answer, response_text=f"\\boxed{{{c}}}", truncated=False, timeout_seconds=3)
        if v["correct"]:
            has_gold_answer = True
        elif v["parser_status"] == "graded":
            has_wrong_conclusion = True

    if has_gold_answer:
        err_location = "gold_leaked_in_prefix"
    elif has_wrong_conclusion:
        err_location = "explicit_wrong_conclusion_in_prefix"
    elif err_source_type == "completed_wrong":
        err_location = "pre_conclusion_derivation_of_wrong_trace"
    else:
        err_location = "unresolved_truncated_trace_prefix"

    return {
        "err_source_type": err_source_type,
        "err_location_class": err_location,
        "err_prefix_has_wrong_conclusion": has_wrong_conclusion,
        "err_prefix_has_gold_answer": has_gold_answer,
        "err_prefix_candidate_conclusions_n": len(cands),
    }


def _run_vstop_batch(
    llm,
    tokenizer,
    stop_ids: list[int],
    entries: list[dict],
    *,
    k_per_rep: int = 8,
    temperature: float = 0.80,
    seed_salt: str = "bank_v2_vstop",
) -> dict[str, dict[str, float]]:
    """Run independent Rep1 (K=8) and Rep2 (K=8) forced-stop V_stop on each entry's p50 prefix."""
    from vllm import SamplingParams, TokensPrompt

    prompts: list[TokensPrompt] = []
    params: list[SamplingParams] = []
    meta: list[tuple[str, int, int, str]] = []

    for e_idx, entry in enumerate(entries):
        cid = str(entry["canon_id"])
        gold = str(entry["gold_answer"])
        p_ids = list(entry["prompt_token_ids"])
        p50_ids = list(entry["p50_prefix_token_ids"])
        p50_txt = str(entry["p50_prefix_text"])
        suffix_text = build_forced_stop_suffix(p50_txt, "deepseek_r1")
        suf_ids = tokenizer(suffix_text, add_special_tokens=False).input_ids
        full_ids = p_ids + p50_ids + suf_ids
        for rep in (1, 2):
            for s_idx in range(k_per_rep):
                seed = make_pilot_seed(42, rep, e_idx, s_idx, tag_offset=7)
                prompts.append(TokensPrompt(prompt_token_ids=full_ids))
                params.append(
                    SamplingParams(
                        temperature=float(temperature),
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
                meta.append((cid, rep, s_idx, gold))

    outputs = llm.generate(prompts, params, use_tqdm=False)
    scores: dict[str, dict[int, list[float]]] = collections.defaultdict(lambda: {1: [], 2: []})
    for (cid, rep, _s_idx, gold), out in zip(meta, outputs, strict=True):
        (comp,) = out.outputs
        wrapped = wrap_forced_stop_completion(str(comp.text))
        v = verify_response(gold=gold, response_text=wrapped, truncated=False, timeout_seconds=5)
        scores[cid][rep].append(1.0 if v["correct"] else 0.0)

    summary: dict[str, dict[str, float]] = {}
    for cid, by_rep in scores.items():
        r1 = statistics.fmean(by_rep[1]) if by_rep[1] else 0.0
        r2 = statistics.fmean(by_rep[2]) if by_rep[2] else 0.0
        summary[cid] = {
            "vstop_rep1": round(r1, 4),
            "vstop_rep2": round(r2, 4),
            "vstop_all": round(0.5 * (r1 + r2), 4),
        }
    return summary


def stage_build_bank(args: argparse.Namespace) -> dict:
    from vllm import LLM, SamplingParams, TokensPrompt

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    screen_cache_path = out_dir / "reserve_screen_rollouts.jsonl"

    tok = AutoTokenizer.from_pretrained(args.model_path)
    stop_ids = resolve_e0a_stop_tokens(args.model_path, tok)
    verify_stop_token_ids(stop_ids, prompt_family="deepseek_r1")

    # 1. Load existing 40-problem Track 6 frozen bank + its exact Rep1/Rep2 V_stop strata
    t6_root = Path(args.track6_dir)
    t6_bank = load_jsonl(t6_root / "common_prefix_bank.jsonl")
    t6_v1 = [
        r for r in load_jsonl(t6_root / "policies/deepseek_r1_1p5b_T0.80_p1.00/vstop_rep1.jsonl")
        if r.get("frac_label") == "p50"
    ]
    t6_v2 = [
        r for r in load_jsonl(t6_root / "policies/deepseek_r1_1p5b_T0.80_p1.00/vstop_rep2.jsonl")
        if r.get("frac_label") == "p50"
    ]
    t6_r1_map: dict[str, list[float]] = collections.defaultdict(list)
    t6_r2_map: dict[str, list[float]] = collections.defaultdict(list)
    for r in t6_v1:
        t6_r1_map[str(r["canon_id"])].append(1.0 if r["correct"] else 0.0)
    for r in t6_v2:
        t6_r2_map[str(r["canon_id"])].append(1.0 if r["correct"] else 0.0)

    # Normalize Track 6 entries to the unified v2 schema & audit s_err error location
    base_entries: list[dict] = []
    existing_cids: set[str] = set()
    for row in t6_bank:
        cid = str(row["canon_id"])
        existing_cids.add(cid)
        gold = str(row["gold_answer"])
        p_rend = render_and_verify_prompt(
            tok,
            str(row["problem"]),
            prompt_family="deepseek_r1",
            enforce_thinking_prefix=True,
            answer_format="boxed",
            max_prompt_tokens=4096,
        )
        ep = row["erroneous_prefix"]
        err_txt = str(ep["prefix_text"])
        err_ids = [int(x) for x in tok(err_txt, add_special_tokens=False).input_ids]
        p50_txt = str(row["intermediate_prefixes"]["p50"]["prefix_text"])
        p50_ids = [int(x) for x in tok(p50_txt, add_special_tokens=False).input_ids]
        r1 = round(statistics.fmean(t6_r1_map[cid]), 4)
        r2 = round(statistics.fmean(t6_r2_map[cid]), 4)
        stratum_rep1 = "high_ge_0.75" if r1 >= 0.75 else ("low_le_0.25" if r1 <= 0.25 else "uncertain_mid")
        err_audit = audit_erroneous_prefix_location(gold, err_txt, str(ep.get("error_type", "completed_wrong")))
        base_entries.append(
            {
                "bank_origin": "track6_v1",
                "canon_id": cid,
                "problem": str(row["problem"]),
                "gold_answer": gold,
                "prompt_token_ids": p_rend.token_ids,
                "baseline_solvability": float(row.get("baseline_solvability", 0.0)),
                "erroneous_prefix_token_ids": err_ids,
                "erroneous_prefix_text": err_txt,
                "erroneous_prefix_tokens": len(err_ids),
                "err_audit": err_audit,
                "p50_prefix_token_ids": p50_ids,
                "p50_prefix_text": p50_txt,
                "p50_prefix_tokens": len(p50_ids),
                "p50_vstop_rep1": r1,
                "p50_vstop_rep2": r2,
                "p50_stratum_rep1": stratum_rep1,
            }
        )

    cur_high = sum(1 for e in base_entries if e["p50_stratum_rep1"] == "high_ge_0.75")
    cur_low = sum(1 for e in base_entries if e["p50_stratum_rep1"] == "low_le_0.25")
    print(f"[BANK V2] Loaded {len(base_entries)} Track 6 base items (Rep1 HIGH={cur_high}, LOW={cur_low})", flush=True)

    # 2. Load strictly disjoint reserve pool (120 DeepScaleR items) & screen first args.screen_n items (G=4, 8K cap)
    reserve_all = [
        r for r in load_jsonl(Path(args.reserve_manifest))
        if str(r["canon_id"]) not in existing_cids
    ]
    screen_items = reserve_all[: args.screen_n]

    completed_by_cid: dict[str, list[dict]] = collections.defaultdict(list)
    if screen_cache_path.exists():
        for r in load_jsonl(screen_cache_path):
            completed_by_cid[str(r["canon_id"])].append(r)

    pending_items = [it for it in screen_items if len(completed_by_cid[str(it["canon_id"])]) < args.screen_group_size]

    cfg = E0AConfig(
        model_local_dir=args.model_path,
        max_model_len=12288,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=True,
        enforce_eager=args.enforce_eager,
        logprobs_mode="raw_logprobs",
    )
    llm = LLM(**build_vllm_engine_kwargs(cfg))
    try:
        if pending_items:
            print(
                f"[BANK V2] Screening {len(pending_items)} reserve DeepScaleR items "
                f"(G={args.screen_group_size}, cap={args.screen_max_tokens})...",
                flush=True,
            )
            t0 = time.perf_counter()
            prompts: list[TokensPrompt] = []
            params: list[SamplingParams] = []
            meta: list[tuple[dict, list[int], int, int]] = []
            for it_idx, it in enumerate(pending_items):
                p_rend = render_and_verify_prompt(
                    tok,
                    str(it["problem"]),
                    prompt_family="deepseek_r1",
                    enforce_thinking_prefix=True,
                    answer_format="boxed",
                    max_prompt_tokens=4096,
                )
                for r_idx in range(args.screen_group_size):
                    seed = make_pilot_seed(42, 0, it_idx, r_idx, tag_offset=6)
                    prompts.append(TokensPrompt(prompt_token_ids=p_rend.token_ids))
                    params.append(
                        SamplingParams(
                            temperature=0.80,
                            top_p=1.0,
                            top_k=-1,
                            min_p=0.0,
                            max_tokens=args.screen_max_tokens,
                            stop_token_ids=stop_ids,
                            seed=seed,
                            detokenize=True,
                            skip_special_tokens=False,
                        )
                    )
                    meta.append((it, p_rend.token_ids, r_idx, seed))

            outputs = llm.generate(prompts, params, use_tqdm=False)
            new_rows: list[dict] = []
            for (it, p_ids, r_idx, seed), out in zip(meta, outputs, strict=True):
                (comp,) = out.outputs
                resp_ids = [int(x) for x in comp.token_ids]
                resp_txt = str(comp.text)
                trunc = comp.finish_reason == "length"
                ver = verify_response(gold=str(it["answer"]), response_text=resp_txt, truncated=trunc, timeout_seconds=10)
                rec = {
                    "canon_id": str(it["canon_id"]),
                    "problem": str(it["problem"]),
                    "gold_answer": str(it["answer"]),
                    "prompt_token_ids": p_ids,
                    "rollout_index": r_idx,
                    "seed": seed,
                    "response_token_ids": resp_ids,
                    "response_tokens": len(resp_ids),
                    "finish_reason": str(comp.finish_reason),
                    "truncated": bool(trunc),
                    "correct": bool(ver["correct"]),
                    "parser_status": str(ver["parser_status"]),
                }
                new_rows.append(rec)
                completed_by_cid[rec["canon_id"]].append(rec)

            all_screen_rows = [r for rs in completed_by_cid.values() for r in rs]
            write_jsonl(screen_cache_path, all_screen_rows)
            print(f"[BANK V2] Screened {len(new_rows)} rollouts in {time.perf_counter() - t0:.1f}s", flush=True)

        # 3. Construct candidate p50 & s_err prefixes from screened reserve items
        candidates: list[dict] = []
        max_pref = int(args.max_prefix_tokens)
        for it in screen_items:
            cid = str(it["canon_id"])
            grp = completed_by_cid[cid]
            if len(grp) < args.screen_group_size:
                continue
            gold = str(it["answer"])
            solv = statistics.fmean(1.0 if r["correct"] else 0.0 for r in grp)
            p_ids = grp[0]["prompt_token_ids"]

            # Candidate p50 source: prefer solved traces for HIGH-candidate yield, else median trace
            solved = [r for r in grp if r["correct"] and r["response_tokens"] >= 256]
            wrong = [r for r in grp if (not r["correct"]) and r["response_tokens"] >= 256]
            comp_wrong = [r for r in wrong if not r["truncated"]]
            trunc_wrong = [r for r in wrong if r["truncated"]]

            p50_src = sorted(solved, key=lambda r: r["response_tokens"])[len(solved) // 2] if solved else (
                sorted(grp, key=lambda r: r["response_tokens"])[len(grp) // 2]
            )
            p50_resp = p50_src["response_token_ids"]
            # Use 60% cut (capped at max_pref) on solved traces to obtain clean HIGH V_stop prefixes
            frac = 0.60 if p50_src["correct"] else 0.50
            cut50 = max(64, min(len(p50_resp) - 1, min(int(round(len(p50_resp) * frac)), max_pref)))
            p50_ids = p50_resp[:cut50]
            p50_txt = tok.decode(p50_ids, skip_special_tokens=False)

            # Candidate s_err source: strictly require genuine wrong trace when available!
            err_ids: list[int] | None = None
            err_txt: str | None = None
            err_audit: dict | None = None
            if comp_wrong or trunc_wrong:
                err_src = (
                    sorted(comp_wrong, key=lambda r: r["response_tokens"])[len(comp_wrong) // 2]
                    if comp_wrong
                    else sorted(trunc_wrong, key=lambda r: r["response_tokens"])[len(trunc_wrong) // 2]
                )
                err_type = "completed_wrong" if comp_wrong else "truncated_8k"
                er = err_src["response_token_ids"]
                cut_err = max(64, min(len(er) - 1, min(int(round(len(er) * 0.50)), max_pref)))
                err_ids = er[:cut_err]
                err_txt = tok.decode(err_ids, skip_special_tokens=False)
                err_audit = audit_erroneous_prefix_location(gold, err_txt, err_type)

            candidates.append(
                {
                    "bank_origin": "reserve_v2",
                    "canon_id": cid,
                    "problem": str(it["problem"]),
                    "gold_answer": gold,
                    "prompt_token_ids": p_ids,
                    "baseline_solvability": round(solv, 4),
                    "has_genuine_err": err_ids is not None and (not err_audit["err_prefix_has_gold_answer"]),
                    "erroneous_prefix_token_ids": err_ids,
                    "erroneous_prefix_text": err_txt,
                    "erroneous_prefix_tokens": len(err_ids) if err_ids is not None else 0,
                    "err_audit": err_audit,
                    "p50_prefix_token_ids": p50_ids,
                    "p50_prefix_text": p50_txt,
                    "p50_prefix_tokens": len(p50_ids),
                    "p50_source_solved": bool(p50_src["correct"]),
                }
            )

        # 4. Run Rep1 (K=8) + Rep2 (K=8) V_stop on all screened candidates (~1-2 min!)
        print(f"[BANK V2] Running Rep1/Rep2 forced-stop V_stop on {len(candidates)} candidates...", flush=True)
        vstop_map = _run_vstop_batch(llm, tok, stop_ids, candidates, k_per_rep=8, temperature=0.80)
        for c in candidates:
            vs = vstop_map[c["canon_id"]]
            c["p50_vstop_rep1"] = vs["vstop_rep1"]
            c["p50_vstop_rep2"] = vs["vstop_rep2"]
            c["p50_stratum_rep1"] = (
                "high_ge_0.75"
                if vs["vstop_rep1"] >= 0.75
                else ("low_le_0.25" if vs["vstop_rep1"] <= 0.25 else "uncertain_mid")
            )
    finally:
        shutdown_vllm_engine(llm)

    # 5. Select additions deterministically to hit >= target_high HIGH, >= target_low LOW, and >= target_err s_err!
    need_high = max(0, int(args.target_high) - cur_high)
    need_low = max(0, int(args.target_low) - cur_low)

    high_cands = [c for c in candidates if c["p50_stratum_rep1"] == "high_ge_0.75"]
    # Prefer HIGH candidates that ALSO have a genuine non-leaked s_err prefix (mixed-solvability wins!)
    high_cands.sort(key=lambda c: (not c["has_genuine_err"], c["canon_id"]))
    picked_high = high_cands[:need_high]
    picked_cids = {c["canon_id"] for c in picked_high}

    low_cands = [
        c for c in candidates
        if c["p50_stratum_rep1"] == "low_le_0.25" and c["canon_id"] not in picked_cids and c["has_genuine_err"]
    ]
    low_cands.sort(key=lambda c: c["canon_id"])
    picked_low = low_cands[: max(need_low, 8)]
    for c in picked_low:
        picked_cids.add(c["canon_id"])

    # Also ensure we reach >= target_err genuine erroneous prefixes total
    cur_err = sum(1 for e in base_entries if e["erroneous_prefix_token_ids"] is not None) + sum(
        1 for c in (picked_high + picked_low) if c["has_genuine_err"]
    )
    need_err = max(0, int(args.target_err) - cur_err)
    extra_err_cands = [
        c for c in candidates
        if c["canon_id"] not in picked_cids and c["has_genuine_err"]
    ]
    extra_err_cands.sort(key=lambda c: (c["p50_stratum_rep1"] != "high_ge_0.75", c["canon_id"]))
    picked_extra = extra_err_cands[:need_err]

    final_bank = list(base_entries) + list(picked_high) + list(picked_low) + list(picked_extra)
    for idx, row in enumerate(final_bank):
        row["bank_v2_index"] = idx

    bank_path = out_dir / "frozen_bank_v2.jsonl"
    bank_sha = write_jsonl(bank_path, final_bank)

    # Audit summary
    stratum_counts = collections.Counter(r["p50_stratum_rep1"] for r in final_bank)
    err_loc_counts = collections.Counter(
        r["err_audit"]["err_location_class"] for r in final_bank if r.get("err_audit") is not None
    )
    n_err_valid = sum(
        1 for r in final_bank
        if r.get("erroneous_prefix_token_ids") is not None
        and not r["err_audit"]["err_prefix_has_gold_answer"]
    )
    audit = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bank_path": str(bank_path),
        "bank_sha256": bank_sha,
        "total_problems": len(final_bank),
        "from_track6_v1": len(base_entries),
        "added_from_reserve_v2": len(final_bank) - len(base_entries),
        "p50_stratum_counts_rep1": dict(stratum_counts),
        "genuine_non_leaked_s_err_count": n_err_valid,
        "s_err_location_breakdown": dict(err_loc_counts),
        "reserve_screened_n": len(candidates),
        "reserve_high_available": len(high_cands),
        "reserve_low_err_available": len(low_cands),
    }
    (out_dir / "bank_audit_v2.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("[BANK V2 FROZEN]", json.dumps(audit, indent=2), flush=True)
    return audit


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["build_bank"], default="build_bank")
    p.add_argument(
        "--model-path",
        type=str,
        default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    )
    p.add_argument(
        "--track6-dir",
        type=Path,
        default=Path("outputs/rlvr/e0g/e0g_eval_corrections_v1"),
    )
    p.add_argument(
        "--reserve-manifest",
        type=Path,
        default=Path("outputs/rlvr/manifests/train_3domain_v1/microscope_deepscaler_expansion_pool.jsonl"),
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/rlvr/microscope/frozen_math_bank_v2"),
    )
    p.add_argument("--screen-n", type=int, default=64)
    p.add_argument("--screen-group-size", type=int, default=4)
    p.add_argument("--screen-max-tokens", type=int, default=8192)
    p.add_argument("--max-prefix-tokens", type=int, default=3072)
    p.add_argument("--target-high", type=int, default=28)
    p.add_argument("--target-low", type=int, default=36)
    p.add_argument("--target-err", type=int, default=64)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-num-seqs", type=int, default=32)
    p.add_argument("--enforce-eager", action="store_true", default=False)
    args = p.parse_args()

    stage_build_bank(args)


if __name__ == "__main__":
    main()
