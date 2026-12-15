"""Track 5 (E0-F) Cross-Domain Qualification: Coding + Logic (+ Matched Math Reference, Physics Untouched).

Qualifies Coding (KodCode/KodCode-Light-RL-10K) and Logic (K-and-K/knights-and-knaves +
Jiayi-Pan/Countdown-Tasks-3to4) alongside a matched single-distribution Math reference
(agentica-org/DeepScaleR-Preview-Dataset, n=64, which also serves as the single-distribution
unmodified DeepSeek source pool for Track 6's common prefix bank).

All four pools are evaluated under the identical provisional starting configuration:
- Model: ``deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B``
- Decoding: ``T = 0.80, top_p = 1.00, top_k = -1``, ``G = 8``, ``max_tokens = 12,288``
- Single-pass post-hoc budget slicing across ``{512, 1024, 2048, 4096, 6144, 8192, 12288}``.

Physics (``UGPhysics/ugphysics``, ``Hothan/OlympiadBench``) is strictly metadata-audited only
(zero rollouts, zero tuning) and preserved as an untouched candidate held-out generalization domain.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import random
import re
import statistics
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from rlvr._utils.data import DecontaminationPolicy, OverlapIndex, decontam_tokenize, tokenize
from rlvr._utils.metrics import compute_repetition_rate

from .advantages import (
    compute_candidate_pkpo_advantages,
    compute_rloo_advantages,
    compute_zerosum_pkpo_advantages,
    pass_at_k_unbiased,
)
from .config import E0AConfig, collect_environment, resolve_git_revision, resolve_model_revision
from .diagnostics import _REFLECTION_RE, _STRATEGY_SWITCH_RE
from .e0d_datasets import (
    _audit_and_dedup_records,
    build_strict_holdout_index,
    canonical_id_from_text,
    check_target_parseable,
)
from .inference import (
    GPUSampler,
    _extract_sampled_logprobs,
    _save_token_npz,
    _write_trajectories_atomic,
    build_vllm_engine_kwargs,
    load_completed_trajectories,
    make_generation_seed,
    make_request_id,
    shutdown_vllm_engine,
)
from .prompting import (
    compute_mode_think_answer_tokens,
    render_and_verify_prompt,
    resolve_e0a_stop_tokens,
    resolve_think_token_ids,
    verify_stop_token_ids,
)
from .verifier import verify_response
from .verifiers_cross_domain import (
    benchmark_coding_verifier_stress_test,
    compute_domain_optimization_weighting,
    evaluate_budget_curve_from_records,
    extract_python_code,
    run_isolated_python_tests,
    verify_countdown_response,
    verify_knights_knaves_response,
    verify_python_code_response,
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
BUDGET_GRID = (512, 1024, 2048, 4096, 6144, 8192, 12288)


# ---------------------------------------------------------------------------
# Prompt builders (clean native instructions, zero format ambiguity)
# ---------------------------------------------------------------------------

def build_coding_prompt_text(question: str, test_info: list[dict] | None) -> str:
    sig_lines: list[str] = []
    if test_info:
        for item in test_info:
            decl = str(item.get("function_declaration", "")).strip()
            if decl:
                sig_lines.append(decl)
    sig_block = ""
    if sig_lines:
        sig_block = (
            "\n\nUse the following exact function/class signature(s):\n```python\n"
            + "\n".join(sig_lines)
            + "\n```"
        )
    return (
        f"{question.strip()}{sig_block}\n\n"
        "Please reason step by step and then provide your complete, self-contained Python 3 implementation "
        "inside a single ```python ... ``` code block. Do not include test code or extra print statements."
    )


def build_knights_knaves_prompt_text(quiz: str, names: list[str]) -> str:
    example_lines = "; ".join(f"{n} is a knight/knave" for n in names)
    return (
        f"{quiz.strip()}\n\n"
        "Please reason step by step to determine unambiguously whether each inhabitant is a knight or a knave. "
        f"Put your final assignment for every inhabitant inside \\boxed{{}} using the exact format: "
        f"\\boxed{{{example_lines}}}."
    )


def build_countdown_prompt_text(nums: list[int], target: int) -> str:
    nums_str = ", ".join(str(x) for x in nums)
    return (
        f"Using each of the numbers [{nums_str}] exactly once with only the basic arithmetic operations "
        f"(+, -, *, /) and parentheses, write a mathematical expression that evaluates to {target}.\n\n"
        "Please reason step by step, and put ONLY your final arithmetic expression inside \\boxed{} "
        "(for example, \\boxed{(44 + 19) + 35})."
    )


# ---------------------------------------------------------------------------
# Manifest preparation (CPU, decontaminated, gold-verified)
# ---------------------------------------------------------------------------

def _build_coding_holdout_index() -> tuple[OverlapIndex, set[str], dict]:
    from datasets import load_dataset

    holdout_rows: list[tuple[str, str, str]] = []
    exact_norms: set[str] = set()
    counts: dict[str, int] = {}
    for repo, field in (("evalplus/mbppplus", "prompt"), ("evalplus/humanevalplus", "prompt")):
        ds = load_dataset(repo, split="test")
        counts[repo] = len(ds)
        for i, row in enumerate(ds):
            txt = str(row.get(field, "") or "")
            if txt.strip():
                holdout_rows.append((repo, str(i), txt))
                exact_norms.add(" ".join(tokenize(txt)))
    return OverlapIndex(holdout_rows), exact_norms, {"sources": counts, "total_holdout_items": sum(counts.values())}


def _is_coding_contaminated(text: str, oi: OverlapIndex, exact_norms: set[str]) -> bool:
    full_toks = tokenize(text)
    if " ".join(full_toks) in exact_norms:
        return True
    policy = DecontaminationPolicy()
    detail = oi.match_detailed(decontam_tokenize(text), policy=policy)
    return bool(detail["excluded"])


def _gold_code_check_worker(item: tuple[int, str, str]) -> tuple[int, dict]:
    idx, sol, test = item
    return idx, run_isolated_python_tests(sol, test, timeout_seconds=4.0, cpu_limit_seconds=3, mem_limit_mb=512)


def prepare_track5_manifests(
    *,
    source_dir: Path,
    gate0_dir: Path,
    output_root: Path,
    sample_seed: int = 42,
    n_math_deepscaler: int = 64,
    coding_per_diff: int = 16,
    kk_per_ppl: int = 12,
    countdown_per_size: int = 24,
) -> dict:
    """Prepare decontaminated, gold-verified manifests for Math (n=64), Coding (n=48), K&K (n=48), Countdown (n=48),
    plus metadata-only Physics preservation audit (zero rollouts)."""
    from datasets import get_dataset_config_names, load_dataset, load_from_disk

    manifests_dir = output_root / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    audits: dict[str, dict] = {}

    # --- 1. Math Reference: DeepScaleR-Preview (n=64, single consistent decontaminated distribution) ---
    overlap_idx, exact_norms, math_holdout_meta = build_strict_holdout_index(
        source_dir,
        extra_holdout_paths=[gate0_dir / "dev.jsonl", gate0_dir / "dapo_test500.jsonl"],
    )
    ds_local_json = source_dir / "track3_candidates" / "agentica-org__DeepScaleR-Preview-Dataset" / "deepscaler.json"
    if ds_local_json.exists():
        raw_ds_hf = json.loads(ds_local_json.read_text())
    else:
        raw_ds_hf = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train")
    raw_math = [
        {
            "source_id": str(idx),
            "problem": str(r.get("problem", "")),
            "answer": str(r.get("answer", "")),
            "level": "unlabeled",
            "domain": "math_deepscaler",
        }
        for idx, r in enumerate(raw_ds_hf)
    ]
    clean_math, math_audit = _audit_and_dedup_records(
        raw_math,
        dataset_name="math_deepscaler",
        overlap_index=overlap_idx,
        exact_norms=exact_norms,
        parse_audit_sample_n=200,
        seed=sample_seed,
    )
    rng_m = random.Random(sample_seed + 501)
    # Deterministically draw 64 strictly parseable problems (fresh seed distinct from Track 3 seed=42)
    shuffled_math = list(clean_math)
    rng_m.shuffle(shuffled_math)
    math_manifest: list[dict] = []
    for rec in shuffled_math:
        if not check_target_parseable(rec["answer"]):
            continue
        math_manifest.append(
            {
                **rec,
                "domain_key": "math_deepscaler",
                "difficulty_stratum": "deepscaler_unlabeled",
                "prompt_text": None,  # uses standard answer_format="boxed"
                "answer_format": "boxed",
                "sample_index": len(math_manifest),
                "decontaminated": True,
            }
        )
        if len(math_manifest) >= n_math_deepscaler:
            break
    (manifests_dir / "math_deepscaler_64.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in math_manifest) + "\n"
    )
    audits["math_deepscaler"] = {
        **math_audit,
        "holdout_meta": math_holdout_meta,
        "selected_n": len(math_manifest),
    }

    # --- 2. Coding: KodCode/KodCode-Light-RL-10K (16 easy + 16 medium + 16 hard = 48, gold-verified!) ---
    code_oi, code_exact, code_holdout_meta = _build_coding_holdout_index()
    kc_ds = load_dataset("KodCode/KodCode-Light-RL-10K", split="train")
    kc_by_diff: dict[str, list[dict]] = {"easy": [], "medium": [], "hard": []}
    seen_q: set[str] = set()
    code_contam = 0
    code_dups = 0
    for idx, row in enumerate(kc_ds):
        diff = str(row.get("gpt_difficulty", "")).strip().lower()
        if diff not in kc_by_diff:
            continue
        q = str(row.get("question", "")).strip()
        sol = str(row.get("solution", "")).strip()
        tst = str(row.get("test", "")).strip()
        if not q or not sol or not tst:
            continue
        norm_q = " ".join(tokenize(q))
        if norm_q in seen_q:
            code_dups += 1
            continue
        seen_q.add(norm_q)
        if _is_coding_contaminated(q, code_oi, code_exact):
            code_contam += 1
            continue
        kc_by_diff[diff].append(
            {
                "source_id": str(row.get("question_id", idx)),
                "subset": str(row.get("subset", "")),
                "difficulty_stratum": diff,
                "question": q,
                "gold_solution": sol,
                "test_code": tst,
                "test_info": row.get("test_info") or [],
            }
        )

    rng_c = random.Random(sample_seed)
    coding_manifest: list[dict] = []
    gold_checked = 0
    gold_passed = 0
    gold_failed_statuses: collections.Counter[str] = collections.Counter()
    for diff in ("easy", "medium", "hard"):
        pool = sorted(kc_by_diff[diff], key=lambda x: canonical_id_from_text(x["question"]))
        rng_c.shuffle(pool)
        # Pre-test up to 3x candidates in parallel so we select exactly coding_per_diff gold-verified items
        cand_slice = pool[: coding_per_diff * 3]
        work = [(i, c["gold_solution"], c["test_code"]) for i, c in enumerate(cand_slice)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
            results = dict(ex.map(_gold_code_check_worker, work))
        picked_diff = 0
        for i, c in enumerate(cand_slice):
            gold_checked += 1
            res = results[i]
            if res["passed"]:
                gold_passed += 1
                if picked_diff < coding_per_diff:
                    prompt_txt = build_coding_prompt_text(c["question"], c["test_info"])
                    coding_manifest.append(
                        {
                            "dataset": "coding_kodcode",
                            "domain_key": "coding_kodcode",
                            "canon_id": canonical_id_from_text(c["question"]),
                            "source_id": c["source_id"],
                            "subset": c["subset"],
                            "difficulty_stratum": diff,
                            "problem": c["question"],
                            "prompt_text": prompt_txt,
                            "answer_format": "raw",
                            "gold_solution": c["gold_solution"],
                            "test_code": c["test_code"],
                            "gold_verify_latency_ms": res["latency_ms"],
                            "sample_index": len(coding_manifest),
                            "decontaminated": True,
                        }
                    )
                    picked_diff += 1
            else:
                gold_failed_statuses[str(res["status"])] += 1
        if picked_diff < coding_per_diff:
            raise RuntimeError(f"KodCode {diff}: only {picked_diff} < {coding_per_diff} gold-verified items")

    (manifests_dir / "coding_kodcode_48.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in coding_manifest) + "\n"
    )
    audits["coding_kodcode"] = {
        "raw_rows": len(kc_ds),
        "duplicates_excluded": code_dups,
        "holdout_contaminated_excluded": code_contam,
        "holdout_meta": code_holdout_meta,
        "clean_counts_by_difficulty": {k: len(v) for k, v in kc_by_diff.items()},
        "gold_candidates_checked": gold_checked,
        "gold_candidates_passed": gold_passed,
        "gold_pass_rate": round(gold_passed / max(gold_checked, 1), 4),
        "gold_failed_statuses": dict(gold_failed_statuses),
        "selected_n": len(coding_manifest),
    }

    # --- 3. Logic A: Knights & Knaves (12 each from 3ppl, 4ppl, 5ppl, 6ppl = 48, decontaminated vs test) ---
    kk_test_norms: set[str] = set()
    for sp in ("3ppl", "4ppl", "5ppl", "6ppl"):
        ds_t = load_dataset("K-and-K/knights-and-knaves", "test", split=sp)
        for row in ds_t:
            kk_test_norms.add(" ".join(tokenize(str(row["quiz"]))))

    rng_kk = random.Random(sample_seed)
    kk_manifest: list[dict] = []
    kk_gold_ok = 0
    kk_contam = 0
    kk_by_ppl: dict[str, int] = {}
    for sp in ("3ppl", "4ppl", "5ppl", "6ppl"):
        ds_tr = load_dataset("K-and-K/knights-and-knaves", "train", split=sp)
        rows = [dict(r) for r in ds_tr]
        rows.sort(key=lambda x: canonical_id_from_text(str(x["quiz"])))
        rng_kk.shuffle(rows)
        picked = 0
        for r in rows:
            quiz = str(r["quiz"]).strip()
            if " ".join(tokenize(quiz)) in kk_test_norms:
                kk_contam += 1
                continue
            names = [str(n) for n in r["names"]]
            sol = [bool(s) for s in r["solution"]]
            gold_txt = f"</think>\n\\boxed{{{str(r['solution_text'])}}}"
            vchk = verify_knights_knaves_response(
                names=names, gold_solution=sol, response_text=gold_txt, truncated=False
            )
            if not vchk["correct"]:
                continue
            kk_gold_ok += 1
            kk_manifest.append(
                {
                    "dataset": "logic_knights_knaves",
                    "domain_key": "logic_knights_knaves",
                    "canon_id": canonical_id_from_text(quiz),
                    "source_id": f"{sp}_{r.get('index', picked)}",
                    "difficulty_stratum": sp,
                    "problem": quiz,
                    "prompt_text": build_knights_knaves_prompt_text(quiz, names),
                    "answer_format": "raw",
                    "names": names,
                    "gold_solution": sol,
                    "gold_solution_text": str(r["solution_text"]),
                    "sample_index": len(kk_manifest),
                    "decontaminated": True,
                }
            )
            picked += 1
            if picked >= kk_per_ppl:
                break
        kk_by_ppl[sp] = picked

    (manifests_dir / "logic_knights_knaves_48.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in kk_manifest) + "\n"
    )
    audits["logic_knights_knaves"] = {
        "test_holdout_items_checked": len(kk_test_norms),
        "test_overlaps_excluded": kk_contam,
        "selected_by_stratum": kk_by_ppl,
        "gold_self_check_passed": kk_gold_ok,
        "selected_n": len(kk_manifest),
    }

    # --- 4. Logic B: Countdown (24 3-num + 24 4-num = 48, exact AST+Fraction verified) ---
    cd_ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train")
    rng_cd = random.Random(sample_seed)
    cd_buckets: dict[int, list[dict]] = {3: [], 4: []}
    seen_cd: set[tuple[tuple[int, ...], int]] = set()
    # Deterministic scan over first 40,000 rows (plenty of 3-num and 4-num tasks)
    for idx in range(min(40_000, len(cd_ds))):
        row = cd_ds[idx]
        nums = [int(x) for x in row["nums"]]
        target = int(row["target"])
        k = len(nums)
        if k not in cd_buckets:
            continue
        key = (tuple(sorted(nums)), target)
        if key in seen_cd:
            continue
        seen_cd.add(key)
        cd_buckets[k].append({"source_id": str(idx), "nums": nums, "target": target})

    cd_manifest: list[dict] = []
    for k in (3, 4):
        pool = cd_buckets[k]
        rng_cd.shuffle(pool)
        for item in pool[:countdown_per_size]:
            ptxt = build_countdown_prompt_text(item["nums"], item["target"])
            cd_manifest.append(
                {
                    "dataset": "logic_countdown",
                    "domain_key": "logic_countdown",
                    "canon_id": canonical_id_from_text(f"countdown_{item['nums']}_{item['target']}"),
                    "source_id": item["source_id"],
                    "difficulty_stratum": f"{k}_nums",
                    "problem": ptxt,
                    "prompt_text": ptxt,
                    "answer_format": "raw",
                    "nums": item["nums"],
                    "target": item["target"],
                    "sample_index": len(cd_manifest),
                    "decontaminated": True,
                }
            )
    (manifests_dir / "logic_countdown_48.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cd_manifest) + "\n"
    )
    audits["logic_countdown"] = {
        "raw_rows_total": len(cd_ds),
        "unique_scanned_3num": len(cd_buckets[3]),
        "unique_scanned_4num": len(cd_buckets[4]),
        "selected_n": len(cd_manifest),
    }

    # --- 5. Physics Candidate Held-Out Generalization Domain (METADATA ONLY — ZERO ROLLOUTS / ZERO TUNING) ---
    physics_meta = {
        "status": "PRESERVED_UNTOUCHED_HELD_OUT_CANDIDATE",
        "rollouts_executed": 0,
        "tuning_performed": False,
        "candidates": {},
    }
    for repo in ("UGPhysics/ugphysics", "Hothan/OlympiadBench"):
        try:
            cfgs = list(get_dataset_config_names(repo))
            physics_meta["candidates"][repo] = {
                "reachable": True,
                "n_configs": len(cfgs),
                "english_physics_configs": [c for c in cfgs if "physics" in c.lower() and "zh" not in c.lower()][:20]
                if "Olympiad" in repo
                else cfgs[:20],
            }
        except Exception as e:
            physics_meta["candidates"][repo] = {"reachable": False, "error": str(e)[:120]}
    (output_root / "physics_metadata_audit.json").write_text(json.dumps(physics_meta, indent=2) + "\n")

    summary = {
        "prepared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sample_seed": sample_seed,
        "audits": audits,
        "physics_metadata": physics_meta,
    }
    (output_root / "dataset_audits.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# ---------------------------------------------------------------------------
# Single-engine warm rollout runner across all 4 Track 5 domains
# ---------------------------------------------------------------------------

def _grade_coding_worker(args: tuple[str, str, bool]) -> dict:
    test_code, raw_text, truncated = args
    return verify_python_code_response(
        test_code=test_code,
        response_text=raw_text,
        truncated=truncated,
        timeout_seconds=4.0,
        cpu_limit_seconds=3,
        mem_limit_mb=512,
    )


def run_track5_rollouts(
    *,
    repo_dir: Path,
    output_root: Path,
    model_local_dir: str,
    model_checkpoint: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    prompt_family: str = "deepseek_r1",
    temperature: float = 0.80,
    top_p: float = 1.00,
    top_k: int = -1,
    max_tokens: int = 12288,
    max_model_len: int = 16384,
    max_num_seqs: int = 32,
    gpu_memory_utilization: float = 0.85,
    rollouts_per_problem: int = 8,
    seed: int = 42,
    domains: list[str] | None = None,
) -> dict:
    """Run ONE warm vLLM engine across all selected Track 5 domains and persist trajectories + token_data."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    manifests_map = {
        "math_deepscaler": output_root / "manifests" / "math_deepscaler_64.jsonl",
        "coding_kodcode": output_root / "manifests" / "coding_kodcode_48.jsonl",
        "logic_knights_knaves": output_root / "manifests" / "logic_knights_knaves_48.jsonl",
        "logic_countdown": output_root / "manifests" / "logic_countdown_48.jsonl",
    }
    selected = domains or list(manifests_map.keys())

    tokenizer = AutoTokenizer.from_pretrained(model_local_dir)
    stop_ids = verify_stop_token_ids(resolve_e0a_stop_tokens(model_local_dir, tokenizer), prompt_family=prompt_family)
    think_open_id, think_close_id = resolve_think_token_ids(tokenizer)
    model_rev = resolve_model_revision(Path(model_local_dir), model_checkpoint)

    cfg = E0AConfig(
        model_checkpoint=model_checkpoint,
        model_local_dir=model_local_dir,
        prompt_family=prompt_family,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=True,
        enforce_eager=False,
        max_new_tokens=max_tokens,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
    )
    llm_kwargs = build_vllm_engine_kwargs(cfg)

    print(f"[Track5] Initializing warm vLLM engine ({model_local_dir}, max_model_len={max_model_len}, max_num_seqs={max_num_seqs})...", flush=True)
    t_init = time.perf_counter()
    llm = LLM(**llm_kwargs)
    engine_init_s = round(time.perf_counter() - t_init, 2)
    print(f"[Track5] Engine ready in {engine_init_s:.1f}s.", flush=True)

    run_profiles: dict[str, dict] = {}
    try:
        for d_idx, dom_key in enumerate(selected):
            mpath = manifests_map[dom_key]
            manifest = [json.loads(l) for l in mpath.open() if l.strip()]
            dom_dir = output_root / "rollouts" / dom_key
            dom_dir.mkdir(parents=True, exist_ok=True)
            traj_path = dom_dir / "trajectories.jsonl"
            save_npz = (dom_key == "math_deepscaler")
            token_dir = dom_dir / "token_data"
            if save_npz:
                token_dir.mkdir(parents=True, exist_ok=True)

            completed = load_completed_trajectories(traj_path, token_dir if save_npz else None)
            pending_items: list[tuple[dict, list[int], int, int, str]] = []
            for p_idx, item in enumerate(manifest):
                text_in = item["prompt_text"] if item.get("prompt_text") else item["problem"]
                ans_fmt = item.get("answer_format", "boxed")
                rp = render_and_verify_prompt(
                    tokenizer,
                    text_in,
                    prompt_family=prompt_family,
                    answer_format=ans_fmt,
                    max_prompt_tokens=3072,
                )
                for r_idx in range(rollouts_per_problem):
                    req_id = make_request_id(item["canon_id"], temperature, r_idx)
                    if req_id in completed:
                        continue
                    gen_seed = make_generation_seed(seed + d_idx * 10_000_000, p_idx, 0, r_idx)
                    pending_items.append((item, rp.token_ids, r_idx, gen_seed, req_id))

            gen_wall_s = 0.0
            verify_wall_s = 0.0
            gpu_stat: dict = {"n_samples": 0}
            new_records: list[dict] = []

            if pending_items:
                prompts = [TokensPrompt(prompt_token_ids=pids) for _, pids, _, _, _ in pending_items]
                sparams = [
                    SamplingParams(
                        n=1,
                        temperature=float(temperature),
                        top_p=float(top_p),
                        top_k=int(top_k),
                        max_tokens=int(max_tokens),
                        seed=int(gseed),
                        stop_token_ids=stop_ids,
                        logprobs=1 if save_npz else None,
                        detokenize=False,
                    )
                    for _, _, _, gseed, _ in pending_items
                ]
                sampler = GPUSampler(interval_s=1.0)
                sampler.start()
                t_gen = time.perf_counter()
                outputs = llm.generate(prompts, sparams, use_tqdm=True)
                gen_wall_s = time.perf_counter() - t_gen
                gpu_stat = sampler.stop()

                # Decode & verify
                t_ver = time.perf_counter()
                decoded_pack = []
                for (item, pids, r_idx, gseed, req_id), out in zip(pending_items, outputs, strict=True):
                    (comp,) = out.outputs
                    resp_ids = list(comp.token_ids)
                    raw_text = tokenizer.decode(resp_ids, skip_special_tokens=False)
                    truncated = comp.finish_reason != "stop"
                    if save_npz:
                        lps = _extract_sampled_logprobs(comp, resp_ids)
                        _save_token_npz(token_dir, req_id, pids, resp_ids, lps)
                    decoded_pack.append((item, pids, r_idx, gseed, req_id, resp_ids, raw_text, truncated, comp.finish_reason))

                if dom_key == "coding_kodcode":
                    work = [(it["test_code"], txt, trunc) for it, _, _, _, _, _, txt, trunc, _ in decoded_pack]
                    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
                        ver_list = list(ex.map(_grade_coding_worker, work))
                else:
                    ver_list = []
                    for it, _, _, _, _, _, txt, trunc, _ in decoded_pack:
                        if dom_key == "math_deepscaler":
                            ver_list.append(verify_response(gold=it["answer"], response_text=txt, truncated=trunc, timeout_seconds=10))
                        elif dom_key == "logic_knights_knaves":
                            ver_list.append(verify_knights_knaves_response(names=it["names"], gold_solution=it["gold_solution"], response_text=txt, truncated=trunc))
                        elif dom_key == "logic_countdown":
                            ver_list.append(verify_countdown_response(nums=it["nums"], target=it["target"], response_text=txt, truncated=trunc))
                        else:
                            raise ValueError(f"Unknown domain {dom_key}")
                verify_wall_s = time.perf_counter() - t_ver

                for (it, pids, r_idx, gseed, req_id, resp_ids, raw_text, truncated, freason), ver in zip(decoded_pack, ver_list, strict=True):
                    ta = compute_mode_think_answer_tokens(
                        resp_ids,
                        raw_text,
                        prompt_family=prompt_family,
                        think_open_tok_id=think_open_id,
                        think_close_tok_id=think_close_id,
                        tokenizer=tokenizer,
                    )
                    rep4 = float(compute_repetition_rate(resp_ids, n=4))
                    has_cjk = bool(_CJK_RE.search(raw_text))
                    new_records.append(
                        {
                            "request_id": req_id,
                            "domain_key": dom_key,
                            "dataset": it["dataset"],
                            "canon_id": it["canon_id"],
                            "source_id": it["source_id"],
                            "difficulty_stratum": it["difficulty_stratum"],
                            "sample_index": int(it["sample_index"]),
                            "rollout_index": int(r_idx),
                            "seed": int(gseed),
                            "temperature": float(temperature),
                            "top_p": float(top_p),
                            "top_k": int(top_k),
                            "prompt_tokens": len(pids),
                            "response_tokens": len(resp_ids),
                            "think_tokens": int(ta["think_tokens"]),
                            "answer_tokens": int(ta["answer_tokens"]),
                            "has_end_think": bool(ta["has_end_think"]),
                            "finish_reason": freason,
                            "truncated": bool(truncated),
                            "correct": bool(ver["correct"]),
                            "reward": float(ver["reward"]),
                            "parser_status": ver.get("parser_status"),
                            "exec_status": ver.get("exec_status"),
                            "extraction_source": ver.get("extraction_source"),
                            "error_type": ver.get("error_type"),
                            "verify_latency_ms": float(ver.get("latency_ms", 0.0)),
                            "extracted_answer": ver.get("extracted_answer"),
                            "rep4": round(rep4, 5),
                            "has_cjk": has_cjk,
                            "has_reflection_cue": bool(_REFLECTION_RE.search(raw_text)),
                            "has_strategy_switch_cue": bool(_STRATEGY_SWITCH_RE.search(raw_text)),
                            "response_text": raw_text if dom_key in ("coding_kodcode", "math_deepscaler") else raw_text[:400],
                        }
                    )

            all_recs = list(completed.values()) + new_records
            all_recs.sort(key=lambda r: (r["sample_index"], r["rollout_index"]))
            _write_trajectories_atomic(traj_path, all_recs)

            tot_gen_toks = sum(int(r["response_tokens"]) for r in all_recs)
            prof = {
                "domain_key": dom_key,
                "n_problems": len(manifest),
                "n_trajectories": len(all_recs),
                "n_newly_generated": len(new_records),
                "engine_init_s": engine_init_s,
                "gen_wall_clock_s": round(gen_wall_s, 2),
                "verify_wall_clock_s": round(verify_wall_s, 3),
                "total_gen_tokens": tot_gen_toks,
                "aggregate_gen_tok_s": round(
                    sum(int(r["response_tokens"]) for r in new_records) / max(gen_wall_s, 1e-6), 1
                )
                if new_records
                else 0.0,
                "gpu": gpu_stat,
                "model_revision": model_rev,
                "decoding": {"temperature": temperature, "top_p": top_p, "top_k": top_k, "max_tokens": max_tokens},
            }
            (dom_dir / "run_profile.json").write_text(json.dumps(prof, indent=2) + "\n")
            run_profiles[dom_key] = prof
            p1 = statistics.mean(float(r["correct"]) for r in all_recs) if all_recs else 0.0
            tr = statistics.mean(float(r["truncated"]) for r in all_recs) if all_recs else 0.0
            print(
                f"[Track5:{dom_key}] DONE {len(all_recs)} trajs | Pass@1={p1*100:.1f}% Trunc={tr*100:.1f}% "
                f"Gen={gen_wall_s:.1f}s ({prof['aggregate_gen_tok_s']} tok/s) Verify={verify_wall_s:.2f}s",
                flush=True,
            )
    finally:
        shutdown_vllm_engine(llm)

    (output_root / "run_profiles.json").write_text(json.dumps(run_profiles, indent=2) + "\n")
    (output_root / "environment.json").write_text(json.dumps(collect_environment(), indent=2) + "\n")
    (output_root / "git_revision.txt").write_text(resolve_git_revision(repo_dir) + "\n")
    return run_profiles


def run_coding_stress_test_from_rollouts(output_root: Path) -> dict:
    """Run the 512-completion isolated coding-verifier stress test using real Track 5 completions."""
    mpath = output_root / "manifests" / "coding_kodcode_48.jsonl"
    tpath = output_root / "rollouts" / "coding_kodcode" / "trajectories.jsonl"
    tests_by_cid = {json.loads(l)["canon_id"]: json.loads(l)["test_code"] for l in mpath.open() if l.strip()}
    real_cases: list[tuple[str, str]] = []
    for line in tpath.open():
        if not line.strip():
            continue
        r = json.loads(line)
        code, _ = extract_python_code(r.get("response_text", ""))
        if code is not None and r["canon_id"] in tests_by_cid:
            real_cases.append((code, tests_by_cid[r["canon_id"]]))
    print(f"[Track5:StressTest] Running 512-item isolated coding verifier stress test ({len(real_cases)} unique extracted real completions)...", flush=True)
    res = benchmark_coding_verifier_stress_test(real_cases, batch_size=512, worker_counts=(4, 8, 16))
    (output_root / "coding_verifier_stress_test.json").write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[Track5:StressTest] DONE | 16w={res['by_workers']['16']['wall_clock_s']}s "
        f"({res['by_workers']['16']['items_per_sec']} items/s) | flake={res['repeat_determinism_check']['flake_rate']}",
        flush=True,
    )
    return res


def analyze_track5(output_root: Path) -> dict:
    """Aggregate complete Track 5 cross-domain metrics, optimization weights, brevity ratios, and budget curves."""
    domains = ["math_deepscaler", "coding_kodcode", "logic_knights_knaves", "logic_countdown"]
    by_domain: dict[str, dict] = {}
    for dom in domains:
        tpath = output_root / "rollouts" / dom / "trajectories.jsonl"
        if not tpath.exists():
            continue
        recs = [json.loads(l) for l in tpath.open() if l.strip()]
        prof = json.loads((output_root / "rollouts" / dom / "run_profile.json").read_text())
        by_prob: dict[str, list[dict]] = collections.defaultdict(list)
        for r in recs:
            by_prob[r["canon_id"]].append(r)

        solvs = []
        p4s = []
        p8s = []
        c_hist = [0] * 9
        for grp in by_prob.values():
            g = len(grp)
            c = sum(1 for r in grp if r["correct"])
            solvs.append(c / max(g, 1))
            if c <= 8:
                c_hist[c] += 1
            if g >= 4:
                p4s.append(pass_at_k_unbiased(g, c, 4))
            if g >= 8:
                p8s.append(pass_at_k_unbiased(g, c, 8))

        solvs_sorted = sorted(solvs)
        q25 = solvs_sorted[int(0.25 * (len(solvs_sorted) - 1))] if solvs_sorted else 0.0
        q75 = solvs_sorted[int(0.75 * (len(solvs_sorted) - 1))] if solvs_sorted else 0.0
        comp = [r for r in recs if not r["truncated"]]
        lens = sorted(int(r["response_tokens"]) for r in recs)

        # Per difficulty stratum breakdown
        by_strat: dict[str, dict] = {}
        strat_groups: dict[str, list[dict]] = collections.defaultdict(list)
        for r in recs:
            strat_groups[str(r["difficulty_stratum"])].append(r)
        for s_name in sorted(strat_groups.keys()):
            s_recs = strat_groups[s_name]
            s_w = compute_domain_optimization_weighting(s_recs, global_cap=12288, k_pkpo=4)
            by_strat[s_name] = {
                "n_problems": s_w["n_problems"],
                "pass_at_1": round(statistics.mean(float(r["correct"]) for r in s_recs), 4),
                "truncation_rate": round(statistics.mean(float(r["truncated"]) for r in s_recs), 4),
                "rloo_informative_frac": s_w["rloo_informative_frac"],
                "zerosum_pkpo_informative_frac": s_w["zerosum_pkpo_informative_frac"],
                "mean_length": round(statistics.mean(int(r["response_tokens"]) for r in s_recs), 1),
            }

        opt_w = compute_domain_optimization_weighting(recs, global_cap=12288, k_pkpo=4)
        b_curve = evaluate_budget_curve_from_records(recs, budgets=BUDGET_GRID, k_pkpo=4)
        by_domain[dom] = {
            "n_problems": len(by_prob),
            "n_trajectories": len(recs),
            "pass_at_1": round(statistics.mean(solvs), 4),
            "pass_at_4": round(statistics.mean(p4s), 4) if p4s else None,
            "pass_at_8": round(statistics.mean(p8s), 4) if p8s else None,
            "completed_accuracy": round(statistics.mean(float(r["correct"]) for r in comp), 4) if comp else 0.0,
            "truncation_rate": round(statistics.mean(float(r["truncated"]) for r in recs), 4),
            "all_wrong_frac": round(c_hist[0] / max(len(by_prob), 1), 4),
            "all_correct_frac": round(c_hist[8] / max(len(by_prob), 1), 4),
            "mixed_frac": round(1.0 - (c_hist[0] + c_hist[8]) / max(len(by_prob), 1), 4),
            "c_histogram": c_hist,
            "solvability_std": round(statistics.stdev(solvs), 4) if len(solvs) > 1 else 0.0,
            "solvability_iqr": round(q75 - q25, 4),
            "length_mean": round(statistics.mean(lens), 1),
            "length_median": round(float(statistics.median(lens)), 1),
            "length_p90": int(lens[int(0.90 * (len(lens) - 1))]),
            "mean_rep4": round(statistics.mean(float(r["rep4"]) for r in recs), 4),
            "cjk_rate": round(statistics.mean(float(r["has_cjk"]) for r in recs), 4),
            "reflection_cue_rate": round(statistics.mean(float(r["has_reflection_cue"]) for r in recs), 4),
            "strategy_switch_cue_rate": round(statistics.mean(float(r["has_strategy_switch_cue"]) for r in recs), 4),
            "parser_status_counts": dict(collections.Counter(r["parser_status"] for r in recs)),
            "exec_or_error_counts": dict(collections.Counter(str(r.get("exec_status") or r.get("error_type") or "none") for r in recs)),
            "verify_wall_clock_s": prof["verify_wall_clock_s"],
            "gen_wall_clock_s": prof["gen_wall_clock_s"],
            "aggregate_gen_tok_s": prof["aggregate_gen_tok_s"],
            "optimization_weighting": opt_w,
            "budget_curve": b_curve,
            "by_stratum": by_strat,
        }

    # Compute relative domain gradient shares under equal 1:1:1 mixing for candidate combinations
    def _mix_shares(dom_list: list[str]) -> dict:
        present = [d for d in dom_list if d in by_domain]
        if not present:
            return {}
        rloo_tot = sum(by_domain[d]["optimization_weighting"]["rloo_mean_abs_adv"] for d in present)
        pkpo_tot = sum(by_domain[d]["optimization_weighting"]["zerosum_pkpo_mean_abs_adv"] for d in present)
        theo_pkpo_tot = sum(by_domain[d]["optimization_weighting"]["theoretical_pkpo_signal_mean"] for d in present)
        brev_g_tot = sum(by_domain[d]["optimization_weighting"]["unit_brevity_adv_global_cap"] for d in present)
        return {
            d: {
                "rloo_adv_share": round(by_domain[d]["optimization_weighting"]["rloo_mean_abs_adv"] / max(rloo_tot, 1e-9), 4),
                "pkpo_adv_share": round(by_domain[d]["optimization_weighting"]["zerosum_pkpo_mean_abs_adv"] / max(pkpo_tot, 1e-9), 4),
                "theo_pkpo_signal_share": round(by_domain[d]["optimization_weighting"]["theoretical_pkpo_signal_mean"] / max(theo_pkpo_tot, 1e-9), 4),
                "global_brevity_share": round(by_domain[d]["optimization_weighting"]["unit_brevity_adv_global_cap"] / max(brev_g_tot, 1e-9), 4),
            }
            for d in present
        }

    stress = None
    spath = output_root / "coding_verifier_stress_test.json"
    if spath.exists():
        stress = json.loads(spath.read_text())

    summary = {
        "analyzed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_config": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B | T=0.80, top_p=1.00, top_k=-1, max_tokens=12288, G=8",
        "by_domain": by_domain,
        "equal_mix_shares_math_code_kk": _mix_shares(["math_deepscaler", "coding_kodcode", "logic_knights_knaves"]),
        "equal_mix_shares_math_code_countdown": _mix_shares(["math_deepscaler", "coding_kodcode", "logic_countdown"]),
        "equal_mix_shares_all4": _mix_shares(domains),
        "coding_verifier_stress_test": stress,
    }
    (output_root / "cross_domain_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Render clean markdown report
    lines = [
        "# Track 5 (E0-F) — Cross-Domain Qualification Report (`DeepSeek-R1-1.5B`, `T=0.80, p=1.00, 12K`)",
        "",
        "## 1. Cross-Domain Empirical Summary (`G = 8`, `max_tokens = 12,288`)",
        "",
        "| Domain | n | Pass@1 | Pass@4 | Pass@8 | CompAcc | Trunc | RLOO Inf (`|A|`) | ZSum PKPO (`|A|`) | Len Mean/Med/P90 | CJK% | Refl/Switch | Verify (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---|---:|",
    ]
    for dom, d in by_domain.items():
        ow = d["optimization_weighting"]
        lines.append(
            f"| `{dom}` | {d['n_problems']} | {d['pass_at_1']*100:.1f}% | {d['pass_at_4']*100:.1f}% | "
            f"{d['pass_at_8']*100:.1f}% | {d['completed_accuracy']*100:.1f}% | {d['truncation_rate']*100:.1f}% | "
            f"{ow['rloo_informative_frac']*100:.1f}% ({ow['rloo_mean_abs_adv']:.3f}) | "
            f"{ow['zerosum_pkpo_informative_frac']*100:.1f}% ({ow['zerosum_pkpo_mean_abs_adv']:.3f}) | "
            f"{d['length_mean']:.0f}/{d['length_median']:.0f}/{d['length_p90']} | {d['cjk_rate']*100:.1f}% | "
            f"{d['reflection_cue_rate']*100:.0f}%/{d['strategy_switch_cue_rate']*100:.0f}% | {d['verify_wall_clock_s']:.2f} |"
        )

    lines += [
        "",
        "## 2. Equal-Mix (1:1:1) Objective & Brevity Gradient Shares (`Math` + `Coding` + `K&K`)",
        "",
        "| Domain | RLOO `|A|` Share | ZSum PKPO `|A|` Share | Theo PKPO Signal Share | Global-12K Brevity Share | Brev/RLOO @ λ=0.20 (Global / Dom-P90) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for dom, sh in summary["equal_mix_shares_math_code_kk"].items():
        b20 = by_domain[dom]["optimization_weighting"]["brevity_by_lambda"]["0.20"]
        lines.append(
            f"| `{dom}` | {sh['rloo_adv_share']*100:.1f}% | {sh['pkpo_adv_share']*100:.1f}% | "
            f"{sh['theo_pkpo_signal_share']*100:.1f}% | {sh['global_brevity_share']*100:.1f}% | "
            f"{b20['global_cap_ratio_to_rloo']} / {b20['domain_p90_ratio_to_rloo']} |"
        )

    lines += [
        "",
        "## 3. From-Scratch Accuracy-vs-Budget Curves (Single-Pass Post-Hoc Slicing)",
        "",
        "| Domain | 512 | 1K | 2K | 4K | 6K | 8K | 12K |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dom, d in by_domain.items():
        bc = d["budget_curve"]["by_budget"]
        vals = " | ".join(f"{bc[str(b)]['pass_at_1']*100:.1f}%" for b in BUDGET_GRID)
        lines.append(f"| `{dom}` | {vals} |")

    if stress:
        lines += [
            "",
            "## 4. Isolated Coding Verifier Stress Test (`batch_size = 512`)",
            "",
            "| Workers | Wall Clock (s) | Items/s | p50 (ms) | p95 (ms) | Max (ms) | Timeouts | Repeat Flake Rate |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        flk = stress["repeat_determinism_check"]["flake_rate"]
        for nw, st in stress["by_workers"].items():
            lines.append(
                f"| {nw} | {st['wall_clock_s']} | {st['items_per_sec']} | {st['p50_latency_ms']} | "
                f"{st['p95_latency_ms']} | {st['max_latency_ms']} | {st['timeout_count']} | {flk} |"
            )

    (output_root / "report.md").write_text("\n".join(lines) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Track 5 (E0-F) Cross-Domain Qualification")
    ap.add_argument("--repo-dir", type=Path, default=Path("/worktree"))
    ap.add_argument("--source-dir", type=Path, default=Path("/workspace/data/source"))
    ap.add_argument("--gate0-dir", type=Path, default=Path("/workspace/data/gate0-final"))
    ap.add_argument("--output-root", type=Path, default=Path("/worktree/outputs/rlvr/e0f/e0f_cross_domain_v1"))
    ap.add_argument("--model-local-dir", type=str, default="/workspace/data/models/DeepSeek-R1-Distill-Qwen-1.5B")
    ap.add_argument("--prepare-manifests", action="store_true")
    ap.add_argument("--run-rollouts", action="store_true")
    ap.add_argument("--stress-test-coding", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--domains", nargs="*", default=None)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    args = ap.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.prepare_manifests:
        res = prepare_track5_manifests(
            source_dir=args.source_dir,
            gate0_dir=args.gate0_dir,
            output_root=args.output_root,
        )
        print(json.dumps({k: v.get("selected_n") for k, v in res["audits"].items()}, indent=2), flush=True)
    if args.run_rollouts:
        run_track5_rollouts(
            repo_dir=args.repo_dir,
            output_root=args.output_root,
            model_local_dir=args.model_local_dir,
            domains=args.domains,
            max_num_seqs=args.max_num_seqs,
        )
    if args.stress_test_coding:
        run_coding_stress_test_from_rollouts(args.output_root)
    if args.analyze:
        analyze_track5(args.output_root)
        print(f"[Track5] Wrote {args.output_root / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
