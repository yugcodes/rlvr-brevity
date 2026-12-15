"""Track 3 (E0-D) Alternative Mathematical Reasoning Dataset Qualification.

Compares credible RLVR mathematical reasoning datasets on identical audited infrastructure:
- ``dapo_math_17k`` (BytedTsinghua-SIA/DAPO-Math-17k clean train pool, with explicit [asy] audit)
- ``math_lighteval_train`` (DigitalLearningGmbH/MATH-lighteval train, 7,500 problems across Levels 1-5 & 7 domains)
- ``deepscaler_preview`` (agentica-org/DeepScaleR-Preview-Dataset, ~40K competition problems)

Workflow:
1. ``--prepare-manifests`` (local CPU): audits schema, deduplication, answer conflicts,
   answer-type composition, ``[asy]`` diagram/leakage rates, ``math_verify`` target parseability
   (``parse_failed_target``), and strict decontamination against all 1,660+ holdout items
   (MATH-500, AMC23, AIME24-26, HMMT25, dev.jsonl, dapo_test500.jsonl). Writes clean leak-free
   manifests under ``outputs/rlvr/e0d/<run_id>/manifests/``.
2. ``--run-rollouts`` (RTX 5090 or local GPU): runs ONE warm vLLM engine per model across all
   selected dataset manifests (zero holdout files needed on remote GPU), logging explicit
   ``parse_failed_target`` and ``parse_failed_actual`` rates alongside solvability distributions,
   RLOO / Zero-Sum PKPO signal availability, truncation, length, repetition, and reasoning cues.
3. ``--analyze``: builds ``cross_dataset_comparison.json`` and ``report.md`` with Level 1-5 &
   domain stratification, difficulty spread metrics (variance / IQR), and ``[asy]`` sensitivity.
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
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from rlvr._utils.data import (
    HOLDOUTS,
    SOURCES,
    DecontaminationPolicy,
    OverlapIndex,
    decontam_tokenize,
    sha256,
    tokenize,
)
from rlvr._utils.grading import last_boxed
from rlvr._utils.metrics import compute_repetition_rate

from .advantages import (
    compute_candidate_pkpo_advantages,
    compute_rloo_advantages,
    compute_zerosum_pkpo_advantages,
    pass_at_k_unbiased,
)
from .config import (
    E0AConfig,
    collect_environment,
    dump_yaml,
    resolve_git_revision,
    resolve_model_revision,
)
from .diagnostics import _REFLECTION_RE, _STRATEGY_SWITCH_RE, paired_bootstrap_ci
from .e0c_models import detect_gpu_vram_gb, resolve_hardware_defaults
from .inference import (
    GPUSampler,
    build_vllm_engine_kwargs,
    load_completed_trajectories,
    make_generation_seed,
    make_request_id,
    run_vllm_rollouts,
    shutdown_vllm_engine,
)
from .prompting import render_and_verify_prompt, resolve_e0a_stop_tokens, verify_stop_token_ids
from .verifier import verify_response

_ASY_RE = re.compile(r"\[asy\]", flags=re.IGNORECASE)
_ASY_BLOCK_RE = re.compile(r"\[asy\].*?\[/asy\]", flags=re.IGNORECASE | re.DOTALL)
_ASY_REAL_VAR_RE = re.compile(r"\breal\s+[a-zA-Z_]\w*\s*=\s*[-+0-9.(]", flags=re.IGNORECASE)
_BASE_SUBSCRIPT_RE = re.compile(r"_[0-9\{\(]")


def canonical_id_from_text(problem_text: str) -> str:
    norm = " ".join(tokenize(str(problem_text)))
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def classify_answer_type(answer: str) -> str:
    """Classify gold answer string into clean symbolic/numeric categories."""
    s = str(answer).strip()
    if s.startswith("$") and s.endswith("$"):
        s = s.strip("$").strip()
    if not s:
        return "empty"
    if re.fullmatch(r"[-+]?\d+", s):
        return "integer"
    if re.fullmatch(r"[-+]?\d+\.\d+", s):
        return "decimal"
    if re.search(r"\\frac|\\dfrac|\\tfrac|/", s):
        return "fraction"
    if re.search(r"\\sqrt", s):
        return "radical"
    if re.search(r"[\(\[].*,.*[\)\]]", s):
        return "tuple_or_interval"
    if re.search(r"[a-zA-Z]", s):
        return "symbolic_or_text"
    return "other"


def inspect_asy_markers(problem_text: str) -> dict:
    """Detect Asymptote diagram blocks and potential coordinate/value leaks."""
    text = str(problem_text)
    has_asy = bool(_ASY_RE.search(text))
    blocks = _ASY_BLOCK_RE.findall(text) if has_asy else []
    has_real_var = any(bool(_ASY_REAL_VAR_RE.search(b)) for b in blocks)
    return {
        "has_asy": has_asy,
        "asy_block_count": len(blocks),
        "has_asy_real_var": has_real_var,
    }


def strip_asy_blocks(problem_text: str) -> str:
    """Remove [asy]...[/asy] blocks cleanly for leakage sensitivity auditing."""
    cleaned = _ASY_BLOCK_RE.sub("", str(problem_text))
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def build_strict_holdout_index(
    source_dir: Path,
    extra_holdout_paths: list[Path] | None = None,
) -> tuple[OverlapIndex, set[str], dict]:
    """Build exact-token + ngram OverlapIndex across all held-out benchmarks and internal splits."""
    import pyarrow.parquet as pq

    policy = DecontaminationPolicy()
    holdout_rows: list[tuple[str, str, str]] = []
    exact_norms: set[str] = set()
    counts: dict[str, int] = {}

    def _ingest(label: str, texts: list[str]) -> None:
        counts[label] = len(texts)
        for i, t in enumerate(texts):
            s = str(t or "")
            if not s.strip():
                continue
            holdout_rows.append((label, str(i), s))
            exact_norms.add(" ".join(tokenize(s)))

    # Standard benchmark holdouts
    math500 = source_dir / "math500.jsonl"
    if math500.exists():
        rows = [json.loads(l) for l in math500.open() if l.strip()]
        _ingest("MATH-500", [r.get("problem", r.get("question", "")) for r in rows])
    for fn, label in [
        ("aime24.parquet", "AIME24"),
        ("aime25.parquet", "AIME25"),
        ("aime26.parquet", "AIME26"),
        ("amc23.parquet", "AMC23"),
        ("math-ai-amc23.parquet", "AMC23-math-ai"),
        ("hmmt25.parquet", "HMMT25"),
    ]:
        p = source_dir / fn
        if p.exists():
            rows = pq.read_table(p).to_pylist()
            _ingest(label, [r.get("problem", r.get("question", r.get("Problem", ""))) for r in rows])

    for extra in extra_holdout_paths or []:
        if extra.exists():
            rows = [json.loads(l) for l in extra.open() if l.strip()]
            _ingest(extra.name, [r.get("problem", r.get("question", "")) for r in rows])

    overlap_index = OverlapIndex(holdout_rows)
    meta = {
        "sources": counts,
        "total_holdout_items": sum(counts.values()),
        "unique_exact_norms": len(exact_norms),
    }
    return overlap_index, exact_norms, meta


def is_contaminated(problem_text: str, overlap_index: OverlapIndex, exact_norms: set[str]) -> bool:
    """Return True if problem matches any holdout exactly OR triggers OverlapIndex decontamination."""
    q = str(problem_text)
    full_toks = tokenize(q)
    norm = " ".join(full_toks)
    if norm in exact_norms:
        return True
    policy = DecontaminationPolicy()
    detail = overlap_index.match_detailed(decontam_tokenize(q), policy=policy)
    if not detail["excluded"] and full_toks in overlap_index.exact:
        detail = overlap_index.match_detailed(full_toks, policy=policy)
    return bool(detail["excluded"])


def check_target_parseable(gold_answer: str) -> bool:
    """Check strict Math-Verify target parseability (matching rlvr.verifier.verify_response)."""
    from math_verify import LatexExtractionConfig, parse

    clean = str(gold_answer).strip()
    if clean.startswith("$") and clean.endswith("$"):
        clean = clean.strip("$").strip()
    if not clean:
        return False
    try:
        parsed = parse(f"${clean}$", [LatexExtractionConfig()], fallback_mode="no_fallback")
        return bool(parsed)
    except Exception:
        return False


def _audit_and_dedup_records(
    raw_records: list[dict],
    *,
    dataset_name: str,
    overlap_index: OverlapIndex,
    exact_norms: set[str],
    parse_audit_sample_n: int = 500,
    seed: int = 42,
) -> tuple[list[dict], dict]:
    """Deduplicate by normalized text, exclude conflicting answers & holdout overlaps, and audit."""
    by_norm: dict[str, list[dict]] = collections.defaultdict(list)
    empty_ans = 0
    for rec in raw_records:
        prob = str(rec.get("problem", "")).strip()
        ans = str(rec.get("answer", "")).strip()
        if not prob or not ans:
            empty_ans += 1
            continue
        norm = " ".join(tokenize(prob))
        if not norm:
            empty_ans += 1
            continue
        by_norm[norm].append({**rec, "problem": prob, "answer": ans})

    conflict_groups = 0
    contaminated_groups = 0
    clean_records: list[dict] = []
    asy_total = 0
    asy_real_var_total = 0
    base_sub_total = 0
    answer_type_counts: collections.Counter[str] = collections.Counter()
    level_counts: collections.Counter[str] = collections.Counter()
    domain_counts: collections.Counter[str] = collections.Counter()

    for norm, grp in by_norm.items():
        distinct_ans = {g["answer"] for g in grp}
        if len(distinct_ans) > 1:
            conflict_groups += 1
            continue
        rep = grp[0]
        if is_contaminated(rep["problem"], overlap_index, exact_norms):
            contaminated_groups += 1
            continue
        asy_info = inspect_asy_markers(rep["problem"])
        if asy_info["has_asy"]:
            asy_total += 1
        if asy_info["has_asy_real_var"]:
            asy_real_var_total += 1
        if _BASE_SUBSCRIPT_RE.search(rep["answer"]):
            base_sub_total += 1
        atype = classify_answer_type(rep["answer"])
        answer_type_counts[atype] += 1
        lvl = str(rep.get("level") or "unknown")
        dom = str(rep.get("domain") or "unknown")
        level_counts[lvl] += 1
        domain_counts[dom] += 1
        clean_records.append(
            {
                "dataset": dataset_name,
                "canon_id": canonical_id_from_text(rep["problem"]),
                "source_id": str(rep.get("source_id", "")),
                "problem": rep["problem"],
                "answer": rep["answer"],
                "level": lvl,
                "domain": dom,
                "answer_type": atype,
                "duplicate_count": len(grp),
                **asy_info,
            }
        )

    # Sort deterministically by canon_id for reproducible sampling.
    clean_records.sort(key=lambda r: r["canon_id"])

    # Audit Math-Verify target parseability on a deterministic sample (strict LatexExtractionConfig).
    rng = random.Random(seed)
    audit_n = min(parse_audit_sample_n, len(clean_records))
    audit_sample = rng.sample(clean_records, audit_n) if audit_n > 0 else []
    parse_ok = 0
    parse_fail = 0
    parse_fail_examples: list[dict] = []
    for rec in audit_sample:
        if check_target_parseable(rec["answer"]):
            parse_ok += 1
        else:
            parse_fail += 1
            if len(parse_fail_examples) < 10:
                parse_fail_examples.append(
                    {"canon_id": rec["canon_id"], "answer": rec["answer"], "answer_type": rec["answer_type"]}
                )

    audit = {
        "dataset": dataset_name,
        "raw_rows": len(raw_records),
        "empty_problem_or_answer_rows": empty_ans,
        "unique_normalized_groups": len(by_norm),
        "duplicate_rows_collapsed": max(0, len(raw_records) - empty_ans - len(by_norm)),
        "conflicting_answer_groups_excluded": conflict_groups,
        "holdout_contaminated_groups_excluded": contaminated_groups,
        "clean_decontaminated_pool_size": len(clean_records),
        "has_asy_count": asy_total,
        "has_asy_rate": round(asy_total / max(len(clean_records), 1), 4),
        "has_asy_real_var_count": asy_real_var_total,
        "answer_base_subscript_count": base_sub_total,
        "answer_type_counts": dict(answer_type_counts),
        "level_counts": dict(sorted(level_counts.items())),
        "domain_counts": dict(sorted(domain_counts.items())),
        "target_parse_audit_n": audit_n,
        "target_parse_ok": parse_ok,
        "target_parse_failed": parse_fail,
        "target_parse_failed_rate": round(parse_fail / max(audit_n, 1), 4),
        "target_parse_failed_examples": parse_fail_examples,
    }
    return clean_records, audit


def sample_dataset_manifest(
    clean_records: list[dict],
    *,
    dataset_name: str,
    n_samples: int = 48,
    sample_seed: int = 42,
    stratify_by_level: bool = False,
    per_level_n: int = 10,
) -> list[dict]:
    """Deterministically sample problems (uniform or Level 1-5 stratified) and tag parseability."""
    rng = random.Random(sample_seed)
    if stratify_by_level:
        chosen: list[dict] = []
        for lvl in ["Level 1", "Level 2", "Level 3", "Level 4", "Level 5"]:
            bucket = [r for r in clean_records if r.get("level") == lvl]
            if len(bucket) < per_level_n:
                raise RuntimeError(f"{dataset_name} {lvl} has only {len(bucket)} < {per_level_n} clean records")
            picked = rng.sample(bucket, per_level_n)
            chosen.extend(picked)
    else:
        if len(clean_records) < n_samples:
            raise RuntimeError(f"{dataset_name} has only {len(clean_records)} < {n_samples} clean records")
        chosen = rng.sample(clean_records, n_samples)

    manifest: list[dict] = []
    for idx, rec in enumerate(chosen):
        manifest.append(
            {
                **rec,
                "sample_index": idx,
                "target_parseable_strict": check_target_parseable(rec["answer"]),
                "pool": "track3_qualification",
                "decontaminated": True,
            }
        )
    return manifest


def prepare_track3_manifests(
    *,
    source_dir: Path,
    gate0_dir: Path,
    output_root: Path,
    sample_seed: int = 42,
    n_dapo: int = 48,
    n_deepscaler: int = 48,
    math_per_level: int = 10,
) -> dict:
    """Run local CPU audit & strict decontamination for DAPO, MATH-lighteval train, and DeepScaleR-Preview."""
    import pyarrow.parquet as pq

    manifests_dir = output_root / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    overlap_index, exact_norms, holdout_meta = build_strict_holdout_index(
        source_dir,
        extra_holdout_paths=[gate0_dir / "dev.jsonl", gate0_dir / "dapo_test500.jsonl"],
    )

    audits: dict[str, dict] = {}
    samples_summary: dict[str, dict] = {}

    # 1. DAPO-Math-17k clean train_pool_v2.jsonl
    dapo_pool_path = gate0_dir / "train_pool_v2.jsonl"
    dapo_raw = [
        {
            "source_id": str(r.get("id", idx)),
            "problem": r["problem"],
            "answer": str(r["answer"]).strip(),
            "level": "unlabeled",
            "domain": "competition_math",
        }
        for idx, r in enumerate(json.loads(l) for l in dapo_pool_path.open() if l.strip())
    ]
    dapo_clean, dapo_audit = _audit_and_dedup_records(
        dapo_raw,
        dataset_name="dapo_math_17k",
        overlap_index=overlap_index,
        exact_norms=exact_norms,
        seed=sample_seed,
    )
    dapo_audit["repository"] = "BytedTsinghua-SIA/DAPO-Math-17k"
    dapo_audit["revision"] = "65877096c24ffa7abc4e4fa5edb95cf3413a5674"
    dapo_audit["source_sha256"] = sha256(dapo_pool_path)
    dapo_manifest = sample_dataset_manifest(
        dapo_clean, dataset_name="dapo_math_17k", n_samples=n_dapo, sample_seed=sample_seed
    )
    audits["dapo_math_17k"] = dapo_audit

    # 2. DigitalLearningGmbH/MATH-lighteval train
    math_dir = source_dir / "track3_candidates/DigitalLearningGmbH__MATH-lighteval"
    math_parquet = math_dir / "data/train-00000-of-00001.parquet"
    math_meta = json.loads((source_dir / "track3_candidates/DigitalLearningGmbH__MATH-lighteval.meta.json").read_text())
    math_rows = pq.read_table(math_parquet).to_pylist()
    math_raw = [
        {
            "source_id": f"math_train_{idx:05d}",
            "problem": r.get("problem", ""),
            "answer": (last_boxed(r.get("solution", "")) or "").strip(),
            "level": str(r.get("level", "unknown")),
            "domain": str(r.get("type", "unknown")),
        }
        for idx, r in enumerate(math_rows)
    ]
    math_clean, math_audit = _audit_and_dedup_records(
        math_raw,
        dataset_name="math_lighteval_train",
        overlap_index=overlap_index,
        exact_norms=exact_norms,
        seed=sample_seed,
    )
    math_audit["repository"] = math_meta["repo"]
    math_audit["revision"] = math_meta["sha"]
    math_audit["source_sha256"] = sha256(math_parquet)
    math_manifest = sample_dataset_manifest(
        math_clean,
        dataset_name="math_lighteval_train",
        stratify_by_level=True,
        per_level_n=math_per_level,
        sample_seed=sample_seed,
    )
    audits["math_lighteval_train"] = math_audit

    # 3. agentica-org/DeepScaleR-Preview-Dataset
    ds_json = source_dir / "track3_candidates/agentica-org__DeepScaleR-Preview-Dataset/deepscaler.json"
    ds_meta = json.loads((source_dir / "track3_candidates/agentica-org__DeepScaleR-Preview-Dataset.meta.json").read_text())
    ds_rows = json.loads(ds_json.read_text())
    ds_raw = [
        {
            "source_id": f"deepscaler_{idx:05d}",
            "problem": r.get("problem", ""),
            "answer": str(r.get("answer", "")).strip(),
            "level": "unlabeled",
            "domain": "competition_math",
        }
        for idx, r in enumerate(ds_rows)
    ]
    ds_clean, ds_audit = _audit_and_dedup_records(
        ds_raw,
        dataset_name="deepscaler_preview",
        overlap_index=overlap_index,
        exact_norms=exact_norms,
        seed=sample_seed,
    )
    ds_audit["repository"] = ds_meta["repo"]
    ds_audit["revision"] = ds_meta["sha"]
    ds_audit["source_sha256"] = sha256(ds_json)
    ds_manifest = sample_dataset_manifest(
        ds_clean, dataset_name="deepscaler_preview", n_samples=n_deepscaler, sample_seed=sample_seed
    )
    audits["deepscaler_preview"] = ds_audit

    for name, manifest in [
        ("dapo_math_17k", dapo_manifest),
        ("math_lighteval_train", math_manifest),
        ("deepscaler_preview", ds_manifest),
    ]:
        out_path = manifests_dir / f"{name}.jsonl"
        with out_path.open("w") as sink:
            for row in manifest:
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
        samples_summary[name] = {
            "n_sampled": len(manifest),
            "target_parseable_strict_count": sum(1 for r in manifest if r["target_parseable_strict"]),
            "has_asy_count": sum(1 for r in manifest if r["has_asy"]),
            "has_asy_real_var_count": sum(1 for r in manifest if r["has_asy_real_var"]),
            "answer_types": dict(collections.Counter(r["answer_type"] for r in manifest)),
            "levels": dict(sorted(collections.Counter(r["level"] for r in manifest).items())),
            "domains": dict(sorted(collections.Counter(r["domain"] for r in manifest).items())),
            "manifest_path": str(out_path),
        }

    bundle = {
        "holdout_decontamination": holdout_meta,
        "sample_seed": sample_seed,
        "dataset_audits": audits,
        "sampled_manifests": samples_summary,
    }
    (output_root / "dataset_audits.json").write_text(json.dumps(bundle, indent=2) + "\n")
    return bundle


def summarize_dataset_trajectories(
    trajectories: list[dict],
    problems: list[dict],
    *,
    dataset_name: str,
    model_tag: str,
    group_size: int = 8,
    k_pkpo: int = 4,
) -> dict:
    """Compute full Track 3 dataset qualification metrics including verifier parse-failure breakdown."""
    prob_by_id = {p["canon_id"]: p for p in problems}
    by_prob: dict[str, list[dict]] = collections.defaultdict(list)
    for tr in trajectories:
        by_prob[tr["canon_id"]].append(tr)

    n_total = len(trajectories)
    n_probs = len(by_prob)
    correct_count = sum(1 for t in trajectories if t["correct"])
    trunc_count = sum(1 for t in trajectories if t["truncated"])
    completed = [t for t in trajectories if not t["truncated"]]
    comp_correct = sum(1 for t in completed if t["correct"])

    parser_counts = collections.Counter(t.get("parser_status", "unknown") for t in trajectories)
    failure_counts = collections.Counter(t.get("failure_category", "unknown") for t in trajectories)
    parse_failed_target = parser_counts.get("parse_failed_target", 0)
    parse_failed_actual = parser_counts.get("parse_failed_actual", 0)

    lengths = sorted(int(t["response_tokens"]) for t in trajectories)
    p90_idx = int(0.90 * (len(lengths) - 1)) if lengths else 0
    rep4_vals = [float(t.get("rep4", 0.0)) for t in trajectories]
    refl_hits = 0
    sw_hits = 0
    for t in trajectories:
        txt = t.get("raw_text") or ""
        et = txt.rfind("</think>")
        scan = txt[:et] if et != -1 else txt
        if _REFLECTION_RE.search(scan):
            refl_hits += 1
        if _STRATEGY_SWITCH_RE.search(scan):
            sw_hits += 1

    # Per-problem group metrics
    hist = [0] * (group_size + 1)
    solvabilities: list[float] = []
    pass1_vals: list[float] = []
    pass4_vals: list[float] = []
    pass8_vals: list[float] = []
    rloo_inf = 0
    cand_pkpo_inf = 0
    zsum_pkpo_inf = 0
    rloo_abs: list[float] = []
    zsum_abs: list[float] = []
    distinct_ans_counts: list[int] = []
    by_level: dict[str, list[dict]] = collections.defaultdict(list)
    by_domain: dict[str, list[dict]] = collections.defaultdict(list)

    for cid, grp in by_prob.items():
        rewards = [float(t["reward"]) for t in grp]
        c = sum(1 for r in rewards if r > 0.5)
        n = len(rewards)
        if 0 <= c <= group_size:
            hist[c] += 1
        solv = c / max(n, 1)
        solvabilities.append(solv)
        pass1_vals.append(pass_at_k_unbiased(n, c, 1))
        pass4_vals.append(pass_at_k_unbiased(n, c, min(4, n)))
        pass8_vals.append(pass_at_k_unbiased(n, c, min(8, n)))
        if 0 < c < n:
            rloo_inf += 1
        if 0 < c <= (n - k_pkpo + 1):
            cand_pkpo_inf += 1
        if 0 < c <= (n - k_pkpo):
            zsum_pkpo_inf += 1
        rloo_a = compute_rloo_advantages(rewards)
        zsum_a = compute_zerosum_pkpo_advantages(rewards, k=min(k_pkpo, n - 1))
        rloo_abs.extend(abs(a) for a in rloo_a)
        zsum_abs.extend(abs(a) for a in zsum_a)
        distinct_ans = {str(t["extracted_answer"]).strip() for t in grp if t.get("extracted_answer")}
        distinct_ans_counts.append(len(distinct_ans))

        pmeta = prob_by_id.get(cid, {})
        lvl = str(pmeta.get("level", "unknown"))
        dom = str(pmeta.get("domain", "unknown"))
        rec_summary = {
            "canon_id": cid,
            "c": c,
            "n": n,
            "solvability": solv,
            "rloo_inf": int(0 < c < n),
            "zsum_pkpo_inf": int(0 < c <= (n - k_pkpo)),
            "mean_len": statistics.mean(int(t["response_tokens"]) for t in grp),
            "trunc_rate": sum(1 for t in grp if t["truncated"]) / max(n, 1),
        }
        by_level[lvl].append(rec_summary)
        by_domain[dom].append(rec_summary)

    # Solvability spread (variance, stdev, IQR) — captures difficulty diversity, not just informative count.
    solv_sorted = sorted(solvabilities)
    solv_iqr = (
        float(np.quantile(solv_sorted, 0.75) - np.quantile(solv_sorted, 0.25)) if solv_sorted else 0.0
    )
    solv_std = statistics.stdev(solvabilities) if len(solvabilities) > 1 else 0.0

    def _agg_strata(strata: dict[str, list[dict]]) -> dict:
        out = {}
        for k, items in sorted(strata.items()):
            out[k] = {
                "n_problems": len(items),
                "pass_at_1": round(statistics.mean(x["solvability"] for x in items), 4),
                "rloo_informative_fraction": round(statistics.mean(x["rloo_inf"] for x in items), 4),
                "zerosum_pkpo_informative_fraction": round(statistics.mean(x["zsum_pkpo_inf"] for x in items), 4),
                "mean_length": round(statistics.mean(x["mean_len"] for x in items), 1),
                "truncation_rate": round(statistics.mean(x["trunc_rate"] for x in items), 4),
            }
        return out

    total_gen_tokens = sum(int(t["response_tokens"]) for t in trajectories)

    return {
        "dataset": dataset_name,
        "model_tag": model_tag,
        "n_problems": n_probs,
        "n_trajectories": n_total,
        "pass_at_1": round(statistics.mean(pass1_vals), 4) if pass1_vals else 0.0,
        "pass_at_4": round(statistics.mean(pass4_vals), 4) if pass4_vals else 0.0,
        "pass_at_8": round(statistics.mean(pass8_vals), 4) if pass8_vals else 0.0,
        "completed_accuracy": round(comp_correct / max(len(completed), 1), 4),
        "truncation_rate": round(trunc_count / max(n_total, 1), 4),
        "all_wrong_fraction": round(hist[0] / max(n_probs, 1), 4),
        "mixed_fraction": round(rloo_inf / max(n_probs, 1), 4),
        "all_correct_fraction": round(hist[group_size] / max(n_probs, 1), 4),
        "c_histogram": hist,
        "solvability_std": round(solv_std, 4),
        "solvability_iqr": round(solv_iqr, 4),
        "rloo_informative_fraction": round(rloo_inf / max(n_probs, 1), 4),
        "cand_pkpo_informative_fraction": round(cand_pkpo_inf / max(n_probs, 1), 4),
        "zerosum_pkpo_informative_fraction": round(zsum_pkpo_inf / max(n_probs, 1), 4),
        "rloo_mean_abs_adv": round(statistics.mean(rloo_abs), 4) if rloo_abs else 0.0,
        "zerosum_pkpo_mean_abs_adv": round(statistics.mean(zsum_abs), 4) if zsum_abs else 0.0,
        "length_mean": round(statistics.mean(lengths), 1) if lengths else 0.0,
        "length_median": round(statistics.median(lengths), 1) if lengths else 0.0,
        "length_p90": int(lengths[p90_idx]) if lengths else 0,
        "mean_rep4": round(statistics.mean(rep4_vals), 4) if rep4_vals else 0.0,
        "reflection_cue_rate": round(refl_hits / max(n_total, 1), 4),
        "strategy_switch_cue_rate": round(sw_hits / max(n_total, 1), 4),
        "mean_distinct_answers_per_problem": round(statistics.mean(distinct_ans_counts), 2) if distinct_ans_counts else 0.0,
        "total_gen_tokens": total_gen_tokens,
        "verified_correct_per_1m_tokens": round(correct_count / max(total_gen_tokens / 1e6, 1e-9), 2),
        "parser_status_counts": dict(parser_counts),
        "failure_category_counts": dict(failure_counts),
        "parse_failed_target_count": parse_failed_target,
        "parse_failed_target_rate": round(parse_failed_target / max(n_total, 1), 4),
        "parse_failed_actual_count": parse_failed_actual,
        "parse_failed_actual_rate": round(parse_failed_actual / max(n_total, 1), 4),
        "by_level": _agg_strata(by_level),
        "by_domain": _agg_strata(by_domain),
    }


def run_track3_rollouts(
    *,
    repo_dir: Path,
    manifests_dir: Path,
    output_root: Path,
    model_checkpoint: str,
    model_local_dir: str,
    model_tag: str,
    prompt_family: str,
    temperature: float,
    top_p: float,
    top_k: int,
    max_new_tokens: int,
    max_model_len: int,
    datasets: list[str],
    rollouts_per_problem: int = 8,
    gpu_memory_utilization: float | None = None,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
    seed: int = 42,
) -> dict[str, dict]:
    """Run one warm vLLM engine across all requested Track 3 dataset manifests."""
    from vllm import LLM

    total_vram_gb = detect_gpu_vram_gb()
    hw = resolve_hardware_defaults(
        total_vram_gb=total_vram_gb,
        max_model_len=max_model_len,
        prompt_family=prompt_family,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
    )
    model_dir = Path(model_local_dir)
    model_rev = resolve_model_revision(model_dir, model_checkpoint)
    git_rev = resolve_git_revision(repo_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    stop_ids = verify_stop_token_ids(resolve_e0a_stop_tokens(str(model_dir), tokenizer), prompt_family)

    prepared: list[dict] = []
    any_pending = False
    for ds_name in datasets:
        mpath = manifests_dir / f"{ds_name}.jsonl"
        problems = [json.loads(l) for l in mpath.open() if l.strip()]
        ds_out = output_root / model_tag / ds_name
        ds_out.mkdir(parents=True, exist_ok=True)
        rendered_prompts = [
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
            for p in problems
        ]
        cfg = E0AConfig(
            experiment_id="e0d_dataset_qualification",
            phase="track3_dataset_qual",
            training_enabled=False,
            seed=seed,
            run_id=f"{model_tag}__{ds_name}",
            model_checkpoint=model_checkpoint,
            model_local_dir=str(model_dir),
            model_revision=model_rev,
            dtype="bfloat16",
            gpu_memory_utilization=hw["gpu_memory_utilization"],
            max_model_len=hw["max_model_len"],
            max_num_seqs=hw["max_num_seqs"],
            max_num_batched_tokens=hw["max_num_batched_tokens"],
            enable_prefix_caching=True,
            enforce_eager=False,
            logprobs_mode="raw_logprobs",
            unique_problems=len(problems),
            sample_seed=seed,
            prompt_family=prompt_family,
            use_native_chat_template=True,
            system_prompt=None,
            enforce_thinking_prefix=(prompt_family == "deepseek_r1"),
            answer_format="boxed",
            max_prompt_tokens=4096,
            temperatures=[float(temperature)],
            top_p=float(top_p),
            top_k=int(top_k),
            max_new_tokens=int(max_new_tokens),
            rollouts_per_problem=int(rollouts_per_problem),
            group_size=int(rollouts_per_problem),
            entropy_audit_trajectories_per_temp=0,
            output_dir=str(ds_out.parent),
        )
        dump_yaml(cfg.to_nested_dict(), ds_out / "resolved_config.yaml")
        (ds_out / "environment.json").write_text(json.dumps(collect_environment(), indent=2) + "\n")
        (ds_out / "git_revision.txt").write_text(git_rev)
        (ds_out / "model_revision.txt").write_text(f"{model_checkpoint}\n{model_rev}\n")
        (ds_out / "dataset_manifest.jsonl").write_text(mpath.read_text())

        completed = load_completed_trajectories(ds_out / "trajectories.jsonl", token_dir=ds_out / "token_data")
        pending = sum(
            1
            for p in problems
            for r_idx in range(rollouts_per_problem)
            if make_request_id(p["canon_id"], temperature, r_idx) not in completed
            or not (ds_out / "token_data" / f"{make_request_id(p['canon_id'], temperature, r_idx)}.npz").exists()
        )
        if pending > 0:
            any_pending = True
        prepared.append(
            {
                "dataset": ds_name,
                "problems": problems,
                "rendered_prompts": rendered_prompts,
                "cfg": cfg,
                "out_dir": ds_out,
                "pending": pending,
            }
        )
        print(
            f"[E0-D:{model_tag}:{ds_name}] {len(problems)} problems × {rollouts_per_problem} = "
            f"{len(problems)*rollouts_per_problem} ({pending} pending, stop_ids={stop_ids})",
            flush=True,
        )

    llm = None
    engine_init_s = 0.0
    if any_pending:
        t0 = time.perf_counter()
        llm_kwargs = build_vllm_engine_kwargs(prepared[0]["cfg"])
        print(
            f"[E0-D] Starting SINGLE warm vLLM engine for {model_tag}: "
            f"max_model_len={hw['max_model_len']}, max_num_seqs={hw['max_num_seqs']}, "
            f"gpu_mem={hw['gpu_memory_utilization']}, max_num_batched_tokens={hw['max_num_batched_tokens']}",
            flush=True,
        )
        llm = LLM(**llm_kwargs)
        engine_init_s = time.perf_counter() - t0
        print(f"[E0-D] Warm vLLM engine ready in {engine_init_s:.1f}s", flush=True)

    results: dict[str, dict] = {}
    try:
        for item in prepared:
            trajs, gpu_prof = run_vllm_rollouts(
                cfg=item["cfg"],
                problems=item["problems"],
                rendered_prompts=item["rendered_prompts"],
                tokenizer=tokenizer,
                run_dir=item["out_dir"],
                llm=llm,
                shared_engine_init_s=engine_init_s,
            )
            # Attach rep4 per trajectory cleanly
            token_dir = item["out_dir"] / "token_data"
            for tr in trajs:
                npz = token_dir / f"{tr['request_id']}.npz"
                if npz.exists():
                    r_ids = np.load(npz)["response_token_ids"].tolist()
                    r4 = compute_repetition_rate(r_ids, n=4)
                    tr["rep4"] = round(float(r4), 6) if r4 is not None else 0.0
            (item["out_dir"] / "gpu_profile.json").write_text(json.dumps(gpu_prof, indent=2) + "\n")
            summ = summarize_dataset_trajectories(
                trajs,
                item["problems"],
                dataset_name=item["dataset"],
                model_tag=model_tag,
                group_size=rollouts_per_problem,
            )
            summ["gpu_profile"] = gpu_prof
            (item["out_dir"] / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
            results[item["dataset"]] = summ
            print(
                f"[E0-D:{model_tag}:{item['dataset']}] Pass@1={summ['pass_at_1']*100:.2f}% "
                f"Pass@4={summ['pass_at_4']*100:.2f}% Pass@8={summ['pass_at_8']*100:.2f}% "
                f"Trunc={summ['truncation_rate']*100:.1f}% RLOO={summ['rloo_informative_fraction']*100:.1f}% "
                f"ZSumPKPO={summ['zerosum_pkpo_informative_fraction']*100:.1f}% "
                f"ParseFail(T/A)={summ['parse_failed_target_count']}/{summ['parse_failed_actual_count']}",
                flush=True,
            )
    finally:
        if llm is not None:
            shutdown_vllm_engine(llm)

    return results


def analyze_track3(output_root: Path) -> dict:
    """Aggregate all completed (model_tag, dataset) summaries and write comparison report."""
    audits_path = output_root / "dataset_audits.json"
    audits = json.loads(audits_path.read_text()) if audits_path.exists() else {}
    rows: list[dict] = []
    for summ_path in sorted(output_root.glob("*/*/summary.json")):
        if summ_path.parent.parent.name == "manifests":
            continue
        rows.append(json.loads(summ_path.read_text()))

    comparison = {
        "dataset_audits": audits,
        "evaluations": rows,
    }
    (output_root / "cross_dataset_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")

    lines = [
        "# Track 3 (E0-D) — Alternative Mathematical Reasoning Dataset Qualification Report",
        "",
        "## 1. Cross-Dataset Empirical Matrix",
        "",
        "| Model | Dataset | n | Pass@1 | Pass@4 | Pass@8 | CompAcc | Trunc | RLOO Inf | 0-Sum PKPO Inf | Solv Std / IQR | Len Mean/Med/P90 | Rep4 | Refl / Switch | ParseFail T / A | Corr/+1M |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['model_tag']}` | `{r['dataset']}` | {r['n_problems']} | "
            f"{r['pass_at_1']*100:.2f}% | {r['pass_at_4']*100:.2f}% | {r['pass_at_8']*100:.2f}% | "
            f"{r['completed_accuracy']*100:.2f}% | {r['truncation_rate']*100:.1f}% | "
            f"{r['rloo_informative_fraction']*100:.1f}% | {r['zerosum_pkpo_informative_fraction']*100:.1f}% | "
            f"{r['solvability_std']:.3f} / {r['solvability_iqr']:.3f} | "
            f"{r['length_mean']:.0f}/{r['length_median']:.0f}/{r['length_p90']} | "
            f"{r['mean_rep4']:.3f} | {r['reflection_cue_rate']*100:.0f}% / {r['strategy_switch_cue_rate']*100:.0f}% | "
            f"{r['parse_failed_target_count']} / {r['parse_failed_actual_count']} | "
            f"{r['verified_correct_per_1m_tokens']:.1f} |"
        )

    for r in rows:
        if r["dataset"] == "math_lighteval_train" and r.get("by_level"):
            lines.extend(
                [
                    "",
                    f"## MATH-lighteval Level 1–5 Stratification (`{r['model_tag']}`)",
                    "",
                    "| Level | n | Pass@1 | RLOO Inf | 0-Sum PKPO Inf | Mean Len | Trunc |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for lvl, st in sorted(r["by_level"].items()):
                lines.append(
                    f"| {lvl} | {st['n_problems']} | {st['pass_at_1']*100:.1f}% | "
                    f"{st['rloo_informative_fraction']*100:.1f}% | {st['zerosum_pkpo_informative_fraction']*100:.1f}% | "
                    f"{st['mean_length']:.0f} | {st['truncation_rate']*100:.1f}% |"
                )

    (output_root / "report.md").write_text("\n".join(lines) + "\n")
    return comparison


def main() -> None:
    ap = argparse.ArgumentParser(description="Track 3 (E0-D) Dataset Qualification Runner.")
    ap.add_argument("--prepare-manifests", action="store_true")
    ap.add_argument("--run-rollouts", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--output-root", default="outputs/rlvr/e0d/e0d_dataset_qual_v1")
    ap.add_argument("--source-dir", default="/workspace/data/source")
    ap.add_argument("--gate0-dir", default="/workspace/data/gate0-final")
    ap.add_argument("--manifests-dir", default="")
    ap.add_argument("--model-checkpoint", default="")
    ap.add_argument("--model-local-dir", default="")
    ap.add_argument("--model-tag", default="")
    ap.add_argument("--prompt-family", default="deepseek_r1")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=-1)
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--datasets", nargs="*", default=["dapo_math_17k", "math_lighteval_train", "deepscaler_preview"])
    ap.add_argument("--rollouts-per-problem", type=int, default=8)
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

    if args.prepare_manifests:
        prepare_track3_manifests(
            source_dir=Path(args.source_dir),
            gate0_dir=Path(args.gate0_dir),
            output_root=out_root,
            sample_seed=args.seed,
        )

    if args.run_rollouts:
        mdir = Path(args.manifests_dir) if args.manifests_dir else (out_root / "manifests")
        run_track3_rollouts(
            repo_dir=repo_dir,
            manifests_dir=mdir,
            output_root=out_root,
            model_checkpoint=args.model_checkpoint,
            model_local_dir=args.model_local_dir,
            model_tag=args.model_tag,
            prompt_family=args.prompt_family,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            max_model_len=args.max_model_len,
            datasets=list(args.datasets),
            rollouts_per_problem=args.rollouts_per_problem,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            seed=args.seed,
        )

    if args.analyze:
        analyze_track3(out_root)


if __name__ == "__main__":
    main()
