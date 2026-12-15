"""Audited DAPO-Math-17k dataset deduplication, conflict audit, and deterministic sampling.

Reuses ``rlvr._utils.data`` normalization and decontamination primitives without
duplicating them, while enforcing E0-A Section 3 requirements:
- Inspect raw parquet schema, row count, unique source IDs, and unique normalized problems.
- Audit all conflicting answers among duplicate problems.
- Generate stable canonical problem IDs (SHA-256 of normalized question text).
- Exclude holdout overlaps (MATH-500, AMC23, AIME24-26, HMMT25) and frozen dev/test pools
  when ``decontaminate_against_holdouts=True`` so independent evaluation pools stay strict.
- Sample deterministically without inspecting observed model performance.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from rlvr._utils.data import (
    DAPO_SHA256,
    HOLDOUTS,
    SOURCES,
    DecontaminationPolicy,
    OverlapIndex,
    dapo_question,
    decontam_tokenize,
    read_rows,
    sha256,
    tokenize,
)


def canonical_problem_id(problem_text: str) -> str:
    """Stable canonical SHA-256 prefix ID over normalized problem tokens."""
    norm = " ".join(tokenize(problem_text))
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def audit_raw_dapo_parquet(dapo_parquet: Path) -> dict:
    """Audit raw DAPO-Math-17k parquet: schema, row counts, duplicates, answer conflicts."""
    from pyarrow.parquet import ParquetFile

    pf = ParquetFile(dapo_parquet)
    raw_num_rows = pf.metadata.num_rows
    schema_fields = {f.name: str(f.type) for f in pf.schema_arrow}
    file_sha = sha256(dapo_parquet)

    ids_seen: dict[str, tuple[str, str]] = {}
    repeated_id_rows = 0
    id_conflict_rows = 0
    by_norm_tokens: dict[tuple[str, ...], list[dict]] = defaultdict(list)

    for row in read_rows(dapo_parquet, ["prompt", "reward_model", "extra_info"]):
        source_id = str(row["extra_info"]["index"])
        answer = str(row["reward_model"]["ground_truth"]).strip()
        question = dapo_question(row["prompt"])
        if source_id in ids_seen:
            if ids_seen[source_id] != (question, answer):
                id_conflict_rows += 1
            else:
                repeated_id_rows += 1
            continue
        ids_seen[source_id] = (question, answer)
        toks = tokenize(question)
        by_norm_tokens[toks].append(
            {
                "source_id": source_id,
                "problem": question,
                "answer": answer,
                "canon_id": canonical_problem_id(question),
            }
        )

    duplicate_groups = 0
    duplicate_extra_rows = 0
    conflict_groups: list[dict] = []
    clean_unique_records: list[dict] = []

    for toks, group in by_norm_tokens.items():
        if len(group) > 1:
            duplicate_groups += 1
            duplicate_extra_rows += len(group) - 1
        answers = sorted({g["answer"] for g in group})
        if len(answers) > 1:
            conflict_groups.append(
                {
                    "canon_id": group[0]["canon_id"],
                    "source_ids": [g["source_id"] for g in group],
                    "conflicting_answers": answers,
                    "problem_preview": group[0]["problem"][:180],
                }
            )
            continue
        # Deterministic representative: lexicographically smallest source_id.
        rep = sorted(group, key=lambda x: x["source_id"])[0]
        clean_unique_records.append(
            {
                "canon_id": rep["canon_id"],
                "source_id": rep["source_id"],
                "duplicate_count": len(group),
                "problem": rep["problem"],
                "answer": rep["answer"],
            }
        )

    return {
        "parquet_path": str(dapo_parquet),
        "parquet_sha256": file_sha,
        "matches_pinned_sha256": file_sha == DAPO_SHA256,
        "pinned_revision": SOURCES["dapo.parquet"][1],
        "schema": schema_fields,
        "raw_row_count": raw_num_rows,
        "unique_source_ids": len(ids_seen),
        "identical_repeated_id_rows": repeated_id_rows,
        "conflicting_same_id_rows": id_conflict_rows,
        "unique_normalized_problem_groups": len(by_norm_tokens),
        "duplicate_text_groups": duplicate_groups,
        "duplicate_text_extra_ids": duplicate_extra_rows,
        "conflicting_answer_groups_count": len(conflict_groups),
        "conflicting_answer_groups": conflict_groups,
        "deduped_no_conflict_count": len(clean_unique_records),
        "records": clean_unique_records,
    }


def verify_zero_holdout_overlap(
    selected: list[dict],
    source_dir: Path,
    clean_pool_path: Path | None = None,
) -> dict:
    """Directly verify zero overlap between sampled problems and all external + internal holdouts."""
    holdout_rows: list[tuple[str, str, str]] = []
    checked_benchmarks: dict[str, int] = {}
    checked_internal_splits: dict[str, int] = {}

    for filename, (bank, field, _expected_count) in HOLDOUTS.items():
        fpath = source_dir / filename
        if not fpath.exists():
            continue
        rows = list(read_rows(fpath, [field]))
        checked_benchmarks[bank] = len(rows)
        holdout_rows.extend((bank, str(i), str(r[field])) for i, r in enumerate(rows))

    if clean_pool_path is not None:
        pool_dir = clean_pool_path.parent
        for split_name in ("dev.jsonl", "dapo_test500.jsonl"):
            spath = pool_dir / split_name
            if not spath.exists():
                continue
            srows = [json.loads(l) for l in spath.read_text().splitlines() if l.strip()]
            checked_internal_splits[split_name] = len(srows)
            holdout_rows.extend((split_name, str(r["id"]), str(r["problem"])) for r in srows)

    if not holdout_rows:
        return {
            "verified_zero_overlap": False,
            "reason": "no_holdout_files_found",
            "checked_benchmarks": checked_benchmarks,
            "checked_internal_splits": checked_internal_splits,
            "overlaps_found": [],
        }

    index = OverlapIndex(holdout_rows)
    policy = DecontaminationPolicy()
    overlaps: list[dict] = []
    max_jacc = 0.0
    max_span = 0

    for item in selected:
        q = item["problem"]
        full_toks = tokenize(q)
        detail = index.match_detailed(decontam_tokenize(q), policy=policy)
        if not detail["excluded"] and full_toks in index.exact:
            detail = index.match_detailed(full_toks, policy=policy)
        max_jacc = max(max_jacc, float(detail["similarity"]))
        max_span = max(max_span, int(detail["longest_common_span"]))
        if detail["excluded"]:
            overlaps.append(
                {
                    "canon_id": item["canon_id"],
                    "source_id": item["source_id"],
                    "benchmark": detail["benchmark"],
                    "benchmark_index": detail["benchmark_index"],
                    "triggered_rules": detail["triggered_rules"],
                    "similarity": detail["similarity"],
                }
            )

    return {
        "verified_zero_overlap": len(overlaps) == 0,
        "checked_benchmarks": checked_benchmarks,
        "checked_internal_splits": checked_internal_splits,
        "total_holdout_items_checked": len(holdout_rows),
        "max_trigram_jaccard_against_holdouts": round(max_jacc, 4),
        "max_common_token_span_against_holdouts": int(max_span),
        "overlaps_found_count": len(overlaps),
        "overlaps_found": overlaps,
    }


def prepare_e0a_dataset(
    source_dir: Path,
    clean_pool_path: Path | None,
    unique_problems: int,
    sample_seed: int,
    decontaminate_against_holdouts: bool = True,
    destination_pool: str = "training_candidates",
) -> tuple[list[dict], dict]:
    """Audit raw DAPO-Math-17k and deterministically sample E0-A training candidates.

    When ``decontaminate_against_holdouts=True`` and ``clean_pool_path`` exists
    (``data/gate0-final/train_pool_v2.jsonl``), restricts candidates to the audited
    decontaminated English training pool (strictly disjoint from dev.jsonl,
    dapo_test500.jsonl, MATH-500, AMC23, AIME24-26, and HMMT25) while cross-checking
    every sampled problem against the raw DAPO deduplication/conflict audit and
    explicitly verifying zero holdout overlap.
    """
    dapo_parquet = source_dir / "dapo.parquet"
    raw_audit = audit_raw_dapo_parquet(dapo_parquet)
    raw_by_source_id = {r["source_id"]: r for r in raw_audit["records"]}
    raw_by_canon_id = {r["canon_id"]: r for r in raw_audit["records"]}
    conflict_source_ids = {
        sid for grp in raw_audit["conflicting_answer_groups"] for sid in grp["source_ids"]
    }
    conflict_canon_ids = {grp["canon_id"] for grp in raw_audit["conflicting_answer_groups"]}

    if decontaminate_against_holdouts and clean_pool_path is not None and clean_pool_path.exists():
        pool_rows = [json.loads(l) for l in clean_pool_path.read_text().splitlines() if l.strip()]
        eligible: list[dict] = []
        seen_canon: set[str] = set()
        for row in pool_rows:
            sid = str(row["id"])
            prob = str(row["problem"]).strip()
            ans = str(row["answer"]).strip()
            cid = canonical_problem_id(prob)
            if sid in conflict_source_ids or cid in conflict_canon_ids:
                continue
            if cid in seen_canon:
                continue
            seen_canon.add(cid)
            raw_match = raw_by_canon_id.get(cid) or raw_by_source_id.get(sid)
            eligible.append(
                {
                    "canon_id": cid,
                    "source_id": sid,
                    "problem": prob,
                    "answer": ans,
                    "duplicate_count_in_raw_dapo": raw_match["duplicate_count"] if raw_match else 1,
                    "pool": destination_pool,
                    "decontaminated": True,
                }
            )
        pool_source = str(clean_pool_path)
        pool_sha = sha256(clean_pool_path)
    else:
        eligible = [
            {
                "canon_id": r["canon_id"],
                "source_id": r["source_id"],
                "problem": r["problem"],
                "answer": r["answer"],
                "duplicate_count_in_raw_dapo": r["duplicate_count"],
                "pool": destination_pool,
                "decontaminated": False,
            }
            for r in raw_audit["records"]
        ]
        pool_source = str(dapo_parquet)
        pool_sha = raw_audit["parquet_sha256"]

    # Deterministic canonical ordering before seeded sampling.
    eligible.sort(key=lambda x: (x["canon_id"], x["source_id"]))
    if unique_problems > len(eligible):
        raise ValueError(f"Requested {unique_problems} problems, only {len(eligible)} eligible")

    rng = random.Random(sample_seed)
    indices = rng.sample(range(len(eligible)), k=unique_problems)
    selected = []
    for sample_rank, idx in enumerate(indices):
        item = dict(eligible[idx])
        item["sample_index"] = sample_rank
        selected.append(item)

    holdout_check = verify_zero_holdout_overlap(
        selected=selected,
        source_dir=source_dir,
        clean_pool_path=clean_pool_path,
    )
    if decontaminate_against_holdouts and holdout_check.get("overlaps_found_count", 0) > 0:
        raise ValueError(
            f"Decontamination check failed: {holdout_check['overlaps_found_count']} sampled problems "
            f"overlapped holdouts: {holdout_check['overlaps_found']}"
        )

    audit_summary = {
        "repository": "BytedTsinghua-SIA/DAPO-Math-17k",
        "revision": raw_audit["pinned_revision"],
        "raw_parquet_sha256": raw_audit["parquet_sha256"],
        "matches_pinned_sha256": raw_audit["matches_pinned_sha256"],
        "schema": raw_audit["schema"],
        "raw_row_count": raw_audit["raw_row_count"],
        "unique_source_ids": raw_audit["unique_source_ids"],
        "identical_repeated_id_rows": raw_audit["identical_repeated_id_rows"],
        "conflicting_same_id_rows": raw_audit["conflicting_same_id_rows"],
        "unique_normalized_problem_groups": raw_audit["unique_normalized_problem_groups"],
        "duplicate_text_groups": raw_audit["duplicate_text_groups"],
        "duplicate_text_extra_ids": raw_audit["duplicate_text_extra_ids"],
        "conflicting_answer_groups_count": raw_audit["conflicting_answer_groups_count"],
        "conflicting_answer_groups_sample": raw_audit["conflicting_answer_groups"][:10],
        "deduped_no_conflict_count": raw_audit["deduped_no_conflict_count"],
        "eligible_pool_source": pool_source,
        "eligible_pool_sha256": pool_sha,
        "eligible_pool_count": len(eligible),
        "decontaminated_against_holdouts": decontaminate_against_holdouts,
        "holdout_overlap_verification": holdout_check,
        "destination_pool": destination_pool,
        "sample_seed": sample_seed,
        "sampled_unique_problems": len(selected),
    }
    return selected, audit_summary
