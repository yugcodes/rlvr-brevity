"""Deterministic 3-domain RLVR training & held-out manifest builder + unified verifier.

Builds the locked 16 Dec 2026 equal-1/3 3-domain training pool:
  1. Math   — ``agentica-org/DeepScaleR-Preview-Dataset`` (decontaminated against all
              1,743 math holdouts AND strictly disjoint from Track 5/6 diagnostic/microscope items).
  2. Coding — ``KodCode/KodCode-Light-RL-10K`` (decontaminated against HumanEval+/MBPP+,
              disjoint from Track 5, balanced easy/medium/hard, strictly gold-verified in the
              512 MiB stdlib Python subprocess sandbox).
  3. Logic  — ``Jiayi-Pan/Countdown-Tasks-3to4`` (100% ``4_nums`` for training, disjoint from
              Track 5 and held-out Countdown eval).

Also builds clean held-out splits (Coding held-out, Countdown held-out 4_nums + 3_nums,
and a DeepScaleR reserve pool exclusively for expanding Track 6's frozen mathematical microscope
to ~64 problems with >=25 HIGH and >=30 LOW states) while leaving Physics completely untouched.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import multiprocessing
import random
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from rlvr._utils.data import tokenize

from .e0d_datasets import (
    _audit_and_dedup_records,
    build_strict_holdout_index,
    canonical_id_from_text,
    check_target_parseable,
)
from .e0f_cross_domain import (
    _build_coding_holdout_index,
    _gold_code_check_worker,
    _is_coding_contaminated,
    build_coding_prompt_text,
    build_countdown_prompt_text,
)
from .verifier import verify_response
from .verifiers_cross_domain import (
    verify_countdown_response,
    verify_python_code_response,
)

TRAIN_DOMAINS: tuple[str, ...] = (
    "math_deepscaler",
    "coding_kodcode",
    "logic_countdown",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Sequence[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return sha256_file(path)


def interleave_equal_domains(
    math_items: Sequence[dict],
    coding_items: Sequence[dict],
    countdown_items: Sequence[dict],
    *,
    seed: int = 42,
) -> list[dict]:
    """Deterministically shuffle each domain independently and interleave 1:1:1 round-robin.

    Guarantees exact 1/3 domain balance in every contiguous block of 3k prompts
    (e.g., B=6 -> 2 Math + 2 Coding + 2 Countdown; B=9 -> 3 + 3 + 3 every step).
    """
    n = min(len(math_items), len(coding_items), len(countdown_items))
    if len(math_items) != n or len(coding_items) != n or len(countdown_items) != n:
        raise ValueError(
            "Equal-domain interleaving requires identical counts across all 3 domains; "
            f"got math={len(math_items)}, coding={len(coding_items)}, countdown={len(countdown_items)}"
        )
    if n == 0:
        raise ValueError("Cannot interleave empty domain pools")

    m_list = list(math_items)
    c_list = list(coding_items)
    l_list = list(countdown_items)
    random.Random(seed + 101).shuffle(m_list)
    random.Random(seed + 202).shuffle(c_list)
    random.Random(seed + 303).shuffle(l_list)

    interleaved: list[dict] = []
    for idx in range(n):
        for rec in (m_list[idx], c_list[idx], l_list[idx]):
            row = dict(rec)
            row["stream_index"] = len(interleaved)
            interleaved.append(row)
    return interleaved


def build_epoch_stream(
    base_interleaved: Sequence[dict],
    *,
    seed: int,
    epoch: int,
) -> list[dict]:
    """Build a deterministic per-epoch 1:1:1 interleaved stream for paired-seed runs.

    Groups by domain, shuffles each domain with a deterministic (seed, epoch) PRNG,
    and re-interleaves 1:1:1 so every step of size 3k retains exact 1/3 balance on
    every epoch while remaining strictly identical across all 4 arms for a given seed.
    """
    by_dom: dict[str, list[dict]] = {d: [] for d in TRAIN_DOMAINS}
    for row in base_interleaved:
        dk = str(row["domain_key"])
        if dk not in by_dom:
            raise ValueError(f"Unexpected domain_key in training manifest: {dk!r}")
        by_dom[dk].append(row)
    return interleave_equal_domains(
        by_dom["math_deepscaler"],
        by_dom["coding_kodcode"],
        by_dom["logic_countdown"],
        seed=int(seed) * 10_007 + int(epoch) * 1_009,
    )


def _load_excluded_canon_ids(paths: Sequence[Path]) -> set[str]:
    excluded: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for row in load_jsonl(p):
            cid = row.get("canon_id")
            if cid:
                excluded.add(str(cid))
    return excluded


def prepare_3domain_training_manifests(
    *,
    source_dir: Path,
    gate0_dir: Path,
    output_dir: Path,
    track5_manifests_dir: Path | None = None,
    track6_bank_path: Path | None = None,
    per_domain_train: int = 600,
    coding_eval_per_diff: int = 32,
    countdown_eval_4num: int = 64,
    countdown_eval_3num: int = 32,
    microscope_math_reserve: int = 120,
    seed: int = 42,
    coding_workers: int = 16,
) -> dict:
    """Build decontaminated, gold-verified, strictly disjoint 3-domain train & eval manifests."""
    from datasets import load_dataset

    if per_domain_train % 3 != 0:
        raise ValueError(
            f"per_domain_train must be divisible by 3 for balanced KodCode easy/med/hard; got {per_domain_train}"
        )
    coding_train_per_diff = per_domain_train // 3

    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect existing Track 5 & Track 6 canon_ids to enforce strict train/diagnostic disjointness.
    exclude_files: list[Path] = []
    if track5_manifests_dir is not None and track5_manifests_dir.exists():
        for name in ("math_deepscaler_64.jsonl", "coding_kodcode_48.jsonl", "logic_countdown_48.jsonl"):
            exclude_files.append(track5_manifests_dir / name)
    if track6_bank_path is not None:
        exclude_files.append(track6_bank_path)
    excluded_ids = _load_excluded_canon_ids(exclude_files)

    # ------------------------------------------------------------------
    # 1. MATH — agentica-org/DeepScaleR-Preview-Dataset
    # ------------------------------------------------------------------
    overlap_idx, exact_norms, math_holdout_meta = build_strict_holdout_index(
        source_dir,
        extra_holdout_paths=[gate0_dir / "dev.jsonl", gate0_dir / "dapo_test500.jsonl"],
    )
    ds_local_json = source_dir / "track3_candidates" / "agentica-org__DeepScaleR-Preview-Dataset" / "deepscaler.json"
    if ds_local_json.exists():
        raw_ds_hf = json.loads(ds_local_json.read_text(encoding="utf-8"))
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
        seed=seed,
    )
    math_pool = [r for r in clean_math if str(r["canon_id"]) not in excluded_ids]
    # Fresh deterministic permutation distinct from Track 5 (seed + 501)
    rng_m = random.Random(seed + 2026)
    rng_m.shuffle(math_pool)

    math_train: list[dict] = []
    math_micro_reserve: list[dict] = []
    math_unparseable_skipped = 0
    total_math_needed = per_domain_train + microscope_math_reserve
    for rec in math_pool:
        if not check_target_parseable(rec["answer"]):
            math_unparseable_skipped += 1
            continue
        item = {
            **rec,
            "dataset": "math_deepscaler",
            "domain_key": "math_deepscaler",
            "difficulty_stratum": "deepscaler_unlabeled",
            "prompt_text": None,  # rendered with answer_format="boxed"
            "answer_format": "boxed",
            "decontaminated": True,
        }
        if len(math_train) < per_domain_train:
            item["split"] = "train"
            item["domain_index"] = len(math_train)
            math_train.append(item)
        elif len(math_micro_reserve) < microscope_math_reserve:
            item["split"] = "microscope_reserve"
            item["domain_index"] = len(math_micro_reserve)
            math_micro_reserve.append(item)
        if len(math_train) + len(math_micro_reserve) >= total_math_needed:
            break

    if len(math_train) < per_domain_train or len(math_micro_reserve) < microscope_math_reserve:
        raise RuntimeError(
            f"Insufficient parseable DeepScaleR items: train={len(math_train)}/{per_domain_train}, "
            f"reserve={len(math_micro_reserve)}/{microscope_math_reserve}"
        )

    # ------------------------------------------------------------------
    # 2. CODING — KodCode/KodCode-Light-RL-10K (gold-verified in sandbox)
    # ------------------------------------------------------------------
    code_oi, code_exact, code_holdout_meta = _build_coding_holdout_index()
    kc_ds = load_dataset("KodCode/KodCode-Light-RL-10K", split="train")
    kc_by_diff: dict[str, list[dict]] = {"easy": [], "medium": [], "hard": []}
    seen_q: set[str] = set()
    code_contam = 0
    code_dups = 0
    code_excluded_t5 = 0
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
        cid = canonical_id_from_text(q)
        if cid in excluded_ids:
            code_excluded_t5 += 1
            continue
        if _is_coding_contaminated(q, code_oi, code_exact):
            code_contam += 1
            continue
        kc_by_diff[diff].append(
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

    rng_c = random.Random(seed + 3037)
    coding_train: list[dict] = []
    coding_eval: list[dict] = []
    gold_checked = 0
    gold_passed = 0
    gold_failed_statuses: collections.Counter[str] = collections.Counter()
    needed_per_diff = coding_train_per_diff + coding_eval_per_diff

    for diff in ("easy", "medium", "hard"):
        pool = sorted(kc_by_diff[diff], key=lambda x: x["canon_id"])
        rng_c.shuffle(pool)
        picked_for_diff: list[dict] = []
        cursor = 0
        batch_sz = max(64, int(needed_per_diff * 1.45))
        while len(picked_for_diff) < needed_per_diff and cursor < len(pool):
            chunk = pool[cursor : cursor + batch_sz]
            cursor += len(chunk)
            work = [(i, c["gold_solution"], c["test_code"]) for i, c in enumerate(chunk)]
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=coding_workers,
                mp_context=multiprocessing.get_context("spawn"),
            ) as ex:
                results = dict(ex.map(_gold_code_check_worker, work))
            for i, c in enumerate(chunk):
                gold_checked += 1
                res = results[i]
                if res["passed"]:
                    gold_passed += 1
                    if len(picked_for_diff) < needed_per_diff:
                        prompt_txt = build_coding_prompt_text(c["question"], c["test_info"])
                        picked_for_diff.append(
                            {
                                "dataset": "coding_kodcode",
                                "domain_key": "coding_kodcode",
                                "canon_id": c["canon_id"],
                                "source_id": c["source_id"],
                                "subset": c["subset"],
                                "difficulty_stratum": diff,
                                "problem": c["question"],
                                "prompt_text": prompt_txt,
                                "answer_format": "raw",
                                "gold_solution": c["gold_solution"],
                                "test_code": c["test_code"],
                                "gold_verify_latency_ms": res["latency_ms"],
                                "decontaminated": True,
                            }
                        )
                else:
                    gold_failed_statuses[str(res["status"])] += 1
            batch_sz = max(64, int((needed_per_diff - len(picked_for_diff)) * 1.6))

        if len(picked_for_diff) < needed_per_diff:
            raise RuntimeError(
                f"KodCode {diff}: only {len(picked_for_diff)} < {needed_per_diff} gold-verified items"
            )
        for item in picked_for_diff[:coding_train_per_diff]:
            item["split"] = "train"
            item["domain_index"] = len(coding_train)
            coding_train.append(item)
        for item in picked_for_diff[coding_train_per_diff:needed_per_diff]:
            item["split"] = "eval_heldout"
            item["domain_index"] = len(coding_eval)
            coding_eval.append(item)

    # ------------------------------------------------------------------
    # 3. LOGIC — Jiayi-Pan/Countdown-Tasks-3to4 (100% 4_nums for training)
    # ------------------------------------------------------------------
    cd_ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train")
    cd_buckets: dict[int, list[dict]] = {3: [], 4: []}
    seen_cd: set[tuple[tuple[int, ...], int]] = set()
    cd_excluded_t5 = 0
    scan_limit = min(60_000, len(cd_ds))
    for idx in range(scan_limit):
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
        cid = canonical_id_from_text(f"countdown_{nums}_{target}")
        if cid in excluded_ids:
            cd_excluded_t5 += 1
            continue
        cd_buckets[k].append({"canon_id": cid, "source_id": str(idx), "nums": nums, "target": target})

    rng_cd = random.Random(seed + 4049)
    for k in (3, 4):
        cd_buckets[k].sort(key=lambda x: x["canon_id"])
        rng_cd.shuffle(cd_buckets[k])

    if len(cd_buckets[4]) < per_domain_train + countdown_eval_4num:
        raise RuntimeError(
            f"Insufficient 4_nums Countdown items: {len(cd_buckets[4])} < {per_domain_train + countdown_eval_4num}"
        )
    if len(cd_buckets[3]) < countdown_eval_3num:
        raise RuntimeError(f"Insufficient 3_nums Countdown eval items: {len(cd_buckets[3])} < {countdown_eval_3num}")

    def _mk_cd_row(item: dict, k: int, split: str, idx_in_split: int) -> dict:
        ptxt = build_countdown_prompt_text(item["nums"], item["target"])
        return {
            "dataset": "logic_countdown",
            "domain_key": "logic_countdown",
            "canon_id": item["canon_id"],
            "source_id": item["source_id"],
            "difficulty_stratum": f"{k}_nums",
            "problem": ptxt,
            "prompt_text": ptxt,
            "answer_format": "raw",
            "nums": item["nums"],
            "target": item["target"],
            "split": split,
            "domain_index": idx_in_split,
            "decontaminated": True,
        }

    countdown_train = [
        _mk_cd_row(item, 4, "train", i) for i, item in enumerate(cd_buckets[4][:per_domain_train])
    ]
    countdown_eval = [
        _mk_cd_row(item, 4, "eval_heldout", i)
        for i, item in enumerate(cd_buckets[4][per_domain_train : per_domain_train + countdown_eval_4num])
    ] + [
        _mk_cd_row(item, 3, "eval_heldout", countdown_eval_4num + i)
        for i, item in enumerate(cd_buckets[3][:countdown_eval_3num])
    ]

    # ------------------------------------------------------------------
    # 4. Strict Disjointness Verification & Round-Robin Interleaving
    # ------------------------------------------------------------------
    train_interleaved = interleave_equal_domains(math_train, coding_train, countdown_train, seed=seed)

    train_cids = {r["canon_id"] for r in train_interleaved}
    eval_cids = {r["canon_id"] for r in (coding_eval + countdown_eval + math_micro_reserve)}
    if len(train_cids) != len(train_interleaved):
        raise RuntimeError("Duplicate canon_id detected inside train_interleaved")
    if train_cids & eval_cids:
        raise RuntimeError(f"Train/eval overlap detected: {len(train_cids & eval_cids)} items")
    if train_cids & excluded_ids:
        raise RuntimeError(f"Train/Track5-6 overlap detected: {len(train_cids & excluded_ids)} items")

    files_sha = {
        "train_math_deepscaler.jsonl": write_jsonl(output_dir / "train_math_deepscaler.jsonl", math_train),
        "train_coding_kodcode.jsonl": write_jsonl(output_dir / "train_coding_kodcode.jsonl", coding_train),
        "train_logic_countdown_4num.jsonl": write_jsonl(output_dir / "train_logic_countdown_4num.jsonl", countdown_train),
        "train_3domain_interleaved.jsonl": write_jsonl(output_dir / "train_3domain_interleaved.jsonl", train_interleaved),
        "eval_coding_kodcode_heldout.jsonl": write_jsonl(output_dir / "eval_coding_kodcode_heldout.jsonl", coding_eval),
        "eval_logic_countdown_heldout.jsonl": write_jsonl(output_dir / "eval_logic_countdown_heldout.jsonl", countdown_eval),
        "microscope_deepscaler_expansion_pool.jsonl": write_jsonl(
            output_dir / "microscope_deepscaler_expansion_pool.jsonl", math_micro_reserve
        ),
    }

    audit = {
        "prepared_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": int(seed),
        "per_domain_train": int(per_domain_train),
        "total_train": len(train_interleaved),
        "domain_shares": {d: 1.0 / 3.0 for d in TRAIN_DOMAINS},
        "excluded_track5_track6_ids_count": len(excluded_ids),
        "disjointness_verified": True,
        "physics_untouched": True,
        "files_sha256": files_sha,
        "math_deepscaler": {
            **math_audit,
            "holdout_meta": math_holdout_meta,
            "unparseable_skipped": math_unparseable_skipped,
            "train_n": len(math_train),
            "microscope_reserve_n": len(math_micro_reserve),
        },
        "coding_kodcode": {
            "raw_rows": len(kc_ds),
            "duplicates_excluded": code_dups,
            "track5_excluded": code_excluded_t5,
            "holdout_contaminated_excluded": code_contam,
            "holdout_meta": code_holdout_meta,
            "clean_counts_by_difficulty": {k: len(v) for k, v in kc_by_diff.items()},
            "gold_candidates_checked": gold_checked,
            "gold_candidates_passed": gold_passed,
            "gold_pass_rate": round(gold_passed / max(gold_checked, 1), 4),
            "gold_failed_statuses": dict(gold_failed_statuses),
            "train_n": len(coding_train),
            "eval_heldout_n": len(coding_eval),
        },
        "logic_countdown": {
            "raw_rows_total": len(cd_ds),
            "rows_scanned": scan_limit,
            "track5_excluded": cd_excluded_t5,
            "unique_4num_available": len(cd_buckets[4]),
            "unique_3num_available": len(cd_buckets[3]),
            "train_4num_n": len(countdown_train),
            "eval_4num_n": countdown_eval_4num,
            "eval_3num_n": countdown_eval_3num,
        },
    }
    (output_dir / "manifest_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return audit


# ---------------------------------------------------------------------------
# Unified multi-domain parallel verifier for RLVR training steps
# ---------------------------------------------------------------------------

def _verify_code_task(args: tuple[int, str, str, bool]) -> tuple[int, dict]:
    idx, test_code, resp_text, trunc = args
    ver = verify_python_code_response(
        test_code=test_code,
        response_text=resp_text,
        truncated=trunc,
        timeout_seconds=4.0,
        cpu_limit_seconds=3,
        mem_limit_mb=512,
    )
    return idx, {
        "domain_key": "coding_kodcode",
        "correct": bool(ver["correct"]),
        "reward": float(ver["reward"]),
        "parser_status": str(ver.get("exec_status", ver.get("parser_status", ""))),
        "extracted_answer": None,
    }


def _verify_math_task(args: tuple[int, str, str, bool, int]) -> tuple[int, dict]:
    idx, gold, resp_text, trunc, timeout_s = args
    ver = verify_response(
        gold=gold,
        response_text=resp_text,
        truncated=trunc,
        timeout_seconds=timeout_s,
    )
    return idx, {
        "domain_key": "math_deepscaler",
        "correct": bool(ver["correct"]),
        "reward": float(ver["reward"]),
        "parser_status": str(ver["parser_status"]),
        "extracted_answer": ver.get("extracted_answer"),
    }


class MultiDomainVerifierPool:
    """Persistent spawn-safe worker pool verifying Math-Verify and KodCode rollouts in parallel."""

    def __init__(self, max_workers: int = 16):
        self.max_workers = max(1, int(max_workers))
        self._executor: concurrent.futures.ProcessPoolExecutor | None = (
            concurrent.futures.ProcessPoolExecutor(
                max_workers=self.max_workers,
                mp_context=multiprocessing.get_context("spawn"),
            )
            if self.max_workers > 1
            else None
        )

    def verify_batch(
        self,
        items: Sequence[dict],
        response_texts: Sequence[str],
        truncated_flags: Sequence[bool],
        *,
        math_timeout_seconds: int = 10,
    ) -> list[dict]:
        return verify_multi_domain_batch(
            items,
            response_texts,
            truncated_flags,
            coding_workers=self.max_workers,
            math_timeout_seconds=math_timeout_seconds,
            executor=self._executor,
        )

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor = None

    def __enter__(self) -> "MultiDomainVerifierPool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def verify_multi_domain_batch(
    items: Sequence[dict],
    response_texts: Sequence[str],
    truncated_flags: Sequence[bool],
    *,
    coding_workers: int = 16,
    math_timeout_seconds: int = 10,
    executor: concurrent.futures.ProcessPoolExecutor | None = None,
) -> list[dict]:
    """Verify a mixed-domain batch of rollouts (Math-Verify, KodCode sandbox, Countdown AST).

    When ``executor`` is supplied (recommended via ``MultiDomainVerifierPool``), both Math-Verify
    and KodCode sandbox tasks run concurrently on the persistent worker pool while lightweight
    Countdown AST checks run inline on the main thread.

    Returns a list of result dicts aligned with ``items``, each containing at least:
    ``correct`` (bool), ``reward`` (float 0.0/1.0), ``parser_status`` (str),
    ``domain_key`` (str).
    """
    n = len(items)
    if not (len(response_texts) == n and len(truncated_flags) == n):
        raise ValueError("items, response_texts, and truncated_flags must have equal length")

    results: list[dict | None] = [None] * n
    math_tasks: list[tuple[int, str, str, bool, int]] = []
    code_tasks: list[tuple[int, str, str, bool]] = []
    countdown_tasks: list[tuple[int, list[int], int, str, bool]] = []

    for i, (item, resp_text, trunc) in enumerate(zip(items, response_texts, truncated_flags, strict=True)):
        dom = str(item["domain_key"])
        if dom == "math_deepscaler":
            math_tasks.append((i, str(item["answer"]), resp_text, bool(trunc), int(math_timeout_seconds)))
        elif dom == "logic_countdown":
            countdown_tasks.append(
                (i, [int(x) for x in item["nums"]], int(item["target"]), resp_text, bool(trunc))
            )
        elif dom == "coding_kodcode":
            code_tasks.append((i, str(item["test_code"]), resp_text, bool(trunc)))
        else:
            raise ValueError(f"Unsupported domain_key for RLVR verification: {dom!r}")

    def _run_countdown_inline() -> None:
        for idx, nums, target, resp_text, trunc in countdown_tasks:
            ver = verify_countdown_response(
                nums=nums,
                target=target,
                response_text=resp_text,
                truncated=trunc,
            )
            results[idx] = {
                "domain_key": "logic_countdown",
                "correct": bool(ver["correct"]),
                "reward": float(ver["reward"]),
                "parser_status": str(ver["parser_status"]),
                "extracted_answer": ver.get("extracted_answer"),
            }

    n_heavy = len(math_tasks) + len(code_tasks)
    if n_heavy == 0:
        _run_countdown_inline()
    elif executor is not None:
        # Submit both Math and Coding concurrently to the persistent worker pool, then run Countdown inline.
        futures = [executor.submit(_verify_code_task, t) for t in code_tasks]
        futures.extend(executor.submit(_verify_math_task, t) for t in math_tasks)
        _run_countdown_inline()
        for fut in futures:
            idx, res = fut.result()
            results[idx] = res
    else:
        workers = min(int(coding_workers), n_heavy)
        if workers <= 1:
            _run_countdown_inline()
            for t in math_tasks:
                idx, res = _verify_math_task(t)
                results[idx] = res
            for t in code_tasks:
                idx, res = _verify_code_task(t)
                results[idx] = res
        else:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
            ) as ex:
                futures = [ex.submit(_verify_code_task, t) for t in code_tasks]
                futures.extend(ex.submit(_verify_math_task, t) for t in math_tasks)
                _run_countdown_inline()
                for fut in futures:
                    idx, res = fut.result()
                    results[idx] = res

    assert all(r is not None for r in results)
    return [r for r in results if r is not None]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build locked 3-domain RLVR training & eval manifests.")
    parser.add_argument("--source-dir", type=Path, default=Path("/workspace/data/sources"))
    parser.add_argument("--gate0-dir", type=Path, default=Path("/workspace/data/gate0"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/rlvr/manifests/train_3domain_v1"))
    parser.add_argument(
        "--track5-manifests-dir",
        type=Path,
        default=Path("outputs/rlvr/e0f/e0f_cross_domain_v1/manifests"),
    )
    parser.add_argument(
        "--track6-bank-path",
        type=Path,
        default=Path("outputs/rlvr/e0g/e0g_eval_corrections_v1/common_prefix_bank.jsonl"),
    )
    parser.add_argument("--per-domain-train", type=int, default=600)
    parser.add_argument("--coding-eval-per-diff", type=int, default=32)
    parser.add_argument("--countdown-eval-4num", type=int, default=64)
    parser.add_argument("--countdown-eval-3num", type=int, default=32)
    parser.add_argument("--microscope-math-reserve", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--coding-workers", type=int, default=16)
    args = parser.parse_args()

    audit = prepare_3domain_training_manifests(
        source_dir=args.source_dir,
        gate0_dir=args.gate0_dir,
        output_dir=args.output_dir,
        track5_manifests_dir=args.track5_manifests_dir,
        track6_bank_path=args.track6_bank_path,
        per_domain_train=args.per_domain_train,
        coding_eval_per_diff=args.coding_eval_per_diff,
        countdown_eval_4num=args.countdown_eval_4num,
        countdown_eval_3num=args.countdown_eval_3num,
        microscope_math_reserve=args.microscope_math_reserve,
        seed=args.seed,
        coding_workers=args.coding_workers,
    )
    print(
        f"[RLVR Manifest] Ready: {audit['total_train']} train prompts "
        f"({audit['per_domain_train']} x 3 domains), "
        f"KodCode gold pass rate={audit['coding_kodcode']['gold_pass_rate']:.2%}, "
        f"disjointness={audit['disjointness_verified']}"
    )


if __name__ == "__main__":
    main()
