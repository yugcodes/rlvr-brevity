"""Prepare an auditable, decontaminated development split and DAPO training pool.

Implements Section 6 (CS336 Lectures 13-14 decontamination without web-scale
overengineering):
- Retired contaminated 0.75 Jaccard default; baseline default is 0.50 trigram Jaccard.
- Supplements exact token match and trigram Jaccard with:
  1. Directional benchmark/candidate trigram containment (with short-question &
     minimum informative-overlap safeguards).
  2. Longer-shingle (5-gram) directional containment.
  3. Longest informative contiguous token-span matching.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

SOURCES = {
    "dapo.parquet": ("BytedTsinghua-SIA/DAPO-Math-17k", "65877096c24ffa7abc4e4fa5edb95cf3413a5674",
                     "data/dapo-math-17k.parquet"),
    "math500.jsonl": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
                      "test.jsonl"),
    "aime24.parquet": ("HuggingFaceH4/aime_2024", "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
                       "data/train-00000-of-00001.parquet"),
    "aime25.parquet": ("yentinglin/aime_2025", "6f71d77b0b89b9dabe07ab466c51df33f514df7f",
                       "data/train-00000-of-00001-243207c6c994e1bd.parquet"),
    "math-ai-amc23.parquet": ("math-ai/amc23", "80815d37005feb82cd7f8fbc6901d5d3eff43057",
                             "test-00000-of-00001.parquet"),
    "aime26.parquet": ("MathArena/aime_2026", "d61f486805306e6e6b5913504c07763a99e1b112",
                       "data/train-00000-of-00001.parquet"),
    "hmmt25.parquet": ("MathArena/hmmt_feb_2025", "6fdc4277120810ff75aa22d2d5489b91f7a262a1",
                       "data/train-00000-of-00001.parquet"),
}
HOLDOUTS = {
    "math500.jsonl": ("MATH-500", "problem", 500),
    "aime24.parquet": ("AIME24", "problem", 30),
    "aime25.parquet": ("AIME25", "problem", 30),
    "math-ai-amc23.parquet": ("AMC23", "question", 40),
    "aime26.parquet": ("AIME26", "problem", 30),
    "hmmt25.parquet": ("HMMT25", "problem", 30),
}
DAPO_SHA256 = "534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941"
DAPO_MARKER = "The last line of your response should be of the form Answer:"
DAPO_SUFFIX = 'Remember to put your answer on its own line after "Answer:".'

# Frozen conservative decontamination thresholds (calibrated 5 Dec 2026).
NEAR_THRESHOLD = 0.50
TRIGRAM_CONTAINMENT_THRESHOLD = 0.70
FIVEGRAM_CONTAINMENT_THRESHOLD = 0.55
CONTIGUOUS_SPAN_THRESHOLD = 24
MIN_SHARED_TRIGRAMS = 10
MIN_SHARED_FIVEGRAMS = 8
MIN_TOKENS_FOR_CONTAINMENT = 14
REVIEW_JACCARD_MIN = 0.35
REVIEW_SPAN_MIN = 16

# Deterministic post-split manual-review exclusions identified from full 49-row inspection
# of near_overlap_review.jsonl (5 Dec 2026). Applied strictly post-split to train_pool.jsonl
# so the frozen dev.jsonl (500 rows), Gate 0 survey, and StratumGrid remain byte-identical.
MANUAL_REVIEW_TRAIN_EXCLUSIONS: dict[str, dict[str, str]] = {
    "ea32508b-2905-4e5d-acde-6d26978e989c": {
        "benchmark": "AMC23",
        "benchmark_index": "9",
        "note": "verbatim AMC23 #9 duplicate missed due to \\( ... \\) LaTeX delimiter tokenization",
    },
    "5fd1527d-01cd-49bb-88c2-0365614ab5ff": {
        "benchmark": "AMC23",
        "benchmark_index": "16",
        "note": "verbatim AMC23 #16 duplicate (c3h=1.0, c5=1.0) below MIN_TOKENS_FOR_CONTAINMENT=14 (len=13)",
    },
    "40e3125a-4f8d-4117-93d5-a388d9e842ff": {
        "benchmark": "MATH-500",
        "benchmark_index": "101",
        "note": "verbatim MATH-500 #101 duplicate missed due to \\overline{r_1} vs \\overline{r}_1 tokenization",
    },
}

# Logged transparently without mutating the frozen dev split (confirmed absent from the
# 24 surveyed problems in runs/gate0-survey-final/responses.jsonl).
MANUAL_REVIEW_DEV_FLAGGED: dict[str, dict[str, str]] = {
    "2b0f016c-bf60-4861-a711-0bb99b8b052e": {
        "benchmark": "AMC23",
        "benchmark_index": "29",
        "note": "verbatim AMC23 #29 duplicate in frozen dev split (not in Gate 0 survey; flagged for reporting, never trained on)",
    },
}

_ASY_BLOCK_RE = re.compile(
    r"\[asy\].*?\[/asy\]|\\begin\{asy\}.*?\\end\{asy\}|```asy.*?```",
    flags=re.DOTALL | re.IGNORECASE,
)
_BOILERPLATE_PATTERNS = (
    re.compile(
        r"(?:the\s+(?:final\s+|original\s+)?)?(?:answer|value|probability|area|volume|sum|product|result|ratio|length|distance)\s+"
        r"(?:can\s+be\s+(?:written|expressed|simplified)|is)\s+(?:in\s+the\s+form|as)\b.*$",
        flags=re.DOTALL | re.IGNORECASE,
    ),
    re.compile(
        r"where\s+[^.]{0,120}?(?:relatively\s+prime|not\s+divisible\s+by\s+the\s+square\s+of\s+any\s+prime).*$",
        flags=re.DOTALL | re.IGNORECASE,
    ),
    re.compile(
        r"(?:express|provide)\s+your\s+answer\s+(?:as\s+a\s+common\s+fraction|in\s+simplest\s+radical\s+form|in\s+terms\s+of|in\s+the\s+form).*$",
        flags=re.DOTALL | re.IGNORECASE,
    ),
    re.compile(
        r"provide\s+your\s+answer\s+as\s+an?\s+\w+\.?\s*$",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"find\s+the\s+remainder\s+when\s+\$?[a-z]+\$?\s+is\s+divided\s+by\s+\$?1000\$?\.?\s*$",
        flags=re.IGNORECASE,
    ),
)


def strip_decontam_boilerplate(problem: str) -> str:
    """Remove Asymptote drawing blocks and standard contest answer-format suffixes."""
    cleaned = _ASY_BLOCK_RE.sub(" ", problem)
    for pattern in _BOILERPLATE_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    return cleaned.strip() or problem


def decontam_tokenize(problem: str) -> tuple[str, ...]:
    """Normalized token sequence for overlap matching after removing boilerplate."""
    return tokenize(strip_decontam_boilerplate(problem))

SPLIT_SEED = 20261123
DEV_SIZE = 500


@dataclass(frozen=True)
class DecontaminationPolicy:
    near_threshold: float = NEAR_THRESHOLD
    trigram_containment_threshold: float = TRIGRAM_CONTAINMENT_THRESHOLD
    fivegram_containment_threshold: float = FIVEGRAM_CONTAINMENT_THRESHOLD
    contiguous_span_threshold: int = CONTIGUOUS_SPAN_THRESHOLD
    min_shared_trigrams: int = MIN_SHARED_TRIGRAMS
    min_shared_fivegrams: int = MIN_SHARED_FIVEGRAMS
    min_tokens_for_containment: int = MIN_TOKENS_FOR_CONTAINMENT


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def download_sources(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, (repo, revision, filename) in SOURCES.items():
        path = directory / name
        if path.exists():
            continue
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"
        temp = path.with_suffix(path.suffix + ".partial")
        urllib.request.urlretrieve(url, temp)
        temp.replace(path)


def read_rows(path: Path, columns: list[str]):
    if path.suffix == ".jsonl":
        with path.open() as source:
            yield from (json.loads(line) for line in source if line.strip())
    else:
        from pyarrow.parquet import ParquetFile

        for batch in ParquetFile(path).iter_batches(columns=columns):
            yield from batch.to_pylist()


def tokenize(problem: str) -> tuple[str, ...]:
    problem = unicodedata.normalize("NFKC", problem).casefold()
    problem = re.sub(r"\\(?:left|right|displaystyle|textstyle)\b", "", problem)
    problem = problem.replace("−", "-").replace("’", "'")
    return tuple(re.findall(r"\w+|[^\w\s$\\{}]", problem))


def ngrams(tokens: tuple[str, ...], n: int) -> set[tuple[str, ...]]:
    if not tokens:
        return set()
    size = min(n, len(tokens))
    return {tokens[i : i + size] for i in range(len(tokens) - size + 1)}


def shingles(tokens: tuple[str, ...]) -> set[tuple[str, ...]]:
    return ngrams(tokens, 3)


def longest_common_token_span(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    """Exact longest contiguous normalized-token substring between ``a`` and ``b``."""
    if not a or not b:
        return 0
    # Index positions of tokens in the shorter sequence for fast exact DP.
    if len(a) > len(b):
        a, b = b, a
    positions: dict[str, list[int]] = defaultdict(list)
    for i, tok in enumerate(a):
        positions[tok].append(i)
    prev: dict[int, int] = {}
    best = 0
    for tok in b:
        curr: dict[int, int] = {}
        for i in positions.get(tok, ()):
            length = prev.get(i - 1, 0) + 1
            curr[i] = length
            if length > best:
                best = length
        prev = curr
    return best


def dapo_question(conversation: list[dict]) -> str:
    if len(conversation) != 1 or conversation[0]["role"] != "user":
        raise ValueError("unexpected DAPO prompt schema")
    full = conversation[0]["content"].strip()
    if DAPO_MARKER not in full:
        return full
    before, after = full.split(DAPO_MARKER, 1)
    instruction, separator, question = after.partition("\n\n")
    if not separator or not question.strip() or "$Answer" not in instruction:
        raise ValueError("unrecognized DAPO question wrapper")
    if before.strip() and "solve" not in before.casefold():
        raise ValueError("unrecognized DAPO prompt preamble")
    return question.rstrip().removesuffix(DAPO_SUFFIX).strip()


class OverlapIndex:
    """Deterministic multi-signal holdout overlap detector (exact, Jaccard, containment, span)."""

    def __init__(self, rows):
        self.exact: dict[tuple[str, ...], tuple[str, str]] = {}
        self.inv3: dict[tuple[str, ...], set[int]] = defaultdict(set)
        self.inv5: dict[tuple[str, ...], set[int]] = defaultdict(set)
        self.rows: list[tuple[str, str, tuple[str, ...], int, int]] = []
        for bank, key, question in rows:
            full_tokens = tokenize(question)
            tokens = decontam_tokenize(question)
            g3 = ngrams(tokens, 3)
            g5 = ngrams(tokens, 5) if len(tokens) >= 5 else set()
            self.exact.setdefault(full_tokens, (bank, key))
            self.exact.setdefault(tokens, (bank, key))
            row_id = len(self.rows)
            self.rows.append((bank, key, tokens, len(g3), len(g5)))
            for gram in g3:
                self.inv3[gram].add(row_id)
            for gram in g5:
                self.inv5[gram].add(row_id)

    def match(self, tokens: tuple[str, ...]) -> tuple[float, str, str]:
        """Backward-compatible best trigram-Jaccard match."""
        detail = self.match_detailed(tokens)
        return (detail["similarity"], detail["benchmark"], detail["benchmark_index"])

    def match_detailed(
        self,
        tokens: tuple[str, ...],
        policy: DecontaminationPolicy = DecontaminationPolicy(),
    ) -> dict:
        if tokens in self.exact:
            bank, key = self.exact[tokens]
            return {
                "similarity": 1.0,
                "benchmark": bank,
                "benchmark_index": key,
                "shared_trigrams": len(ngrams(tokens, 3)),
                "trigram_containment_holdout": 1.0,
                "trigram_containment_candidate": 1.0,
                "fivegram_containment_max": 1.0,
                "shared_fivegrams": len(ngrams(tokens, 5)) if len(tokens) >= 5 else 0,
                "longest_common_span": len(tokens),
                "triggered_rules": ["exact"],
                "excluded": True,
            }

        g3 = ngrams(tokens, 3)
        g5 = ngrams(tokens, 5) if len(tokens) >= 5 else set()
        counts3 = Counter(row for gram in g3 for row in self.inv3.get(gram, ()))
        counts5 = Counter(row for gram in g5 for row in self.inv5.get(gram, ()))
        cand_rows = set(counts3.keys()) | set(counts5.keys())

        best = {
            "similarity": 0.0,
            "benchmark": "",
            "benchmark_index": "",
            "shared_trigrams": 0,
            "trigram_containment_holdout": 0.0,
            "trigram_containment_candidate": 0.0,
            "fivegram_containment_max": 0.0,
            "shared_fivegrams": 0,
            "longest_common_span": 0,
            "triggered_rules": [],
            "excluded": False,
        }
        best_rank = (-1, 0.0, 0.0, 0)

        for row_id in cand_rows:
            bank, key, h_tokens, h_g3_len, h_g5_len = self.rows[row_id]
            ov3 = counts3.get(row_id, 0)
            ov5 = counts5.get(row_id, 0)
            jacc3 = ov3 / (len(g3) + h_g3_len - ov3) if (len(g3) + h_g3_len - ov3) > 0 else 0.0
            c3_hold = ov3 / h_g3_len if h_g3_len > 0 else 0.0
            c3_cand = ov3 / len(g3) if len(g3) > 0 else 0.0
            c5_hold = ov5 / h_g5_len if h_g5_len > 0 else 0.0
            c5_cand = ov5 / len(g5) if len(g5) > 0 else 0.0
            c5_max = max(c5_hold, c5_cand)

            # Compute exact contiguous span only when at least one 5-gram matches.
            span = longest_common_token_span(tokens, h_tokens) if ov5 > 0 else 0

            rules: list[str] = []
            if jacc3 >= policy.near_threshold:
                rules.append("trigram_jaccard")

            long_enough = (
                len(tokens) >= policy.min_tokens_for_containment
                and len(h_tokens) >= policy.min_tokens_for_containment
            )
            if (
                long_enough
                and ov3 >= policy.min_shared_trigrams
                and max(c3_hold, c3_cand) >= policy.trigram_containment_threshold
            ):
                rules.append("trigram_containment")
            if (
                long_enough
                and ov5 >= policy.min_shared_fivegrams
                and c5_max >= policy.fivegram_containment_threshold
            ):
                rules.append("fivegram_containment")
            if span >= policy.contiguous_span_threshold:
                rules.append("contiguous_span")

            rank = (1 if rules else 0, jacc3, max(c3_hold, c3_cand, c5_max), span)
            if rank > best_rank:
                best_rank = rank
                best = {
                    "similarity": jacc3,
                    "benchmark": bank,
                    "benchmark_index": key,
                    "shared_trigrams": ov3,
                    "trigram_containment_holdout": c3_hold,
                    "trigram_containment_candidate": c3_cand,
                    "fivegram_containment_max": c5_max,
                    "shared_fivegrams": ov5,
                    "longest_common_span": span,
                    "triggered_rules": rules,
                    "excluded": bool(rules),
                }
        return best


def write_jsonl(path, rows):
    with path.open("x") as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(
    source: Path,
    output: Path,
    near_threshold: float = NEAR_THRESHOLD,
    policy: DecontaminationPolicy | None = None,
) -> dict:
    from langdetect import DetectorFactory, LangDetectException, detect

    active_policy = (
        policy
        if policy is not None
        else DecontaminationPolicy(near_threshold=near_threshold)
    )
    hashes = {name: sha256(source / name) for name in SOURCES}
    if hashes["dapo.parquet"] != DAPO_SHA256:
        raise ValueError("DAPO file does not match the pinned LFS digest")
    holdouts = []
    for filename, (bank, field, count) in HOLDOUTS.items():
        rows = list(read_rows(source / filename, [field]))
        if len(rows) != count:
            raise ValueError(f"expected {count} questions in {bank}, got {len(rows)}")
        holdouts.extend((bank, str(i), row[field]) for i, row in enumerate(rows))
    overlap = OverlapIndex(holdouts)
    DetectorFactory.seed = SPLIT_SEED
    ids_seen = {}
    repeated_rows = 0
    grouped = defaultdict(list)
    fields = ["prompt", "reward_model", "extra_info"]
    for row in read_rows(source / "dapo.parquet", fields):
        problem_id = str(row["extra_info"]["index"])
        answer = str(row["reward_model"]["ground_truth"])
        if problem_id in ids_seen:
            if ids_seen[problem_id] != (row["prompt"], answer):
                raise ValueError(f"DAPO repeats {problem_id} with a changed question or answer")
            repeated_rows += 1
            continue
        ids_seen[problem_id] = (row["prompt"], answer)
        question = dapo_question(row["prompt"])
        tokens = tokenize(question)
        if not tokens:
            raise ValueError(f"empty DAPO question {problem_id}")
        grouped[tokens].append({"id": problem_id, "problem": question, "answer": answer})

    available, excluded, near_review = [], [], []
    rule_counts: Counter[str] = Counter()
    incremental_over_jaccard = 0
    for tokens, equivalent in grouped.items():
        row, *copies = equivalent
        problem_id, question = row["id"], row["problem"]
        if len({entry["answer"].strip() for entry in equivalent}) > 1:
            excluded.extend({"id": entry["id"], "reason": "conflicting_duplicate_answers",
                             "of": problem_id} for entry in equivalent)
            continue
        excluded.extend({"id": copy["id"], "reason": "duplicate", "of": problem_id}
                        for copy in copies)
        detail = overlap.match_detailed(decontam_tokenize(question), policy=active_policy)
        if not detail["excluded"] and tokens in overlap.exact:
            detail = overlap.match_detailed(tokens, policy=active_policy)
        candidate = {
            "id": problem_id,
            "similarity": detail["similarity"],
            "benchmark": detail["benchmark"],
            "benchmark_index": detail["benchmark_index"],
            "shared_trigrams": detail["shared_trigrams"],
            "trigram_containment_holdout": detail["trigram_containment_holdout"],
            "trigram_containment_candidate": detail["trigram_containment_candidate"],
            "fivegram_containment_max": detail["fivegram_containment_max"],
            "shared_fivegrams": detail["shared_fivegrams"],
            "longest_common_span": detail["longest_common_span"],
            "triggered_rules": detail["triggered_rules"],
        }
        if detail["excluded"]:
            for r in detail["triggered_rules"]:
                rule_counts[r] += 1
            if "exact" not in detail["triggered_rules"] and "trigram_jaccard" not in detail["triggered_rules"]:
                incremental_over_jaccard += 1
            excluded.append({**candidate, "reason": "holdout_overlap"})
            continue
        if (
            detail["similarity"] >= REVIEW_JACCARD_MIN
            or detail["longest_common_span"] >= REVIEW_SPAN_MIN
        ):
            near_review.append(candidate)
        prose = re.sub(r"\$\$.*?\$\$|\$[^$]*\$|\\[a-zA-Z]+", " ", question, flags=re.DOTALL)
        try:
            predicted = detect(prose)
        except LangDetectException:
            predicted = None
        if predicted != "en":
            excluded.append({"id": problem_id, "reason": "non_english_or_uncertain",
                             "prediction": predicted})
            continue
        available.append(row)
    if len(available) <= DEV_SIZE:
        raise ValueError("insufficient eligible data for development and training")
    available.sort(key=lambda row: row["id"])
    random.Random(SPLIT_SEED).shuffle(available)
    dev, raw_pool = available[:DEV_SIZE], available[DEV_SIZE:]

    # Deterministic post-split manual-review exclusions on train_pool only,
    # keeping dev.jsonl, Gate 0 survey, and StratumGrid byte-identical.
    pool = []
    applied_manual_train: list[dict] = []
    for row in raw_pool:
        meta = MANUAL_REVIEW_TRAIN_EXCLUSIONS.get(row["id"])
        if meta is not None:
            record = {
                "id": row["id"],
                "reason": "manual_review_holdout_overlap",
                **meta,
            }
            excluded.append(record)
            applied_manual_train.append(record)
        else:
            pool.append(row)
    dev_flagged = [
        {"id": row["id"], **MANUAL_REVIEW_DEV_FLAGGED[row["id"]]}
        for row in dev
        if row["id"] in MANUAL_REVIEW_DEV_FLAGGED
    ]

    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "dev.jsonl", dev)
    write_jsonl(output / "train_pool.jsonl", pool)
    write_jsonl(output / "excluded.jsonl", excluded)
    write_jsonl(
        output / "near_overlap_review.jsonl",
        sorted(near_review, key=lambda row: (-row["similarity"], -row["longest_common_span"])),
    )
    report = {
        "source_sha256": hashes,
        "output_sha256": {path.name: sha256(path) for path in output.glob("*.jsonl")},
        "source_rows": len(ids_seen) + repeated_rows,
        "unique_source_ids": len(ids_seen),
        "identical_repeated_id_rows": repeated_rows,
        "holdout_rows": dict(Counter(bank for bank, _, _ in holdouts)),
        "excluded_by_reason": dict(Counter(row["reason"] for row in excluded)),
        "holdout_exclusion_rule_counts": dict(rule_counts),
        "incremental_exclusions_beyond_jaccard": incremental_over_jaccard,
        "exact_holdout_exclusions": rule_counts.get("exact", 0),
        "manual_review_train_exclusions": applied_manual_train,
        "manual_review_dev_flagged": dev_flagged,
        "possible_near_overlaps_for_review": len(near_review),
        "decontamination_policy": {
            "holdout_trigram_jaccard_threshold": active_policy.near_threshold,
            "trigram_containment_threshold": active_policy.trigram_containment_threshold,
            "fivegram_containment_threshold": active_policy.fivegram_containment_threshold,
            "contiguous_span_threshold": active_policy.contiguous_span_threshold,
            "min_shared_trigrams": active_policy.min_shared_trigrams,
            "min_shared_fivegrams": active_policy.min_shared_fivegrams,
            "min_tokens_for_containment": active_policy.min_tokens_for_containment,
        },
        "language_filter": "langdetect 1.0.9 top prediction on prose with inline math removed",
        "split_seed": SPLIT_SEED,
        "dev_rows": len(dev),
        "eligible_train_rows": len(pool),
    }
    (output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--near-threshold", type=float, default=NEAR_THRESHOLD)
    args = parser.parse_args()
    if not 0.3 <= args.near_threshold <= 1.0:
        parser.error("near-duplicate threshold must be between 0.3 and 1.0")
    if args.download:
        download_sources(args.source)
    print(json.dumps(prepare(args.source, args.out, args.near_threshold), indent=2))


if __name__ == "__main__":
    main()
