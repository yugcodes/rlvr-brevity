"""Build and audit frozen Countdown & Coding s_err recovery banks from pi_0 harvest rollouts.

Enforces all four methodological safeguards (Correction A + Cut-Point Guard + rep4 < 0.40 + zero leakage):
  1. Only uses genuine pi_0 failing rollouts (prioritizing completed_wrong over truncated).
  2. Requires positive evidence of an active mistake INSIDE the prefix (<= 3,072 tokens, strictly
     before </think> and BEFORE self-correction):
       - Countdown: machine-verified arithmetic_miscalculation or invalid_number_usage_claim on the
         exact final line of the prefix, with zero valid solution anywhere in the prefix.
       - Coding: Tier 1 = mid-<think> Python code draft that executes and FAILS unit tests in the
         isolated sandbox (zero earlier passing drafts); Tier 2 = complete <think> <= 3,072 tok from
         a completed_wrong rollout whose final code failed unit tests (flagged for manual bug audit).
  3. Enforces prefix_rep4 < 0.40 (non-repetitive initial state) and 128 <= prefix_tokens <= 3072.
  4. Writes a human-readable manual audit report so every selected prefix can be inspected and
     marked verified before freezing the final bank.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from rlvr.phase4_ext import (
    find_coding_erroneous_prefix_cut,
    find_countdown_explicit_error_cut,
)
from rlvr.train_data import load_jsonl, write_jsonl


def extract_countdown_bank(
    *,
    candidates_path: Path,
    harvest_path: Path,
    model_path: str,
    output_dir: Path,
    target_n: int = 64,
) -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(model_path)
    cands_by_cid = {str(r["canon_id"]): r for r in load_jsonl(candidates_path)}
    harvest_by_cid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in load_jsonl(harvest_path):
        harvest_by_cid[str(r["canon_id"])].append(r)

    selected: list[dict[str, Any]] = []
    skipped_reasons: collections.Counter[str] = collections.Counter()

    # Deterministic iteration sorted by canon_id
    for cid in sorted(cands_by_cid.keys()):
        it = cands_by_cid[cid]
        rows = harvest_by_cid.get(cid, [])
        if not rows:
            skipped_reasons["no_harvest_rows"] += 1
            continue
        # Prioritize completed_wrong over truncated; ignore correct rollouts
        wrong_rows = [r for r in rows if not r["correct"]]
        if not wrong_rows:
            skipped_reasons["all_correct_in_harvest"] += 1
            continue
        wrong_rows.sort(key=lambda r: (1 if r["truncated"] else 0, r["sample_idx"]))

        best_cut: dict[str, Any] | None = None
        best_parent: dict[str, Any] | None = None
        for wr in wrong_rows:
            cut = find_countdown_explicit_error_cut(
                response_text=str(wr["response_text"]),
                nums=[int(x) for x in it["nums"]],
                target=int(it["target"]),
                tokenizer=tok,
                min_prefix_tokens=128,
                max_prefix_tokens=3072,
                max_prefix_rep4=0.40,
            )
            if cut is not None:
                best_cut = cut
                best_parent = wr
                break

        if best_cut is None or best_parent is None:
            skipped_reasons["no_verified_active_error_in_window"] += 1
            continue

        n_corr_harvest = sum(1 for r in rows if r["correct"])
        selected.append(
            {
                "domain": "countdown",
                "canon_id": cid,
                "source_id": it.get("source_id"),
                "difficulty_stratum": "4_nums",
                "nums": [int(x) for x in it["nums"]],
                "target": int(it["target"]),
                "problem": str(it["problem"]),
                "prompt_text": str(it["prompt_text"]),
                "prompt_token_ids": list(best_parent["prompt_token_ids"]),
                "harvest_pi0_pass_rate": round(n_corr_harvest / len(rows), 4),
                "parent_sample_idx": int(best_parent["sample_idx"]),
                "parent_truncated": bool(best_parent["truncated"]),
                "erroneous_prefix_text": best_cut["prefix_text"],
                "erroneous_prefix_token_ids": best_cut["prefix_token_ids"],
                "erroneous_prefix_tokens": int(best_cut["prefix_tokens"]),
                "prefix_rep4": float(best_cut["prefix_rep4"]),
                "err_type": best_cut["err_type"],
                "err_expression": best_cut["err_expression"],
                "err_detail": best_cut["err_detail"],
                "err_line": best_cut["err_line"],
                "context_tail": best_cut["context_tail"],
                "manual_error_verified": False,
            }
        )

    # Sort to prioritize problems with non-zero pi_0 harvest solvability (more informative) while keeping all valid
    # Actually keep purely deterministic by canon_id (no solvability-based cherry-picking!)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_path = output_dir / "countdown_err_all_candidates_extracted.jsonl"
    write_jsonl(all_path, selected)

    # Also write compact human-readable audit file
    audit_lines: list[str] = [f"# Countdown s_err Manual Audit Sheet ({len(selected)} extracted candidates)\n"]
    for i, e in enumerate(selected):
        audit_lines.append(
            f"## [{i:02d}] {e['canon_id']} | nums={e['nums']} target={e['target']} | "
            f"tok={e['erroneous_prefix_tokens']} rep4={e['prefix_rep4']} | "
            f"parent_trunc={e['parent_truncated']} | harvest_p={e['harvest_pi0_pass_rate']}"
        )
        audit_lines.append(f"- **Type**: `{e['err_type']}`")
        audit_lines.append(f"- **Expr**: `{e['err_expression']}` — {e['err_detail']}")
        audit_lines.append(f"- **Tail**:\n```text\n{e['context_tail']}\n```\n")
    (output_dir / "countdown_err_audit_sheet.md").write_text("\n".join(audit_lines), encoding="utf-8")

    summary = {
        "n_candidates_screened": len(cands_by_cid),
        "n_extracted": len(selected),
        "target_n": target_n,
        "by_err_type": dict(collections.Counter(e["err_type"] for e in selected)),
        "by_parent_trunc": dict(collections.Counter(str(e["parent_truncated"]) for e in selected)),
        "skipped_reasons": dict(skipped_reasons),
        "harvest_solvable_count": sum(1 for e in selected if e["harvest_pi0_pass_rate"] > 0),
    }
    (output_dir / "countdown_err_extraction_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def extract_coding_bank(
    *,
    candidates_path: Path,
    harvest_path: Path,
    model_path: str,
    output_dir: Path,
    target_n: int = 64,
) -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(model_path)
    cands_by_cid = {str(r["canon_id"]): r for r in load_jsonl(candidates_path)}
    harvest_by_cid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in load_jsonl(harvest_path):
        harvest_by_cid[str(r["canon_id"])].append(r)

    tier1_selected: list[dict[str, Any]] = []
    tier2_selected: list[dict[str, Any]] = []
    skipped_reasons: collections.Counter[str] = collections.Counter()

    valid_fail_statuses = {"assertion_failed", "runtime_error", "recursion_error", "wall_timeout", "cpu_timeout", "memory_limit"}

    for cid in sorted(cands_by_cid.keys()):
        it = cands_by_cid[cid]
        rows = harvest_by_cid.get(cid, [])
        if not rows:
            skipped_reasons["no_harvest_rows"] += 1
            continue
        # Strictly require genuine completed_wrong rollouts whose final code FAILED unit tests
        wrong_rows = [
            r
            for r in rows
            if (not r["correct"])
            and (not r["truncated"])
            and (r.get("verifier_result") or {}).get("exec_status") in valid_fail_statuses
        ]
        if not wrong_rows:
            skipped_reasons["no_completed_test_failure"] += 1
            continue

        # Try all wrong rollouts, strictly preferring Tier 1 (unit-test-failing mid-think draft) over Tier 2
        best_t1 = None
        best_t2 = None
        for wr in wrong_rows:
            cut = find_coding_erroneous_prefix_cut(
                response_text=str(wr["response_text"]),
                test_code=str(it["test_code"]),
                tokenizer=tok,
                min_prefix_tokens=128,
                max_prefix_tokens=3072,
                max_prefix_rep4=0.40,
            )
            if cut is None:
                continue
            if cut["err_evidence_tier"] == "tier1_mid_think_draft_failed_tests":
                best_t1 = (cut, wr)
                break
            elif best_t2 is None:
                best_t2 = (cut, wr)

        chosen = best_t1 or best_t2
        if chosen is None:
            skipped_reasons["no_active_error_prefix_in_window"] += 1
            continue

        cut, wr = chosen
        n_corr_harvest = sum(1 for r in rows if r["correct"])
        entry = {
            "domain": "coding",
            "canon_id": cid,
            "source_id": it.get("source_id"),
            "subset": it.get("subset"),
            "difficulty_stratum": str(it.get("difficulty_stratum", "unknown")),
            "candidate_origin": it.get("candidate_origin"),
            "problem": str(it["problem"]),
            "prompt_text": str(it["prompt_text"]),
            "prompt_token_ids": list(wr["prompt_token_ids"]),
            "test_code": str(it["test_code"]),
            "gold_solution": str(it.get("gold_solution", "")),
            "harvest_pi0_pass_rate": round(n_corr_harvest / len(rows), 4),
            "parent_sample_idx": int(wr["sample_idx"]),
            "parent_exec_status": (wr.get("verifier_result") or {}).get("exec_status"),
            "parent_error_type": (wr.get("verifier_result") or {}).get("error_type"),
            "parent_stderr_preview": (wr.get("verifier_result") or {}).get("stderr_preview"),
            "erroneous_prefix_text": cut["prefix_text"],
            "erroneous_prefix_token_ids": cut["prefix_token_ids"],
            "erroneous_prefix_tokens": int(cut["prefix_tokens"]),
            "prefix_rep4": float(cut["prefix_rep4"]),
            "err_evidence_tier": cut["err_evidence_tier"],
            "err_type": cut["err_evidence_tier"],
            "draft_exec_status": cut["draft_exec_status"],
            "draft_error_type": cut["draft_error_type"],
            "draft_stderr_preview": cut["draft_stderr_preview"],
            "context_tail": cut["context_tail"],
            "manual_error_verified": False,
        }
        if cut["err_evidence_tier"] == "tier1_mid_think_draft_failed_tests":
            tier1_selected.append(entry)
        else:
            tier2_selected.append(entry)

    selected = tier1_selected + tier2_selected
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "coding_err_all_candidates_extracted.jsonl", selected)

    audit_lines = [
        f"# Coding s_err Manual Audit Sheet (Tier1={len(tier1_selected)}, Tier2={len(tier2_selected)}, Total={len(selected)})\n"
    ]
    for i, e in enumerate(selected):
        audit_lines.append(
            f"## [{i:02d}] {e['canon_id']} | diff={e['difficulty_stratum']} | tier={e['err_evidence_tier']} | "
            f"tok={e['erroneous_prefix_tokens']} rep4={e['prefix_rep4']} | harvest_p={e['harvest_pi0_pass_rate']}"
        )
        audit_lines.append(
            f"- **Parent failure**: `{e['parent_exec_status']}` ({e['parent_error_type']}): `{e['parent_stderr_preview']}`"
        )
        if e["draft_exec_status"]:
            audit_lines.append(
                f"- **Mid-think draft failure**: `{e['draft_exec_status']}` ({e['draft_error_type']}): `{e['draft_stderr_preview']}`"
            )
        audit_lines.append(f"- **Problem preview**: {e['problem'][:220].replace(chr(10), ' ')}")
        audit_lines.append(f"- **Prefix Tail**:\n```text\n{e['context_tail']}\n```\n")
    (output_dir / "coding_err_audit_sheet.md").write_text("\n".join(audit_lines), encoding="utf-8")

    summary = {
        "n_candidates_screened": len(cands_by_cid),
        "n_extracted_total": len(selected),
        "n_tier1_draft_failed_tests": len(tier1_selected),
        "n_tier2_end_of_think": len(tier2_selected),
        "target_n": target_n,
        "by_difficulty": dict(collections.Counter(e["difficulty_stratum"] for e in selected)),
        "skipped_reasons": dict(skipped_reasons),
        "harvest_solvable_count": sum(1 for e in selected if e["harvest_pi0_pass_rate"] > 0),
    }
    (output_dir / "coding_err_extraction_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates-dir", type=Path, required=True)
    p.add_argument("--harvest-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-path", type=str, default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    p.add_argument("--target-n", type=int, default=64)
    args = p.parse_args()

    cd_sum = extract_countdown_bank(
        candidates_path=args.candidates_dir / "countdown_err_candidates_128.jsonl",
        harvest_path=args.harvest_dir / "harvest_countdown_pi0_rollouts.jsonl",
        model_path=args.model_path,
        output_dir=args.output_dir,
        target_n=args.target_n,
    )
    kc_sum = extract_coding_bank(
        candidates_path=args.candidates_dir / "coding_err_candidates_144.jsonl",
        harvest_path=args.harvest_dir / "harvest_coding_pi0_rollouts.jsonl",
        model_path=args.model_path,
        output_dir=args.output_dir,
        target_n=args.target_n,
    )
    print("=== COUNTDOWN EXTRACTION ===")
    print(json.dumps(cd_sum, indent=2))
    print("=== CODING EXTRACTION ===")
    print(json.dumps(kc_sum, indent=2))


if __name__ == "__main__":
    main()
