"""Unit tests for Phase 4-Extension: HumanEval+ grader, active-error s_err detectors, & round-trip."""
from __future__ import annotations

import json
from pathlib import Path

from rlvr.phase4_ext import (
    _HE32_BROKEN_LINE,
    _HE32_FIXED_LINE,
    assemble_humaneval_plus_candidate,
    build_domain_err_summary_from_rows,
    extract_prompt_preamble,
    find_coding_erroneous_prefix_cut,
    find_countdown_explicit_error_cut,
    patch_humaneval_plus_test,
    prefix_has_countdown_solution,
    reconstruct_domain_err_summary,
    verify_humaneval_plus_response,
)


class _DummyTokenizer:
    """Fast whitespace tokenizer for deterministic unit testing."""

    def __call__(self, text: str, add_special_tokens: bool = False):
        toks = [abs(hash(w)) % 50000 for w in text.split()]

        class _Out:
            input_ids = toks

        return _Out()


def test_humaneval32_patch_and_sign_regression():
    broken = (
        "import math\n"
        "def _poly(xs, x): return sum(c * math.pow(x, i) for i, c in enumerate(xs))\n"
        "def check(candidate):\n"
        "    inputs = [[[1, 2]]]\n"
        "    results = [-0.5]\n"
        "    for i, (inp, exp) in enumerate(zip(inputs, results)):\n"
        f"        {_HE32_BROKEN_LINE}\n"
    )
    fixed = patch_humaneval_plus_test("HumanEval/32", broken)
    assert _HE32_FIXED_LINE in fixed
    prompt = (
        "import math\n"
        "def poly(xs, x): return sum(c * math.pow(x, i) for i, c in enumerate(xs))\n"
        "def find_zero(xs: list):\n"
        "    '''doc'''\n"
    )
    # Correct root -0.5 passes even if model omits helper poly()!
    ok = verify_humaneval_plus_response(
        prompt=prompt,
        entry_point="find_zero",
        test_code=fixed,
        response_text="</think>\n```python\ndef find_zero(xs):\n    return -xs[0] / xs[1]\n```",
        truncated=False,
    )
    assert ok["correct"] is True

    # Both large positive AND large negative wrong roots MUST fail (tests abs())
    bad_pos = verify_humaneval_plus_response(
        prompt=prompt,
        entry_point="find_zero",
        test_code=fixed,
        response_text="</think>\n```python\ndef find_zero(xs):\n    return 999999.0\n```",
        truncated=False,
    )
    bad_neg = verify_humaneval_plus_response(
        prompt=prompt,
        entry_point="find_zero",
        test_code=fixed,
        response_text="</think>\n```python\ndef find_zero(xs):\n    return -999999.0\n```",
        truncated=False,
    )
    assert bad_pos["correct"] is False
    assert bad_neg["correct"] is False


def test_humaneval_helper_preamble_assembly():
    prompt = (
        "from typing import List\n\n"
        "def helper(x: int) -> int:\n"
        "    return x + 1\n\n"
        "def solve(xs: List[int]) -> List[int]:\n"
        "    '''doc'''\n"
    )
    pre = extract_prompt_preamble(prompt, "solve")
    assert "from typing import List" in pre
    assert "def helper" in pre
    assert "def solve" not in pre

    assembled = assemble_humaneval_plus_candidate(prompt, "solve", "def solve(xs: List[int]) -> List[int]:\n    return [helper(x) for x in xs]")
    test_code = "def check(candidate):\n    assert candidate([1, 2]) == [2, 3]\n"
    res = verify_humaneval_plus_response(
        prompt=prompt,
        entry_point="solve",
        test_code=test_code,
        response_text=f"</think>\n```python\ndef solve(xs: List[int]) -> List[int]:\n    return [helper(x) for x in xs]\n```",
        truncated=False,
    )
    assert res["correct"] is True
    assert "def helper" in assembled


def test_countdown_explicit_error_detector_and_leak_guard():
    tok = _DummyTokenizer()
    filler = " ".join(f"step{i}" for i in range(160))

    # Case 1: Genuine arithmetic miscalculation (17 * 4 = 64 instead of 68)
    trace_err = (
        f"{filler}\n"
        "Let us try multiplying 17 and 4 first.\n"
        "We compute 17 * 4 = 64.\n"
        "Wait actually 17 * 4 = 68, let me recalculate!\n</think>\n\\boxed{17*4+2+1}"
    )
    cut = find_countdown_explicit_error_cut(
        response_text=trace_err,
        nums=[17, 4, 2, 1],
        target=71,
        tokenizer=tok,
        min_prefix_tokens=100,
        max_prefix_tokens=3072,
    )
    assert cut is not None
    assert cut["err_type"] == "arithmetic_miscalculation"
    assert "17 * 4 = 64" in cut["err_expression"]
    # Crucial cut-point guard: self-correction line MUST NOT be inside prefix!
    assert "Wait actually" not in cut["prefix_text"]
    assert "</think>" not in cut["prefix_text"]

    # Case 2: Hypothetical equation ("We need 17 * 4 = 70") must NOT trigger false error
    trace_hyp = f"{filler}\nWe need 17 * 4 = 70 to work?\n</think>\n"
    assert find_countdown_explicit_error_cut(
        response_text=trace_hyp, nums=[17, 4, 2, 1], target=71, tokenizer=tok, min_prefix_tokens=100
    ) is None

    # Case 3: Prefix that already leaked the exact solution MUST be rejected
    assert prefix_has_countdown_solution("Aha (17 * 4) + 2 + 1 works", [17, 4, 2, 1], 71) is True
    trace_leak = f"{filler}\nWait (17 * 4) + 2 + 1 gives 71.\nThen 17 * 4 = 64.\n</think>\n"
    assert find_countdown_explicit_error_cut(
        response_text=trace_leak, nums=[17, 4, 2, 1], target=71, tokenizer=tok, min_prefix_tokens=100
    ) is None


def test_coding_tier1_mid_think_draft_bug_detector():
    tok = _DummyTokenizer()
    filler = " ".join(f"thought{i}" for i in range(160))
    test_code = "from solution import add_one\ndef test_1():\n    assert add_one(3) == 4\n    assert add_one(0) == 1\n"

    # Tier 1: Mid-think buggy draft fails unit test -> cut immediately after draft, before debug!
    trace_bug = (
        f"{filler}\n"
        "Here is my draft implementation:\n"
        "```python\ndef add_one(x):\n    return x + 2\n```\n"
        "Wait, let me check add_one(3) -> returns 5, that is wrong! It should be x + 1.\n</think>\n"
    )
    cut = find_coding_erroneous_prefix_cut(
        response_text=trace_bug,
        test_code=test_code,
        tokenizer=tok,
        min_prefix_tokens=100,
        max_prefix_tokens=3072,
    )
    assert cut is not None
    assert cut["err_evidence_tier"] == "tier1_mid_think_draft_failed_tests"
    assert cut["draft_exec_status"] == "assertion_failed"
    assert "Wait, let me check" not in cut["prefix_text"]

    # If mid-think draft ALREADY passes unit tests -> must be rejected (no solution leak)!
    trace_good = (
        f"{filler}\n"
        "```python\ndef add_one(x):\n    return x + 1\n```\n"
        "Let me double check.\n</think>\n"
    )
    assert find_coding_erroneous_prefix_cut(
        response_text=trace_good,
        test_code=test_code,
        tokenizer=tok,
        min_prefix_tokens=100,
        max_prefix_tokens=3072,
    ) is None


def test_domain_err_roundtrip_reconstruction(tmp_path: Path):
    bank_path = tmp_path / "cd_bank.jsonl"
    bank_entries = [
        {
            "canon_id": "cd_01",
            "err_type": "arithmetic_miscalculation",
            "difficulty_stratum": "4_nums",
            "erroneous_prefix_tokens": 1000,
        },
        {
            "canon_id": "cd_02",
            "err_type": "invalid_number_usage_claim",
            "difficulty_stratum": "4_nums",
            "erroneous_prefix_tokens": 1500,
        },
    ]
    bank_path.write_text("\n".join(json.dumps(e) for e in bank_entries) + "\n", encoding="utf-8")
    rows = [
        {
            "canon_id": "cd_01",
            "correct": True,
            "truncated": False,
            "cont_tokens": 1800,
            "total_tokens": 2800,
            "rep4": 0.12,
            "has_cjk": False,
            "outcome_4way": "recovered",
            "solved_by_2k": False,
            "solved_by_4k": True,
            "solved_by_6k": True,
            "solved_by_8k": True,
            "solved_by_12k": True,
            "cont_solved_by_2k": True,
            "cont_solved_by_4k": True,
            "cont_solved_by_6k": True,
            "cont_solved_by_8k": True,
            "cont_solved_by_12k": True,
        },
        {
            "canon_id": "cd_02",
            "correct": False,
            "truncated": True,
            "cont_tokens": 10788,
            "total_tokens": 12288,
            "rep4": 0.72,
            "has_cjk": False,
            "outcome_4way": "repetitive_truncation",
            "solved_by_2k": False,
            "solved_by_4k": False,
            "solved_by_6k": False,
            "solved_by_8k": False,
            "solved_by_12k": False,
            "cont_solved_by_2k": False,
            "cont_solved_by_4k": False,
            "cont_solved_by_6k": False,
            "cont_solved_by_8k": False,
            "cont_solved_by_12k": False,
        },
    ]
    traj_path = tmp_path / "countdown_s_err_arm3_s42_trajs.jsonl"
    traj_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    summary = build_domain_err_summary_from_rows(
        domain="countdown",
        label="arm3_rloo_brev_s42_step150",
        model_path="/tmp/m",
        bank_entries=bank_entries,
        bank_path=str(bank_path),
        bank_sha256="deadbeef",
        err_rows=rows,
        decoding_config={"temperature": 0.8},
    )
    summary_path = tmp_path / "countdown_s_err_arm3_s42.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    rebuilt = reconstruct_domain_err_summary(summary_path=summary_path, traj_path=traj_path, bank_path=bank_path)
    assert rebuilt["recovery"]["all_valid"]["recovery_12k"]["mean"] == 0.5
    assert rebuilt["recovery"]["all_valid"]["repetitive_truncation_rate"]["mean"] == 0.5
