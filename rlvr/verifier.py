"""Math-Verify integration with explicit extraction, parser-status, and timeout auditing.

Reuses ``rlvr._utils.grading.last_boxed`` for balanced ``\\boxed{...}`` extraction
while adding explicit separation of mathematical incorrectness from extraction,
malformed-box, parser, truncation, and timeout failures.
"""
from __future__ import annotations

import re
import signal
from contextlib import contextmanager

from rlvr._utils.grading import last_boxed

_ANSWER_LINE_RE = re.compile(r"(?:^|\n)\s*Answer\s*:\s*(.+)$", flags=re.IGNORECASE)
_UNCLOSED_BOXED_RE = re.compile(r"\\boxed\s*\{")


class _VerifierTimeout(TimeoutError):
    pass


@contextmanager
def _alarm_timeout(seconds: int):
    if seconds <= 0:
        yield
        return

    def _handler(_signum, _frame):
        raise _VerifierTimeout(f"math_verify timed out after {seconds}s")

    prev_handler = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)


def extract_answer_diagnostics(response_text: str) -> dict:
    """Extract last balanced ``\\boxed{...}`` and detect malformed/unboxed patterns."""
    # Check both full text and post-</think> portion if present.
    # Use rfind so a literal "</think>" mention inside reasoning does not split prematurely.
    end_think_pos = response_text.rfind("</think>")
    after_think_text = response_text[end_think_pos + len("</think>") :] if end_think_pos != -1 else response_text

    boxed_after = last_boxed(after_think_text)
    boxed_full = last_boxed(response_text)
    # Prefer balanced boxed answer after </think> if present; otherwise fall back to full text
    # and record whether the only box occurred inside <think>.
    if boxed_after is not None:
        extracted = boxed_after
        box_location = "after_think" if end_think_pos != -1 else "no_think_tag"
    elif boxed_full is not None:
        extracted = boxed_full
        box_location = "inside_think_only"
    else:
        extracted = None
        box_location = "none"

    has_boxed_marker = bool(_UNCLOSED_BOXED_RE.search(response_text))
    has_unclosed_boxed = has_boxed_marker and (boxed_full is None)
    ans_line_match = _ANSWER_LINE_RE.search(after_think_text.strip())
    answer_line_text = ans_line_match.group(1).strip() if ans_line_match else None

    return {
        "extracted_answer": extracted,
        "has_boxed_answer": extracted is not None,
        "box_location": box_location,
        "has_unclosed_boxed": has_unclosed_boxed,
        "fallback_answer_line": answer_line_text,
    }


def verify_response(
    gold: str,
    response_text: str,
    truncated: bool,
    reward_correct: float = 1.0,
    reward_incorrect: float = 0.0,
    timeout_seconds: int = 10,
) -> dict:
    """Verify a single mathematical response with full failure-mode separation.

    Always distinguishes:
    - ``graded`` (math_correct vs math_incorrect)
    - ``truncated_no_box`` / ``truncated_with_box`` (generation hit cap)
    - ``unboxed_malformed_box`` (``\\boxed{`` opened but unbalanced/unclosed)
    - ``unboxed_answer_line`` (emitted ``Answer: ...`` instead of ``\\boxed{}``)
    - ``unboxed`` (no boxed answer produced)
    - ``parse_failed_actual`` / ``parse_failed_target``
    - ``timeout`` / ``verifier_error``
    """
    from math_verify import LatexExtractionConfig, parse, verify

    diag = extract_answer_diagnostics(response_text)
    boxed = diag["extracted_answer"]

    base = {
        "reward": float(reward_incorrect),
        "correct": False,
        "extracted_answer": boxed,
        "has_boxed_answer": diag["has_boxed_answer"],
        "box_location": diag["box_location"],
        "has_unclosed_boxed": diag["has_unclosed_boxed"],
        "fallback_answer_line": diag["fallback_answer_line"],
        "parser_status": "",
        "failure_category": "",
        "ungradable": True,
        "error_message": None,
        "boxed_matches_if_truncated": None,
    }

    clean_gold = str(gold).strip()
    if clean_gold.startswith("$") and clean_gold.endswith("$"):
        clean_gold = clean_gold.strip("$").strip()

    def _run_mv(boxed_str: str) -> tuple[bool, str, str | None]:
        extract = [LatexExtractionConfig()]
        with _alarm_timeout(timeout_seconds):
            target = parse(f"${clean_gold}$", extract, fallback_mode="no_fallback")
            if not target:
                return False, "parse_failed_target", f"Math-Verify could not parse gold={clean_gold!r}"
            actual = parse(f"${boxed_str}$", extract, fallback_mode="no_fallback")
            if not actual:
                return False, "parse_failed_actual", f"Math-Verify could not parse boxed={boxed_str!r}"
            ok = bool(verify(target, actual))
            return ok, "graded", None

    if truncated:
        # Strict E0-A / RLVR contract: truncated trajectories receive reward_incorrect (0.0),
        # while we STILL audit whether a boxed answer happened to appear before truncation.
        if boxed is not None:
            try:
                ok_tr, _, _ = _run_mv(boxed)
                base["boxed_matches_if_truncated"] = ok_tr
            except Exception:
                base["boxed_matches_if_truncated"] = None
            base["parser_status"] = "truncated_with_box"
        else:
            base["parser_status"] = "truncated_no_box"
        base["failure_category"] = "truncation"
        return base

    if boxed is None:
        if diag["has_unclosed_boxed"]:
            base["parser_status"] = "unboxed_malformed_box"
            base["failure_category"] = "extraction_malformed"
        elif diag["fallback_answer_line"] is not None:
            base["parser_status"] = "unboxed_answer_line"
            base["failure_category"] = "extraction_format_mismatch"
        else:
            base["parser_status"] = "unboxed"
            base["failure_category"] = "extraction_missing"
        return base

    try:
        ok, status, err = _run_mv(boxed)
    except _VerifierTimeout as exc:
        base["parser_status"] = "timeout"
        base["failure_category"] = "infrastructure_timeout"
        base["error_message"] = str(exc)
        return base
    except Exception as exc:  # pragma: no cover - defensive runtime capture
        base["parser_status"] = "verifier_error"
        base["failure_category"] = "infrastructure_error"
        base["error_message"] = f"{type(exc).__name__}: {exc}"
        return base

    base["parser_status"] = status
    base["error_message"] = err
    if status == "graded":
        base["ungradable"] = False
        base["correct"] = ok
        base["reward"] = float(reward_correct if ok else reward_incorrect)
        base["failure_category"] = "correct" if ok else "math_incorrect"
    elif status == "parse_failed_actual":
        base["failure_category"] = "parser_failure_actual"
    else:
        base["failure_category"] = "parser_failure_target"
    return base
