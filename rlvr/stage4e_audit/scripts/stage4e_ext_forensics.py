#!/usr/bin/env python3
"""
Phase 4-Extension Zero-GPU Trajectory Forensics
===============================================
Mechanistic analysis over already-saved Phase 4-Extension trajectories (zero GPU):

1. Countdown s_err (N=63, 13 checkpoints, 13,104 rollouts):
   - Why does A3 (RLOO+Brevity) simultaneously raise repetitive truncation (+4.46 pp)
     AND improve recovery (+2.65 pp, 3/3 seeds) while cutting non-repetitive truncation (-5.99 pp)?
   - Tests:
     (a) Stratification by baseline recoverability (pi0/A1 zero-recovery vs recoverable)
     (b) Problem-level Spearman & Pearson correlations between delta rep_trunc,
         delta nonrep_trunc, delta R(12K), and baseline recoverability
     (c) Token-level loop-onset timing (512-tok sliding window, stride 128, local rep4 >= 0.58)
         and pre-loop distinct arithmetic attempts & </think> location
     (d) Immediate post-error behavior (think continuation length, immediate </think> close,
         backtracking cue rate, verifier error breakdown)
     (e) Paired problem-level case studies (biggest A3 gains, biggest rep_trunc shifts with
         non-degraded recovery, A4 vs A2 opposing turnover)

2. Coding s_err (N=45 Tier-1 verified, 13 checkpoints, 9,360 rollouts):
   - Why does A3 (RLOO+Brevity) show a seed-consistent -2.13 pp dip while A4 (PKPO+Brevity)
     buffers it (A4 - A3 = +1.81 pp, 3/3 seeds positive) with 0.00-0.05% tail cycling?
   - Tests:
     (a) Premature </think> closure & post-cut reasoning depth (think_cont_tokens,
         immediate </think> close < 64 tok, post-think tokens)
     (b) Code-level repair vs buggy-draft preservation: exact AST equivalence and normalized
         token-sequence similarity between the frozen Tier-1 buggy prefix draft and final
         extracted_answer, plus revised `def ` count inside <think>, explicit bug-detection
         cues, and dry-run/test-tracing cues
     (c) Pass@k & K=16 continuation diversity: unique normalized ASTs per problem (out of 16),
         problem-level R_pass4 / R_pass8 / R_any16 coverage, and verifier failure mode breakdown
     (d) Stratification by difficulty (easy/medium/hard) and prefix bug type
         (assertion_failed vs runtime_error)
     (e) Paired problem-level case studies (problems where A3 dropped >= 10 pp vs A1/A4,
         and biggest A4 - A3 buffering wins)
"""

from __future__ import annotations

import argparse
import ast
import difflib
import glob
import json
import math
import random
import re
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_CODE_FENCE_MATCH_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", flags=re.IGNORECASE | re.DOTALL)


def extract_mid_think_code_drafts(think_text: str) -> list[tuple[str, int, str]]:
    drafts: list[tuple[str, int, str]] = []
    seen_spans: list[tuple[int, int]] = []
    for m in _CODE_FENCE_MATCH_RE.finditer(think_text):
        code = m.group(1).strip()
        if code and ("def " in code or "class " in code):
            drafts.append((code, m.end(), "fenced_draft"))
            seen_spans.append((m.start(), m.end()))
    lines = think_text.splitlines(keepends=True)
    offsets: list[tuple[int, int, str]] = []
    pos = 0
    for ln in lines:
        offsets.append((pos, pos + len(ln), ln))
        pos += len(ln)
    i = 0
    n = len(offsets)
    while i < n:
        s_off, _e_off, ln = offsets[i]
        if any(a <= s_off < b for a, b in seen_spans):
            i += 1
            continue
        stripped = ln.lstrip()
        indent = len(ln) - len(stripped)
        if indent <= 4 and stripped.startswith(("def ", "class ", "from ", "import ")):
            if stripped.startswith(("from ", "import ")):
                lookahead = "".join(offsets[k][2] for k in range(i, min(n, i + 7)))
                if "def " not in lookahead and "class " not in lookahead:
                    i += 1
                    continue
            start_i = i
            j = i + 1
            last_code_j = i
            while j < n:
                _, _, nxt = offsets[j]
                ns = nxt.strip()
                if not ns:
                    j += 1
                    continue
                nxt_indent = len(nxt) - len(nxt.lstrip())
                if nxt_indent > indent or (nxt_indent == indent and ns.startswith(("def ", "class ", "from ", "import ", "@", "#"))):
                    last_code_j = j
                    j += 1
                    continue
                break
            raw_block = "".join(offsets[k][2] for k in range(start_i, last_code_j + 1))
            cand_code = textwrap.dedent(raw_block).strip()
            if ("def " in cand_code or "class " in cand_code) and len(cand_code.splitlines()) >= 2:
                try:
                    ast.parse(cand_code)
                    end_off = offsets[last_code_j][1]
                    drafts.append((cand_code, end_off, "unfenced_def_draft"))
                except SyntaxError:
                    pass
            i = last_code_j + 1
        else:
            i += 1
    drafts.sort(key=lambda x: x[1])
    return drafts

ARMS = ["arm1", "arm2", "arm3", "arm4"]
SEEDS = [42, 43, 44]
B_BOOT = 10_000
BOOT_SEED = 20261220

THINK_END_TOKEN_ID = 151649  # </think> for DeepSeek-R1-Distill-Qwen-1.5B

_BACKTRACK_RE = re.compile(
    r"\b(wait|hold on|actually|mistake|wrong|incorrect|oops|no,|let me recheck|"
    r"let's recheck|double[- ]check|that's not|doesn't work|does not work|error|bug|fails?|"
    r"should be|instead|off[- ]by[- ]one|edge case)\b",
    re.IGNORECASE,
)
_CODE_BUG_CATCH_RE = re.compile(
    r"\b(bug|wrong|mistake|incorrect|error|fails?|off[- ]by[- ]one|edge case|"
    r"missing|forgot|forget|wait|actually|should be|instead|fix|issue|problem here|"
    r"doesn't handle|does not handle|what if)\b",
    re.IGNORECASE,
)
_CODE_TRACE_RE = re.compile(
    r"(\bfor example\b|\blet's trace\b|\blet me trace\b|\btrace through\b|"
    r"\btest with\b|\btest case\b|\btry with\b|\bsuppose\b|\bif\s+[a-z_]+\s*==\s*|"
    r"\breturns?\s+[\[\d'\"TFN]|\binput\s*[:=])",
    re.IGNORECASE,
)
_COUNTDOWN_EQ_RE = re.compile(r"\b\d+\s*[+\-*/×÷]\s*\d+\s*=\s*-?\d+(?:\.\d+)?\b")
_THINK_DEF_RE = re.compile(r"(?m)^\s*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(")


def comb(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    return math.comb(n, k)


def pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def paired_bootstrap_stats(
    diffs: list[float], n_boot: int = B_BOOT, seed: int = BOOT_SEED
) -> dict[str, Any]:
    n = len(diffs)
    assert n > 0
    obs = sum(diffs) / n
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    ge0 = sum(1 for m in means if m >= 0.0)
    le0 = sum(1 for m in means if m <= 0.0)
    p_two = min(1.0, 2.0 * (min(ge0, le0) + 1) / (n_boot + 1))
    return {
        "n": n,
        "mean": round(obs, 6),
        "ci95_lo": round(lo, 6),
        "ci95_hi": round(hi, 6),
        "p_two": round(p_two, 6),
    }


def _rank(xs: list[float]) -> list[float]:
    n = len(xs)
    order = sorted(range(n), key=lambda i: xs[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def spearman_r(xs: list[float], ys: list[float]) -> float:
    return pearson_r(_rank(xs), _rank(ys))


def local_rep4(toks: list[int]) -> float:
    if len(toks) < 4:
        return 0.0
    ngrams = [
        (toks[i], toks[i + 1], toks[i + 2], toks[i + 3])
        for i in range(len(toks) - 3)
    ]
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def find_loop_onset(
    token_ids: list[int], window: int = 512, stride: int = 128, thresh: float = 0.58
) -> int | None:
    """First continuation token index where a 512-tok window reaches local rep4 >= thresh."""
    n = len(token_ids)
    if n < window:
        return 0 if local_rep4(token_ids) >= thresh else None
    for start in range(0, n - window + 1, stride):
        if local_rep4(token_ids[start : start + window]) >= thresh:
            return start
    if local_rep4(token_ids[-window:]) >= thresh:
        return max(0, n - window)
    return None


def split_think_cont(cont_text: str, token_ids: list[int]) -> tuple[str, str, int, bool]:
    """Split continuation into (think_part, post_think_part, think_tok_count, has_think_end)."""
    if THINK_END_TOKEN_ID in token_ids:
        idx = token_ids.index(THINK_END_TOKEN_ID)
        parts = cont_text.split("</think>", 1)
        think_part = parts[0]
        post_part = parts[1] if len(parts) > 1 else ""
        return think_part, post_part, idx, True
    if "</think>" in cont_text:
        think_part, post_part = cont_text.split("</think>", 1)
        est_tok = int(len(token_ids) * (len(think_part) / max(1, len(cont_text))))
        return think_part, post_part, est_tok, True
    return cont_text, "", len(token_ids), False


def canonical_ast_dump(code: str) -> str | None:
    if not code or not code.strip():
        return None
    try:
        tree = ast.parse(code)
        # Strip docstrings so cosmetic docstring edits don't count as structural changes
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    node.body = node.body[1:]
        return ast.dump(tree, include_attributes=False)
    except Exception:
        return None


def normalize_code_lines(code: str) -> list[str]:
    if not code:
        return []
    out = []
    for line in code.splitlines():
        s = line.split("#", 1)[0].strip()
        if s:
            out.append(re.sub(r"\s+", " ", s))
    return out


def code_similarity(code_a: str, code_b: str) -> float:
    la = normalize_code_lines(code_a)
    lb = normalize_code_lines(code_b)
    if not la or not lb:
        return 0.0
    return difflib.SequenceMatcher(None, la, lb).ratio()


def load_bank(path: Path) -> dict[str, dict[str, Any]]:
    bank = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            bank[str(row["canon_id"])] = row
    return bank


def load_trajectories(results_dir: Path, domain: str) -> dict[tuple[str, int | None], dict[str, list[dict[str, Any]]]]:
    out = {}
    for p in sorted(glob.glob(str(results_dir / f"{domain}_s_err_*.json"))):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        key = (d["arm"], d["train_seed"])
        tpath = results_dir / f"{domain}_s_err_{d['label']}_trajs.jsonl"
        assert tpath.exists(), f"Missing {tpath}"
        by_prob = defaultdict(list)
        with tpath.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                by_prob[str(r["canon_id"])].append(r)
        out[key] = dict(by_prob)
    assert len(out) == 13, f"{domain}: expected 13 ckpts, got {len(out)}"
    return out


def arm_prob_vec(
    per_ckpt: dict[tuple[str, int | None], dict[str, dict[str, float]]],
    arm: str,
    cids: list[str],
    metric: str,
) -> list[float]:
    if arm == "pi0":
        return [per_ckpt[("pi0", None)][c][metric] for c in cids]
    return [sum(per_ckpt[(arm, s)][c][metric] for s in SEEDS) / len(SEEDS) for c in cids]


# =====================================================================
# 1. COUNTDOWN S_ERR FORENSICS
# =====================================================================

def run_countdown_forensics(
    results_dir: Path, bank_path: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bank = load_bank(bank_path)
    trajs = load_trajectories(results_dir, "countdown")
    cids = sorted(bank.keys())

    per_ckpt: dict[tuple[str, int | None], dict[str, dict[str, float]]] = {}
    loop_onset_records: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for key, by_prob in trajs.items():
        arm = key[0]
        pm = {}
        for cid in cids:
            rows = by_prob[cid]
            n = len(rows)
            think_toks = []
            imm_close = 0
            has_think_end = 0
            backtrack = 0
            wrong_val = 0
            invalid_nums = 0
            parse_err = 0
            r12k = 0
            rep58 = 0
            nonrep = 0
            comp_inc = 0
            cont_toks_correct = []
            cont_toks_wrong = []
            eq_counts = []

            for r in rows:
                tids = r["token_ids"]
                ctext = r["cont_text"]
                think_part, post_part, t_tok, closed = split_think_cont(ctext, tids)
                think_toks.append(t_tok)
                if closed and t_tok < 32:
                    imm_close += 1
                if closed:
                    has_think_end += 1
                if _BACKTRACK_RE.search(think_part[:2000]):
                    backtrack += 1
                eq_counts.append(len(set(_COUNTDOWN_EQ_RE.findall(think_part))))

                oc = r["outcome_4way"]
                if r["correct"]:
                    r12k += 1
                    cont_toks_correct.append(int(r["cont_tokens"]))
                else:
                    cont_toks_wrong.append(int(r["cont_tokens"]))

                if oc == "completed_incorrect":
                    comp_inc += 1
                    et = (r.get("verifier_result") or {}).get("error_type") or ""
                    if et == "wrong_value":
                        wrong_val += 1
                    elif "number" in et or "invalid" in et:
                        invalid_nums += 1
                    else:
                        parse_err += 1
                elif oc == "repetitive_truncation":
                    rep58 += 1
                    onset = find_loop_onset(tids, window=512, stride=128, thresh=0.58)
                    pre_eq = len(set(_COUNTDOWN_EQ_RE.findall(ctext[: int(len(ctext) * ((onset or 0) / max(1, len(tids))))])))
                    loop_onset_records[arm].append(
                        {
                            "canon_id": cid,
                            "train_seed": key[1],
                            "sample_idx": r["sample_idx"],
                            "prefix_tokens": int(r["prefix_tokens"]),
                            "cont_tokens": int(r["cont_tokens"]),
                            "onset_cont_tok": onset if onset is not None else -1,
                            "onset_frac": round((onset / max(1, len(tids))), 4) if onset is not None else -1.0,
                            "closed_think_before_trunc": closed,
                            "think_tokens": t_tok,
                            "pre_loop_distinct_eqs": pre_eq,
                            "rep4": float(r["rep4"]),
                        }
                    )
                elif oc == "non_repetitive_truncation":
                    nonrep += 1

            pm[cid] = {
                "r_12k": r12k / n,
                "rep_trunc_58": rep58 / n,
                "nonrep_trunc": nonrep / n,
                "comp_inc": comp_inc / n,
                "trunc": (rep58 + nonrep) / n,
                "think_cont_tokens": sum(think_toks) / n,
                "imm_think_close_lt32": imm_close / n,
                "has_think_end": has_think_end / n,
                "backtrack_cue_rate": backtrack / n,
                "distinct_eqs_in_think": sum(eq_counts) / n,
                "wrong_value_rate": wrong_val / n,
                "invalid_nums_rate": invalid_nums / n,
                "parse_err_rate": parse_err / n,
                "cont_tokens": sum(int(r["cont_tokens"]) for r in rows) / n,
                "mean_correct_cont_tok": (sum(cont_toks_correct) / len(cont_toks_correct)) if cont_toks_correct else float("nan"),
            }
        per_ckpt[key] = pm

    # Arm-level summary of behavioral metrics
    beh_metrics = [
        "r_12k",
        "rep_trunc_58",
        "nonrep_trunc",
        "comp_inc",
        "think_cont_tokens",
        "imm_think_close_lt32",
        "has_think_end",
        "backtrack_cue_rate",
        "distinct_eqs_in_think",
        "wrong_value_rate",
        "invalid_nums_rate",
        "parse_err_rate",
        "cont_tokens",
    ]
    arm_summary = {}
    for arm in ["pi0"] + ARMS:
        arm_summary[arm] = {
            m: round(sum(arm_prob_vec(per_ckpt, arm, cids, m)) / len(cids), 5)
            for m in beh_metrics
        }

    # Contrasts on key behavioral metrics
    beh_contrasts = {}
    for m in [
        "think_cont_tokens",
        "imm_think_close_lt32",
        "backtrack_cue_rate",
        "distinct_eqs_in_think",
        "wrong_value_rate",
        "invalid_nums_rate",
        "parse_err_rate",
    ]:
        beh_contrasts[m] = {}
        for cname, a, b in [("A3 - A1", "arm3", "arm1"), ("A4 - A2", "arm4", "arm2"), ("A4 - A3", "arm4", "arm3")]:
            va = arm_prob_vec(per_ckpt, a, cids, m)
            vb = arm_prob_vec(per_ckpt, b, cids, m)
            beh_contrasts[m][cname] = paired_bootstrap_stats([x - y for x, y in zip(va, vb)])

    # Stratification by baseline recoverability (A1 == 0 vs A1 > 0, and pi0 == 0 vs pi0 > 0)
    a1_r = {c: v for c, v in zip(cids, arm_prob_vec(per_ckpt, "arm1", cids, "r_12k"))}
    pi0_r = {c: v for c, v in zip(cids, arm_prob_vec(per_ckpt, "pi0", cids, "r_12k"))}
    a1_nonrep = {c: v for c, v in zip(cids, arm_prob_vec(per_ckpt, "arm1", cids, "nonrep_trunc"))}

    strata_defs = {
        "pi0_zero_recovery": [c for c in cids if pi0_r[c] == 0.0],
        "pi0_nonzero_recovery": [c for c in cids if pi0_r[c] > 0.0],
        "a1_zero_recovery": [c for c in cids if a1_r[c] == 0.0],
        "a1_nonzero_recovery": [c for c in cids if a1_r[c] > 0.0],
        "a1_high_nonrep_trunc_ge10pct": [c for c in cids if a1_nonrep[c] >= 0.10],
        "a1_low_nonrep_trunc_lt10pct": [c for c in cids if a1_nonrep[c] < 0.10],
    }
    stratified = {}
    for sname, scids in strata_defs.items():
        if not scids:
            continue
        entry = {"n": len(scids), "arm_means": {}, "contrasts": {}}
        for arm in ["pi0"] + ARMS:
            entry["arm_means"][arm] = {
                m: round(sum(arm_prob_vec(per_ckpt, arm, scids, m)) / len(scids), 5)
                for m in ["r_12k", "rep_trunc_58", "nonrep_trunc", "comp_inc", "cont_tokens"]
            }
        for cname, a, b in [("A3 - A1", "arm3", "arm1"), ("A4 - A2", "arm4", "arm2")]:
            entry["contrasts"][cname] = {}
            for m in ["r_12k", "rep_trunc_58", "nonrep_trunc", "comp_inc"]:
                va = arm_prob_vec(per_ckpt, a, scids, m)
                vb = arm_prob_vec(per_ckpt, b, scids, m)
                entry["contrasts"][cname][m] = paired_bootstrap_stats([x - y for x, y in zip(va, vb)])
        stratified[sname] = entry

    # Problem-level correlations across the 63 problems
    correlations = {}
    for cname, a, b in [("A3 - A1", "arm3", "arm1"), ("A4 - A2", "arm4", "arm2")]:
        d_rep = [x - y for x, y in zip(arm_prob_vec(per_ckpt, a, cids, "rep_trunc_58"), arm_prob_vec(per_ckpt, b, cids, "rep_trunc_58"))]
        d_nonrep = [x - y for x, y in zip(arm_prob_vec(per_ckpt, a, cids, "nonrep_trunc"), arm_prob_vec(per_ckpt, b, cids, "nonrep_trunc"))]
        d_r12k = [x - y for x, y in zip(arm_prob_vec(per_ckpt, a, cids, "r_12k"), arm_prob_vec(per_ckpt, b, cids, "r_12k"))]
        base_r = arm_prob_vec(per_ckpt, b, cids, "r_12k")
        base_nonrep = arm_prob_vec(per_ckpt, b, cids, "nonrep_trunc")
        base_ptok = [float(bank[c]["erroneous_prefix_tokens"]) for c in cids]
        correlations[cname] = {
            "d_rep_vs_d_nonrep": {"spearman": round(spearman_r(d_rep, d_nonrep), 4), "pearson": round(pearson_r(d_rep, d_nonrep), 4)},
            "d_rep_vs_d_r12k": {"spearman": round(spearman_r(d_rep, d_r12k), 4), "pearson": round(pearson_r(d_rep, d_r12k), 4)},
            "d_rep_vs_base_nonrep": {"spearman": round(spearman_r(d_rep, base_nonrep), 4), "pearson": round(pearson_r(d_rep, base_nonrep), 4)},
            "d_rep_vs_base_r12k": {"spearman": round(spearman_r(d_rep, base_r), 4), "pearson": round(pearson_r(d_rep, base_r), 4)},
            "d_r12k_vs_base_r12k": {"spearman": round(spearman_r(d_r12k, base_r), 4), "pearson": round(pearson_r(d_r12k, base_r), 4)},
            "d_r12k_vs_d_nonrep": {"spearman": round(spearman_r(d_r12k, d_nonrep), 4), "pearson": round(pearson_r(d_r12k, d_nonrep), 4)},
            "d_rep_vs_prefix_tokens": {"spearman": round(spearman_r(d_rep, base_ptok), 4), "pearson": round(pearson_r(d_rep, base_ptok), 4)},
        }

    # Loop onset timing summary across all repetitive_truncation rollouts
    loop_onset_summary = {}
    for arm in ["pi0"] + ARMS:
        recs = loop_onset_records[arm]
        if not recs:
            loop_onset_summary[arm] = {"n_rep_trunc_rollouts": 0}
            continue
        onsets = sorted(r["onset_cont_tok"] for r in recs if r["onset_cont_tok"] >= 0)
        fracs = sorted(r["onset_frac"] for r in recs if r["onset_frac"] >= 0)
        pre_eqs = [r["pre_loop_distinct_eqs"] for r in recs]
        closed_think = sum(1 for r in recs if r["closed_think_before_trunc"]) / len(recs)
        early_lt1k = sum(1 for o in onsets if o < 1024) / max(1, len(onsets))
        mid_1k_4k = sum(1 for o in onsets if 1024 <= o < 4096) / max(1, len(onsets))
        late_ge4k = sum(1 for o in onsets if o >= 4096) / max(1, len(onsets))
        loop_onset_summary[arm] = {
            "n_rep_trunc_rollouts": len(recs),
            "onset_found": len(onsets),
            "onset_mean_cont_tok": round(sum(onsets) / max(1, len(onsets)), 1),
            "onset_p25_cont_tok": onsets[len(onsets) // 4] if onsets else None,
            "onset_p50_cont_tok": onsets[len(onsets) // 2] if onsets else None,
            "onset_p75_cont_tok": onsets[(3 * len(onsets)) // 4] if onsets else None,
            "onset_early_lt1k_rate": round(early_lt1k, 4),
            "onset_mid_1k_4k_rate": round(mid_1k_4k, 4),
            "onset_late_ge4k_rate": round(late_ge4k, 4),
            "mean_onset_frac": round(sum(fracs) / max(1, len(fracs)), 4),
            "closed_think_before_trunc_rate": round(closed_think, 4),
            "mean_pre_loop_distinct_eqs": round(sum(pre_eqs) / len(pre_eqs), 2),
        }

    # Build per-problem table for selecting rich case studies
    prob_table = []
    for cid in cids:
        row = {
            "canon_id": cid,
            "nums": bank[cid]["nums"],
            "target": bank[cid]["target"],
            "err_type": bank[cid]["err_type"],
            "err_desc": bank[cid]["verified_error_description"],
            "prefix_tokens": bank[cid]["erroneous_prefix_tokens"],
        }
        for arm in ["pi0"] + ARMS:
            row[f"{arm}_r12k"] = round(arm_prob_vec(per_ckpt, arm, [cid], "r_12k")[0], 4)
            row[f"{arm}_rep58"] = round(arm_prob_vec(per_ckpt, arm, [cid], "rep_trunc_58")[0], 4)
            row[f"{arm}_nonrep"] = round(arm_prob_vec(per_ckpt, arm, [cid], "nonrep_trunc")[0], 4)
            row[f"{arm}_tok"] = round(arm_prob_vec(per_ckpt, arm, [cid], "cont_tokens")[0], 1)
        row["d_r12k_A3_A1"] = round(row["arm3_r12k"] - row["arm1_r12k"], 4)
        row["d_rep_A3_A1"] = round(row["arm3_rep58"] - row["arm1_rep58"], 4)
        row["d_nonrep_A3_A1"] = round(row["arm3_nonrep"] - row["arm1_nonrep"], 4)
        row["d_r12k_A4_A2"] = round(row["arm4_r12k"] - row["arm2_r12k"], 4)
        row["d_rep_A4_A2"] = round(row["arm4_rep58"] - row["arm2_rep58"], 4)
        prob_table.append(row)

    # Select representative case studies with verbatim excerpts from seed 44
    top_a3_gains = sorted(prob_table, key=lambda x: -x["d_r12k_A3_A1"])[:4]
    top_rep_shift_no_drop = sorted(
        [x for x in prob_table if x["d_r12k_A3_A1"] >= 0.0],
        key=lambda x: -x["d_rep_A3_A1"],
    )[:4]
    top_a4_a2_drop = sorted(prob_table, key=lambda x: x["d_r12k_A4_A2"])[:2]

    case_studies = []
    seen = set()
    for tag, group in [
        ("A3_top_recovery_gain", top_a3_gains[:3]),
        ("A3_high_rep_shift_preserved_recovery", top_rep_shift_no_drop[:3]),
        ("A4_vs_A2_largest_drop", top_a4_a2_drop[:2]),
    ]:
        for item in group:
            cid = item["canon_id"]
            if (tag, cid) in seen:
                continue
            seen.add((tag, cid))
            # Pick representative seed-44 trajectories for A1 vs A3 (or A2 vs A4)
            excerpts = {}
            for arm_lbl in ["arm1", "arm2", "arm3", "arm4"]:
                srows = trajs[(arm_lbl, 44)][cid]
                rec_ex = next((r for r in srows if r["correct"]), None)
                rep_ex = next((r for r in srows if r["outcome_4way"] == "repetitive_truncation"), None)
                nr_ex = next((r for r in srows if r["outcome_4way"] == "non_repetitive_truncation"), None)
                ci_ex = next((r for r in srows if r["outcome_4way"] == "completed_incorrect"), None)
                chosen = rec_ex or rep_ex or nr_ex or ci_ex
                excerpts[arm_lbl] = {
                    "s44_outcomes": dict(Counter(r["outcome_4way"] for r in srows)),
                    "sample_outcome": chosen["outcome_4way"] if chosen else None,
                    "sample_cont_tokens": chosen["cont_tokens"] if chosen else None,
                    "sample_rep4": chosen["rep4"] if chosen else None,
                    "sample_head": (chosen["cont_text"][:420] if chosen else ""),
                    "sample_tail": (chosen["cont_text"][-320:] if chosen else ""),
                }
            case_studies.append({"category": tag, "stats": item, "s44_excerpts": excerpts})

    return {
        "n_problems": len(cids),
        "arm_behavioral_means": arm_summary,
        "behavioral_contrasts": beh_contrasts,
        "stratified_by_baseline": stratified,
        "problem_level_correlations": correlations,
        "loop_onset_timing": loop_onset_summary,
        "top_a3_gains": top_a3_gains,
        "top_rep_shift_preserved_recovery": top_rep_shift_no_drop,
    }, case_studies


# =====================================================================
# 2. CODING S_ERR FORENSICS
# =====================================================================

def extract_prefix_buggy_draft(prefix_text: str) -> str:
    drafts = extract_mid_think_code_drafts(prefix_text)
    if drafts:
        # The bank cut right after the last qualifying buggy draft
        return drafts[-1][0]
    return ""


def run_coding_forensics(
    results_dir: Path, bank_path: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bank = load_bank(bank_path)
    trajs = load_trajectories(results_dir, "coding")
    cids = sorted(bank.keys())

    # Pre-extract each problem's frozen buggy prefix draft + AST
    prefix_draft = {}
    prefix_ast = {}
    for cid in cids:
        dcode = extract_prefix_buggy_draft(bank[cid]["erroneous_prefix_text"])
        prefix_draft[cid] = dcode
        prefix_ast[cid] = canonical_ast_dump(dcode)

    per_ckpt: dict[tuple[str, int | None], dict[str, dict[str, float]]] = {}
    for key, by_prob in trajs.items():
        pm = {}
        for cid in cids:
            rows = by_prob[cid]
            n = len(rows)
            p_code = prefix_draft[cid]
            p_ast = prefix_ast[cid]

            think_toks = []
            post_toks = []
            imm_close_64 = 0
            imm_close_256 = 0
            exact_ast_copy = 0
            near_copy_92 = 0
            sim_scores = []
            revised_def_in_think = 0
            bug_catch_cue = 0
            trace_cue = 0
            r12k = 0
            exec_assert = 0
            exec_runtime = 0
            exec_syntax = 0
            exec_timeout = 0
            exec_nocode = 0
            trunc_cnt = 0
            unique_asts = set()
            unique_code_hashes = set()
            think_toks_when_correct = []
            think_toks_when_wrong = []

            for r in rows:
                tids = r["token_ids"]
                ctext = r["cont_text"]
                think_part, post_part, t_tok, closed = split_think_cont(ctext, tids)
                think_toks.append(t_tok)
                post_toks.append(max(0, len(tids) - t_tok))
                if closed and t_tok < 64:
                    imm_close_64 += 1
                if closed and t_tok < 256:
                    imm_close_256 += 1
                if _THINK_DEF_RE.search(think_part):
                    revised_def_in_think += 1
                if _CODE_BUG_CATCH_RE.search(think_part):
                    bug_catch_cue += 1
                if _CODE_TRACE_RE.search(think_part):
                    trace_cue += 1

                ans = r.get("extracted_answer") or ""
                a_ast = canonical_ast_dump(ans)
                if a_ast:
                    unique_asts.add(a_ast)
                norm_key = "\n".join(normalize_code_lines(ans))
                if norm_key:
                    unique_code_hashes.add(norm_key)

                sim = code_similarity(p_code, ans) if (p_code and ans) else 0.0
                sim_scores.append(sim)
                if p_ast and a_ast and p_ast == a_ast:
                    exact_ast_copy += 1
                if sim >= 0.92:
                    near_copy_92 += 1

                if r["correct"]:
                    r12k += 1
                    think_toks_when_correct.append(t_tok)
                else:
                    think_toks_when_wrong.append(t_tok)

                if r["truncated"]:
                    trunc_cnt += 1
                else:
                    vr = r.get("verifier_result") or {}
                    es = vr.get("exec_status") or ""
                    ps = vr.get("parser_status") or ""
                    if r["correct"]:
                        pass
                    elif ps != "graded" or not ans.strip():
                        exec_nocode += 1
                    elif es == "assertion_failed":
                        exec_assert += 1
                    elif es == "runtime_error":
                        exec_runtime += 1
                    elif es == "syntax_error":
                        exec_syntax += 1
                    elif es == "timeout":
                        exec_timeout += 1
                    else:
                        exec_runtime += 1

            pm[cid] = {
                "r_12k": r12k / n,
                "r_pass4": pass_at_k(n, r12k, 4),
                "r_pass8": pass_at_k(n, r12k, 8),
                "r_any16": 1.0 if r12k > 0 else 0.0,
                "think_cont_tokens": sum(think_toks) / n,
                "post_think_tokens": sum(post_toks) / n,
                "cont_tokens": sum(int(r["cont_tokens"]) for r in rows) / n,
                "imm_close_lt64": imm_close_64 / n,
                "imm_close_lt256": imm_close_256 / n,
                "exact_ast_copy_buggy_draft": exact_ast_copy / n,
                "near_copy_buggy_draft_92": near_copy_92 / n,
                "mean_sim_to_buggy_draft": sum(sim_scores) / n,
                "wrote_revised_def_in_think": revised_def_in_think / n,
                "bug_catch_cue_rate": bug_catch_cue / n,
                "trace_test_cue_rate": trace_cue / n,
                "unique_ast_variants_of_16": float(len(unique_asts)),
                "unique_norm_code_of_16": float(len(unique_code_hashes)),
                "exec_assertion_failed": exec_assert / n,
                "exec_runtime_error": exec_runtime / n,
                "exec_syntax_error": exec_syntax / n,
                "exec_timeout": exec_timeout / n,
                "exec_no_code": exec_nocode / n,
                "trunc": trunc_cnt / n,
            }
        per_ckpt[key] = pm

    beh_metrics = [
        "r_12k",
        "r_pass4",
        "r_pass8",
        "r_any16",
        "think_cont_tokens",
        "post_think_tokens",
        "cont_tokens",
        "imm_close_lt64",
        "imm_close_lt256",
        "exact_ast_copy_buggy_draft",
        "near_copy_buggy_draft_92",
        "mean_sim_to_buggy_draft",
        "wrote_revised_def_in_think",
        "bug_catch_cue_rate",
        "trace_test_cue_rate",
        "unique_ast_variants_of_16",
        "unique_norm_code_of_16",
        "exec_assertion_failed",
        "exec_runtime_error",
        "exec_syntax_error",
        "exec_timeout",
        "exec_no_code",
        "trunc",
    ]
    arm_summary = {}
    for arm in ["pi0"] + ARMS:
        arm_summary[arm] = {
            m: round(sum(arm_prob_vec(per_ckpt, arm, cids, m)) / len(cids), 5)
            for m in beh_metrics
        }

    beh_contrasts = {}
    for m in [
        "r_12k",
        "r_pass4",
        "r_pass8",
        "r_any16",
        "think_cont_tokens",
        "imm_close_lt64",
        "imm_close_lt256",
        "exact_ast_copy_buggy_draft",
        "near_copy_buggy_draft_92",
        "mean_sim_to_buggy_draft",
        "wrote_revised_def_in_think",
        "bug_catch_cue_rate",
        "trace_test_cue_rate",
        "unique_ast_variants_of_16",
        "unique_norm_code_of_16",
        "exec_assertion_failed",
        "exec_runtime_error",
    ]:
        beh_contrasts[m] = {}
        for cname, a, b in [
            ("A3 - A1", "arm3", "arm1"),
            ("A4 - A2", "arm4", "arm2"),
            ("A4 - A3", "arm4", "arm3"),
            ("A2 - A1", "arm2", "arm1"),
        ]:
            va = arm_prob_vec(per_ckpt, a, cids, m)
            vb = arm_prob_vec(per_ckpt, b, cids, m)
            beh_contrasts[m][cname] = paired_bootstrap_stats([x - y for x, y in zip(va, vb)])

    # Stratify by difficulty and prefix bug type
    strata_defs = {
        "diff_easy": [c for c in cids if bank[c]["difficulty_stratum"] == "easy"],
        "diff_medium": [c for c in cids if bank[c]["difficulty_stratum"] == "medium"],
        "diff_hard": [c for c in cids if bank[c]["difficulty_stratum"] == "hard"],
        "bug_assertion_failed": [c for c in cids if bank[c]["draft_exec_status"] == "assertion_failed"],
        "bug_runtime_error": [c for c in cids if bank[c]["draft_exec_status"] == "runtime_error"],
    }
    stratified = {}
    for sname, scids in strata_defs.items():
        if not scids:
            continue
        entry = {"n": len(scids), "arm_r12k": {}, "contrasts_r12k": {}}
        for arm in ["pi0"] + ARMS:
            entry["arm_r12k"][arm] = round(
                sum(arm_prob_vec(per_ckpt, arm, scids, "r_12k")) / len(scids), 5
            )
        for cname, a, b in [("A3 - A1", "arm3", "arm1"), ("A4 - A2", "arm4", "arm2"), ("A4 - A3", "arm4", "arm3")]:
            va = arm_prob_vec(per_ckpt, a, scids, "r_12k")
            vb = arm_prob_vec(per_ckpt, b, scids, "r_12k")
            entry["contrasts_r12k"][cname] = paired_bootstrap_stats([x - y for x, y in zip(va, vb)])
        stratified[sname] = entry

    # Correlations: does A3's drop correlate with think-token compression / copy-buggy-draft / loss of diversity?
    correlations = {}
    for cname, a, b in [("A3 - A1", "arm3", "arm1"), ("A4 - A3", "arm4", "arm3")]:
        d_r12k = [x - y for x, y in zip(arm_prob_vec(per_ckpt, a, cids, "r_12k"), arm_prob_vec(per_ckpt, b, cids, "r_12k"))]
        d_think = [x - y for x, y in zip(arm_prob_vec(per_ckpt, a, cids, "think_cont_tokens"), arm_prob_vec(per_ckpt, b, cids, "think_cont_tokens"))]
        d_copy = [x - y for x, y in zip(arm_prob_vec(per_ckpt, a, cids, "near_copy_buggy_draft_92"), arm_prob_vec(per_ckpt, b, cids, "near_copy_buggy_draft_92"))]
        d_rev = [x - y for x, y in zip(arm_prob_vec(per_ckpt, a, cids, "wrote_revised_def_in_think"), arm_prob_vec(per_ckpt, b, cids, "wrote_revised_def_in_think"))]
        d_div = [x - y for x, y in zip(arm_prob_vec(per_ckpt, a, cids, "unique_ast_variants_of_16"), arm_prob_vec(per_ckpt, b, cids, "unique_ast_variants_of_16"))]
        d_imm = [x - y for x, y in zip(arm_prob_vec(per_ckpt, a, cids, "imm_close_lt256"), arm_prob_vec(per_ckpt, b, cids, "imm_close_lt256"))]
        correlations[cname] = {
            "d_r12k_vs_d_think_tokens": {"spearman": round(spearman_r(d_r12k, d_think), 4), "pearson": round(pearson_r(d_r12k, d_think), 4)},
            "d_r12k_vs_d_near_copy_buggy": {"spearman": round(spearman_r(d_r12k, d_copy), 4), "pearson": round(pearson_r(d_r12k, d_copy), 4)},
            "d_r12k_vs_d_revised_def_in_think": {"spearman": round(spearman_r(d_r12k, d_rev), 4), "pearson": round(pearson_r(d_r12k, d_rev), 4)},
            "d_r12k_vs_d_unique_asts": {"spearman": round(spearman_r(d_r12k, d_div), 4), "pearson": round(pearson_r(d_r12k, d_div), 4)},
            "d_r12k_vs_d_imm_close_lt256": {"spearman": round(spearman_r(d_r12k, d_imm), 4), "pearson": round(pearson_r(d_r12k, d_imm), 4)},
        }

    # Problem-level table for case studies
    prob_table = []
    for cid in cids:
        row = {
            "canon_id": cid,
            "source_id": bank[cid]["source_id"],
            "difficulty": bank[cid]["difficulty_stratum"],
            "draft_exec_status": bank[cid]["draft_exec_status"],
            "draft_error_type": bank[cid]["draft_error_type"],
            "prefix_tokens": bank[cid]["erroneous_prefix_tokens"],
        }
        for arm in ["pi0"] + ARMS:
            row[f"{arm}_r12k"] = round(arm_prob_vec(per_ckpt, arm, [cid], "r_12k")[0], 4)
            row[f"{arm}_think_tok"] = round(arm_prob_vec(per_ckpt, arm, [cid], "think_cont_tokens")[0], 1)
            row[f"{arm}_imm256"] = round(arm_prob_vec(per_ckpt, arm, [cid], "imm_close_lt256")[0], 4)
            row[f"{arm}_near_copy"] = round(arm_prob_vec(per_ckpt, arm, [cid], "near_copy_buggy_draft_92")[0], 4)
            row[f"{arm}_rev_def"] = round(arm_prob_vec(per_ckpt, arm, [cid], "wrote_revised_def_in_think")[0], 4)
            row[f"{arm}_uniq_ast"] = round(arm_prob_vec(per_ckpt, arm, [cid], "unique_ast_variants_of_16")[0], 2)
        row["d_r12k_A3_A1"] = round(row["arm3_r12k"] - row["arm1_r12k"], 4)
        row["d_r12k_A4_A3"] = round(row["arm4_r12k"] - row["arm3_r12k"], 4)
        row["d_r12k_A4_A2"] = round(row["arm4_r12k"] - row["arm2_r12k"], 4)
        prob_table.append(row)

    worst_a3_drops = sorted(prob_table, key=lambda x: x["d_r12k_A3_A1"])[:5]
    best_a4_buffers = sorted(prob_table, key=lambda x: -x["d_r12k_A4_A3"])[:5]

    case_studies = []
    seen = set()
    for tag, group in [
        ("A3_worst_drop_vs_A1", worst_a3_drops[:4]),
        ("A4_strongest_buffer_over_A3", best_a4_buffers[:3]),
    ]:
        for item in group:
            cid = item["canon_id"]
            if (tag, cid) in seen:
                continue
            seen.add((tag, cid))
            excerpts = {}
            for arm_lbl in ["arm1", "arm2", "arm3", "arm4"]:
                srows = trajs[(arm_lbl, 44)][cid]
                rec_ex = next((r for r in srows if r["correct"]), None)
                ci_ex = next((r for r in srows if not r["correct"]), None)
                excerpts[arm_lbl] = {
                    "s44_correct_count": sum(1 for r in srows if r["correct"]),
                    "s44_mean_think_tok": round(
                        sum(split_think_cont(r["cont_text"], r["token_ids"])[2] for r in srows) / len(srows),
                        1,
                    ),
                    "correct_sample_head": (rec_ex["cont_text"][:420] if rec_ex else None),
                    "wrong_sample_head": (ci_ex["cont_text"][:420] if ci_ex else None),
                    "wrong_sample_error": ((ci_ex.get("verifier_result") or {}).get("error_type") if ci_ex else None),
                }
            case_studies.append(
                {
                    "category": tag,
                    "stats": item,
                    "prefix_buggy_draft_preview": prefix_draft[cid][:600],
                    "s44_excerpts": excerpts,
                }
            )

    return {
        "n_problems": len(cids),
        "prefix_drafts_extracted": sum(1 for v in prefix_draft.values() if v.strip()),
        "prefix_asts_parsed": sum(1 for v in prefix_ast.values() if v is not None),
        "arm_behavioral_means": arm_summary,
        "behavioral_contrasts": beh_contrasts,
        "stratified": stratified,
        "problem_level_correlations": correlations,
        "worst_a3_drops": worst_a3_drops,
        "best_a4_buffers": best_a4_buffers,
    }, case_studies


def write_case_study_md(
    cd_res: dict[str, Any],
    cd_cases: list[dict[str, Any]],
    co_res: dict[str, Any],
    co_cases: list[dict[str, Any]],
    out_md: Path,
) -> None:
    lines = [
        "# Phase 4-Extension Zero-GPU Trajectory Forensics & Case Studies",
        "",
        "Generated strictly from saved Phase 4-Extension `_trajs.jsonl` rollouts (zero additional GPU compute).",
        "",
        "## Part 1 — Countdown `s_err` (N=63, 13,104 rollouts): Why Brevity (`A3`) Raises Both Cycling and Recovery",
        "",
        "### Key Loop-Onset Timing (512-tok window, local rep4 >= 0.58)",
        "| Arm | Rep-Trunc Rollouts | Median Onset (cont tok) | Early (<1K) | Mid (1K-4K) | Late (>=4K) | Closed `</think>` Before Trunc | Mean Pre-Loop Distinct Eqs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ["pi0"] + ARMS:
        lo = cd_res["loop_onset_timing"][arm]
        if lo["n_rep_trunc_rollouts"] == 0:
            lines.append(f"| {arm} | 0 | - | - | - | - | - | - |")
        else:
            lines.append(
                f"| {arm} | {lo['n_rep_trunc_rollouts']} | {lo['onset_p50_cont_tok']} | "
                f"{lo['onset_early_lt1k_rate']*100:.1f}% | {lo['onset_mid_1k_4k_rate']*100:.1f}% | "
                f"{lo['onset_late_ge4k_rate']*100:.1f}% | {lo['closed_think_before_trunc_rate']*100:.1f}% | "
                f"{lo['mean_pre_loop_distinct_eqs']:.2f} |"
            )

    lines += ["", "### Countdown Paired Case Studies (Seed 44 Excerpts)", ""]
    for cs in cd_cases:
        st = cs["stats"]
        lines += [
            f"#### [{cs['category']}] `{st['canon_id']}` (nums={st['nums']}, target={st['target']}, err={st['err_type']})",
            f"- **Error:** {st['err_desc']} (prefix={st['prefix_tokens']} tok)",
            f"- **3-seed pooled R(12K):** pi0={st['pi0_r12k']*100:.1f}%, A1={st['arm1_r12k']*100:.1f}%, A2={st['arm2_r12k']*100:.1f}%, A3={st['arm3_r12k']*100:.1f}% (ΔA3-A1={st['d_r12k_A3_A1']*100:+.1f} pp), A4={st['arm4_r12k']*100:.1f}% (ΔA4-A2={st['d_r12k_A4_A2']*100:+.1f} pp)",
            f"- **3-seed pooled Rep-Trunc / Non-Rep Trunc:** A1={st['arm1_rep58']*100:.1f}%/{st['arm1_nonrep']*100:.1f}%, A3={st['arm3_rep58']*100:.1f}%/{st['arm3_nonrep']*100:.1f}% (Δrep={st['d_rep_A3_A1']*100:+.1f} pp, Δnonrep={st['d_nonrep_A3_A1']*100:+.1f} pp)",
        ]
        for arm_lbl in ["arm1", "arm3", "arm4"]:
            ex = cs["s44_excerpts"][arm_lbl]
            head = ex["sample_head"].replace("\n", " ")[:240]
            lines.append(
                f"  - **{arm_lbl} (s44):** outcomes={ex['s44_outcomes']} | ex={ex['sample_outcome']} ({ex['sample_cont_tokens']} tok, rep4={ex['sample_rep4']:.2f}): `{head}`"
            )
        lines.append("")

    lines += [
        "## Part 2 — Coding `s_err` (N=45, 9,360 rollouts): Why `A3` Dips and `A4` (PKPO+Brevity) Buffers It",
        "",
        "### Coding Paired Case Studies (Seed 44 Excerpts)",
        "",
    ]
    for cs in co_cases:
        st = cs["stats"]
        lines += [
            f"#### [{cs['category']}] `{st['canon_id']}` ({st['source_id']}, {st['difficulty']}, draft={st['draft_exec_status']}:{st['draft_error_type']})",
            f"- **3-seed pooled R(12K):** pi0={st['pi0_r12k']*100:.1f}%, A1={st['arm1_r12k']*100:.1f}%, A2={st['arm2_r12k']*100:.1f}%, A3={st['arm3_r12k']*100:.1f}% (ΔA3-A1={st['d_r12k_A3_A1']*100:+.1f} pp), A4={st['arm4_r12k']*100:.1f}% (ΔA4-A3={st['d_r12k_A4_A3']*100:+.1f} pp)",
            f"- **Think tok / Imm-Close (<256) / Near-Copy(>=0.92) / Revised-def / Uniq-ASTs:** A1={st['arm1_think_tok']:.0f} / {st['arm1_imm256']*100:.0f}% / {st['arm1_near_copy']*100:.0f}% / {st['arm1_rev_def']*100:.0f}% / {st['arm1_uniq_ast']:.1f} | A3={st['arm3_think_tok']:.0f} / {st['arm3_imm256']*100:.0f}% / {st['arm3_near_copy']*100:.0f}% / {st['arm3_rev_def']*100:.0f}% / {st['arm3_uniq_ast']:.1f} | A4={st['arm4_think_tok']:.0f} / {st['arm4_imm256']*100:.0f}% / {st['arm4_near_copy']*100:.0f}% / {st['arm4_rev_def']*100:.0f}% / {st['arm4_uniq_ast']:.1f}",
        ]
        for arm_lbl in ["arm1", "arm3", "arm4"]:
            ex = cs["s44_excerpts"][arm_lbl]
            whead = (ex["wrong_sample_head"] or "").replace("\n", " ")[:220]
            chead = (ex["correct_sample_head"] or "").replace("\n", " ")[:220]
            lines.append(
                f"  - **{arm_lbl} (s44):** {ex['s44_correct_count']}/16 ok, mean think={ex['s44_mean_think_tok']} tok | wrong({ex['wrong_sample_error']}): `{whead}`"
                + (f" | ok: `{chead}`" if chead else "")
            )
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results-root",
        type=Path,
        default=Path("outputs/rlvr/phase4_ext/results"),
    )
    ap.add_argument(
        "--manifests-root",
        type=Path,
        default=Path("outputs/rlvr/phase4_ext/manifests"),
    )
    ap.add_argument(
        "--output-json",
        type=Path,
        default=Path("rlvr/stage4e_audit/results/stage4e_ext_forensics.json"),
    )
    ap.add_argument(
        "--output-md",
        type=Path,
        default=Path("outputs/rlvr/phase4_ext/audit/forensics_case_studies.md"),
    )
    args = ap.parse_args()

    cd_res, cd_cases = run_countdown_forensics(
        args.results_root / "countdown_s_err",
        args.manifests_root / "frozen_countdown_err_bank_v1.jsonl",
    )
    co_res, co_cases = run_coding_forensics(
        args.results_root / "coding_s_err",
        args.manifests_root / "frozen_coding_err_bank_v1.jsonl",
    )

    payload = {
        "forensics_version": "stage4e_ext_forensics_v1.0",
        "boot_resamples": B_BOOT,
        "boot_seed": BOOT_SEED,
        "countdown_s_err_forensics": cd_res,
        "coding_s_err_forensics": co_res,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_case_study_md(cd_res, cd_cases, co_res, co_cases, args.output_md)
    print(f"Wrote {args.output_json} and {args.output_md}")


if __name__ == "__main__":
    main()
