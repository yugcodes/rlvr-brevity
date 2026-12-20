#!/usr/bin/env python3
"""
Phase 4-Extension Confirmatory Statistical Audit (Stage 4X.C):
  - Block 1: Countdown 4_nums s_err Recovery (verified active-error prefixes, K=16, 13 checkpoints)
  - Block 3: Coding (KodCode) s_err Recovery (verified active-error prefixes, K=16, 13 checkpoints)
  - Block 2: HumanEval+ (164 problems, G=8, 13 checkpoints) + Item 5 Matched-Total-Token Replay

Preserves Math (N=63) as the untouched original Phase 4 confirmatory analysis, and applies
pre-specified 4-tier non-inferiority verdicts (-3pp strict / -5pp primary), paired problem-level
cluster bootstrap (B=10,000, seed 20261220), within-domain AND joint 2-domain extension Holm-Bonferroni
correction, per-seed breakdowns (s42/43/44), problem-level turnover analysis (Correction C),
and sequential equal-token replay (M=200 perms/problem) on HumanEval+.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

SEEDS = [42, 43, 44]
ARMS = ["arm1", "arm2", "arm3", "arm4"]
CONT_BUDGETS = [2048, 4096, 6144, 8192, 12288]
HE_REPLAY_BUDGETS = [4096, 8192, 12288, 16384, 24576, 32768, 49152]
B_BOOT = 10000
BOOT_SEED = 20261220
N_PERM = 200


def comb(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    return math.comb(n, k)


def pass_at_k(n: int, c: int, k: int) -> float:
    if k <= 0:
        return 0.0
    if k >= n:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def paired_bootstrap_stats(diffs: list[float], n_boot: int = B_BOOT, seed: int = BOOT_SEED) -> dict[str, Any]:
    n = len(diffs)
    mean_d = sum(diffs) / n
    rng = random.Random(seed)
    boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[int(0.975 * n_boot)]
    rng_p = random.Random(seed + 1)
    abs_obs = abs(mean_d)
    ge = 0
    for _ in range(n_boot):
        s = sum(x if rng_p.getrandbits(1) else -x for x in diffs)
        if abs(s / n) >= abs_obs - 1e-12:
            ge += 1
    p_two = (ge + 1) / (n_boot + 1)
    p_ni_5 = sum(1 for b in boots if b <= -0.05) / n_boot
    p_ni_3 = sum(1 for b in boots if b <= -0.03) / n_boot
    return {
        "n": n,
        "mean": mean_d,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "p_two": p_two,
        "p_ni_5pp": p_ni_5,
        "p_ni_3pp": p_ni_3,
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def verdict_4tier(ci_lo: float, ci_hi: float) -> str:
    if ci_lo > -0.03:
        return "STRONG_PRESERVATION (CI > -3pp)"
    if ci_lo > -0.05:
        return "PRESERVED_PRIMARY_MARGIN (CI > -5pp, crosses -3pp)"
    if ci_hi < -0.05:
        return "MEANINGFUL_DEGRADATION (CI < -5pp)"
    return "INCONCLUSIVE (CI crosses -5pp)"


def load_domain_s_err(results_dir: Path, domain: str) -> tuple[dict, dict, dict]:
    summaries = {}
    for p in sorted(glob.glob(str(results_dir / f"{domain}_s_err_*.json"))):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        summaries[(d["arm"], d["train_seed"])] = d
    assert len(summaries) == 13, f"{domain}: expected 13 summaries, got {len(summaries)}"

    per_ckpt = {}
    err_type_of = {}
    for (arm, seed), d in summaries.items():
        label = d["label"]
        tpath = results_dir / f"{domain}_s_err_{label}_trajs.jsonl"
        assert tpath.exists(), f"Missing {tpath}"
        by_prob = defaultdict(list)
        with tpath.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                cid = str(r["canon_id"])
                by_prob[cid].append(r)
                err_type_of[cid] = str(r.get("err_type", "verified_error"))
        prob_m = {}
        for cid, rows in by_prob.items():
            n = len(rows)
            m = {
                "r_12k": sum(1 for r in rows if r["correct"]) / n,
                "cont_tokens": sum(int(r["cont_tokens"]) for r in rows) / n,
                "total_tokens": sum(int(r["total_tokens"]) for r in rows) / n,
                "trunc": sum(1 for r in rows if r["truncated"]) / n,
                "rep_trunc_58": sum(1 for r in rows if r["truncated"] and float(r["rep4"]) >= 0.58) / n,
                "rep_trunc_65": sum(1 for r in rows if r["truncated"] and float(r["rep4"]) >= 0.65) / n,
                "nonrep_trunc": sum(1 for r in rows if r["outcome_4way"] == "non_repetitive_truncation") / n,
                "comp_wrong": sum(1 for r in rows if r["outcome_4way"] == "completed_incorrect") / n,
                "rep4_mean": sum(float(r["rep4"]) for r in rows) / n,
            }
            for B in CONT_BUDGETS:
                m[f"r_cont_{B}"] = sum(1 for r in rows if r["correct"] and (not r["truncated"]) and int(r["cont_tokens"]) <= B) / n
                m[f"r_tot_{B}"] = sum(1 for r in rows if r["correct"] and (not r["truncated"]) and int(r["total_tokens"]) <= B) / n
            m["late_cont_12k_minus_6k"] = m["r_cont_12288"] - m["r_cont_6144"]
            m["late_tot_12k_minus_6k"] = m["r_tot_12288"] - m["r_tot_6144"]
            prob_m[cid] = m
        per_ckpt[(arm, seed)] = prob_m
    return summaries, per_ckpt, err_type_of


def arm_vec(per_ckpt: dict, arm: str, cids: list[str], metric: str) -> list[float]:
    if arm == "pi0":
        return [per_ckpt[("pi0", None)][c][metric] for c in cids]
    return [sum(per_ckpt[(arm, s)][c][metric] for s in SEEDS) / len(SEEDS) for c in cids]


def seed_vec(per_ckpt: dict, arm: str, seed: int, cids: list[str], metric: str) -> list[float]:
    return [per_ckpt[(arm, seed)][c][metric] for c in cids]


def analyze_domain_recovery(per_ckpt: dict, err_type_of: dict, domain: str) -> dict[str, Any]:
    cids = sorted(err_type_of.keys())
    arm_means = {}
    for arm in ["pi0"] + ARMS:
        arm_means[arm] = {
            m: round(sum(arm_vec(per_ckpt, arm, cids, m)) / len(cids), 5)
            for m in (
                "r_12k",
                "r_cont_2048",
                "r_cont_4096",
                "r_cont_6144",
                "r_cont_8192",
                "r_tot_4096",
                "r_tot_6144",
                "late_cont_12k_minus_6k",
                "late_tot_12k_minus_6k",
                "cont_tokens",
                "trunc",
                "comp_wrong",
                "rep_trunc_58",
                "rep_trunc_65",
                "nonrep_trunc",
            )
        }

    contrast_defs = [
        ("A1 - pi0", lambda m: [a - b for a, b in zip(arm_vec(per_ckpt, "arm1", cids, m), arm_vec(per_ckpt, "pi0", cids, m))]),
        ("A2 - pi0", lambda m: [a - b for a, b in zip(arm_vec(per_ckpt, "arm2", cids, m), arm_vec(per_ckpt, "pi0", cids, m))]),
        ("A3 - pi0", lambda m: [a - b for a, b in zip(arm_vec(per_ckpt, "arm3", cids, m), arm_vec(per_ckpt, "pi0", cids, m))]),
        ("A4 - pi0", lambda m: [a - b for a, b in zip(arm_vec(per_ckpt, "arm4", cids, m), arm_vec(per_ckpt, "pi0", cids, m))]),
        ("A3 - A1", lambda m: [a - b for a, b in zip(arm_vec(per_ckpt, "arm3", cids, m), arm_vec(per_ckpt, "arm1", cids, m))]),
        ("A4 - A2", lambda m: [a - b for a, b in zip(arm_vec(per_ckpt, "arm4", cids, m), arm_vec(per_ckpt, "arm2", cids, m))]),
        ("A2 - A1", lambda m: [a - b for a, b in zip(arm_vec(per_ckpt, "arm2", cids, m), arm_vec(per_ckpt, "arm1", cids, m))]),
        ("A4 - A3", lambda m: [a - b for a, b in zip(arm_vec(per_ckpt, "arm4", cids, m), arm_vec(per_ckpt, "arm3", cids, m))]),
        (
            "Interaction (A4-A2)-(A3-A1)",
            lambda m: [
                (a4 - a2) - (a3 - a1)
                for a4, a2, a3, a1 in zip(
                    arm_vec(per_ckpt, "arm4", cids, m),
                    arm_vec(per_ckpt, "arm2", cids, m),
                    arm_vec(per_ckpt, "arm3", cids, m),
                    arm_vec(per_ckpt, "arm1", cids, m),
                )
            ],
        ),
    ]

    metrics_out = {}
    for metric in ("r_12k", "r_cont_2048", "r_cont_4096", "r_cont_6144", "r_cont_8192", "late_cont_12k_minus_6k", "cont_tokens", "trunc", "rep_trunc_58", "rep_trunc_65", "comp_wrong", "nonrep_trunc"):
        raw = {}
        pvals = []
        names = []
        for cname, fn in contrast_defs:
            st = paired_bootstrap_stats(fn(metric), seed=BOOT_SEED + hash((domain, metric, cname)) % 10000)
            if metric == "r_12k":
                st["verdict_4tier"] = verdict_4tier(st["ci95_lo"], st["ci95_hi"])
            raw[cname] = st
            names.append(cname)
            pvals.append(st["p_two"])
        adj = holm_adjust(pvals)
        for cname, ph in zip(names, adj):
            raw[cname]["p_holm_within_domain"] = ph
        metrics_out[metric] = raw

    # Per-seed contrasts for key metrics
    per_seed = {}
    for pair_name, a_hi, a_lo in (("A3 - A1", "arm3", "arm1"), ("A4 - A2", "arm4", "arm2"), ("A4 - A3", "arm4", "arm3"), ("A2 - A1", "arm2", "arm1")):
        per_seed[pair_name] = {}
        for s in SEEDS:
            per_seed[pair_name][f"s{s}"] = {
                m: round(
                    sum(x - y for x, y in zip(seed_vec(per_ckpt, a_hi, s, cids, m), seed_vec(per_ckpt, a_lo, s, cids, m))) / len(cids),
                    5,
                )
                for m in ("r_12k", "r_cont_2048", "cont_tokens", "trunc", "rep_trunc_58")
            }

    # Problem-level paired turnover audit (Correction C)
    turnover = {}
    for pair_name, a_hi, a_lo in (("A3 vs A1", "arm3", "arm1"), ("A4 vs A2", "arm4", "arm2")):
        v_hi = arm_vec(per_ckpt, a_hi, cids, "r_12k")
        v_lo = arm_vec(per_ckpt, a_lo, cids, "r_12k")
        r_hi = arm_vec(per_ckpt, a_hi, cids, "rep_trunc_58")
        r_lo = arm_vec(per_ckpt, a_lo, cids, "rep_trunc_58")
        diffs_r = [h - l for h, l in zip(v_hi, v_lo)]
        diffs_rep = [h - l for h, l in zip(r_hi, r_lo)]
        turnover[pair_name] = {
            "n_problems": len(cids),
            "improved_ge_10pp": sum(1 for d in diffs_r if d >= 0.10),
            "degraded_le_neg10pp": sum(1 for d in diffs_r if d <= -0.10),
            "within_plus_minus_10pp": sum(1 for d in diffs_r if -0.10 < d < 0.10),
            "improved_ge_5pp": sum(1 for d in diffs_r if d >= 0.05),
            "degraded_le_neg5pp": sum(1 for d in diffs_r if d <= -0.05),
            "max_problem_gain": round(max(diffs_r), 4),
            "max_problem_drop": round(min(diffs_r), 4),
            "degraded_and_rep_increased_ge_10pp": sum(1 for dr, drep in zip(diffs_r, diffs_rep) if dr <= -0.05 and drep >= 0.10),
            "rep_increased_ge_10pp_despite_non_degraded_recovery": sum(1 for dr, drep in zip(diffs_r, diffs_rep) if dr > -0.05 and drep >= 0.10),
        }

    # Breakdown by err_type
    by_type = {}
    types_map = defaultdict(list)
    for c, t in err_type_of.items():
        types_map[t].append(c)
    for t, sub_cids in sorted(types_map.items()):
        by_type[t] = {
            "n": len(sub_cids),
            "arm_r12k": {a: round(sum(arm_vec(per_ckpt, a, sub_cids, "r_12k")) / len(sub_cids), 4) for a in ["pi0"] + ARMS},
            "A3 - A1": paired_bootstrap_stats(
                [a - b for a, b in zip(arm_vec(per_ckpt, "arm3", sub_cids, "r_12k"), arm_vec(per_ckpt, "arm1", sub_cids, "r_12k"))],
                seed=BOOT_SEED + 333,
            ),
            "A4 - A2": paired_bootstrap_stats(
                [a - b for a, b in zip(arm_vec(per_ckpt, "arm4", sub_cids, "r_12k"), arm_vec(per_ckpt, "arm2", sub_cids, "r_12k"))],
                seed=BOOT_SEED + 444,
            ),
        }

    return {
        "domain": domain,
        "n_problems": len(cids),
        "arm_means": arm_means,
        "contrasts": metrics_out,
        "per_seed": per_seed,
        "problem_level_turnover": turnover,
        "by_err_type": by_type,
    }


def seq_token_replay_prob(rows: list[tuple[bool, int]], budgets: list[int], rng: random.Random) -> dict[int, float]:
    idxs = list(range(len(rows)))
    max_b = max(budgets)
    solved = {b: 0 for b in budgets}
    for _ in range(N_PERM):
        rng.shuffle(idxs)
        used = 0
        min_b = None
        for j in idxs:
            corr, tok = rows[j]
            used += tok
            if corr:
                min_b = used
                break
            if used > max_b:
                break
        if min_b is not None:
            for b in budgets:
                if min_b <= b:
                    solved[b] += 1
    return {b: solved[b] / N_PERM for b in budgets}


def analyze_humaneval_plus(results_dir: Path) -> dict[str, Any]:
    summaries = {}
    for p in sorted(glob.glob(str(results_dir / "humaneval_plus_*.json"))):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        summaries[(d["arm"], d["train_seed"])] = d
    assert len(summaries) == 13, f"HumanEval+: expected 13 summaries, got {len(summaries)}"

    per_ckpt = {}
    raw_rollouts = {}
    cids_ref = None
    for (arm, seed), d in summaries.items():
        label = d["label"]
        tpath = results_dir / f"humaneval_plus_{label}_trajs.jsonl"
        by_prob = defaultdict(list)
        with tpath.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                by_prob[str(r["canon_id"])].append(r)
        if cids_ref is None:
            cids_ref = sorted(by_prob.keys())
        pm = {}
        rr = {}
        for cid in cids_ref:
            rows = by_prob[cid]
            n = len(rows)
            c = sum(1 for r in rows if r["correct"])
            pm[cid] = {
                "p1": c / n,
                "p2": pass_at_k(n, c, 2),
                "p4": pass_at_k(n, c, 4),
                "p8": pass_at_k(n, c, 8),
                "tokens": sum(int(r["response_tokens"]) for r in rows) / n,
                "trunc": sum(1 for r in rows if r["truncated"]) / n,
                "rep_trunc_58": sum(1 for r in rows if r["truncated"] and float(r["rep4"]) >= 0.58) / n,
                "b2k": sum(1 for r in rows if r["correct"] and (not r["truncated"]) and int(r["response_tokens"]) <= 2048) / n,
                "b4k": sum(1 for r in rows if r["correct"] and (not r["truncated"]) and int(r["response_tokens"]) <= 4096) / n,
            }
            rr[cid] = [(bool(r["correct"]), int(r["response_tokens"])) for r in rows]
        per_ckpt[(arm, seed)] = pm
        raw_rollouts[(arm, seed)] = rr

    assert cids_ref is not None
    arm_table = {}
    for arm in ["pi0"] + ARMS:
        keys = [("pi0", None)] if arm == "pi0" else [(arm, s) for s in SEEDS]
        tot_corr = sum(sum(1 for cid in cids_ref for corr, _ in raw_rollouts[k][cid] if corr) for k in keys)
        tot_tok = sum(sum(tok for cid in cids_ref for _, tok in raw_rollouts[k][cid]) for k in keys)
        arm_table[arm] = {
            **{m: round(sum(arm_vec(per_ckpt, arm, cids_ref, m)) / len(cids_ref), 5) for m in ("p1", "p2", "p4", "p8", "b2k", "b4k", "tokens", "trunc", "rep_trunc_58")},
            "c_per_1m": round(1e6 * tot_corr / max(tot_tok, 1), 2),
        }

    # Contrasts on p1, p4, p8, b2k, b4k, tokens
    he_contrasts = {}
    for m in ("p1", "p4", "p8", "b2k", "b4k", "tokens", "trunc"):
        he_contrasts[m] = {}
        for cname, fn in (
            ("A1 - pi0", lambda: [a - b for a, b in zip(arm_vec(per_ckpt, "arm1", cids_ref, m), arm_vec(per_ckpt, "pi0", cids_ref, m))]),
            ("A2 - pi0", lambda: [a - b for a, b in zip(arm_vec(per_ckpt, "arm2", cids_ref, m), arm_vec(per_ckpt, "pi0", cids_ref, m))]),
            ("A3 - pi0", lambda: [a - b for a, b in zip(arm_vec(per_ckpt, "arm3", cids_ref, m), arm_vec(per_ckpt, "pi0", cids_ref, m))]),
            ("A4 - pi0", lambda: [a - b for a, b in zip(arm_vec(per_ckpt, "arm4", cids_ref, m), arm_vec(per_ckpt, "pi0", cids_ref, m))]),
            ("A2 - A1", lambda: [a - b for a, b in zip(arm_vec(per_ckpt, "arm2", cids_ref, m), arm_vec(per_ckpt, "arm1", cids_ref, m))]),
            ("A4 - A3", lambda: [a - b for a, b in zip(arm_vec(per_ckpt, "arm4", cids_ref, m), arm_vec(per_ckpt, "arm3", cids_ref, m))]),
            ("A3 - A1", lambda: [a - b for a, b in zip(arm_vec(per_ckpt, "arm3", cids_ref, m), arm_vec(per_ckpt, "arm1", cids_ref, m))]),
            ("A4 - A2", lambda: [a - b for a, b in zip(arm_vec(per_ckpt, "arm4", cids_ref, m), arm_vec(per_ckpt, "arm2", cids_ref, m))]),
        ):
            he_contrasts[m][cname] = paired_bootstrap_stats(fn(), seed=BOOT_SEED + hash(("he", m, cname)) % 10000)

    # Item 5 Equal-Token Sequential Replay on HumanEval+
    replay_by_ckpt = {}
    for key, rr in raw_rollouts.items():
        rng = random.Random(BOOT_SEED + 999)
        replay_by_ckpt[key] = {cid: seq_token_replay_prob(rr[cid], HE_REPLAY_BUDGETS, rng) for cid in cids_ref}

    replay_summary = {}
    for B in HE_REPLAY_BUDGETS:
        def _rvec(arm_name: str) -> list[float]:
            if arm_name == "pi0":
                return [replay_by_ckpt[("pi0", None)][c][B] for c in cids_ref]
            return [sum(replay_by_ckpt[(arm_name, s)][c][B] for s in SEEDS) / len(SEEDS) for c in cids_ref]

        means = {a: round(sum(_rvec(a)) / len(cids_ref), 5) for a in ["pi0"] + ARMS}
        winner = max(ARMS, key=lambda a: means[a])
        replay_summary[str(B)] = {
            "arm_means": means,
            "winner": winner,
            "A2 - A1": paired_bootstrap_stats([a - b for a, b in zip(_rvec("arm2"), _rvec("arm1"))], seed=BOOT_SEED + B + 1),
            "A4 - A3": paired_bootstrap_stats([a - b for a, b in zip(_rvec("arm4"), _rvec("arm3"))], seed=BOOT_SEED + B + 2),
            "A3 - A1": paired_bootstrap_stats([a - b for a, b in zip(_rvec("arm3"), _rvec("arm1"))], seed=BOOT_SEED + B + 3),
            "A4 - A2": paired_bootstrap_stats([a - b for a, b in zip(_rvec("arm4"), _rvec("arm2"))], seed=BOOT_SEED + B + 4),
        }

    return {
        "n_problems": len(cids_ref),
        "arm_table": arm_table,
        "contrasts": he_contrasts,
        "matched_token_replay": replay_summary,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    args = p.parse_args()

    out: dict[str, Any] = {"boot_b": B_BOOT, "boot_seed": BOOT_SEED}

    cd_dir = args.results_root / "countdown_s_err"
    kc_dir = args.results_root / "coding_s_err"
    he_dir = args.results_root / "humaneval_plus"

    _, cd_ckpt, cd_types = load_domain_s_err(cd_dir, "countdown")
    _, kc_ckpt, kc_types = load_domain_s_err(kc_dir, "coding")

    out["countdown_s_err"] = analyze_domain_recovery(cd_ckpt, cd_types, "countdown")
    out["coding_s_err"] = analyze_domain_recovery(kc_ckpt, kc_types, "coding")

    # Joint 2-domain extension Holm-Bonferroni across the 2x2 factorial contrasts (Correction D)
    joint_keys = [
        (dom, cname)
        for dom in ("countdown_s_err", "coding_s_err")
        for cname in ("A3 - A1", "A4 - A2", "A2 - A1", "A4 - A3", "Interaction (A4-A2)-(A3-A1)")
    ]
    for metric in ("r_12k", "r_cont_2048", "rep_trunc_58"):
        pvals = [out[dom]["contrasts"][metric][cname]["p_two"] for dom, cname in joint_keys]
        adj = holm_adjust(pvals)
        for (dom, cname), ph in zip(joint_keys, adj):
            out[dom]["contrasts"][metric][cname]["p_holm_joint_2domain_ext"] = ph

    if he_dir.exists() and len(glob.glob(str(he_dir / "humaneval_plus_*.json"))) == 13:
        out["humaneval_plus"] = analyze_humaneval_plus(he_dir)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE 4E-EXT AUDIT WRITTEN] {args.output_json}")

    # Compact console digest
    for dom in ("countdown_s_err", "coding_s_err"):
        d = out[dom]
        print(f"\n=== {dom.upper()} (N={d['n_problems']}) ===")
        for arm in ["pi0"] + ARMS:
            am = d["arm_means"][arm]
            print(f"  {arm:4s}: R12K={am['r_12k']*100:5.2f}% Rc2K={am['r_cont_2048']*100:5.2f}% tok={am['cont_tokens']:6.0f} trunc={am['trunc']*100:5.1f}% rep58={am['rep_trunc_58']*100:5.1f}%")
        for cname in ("A3 - A1", "A4 - A2", "A2 - A1", "A4 - A3", "Interaction (A4-A2)-(A3-A1)"):
            c = d["contrasts"]["r_12k"][cname]
            print(f"  {cname:28s}: {c['mean']*100:+6.2f} pp [{c['ci95_lo']*100:+6.2f}, {c['ci95_hi']*100:+6.2f}] p_H_joint={c['p_holm_joint_2domain_ext']:.4f} | {c['verdict_4tier']}")
        print("  Turnover:", d["problem_level_turnover"])

    if "humaneval_plus" in out:
        he = out["humaneval_plus"]
        print(f"\n=== HUMANEVAL+ (N={he['n_problems']}, G=8) ===")
        for arm in ["pi0"] + ARMS:
            t = he["arm_table"][arm]
            print(f"  {arm:4s}: P@1={t['p1']*100:5.2f}% P@4={t['p4']*100:5.2f}% P@8={t['p8']*100:5.2f}% @2K={t['b2k']*100:5.2f}% @4K={t['b4k']*100:5.2f}% tok={t['tokens']:5.0f} tr={t['trunc']*100:4.1f}% c/1M={t['c_per_1m']:6.1f}")
        print("  Equal-token winners:", {b: v["winner"] for b, v in he["matched_token_replay"].items()})


if __name__ == "__main__":
    main()
