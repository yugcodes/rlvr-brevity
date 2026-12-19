#!/usr/bin/env python3
"""
Stage 4E Statistical Analysis — Items #1 & #2 (Frozen Microscope v2, 13 Checkpoints):
  1. Statistical recovery preservation against predefined margins (-5.0 pp primary, -3.0 pp strict)
     across all 63 frozen s_err prefixes AND the 41 explicit-wrong-conclusion subset, plus
     continuation-token-only recovery curves (2K/4K/6K/8K/12K newly generated tokens) vs total-budget curves,
     paired problem-level cluster bootstrap 95% CIs (B=10,000), Holm correction, per-seed effects,
     and 2x2 factorial interaction (A4-A2)-(A3-A1).
  2. Selective stopping effect across paired problems and seeds (HIGH n=28 vs LOW n=42, selectivity gap,
     EarlyStop <=512/1K/2K, mean_cont_tokens, V_stop, V_cont_12k, U_continue, trunc/rep_trunc) with
     paired problem-level bootstrap 95% CIs, Holm correction, per-seed consistency, and 2x2 interaction.
"""
import glob
import json
import math
import os
import random
from collections import defaultdict

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BASE_DIR = os.environ.get("RLVR_MICROSCOPE_DIR", os.path.join(REPO_ROOT, "outputs", "rlvr", "phase4", "results", "microscope"))
OUT_DIR = os.environ.get("RLVR_AUDIT_OUT_DIR", os.path.join(REPO_ROOT, "rlvr", "stage4e_audit", "results"))
os.makedirs(OUT_DIR, exist_ok=True)

SEEDS = [42, 43, 44]
ARMS = ["arm1", "arm2", "arm3", "arm4"]
CONT_BUDGETS = [2048, 4096, 6144, 8192, 12288]
B_BOOT = 10000
BOOT_SEED = 20261219


def load_all_microscope():
    summaries = {}
    for p in sorted(glob.glob(f"{BASE_DIR}/microscope_v2_*.json")):
        d = json.load(open(p))
        key = (d["arm"], d["train_seed"])
        summaries[key] = d
    assert len(summaries) == 13, f"Expected 13 summaries, got {len(summaries)}"
    return summaries


def load_err_trajs_by_problem(summaries):
    """Load raw err_trajs.jsonl for all 13 checkpoints -> per-problem metrics incl. cont-only curves."""
    # Map (arm, seed) -> label
    per_ckpt = {}
    loc_class = {}
    prefix_toks = {}
    for (arm, seed), d in summaries.items():
        label = d["label"]
        path = f"{BASE_DIR}/microscope_v2_{label}_err_trajs.jsonl"
        assert os.path.exists(path), f"Missing {path}"
        by_prob = defaultdict(list)
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                cid = r["canon_id"]
                by_prob[cid].append(r)
                loc_class[cid] = r["err_location_class"]
                prefix_toks[cid] = r["prefix_tokens"]
        assert len(by_prob) == 63, f"{label}: expected 63 err problems, got {len(by_prob)}"
        prob_metrics = {}
        for cid, rows in by_prob.items():
            assert len(rows) == 16, f"{label} {cid}: expected 16 rollouts, got {len(rows)}"
            n = len(rows)
            m = {
                "r_12k": sum(1 for r in rows if r["correct"]) / n,
                "cont_tokens": sum(r["cont_tokens"] for r in rows) / n,
                "total_tokens": sum(r["total_tokens"] for r in rows) / n,
                "trunc": sum(1 for r in rows if r["truncated"]) / n,
                "rep_trunc": sum(1 for r in rows if r["outcome_4way"] == "repetitive_truncation") / n,
                "nonrep_trunc": sum(1 for r in rows if r["outcome_4way"] == "non_repetitive_truncation") / n,
                "comp_wrong": sum(1 for r in rows if r["outcome_4way"] == "completed_incorrect") / n,
            }
            for B in CONT_BUDGETS:
                m[f"r_cont_{B}"] = sum(1 for r in rows if r["correct"] and r["cont_tokens"] <= B) / n
                m[f"r_tot_{B}"] = sum(1 for r in rows if r["correct"] and r["total_tokens"] <= B) / n
            m["late_cont_12k_minus_6k"] = m["r_cont_12288"] - m["r_cont_6144"]
            m["late_tot_12k_minus_6k"] = m["r_tot_12288"] - m["r_tot_6144"]
            prob_metrics[cid] = m
        per_ckpt[(arm, seed)] = prob_metrics
    return per_ckpt, loc_class, prefix_toks


def load_p50_by_problem(summaries):
    """Extract per-problem termination metrics (HIGH n=28, LOW n=42, MID n=3) from summaries & p50_trajs."""
    per_ckpt = {}
    stratum_of = {}
    for (arm, seed), d in summaries.items():
        # Summaries already contain per_problem_p50 with exact v_stop, v_cont_12k, u_continue, early_stop_*, etc.
        pp = d["per_problem_p50"]
        prob_metrics = {}
        for row in pp:
            cid = row["canon_id"]
            # Re-verify stratum assignment using pi0_v_stop or stratum field
            st = row.get("stratum") or row.get("v_stop_stratum")
            if st is None:
                # Derive from bank/base v_stop if needed
                st = row.get("base_stratum", "unknown")
            stratum_of[cid] = st
            prob_metrics[cid] = row
        per_ckpt[(arm, seed)] = prob_metrics
    return per_ckpt, stratum_of


def paired_bootstrap_stats(diffs, n_boot=B_BOOT, seed=BOOT_SEED):
    """
    Given paired problem-level differences d_1, ..., d_N:
    - point estimate (mean)
    - bootstrap 95% CI (percentile)
    - paired two-sided sign-flip / bootstrap p-value
    - one-sided non-inferiority p-value for margins -0.05 and -0.03
    """
    n = len(diffs)
    mean_d = sum(diffs) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[int(0.975 * n_boot)]
    # Two-sided paired sign-flip permutation p-value (exact-style MC, 10,000 flips)
    rng_p = random.Random(seed + 1)
    abs_obs = abs(mean_d)
    ge = 0
    for _ in range(n_boot):
        s = 0.0
        for x in diffs:
            s += x if rng_p.getrandbits(1) else -x
        if abs(s / n) >= abs_obs - 1e-12:
            ge += 1
    p_two = (ge + 1) / (n_boot + 1)
    # Bootstrap empirical prob below margin (one-sided NI p-value: P*(mu* <= margin))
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


def holm_adjust(pvals):
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def ni_verdict(ci_lo, ci_hi, margin):
    if ci_lo > margin:
        return "PRESERVED (CI > margin)"
    if ci_hi < margin:
        return "DEGRADED (CI < margin)"
    return "INCONCLUSIVE (CI crosses margin)"


def arm_prob_vec(per_ckpt, arm, cids, metric):
    """Average problem-level metric across the 3 paired training seeds (or pi0)."""
    if arm == "pi0":
        return [per_ckpt[("pi0", None)][c][metric] for c in cids]
    out = []
    for c in cids:
        out.append(sum(per_ckpt[(arm, s)][c][metric] for s in SEEDS) / len(SEEDS))
    return out


def seed_prob_vec(per_ckpt, arm, seed, cids, metric):
    return [per_ckpt[(arm, seed)][c][metric] for c in cids]


def two_stratum_gap_bootstrap(hi_diffs, lo_diffs, n_boot=B_BOOT, seed=BOOT_SEED + 77):
    """Bootstrap 95% CI for difference-in-differences: (delta_HIGH - delta_LOW) across independent strata."""
    nh, nl = len(hi_diffs), len(lo_diffs)
    mean_h = sum(hi_diffs) / nh
    mean_l = sum(lo_diffs) / nl
    obs = mean_h - mean_l
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sh = sum(hi_diffs[rng.randrange(nh)] for _ in range(nh)) / nh
        sl = sum(lo_diffs[rng.randrange(nl)] for _ in range(nl)) / nl
        boots.append(sh - sl)
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[int(0.975 * n_boot)]
    # Two-sided bootstrap p-value (shifted null)
    ge = sum(1 for b in boots if abs(b - obs) >= abs(obs) - 1e-12)
    p_two = (ge + 1) / (n_boot + 1)
    return {"mean": obs, "ci95_lo": ci_lo, "ci95_hi": ci_hi, "p_two": p_two}


def main():
    summaries = load_all_microscope()
    err_ckpt, loc_class, prefix_toks = load_err_trajs_by_problem(summaries)
    p50_ckpt, stratum_of = load_p50_by_problem(summaries)

    all_err_cids = sorted(loc_class.keys())
    exp41_cids = sorted(c for c, cl in loc_class.items() if cl == "explicit_wrong_conclusion_in_prefix")
    deriv16_cids = sorted(c for c, cl in loc_class.items() if cl == "pre_conclusion_derivation_of_wrong_trace")
    trunc6_cids = sorted(c for c, cl in loc_class.items() if cl == "unresolved_truncated_trace_prefix")
    print(f"s_err counts: all={len(all_err_cids)}, explicit={len(exp41_cids)}, deriv={len(deriv16_cids)}, trunc={len(trunc6_cids)}")

    # Verify prefix token distribution
    ge2k = sum(1 for c in all_err_cids if prefix_toks[c] >= 2048)
    print(f"s_err prefixes >= 2048 tokens: {ge2k}/{len(all_err_cids)}")

    # Check p50 stratum field names
    sample_p50_row = next(iter(p50_ckpt[("pi0", None)].values()))
    print("p50 per_problem keys:", list(sample_p50_row.keys()))
    strata_counts = defaultdict(int)
    for c, r in p50_ckpt[("pi0", None)].items():
        st = r.get("stratum") or r.get("v_stop_stratum") or r.get("bank_stratum")
        strata_counts[st] += 1
    print("p50 strata:", dict(strata_counts))

    # Identify HIGH (n=28) and LOW (n=42) canon_ids from pi0's per_problem_p50
    hi_cids = sorted(c for c, r in p50_ckpt[("pi0", None)].items() if r.get("stratum") == "high" or r.get("v_stop_bucket") == "high_ge_0.75" or r.get("bucket") == "high_ge_0.75" or r.get("stratum") == "high_ge_0.75")
    lo_cids = sorted(c for c, r in p50_ckpt[("pi0", None)].items() if r.get("stratum") == "low" or r.get("v_stop_bucket") == "low_le_0.25" or r.get("bucket") == "low_le_0.25" or r.get("stratum") == "low_le_0.25")
    if len(hi_cids) != 28 or len(lo_cids) != 42:
        # Fallback: classify by base pi0 v_stop (>=0.75 HIGH, <=0.25 LOW)
        hi_cids = sorted(c for c, r in p50_ckpt[("pi0", None)].items() if r["v_stop"] >= 0.75)
        lo_cids = sorted(c for c, r in p50_ckpt[("pi0", None)].items() if r["v_stop"] <= 0.25)
    print(f"Resolved p50 strata: HIGH={len(hi_cids)}, LOW={len(lo_cids)}")
    assert len(hi_cids) == 28 and len(lo_cids) == 42

    results = {"item1_recovery": {}, "item2_selective_stopping": {}}

    # =========================================================================
    # ITEM 1: STATISTICAL RECOVERY PRESERVATION & CONTINUATION-TOKEN CURVES
    # =========================================================================
    print("\n" + "=" * 95)
    print("ITEM 1: STATISTICAL RECOVERY PRESERVATION AGAINST PREDEFINED MARGINS (-5.0 pp & -3.0 pp)")
    print("=" * 95)

    contrast_specs = [
        ("A1 - pi0", lambda cids, m: [a - b for a, b in zip(arm_prob_vec(err_ckpt, "arm1", cids, m), arm_prob_vec(err_ckpt, "pi0", cids, m))]),
        ("A2 - pi0", lambda cids, m: [a - b for a, b in zip(arm_prob_vec(err_ckpt, "arm2", cids, m), arm_prob_vec(err_ckpt, "pi0", cids, m))]),
        ("A3 - pi0", lambda cids, m: [a - b for a, b in zip(arm_prob_vec(err_ckpt, "arm3", cids, m), arm_prob_vec(err_ckpt, "pi0", cids, m))]),
        ("A4 - pi0", lambda cids, m: [a - b for a, b in zip(arm_prob_vec(err_ckpt, "arm4", cids, m), arm_prob_vec(err_ckpt, "pi0", cids, m))]),
        ("A3 - A1 (Brevity | RLOO)", lambda cids, m: [a - b for a, b in zip(arm_prob_vec(err_ckpt, "arm3", cids, m), arm_prob_vec(err_ckpt, "arm1", cids, m))]),
        ("A4 - A2 (Brevity | PKPO)", lambda cids, m: [a - b for a, b in zip(arm_prob_vec(err_ckpt, "arm4", cids, m), arm_prob_vec(err_ckpt, "arm2", cids, m))]),
        ("A2 - A1 (PKPO | No-Brev)", lambda cids, m: [a - b for a, b in zip(arm_prob_vec(err_ckpt, "arm2", cids, m), arm_prob_vec(err_ckpt, "arm1", cids, m))]),
        ("A4 - A3 (PKPO | Brevity)", lambda cids, m: [a - b for a, b in zip(arm_prob_vec(err_ckpt, "arm4", cids, m), arm_prob_vec(err_ckpt, "arm3", cids, m))]),
        ("Interaction (A4-A2)-(A3-A1)", lambda cids, m: [
            (a4 - a2) - (a3 - a1)
            for a1, a2, a3, a4 in zip(
                arm_prob_vec(err_ckpt, "arm1", cids, m),
                arm_prob_vec(err_ckpt, "arm2", cids, m),
                arm_prob_vec(err_ckpt, "arm3", cids, m),
                arm_prob_vec(err_ckpt, "arm4", cids, m),
            )
        ]),
    ]

    for subset_name, cids in [("all_63", all_err_cids), ("explicit_wrong_41", exp41_cids), ("derivation_16", deriv16_cids), ("truncated_6", trunc6_cids)]:
        print(f"\n--- Subset: {subset_name} (N={len(cids)} problems) | Metric: R(12K) ---")
        sub_out = {"n_problems": len(cids), "contrasts": {}, "per_seed": {}}
        raw_p = []
        names = []
        stats_list = []
        for cname, fn in contrast_specs:
            diffs = fn(cids, "r_12k")
            st = paired_bootstrap_stats(diffs)
            names.append(cname)
            raw_p.append(st["p_two"])
            stats_list.append(st)
        # Holm correction over the 5 primary factorial contrasts (indices 4..8) and over the 4 vs-pi0 contrasts (0..3)
        holm_vs_base = holm_adjust(raw_p[:4])
        holm_fact = holm_adjust(raw_p[4:])
        holm_all = holm_vs_base + holm_fact

        print(f"{'Contrast':<28} | {'Diff':>7} | {'95% Paired Boot CI':>20} | {'p_raw':>7} {'p_Holm':>7} | {'NI -5pp':<25} | {'NI -3pp':<25}")
        print("-" * 130)
        for cname, st, ph in zip(names, stats_list, holm_all):
            v5 = ni_verdict(st["ci95_lo"], st["ci95_hi"], -0.05)
            v3 = ni_verdict(st["ci95_lo"], st["ci95_hi"], -0.03)
            st["p_holm"] = ph
            st["verdict_5pp"] = v5
            st["verdict_3pp"] = v3
            sub_out["contrasts"][cname] = st
            print(f"{cname:<28} | {st['mean']*100:+6.2f}% | [{st['ci95_lo']*100:+6.2f}%, {st['ci95_hi']*100:+6.2f}%] | {st['p_two']:7.4f} {ph:7.4f} | {v5:<25} | {v3:<25}")

        # Per-seed checks for brevity contrasts and interaction
        if subset_name in ("all_63", "explicit_wrong_41"):
            print(f"\n  Per-seed paired bootstrap ({subset_name}, R(12K)):")
            for pair_name, a_hi, a_lo in [("A3 - A1", "arm3", "arm1"), ("A4 - A2", "arm4", "arm2"), ("(A4-A2)-(A3-A1)", None, None)]:
                sub_out["per_seed"][pair_name] = {}
                for s in SEEDS:
                    if a_hi is not None:
                        diffs = [x - y for x, y in zip(seed_prob_vec(err_ckpt, a_hi, s, cids, "r_12k"), seed_prob_vec(err_ckpt, a_lo, s, cids, "r_12k"))]
                    else:
                        diffs = [
                            (v4 - v2) - (v3 - v1)
                            for v1, v2, v3, v4 in zip(
                                seed_prob_vec(err_ckpt, "arm1", s, cids, "r_12k"),
                                seed_prob_vec(err_ckpt, "arm2", s, cids, "r_12k"),
                                seed_prob_vec(err_ckpt, "arm3", s, cids, "r_12k"),
                                seed_prob_vec(err_ckpt, "arm4", s, cids, "r_12k"),
                            )
                        ]
                    st = paired_bootstrap_stats(diffs, seed=BOOT_SEED + s)
                    st["verdict_5pp"] = ni_verdict(st["ci95_lo"], st["ci95_hi"], -0.05)
                    st["verdict_3pp"] = ni_verdict(st["ci95_lo"], st["ci95_hi"], -0.03)
                    sub_out["per_seed"][pair_name][str(s)] = st
                    print(f"    {pair_name:<16} s{s}: {st['mean']*100:+6.2f}%  95% CI [{st['ci95_lo']*100:+6.2f}%, {st['ci95_hi']*100:+6.2f}%]  NI(-5pp)={st['verdict_5pp']}  NI(-3pp)={st['verdict_3pp']}")
        results["item1_recovery"][subset_name] = sub_out

    # Continuation-token-only vs Total-token recovery curves (All 63 & Explicit 41)
    results["item1_recovery"]["continuation_token_curves"] = {}
    for subset_name, cids in [("all_63", all_err_cids), ("explicit_wrong_41", exp41_cids)]:
        print(f"\n--- Continuation-Token-Only vs Total-Token Recovery Curves ({subset_name}, N={len(cids)}) ---")
        curve_out = {}
        print(f"{'Arm':<10} | {'Rc(2K)':>7} {'Rc(4K)':>7} {'Rc(6K)':>7} {'Rc(8K)':>7} {'Rc(12K)':>7} {'LateC':>7} | {'Rt(2K)':>7} {'Rt(4K)':>7} {'Rt(6K)':>7} {'Rt(8K)':>7} {'Rt(12K)':>7} | {'ContTok':>7} {'CompW':>6} {'RepTr':>6} {'NonRep':>6}")
        print("-" * 145)
        for arm in ["pi0"] + ARMS:
            row = {}
            for B in CONT_BUDGETS:
                row[f"r_cont_{B}"] = sum(arm_prob_vec(err_ckpt, arm, cids, f"r_cont_{B}")) / len(cids)
                row[f"r_tot_{B}"] = sum(arm_prob_vec(err_ckpt, arm, cids, f"r_tot_{B}")) / len(cids)
            row["late_cont"] = row["r_cont_12288"] - row["r_cont_6144"]
            for k in ["cont_tokens", "comp_wrong", "rep_trunc", "nonrep_trunc"]:
                row[k] = sum(arm_prob_vec(err_ckpt, arm, cids, k)) / len(cids)
            curve_out[arm] = row
            print(f"{arm:<10} | {row['r_cont_2048']*100:6.2f}% {row['r_cont_4096']*100:6.2f}% {row['r_cont_6144']*100:6.2f}% {row['r_cont_8192']*100:6.2f}% {row['r_cont_12288']*100:6.2f}% {row['late_cont']*100:+6.2f}% | "
                  f"{row['r_tot_2048']*100:6.2f}% {row['r_tot_4096']*100:6.2f}% {row['r_tot_6144']*100:6.2f}% {row['r_tot_8192']*100:6.2f}% {row['r_tot_12288']*100:6.2f}% | "
                  f"{row['cont_tokens']:7.0f} {row['comp_wrong']*100:5.1f}% {row['rep_trunc']*100:5.2f}% {row['nonrep_trunc']*100:5.1f}%")
        # Paired bootstrap on continuation-token curves for A3-A1 and A4-A2
        print(f"  Paired bootstrap on continuation-token recovery diffs ({subset_name}):")
        curve_out["paired_diffs"] = {}
        for pair_name, a_hi, a_lo in [("A3 - A1", "arm3", "arm1"), ("A4 - A2", "arm4", "arm2")]:
            curve_out["paired_diffs"][pair_name] = {}
            parts = []
            for B in CONT_BUDGETS:
                m = f"r_cont_{B}"
                diffs = [a - b for a, b in zip(arm_prob_vec(err_ckpt, a_hi, cids, m), arm_prob_vec(err_ckpt, a_lo, cids, m))]
                st = paired_bootstrap_stats(diffs, seed=BOOT_SEED + B)
                curve_out["paired_diffs"][pair_name][str(B)] = st
                parts.append(f"Rc({B//1024}K): {st['mean']*100:+.2f}% [{st['ci95_lo']*100:+.2f},{st['ci95_hi']*100:+.2f}]")
            print(f"    {pair_name}: " + " | ".join(parts))
        results["item1_recovery"]["continuation_token_curves"][subset_name] = curve_out

    # =========================================================================
    # ITEM 2: SELECTIVE STOPPING EFFECT ACROSS PAIRED PROBLEMS AND SEEDS
    # =========================================================================
    print("\n" + "=" * 95)
    print("ITEM 2: SELECTIVE STOPPING EFFECT ACROSS PAIRED PROBLEMS AND SEEDS (HIGH n=28 vs LOW n=42)")
    print("=" * 95)

    p50_metrics = [
        ("early_stop_512", "pct"),
        ("early_stop_1024", "pct"),
        ("early_stop_2048", "pct"),
        ("mean_cont_tokens", "tok"),
        ("v_stop", "pct"),
        ("v_cont_12k", "pct"),
        ("u_continue", "pct"),
        ("trunc_rate", "pct"),
        ("rep_trunc_rate", "pct"),
    ]
    # Check exact keys inside p50_ckpt
    for m_name, _ in p50_metrics:
        assert m_name in sample_p50_row, f"Missing {m_name} in {list(sample_p50_row.keys())}"

    p50_contrast_specs = [
        ("A1 - pi0", "arm1", "pi0"),
        ("A2 - pi0", "arm2", "pi0"),
        ("A3 - pi0", "arm3", "pi0"),
        ("A4 - pi0", "arm4", "pi0"),
        ("A3 - A1 (Brev | RLOO)", "arm3", "arm1"),
        ("A4 - A2 (Brev | PKPO)", "arm4", "arm2"),
        ("A2 - A1 (PKPO | NoBrev)", "arm2", "arm1"),
        ("A4 - A3 (PKPO | Brev)", "arm4", "arm3"),
        ("Interaction (A4-A2)-(A3-A1)", None, None),
    ]

    for m_name, unit in p50_metrics:
        scale = 100.0 if unit == "pct" else 1.0
        sfx = "%" if unit == "pct" else "t"
        print(f"\n--- Metric: {m_name} ---")
        m_out = {"arm_means": {}, "high_contrasts": {}, "low_contrasts": {}, "selectivity_gap_contrasts": {}, "per_seed": {}}
        for arm in ["pi0"] + ARMS:
            hi_v = sum(arm_prob_vec(p50_ckpt, arm, hi_cids, m_name)) / len(hi_cids)
            lo_v = sum(arm_prob_vec(p50_ckpt, arm, lo_cids, m_name)) / len(lo_cids)
            m_out["arm_means"][arm] = {"high": hi_v, "low": lo_v, "gap_high_minus_low": hi_v - lo_v}

        def get_diffs(cids, a_hi, a_lo):
            if a_hi is not None:
                return [x - y for x, y in zip(arm_prob_vec(p50_ckpt, a_hi, cids, m_name), arm_prob_vec(p50_ckpt, a_lo, cids, m_name))]
            return [
                (v4 - v2) - (v3 - v1)
                for v1, v2, v3, v4 in zip(
                    arm_prob_vec(p50_ckpt, "arm1", cids, m_name),
                    arm_prob_vec(p50_ckpt, "arm2", cids, m_name),
                    arm_prob_vec(p50_ckpt, "arm3", cids, m_name),
                    arm_prob_vec(p50_ckpt, "arm4", cids, m_name),
                )
            ]

        hi_sts, lo_sts, gap_sts = [], [], []
        for cname, a_hi, a_lo in p50_contrast_specs:
            hd = get_diffs(hi_cids, a_hi, a_lo)
            ld = get_diffs(lo_cids, a_hi, a_lo)
            hi_sts.append(paired_bootstrap_stats(hd))
            lo_sts.append(paired_bootstrap_stats(ld))
            gap_sts.append(two_stratum_gap_bootstrap(hd, ld))

        hi_holm = holm_adjust([s["p_two"] for s in hi_sts[:4]]) + holm_adjust([s["p_two"] for s in hi_sts[4:]])
        lo_holm = holm_adjust([s["p_two"] for s in lo_sts[:4]]) + holm_adjust([s["p_two"] for s in lo_sts[4:]])
        gap_holm = holm_adjust([s["p_two"] for s in gap_sts[:4]]) + holm_adjust([s["p_two"] for s in gap_sts[4:]])

        print(f"{'Contrast':<28} | {'HIGH (n=28) [95% CI]':<28} {'pH':>6} | {'LOW (n=42) [95% CI]':<28} {'pH':>6} | {'Δ(HIGH-LOW) [95% CI]':<28} {'pH':>6}")
        print("-" * 145)
        for i, (cname, _, _) in enumerate(p50_contrast_specs):
            hs, ls, gs = hi_sts[i], lo_sts[i], gap_sts[i]
            hs["p_holm"], ls["p_holm"], gs["p_holm"] = hi_holm[i], lo_holm[i], gap_holm[i]
            m_out["high_contrasts"][cname] = hs
            m_out["low_contrasts"][cname] = ls
            m_out["selectivity_gap_contrasts"][cname] = gs
            h_str = f"{hs['mean']*scale:+.2f}{sfx} [{hs['ci95_lo']*scale:+.2f},{hs['ci95_hi']*scale:+.2f}]"
            l_str = f"{ls['mean']*scale:+.2f}{sfx} [{ls['ci95_lo']*scale:+.2f},{ls['ci95_hi']*scale:+.2f}]"
            g_str = f"{gs['mean']*scale:+.2f}{sfx} [{gs['ci95_lo']*scale:+.2f},{gs['ci95_hi']*scale:+.2f}]"
            print(f"{cname:<28} | {h_str:<28} {hi_holm[i]:6.4f} | {l_str:<28} {lo_holm[i]:6.4f} | {g_str:<28} {gap_holm[i]:6.4f}")

        # Per-seed consistency for key selective stopping metrics
        if m_name in ("early_stop_512", "early_stop_1024", "early_stop_2048", "mean_cont_tokens", "u_continue"):
            for pair_name, a_hi, a_lo in [("A3 - A1", "arm3", "arm1"), ("A4 - A2", "arm4", "arm2")]:
                m_out["per_seed"][pair_name] = {}
                seed_strs = []
                for s in SEEDS:
                    hd = [x - y for x, y in zip(seed_prob_vec(p50_ckpt, a_hi, s, hi_cids, m_name), seed_prob_vec(p50_ckpt, a_lo, s, hi_cids, m_name))]
                    ld = [x - y for x, y in zip(seed_prob_vec(p50_ckpt, a_hi, s, lo_cids, m_name), seed_prob_vec(p50_ckpt, a_lo, s, lo_cids, m_name))]
                    hst = paired_bootstrap_stats(hd, seed=BOOT_SEED + s)
                    lst = paired_bootstrap_stats(ld, seed=BOOT_SEED + s + 10)
                    gst = two_stratum_gap_bootstrap(hd, ld, seed=BOOT_SEED + s + 20)
                    m_out["per_seed"][pair_name][str(s)] = {"high": hst, "low": lst, "gap": gst}
                    seed_strs.append(f"s{s}: H={hst['mean']*scale:+.2f}{sfx} [{hst['ci95_lo']*scale:+.2f},{hst['ci95_hi']*scale:+.2f}], L={lst['mean']*scale:+.2f}{sfx}, Gap={gst['mean']*scale:+.2f}{sfx}")
                print(f"  Per-seed {pair_name}: " + " || ".join(seed_strs))

        results["item2_selective_stopping"][m_name] = m_out

    out_path = f"{OUT_DIR}/stage4e_items1_2_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full JSON results to {out_path}")


if __name__ == "__main__":
    main()
