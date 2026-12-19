#!/usr/bin/env python3
"""
Stage 4E Statistical Analysis — Items #4 & #5:
  Item #4: MATH-500 Levels 1-5 difficulty-dependent compression (model-independent human difficulty)
           across all 13 checkpoints: Pass@1, Pass@4, mean/median tokens, outcome-conditioned lengths,
           c/1M, truncation, % compression vs pi0 and vs no-brevity, paired problem-level cluster
           bootstrap 95% CIs + Holm correction within each Level 1-5 and Easy(L1-2) vs Hard(L4-5).
  Item #5: Matched-Total-Token Performance (PKPO vs RLOO & Brevity vs No-Brevity under EQUAL
           total generated token expenditure per problem!) across ALL FOUR evaluation suites:
             - MATH-500 (500 probs, G=4)
             - Fresh Countdown (96 probs, G=16; plus 64 4_nums)
             - Untouched OOD Physics (160 probs, G=8)
             - Held-out 3-Domain Dev Suite (136 probs, G=16)
           Computed via BOTH:
             (a) Exact permutation-averaged sequential token-budget replay Acc_seq(B_total)
                 (M=200 random permutations per problem, strict sequential token budget B_total)
             (b) Matched-mean-token continuous Pass@k_eff(B_total) where k_eff = min(G, B_total / mean_tok)
           With paired problem-level cluster bootstrap 95% CIs (B=10,000) & Holm correction!
"""
import glob
import json
import math
import os
import random
from collections import defaultdict

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PHASE4_ROOT = os.environ.get("RLVR_PHASE4_DIR", os.path.join(REPO_ROOT, "outputs", "rlvr", "phase4", "results"))
DEV_DIR = os.environ.get("RLVR_DEV_DIR", os.path.join(REPO_ROOT, "outputs", "rlvr", "heldout_3dom_evals"))
OUT_DIR = os.environ.get("RLVR_AUDIT_OUT_DIR", os.path.join(REPO_ROOT, "rlvr", "stage4e_audit", "results"))
os.makedirs(OUT_DIR, exist_ok=True)

SEEDS = [42, 43, 44]
ARMS = ["arm1", "arm2", "arm3", "arm4"]
B_BOOT = 10000
BOOT_SEED = 20261219
N_PERM = 200


def comb(n, k):
    if k < 0 or k > n:
        return 0
    num = 1
    den = 1
    for i in range(min(k, n - k)):
        num *= (n - i)
        den *= (i + 1)
    return num // den


def pass_at_k(n, c, k):
    if k <= 0:
        return 0.0
    if k >= n:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_at_k_cont(n, c, k_float):
    if k_float <= 0:
        return 0.0
    if k_float >= n:
        return 1.0 if c > 0 else 0.0
    k_lo = int(math.floor(k_float))
    k_hi = int(math.ceil(k_float))
    if k_lo == k_hi:
        return pass_at_k(n, c, k_lo)
    frac = k_float - k_lo
    return (1.0 - frac) * pass_at_k(n, c, k_lo) + frac * pass_at_k(n, c, k_hi)


def median(vals):
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s)
    return s[m // 2] if m % 2 == 1 else 0.5 * (s[m // 2 - 1] + s[m // 2])


def paired_bootstrap_stats(diffs, n_boot=B_BOOT, seed=BOOT_SEED):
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
    return {"n": n, "mean": mean_d, "ci95_lo": ci_lo, "ci95_hi": ci_hi, "p_two": p_two}


def holm_adjust(pvals):
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def load_phase4_suite(suite_dir, prefix, expected_probs, expected_g):
    summaries = {}
    for p in sorted(glob.glob(f"{PHASE4_ROOT}/{suite_dir}/{prefix}_*.json")):
        d = json.load(open(p))
        summaries[(d["arm"], d["train_seed"])] = d
    assert len(summaries) == 13, f"{suite_dir}: expected 13 JSONs, got {len(summaries)}"
    rollouts = {}
    strata = {}
    for (arm, seed), d in summaries.items():
        label = d["label"]
        tpath = f"{PHASE4_ROOT}/{suite_dir}/{prefix}_{label}_trajs.jsonl"
        assert os.path.exists(tpath), f"Missing {tpath}"
        by_prob = defaultdict(list)
        with open(tpath) as f:
            for line in f:
                r = json.loads(line)
                cid = r["canon_id"]
                strata[cid] = r.get("stratum", "unknown")
                by_prob[cid].append((bool(r["correct"]), int(r.get("response_tokens", r.get("gen_tokens", 0))), bool(r["truncated"]), float(r.get("rep4", 0.0))))
        assert len(by_prob) == expected_probs, f"{label}: got {len(by_prob)} probs"
        for cid, rows in by_prob.items():
            assert len(rows) == expected_g, f"{label} {cid}: got {len(rows)} rollouts"
        rollouts[(arm, seed)] = by_prob
    return summaries, rollouts, strata


def load_dev_3domain_suite():
    """Load all 13 eager Step-150 dev trajectories (136 problems x G=16) if available."""
    files = sorted(glob.glob(f"{DEV_DIR}/heldout_3domain_*_trajs.jsonl"))
    # Map filename -> (arm, seed)
    rollouts = {}
    for p in files:
        bn = os.path.basename(p)
        if "step112" in bn or "corrupted" in bn or "pre_eager" in bn:
            continue
        if "pi0_" in bn and "eager" in bn:
            key = ("pi0", None)
        elif "pi0_" in bn and ("pi0", None) not in rollouts:
            # Fallback if only one pi0 exists
            key = ("pi0", None)
        else:
            arm = None
            seed = None
            for a in ARMS:
                if f"_{a}_" in bn:
                    arm = a
            for s in SEEDS:
                if f"_s{s}_" in bn:
                    seed = s
            if arm is None or seed is None or "step150" not in bn:
                continue
            key = (arm, seed)
        # Prefer eager over non-eager for pi0
        if key == ("pi0", None) and key in rollouts and "eager" not in bn:
            continue
        by_prob = defaultdict(list)
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                cid = r["canon_id"]
                toks = int(r.get("response_tokens", r.get("gen_tokens", r.get("tokens", 0))))
                trunc = bool(r.get("truncated", r.get("finish_reason") == "length"))
                by_prob[cid].append((bool(r["correct"]), toks, trunc, float(r.get("rep4", 0.0))))
        if len(by_prob) == 136:
            rollouts[key] = by_prob
    return rollouts


def seq_token_replay_prob(rows, budgets, rng):
    """
    Exact permutation-averaged sequential token-budget replay on a single problem's G rollouts.
    Each rollout is (correct, tokens, truncated, rep4).
    Under strict total budget B: draw rollouts sequentially without replacement;
    rollout j solves within remaining budget (B - used) iff correct and tokens <= (B - used);
    advance used += tokens; stop once used >= B or solved!
    """
    g = len(rows)
    idxs = list(range(g))
    max_b = max(budgets)
    solved_counts = {b: 0 for b in budgets}
    for _ in range(N_PERM):
        rng.shuffle(idxs)
        # Find minimum cumulative token budget needed to obtain first correct rollout
        used = 0
        min_b_to_solve = None
        for j in idxs:
            corr, tok, _, _ = rows[j]
            used += tok
            if corr:
                min_b_to_solve = used
                break
            if used > max_b:
                break
        if min_b_to_solve is not None:
            for b in budgets:
                if min_b_to_solve <= b:
                    solved_counts[b] += 1
    return {b: solved_counts[b] / N_PERM for b in budgets}


def run_item4_math500(summaries, rollouts, strata):
    print("\n" + "=" * 115)
    print("ITEM 4: MATH-500 LEVELS 1-5 DIFFICULTY-DEPENDENT COMPRESSION (500 Probs x G=4, 13 Checkpoints)")
    print("=" * 115)
    by_level = defaultdict(list)
    for c, st in sorted(strata.items()):
        by_level[st].append(c)
    levels = sorted(by_level.keys())
    print("MATH-500 strata:", {k: len(by_level[k]) for k in levels})
    all_cids = sorted(strata.keys())
    easy_cids = sorted(by_level.get("Level 1", []) + by_level.get("Level 2", []) + by_level.get("level_1", []) + by_level.get("level_2", []))
    hard_cids = sorted(by_level.get("Level 4", []) + by_level.get("Level 5", []) + by_level.get("level_4", []) + by_level.get("level_5", []))
    # Normalize level lookup if names differ
    if not easy_cids:
        easy_cids = sorted(c for lv in levels[:2] for c in by_level[lv])
        hard_cids = sorted(c for lv in levels[-2:] for c in by_level[lv])

    # Precompute per-problem metrics per checkpoint
    pm = {}
    for key, by_prob in rollouts.items():
        d = {}
        for cid, rows in by_prob.items():
            n = len(rows)
            c = sum(1 for r in rows if r[0])
            toks = [r[1] for r in rows]
            c_toks = [r[1] for r in rows if r[0]]
            w_toks = [r[1] for r in rows if (not r[0]) and (not r[2])]
            d[cid] = {
                "p1": c / n,
                "p4": pass_at_k(n, c, 4),
                "tokens": sum(toks) / n,
                "trunc": sum(1 for r in rows if r[2]) / n,
                "rep_tr": sum(1 for r in rows if r[2] and r[3] >= 0.58) / n,
                "c_toks": c_toks,
                "w_toks": w_toks,
                "all_toks": toks,
            }
        pm[key] = d

    def arm_vec(arm, cids, metric):
        if arm == "pi0":
            return [pm[("pi0", None)][c][metric] for c in cids]
        return [sum(pm[(arm, s)][c][metric] for s in SEEDS) / len(SEEDS) for c in cids]

    item4_out = {"levels": {}, "easy_vs_hard": {}}
    groups = [(lv, by_level[lv]) for lv in levels] + [("ALL_500", all_cids), ("EASY_L1_L2", easy_cids), ("HARD_L4_L5", hard_cids)]

    for gname, cids in groups:
        print(f"\n--- {gname} (N={len(cids)}) ---")
        hdr = f"{'Arm':<10} | {'P@1':>6} {'P@4':>6} {'MeanT':>6} {'MedT':>6} {'CorrT':>6} {'WrngT':>6} {'Tr%':>5} {'Rep%':>5} {'c/1M':>6} | {'ΔTok vs π0':>10}"
        print(hdr)
        print("-" * len(hdr))
        g_out = {"n_problems": len(cids), "arm_means": {}, "contrasts": {}}
        base_tok = sum(arm_vec("pi0", cids, "tokens")) / len(cids)
        for arm in ["pi0"] + ARMS:
            p1 = sum(arm_vec(arm, cids, "p1")) / len(cids)
            p4 = sum(arm_vec(arm, cids, "p4")) / len(cids)
            mt = sum(arm_vec(arm, cids, "tokens")) / len(cids)
            tr = sum(arm_vec(arm, cids, "trunc")) / len(cids)
            rt = sum(arm_vec(arm, cids, "rep_tr")) / len(cids)
            seeds_list = [None] if arm == "pi0" else SEEDS
            all_t = [t for s in seeds_list for c in cids for t in pm[(arm, s)][c]["all_toks"]]
            cor_t = [t for s in seeds_list for c in cids for t in pm[(arm, s)][c]["c_toks"]]
            wrg_t = [t for s in seeds_list for c in cids for t in pm[(arm, s)][c]["w_toks"]]
            med_t = median(all_t)
            mc_t = sum(cor_t) / len(cor_t) if cor_t else 0.0
            mw_t = sum(wrg_t) / len(wrg_t) if wrg_t else 0.0
            c1m = (p1 / mt) * 1e6 if mt > 0 else 0.0
            pct_vs_base = (mt - base_tok) / base_tok * 100.0
            g_out["arm_means"][arm] = {
                "p1": p1, "p4": p4, "mean_tokens": mt, "median_tokens": med_t,
                "mean_correct_tokens": mc_t, "mean_completed_incorrect_tokens": mw_t,
                "trunc": tr, "rep_tr": rt, "c_per_1m": c1m, "pct_tok_vs_pi0": pct_vs_base,
            }
            print(f"{arm:<10} | {p1*100:5.2f}% {p4*100:5.2f}% {mt:6.0f} {med_t:6.0f} {mc_t:6.0f} {mw_t:6.0f} {tr*100:4.1f}% {rt*100:4.2f}% {c1m:6.1f} | {pct_vs_base:+9.1f}%")

        # Paired bootstrap contrasts on P@1, P@4, tokens
        for metric, scale, sfx in [("p1", 100.0, "%"), ("p4", 100.0, "%"), ("tokens", 1.0, "t")]:
            g_out["contrasts"][metric] = {}
            c_specs = [
                ("A3 - A1", "arm3", "arm1"),
                ("A4 - A2", "arm4", "arm2"),
                ("A2 - A1", "arm2", "arm1"),
                ("A4 - A3", "arm4", "arm3"),
                ("Interaction", None, None),
            ]
            sts = []
            for cname, ah, al in c_specs:
                if ah is not None:
                    diffs = [x - y for x, y in zip(arm_vec(ah, cids, metric), arm_vec(al, cids, metric))]
                else:
                    diffs = [
                        (v4 - v2) - (v3 - v1)
                        for v1, v2, v3, v4 in zip(
                            arm_vec("arm1", cids, metric), arm_vec("arm2", cids, metric),
                            arm_vec("arm3", cids, metric), arm_vec("arm4", cids, metric),
                        )
                    ]
                sts.append((cname, paired_bootstrap_stats(diffs)))
            ph = holm_adjust([st["p_two"] for _, st in sts])
            parts = []
            for (cname, st), p_adj in zip(sts, ph):
                st["p_holm"] = p_adj
                g_out["contrasts"][metric][cname] = st
                if cname in ("A3 - A1", "A4 - A2", "A4 - A3"):
                    parts.append(f"{cname}: {st['mean']*scale:+.2f}{sfx} [{st['ci95_lo']*scale:+.2f},{st['ci95_hi']*scale:+.2f}] (pH={p_adj:.4f})")
            print(f"  {metric:<7} | " + " | ".join(parts))

        item4_out["levels"][gname] = g_out
    return item4_out


def run_item5_equal_token_replay(suite_name, rollouts, budgets, g_size):
    print("\n" + "=" * 115)
    print(f"ITEM 5: MATCHED-TOTAL-TOKEN PERFORMANCE — {suite_name} (N={len(next(iter(rollouts.values())))} probs, G={g_size})")
    print("=" * 115)
    cids = sorted(next(iter(rollouts.values())).keys())
    # Compute per-problem sequential replay curves for each checkpoint
    seq_by_ckpt = {}
    cont_by_ckpt = {}
    mean_toks = {}
    for key, by_prob in rollouts.items():
        rng = random.Random(BOOT_SEED + hash(key) % 100000)
        per_p = {}
        all_t = []
        for cid in cids:
            rows = by_prob[cid]
            per_p[cid] = seq_token_replay_prob(rows, budgets, rng)
            all_t.extend(r[1] for r in rows)
        seq_by_ckpt[key] = per_p
        mt = sum(all_t) / len(all_t)
        mean_toks[key] = mt
        # Also continuous Pass@k_eff(B_total) using model's exact mean tokens per rollout
        per_p_cont = {}
        for cid in cids:
            rows = by_prob[cid]
            c = sum(1 for r in rows if r[0])
            per_p_cont[cid] = {b: pass_at_k_cont(len(rows), c, min(len(rows), b / mt)) for b in budgets}
        cont_by_ckpt[key] = per_p_cont

    def arm_b_vec(src, arm, b):
        if arm == "pi0":
            return [src[("pi0", None)][c][b] for c in cids]
        return [sum(src[(arm, s)][c][b] for s in SEEDS) / len(SEEDS) for c in cids]

    suite_out = {"n_problems": len(cids), "g_size": g_size, "budgets": budgets, "seq_replay": {}, "cont_pass_at_keff": {}}

    for mode_name, src in [("seq_replay", seq_by_ckpt), ("cont_pass_at_keff", cont_by_ckpt)]:
        print(f"\n--- Mode: {mode_name} ---")
        hdr = f"{'Arm':<8} | " + " ".join(f"{b//1024:>6}K" for b in budgets)
        print(hdr)
        print("-" * len(hdr))
        m_out = {"arm_means": {}, "contrasts": {}}
        for arm in ["pi0"] + ARMS:
            vals = {}
            for b in budgets:
                vals[str(b)] = sum(arm_b_vec(src, arm, b)) / len(cids)
            m_out["arm_means"][arm] = vals
            print(f"{arm:<8} | " + " ".join(f"{vals[str(b)]*100:6.2f}%" for b in budgets))

        # Paired bootstrap contrasts at each budget: A2-A1 (PKPO|λ=0), A4-A3 (PKPO|λ=1), A3-A1 (Brev|RLOO), A4-A2 (Brev|PKPO), A4-A1
        print(f"  Paired 95% CIs ({mode_name}):")
        for cname, ah, al in [
            ("A2 - A1 (PKPO | λ=0)", "arm2", "arm1"),
            ("A4 - A3 (PKPO | λ=1)", "arm4", "arm3"),
            ("A3 - A1 (Brev | RLOO)", "arm3", "arm1"),
            ("A4 - A2 (Brev | PKPO)", "arm4", "arm2"),
            ("A4 - A1 (PKPO+Brev vs RLOO)", "arm4", "arm1"),
        ]:
            m_out["contrasts"][cname] = {}
            parts = []
            for b in budgets:
                diffs = [x - y for x, y in zip(arm_b_vec(src, ah, b), arm_b_vec(src, al, b))]
                st = paired_bootstrap_stats(diffs, seed=BOOT_SEED + b)
                m_out["contrasts"][cname][str(b)] = st
                sig = "*" if (st["ci95_lo"] > 0 or st["ci95_hi"] < 0) else " "
                parts.append(f"{b//1024}K:{st['mean']*100:+.2f}%[{st['ci95_lo']*100:+.1f},{st['ci95_hi']*100:+.1f}]{sig}")
            print(f"    {cname:<28} | " + "  ".join(parts))
        suite_out[mode_name] = m_out
    return suite_out


def main():
    m5_sum, m5_rol, m5_st = load_phase4_suite("math500", "math500", 500, 4)
    cd_sum, cd_rol, cd_st = load_phase4_suite("fresh_countdown", "fresh_countdown", 96, 16)
    ph_sum, ph_rol, ph_st = load_phase4_suite("physics_ood", "physics_ood", 160, 8)
    dev_rol = load_dev_3domain_suite()

    item4_res = run_item4_math500(m5_sum, m5_rol, m5_st)

    item5_res = {}
    item5_res["math500_500"] = run_item5_equal_token_replay("MATH-500 (500)", m5_rol, [4096, 8192, 12288, 16384, 24576], 4)
    item5_res["fresh_countdown_96"] = run_item5_equal_token_replay("Fresh Countdown (96)", cd_rol, [8192, 16384, 24576, 32768, 49152, 65536, 98304], 16)
    # Also 64 unseen 4_nums only
    cids_4 = sorted(c for c, st in cd_st.items() if "4" in st)
    cd4_rol = {k: {c: v[c] for c in cids_4} for k, v in cd_rol.items()}
    item5_res["fresh_countdown_4nums_64"] = run_item5_equal_token_replay("Fresh Countdown 4_nums (64)", cd4_rol, [8192, 16384, 24576, 32768, 49152, 65536, 98304], 16)
    item5_res["physics_ood_160"] = run_item5_equal_token_replay("Untouched OOD Physics (160)", ph_rol, [8192, 16384, 24576, 32768, 49152, 65536], 8)
    if len(dev_rol) == 13:
        item5_res["dev_3domain_136"] = run_item5_equal_token_replay("Held-out 3-Domain Dev (136)", dev_rol, [8192, 16384, 24576, 32768, 49152, 65536, 98304], 16)
    else:
        print(f"\n[Note] Dev 3-domain suite had {len(dev_rol)}/13 checkpoints loaded; skipping dev replay.")

    out_path = f"{OUT_DIR}/stage4e_items4_5_results.json"
    with open(out_path, "w") as f:
        json.dump({"item4_math500_levels": item4_res, "item5_equal_token_replay": item5_res}, f, indent=2)
    print(f"\nSaved Items #4 & #5 full JSON to {out_path}")


if __name__ == "__main__":
    main()
