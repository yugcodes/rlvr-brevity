#!/usr/bin/env python3
"""
Stage 4E Statistical Analysis — Item #3:
  Investigate Countdown repetition using the fresh four-number subset (64 primary unseen 4_nums)
  and three-number control subset (32 unseen 3_nums) across all 13 checkpoints, plus
  export a model-blinded stratified sample of truncated/high-rep trajectories for blinded qualitative audit!

Metrics:
  - Pass@1, Pass@4, Pass@8, Pass@16, mean_tokens, trunc_rate, completed_incorrect_rate
  - Primary rep4 >= 0.58 repetitive truncation rate + sensitivity thresholds (0.50, 0.55, 0.65)
  - Continuous rep4 distribution (mean, p50, p75, p90, p95) on ALL rollouts & on TRUNCATED rollouts
  - Paired problem-level cluster bootstrap 95% CIs (B=10,000), Holm-corrected p-values,
    per-seed contrasts (s42/43/44), and 2x2 factorial interaction (A4-A2)-(A3-A1)
    to formally test the PKPO repetition-protection hypothesis!
"""
import glob
import json
import os
import random
from collections import defaultdict

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BASE_DIR = os.environ.get("RLVR_COUNTDOWN_DIR", os.path.join(REPO_ROOT, "outputs", "rlvr", "phase4", "results", "fresh_countdown"))
OUT_DIR = os.environ.get("RLVR_AUDIT_OUT_DIR", os.path.join(REPO_ROOT, "rlvr", "stage4e_audit", "results"))
os.makedirs(OUT_DIR, exist_ok=True)

SEEDS = [42, 43, 44]
ARMS = ["arm1", "arm2", "arm3", "arm4"]
B_BOOT = 10000
BOOT_SEED = 20261219
REP_THRESHOLDS = [0.50, 0.55, 0.58, 0.65]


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
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def quantile(vals, q):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = q * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1 - frac) + s[hi] * frac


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


def load_countdown():
    summaries = {}
    for p in sorted(glob.glob(f"{BASE_DIR}/fresh_countdown_*.json")):
        d = json.load(open(p))
        summaries[(d["arm"], d["train_seed"])] = d
    assert len(summaries) == 13, f"Expected 13 Fresh Countdown JSONs, got {len(summaries)}"

    per_ckpt = {}
    raw_rollouts = {}
    stratum_of = {}
    for (arm, seed), d in summaries.items():
        label = d["label"]
        tpath = f"{BASE_DIR}/fresh_countdown_{label}_trajs.jsonl"
        assert os.path.exists(tpath), f"Missing {tpath}"
        by_prob = defaultdict(list)
        with open(tpath) as f:
            for line in f:
                r = json.loads(line)
                cid = r["canon_id"]
                st = r.get("stratum") or r.get("subset") or r.get("source") or "unknown"
                stratum_of[cid] = st
                by_prob[cid].append(r)
        assert len(by_prob) == 96, f"{label}: expected 96 problems, got {len(by_prob)}"
        raw_rollouts[(arm, seed)] = by_prob
        prob_m = {}
        for cid, rows in by_prob.items():
            n = len(rows)
            c = sum(1 for r in rows if r["correct"])
            m = {
                "p1": c / n,
                "p4": pass_at_k(n, c, 4),
                "p8": pass_at_k(n, c, 8),
                "p16": pass_at_k(n, c, 16),
                "tokens": sum(r.get("response_tokens", r.get("gen_tokens", 0)) for r in rows) / n,
                "trunc": sum(1 for r in rows if r["truncated"]) / n,
                "comp_wrong": sum(1 for r in rows if (not r["correct"]) and (not r["truncated"])) / n,
                "rep4_mean": sum(r["rep4"] for r in rows) / n,
                "rep4_p90": quantile([r["rep4"] for r in rows], 0.90),
            }
            for th in REP_THRESHOLDS:
                k = f"rep_tr_{int(round(th*100))}"
                m[k] = sum(1 for r in rows if r["truncated"] and r["rep4"] >= th) / n
                m[f"nonrep_tr_{int(round(th*100))}"] = sum(1 for r in rows if r["truncated"] and r["rep4"] < th) / n
            prob_m[cid] = m
        per_ckpt[(arm, seed)] = prob_m
    return summaries, per_ckpt, raw_rollouts, stratum_of


def arm_vec(per_ckpt, arm, cids, metric):
    if arm == "pi0":
        return [per_ckpt[("pi0", None)][c][metric] for c in cids]
    return [sum(per_ckpt[(arm, s)][c][metric] for s in SEEDS) / len(SEEDS) for c in cids]


def seed_vec(per_ckpt, arm, seed, cids, metric):
    return [per_ckpt[(arm, seed)][c][metric] for c in cids]


def main():
    summaries, per_ckpt, raw_rollouts, stratum_of = load_countdown()
    strata = defaultdict(list)
    for c, st in sorted(stratum_of.items()):
        strata[st].append(c)
    print("Strata found:", {k: len(v) for k, v in strata.items()})
    four_k = [k for k in strata if "4" in k][0]
    three_k = [k for k in strata if "3" in k][0]
    cids_4 = strata[four_k]
    cids_3 = strata[three_k]
    cids_all = sorted(stratum_of.keys())
    assert len(cids_4) == 64 and len(cids_3) == 32

    out = {"subsets": {}}

    for sname, cids in [("four_nums_64", cids_4), ("three_nums_32", cids_3), ("all_96", cids_all)]:
        print("\n" + "=" * 110)
        print(f"SUBSET: {sname} (N={len(cids)} unseen Countdown problems x G=16)")
        print("=" * 110)
        sub = {"n_problems": len(cids), "checkpoints": {}, "arm_means": {}, "contrasts": {}, "per_seed": {}}

        hdr = f"{'Checkpoint':<28} | {'P@1':>6} {'P@4':>6} {'P@16':>6} {'Tok':>5} {'Tr%':>5} | {'r>=.50':>6} {'r>=.55':>6} {'r>=.58':>6} {'r>=.65':>6} | {'rep4m':>6} {'p75':>5} {'p90':>5} {'tr_p50':>6}"
        print(hdr)
        print("-" * len(hdr))
        for arm in ["pi0"] + ARMS:
            seeds_list = [None] if arm == "pi0" else SEEDS
            for s in seeds_list:
                label = summaries[(arm, s)]["label"]
                pm = per_ckpt[(arm, s)]
                all_rep4 = [r["rep4"] for c in cids for r in raw_rollouts[(arm, s)][c]]
                tr_rep4 = [r["rep4"] for c in cids for r in raw_rollouts[(arm, s)][c] if r["truncated"]]
                row = {
                    k: sum(pm[c][k] for c in cids) / len(cids)
                    for k in ["p1", "p4", "p8", "p16", "tokens", "trunc", "comp_wrong",
                              "rep_tr_50", "rep_tr_55", "rep_tr_58", "rep_tr_65", "nonrep_tr_58", "rep4_mean"]
                }
                row["rep4_p50"] = quantile(all_rep4, 0.50)
                row["rep4_p75"] = quantile(all_rep4, 0.75)
                row["rep4_p90"] = quantile(all_rep4, 0.90)
                row["trunc_rep4_p50"] = quantile(tr_rep4, 0.50)
                row["trunc_rep4_count"] = len(tr_rep4)
                sub["checkpoints"][label] = row
                print(f"{label:<28} | {row['p1']*100:5.2f}% {row['p4']*100:5.2f}% {row['p16']*100:5.2f}% {row['tokens']:5.0f} {row['trunc']*100:4.1f}% | "
                      f"{row['rep_tr_50']*100:5.1f}% {row['rep_tr_55']*100:5.1f}% {row['rep_tr_58']*100:5.1f}% {row['rep_tr_65']*100:5.1f}% | "
                      f"{row['rep4_mean']:6.3f} {row['rep4_p75']:5.3f} {row['rep4_p90']:5.3f} {row['trunc_rep4_p50']:6.3f}")
            if arm != "pi0":
                arm_row = {
                    k: sum(sub["checkpoints"][summaries[(arm, s)]["label"]][k] for s in SEEDS) / len(SEEDS)
                    for k in ["p1", "p4", "p8", "p16", "tokens", "trunc", "comp_wrong",
                              "rep_tr_50", "rep_tr_55", "rep_tr_58", "rep_tr_65", "nonrep_tr_58", "rep4_mean", "rep4_p75", "rep4_p90", "trunc_rep4_p50"]
                }
                sub["arm_means"][arm] = arm_row
                print(f"  >> {arm.upper()} MEAN (n=3)           | {arm_row['p1']*100:5.2f}% {arm_row['p4']*100:5.2f}% {arm_row['p16']*100:5.2f}% {arm_row['tokens']:5.0f} {arm_row['trunc']*100:4.1f}% | "
                      f"{arm_row['rep_tr_50']*100:5.1f}% {arm_row['rep_tr_55']*100:5.1f}% {arm_row['rep_tr_58']*100:5.1f}% {arm_row['rep_tr_65']*100:5.1f}% | "
                      f"{arm_row['rep4_mean']:6.3f} {arm_row['rep4_p75']:5.3f} {arm_row['rep4_p90']:5.3f} {arm_row['trunc_rep4_p50']:6.3f}")

        # Paired problem-level 2x2 contrasts on key metrics
        if sname in ("four_nums_64", "all_96"):
            contrast_specs = [
                ("A3 - A1 (Brev | RLOO)", "arm3", "arm1"),
                ("A4 - A2 (Brev | PKPO)", "arm4", "arm2"),
                ("A2 - A1 (PKPO | NoBrev)", "arm2", "arm1"),
                ("A4 - A3 (PKPO | Brev)", "arm4", "arm3"),
                ("Interaction (A4-A2)-(A3-A1)", None, None),
            ]
            for metric, scale, sfx in [
                ("rep_tr_58", 100.0, "%"),
                ("rep_tr_50", 100.0, "%"),
                ("rep_tr_55", 100.0, "%"),
                ("rep_tr_65", 100.0, "%"),
                ("rep4_mean", 1.0, ""),
                ("trunc", 100.0, "%"),
                ("nonrep_tr_58", 100.0, "%"),
                ("p1", 100.0, "%"),
                ("p16", 100.0, "%"),
            ]:
                sts = []
                for cname, ah, al in contrast_specs:
                    if ah is not None:
                        diffs = [x - y for x, y in zip(arm_vec(per_ckpt, ah, cids, metric), arm_vec(per_ckpt, al, cids, metric))]
                    else:
                        diffs = [
                            (v4 - v2) - (v3 - v1)
                            for v1, v2, v3, v4 in zip(
                                arm_vec(per_ckpt, "arm1", cids, metric),
                                arm_vec(per_ckpt, "arm2", cids, metric),
                                arm_vec(per_ckpt, "arm3", cids, metric),
                                arm_vec(per_ckpt, "arm4", cids, metric),
                            )
                        ]
                    sts.append((cname, paired_bootstrap_stats(diffs)))
                ph = holm_adjust([st["p_two"] for _, st in sts])
                sub["contrasts"][metric] = {}
                print(f"\n  Paired Bootstrap Contrasts ({sname} | {metric}):")
                for (cname, st), p_adj in zip(sts, ph):
                    st["p_holm"] = p_adj
                    sub["contrasts"][metric][cname] = st
                    print(f"    {cname:<28}: {st['mean']*scale:+7.2f}{sfx}  95% CI [{st['ci95_lo']*scale:+7.2f}{sfx}, {st['ci95_hi']*scale:+7.2f}{sfx}]  p_raw={st['p_two']:.4f}  p_Holm={p_adj:.4f}")
                if metric == "rep_tr_58":
                    sub["per_seed"][metric] = {}
                    for pname, ah, al in [("A3-A1", "arm3", "arm1"), ("A4-A2", "arm4", "arm2"), ("(A4-A2)-(A3-A1)", None, None)]:
                        parts = []
                        sub["per_seed"][metric][pname] = {}
                        for s in SEEDS:
                            if ah is not None:
                                diffs = [x - y for x, y in zip(seed_vec(per_ckpt, ah, s, cids, metric), seed_vec(per_ckpt, al, s, cids, metric))]
                            else:
                                diffs = [
                                    (v4 - v2) - (v3 - v1)
                                    for v1, v2, v3, v4 in zip(
                                        seed_vec(per_ckpt, "arm1", s, cids, metric),
                                        seed_vec(per_ckpt, "arm2", s, cids, metric),
                                        seed_vec(per_ckpt, "arm3", s, cids, metric),
                                        seed_vec(per_ckpt, "arm4", s, cids, metric),
                                    )
                                ]
                            st = paired_bootstrap_stats(diffs, seed=BOOT_SEED + s)
                            sub["per_seed"][metric][pname][str(s)] = st
                            parts.append(f"s{s}: {st['mean']*100:+.2f}% [{st['ci95_lo']*100:+.2f},{st['ci95_hi']*100:+.2f}]")
                        print(f"      Per-seed {pname:<16}: " + " || ".join(parts))

        out["subsets"][sname] = sub

    # Export BLINDED trajectory packet on unseen 4_nums (64 problems) for qualitative audit!
    # Pick 6 high-contrast 4_nums problems where brevity arms show repetitive truncation and sample
    # matched trajectories across Arm 1/2/3/4 (both seeds 42 & 44!) with blinded random IDs + sealed key.
    prob_rep_spread = []
    for cid in cids_4:
        a3_rep = sum(per_ckpt[("arm3", s)][cid]["rep_tr_58"] for s in SEEDS) / 3
        a4_rep = sum(per_ckpt[("arm4", s)][cid]["rep_tr_58"] for s in SEEDS) / 3
        a1_rep = sum(per_ckpt[("arm1", s)][cid]["rep_tr_58"] for s in SEEDS) / 3
        a2_rep = sum(per_ckpt[("arm2", s)][cid]["rep_tr_58"] for s in SEEDS) / 3
        prob_rep_spread.append((max(a3_rep, a4_rep) - max(a1_rep, a2_rep), a3_rep + a4_rep, cid))
    prob_rep_spread.sort(reverse=True)
    selected_cids = [c for _, _, c in prob_rep_spread[:8]]

    rng_b = random.Random(20261219)
    blind_items = []
    answer_key = []
    # For each of the top 6 problems, take 1 truncated rollout from each of Arm 1/2/3/4 (s42 & s44 if truncated, else highest rep4)
    for cid in selected_cids[:6]:
        for arm in ARMS:
            for s in [42, 44]:
                rows = raw_rollouts[(arm, s)][cid]
                tr_rows = [r for r in rows if r["truncated"]]
                pick = max(tr_rows, key=lambda r: r["rep4"]) if tr_rows else max(rows, key=lambda r: r["rep4"])
                txt = pick.get("response_text") or pick.get("text") or ""
                blind_items.append({
                    "canon_id": cid,
                    "truncated": pick["truncated"],
                    "correct": pick["correct"],
                    "gen_tokens": pick.get("response_tokens", pick.get("gen_tokens", 0)),
                    "rep4": round(pick["rep4"], 4),
                    "head_400": txt[:400],
                    "mid_400": txt[len(txt)//2 : len(txt)//2 + 400] if len(txt) > 800 else "",
                    "tail_800": txt[-800:],
                    "_true_arm": arm,
                    "_true_seed": s,
                    "_true_sample_idx": pick.get("rollout_index", pick.get("sample_idx")),
                })
    rng_b.shuffle(blind_items)
    blinded_public = []
    for i, item in enumerate(blind_items):
        bid = f"CD_BLIND_{i+1:03d}"
        answer_key.append({
            "blind_id": bid,
            "canon_id": item["canon_id"],
            "arm": item.pop("_true_arm"),
            "seed": item.pop("_true_seed"),
            "sample_idx": item.pop("_true_sample_idx"),
            "rep4": item["rep4"],
            "truncated": item["truncated"],
            "correct": item["correct"],
        })
        item["blind_id"] = bid
        blinded_public.append(item)

    with open(f"{OUT_DIR}/stage4e_item3_countdown_results.json", "w") as f:
        json.dump(out, f, indent=2)
    with open(f"{OUT_DIR}/item3_blinded_countdown_packet.json", "w") as f:
        json.dump(blinded_public, f, indent=2)
    with open(f"{OUT_DIR}/item3_blinded_countdown_KEY_DO_NOT_PEEK.json", "w") as f:
        json.dump(answer_key, f, indent=2)
    print(f"\nSaved Item #3 stats + blinded packet ({len(blinded_public)} trajectories) to {OUT_DIR}/")


if __name__ == "__main__":
    main()
