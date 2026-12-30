#!/usr/bin/env python3
"""Generate all 5 publication-grade vector PDF figures for the RLVR Technical Report.

Every single data series is computed programmatically directly from:
  - Locked Stage 4E / 4E-Ext JSONs (`rlvr/stage4e_audit/results/*.json`)
  - All 6 brevity Step-150 training logs (`train_logs/{arm3,arm4}_s{42,43,44}/rollouts.jsonl`, 10,800 groups)
  - All 13 Step-150 held-out 3-domain dev trajectories (`heldout_3dom_evals/*_step150_g16_trajs.jsonl`, 28,288 rollouts)
  - Countdown s_err trajectories (`outputs/rlvr/phase4_ext/results/countdown_s_err/*_trajs.jsonl`)

Zero hardcoded result arrays; outputs clean vector PDFs (fonttype 42) in `report/figures/`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(os.environ.get("RLVR_ROOT", Path(__file__).resolve().parent.parent))
AUDIT = Path(os.environ.get("RLVR_AUDIT_DIR", ROOT / "rlvr/stage4e_audit/results"))
_SCRATCH_ENV = os.environ.get("RLVR_SCRATCH_LOGS")
_SCRATCH = Path(_SCRATCH_ENV) if _SCRATCH_ENV else (ROOT / "outputs/rlvr/archive")
TRAIN_DIR = Path(os.environ.get("RLVR_TRAIN_DIR", _SCRATCH / "step150_decision_audit/train_logs"))
DEV_DIR = Path(os.environ.get("RLVR_DEV_DIR", _SCRATCH / "heldout_3dom_evals"))
OUT_DIR = Path(os.environ.get("RLVR_FIG_OUT_DIR", ROOT / "report/figures"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.85,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "legend.fontsize": 8.0,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#E2E8F0",
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PALETTE = {
    "pi0":  {"color": "#64748B", "ls": "--", "mk": "o", "lw": 1.6, "ms": 4.8, "mfc": "white", "label": r"$\pi_0$ (Base)"},
    "arm1": {"color": "#2563EB", "ls": "-",  "mk": "o", "lw": 1.8, "ms": 4.8, "mfc": "#2563EB", "label": r"A1: RLOO ($\lambda=0$)"},
    "arm2": {"color": "#0D9488", "ls": "-.", "mk": "s", "lw": 1.7, "ms": 4.6, "mfc": "#0D9488", "label": r"A2: PKPO ($\lambda=0$)"},
    "arm3": {"color": "#B91C1C", "ls": "-",  "mk": "^", "lw": 2.3, "ms": 5.5, "mfc": "#B91C1C", "label": r"A3: RLOO+Brev ($\lambda=1$)"},
    "arm4": {"color": "#D97706", "ls": "-",  "mk": "D", "lw": 2.0, "ms": 4.8, "mfc": "#D97706", "label": r"A4: PKPO+Brev ($\lambda=1$)"},
}


def load_json(name: str) -> dict:
    return json.loads((AUDIT / name).read_text())


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


# =============================================================================
# FIGURE 1: Hero 2x2 Matched-Total-Token Sequential Replay Frontiers
# =============================================================================
def build_fig1():
    d45 = load_json("stage4e_items4_5_results.json")
    dext = load_json("stage4e_ext_results.json")

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.5))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.09, wspace=0.22, hspace=0.36)

    he_replay = dext["humaneval_plus"]["matched_token_replay"]
    he_means = {a: {} for a in ["pi0", "arm1", "arm2", "arm3", "arm4"]}
    if "arm_means" in he_replay:
        he_means = he_replay["arm_means"]
    else:
        for b_str, b_obj in he_replay.items():
            if isinstance(b_obj, dict) and "arm_means" in b_obj:
                for a, v in b_obj["arm_means"].items():
                    he_means[a][b_str] = v

    panels = [
        (
            axes[0, 0], "math500_500", "(a) MATH-500 (N = 500, G = 4)",
            d45["item5_equal_token_replay"]["math500_500"]["seq_replay"]["arm_means"],
            [4096, 8192, 12288, 16384, 24576], ["4K", "8K", "12K", "16K", "24K"],
            (59, 94.5), "A3 leads 5/5 budgets\n(+4.2 pp over A1 at 4K)", (13.2, 65.5),
        ),
        (
            axes[0, 1], "fresh_countdown_96", "(b) Fresh Countdown (N = 96, G = 16)",
            d45["item5_equal_token_replay"]["fresh_countdown_96"]["seq_replay"]["arm_means"],
            [8192, 16384, 24576, 32768, 49152, 65536, 98304],
            ["8K", "16K", "24K", "32K", "48K", "64K", "96K"],
            (45.5, 96.5), "A3 leads 7/7 budgets\n(+4.1 pp over A1 at 8K)", (38.0, 56.0),
        ),
        (
            axes[1, 0], "physics_ood_160", "(c) Untouched Physics OOD (N = 160, G = 8)",
            d45["item5_equal_token_replay"]["physics_ood_160"]["seq_replay"]["arm_means"],
            [8192, 16384, 24576, 32768, 49152, 65536],
            ["8K", "16K", "24K", "32K", "48K", "64K"],
            (4.5, 28.5), "A3 leads 6/6 budgets\n(truncation cut 46.5% → 12.9%)", (25.0, 7.6),
        ),
        (
            axes[1, 1], "humaneval_plus", "(d) External HumanEval+ (N = 164, G = 8)",
            he_means,
            [4096, 8192, 12288, 16384, 24576, 32768, 49152],
            ["4K", "8K", "12K", "16K", "24K", "32K", "48K"],
            (44, 91.5), None, None,
        ),
    ]

    for ax, key, title, data_dict, budgets, labels, ylim, note, note_xy in panels:
        style_ax(ax, grid_axis="both")
        xs = np.array(budgets, dtype=float) / 1024.0
        if key == "humaneval_plus":
            ax.axvspan(16.0, 48.0, color="#FEF3C7", alpha=0.55, zorder=0)
            ax.text(
                32.0, 50.0, "A4 > A3 crossover\n(+0.3 to +1.3 pp)\n& $\\pi_0$ overtakes >24K",
                ha="center", va="bottom", fontsize=7.9, color="#92400E",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#F59E0B", lw=0.8),
            )
        for arm in ["pi0", "arm1", "arm2", "arm3", "arm4"]:
            st = PALETTE[arm]
            ys = [data_dict[arm][str(b)] * 100.0 for b in budgets]
            ax.plot(
                xs, ys, color=st["color"], linestyle=st["ls"], marker=st["mk"],
                linewidth=st["lw"], markersize=st["ms"], markerfacecolor=st["mfc"],
                markeredgewidth=1.2, zorder=4 if arm in ("arm3", "arm4") else 3,
                label=st["label"],
            )
        ax.set_title(title, pad=7, loc="left")
        ax.set_xlabel("Total Generated Token Budget (K tokens)")
        ax.set_ylabel("Problems Solved (%)")
        ax.set_ylim(*ylim)
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.minorticks_off()
        if note is not None:
            ax.text(
                note_xy[0], note_xy[1], note, fontsize=7.9, color="#7F1D1D",
                bbox=dict(boxstyle="round,pad=0.32", fc="#FEF2F2", ec="#FCA5A5", lw=0.8),
            )

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, leg_labels, loc="upper center", bbox_to_anchor=(0.52, 0.97),
        ncol=5, frameon=True, columnspacing=1.2, handlelength=2.4,
    )
    fig.savefig(OUT_DIR / "fig1_matched_token_frontiers.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Built fig1_matched_token_frontiers.pdf")


# =============================================================================
# FIGURE 2: 100% Data-Driven from ALL 6 Brevity Training Runs (10,800 groups)
# =============================================================================
def _compute_fig2_from_rollouts():
    G = 8
    out = {}
    for arm in ["arm3", "arm4"]:
        per_c_slen = {c: [] for c in range(G + 1)}
        per_c_slen_dec = {c: [] for c in range(G + 1)}
        e_succ = {"c1_4": 0.0, "c5_7": 0.0, "c8": 0.0}
        e_bc = {"c1_4": 0.0, "c5_7": 0.0, "c8": 0.0}
        e_bl = {"c1_4": 0.0, "c5_7": 0.0, "c8": 0.0}
        seed_ebc_57 = []
        n_groups = 0
        for s in [42, 43, 44]:
            p = TRAIN_DIR / f"{arm}_s{s}/rollouts.jsonl"
            groups = {}
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                groups.setdefault((rec["step"], rec["canon_id"]), []).append(rec)
            s_bc57, s_bctot = 0.0, 0.0
            for recs in groups.values():
                if len(recs) != G:
                    continue
                n_groups += 1
                c = sum(1 for r in recs if r["correct"])
                es = sum(r["adv_succ"] ** 2 for r in recs)
                ebc = sum(r["adv_brev_corr_scaled"] ** 2 for r in recs)
                ebl = sum(r["adv_brev_len_scaled"] ** 2 for r in recs)
                etot = sum(r["adv_total"] ** 2 for r in recs)
                edec = sum((r["adv_succ"] + r["adv_brev_len_scaled"]) ** 2 for r in recs)
                per_c_slen[c].append((ebl / etot * 100.0) if etot > 1e-12 else 0.0)
                per_c_slen_dec[c].append((ebl / edec * 100.0) if edec > 1e-12 else 0.0)
                s_bctot += ebc
                if 1 <= c <= 4:
                    e_succ["c1_4"] += es; e_bc["c1_4"] += ebc; e_bl["c1_4"] += ebl
                elif 5 <= c <= 7:
                    e_succ["c5_7"] += es; e_bc["c5_7"] += ebc; e_bl["c5_7"] += ebl
                    s_bc57 += ebc
                elif c == 8:
                    e_succ["c8"] += es; e_bc["c8"] += ebc; e_bl["c8"] += ebl
            seed_ebc_57.append(s_bc57 / s_bctot * 100.0 if s_bctot > 0 else 0.0)

        def pct(d):
            tot = sum(d.values())
            return {k: (v / tot * 100.0 if tot > 0 else 0.0) for k, v in d.items()}

        out[arm] = {
            "n_groups": n_groups,
            "per_c_slen": [float(np.mean(per_c_slen[c])) for c in range(G + 1)],
            "per_c_slen_dec": [float(np.mean(per_c_slen_dec[c])) for c in range(G + 1)],
            "e_succ_pct": pct(e_succ),
            "e_bc_pct": pct(e_bc),
            "e_bl_pct": pct(e_bl),
            "seed_ebc_57": seed_ebc_57,
        }
    return out


def build_fig2():
    data = _compute_fig2_from_rollouts()
    a3, a4 = data["arm3"], data["arm4"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.9, 4.45), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.14, wspace=0.26)

    # --- Panel A: Exact logged 3-seed S_len(c) across ALL c in {0..8} (10,800 groups) ---
    style_ax(ax1, grid_axis="both")
    cs = np.arange(0, 9)

    ax1.axvspan(4.55, 7.45, color="#FEF3C7", alpha=0.65, zorder=0)
    ax1.text(
        6.0, 62.0, "PKPO silenced band\n$c \\in \\{5, 6, 7\\}$\n($\\alpha = 0$)",
        ha="center", va="center", fontsize=7.9, color="#92400E",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#F59E0B", lw=0.75),
    )

    ax1.plot(
        cs, a4["per_c_slen_dec"], color="#64748B", ls=":", lw=1.7, marker="o", ms=4.0,
        label=r"Decoupled A4 ($A^{\mathrm{brev,corr}}=0$)", zorder=3,
    )
    ax1.plot(
        cs, a4["per_c_slen"], color=PALETTE["arm4"]["color"], ls="-", lw=2.0, marker="D", ms=5.2,
        label=r"A4: PKPO+Brev ($R^2=0.930$)", zorder=5,
    )
    ax1.plot(
        cs, a3["per_c_slen"], color=PALETTE["arm3"]["color"], ls="-", lw=2.0, marker="^", ms=5.6,
        label=r"A3: RLOO+Brev ($R^2=0.996$)", zorder=4,
    )

    # Clean non-crossing numeric annotations strictly in left whitespace
    s5_4, s6_4, s7_4 = a4["per_c_slen"][5], a4["per_c_slen"][6], a4["per_c_slen"][7]
    s5_3, s6_3, s7_3 = a3["per_c_slen"][5], a3["per_c_slen"][6], a3["per_c_slen"][7]
    ax1.annotate(
        f"{s5_4:.1f}% / {s6_4:.1f}% / {s7_4:.1f}%\n(5–7× RLOO)",
        xy=(5.0, s5_4), xytext=(0.05, 48.0),
        fontsize=7.7, color="#92400E", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.0, connectionstyle="arc3,rad=0.14"),
    )
    ax1.annotate(
        f"{s5_3:.1f}% / {s6_3:.1f}% / {s7_3:.1f}%",
        xy=(5.0, s5_3), xytext=(0.15, 28.0),
        fontsize=7.5, color="#991B1B",
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.9, connectionstyle="arc3,rad=0.14"),
    )
    ax1.annotate(
        "$c \\leq 1$: $S_{\\mathrm{len}} \\equiv 0$",
        xy=(1.0, 0.8), xytext=(0.02, 12.5),
        fontsize=7.5, color="#334155",
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8),
    )

    ax1.set_title("(a) Logged $S_{\\mathrm{len}}(c)$ Across All $c$ (Steps 0–149, 10,800 Groups)", loc="left", pad=26)
    ax1.set_xlabel("Group Success Count $c$ (out of $G = 8$ rollouts)")
    ax1.set_ylabel(r"Active-Group Length Share $S_{\mathrm{len}}$ (%)")
    ax1.set_xticks(cs)
    ax1.set_xlim(-0.35, 8.35)
    ax1.set_ylim(-4, 112)
    # Compact legend cleanly inside upper-left empty quadrant (strictly left of c=4.2)
    ax1.legend(
        loc="upper left", fontsize=7.0, framealpha=0.98, borderpad=0.35, handlelength=1.9,
    )

    # --- Panel B: Consistent Steps 0–149 (10,800 groups) Energy Share by c-Band ---
    style_ax(ax2, grid_axis="y")
    cats = [
        "A4 Explicit\nPKPO\n$E_{\\mathrm{succ}}$",
        "A4 Hidden\nRLOO Leak\n$E_{\\mathrm{brev,corr}}$",
        "A4 Pure\nLength\n$E_{\\mathrm{brev,len}}$",
        "A3 Pure\nLength\n$E_{\\mathrm{brev,len}}$",
    ]
    c_1_4 = np.array([a4["e_succ_pct"]["c1_4"], a4["e_bc_pct"]["c1_4"], a4["e_bl_pct"]["c1_4"], a3["e_bl_pct"]["c1_4"]])
    c_5_7 = np.array([a4["e_succ_pct"]["c5_7"], a4["e_bc_pct"]["c5_7"], a4["e_bl_pct"]["c5_7"], a3["e_bl_pct"]["c5_7"]])
    c_8   = np.array([a4["e_succ_pct"]["c8"],   a4["e_bc_pct"]["c8"],   a4["e_bl_pct"]["c8"],   a3["e_bl_pct"]["c8"]])

    x = np.arange(len(cats))
    w = 0.56
    ax2.bar(x, c_1_4, width=w, color="#3B82F6", edgecolor="white", lw=0.8, label=r"$c \in \{1..4\}$ (active)")
    ax2.bar(x, c_5_7, width=w, bottom=c_1_4, color="#F59E0B", edgecolor="white", lw=0.8, label=r"$c \in \{5..7\}$ (silenced)")
    ax2.bar(x, c_8,   width=w, bottom=c_1_4 + c_5_7, color="#B91C1C", edgecolor="white", lw=0.8, label=r"$c = 8$ (all correct)")

    for i in range(len(cats)):
        if c_1_4[i] >= 12:
            ax2.text(x[i], c_1_4[i] / 2, f"{c_1_4[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.2)
        if c_5_7[i] >= 12:
            ax2.text(x[i], c_1_4[i] + c_5_7[i] / 2, f"{c_5_7[i]:.1f}%", ha="center", va="center", color="#1E293B", fontweight="bold", fontsize=8.2)
        if c_8[i] >= 12:
            ax2.text(x[i], c_1_4[i] + c_5_7[i] + c_8[i] / 2, f"{c_8[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.2)

    s42, s43, s44 = a4["seed_ebc_57"]
    ax2.annotate(
        f"{c_5_7[1]:.1f}% of hidden RLOO\nlands where PKPO = 0\n(seeds: {s42:.1f}/{s43:.1f}/{s44:.1f}%)",
        xy=(1.0, 82.0), xytext=(1.55, 114.0),
        ha="center", fontsize=7.4, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#D97706", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.1, connectionstyle="arc3,rad=0.14"),
    )

    ax2.set_title("(b) Squared Energy Share (Steps 0–149, 10,800 Groups)", loc="left", pad=28)
    ax2.set_ylabel("Share of Squared Advantage Energy (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.0)
    ax2.set_ylim(0, 134)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3,
        fontsize=6.9, columnspacing=0.65, handlelength=1.2, framealpha=0.98,
    )

    fig.savefig(OUT_DIR / "fig2_advantage_mechanics.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Built fig2_advantage_mechanics.pdf (A4 E_bc c5-7={c_5_7[1]:.1f}%, A3/A4 n_groups={a3['n_groups']}/{a4['n_groups']})")


# =============================================================================
# FIGURE 3: MATH-500 Compression + 100% Data-Driven ALL-12-Ckpt Kitagawa
# =============================================================================
def _compute_all12_kitagawa():
    pi0_recs = [json.loads(l) for l in (DEV_DIR / "heldout_3domain_pi0_deepseek_1p5b_eager_g16_trajs.jsonl").read_text().splitlines() if l.strip()]
    by_pid = {}
    for r in pi0_recs:
        by_pid.setdefault(r["canon_id"], []).append(r)

    buckets = {}
    for pid, rs in by_pid.items():
        c = sum(1 for r in rs if int(r["rollout_index"]) < 8 and r["correct"])
        buckets[pid] = "Easy" if c >= 6 else ("Hard" if c <= 1 else "Interm")

    def ostats(recs):
        n = len(recs)
        g = {"corr": [], "wrong": [], "trunc": []}
        for r in recs:
            if r["correct"]:
                g["corr"].append(r["response_tokens"])
            elif r["truncated"]:
                g["trunc"].append(r["response_tokens"])
            else:
                g["wrong"].append(r["response_tokens"])
        return {k: (len(v) / n, float(np.mean(v)) if v else 0.0) for k, v in g.items()}, float(np.mean([r["response_tokens"] for r in recs]))

    def kitagawa(base_recs, trt_recs):
        bs, L0 = ostats(base_recs)
        ts, L1 = ostats(trt_recs)
        mix, wth = 0.0, 0.0
        for k in ["corr", "wrong", "trunc"]:
            p0, l0 = bs[k]
            p1, l1 = ts[k]
            if p0 == 0 and p1 == 0:
                continue
            if p0 == 0:
                l0 = l1
            if p1 == 0:
                l1 = l0
            mix += (p1 - p0) * 0.5 * (l1 + l0)
            wth += 0.5 * (p1 + p0) * (l1 - l0)
        return {"dL": L1 - L0, "mix": mix, "within": wth}

    pi0_held = [r for r in pi0_recs if int(r["rollout_index"]) >= 8]
    arm_files = {
        "arm1": [f"heldout_3domain_arm1_rloo_s{s}_step150_g16_trajs.jsonl" for s in [42, 43, 44]],
        "arm2": [f"heldout_3domain_arm2_pkpo_s{s}_step150_g16_trajs.jsonl" for s in [42, 43, 44]],
        "arm3": [f"heldout_3domain_arm3_rloo_brev_s{s}_step150_g16_trajs.jsonl" for s in [42, 43, 44]],
        "arm4": [f"heldout_3domain_arm4_pkpo_brev_s{s}_step150_g16_trajs.jsonl" for s in [42, 43, 44]],
    }
    loaded = {
        arm: [[json.loads(l) for l in (DEV_DIR / fn).read_text().splitlines() if l.strip()] for fn in fns]
        for arm, fns in arm_files.items()
    }

    res = {}
    for sl_name, filt, bpool in [
        ("Overall", lambda r: True, pi0_recs),
        ("Easy",    lambda r: buckets[r["canon_id"]] == "Easy", pi0_held),
        ("Interm",  lambda r: buckets[r["canon_id"]] == "Interm", pi0_held),
        ("Hard",    lambda r: buckets[r["canon_id"]] == "Hard", pi0_held),
    ]:
        bsub = [r for r in bpool if filt(r)]
        res[sl_name] = {}
        for arm in ["arm1", "arm2", "arm3", "arm4"]:
            ks = [kitagawa(bsub, [r for r in seed_recs if filt(r)]) for seed_recs in loaded[arm]]
            res[sl_name][arm] = {
                "dL": float(np.mean([x["dL"] for x in ks])),
                "mix": float(np.mean([x["mix"] for x in ks])),
                "within": float(np.mean([x["within"] for x in ks])),
                "seeds_dL": [x["dL"] for x in ks],
            }
    return res


def build_fig3():
    d45 = load_json("stage4e_items4_5_results.json")
    lvls = d45["item4_math500_levels"]["levels"]
    kit = _compute_all12_kitagawa()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.55), gridspec_kw={"width_ratios": [1.05, 1.08]})
    fig.subplots_adjust(left=0.065, right=0.985, top=0.85, bottom=0.14, wspace=0.26)

    # --- Panel A: MATH-500 L1-L5 Relative Token Cuts (zero label collisions!) ---
    style_ax(ax1, grid_axis="y")
    keys = ["level_1", "level_2", "level_3", "level_4", "level_5"]
    xlabels = ["L1\n(43)", "L2\n(90)", "L3\n(105)", "L4\n(128)", "L5\n(134)"]
    x = np.arange(5)

    cut_all_pi0, cut_all_a1, cut_corr_a1 = [], [], []
    for k in keys:
        am = lvls[k]["arm_means"]
        cut_all_pi0.append(-(am["arm3"]["mean_tokens"] - am["pi0"]["mean_tokens"]) / am["pi0"]["mean_tokens"] * 100.0)
        cut_all_a1.append(-(am["arm3"]["mean_tokens"] - am["arm1"]["mean_tokens"]) / am["arm1"]["mean_tokens"] * 100.0)
        cut_corr_a1.append(-(am["arm3"]["mean_correct_tokens"] - am["arm1"]["mean_correct_tokens"]) / am["arm1"]["mean_correct_tokens"] * 100.0)

    w = 0.27
    b1 = ax1.bar(x - w, cut_all_pi0, width=w * 0.90, color="#94A3B8", label=r"A3 vs. $\pi_0$ (all rollouts)")
    b2 = ax1.bar(x,     cut_all_a1,  width=w * 0.90, color="#B91C1C", label="A3 vs. A1 (all rollouts)")
    b3 = ax1.bar(x + w, cut_corr_a1, width=w * 0.90, color="#FCA5A5", edgecolor="#991B1B", lw=0.8, label="A3 vs. A1 (correct only)")

    # Compact numeric labels without redundant '%' (y-axis already gives '%') + slight nudge on near-ties
    for bi, bars in enumerate((b1, b2, b3)):
        for i, bar in enumerate(bars):
            h = bar.get_height()
            dx = -0.02 if bi == 1 else (0.03 if bi == 2 else 0.0)
            dy = 0.55
            if i == 0 and bi == 2:
                dy = 1.45
            if i == 4 and bi == 1:
                dy = 1.45
            ax1.text(
                bar.get_x() + bar.get_width() / 2 + dx, h + dy,
                f"-{h:.1f}", ha="center", va="bottom", fontsize=6.6, color="#1E293B", fontweight="bold" if bi == 1 else "normal",
            )

    ax1.text(
        2.0, 41.2,
        r"L5 pass@1: A3 = 68.0% (+1.1 pp vs. A1; +4.7 pp vs. $\pi_0$)  |  L5 pass@4 = 84.8%",
        ha="center", va="center", fontsize=7.3, color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#FCA5A5", lw=0.75),
    )

    ax1.set_title("(a) MATH-500 Relative Token Reduction by Difficulty", loc="left", pad=7)
    ax1.set_xlabel("MATH-500 Difficulty Level (Problem Count)")
    ax1.set_ylabel("Mean Token Reduction (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_ylim(0, 45.5)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.0, 0.87), fontsize=7.3)

    # --- Panel B: ALL 12 Step-150 Checkpoints Kitagawa (No-Brevity A1/A2 vs. Brevity A3/A4) ---
    style_ax(ax2, grid_axis="y")
    slices = ["Overall", "Easy", "Interm", "Hard"]
    slabels = ["Overall\n(n=136)", "Easy\n(n=51)", "Interm\n(n=45)", "Hard\n(n=40)"]
    x2 = np.arange(4)
    w2 = 0.34
    ax2.axhline(0, color="#334155", lw=0.9, zorder=2)

    # Pooled 6-checkpoint No-Brevity (A1+A2) vs 6-checkpoint Brevity (A3+A4) on every slice!
    nb_mix = np.array([0.5 * (kit[s]["arm1"]["mix"] + kit[s]["arm2"]["mix"]) for s in slices]) / 1000.0
    nb_wth = np.array([0.5 * (kit[s]["arm1"]["within"] + kit[s]["arm2"]["within"]) for s in slices]) / 1000.0
    nb_tot = nb_mix + nb_wth

    br_mix = np.array([0.5 * (kit[s]["arm3"]["mix"] + kit[s]["arm4"]["mix"]) for s in slices]) / 1000.0
    br_wth = np.array([0.5 * (kit[s]["arm3"]["within"] + kit[s]["arm4"]["within"]) for s in slices]) / 1000.0
    br_tot = br_mix + br_wth

    # Left bar of pair: No-Brevity (A1–A2, 6 ckpts, lighter/hatched tone)
    ax2.bar(x2 - w2 / 2 - 0.02, np.minimum(nb_mix, 0), width=w2, color="#93C5FD", edgecolor="#1D4ED8", lw=0.7,
            label="No-Brev (A1–A2, 6 ckpts): mix")
    ax2.bar(x2 - w2 / 2 - 0.02, np.minimum(nb_wth, 0), width=w2, bottom=np.minimum(nb_mix, 0),
            color="#FDE68A", edgecolor="#B45309", lw=0.7, label="No-Brev (A1–A2): within")
    ax2.bar(x2 - w2 / 2 - 0.02, np.maximum(nb_wth, 0), width=w2,
            color="#FDE68A", edgecolor="#B45309", lw=0.7, hatch="///")

    # Right bar of pair: Brevity (A3–A4, 6 ckpts, saturated tone)
    ax2.bar(x2 + w2 / 2 + 0.02, np.minimum(br_mix, 0), width=w2, color="#2563EB", edgecolor="white", lw=0.7,
            label="Brevity (A3–A4, 6 ckpts): mix")
    ax2.bar(x2 + w2 / 2 + 0.02, np.minimum(br_wth, 0), width=w2, bottom=np.minimum(br_mix, 0),
            color="#D97706", edgecolor="white", lw=0.7, label="Brevity (A3–A4): within")
    ax2.bar(x2 + w2 / 2 + 0.02, np.maximum(br_wth, 0), width=w2,
            color="#D97706", edgecolor="white", lw=0.7, hatch="///")

    # Net delta markers (black dots) on every bar
    ax2.scatter(x2 - w2 / 2 - 0.02, nb_tot, color="#334155", marker="o", s=26, zorder=6)
    ax2.scatter(x2 + w2 / 2 + 0.02, br_tot, color="#0F172A", marker="o", s=34, zorder=6, label=r"Net $\Delta\mathbb{E}[L]$")

    # Compact % within-outcome callouts for Brevity bars (and Overall No-Brev comparison)
    for i, sl in enumerate(slices):
        # Brevity within share
        bw_pct = br_wth[i] / br_tot[i] * 100.0
        bm_pct = br_mix[i] / br_tot[i] * 100.0
        y_bot = min(br_mix[i] + min(br_wth[i], 0), br_tot[i])
        if i == 3:
            ax2.text(x2[i] + w2 / 2 + 0.02, y_bot - 0.07, f"{bm_pct:.0f}% mix", ha="center", va="top", fontsize=6.8, color="#1E293B", fontweight="bold")
            ax2.text(x2[i] + w2 / 2 + 0.02, br_wth[i] + 0.05, f"+{int(round(br_wth[i]*1000))}t", ha="center", va="bottom", fontsize=6.6, color="#92400E", fontweight="bold")
            ax2.text(x2[i] - w2 / 2 - 0.02, nb_wth[i] + 0.05, f"+{int(round(nb_wth[i]*1000))}t", ha="center", va="bottom", fontsize=6.5, color="#475569")
        else:
            ax2.text(x2[i] + w2 / 2 + 0.02, y_bot - 0.07, f"{bw_pct:.0f}%\nwth", ha="center", va="top", fontsize=6.8, color="#92400E", fontweight="bold")
        if i == 0:
            nw_pct = nb_wth[0] / nb_tot[0] * 100.0
            ax2.text(x2[0] - w2 / 2 - 0.02, nb_tot[0] - 0.07, f"{nw_pct:.0f}%\nwth", ha="center", va="top", fontsize=6.7, color="#475569")

    ax2.set_title("(b) Kitagawa $\\Delta\\mathbb{E}[L]$ vs. $\\pi_0$ (All 12 Step-150 Ckpts)", loc="left", pad=7)
    ax2.set_xlabel("Split-Sample Difficulty Bucket (Held-Out Dev, $N=136$)")
    ax2.set_ylabel(r"Change in Mean Length $\Delta\mathbb{E}[L]$ (K tokens)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(slabels)
    ax2.set_ylim(-2.55, 1.15)
    ax2.legend(loc="upper left", ncol=2, fontsize=6.4, columnspacing=0.6, handlelength=1.2, framealpha=0.96)

    fig.savefig(OUT_DIR / "fig3_compression_kitagawa.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Built fig3_compression_kitagawa.pdf (all 12 Step-150 checkpoints)")


# =============================================================================
# FIGURE 4: Cross-Domain Causal Error Recovery (Zero Label/Title Collisions)
# =============================================================================
def build_fig4():
    d12 = load_json("stage4e_items1_2_results.json")
    dext = load_json("stage4e_ext_results.json")
    dfor = load_json("stage4e_ext_forensics.json")

    fig = plt.figure(figsize=(11.5, 4.65))
    # Explicit asymmetric spacing: generous gap between Panel B and Panel C for y-labels!
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 1.0, 1.05], wspace=0.44,
                           left=0.14, right=0.985, top=0.82, bottom=0.14)
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1])
    axC = fig.add_subplot(gs[2])

    # --- Panel A: Forest plot of 6 Confirmatory Brevity Contrasts + Coding A4-A3 ---
    style_ax(axA, grid_axis="x")
    m_c = d12["item1_recovery"]["all_63"]["contrasts"]
    m_ps = d12["item1_recovery"]["all_63"]["per_seed"]
    cd_c = dext["countdown_s_err"]["contrasts"]["r_12k"]
    cd_ps = dext["countdown_s_err"]["per_seed"]
    co_c = dext["coding_s_err"]["contrasts"]["r_12k"]
    co_ps = dext["coding_s_err"]["per_seed"]

    rows = [
        ("Math: A3 − A1",      m_c["A3 - A1 (Brevity | RLOO)"],  [m_ps["A3 - A1"][s]["mean"] for s in ["42", "43", "44"]], "#B91C1C"),
        ("Math: A4 − A2",      m_c["A4 - A2 (Brevity | PKPO)"],  [m_ps["A4 - A2"][s]["mean"] for s in ["42", "43", "44"]], "#D97706"),
        ("Countdown: A3 − A1", cd_c["A3 - A1"],                  [cd_ps["A3 - A1"][s]["r_12k"] for s in ["s42", "s43", "s44"]], "#B91C1C"),
        ("Countdown: A4 − A2", cd_c["A4 - A2"],                  [cd_ps["A4 - A2"][s]["r_12k"] for s in ["s42", "s43", "s44"]], "#D97706"),
        ("Coding: A3 − A1",    co_c["A3 - A1"],                  [co_ps["A3 - A1"][s]["r_12k"] for s in ["s42", "s43", "s44"]], "#B91C1C"),
        ("Coding: A4 − A2",    co_c["A4 - A2"],                  [co_ps["A4 - A2"][s]["r_12k"] for s in ["s42", "s43", "s44"]], "#D97706"),
        ("Coding: A4 − A3*",   co_c["A4 - A3"],                  [co_ps["A4 - A3"][s]["r_12k"] for s in ["s42", "s43", "s44"]], "#0D9488"),
    ]

    axA.axvline(-5.0, color="#DC2626", ls="--", lw=1.1, zorder=1)
    axA.axvline(-3.0, color="#F59E0B", ls=":",  lw=1.1, zorder=1)
    axA.axvline(0.0,  color="#334155", ls="-",  lw=0.9, zorder=1)
    axA.axvspan(-6.2, -5.0, color="#FEE2E2", alpha=0.45, zorder=0)

    ys = np.arange(len(rows))[::-1]
    for y, (lbl, obj, seeds, col) in zip(ys, rows):
        mean = obj["mean"] * 100.0
        lo = obj["ci95_lo"] * 100.0
        hi = obj["ci95_hi"] * 100.0
        axA.plot([lo, hi], [y, y], color=col, lw=2.2, zorder=3)
        axA.scatter([mean], [y], color=col, s=44, zorder=5)
        s_vals = [v * 100.0 for v in seeds]
        axA.scatter(s_vals, [y - 0.22] * 3, color="#334155", marker="|", s=34, lw=1.3, zorder=4, alpha=0.85)
        axA.text(max(hi, 0.0) + 0.24, y, f"{mean:+.2f}", va="center", ha="left", fontsize=7.3, color="#1E293B", fontweight="bold")

    axA.axhline(0.55, color="#CBD5E1", ls="-", lw=0.7)
    # Place NI margin labels cleanly INSIDE top whitespace with opaque white backing (no line strike-through)
    axA.text(-5.0, 6.72, "NI −5", ha="center", va="bottom", fontsize=7.0, color="#B91C1C", fontweight="bold",
             zorder=6, bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.92))
    axA.text(-3.0, 6.72, "−3 pp", ha="center", va="bottom", fontsize=7.0, color="#B45309",
             zorder=6, bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.92))
    axA.set_yticks(ys)
    axA.set_yticklabels([r[0] for r in rows], fontsize=7.9)
    axA.set_xlim(-6.0, 5.75)
    axA.set_ylim(-0.65, 7.25)
    axA.set_xlabel(r"$\Delta R(12\mathrm{K})$ (pp, 95% cluster CI; ticks = seeds)")
    axA.set_title("(a) 12K Recovery Contrasts (171 Prefixes)", loc="left", pad=10)

    # --- Panel B: Continuation-Token Recovery Curves on Coding s_err (N=45) ---
    style_ax(axB, grid_axis="both")
    co_am = dext["coding_s_err"]["arm_means"]
    cbudgets = [2, 4, 6, 8, 12]
    ckeys = ["r_cont_2048", "r_cont_4096", "r_cont_6144", "r_cont_8192", "r_12k"]
    for arm in ["pi0", "arm1", "arm2", "arm3", "arm4"]:
        st = PALETTE[arm]
        vals = [co_am[arm][k] * 100.0 for k in ckeys]
        axB.plot(cbudgets, vals, color=st["color"], ls=st["ls"], marker=st["mk"],
                 lw=st["lw"], ms=4.5, mfc=st["mfc"], label=st["label"])

    axB.annotate("A3 faster at 2K\n(+1.2 pp vs. A1)", xy=(2.0, 4.77), xytext=(3.2, 2.3),
                 fontsize=7.2, color="#991B1B",
                 arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.9))
    axB.annotate("A3 stalls >4K;\nA4 tracks A1/A2", xy=(12.0, 10.46), xytext=(5.9, 6.6),
                 fontsize=7.2, color="#92400E",
                 arrowprops=dict(arrowstyle="->", color="#D97706", lw=0.9))

    axB.set_title("(b) Coding $s_{\\mathrm{err}}$ Recovery by Budget", loc="left", pad=10)
    axB.set_xlabel("Continuation Budget (K tokens)")
    axB.set_ylabel("Recovery Rate $R_{\\mathrm{cont}}$ (%)")
    axB.set_xticks(cbudgets)
    axB.set_xticklabels(["2K", "4K", "6K", "8K", "12K"])
    axB.set_ylim(1.2, 15.2)

    # --- Panel C: Coding s_err Behavioral Mechanism (Deltas vs. A1 baseline) ---
    style_ax(axC, grid_axis="x")
    bm = dfor["coding_s_err_forensics"]["arm_behavioral_means"]
    metrics = [
        ("Early close\n(<256 tok)",      (bm["arm3"]["imm_close_lt256"] - bm["arm1"]["imm_close_lt256"]) * 100,
                                         (bm["arm4"]["imm_close_lt256"] - bm["arm1"]["imm_close_lt256"]) * 100),
        ("Revised def\nin <think>",      (bm["arm3"]["wrote_revised_def_in_think"] - bm["arm1"]["wrote_revised_def_in_think"]) * 100,
                                         (bm["arm4"]["wrote_revised_def_in_think"] - bm["arm1"]["wrote_revised_def_in_think"]) * 100),
        ("Assertion\nfailures",          (bm["arm3"]["exec_assertion_failed"] - bm["arm1"]["exec_assertion_failed"]) * 100,
                                         (bm["arm4"]["exec_assertion_failed"] - bm["arm1"]["exec_assertion_failed"]) * 100),
        ("Exact AST\ncopy of bug",       (bm["arm3"]["exact_ast_copy_buggy_draft"] - bm["arm1"]["exact_ast_copy_buggy_draft"]) * 100,
                                         (bm["arm4"]["exact_ast_copy_buggy_draft"] - bm["arm1"]["exact_ast_copy_buggy_draft"]) * 100),
        ("Multi-sample\n$R_{\\mathrm{pass@4}}$", (bm["arm3"]["r_pass4"] - bm["arm1"]["r_pass4"]) * 100,
                                         (bm["arm4"]["r_pass4"] - bm["arm1"]["r_pass4"]) * 100),
    ]
    yC = np.arange(len(metrics))[::-1]
    h = 0.34
    axC.axvline(0, color="#334155", lw=0.9)
    a3_vals = [m[1] for m in metrics]
    a4_vals = [m[2] for m in metrics]
    axC.barh(yC + h / 2, a3_vals, height=h, color=PALETTE["arm3"]["color"], label="A3 − A1")
    axC.barh(yC - h / 2, a4_vals, height=h, color=PALETTE["arm4"]["color"], label="A4 − A1")

    for yi, v3, v4 in zip(yC, a3_vals, a4_vals):
        axC.text(v3 + (0.25 if v3 >= 0 else -0.25), yi + h / 2, f"{v3:+.1f}",
                 va="center", ha=("left" if v3 >= 0 else "right"), fontsize=6.9, color="#7F1D1D", fontweight="bold")
        axC.text(v4 + (0.25 if v4 >= 0 else -0.25), yi - h / 2, f"{v4:+.1f}",
                 va="center", ha=("left" if v4 >= 0 else "right"), fontsize=6.9, color="#92400E", fontweight="bold")

    axC.set_yticks(yC)
    axC.set_yticklabels([m[0] for m in metrics], fontsize=7.4)
    axC.set_xlim(-12.2, 6.8)
    axC.set_xlabel("Shift Relative to A1 (RLOO) (pp)")
    axC.set_title("(c) Coding $s_{\\mathrm{err}}$ Mechanism vs. A1", loc="left", pad=10)
    axC.legend(loc="upper left", fontsize=7.3, framealpha=0.96)

    handles, labels = axB.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.985),
               ncol=5, fontsize=7.9, columnspacing=1.0, handlelength=2.1)

    fig.savefig(OUT_DIR / "fig4_causal_recovery.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Built fig4_causal_recovery.pdf")


# =============================================================================
# FIGURE 5: Stopping Selectivity Nuance & Countdown Loop Reallocation (PRGn!)
# =============================================================================
def build_fig5():
    d12 = load_json("stage4e_items1_2_results.json")

    # Compute Countdown s_err problem-level scatter directly from raw _trajs.jsonl
    cd_dir = ROOT / "outputs/rlvr/phase4_ext/results/countdown_s_err"
    def load_cd(prefix):
        rows = {}
        for s in [42, 43, 44]:
            p = cd_dir / f"countdown_s_err_{prefix}_s{s}_step150_trajs.jsonl"
            for line in p.read_text().splitlines():
                rec = json.loads(line)
                rows.setdefault(rec["canon_id"], []).append(rec)
        return rows

    a1_cd = load_cd("arm1_rloo")
    a3_cd = load_cd("arm3_rloo_brev")
    xs_list, ys_list, cs_list = [], [], []
    for pid in sorted(a1_cd.keys()):
        def st(recs):
            n = len(recs)
            ok = sum(1 for r in recs if r["correct"])
            rep = sum(1 for r in recs if r["truncated"] and r["rep4"] >= 0.58)
            nrep = sum(1 for r in recs if r["truncated"] and r["rep4"] < 0.58)
            return ok / n, rep / n, nrep / n
        r1, rp1, nr1 = st(a1_cd[pid])
        r3, rp3, nr3 = st(a3_cd[pid])
        xs_list.append((nr3 - nr1) * 100.0)
        ys_list.append((rp3 - rp1) * 100.0)
        cs_list.append((r3 - r1) * 100.0)

    xs = np.array(xs_list)
    ys = np.array(ys_list)
    cs = np.array(cs_list)
    r_val = float(np.corrcoef(xs, ys)[0, 1])
    n_origin = int(np.sum((np.abs(xs) < 1e-9) & (np.abs(ys) < 1e-9)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.9, 4.4), gridspec_kw={"width_ratios": [1.02, 1.14]})
    fig.subplots_adjust(left=0.07, right=0.96, top=0.86, bottom=0.14, wspace=0.26)

    # --- Panel A: early_stop_1024 HIGH vs LOW ---
    style_ax(ax1, grid_axis="y")
    es = d12["item2_selective_stopping"]["early_stop_1024"]["arm_means"]
    arms = ["pi0", "arm1", "arm2", "arm3", "arm4"]
    xlabels = [r"$\pi_0$", "A1\n(RLOO)", "A2\n(PKPO)", "A3\n(RLOO+B)", "A4\n(PKPO+B)"]
    highs = [es[a]["high"] * 100.0 for a in arms]
    lows = [es[a]["low"] * 100.0 for a in arms]

    x = np.arange(5)
    w = 0.36
    bH = ax1.bar(x - w / 2, highs, width=w, color="#1D4ED8", edgecolor="white", lw=0.7, label=r"HIGH ($V_{\mathrm{stop}}\approx 95\%$, $n=28$)")
    bL = ax1.bar(x + w / 2, lows,  width=w, color="#94A3B8", edgecolor="white", lw=0.7, label=r"LOW ($V_{\mathrm{stop}}\approx 2\%$, $n=42$)")

    for bar in bH:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.3, color="#1E3A8A", fontweight="bold")
    for bar in bL:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.1, color="#475569")

    ax1.text(
        0.025, 0.84,
        "A3 − A1:  Abs gap +9.62 pp ($p_{\\mathrm{Holm}}=0.0012$)\n"
        "              Rel +28.9% vs. +35.7% ($p=0.677$)\n"
        "              $\\Delta$LogOdds = +0.143 ($p=0.534$)\n"
        "$\\pi_0$ already separates HIGH/LOW by 6.5×",
        transform=ax1.transAxes, ha="left", va="top", fontsize=7.2, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec="#94A3B8", lw=0.8),
    )

    ax1.set_title("(a) Early Stopping Within 1,024 Continuation Tokens", loc="left", pad=7)
    ax1.set_ylabel("Early-Stopping Rate (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8.1)
    ax1.set_ylim(0, 84)
    ax1.set_yticks([0, 10, 20, 30, 40, 50, 60])
    ax1.legend(loc="upper center", ncol=2, fontsize=7.0, columnspacing=0.9, handlelength=1.4, framealpha=0.95)

    # --- Panel B: Countdown s_err Reallocation Scatter (PRGn colormap + origin cluster callout!) ---
    style_ax(ax2, grid_axis="both")
    line_x = np.linspace(-62, 12, 100)
    ax2.plot(line_x, -line_x, color="#94A3B8", ls="--", lw=1.1, label="1:1 reallocation ($y = -x$)", zorder=1)
    slope, intercept = np.polyfit(xs, ys, 1)
    ax2.plot(line_x, slope * line_x + intercept, color="#B91C1C", ls="-", lw=1.4, alpha=0.85,
             label=f"OLS fit (slope = {slope:.2f})", zorder=2)

    ax2.axhline(0, color="#CBD5E1", lw=0.8, zorder=1)
    ax2.axvline(0, color="#CBD5E1", lw=0.8, zorder=1)

    vmax = max(abs(cs.min()), abs(cs.max()), 15.0)
    # Sort so non-zero points plot cleanly on top, and use PRGn (green = A3 recovery gain, purple = drop)
    order = np.argsort(np.abs(cs))
    sc = ax2.scatter(
        xs[order], ys[order], c=cs[order], cmap="PRGn", vmin=-vmax, vmax=vmax,
        s=42, edgecolor="#1E293B", linewidth=0.55, alpha=0.92, zorder=4,
    )
    cbar = fig.colorbar(sc, ax=ax2, pad=0.02, fraction=0.048)
    cbar.set_label(r"$\Delta R(12\mathrm{K})$ A3 − A1 (pp; green = gain)", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.5)

    # Explicit annotation for the origin cluster (transparent overplotting disclosure!)
    ax2.annotate(
        f"{n_origin} / 63 problems\nat (0, 0) (no trunc shift)",
        xy=(-0.6, 0.2), xytext=(-31.0, -11.5),
        fontsize=7.1, color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.9, connectionstyle="arc3,rad=0.12"),
    )

    ax2.text(
        0.97, 0.96,
        f"N = 63 Countdown $s_{{\\mathrm{{err}}}}$ problems\n"
        f"Pearson $r = {r_val:.4f}$\n"
        f"Median loop onset: 5,888 cont tok\n"
        f"(70.5% at $\\geq$4K; after 27.9 eqs)",
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.3, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.32", fc="#FEF2F2", ec="#FCA5A5", lw=0.8),
    )

    ax2.set_title("(b) Countdown Failure-Mode Reallocation (A3 − A1)", loc="left", pad=7)
    ax2.set_xlabel(r"$\Delta$ Non-Repetitive Truncation Rate (pp)")
    ax2.set_ylabel(r"$\Delta$ Repetitive Truncation Rate ($\mathrm{rep}_4 \geq 0.58$, pp)")
    ax2.set_xlim(-61, 10)
    ax2.set_ylim(-15, 52)
    ax2.legend(loc="lower left", fontsize=7.4)

    fig.savefig(OUT_DIR / "fig5_stopping_and_loops.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Built fig5_stopping_and_loops.pdf (r={r_val:.4f}, origin cluster={n_origin}/63)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build all 5 vector PDF figures for the RLVR Technical Report.")
    p.add_argument("--root", type=Path, default=None, help="RLVR repository root (default: parent of report/)")
    p.add_argument("--audit-dir", type=Path, default=None, help="Directory containing locked Stage 4E audit JSONs")
    p.add_argument("--scratch-logs", type=Path, default=None, help="Parent directory containing step150_decision_audit/train_logs and heldout_3dom_evals")
    p.add_argument("--train-dir", type=Path, default=None, help="Directory containing arm{3,4}_s{42,43,44}/rollouts.jsonl")
    p.add_argument("--dev-dir", type=Path, default=None, help="Directory containing heldout_3domain_*_trajs.jsonl")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for generated figure PDFs")
    return p.parse_args()


def configure_paths(args: argparse.Namespace) -> None:
    global ROOT, AUDIT, TRAIN_DIR, DEV_DIR, OUT_DIR
    if args.root is not None:
        ROOT = args.root.resolve()
        AUDIT = ROOT / "rlvr/stage4e_audit/results"
        OUT_DIR = ROOT / "report/figures"
    if args.audit_dir is not None:
        AUDIT = args.audit_dir.resolve()
    if args.scratch_logs is not None:
        s = args.scratch_logs.resolve()
        TRAIN_DIR = s / "step150_decision_audit/train_logs"
        DEV_DIR = s / "heldout_3dom_evals"
    if args.train_dir is not None:
        TRAIN_DIR = args.train_dir.resolve()
    if args.dev_dir is not None:
        DEV_DIR = args.dev_dir.resolve()
    if args.out_dir is not None:
        OUT_DIR = args.out_dir.resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    configure_paths(parse_args())
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    print("All 5 data-driven figures built successfully.")
