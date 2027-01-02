# What Correct-Only Brevity Actually Does in RLVR

Code, locked evaluation summaries, confirmatory statistical audit scripts, and technical report for our controlled 2×2 BF16 full-fine-tuning study of correct-only brevity in reinforcement learning with verifiable rewards (RLVR) on `DeepSeek-R1-Distill-Qwen-1.5B`.

- **Technical Report (13-page PDF):** [`report/RLVR_Brevity_Technical_Report.pdf`](report/RLVR_Brevity_Technical_Report.pdf)

## Research Motivation and Experimental Design

Can a reasoning model learn to spend fewer tokens on problems it already knows how to solve while retaining the ability to reason longer, verify its work, and recover from mistakes when necessary?

Before training, I characterized the starting checkpoint's reasoning behavior, evaluated candidate training distributions, and investigated how the reward objectives interacted with model-relative problem difficulty.

Three observations informed the experimental design:

- **Reasoning requirements varied sharply with difficulty.** In an exploratory MATH pilot on `DeepSeek-R1-Distill-Qwen-1.5B` (10 problems per level), forced-stop accuracy at 1,024 tokens was 91.2% on Level 1 problems and 18.8% on Level 5 problems (96.2% vs. 53.8% at 4K), with 43.1% vs. 24.1% of correct-trace tokens spent after the earliest correct answer. Mid-trace continuation value also reversed sign between 2K (-10.3 pp) and 12K (+20.0 pp), motivating evaluation across both difficulty strata and inference budgets.
- **Equal sampling produced unequal optimization signals.** Under an equally weighted three-domain pilot mixture (math, coding, and combined 3-/4-number Countdown), Countdown accounted for 47.4% of absolute RLOO advantage magnitude (36.6% under PKPO) and amplified the relative brevity-to-PKPO weighting (`1.46×` vs. `0.84×–0.86×` in math and coding). This motivated restricting training to four-number Countdown.
- **Dataset, verifier, and decoding quality affected available supervision.** Candidate checkpoints, datasets, and decoding settings were screened before training: 27/144 raw KodCode pilot candidates failed their own reference tests under the execution environment (leading to full reference-test pre-verification), Knights & Knaves was excluded (4.2% pass@1, 43.8% truncation), 662 DeepScaleR and 115 EvalPlus overlaps were decontaminated, and exact on-policy decoding was locked at `T=0.80, top_p=1.00` after `T=1.00` produced 27.0% CJK drift.

These observations motivated a controlled 2×2 experiment isolating the effects of the success objective and a correct-only brevity reward across three paired seeds, followed by behavioral and optimization-level analysis (full qualification records in Appendix A of the report and `rlvr/stage4e_audit/qualification/`).

## Summary of Findings

Crossing exact zero-sum leave-one-out Pass@k Policy Optimization (PKPO, `k=4`) against RLOO (`k=1`) with and without a bounded correct-only length bonus (`b_i = r_i * (1 - clip(L_i / L_max, 0, 1))`) inside an unclipped, unnormalized on-policy trainer (3 paired seeds, 12 trained checkpoints plus base π₀, 145,600 evaluation rollouts):

1. **Exact orthogonal split and the Hidden RLOO Leak.** Unconditional leave-one-out centering of `b_i` splits orthogonally into a pure length contrast (identically zero whenever `c <= 1`) plus a hidden RLOO correctness term scaled by the group mean brevity score. Under PKPO (`G=8, k=4`), 49.7% of that hidden RLOO squared advantage energy lands inside PKPO's silenced `c in {5, 6, 7}` band, corroborated directly in 1.78B-parameter weight space (`cos(g_succ, g_brev_corr) = +0.950` in RLOO+Brev vs. `+0.504` in PKPO+Brev).
2. **Easy-over-hard compression and matched-token scaling.** Without difficulty gating, static brevity cuts MATH-500 tokens more on Levels 1–2 (-33.3% vs. π₀) than Levels 4–5 (-26.1%) while raising Level 5 pass@1 to 68.0%. Under matched-total-token sequential replay, RLOO+Brev ranks numerically first in 25/25 cells across MATH-500, Fresh Countdown, untouched OOD Physics, and held-out dev (statistically significant in 10/25 early-to-mid cells; directional on Physics), while PKPO+Brev pulls directionally ahead only at high budgets on external HumanEval+.
3. **Domain-specific causal error recovery.** Across 171 frozen non-repetitive active-error prefixes (`s_err`), all 6 brevity contrasts clear -5.0 pp non-inferiority: math recovery is preserved (and faster at 2K tokens), Countdown improves under RLOO+Brev (+2.65 pp, Holm p = 0.001), and coding shows a consistent directional dip under RLOO+Brev across all 3 seeds (-2.13 pp, Holm p = 0.449) linked by AST forensics to premature post-diagnosis `</think>` termination, directionally offset across all 3 seeds by PKPO+Brev (+1.81 pp, unadjusted p = 0.041, Holm p = 0.365 / 0.284).
4. **Two diagnostic traps.** Apparent selective stopping on absolute percentage points (+9.62 pp) disappears under relative (p = 0.68) and log-odds (p = 0.53) scaling once accounting for π₀'s 6.5× separation; Countdown's repetitive truncation spike (+15.0 pp) is a late-onset 1:1 reallocation from baseline wandering (r = -0.9032, median onset 5,888 continuation tokens) absent in math, coding, and physics.

## Repository Structure

```text
.
├── report/
│   ├── RLVR_Brevity_Technical_Report.pdf   # 13-page technical report
│   ├── build_figures.py                    # Programmatic vector figure generator
│   └── figures/                            # Vector PDF figures (Figs. 1-5)
├── rlvr/
│   ├── advantages.py                       # Zero-sum LOO PKPO, RLOO, orthogonal brevity decomposition
│   ├── rlvr_trainer.py                     # Unclipped, unnormalized on-policy BF16 trainer + gradient probes
│   ├── rollout_engine.py                   # vLLM rollout client with log-prob parity logging
│   ├── train.py                            # 4-arm 3-seed training entrypoint
│   ├── train_data.py                       # 3-domain decontaminated training manifest builder
│   ├── verifier.py                         # Symbolic math verifier
│   ├── verifiers_cross_domain.py           # Countdown exact rational + isolated Python unit-test verifier
│   ├── physics_eval.py                     # SI-canonical symbolic/numerical physics grader (v1.1)
│   ├── phase4_eval.py                      # MATH-500, Countdown, Physics, and Math microscope evaluators
│   ├── phase4_ext.py                       # Countdown/Coding s_err and HumanEval+ evaluators
│   ├── _utils/                             # Standalone text, grading, loss, stop-token, and telemetry helpers
│   └── stage4e_audit/
│       ├── qualification/                  # Pre-training behavioral, domain-weighting, and manifest audits
│       ├── results/                        # Locked evaluation, bootstrap, and forensics JSON summaries
│       └── scripts/                        # Confirmatory bootstrap, Holm-Bonferroni, and zero-GPU forensics
└── tests/
    ├── test_rlvr_train.py                  # Advantage algebra, orthogonality, trainer, and gradient-probe tests
    ├── test_phase4_eval.py                 # Physics grader, manifest, and Phase 4 evaluation round-trip tests
    └── test_phase4_ext.py                  # Countdown/Coding s_err and HumanEval+ verifier tests
```

## Quick Verification

Install the package in editable mode and run the unit test suite (CPU-only, no model weights required):

```bash
pip install -e ".[dev]"
pytest
```

## Reproducing Figures and Statistical Audits

All numbers in the report come directly from the locked JSON artifacts under `rlvr/stage4e_audit/results/` plus raw training/dev trajectories. To regenerate figures once raw logs are placed under `outputs/rlvr/` (or pointed to via `RLVR_SCRATCH_LOGS`):

```bash
python report/build_figures.py --root . --out-dir report/figures
```

For full training and evaluation runs (single-GPU BF16, tested with `torch==2.10.0` and `vllm==0.18.1`), install `requirements.txt` and run `python -m rlvr.train --help`.

*Note on audit script determinism:* The locked JSON artifacts in `rlvr/stage4e_audit/results/` are the canonical evaluation outputs reported in the paper. Re-running `stage4e_ext_audit.py` or `stage4e_items4_5.py` without pinning `PYTHONHASHSEED` may shift Monte Carlo permutation p-values by ±1–2 MC standard errors (≈ 0.002 at B = 10,000).

## License

MIT — see [`LICENSE`](LICENSE).
