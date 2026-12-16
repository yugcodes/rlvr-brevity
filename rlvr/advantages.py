"""Offline RLOO and Pass@k advantage estimators (zero gradient application).

Implements:
1. RLOO: A_i = r_i - mean(sibling_rewards)
2. Candidate Pass@k estimator (E0-A Section 4):
       F_{-i} = count of incorrect sibling rollouts
       A_i = k * comb(F_{-i}, k - 1) / comb(G - 1, k - 1) * (r_i - mean(sibling_rewards))
   Explicitly labeled as a candidate Pass@k estimator, not a claim of exact
   equivalence to published PKPO.
3. Exact zero-sum Walder & Karkhanis (arXiv:2505.15201) LOO PKPO estimator
   (logged alongside the candidate estimator for variance/zero-sum comparison):
       A_i = G * (rho(G, c, k) - rho(G - 1, c - r_i, k))
"""
from __future__ import annotations

import math
from collections.abc import Sequence


def safe_comb(n: int, k: int) -> int:
    """Binomial coefficient returning 0 for infeasible (n, k) arguments."""
    if k < 0 or n < 0 or k > n:
        return 0
    return math.comb(n, k)


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    """Standard unbiased combinatorial Pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not (0 <= c <= n):
        raise ValueError(f"c must be in [0, {n}], got {c}")
    if not (1 <= k <= n):
        raise ValueError(f"k must be in [1, {n}], got {k}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _validate_binary_rewards(rewards: Sequence[float | int | bool]) -> list[int]:
    if len(rewards) < 2:
        raise ValueError(f"group size G must be >= 2, got {len(rewards)}")
    out: list[int] = []
    for r in rewards:
        if isinstance(r, bool):
            out.append(int(r))
        elif r in (0, 1, 0.0, 1.0):
            out.append(int(r))
        else:
            raise ValueError(f"rewards must be binary {{0, 1}}, got {r!r}")
    return out


def compute_rloo_advantages(rewards: Sequence[float | int | bool]) -> list[float]:
    """Leave-One-Out REINFORCE (RLOO): A_i = r_i - mean(sibling_rewards)."""
    rs = _validate_binary_rewards(rewards)
    g = len(rs)
    total = sum(rs)
    denom = float(g - 1)
    return [float(r) - (total - r) / denom for r in rs]


def compute_candidate_pkpo_advantages(
    rewards: Sequence[float | int | bool],
    k: int = 4,
) -> list[float]:
    """E0-A Section 4 candidate Pass@k advantage estimator.

    F_minus_i = number of incorrect sibling rollouts = (G - 1) - (c - r_i).
    A_i = k * C(F_minus_i, k - 1) / C(G - 1, k - 1) * (r_i - mean(sibling_rewards)).
    """
    rs = _validate_binary_rewards(rewards)
    g = len(rs)
    if not (1 <= k <= g):
        raise ValueError(f"k must be in [1, {g}], got {k}")
    c = sum(rs)
    denom_comb = safe_comb(g - 1, k - 1)
    if denom_comb == 0:
        return [0.0] * g
    sib_denom = float(g - 1)
    advs: list[float] = []
    for r in rs:
        c_minus_i = c - r
        f_minus_i = (g - 1) - c_minus_i
        weight = float(k) * safe_comb(f_minus_i, k - 1) / float(denom_comb)
        rloo_i = float(r) - c_minus_i / sib_denom
        advs.append(weight * rloo_i)
    return advs


def compute_zerosum_pkpo_advantages(
    rewards: Sequence[float | int | bool],
    k: int = 4,
) -> list[float]:
    """Exact zero-sum LOO PKPO estimator (Walder & Karkhanis, arXiv:2505.15201).

    Requires 1 <= k <= G - 1. Reduces identically to RLOO at k = 1, is strictly
    zero-sum across every group (sum_i A_i == 0), and vanishes for c >= G - k + 1.
    """
    rs = _validate_binary_rewards(rewards)
    g = len(rs)
    if not (1 <= k <= g - 1):
        raise ValueError(f"zero-sum LOO PKPO requires 1 <= k <= G - 1 ({g - 1}), got {k}")
    c = sum(rs)
    rho_all = pass_at_k_unbiased(g, c, k)
    return [float(g) * (rho_all - pass_at_k_unbiased(g - 1, c - r, k)) for r in rs]


def summarize_advantage_vector(advs: Sequence[float], tol: float = 1e-12) -> dict[str, float]:
    """Summary statistics over a flat vector of offline advantages."""
    n = len(advs)
    if n == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "mean_abs": 0.0,
            "rms": 0.0,
            "variance": 0.0,
            "pos_frac": 0.0,
            "neg_frac": 0.0,
            "zero_frac": 0.0,
        }
    mean_v = sum(advs) / n
    mean_abs = sum(abs(a) for a in advs) / n
    rms = math.sqrt(sum(a * a for a in advs) / n)
    var = sum((a - mean_v) ** 2 for a in advs) / n
    pos = sum(1 for a in advs if a > tol)
    neg = sum(1 for a in advs if a < -tol)
    zero = n - pos - neg
    return {
        "count": n,
        "mean": mean_v,
        "mean_abs": mean_abs,
        "rms": rms,
        "variance": var,
        "pos_frac": pos / n,
        "neg_frac": neg / n,
        "zero_frac": zero / n,
    }


RLVR_ARMS: tuple[str, ...] = (
    "arm1_rloo",
    "arm2_pkpo",
    "arm3_rloo_brevity",
    "arm4_pkpo_brevity",
)


def compute_brevity_bonuses(
    rewards: Sequence[float | int | bool],
    lengths: Sequence[int],
    max_length: int,
) -> list[float]:
    """Bounded, decreasing correct-only brevity bonus: b_i = r_i * (1 - clip(L_i / L_max, 0, 1)).

    Incorrect rollouts always receive 0.0 (zero length penalty on wrong responses).
    Correct rollouts receive a bounded bonus in [0.0, 1.0].
    """
    rs = _validate_binary_rewards(rewards)
    if len(lengths) != len(rs):
        raise ValueError(f"lengths ({len(lengths)}) must match rewards ({len(rs)})")
    if int(max_length) <= 0:
        raise ValueError(f"max_length must be positive, got {max_length}")
    denom = float(max_length)
    out: list[float] = []
    for r, length in zip(rs, lengths, strict=True):
        if int(length) < 0:
            raise ValueError(f"response length must be non-negative, got {length}")
        if r == 0:
            out.append(0.0)
        else:
            frac = min(max(float(length) / denom, 0.0), 1.0)
            out.append(1.0 - frac)
    return out


def compute_brevity_advantages(
    rewards: Sequence[float | int | bool],
    lengths: Sequence[int],
    max_length: int,
) -> list[float]:
    """Exact unbiased zero-sum Leave-One-Out brevity advantages.

    A_i^{brev} = b_i - mean_{j != i}(b_j), where b_i = r_i * (1 - clip(L_i / L_max, 0, 1)).
    Strictly unbiased for nabla_theta E[r(y) f(L_y)] and strictly zero-sum across the group.
    """
    bonuses = compute_brevity_bonuses(rewards, lengths, max_length)
    g = len(bonuses)
    total = sum(bonuses)
    sib_denom = float(g - 1)
    return [b - (total - b) / sib_denom for b in bonuses]


def decompose_brevity_advantages(
    rewards: Sequence[float | int | bool],
    lengths: Sequence[int],
    max_length: int,
) -> dict:
    """Exact algebraic 2-term decomposition of unconditional LOO brevity advantages:

        A_i^{brev} = A_i^{brev,corr} + A_i^{brev,len}
    where:
      - Term 1 (hidden RLOO correctness):  A_i^{brev,corr} = f_bar_c * A_i^{RLOO}
      - Term 2 (pure within-correct len):  A_i^{brev,len}  = (G / (G - 1)) * r_i * (f_i - f_bar_c)
      - f_bar_c = mean of f_i over correct rollouts (0.0 when c == 0).

    Both terms are individually strictly zero-sum and sum identically to A_i^{brev}.
    """
    rs = _validate_binary_rewards(rewards)
    bonuses = compute_brevity_bonuses(rs, lengths, max_length)
    g = len(rs)
    c = sum(rs)
    if c == 0:
        zeros = [0.0] * g
        return {
            "mean_correct_bonus": 0.0,
            "brev_corr_advantages": zeros,
            "brev_len_advantages": list(zeros),
        }
    f_bar_c = sum(b for r, b in zip(rs, bonuses, strict=True) if r == 1) / float(c)
    rloo = compute_rloo_advantages(rs)
    brev_corr = [f_bar_c * a_r for a_r in rloo]
    scale = float(g) / float(g - 1)
    brev_len = [scale * (b - f_bar_c) if r == 1 else 0.0 for r, b in zip(rs, bonuses, strict=True)]
    return {
        "mean_correct_bonus": f_bar_c,
        "brev_corr_advantages": brev_corr,
        "brev_len_advantages": brev_len,
    }


def compute_rlvr_group_advantages(
    rewards: Sequence[float | int | bool],
    lengths: Sequence[int],
    *,
    arm: str,
    max_length: int,
    pkpo_k: int = 4,
    brevity_lambda: float = 0.0,
    tol: float = 1e-12,
) -> dict:
    """Compute exact per-rollout RLVR advantages for one of the four frozen factorial arms.

    Unified objective:
        J_{k, lambda}(theta) = E_x[ 1 - (1 - p_theta(x))^k + lambda * E_y[r(y) * f(L_y)] ]
    with exact zero-sum LOO estimators:
        A_i = A_i^{succ}(k) + lambda * A_i^{brev}
            = A_i^{succ}(k) + lambda * (A_i^{brev,corr} + A_i^{brev,len})

    Arms:
      - ``arm1_rloo``: k = 1, lambda = 0
      - ``arm2_pkpo``: k = pkpo_k (default 4), lambda = 0
      - ``arm3_rloo_brevity``: k = 1, lambda = brevity_lambda (> 0)
      - ``arm4_pkpo_brevity``: k = pkpo_k (default 4), lambda = brevity_lambda (> 0)
    """
    if arm not in RLVR_ARMS:
        raise ValueError(f"Unsupported RLVR arm {arm!r}. Expected one of {RLVR_ARMS}")
    rs = _validate_binary_rewards(rewards)
    g = len(rs)
    if len(lengths) != g:
        raise ValueError(f"lengths ({len(lengths)}) must match rewards ({g})")

    use_pkpo = arm in ("arm2_pkpo", "arm4_pkpo_brevity")
    use_brevity = arm in ("arm3_rloo_brevity", "arm4_pkpo_brevity")
    lam = float(brevity_lambda)
    if use_brevity and lam <= 0.0:
        raise ValueError(f"arm={arm!r} requires brevity_lambda > 0, got {lam}")
    if not use_brevity and abs(lam) > tol:
        raise ValueError(f"arm={arm!r} must have brevity_lambda == 0.0, got {lam}")

    eff_k = int(pkpo_k) if use_pkpo else 1
    if eff_k == 1:
        succ_advs = compute_rloo_advantages(rs)
    else:
        succ_advs = compute_zerosum_pkpo_advantages(rs, k=eff_k)

    brev_bonuses = compute_brevity_bonuses(rs, lengths, max_length)
    raw_brev_advs = compute_brevity_advantages(rs, lengths, max_length)
    decomp = decompose_brevity_advantages(rs, lengths, max_length)
    raw_brev_corr = decomp["brev_corr_advantages"]
    raw_brev_len = decomp["brev_len_advantages"]

    scaled_brev_advs = [lam * a for a in raw_brev_advs] if use_brevity else [0.0] * g
    scaled_brev_corr = [lam * a for a in raw_brev_corr] if use_brevity else [0.0] * g
    scaled_brev_len = [lam * a for a in raw_brev_len] if use_brevity else [0.0] * g
    total_advs = [s + b for s, b in zip(succ_advs, scaled_brev_advs, strict=True)]

    c = sum(rs)
    n_correct_neg = sum(1 for r, a in zip(rs, total_advs, strict=True) if r == 1 and a < -tol)
    frac_correct_neg = (n_correct_neg / float(c)) if c > 0 else None

    rms_succ = math.sqrt(sum(a * a for a in succ_advs) / g)
    rms_brev_raw = math.sqrt(sum(a * a for a in raw_brev_advs) / g)
    rms_brev_scaled = math.sqrt(sum(a * a for a in scaled_brev_advs) / g)
    rms_brev_corr_scaled = math.sqrt(sum(a * a for a in scaled_brev_corr) / g)
    rms_brev_len_scaled = math.sqrt(sum(a * a for a in scaled_brev_len) / g)
    rms_total = math.sqrt(sum(a * a for a in total_advs) / g)
    brev_to_succ_ratio = (
        (rms_brev_scaled / rms_succ)
        if rms_succ > tol
        else (float("inf") if rms_brev_scaled > tol else 0.0)
    )

    return {
        "arm": arm,
        "effective_k": eff_k,
        "brevity_lambda": lam if use_brevity else 0.0,
        "group_size": g,
        "group_correct": c,
        "mean_correct_bonus": decomp["mean_correct_bonus"],
        "succ_advantages": succ_advs,
        "brev_bonuses": brev_bonuses,
        "brev_advantages_raw": raw_brev_advs,
        "brev_advantages_scaled": scaled_brev_advs,
        "brev_corr_advantages_scaled": scaled_brev_corr,
        "brev_len_advantages_scaled": scaled_brev_len,
        "total_advantages": total_advs,
        "rms_succ": rms_succ,
        "rms_brev_raw": rms_brev_raw,
        "rms_brev_scaled": rms_brev_scaled,
        "rms_brev_corr_scaled": rms_brev_corr_scaled,
        "rms_brev_len_scaled": rms_brev_len_scaled,
        "rms_total": rms_total,
        "brev_to_succ_rms_ratio": brev_to_succ_ratio,
        "n_correct_neg_total_adv": n_correct_neg,
        "frac_correct_neg_total_adv": frac_correct_neg,
        "informative_succ": any(abs(a) > tol for a in succ_advs),
        "informative_brev": any(abs(a) > tol for a in scaled_brev_advs),
        "informative_total": any(abs(a) > tol for a in total_advs),
    }
