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
