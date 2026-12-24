"""Expense fees, base rate solve and off-balance (W&M ch. 14).

Three ways to find the base rate that hits the target average premium once
rate differentials change, from most to least exact:

1. Re-rate the in-force book with the proposed plan (extension of exposures).
   :func:`base_rate_from_seed` is W&M's closed form; :func:`solve_base_rate`
   re-rates with the full rater, so minimum premiums and step rounding are
   honored exactly.
2. Approximated average rate differential (:func:`approximated_average_differential`).
3. Approximated change in average rate differential, i.e. the off-balance
   factor (``implementation.average_differential_change`` /
   ``implementation.offbalance_factor`` / ``implementation.proposed_base_rate``).
   This is the average-factor fallback when no in-force listing is available.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from ..audit import Selection, value_of
from ..implementation import weighted_average
from .rating_plan import Policy, RatingPlan, rate_book


def expense_fee(
    fixed_expense_per_exposure: float,
    variable_expense: float | Selection,
    profit: float | Selection,
) -> float:
    """A_P = E_F / (1 - V - Q_T) (W&M Table 14.2).

    The fee carries its own share of variable expense and profit.
    """
    return fixed_expense_per_exposure / (1.0 - value_of(variable_expense) - value_of(profit))


def fixed_expense_from_ratio(fixed_expense_ratio: float, projected_average_premium: float) -> float:
    """Average fixed expense per exposure from a premium-based ratio (W&M Table 14.3)."""
    return fixed_expense_ratio * projected_average_premium


def base_rate_no_differential_change(
    current_base_rate: float,
    current_average_premium: float,
    proposed_average_premium: float,
    current_additive: float = 0.0,
    proposed_additive: float = 0.0,
) -> float:
    """B_P = B_C x (P_P - A_P) / (P_C - A_C), differentials unchanged (W&M ch. 14)."""
    return current_base_rate * (proposed_average_premium - proposed_additive) / (
        current_average_premium - current_additive
    )


def base_rate_from_seed(
    seed_base_rate: float,
    average_premium_at_seed: float,
    target_average_premium: float,
    proposed_additive: float = 0.0,
) -> float:
    """Extension of exposures: B_P = B_S x (P_P - A_P) / (P_S - A_P) (W&M Table 14.5)."""
    return seed_base_rate * (target_average_premium - proposed_additive) / (
        average_premium_at_seed - proposed_additive
    )


def target_average_premium(current_average_premium: float, change: float | Selection) -> float:
    """P_P = (1 + Delta) x P_C (loss ratio method target, W&M Table 14.6)."""
    return (1.0 + value_of(change)) * current_average_premium


def approximated_average_differential(
    multiplicative: Sequence[tuple[Sequence[float], Sequence[float]]],
    additive_discounts: Sequence[tuple[Sequence[float], Sequence[float]]] = (),
) -> float:
    """S_P approximated variable by variable (W&M Table 14.7).

    ``multiplicative``: (differentials by level, weights by level) per variable;
    ``additive_discounts``: same for discounts that enter as (1 - D1 - D2).
    S_P = product of weighted-average differentials x (1 - sum of weighted-average discounts).
    Exposure weights ignore correlation between variables; premium at current
    rate level and at base level for the variable reduces that bias.
    """
    s = 1.0
    for diffs, w in multiplicative:
        s *= weighted_average(diffs, w)
    return s * (1.0 - sum(weighted_average(d, w) for d, w in additive_discounts))


def base_rate_from_average_differential(
    target_average_premium: float, proposed_additive: float, average_differential: float
) -> float:
    """B_P = (P_P - A_P) / S_P (W&M ch. 14)."""
    return (target_average_premium - proposed_additive) / average_differential


def premium_weighted_differential_change(
    current: Sequence[float], proposed: Sequence[float], variable_premium: Sequence[float]
) -> float:
    """1 + Delta_S for one variable, weighted by current variable premium (W&M ch. 14).

    sum(R_P / R_C x (P_C - A_C)) / sum(P_C - A_C). Preferred over exposure weights.
    """
    return weighted_average([p / c for p, c in zip(proposed, current)], variable_premium)


# ---- Exact re-rate (extension of exposures with the full rater) -------------

@dataclass(frozen=True)
class RerateResult:
    current_total: float
    proposed_total_before_offset: float  # proposed plan at the current base rate(s)
    target_total: float
    base_factor: float  # multiply every base rate by this
    proposed_total: float  # proposed plan after the base factor
    offbalance: float  # base factor needed for revenue neutrality on variable premium only (info)
    plan: RatingPlan
    iterations: int


def solve_base_rate(
    proposed: RatingPlan,
    policies: Sequence[Policy],
    target_total: float,
    base_decimals: int | None = None,
    tolerance: float = 0.005,
    max_iter: int = 50,
) -> tuple[float, RatingPlan, int]:
    """Find the factor on all base rates so the re-rated book totals ``target_total``.

    Starts from W&M's closed form (variable premium scales with the base rate)
    and refines by secant iteration on the real rater, so minimum premiums,
    additive charges and per-step rounding are honored. With
    ``base_decimals``, the published base rate is rounded and the result is the
    closest achievable total.
    """
    def total(k: float) -> float:
        return sum(rate_book(proposed.scale_base(k), policies))

    t0 = total(1.0)
    variable = sum(proposed.rate(p).variable_premium for p in policies)
    additive = t0 - variable
    k1 = (target_total - additive) / variable if variable else 1.0
    k0, f0 = 1.0, t0 - target_total
    it = 0
    for it in range(1, max_iter + 1):  # secant: exact in one step when premium is linear in k
        f1 = total(k1) - target_total
        if abs(f1) <= tolerance or f1 == f0 or k1 <= 0:
            break
        k0, k1, f0 = k1, k1 - f1 * (k1 - k0) / (f1 - f0), f1
    if k1 <= 0 or abs(total(k1) - target_total) > tolerance:
        # Rounding and minimums make the total a step function of k, which can stall
        # the secant. Total is nondecreasing in k, so bracket and bisect.
        lo, hi = 1e-9, max(k1, 1.0) if k1 > 0 else 1.0
        while total(hi) < target_total:
            hi *= 2
        best = min((lo, hi), key=lambda k: abs(total(k) - target_total))
        for _ in range(200):
            it += 1
            mid = (lo + hi) / 2
            fm = total(mid) - target_total
            if abs(fm) < abs(total(best) - target_total):
                best = mid
            if abs(fm) <= tolerance or hi - lo < 1e-15:
                break
            lo, hi = (mid, hi) if fm < 0 else (lo, mid)
        k1 = best
    plan = proposed.scale_base(k1, base_decimals)
    return k1, plan, it


def rerate_offbalance(
    current: RatingPlan,
    proposed: RatingPlan,
    policies: Sequence[Policy],
    overall_change: float | Selection = 0.0,
    base_decimals: int | None = None,
) -> RerateResult:
    """Exact off-balance: re-rate the in-force book on current and proposed plans.

    Target = current total x (1 + overall change). ``proposed`` carries the new
    factors at the *current* base rate; the base factor returned is what the
    filing applies to the base rate(s). For a purely multiplicative plan with
    no rounding this equals (1 + change) x current / proposed.
    """
    cur = sum(rate_book(current, policies))
    prop0 = sum(rate_book(proposed, policies))
    target = cur * (1.0 + value_of(overall_change))
    k, plan, it = solve_base_rate(proposed, policies, target, base_decimals)
    final = sum(rate_book(plan, policies))
    var_cur = sum(current.rate(p).variable_premium for p in policies)
    var_prop = sum(proposed.rate(p).variable_premium for p in policies)
    return RerateResult(cur, prop0, target, k, final, var_cur / var_prop, plan, it)


def average_factor_offbalance(
    changes: Mapping[str, tuple[Sequence[float], Sequence[float], Sequence[float]]],
) -> tuple[dict[str, float], float]:
    """Fallback when no in-force listing: per-variable average change and the off-balance.

    ``changes``: variable -> (current factors, proposed factors, weights by level).
    Weights should be current variable premium; exposures are the W&M Table 14.8
    approximation. Returns ({variable: 1 + Delta_S,w}, off-balance = 1 / product).
    """
    per = {v: weighted_average(p, w) / weighted_average(c, w) for v, (c, p, w) in changes.items()}
    prod = 1.0
    for x in per.values():
        prod *= x
    return per, 1.0 / prod
