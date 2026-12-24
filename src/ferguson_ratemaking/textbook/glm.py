"""Turning a fitted GLM into rating factors (W&M ch. 10; CAS Monograph 5).

This module converts output and does not fit models; ``modeling`` does. With a log link the
model is multiplicative:

    mu = exp(b0 + sum_j b_j x_j + offset)

so a categorical level's relativity to the model's reference level is
exp(b_level), a continuous variate's relativity at x versus a base value x0
is exp(f(x) - f(x0)), and exp(b0) is the base loss cost before rebasing.

Rebasing a variable to a different base level divides its relativities by
the new base's relativity and moves that amount into the intercept, so every
cell's prediction is unchanged. That invariance is what the tests check.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from ..implementation import weighted_average


@dataclass(frozen=True)
class FactorTable:
    variable: str
    levels: tuple[str, ...]
    relativities: tuple[float, ...]
    base_level: str
    intercept_shift: float  # log amount moved into the intercept by rebasing

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.levels, self.relativities))


def relativities_from_coefficients(
    variable: str,
    coefficients: Mapping[str, float],
    reference_level: str,
    base_level: str | None = None,
) -> FactorTable:
    """Categorical coefficients (log link) to relativities, rebased to ``base_level``.

    ``coefficients`` holds every non-reference level; the reference level
    (aliased in the fit) has coefficient 0. Rebasing to ``base_level`` gives
    relativity exp(b_i - b_base) and shifts the intercept by +b_base.
    """
    betas = {reference_level: 0.0, **coefficients}
    base = base_level or reference_level
    shift = betas[base]
    levels = tuple(betas)
    return FactorTable(variable, levels, tuple(math.exp(betas[l] - shift) for l in levels), base, shift)


def base_loss_cost(intercept: float, tables: Sequence[FactorTable], exposure_unit: float = 1.0) -> float:
    """exp(intercept + sum of rebasing shifts) x unit: the base level's predicted loss cost."""
    return math.exp(intercept + sum(t.intercept_shift for t in tables)) * exposure_unit


def predict(intercept: float, coefficients: Mapping[str, Mapping[str, float]], cell: Mapping[str, str],
            offset: float = 0.0) -> float:
    """Model prediction for one cell from raw coefficients (reference levels absent = 0)."""
    eta = intercept + offset + sum(coefficients[v].get(level, 0.0) for v, level in cell.items())
    return math.exp(eta)


def relativity_interval(beta: float, standard_error: float, z: float = 2.0) -> tuple[float, float]:
    """exp(b -/+ z x SE): W&M's "+/- two standard errors" band, relative to the reference level.

    After rebasing, the SE of (b_i - b_base) needs the covariance:
    var = var_i + var_base - 2 cov. Pass that SE here.
    """
    return math.exp(beta - z * standard_error), math.exp(beta + z * standard_error)


def rebased_standard_error(var_i: float, var_base: float, cov: float) -> float:
    return math.sqrt(var_i + var_base - 2 * cov)


def variate_relativities(
    values: Sequence[float],
    coefficients: Sequence[float],
    base_value: float,
    transform: Callable[[float], Sequence[float]] | None = None,
) -> list[float]:
    """Relativities for a continuous variate (W&M ch. 10 "variates").

    f(x) = sum_k b_k g_k(x), with g defaulting to the polynomial (x, x^2, ...).
    Pass ``transform`` for log(x), splines or caps. Relativity = exp(f(x) - f(base)).
    """
    g = transform or (lambda x: [x ** (k + 1) for k in range(len(coefficients))])

    def f(x: float) -> float:
        return sum(b * t for b, t in zip(coefficients, g(x)))

    fb = f(base_value)
    return [math.exp(f(x) - fb) for x in values]


def rebase_to_largest(table: FactorTable, weights: Sequence[float]) -> FactorTable:
    """Rebase to the level with the most volume, as W&M recommends for stable diagnostics."""
    i = max(range(len(weights)), key=lambda j: weights[j])
    b = table.relativities[i]
    return FactorTable(table.variable, table.levels, tuple(r / b for r in table.relativities),
                       table.levels[i], table.intercept_shift + math.log(b))


def combine(*tables: FactorTable) -> FactorTable:
    """Multiply relativities level by level: frequency x severity = pure premium,
    or peril models combined (for a single-base-rate plan; weight by peril loss
    cost first if perils share one table)."""
    first = tables[0]
    rel = [1.0] * len(first.levels)
    for t in tables:
        if t.levels != first.levels:
            raise ValueError("tables must share levels in the same order")
        rel = [a * b for a, b in zip(rel, t.relativities)]
    return FactorTable(first.variable, first.levels, tuple(rel), first.base_level,
                       sum(t.intercept_shift for t in tables))


def combine_perils(tables: Sequence[FactorTable], base_loss_costs: Sequence[float]) -> FactorTable:
    """One all-peril relativity from per-peril relativities.

    All-peril relativity_i = sum_p (base LC_p x rel_p,i) / sum_p base LC_p,
    which keeps the base level at 1.00 when every peril table is based there.
    """
    first = tables[0]
    tot = sum(base_loss_costs)
    rel = [sum(lc * t.relativities[i] for lc, t in zip(base_loss_costs, tables)) / tot
           for i in range(len(first.levels))]
    return FactorTable(first.variable, first.levels, tuple(rel), first.base_level, 0.0)


def credibility_blend(indicated: Sequence[float], current: Sequence[float], z: float | Sequence[float],
                      weights: Sequence[float] | None = None) -> list[float]:
    """Blend GLM indicated relativities with current ones (judgmental or statistical Z).

    With ``weights``, both sets are first normalized to a weighted average of
    1.00 so the blend does not move the overall level.
    """
    zs = [z] * len(indicated) if isinstance(z, (int, float)) else list(z)
    if weights is not None:
        ai, ac = weighted_average(indicated, weights), weighted_average(current, weights)
        indicated = [x / ai for x in indicated]
        current = [x / ac for x in current]
    return [zz * i + (1 - zz) * c for zz, i, c in zip(zs, indicated, current)]


# ---- Offsets, interactions, hinges, centering (CAS Monograph 5, ch. 2 and 5) ---

def offset_from_factors(*factors: float) -> float:
    """Log-link offset for factors fixed outside the model (base loss cost, deductible
    factor, ...): ln f1 + ln f2 + ... (Monograph 5, section 2.6)."""
    return sum(math.log(f) for f in factors)


def interaction_relativities(
    main_a: Mapping[str, float],
    main_b: Mapping[str, float],
    interaction: Mapping[tuple[str, str], float],
) -> dict[tuple[str, str], float]:
    """Two-way relativity table from main-effect and interaction coefficients.

    Relativity(a, b) = exp(b_a + b_b + b_ab), with reference levels absent (0).
    Rate it with a two-key ``rating_plan.Lookup`` (Monograph 5, section 5.6.1).
    """
    levels_a = set(main_a) | {a for a, _ in interaction}
    levels_b = set(main_b) | {b for _, b in interaction}
    return {(a, b): math.exp(main_a.get(a, 0.0) + main_b.get(b, 0.0) + interaction.get((a, b), 0.0))
            for a in levels_a for b in levels_b}


def hinge(knot: float) -> Callable[[float], float]:
    """max(0, x - knot): adds a change of slope at ``knot`` (Monograph 5, section 5.4.3)."""
    return lambda x: max(0.0, x - knot)


def slopes_with_hinges(slope: float, hinge_coefficients: Sequence[float]) -> list[float]:
    """Slope of the fitted line in each segment: b, b + h1, b + h1 + h2, ..."""
    out = [slope]
    for h in hinge_coefficients:
        out.append(out[-1] + h)
    return out


def center_log_variate(intercept: float, slope: float, base_value: float) -> float:
    """Intercept after replacing ln(x) by ln(x / base) in the model: b0 + b ln(base).

    Predictions are unchanged; the variate's relativity at the base value becomes
    1.00 and coefficients interacting with it become effects at the base value.
    Apply the same shift to an interacted main effect, using the interaction's
    coefficient as ``slope`` (Monograph 5, Tables 11 and 12).
    """
    return intercept + slope * math.log(base_value)


def wald_p_value(beta: float, standard_error: float) -> float:
    """Two-sided p-value of a coefficient, as GLM software prints it (normal approximation)."""
    z = abs(beta / standard_error)
    return math.erfc(z / math.sqrt(2.0))
