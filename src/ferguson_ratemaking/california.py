"""California prior approval rate formula (10 CCR §2644.1-2644.27, Proposition 103).

California does not let an insurer pick its own profit load. The Department of
Insurance's Prior Approval Rate Template computes a *maximum* and *minimum*
permitted earned premium from the insurer's projected losses, a regulatory
expense "efficiency standard", a regulated rate of return and investment
income. A filed rate change must sit inside that band (or carry a variance).

Every formula below cites its regulation section. Inputs that the CDI
publishes (efficiency standard, leverage factor, reserve ratios, surplus
ratio, rate of return bounds) are passed in, never hard-coded, because they
are updated periodically.
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from dataclasses import dataclass
from typing import Sequence

from .audit import Selection, value_of


def fit_factor(tax_rate: float) -> float:
    """§2644.18: a federal income tax factor is 1.0 minus the tax rate."""
    return 1.0 - tax_rate


def projected_yield(net_investment_return: float, total_reserves_and_surplus: float) -> float:
    """§2644.20, template page 3.2 line (20): net return on invested assets over reserves + surplus."""
    return net_investment_return / total_reserves_and_surplus


def excluded_expense_ratio(excluded: Sequence[float], earned_premium: Sequence[float]) -> float:
    """§2644.10, template page 4.1: three-year straight average of excluded / earned premium."""
    return sum(x / p for x, p in zip(excluded, earned_premium)) / len(excluded)


def fixed_investment_income_factor(
    yield_: float, investment_tax_rate: float, underwriting_tax_rate: float, loss_reserves_ratio: float
) -> float:
    """§2644.19(a): yield x (FIT inv / FIT und) x loss reserves ratio."""
    return yield_ * fit_factor(investment_tax_rate) / fit_factor(underwriting_tax_rate) * loss_reserves_ratio


def variable_investment_income_factor(
    yield_: float, investment_tax_rate: float, underwriting_tax_rate: float,
    uep_reserves_ratio: float, surplus_ratio: float,
) -> float:
    """§2644.19(b): yield x (FIT inv / FIT und) x (UEP reserves ratio + surplus ratio)."""
    return yield_ * fit_factor(investment_tax_rate) / fit_factor(underwriting_tax_rate) * (
        uep_reserves_ratio + surplus_ratio
    )


def profit_factor(after_tax_rate_of_return: float, leverage_factor: float, underwriting_tax_rate: float) -> float:
    """§2644.15: rate of return / (leverage factor x underwriting FIT factor).

    Pass the maximum permitted rate of return (§2644.16) for the maximum
    profit factor and the minimum (which can be negative) for the minimum.
    """
    return after_tax_rate_of_return / (leverage_factor * fit_factor(underwriting_tax_rate))


def denominator(efficiency_standard: float, profit: float, variable_investment_income: float) -> float:
    """§2644.2(c) / §2644.3(c): 1 - efficiency standard - profit factor + variable investment income factor."""
    return 1.0 - efficiency_standard - profit + variable_investment_income


def permitted_earned_premium(
    losses_and_dcce: float, fixed_investment_income: float, ancillary_income: float, denom: float
) -> float:
    """§2644.2(a) / §2644.3(a): [(losses + DCCE) x (1 - fixed inv inc factor) - ancillary income] / denominator.

    Works in dollars or per exposure, as long as all inputs use the same unit.
    """
    return (losses_and_dcce * (1.0 - fixed_investment_income) - ancillary_income) / denom


def net_annual_trend(annual_loss_trend: float, annual_premium_trend: float) -> float:
    """§2644.23(h): ((1 + loss trend) / (1 + premium trend)) - 1."""
    return (1.0 + annual_loss_trend) / (1.0 + annual_premium_trend) - 1.0


def complement_trend_years(prior_effective: date, proposed_effective: date) -> float:
    """Years from the prior to the proposed effective date, as the CDI template counts
    them: days / 365.25 (template page 7, Comp_Trend formula)."""
    return (proposed_effective - prior_effective).days / 365.25


def trend_period(effective: date, year_end: date, term: float, in_effect: float = 1.0) -> float:
    """Years of trend from an experience year to the new rates, for losses and premium alike.

    The rule built into the Department's Standard Exhibits, cell G42 of Exhibit 5: days from
    the last day of the year's first half to the effective date, over 365.25, plus half the
    policy term and half the time the rates are in effect.
    """
    after = year_end + timedelta(days=1)
    start = date(after.year - (after.month <= 6), (after.month - 7) % 12 + 1, 1)  # of the year's second half
    return (in_effect + term) / 2.0 + (effective - (start - timedelta(days=1))).days / 365.25


def complement_trend(net_trend: float, years: float, cap_years: float = 4.0) -> float:
    """§2644.23(g): (1 + net trend)^years - 1, with years capped at four."""
    return (1.0 + net_trend) ** min(years, cap_years) - 1.0


def complement_loss_and_dcce(
    trended_current_rate_level_premium: float, comp_trend: float, max_denom: float,
    ancillary_income: float, fixed_investment_income: float,
) -> float:
    """§2644.23(d): (TCRLP x (1 + comp trend) x max denom + ancillary income) / (1 - fixed inv inc factor).

    The complement assumes current rates, trended by the net trend, were
    exactly at the maximum permitted level: it backs the losses out of the
    §2644.2 formula.
    """
    return (
        trended_current_rate_level_premium * (1.0 + comp_trend) * max_denom + ancillary_income
    ) / (1.0 - fixed_investment_income)


@dataclass(frozen=True)
class PermittedRange:
    fixed_investment_income: float
    variable_investment_income: float
    max_profit: float
    min_profit: float
    max_denom: float
    min_denom: float
    maximum: float
    minimum: float

    def change_at(self, current_premium: float) -> tuple[float, float]:
        """(change at minimum, change at maximum) relative to the current adjusted premium."""
        return self.minimum / current_premium - 1.0, self.maximum / current_premium - 1.0


def permitted_range(
    losses_and_dcce: float,
    ancillary_income: float,
    *,
    efficiency_standard: float | Selection,
    yield_: float,
    investment_tax_rate: float,
    underwriting_tax_rate: float,
    loss_reserves_ratio: float,
    uep_reserves_ratio: float,
    surplus_ratio: float,
    leverage_factor: float,
    max_rate_of_return: float,
    min_rate_of_return: float,
) -> PermittedRange:
    """The full §2644.2 / §2644.3 band from template page 6 inputs."""
    eff = value_of(efficiency_standard)
    fixed = fixed_investment_income_factor(yield_, investment_tax_rate, underwriting_tax_rate, loss_reserves_ratio)
    var = variable_investment_income_factor(
        yield_, investment_tax_rate, underwriting_tax_rate, uep_reserves_ratio, surplus_ratio
    )
    pmax = profit_factor(max_rate_of_return, leverage_factor, underwriting_tax_rate)
    pmin = profit_factor(min_rate_of_return, leverage_factor, underwriting_tax_rate)
    dmax, dmin = denominator(eff, pmax, var), denominator(eff, pmin, var)
    return PermittedRange(
        fixed, var, pmax, pmin, dmax, dmin,
        permitted_earned_premium(losses_and_dcce, fixed, ancillary_income, dmax),
        permitted_earned_premium(losses_and_dcce, fixed, ancillary_income, dmin),
    )


# ---- Class plans: rating factor weights (10 CCR §2632.5-2632.8) ----------------

def factor_weight_by_level(
    relativities: Sequence[float], exposures: Sequence[float], base_rate: float, *, additive: bool = False
) -> list[float]:
    """§2632.8(c): |Ri - R| x Ei x B for each level of one rating factor.

    Ri are the relativities balanced to an exposure-weighted average of 1 (0 for
    additive factors), Ei the level's share of exposure, B the coverage base rate.
    The CDI "Proxy Weighting Calculation" form (class plan Exhibit 7) prints
    exactly these columns.
    """
    total = sum(exposures)
    shares = [e / total for e in exposures]
    avg = sum(r * s for r, s in zip(relativities, shares))
    if additive:
        balanced, target = [r - avg for r in relativities], 0.0
    else:
        balanced, target = [r / avg for r in relativities], 1.0
    return [abs(r - target) * s * base_rate for r, s in zip(balanced, shares)]


def factor_weight(
    relativities: Sequence[float], exposures: Sequence[float], base_rate: float, *, additive: bool = False
) -> float:
    """§2632.8(c): weight of rating factor j = sum over levels of |Ri - R| x Ei x B."""
    return sum(factor_weight_by_level(relativities, exposures, base_rate, additive=additive))


MANDATORY_FACTORS = ("driving safety record", "miles driven", "years of driving experience")


def factor_order_violations(
    mandatory: Sequence[float], optional: dict[str, float]
) -> list[str]:
    """§2632.8(d): weights must run driving safety record > annual miles >
    years of driving experience > every optional factor.

    ``mandatory`` is the three weights in that order (the driving safety record
    weight includes the good driver discount, as on the CDI Exhibit 7 form).
    Returns a description of each pair out of order; an empty list means the
    plan complies. (The regulation's correction procedure for a plan that fails
    is not implemented.)
    """
    out = []
    names = MANDATORY_FACTORS
    for i in range(len(names) - 1):
        if not mandatory[i] > mandatory[i + 1]:
            out.append(f"{names[i]} ({mandatory[i]}) must outweigh {names[i + 1]} ({mandatory[i + 1]})")
    for name, w in optional.items():
        if not w < mandatory[2]:
            out.append(f"optional factor {name} ({w}) must weigh less than {names[2]} ({mandatory[2]})")
    return out


def good_driver_relativities(share_qualifying: float, discount: float = 0.20) -> tuple[float, float]:
    """Insurance Code §1861.02(b)(2) / §1861.025: good drivers pay at least 20% less.

    Returns (non-good-driver, good-driver) relativities balanced to an average of
    1 over a book where ``share_qualifying`` of exposure qualifies:
    1 / (1 - d x) and (1 - d) / (1 - d x).
    """
    base = 1.0 / (1.0 - discount * share_qualifying)
    return base, (1.0 - discount) * base


def years_needed(claims: Sequence[float], full: float) -> int:
    """Years of data for the rate, from each year's claims, oldest first (10 CCR 2642.6, as the Department's letters apply it).

    The latest years up to the first that make the data fully credible, and at most three; more, up to six, only while
    three are less than 25% credible. It gives the number filed for all 31 coverages of the four rate filings tested.
    A run under California's formula starts from it.
    """
    z = [min(1.0, math.sqrt(sum(claims[-k:]) / full)) for k in range(1, min(len(claims), 6) + 1)]
    whole = next((k for k, x in enumerate(z[:3], 1) if x >= 1.0), None)
    return whole or next((k for k, x in enumerate(z, 1) if k >= 3 and x >= 0.25), len(z))
