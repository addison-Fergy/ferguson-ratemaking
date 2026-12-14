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
from datetime import date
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
