"""Underwriting profit that earns a target return, after investment income.

The return an insurer earns on surplus comes from underwriting and from
investing both surplus and the money held for policyholders:

    target return x S = (1 - tax_u) x U + (1 - tax_i) x yield x (R + S)

per dollar of premium, with S surplus, R policyholder funds and U the
underwriting profit. Solving for U gives the provision that goes in rates. It
can be negative when investment income alone meets the target.

California sets its own version by regulation: see ``california``. The target,
the surplus and the yield are selections, and states differ on all three.
"""
from __future__ import annotations

from dataclasses import dataclass

from .audit import Selection, value_of


@dataclass(frozen=True)
class PolicyholderFunds:
    unearned_premium: float  # investable, to premium
    loss_reserves: float

    @property
    def ratio(self) -> float:
        return self.unearned_premium + self.loss_reserves


def policyholder_funds(
    *,
    unearned_premium_reserve: float,
    loss_reserves: float,
    earned_premium: float,
    prepaid_expense_ratio: float = 0.0,
    receivable_ratio: float = 0.0,
    incurred_losses: float | None = None,
    permissible_loss_ratio: float | None = None,
) -> PolicyholderFunds:
    """Funds held for policyholders, per dollar of earned premium.

    Unearned premium is reduced by expenses already paid when a policy is
    written and by premium not yet collected, since neither can be invested.
    Reserves use the balances given (often the average of the year's start and
    end). With ``incurred_losses`` and ``permissible_loss_ratio``, reserves
    are first measured against losses and then restated to the loss ratio the
    new rates expect.
    """
    if earned_premium <= 0:
        raise ValueError("earned premium must be positive")
    if (incurred_losses is None) != (permissible_loss_ratio is None):
        raise ValueError("give incurred losses and the permissible loss ratio together")
    upr = unearned_premium_reserve / earned_premium * (1.0 - prepaid_expense_ratio - receivable_ratio)
    res = loss_reserves / earned_premium if incurred_losses is None else loss_reserves / incurred_losses * permissible_loss_ratio  # type: ignore[operator]
    return PolicyholderFunds(upr, res)


@dataclass(frozen=True)
class ProfitProvision:
    target_return: float  # after tax, on surplus
    surplus_to_premium: float
    funds_to_premium: float
    investment_yield: float  # before tax
    tax_underwriting: float
    tax_investment: float
    investment_income_on_funds: float  # after tax, to premium
    investment_income_on_surplus: float
    underwriting_profit: float  # before tax, to premium: the provision for rates


def target_return_provision(
    target_return: float | Selection,
    *,
    surplus_to_premium: float | Selection,
    funds_to_premium: float | PolicyholderFunds,
    investment_yield: float | Selection,
    tax_underwriting: float = 0.0,
    tax_investment: float = 0.0,
) -> ProfitProvision:
    """Underwriting profit provision, as a share of premium.

    With both tax rates at 0 this is the pre-tax form:
    U = target x S/P - yield x (R/P + S/P).
    """
    if not (0.0 <= tax_underwriting < 1.0 and 0.0 <= tax_investment < 1.0):
        raise ValueError("tax rates must be at least 0 and below 1")
    r, s, y = value_of(target_return), value_of(surplus_to_premium), value_of(investment_yield)
    if s <= 0:
        raise ValueError("surplus to premium must be positive")
    funds = funds_to_premium.ratio if isinstance(funds_to_premium, PolicyholderFunds) else funds_to_premium
    on_funds, on_surplus = (1.0 - tax_investment) * y * funds, (1.0 - tax_investment) * y * s
    u = (r * s - on_funds - on_surplus) / (1.0 - tax_underwriting)
    return ProfitProvision(r, s, funds, y, tax_underwriting, tax_investment, on_funds, on_surplus, u)


def implied_return(p: ProfitProvision, underwriting_profit: float) -> float:
    """After-tax return on surplus if rates earn ``underwriting_profit`` instead.

    Use it to show what a company's usual 5% provision really earns.
    """
    return ((1.0 - p.tax_underwriting) * underwriting_profit + p.investment_income_on_funds + p.investment_income_on_surplus) / p.surplus_to_premium
