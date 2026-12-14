"""Rates from bureau loss costs or a competitor's manual (W&M ch. 14, Appendix D).

A carrier adopting advisory loss costs (ISO, NCCI, AAIS) files a loss cost
multiplier (LCM) and, optionally, deviations; or it starts from a
competitor's filed rates and adjusts them.
"""
from __future__ import annotations

from typing import Sequence

from .audit import Selection, value_of


def expense_and_profit_multiplier(expense_and_profit: float | Sequence[float]) -> float:
    """1 / (1 - total expense and profit %) (W&M Appendix D, company exhibit row 7)."""
    t = sum(expense_and_profit) if isinstance(expense_and_profit, (list, tuple)) else expense_and_profit
    return 1.0 / (1.0 - t)


def loss_cost_multiplier(
    variable_expense: float | Selection,
    profit: float | Selection,
    loss_cost_adjustment: float | Selection = 0.0,
    fixed_expense_ratio: float = 0.0,
) -> float:
    """LCM = (1 + loss cost adjustment) / (1 - V - Q), fixed expense in the ratio.

    With fixed expenses expressed as a ratio to loss costs (ISO's form), the
    LCM is (1 + adj) x (1 + F/LC) / (1 - V - Q); pass that ratio as
    ``fixed_expense_ratio``. With a separate per-policy expense constant, use
    :func:`rate_from_loss_cost`.
    """
    return (1 + value_of(loss_cost_adjustment)) * (1 + fixed_expense_ratio) / (
        1 - value_of(variable_expense) - value_of(profit))


def rate_from_loss_cost(
    loss_cost: float,
    variable_expense: float | Selection,
    profit: float | Selection,
    loss_cost_adjustment: float | Selection = 0.0,
    fixed_expense_per_exposure: float = 0.0,
) -> float:
    """Rate = [LC x (1 + adj) + fixed per exposure] / (1 - V - Q)."""
    return (loss_cost * (1 + value_of(loss_cost_adjustment)) + fixed_expense_per_exposure) / (
        1 - value_of(variable_expense) - value_of(profit))


def company_rate_change(loss_cost_change: float, proposed_multiplier: float, current_multiplier: float) -> float:
    """(1 + loss cost change) x proposed LCM / current LCM - 1 (W&M Appendix D, row 13).

    Assumes the company's mix matches the bureau's and the loss cost change is uniform.
    """
    return (1 + loss_cost_change) * proposed_multiplier / current_multiplier - 1


def deviation_factor(company_rate: float, bureau_based_rate: float) -> float:
    """Deviation = company rate / rate the bureau loss cost and LCM produce."""
    return company_rate / bureau_based_rate


def competitor_fee_adjustment(fixed_expense_difference: float) -> float:
    """Factor on a competitor's expense fee when our fixed expenses differ by x% (W&M ch. 14: 0.90)."""
    return 1 + fixed_expense_difference


def competitor_vplr_adjustment(
    competitor_variable_expense: float,
    competitor_profit: float,
    our_variable_expense: float,
    our_profit: float,
) -> float:
    """Factor on a competitor's base rate and fees for different variable expense/profit.

    (1 - V_c - Q_c) / (1 - V - Q) (W&M ch. 14: 0.80 / 0.75 = 1.067).
    """
    return (1 - competitor_variable_expense - competitor_profit) / (1 - our_variable_expense - our_profit)
