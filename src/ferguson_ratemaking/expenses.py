"""Underwriting expense provisions and the permissible loss ratio (W&M ch. 7)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .audit import Selection, value_of
from .rounding import maybe_round


@dataclass(frozen=True)
class ExpenseCategory:
    """One row block of an expense exhibit (e.g. General, Commissions)."""

    name: str
    expenses: Sequence[float]  # by year
    premium: Sequence[float]  # matching premium: written for upfront costs, earned for ongoing
    pct_fixed: float | Selection  # share of this category treated as fixed (selection)

    def ratios(self) -> list[float]:
        return [e / p for e, p in zip(self.expenses, self.premium)]

    def weighted_average_ratio(self) -> float:
        """Premium-weighted multi-year average: sum(expenses) / sum(premium)."""
        return sum(self.expenses) / sum(self.premium)

    def straight_average_ratio(self) -> float:
        r = self.ratios()
        return sum(r) / len(r)


@dataclass(frozen=True)
class ExpenseProvision:
    fixed_ratio: float
    variable_ratio: float
    by_category: dict[str, tuple[float, float]]  # name -> (fixed, variable)


def premium_based_projection(
    categories: Sequence[ExpenseCategory],
    selected_ratios: dict[str, float | Selection] | None = None,
    decimals: int | None = None,
) -> ExpenseProvision:
    """Premium-based projection method (W&M ch. 7, Appendix A Expense exhibit).

    For each category: selected ratio (default: premium-weighted average)
    split into fixed and variable using the % fixed selection. ``decimals``
    rounds each category's selected, fixed and variable ratios the way an
    exhibit shows them (Appendix A rounds to 0.1%, i.e. decimals=3).
    """
    def r(x: float) -> float:
        return maybe_round(x, decimals)

    by_cat: dict[str, tuple[float, float]] = {}
    for c in categories:
        sel = (selected_ratios or {}).get(c.name)
        ratio = r(value_of(sel) if sel is not None else c.weighted_average_ratio())
        pf = value_of(c.pct_fixed)
        by_cat[c.name] = (r(ratio * pf), r(ratio * (1.0 - pf)))
    return ExpenseProvision(
        sum(f for f, _ in by_cat.values()), sum(v for _, v in by_cat.values()), by_cat
    )


def fixed_expense_per_exposure(expenses: Sequence[float], pct_fixed: float | Selection, exposures: Sequence[float]) -> list[float]:
    """Exposure-based projection method: fixed expense dollars per exposure, by year (W&M Table 7.5)."""
    pf = value_of(pct_fixed)
    return [e * pf / x for e, x in zip(expenses, exposures)]


def projected_fixed_expense_ratio(projected_fixed_per_exposure: float, projected_average_premium: float) -> float:
    """Fixed expense per exposure expressed as a ratio to premium, for the loss ratio method."""
    return projected_fixed_per_exposure / projected_average_premium


def permissible_loss_ratio(variable_expense_ratio: float | Selection, profit_provision: float | Selection) -> float:
    """Variable permissible loss ratio: 1 - V - Q."""
    return 1.0 - value_of(variable_expense_ratio) - value_of(profit_provision)
