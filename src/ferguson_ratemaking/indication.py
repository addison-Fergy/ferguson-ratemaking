"""Overall rate level indication (W&M ch. 8; Appendix A, LR Indication)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .audit import Selection, Step, value_of
from .expenses import permissible_loss_ratio


@dataclass(frozen=True)
class ExperienceYear:
    """One row of the loss ratio indication exhibit."""

    year: int
    earned_premium: float
    current_rate_level_factor: float
    premium_trend_factor: float
    reported_loss_and_alae: float
    loss_development_factor: float
    loss_trend_factor: float
    ulae_factor: float
    fees: float = 0.0  # fees that count as premium, added as they are

    @property
    def projected_premium(self) -> float:
        return self.earned_premium * self.current_rate_level_factor * self.premium_trend_factor + self.fees

    @property
    def projected_loss_and_lae(self) -> float:
        return (
            self.reported_loss_and_alae
            * self.loss_development_factor
            * self.loss_trend_factor
            * self.ulae_factor
        )

    @property
    def projected_loss_ratio(self) -> float:
        return self.projected_loss_and_lae / self.projected_premium


@dataclass(frozen=True)
class LossRatioIndication:
    years: tuple[ExperienceYear, ...]
    weighted_loss_ratio: float  # sum of projected losses / sum of projected premium
    selected_loss_ratio: float
    fixed_expense_ratio: float
    variable_expense_ratio: float
    profit_provision: float
    variable_permissible_loss_ratio: float
    indicated_change: float
    steps: tuple[Step, ...]


def loss_ratio_indicated_change(
    loss_and_lae_ratio: float | Selection,
    fixed_expense_ratio: float | Selection,
    variable_expense_ratio: float | Selection,
    profit_provision: float | Selection,
) -> float:
    """Indicated change = (LR + F) / (1 - V - Q) - 1."""
    vplr = permissible_loss_ratio(variable_expense_ratio, profit_provision)
    return (value_of(loss_and_lae_ratio) + value_of(fixed_expense_ratio)) / vplr - 1.0


def loss_ratio_indication(
    years: Sequence[ExperienceYear],
    fixed_expense_ratio: float | Selection,
    variable_expense_ratio: float | Selection,
    profit_provision: float | Selection,
    selected_loss_ratio: float | Selection | None = None,
) -> LossRatioIndication:
    """Full loss ratio method exhibit. Default selection: premium-weighted all-year loss ratio."""
    ys = tuple(years)
    total_loss = sum(y.projected_loss_and_lae for y in ys)
    total_prem = sum(y.projected_premium for y in ys)
    weighted = total_loss / total_prem
    sel = weighted if selected_loss_ratio is None else value_of(selected_loss_ratio)
    vplr = permissible_loss_ratio(variable_expense_ratio, profit_provision)
    f = value_of(fixed_expense_ratio)
    change = (sel + f) / vplr - 1.0
    steps = (
        Step("projected_loss_ratio", weighted, "sum(projected L&LAE) / sum(projected EP at CRL)",
             {"loss": total_loss, "premium": total_prem}, "W&M ch. 8"),
        Step("variable_permissible_loss_ratio", vplr, "1 - V - Q",
             {"V": value_of(variable_expense_ratio), "Q": value_of(profit_provision)}, "W&M ch. 8"),
        Step("indicated_change", change, "(LR + F) / VPLR - 1",
             {"LR": sel, "F": f, "VPLR": vplr}, "W&M ch. 8"),
    )
    return LossRatioIndication(ys, weighted, sel, f, value_of(variable_expense_ratio),
                               value_of(profit_provision), vplr, change, steps)


def pure_premium_indicated_rate(
    projected_pure_premium: float,
    fixed_expense_per_exposure: float,
    variable_expense_ratio: float | Selection,
    profit_provision: float | Selection,
) -> float:
    """Indicated average rate = (pure premium + fixed expense per exposure) / (1 - V - Q)."""
    return (projected_pure_premium + fixed_expense_per_exposure) / permissible_loss_ratio(
        variable_expense_ratio, profit_provision
    )
