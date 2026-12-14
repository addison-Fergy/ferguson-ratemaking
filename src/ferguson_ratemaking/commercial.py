"""Size-of-risk and individual risk rating factors (W&M ch. 11, 15).

Premium discount, loss constant, experience modification (ISO CGL style and
NCCI split plan), schedule rating and large deductible pricing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .rounding import maybe_round


@dataclass(frozen=True)
class DiscountLayer:
    premium_in_layer: float
    expense_reduction: float
    discount_pct: float
    discount: float


def premium_discount(
    standard_premium: float,
    breakpoints: Sequence[float],
    expense_ratios: Sequence[float],
    tax_and_profit: float,
) -> tuple[float, list[DiscountLayer]]:
    """Graduated premium discount (W&M Table 11.10).

    ``breakpoints``: lower edge of each premium layer (first is 0).
    ``expense_ratios``: total expense + profit % in each layer. Discount % in a
    layer = (first layer's ratio - layer ratio) / (1 - taxes - profit).
    """
    layers = []
    remaining = standard_premium
    total = 0.0
    edges = [*breakpoints[1:], None]
    for lo, hi, er in zip(breakpoints, edges, expense_ratios):
        width = remaining if hi is None else min(hi - lo, remaining)
        width = max(width, 0.0)
        red = expense_ratios[0] - er
        pct = red / (1 - tax_and_profit)
        layers.append(DiscountLayer(width, red, pct, width * pct))
        total += width * pct
        remaining -= width
    return total, layers


def loss_constant(policies: float, premium: float, losses: float, target_loss_ratio: float) -> float:
    """Per-policy loss constant to bring a size group to the target LR (W&M Table 11.11)."""
    shortfall = losses / target_loss_ratio - premium
    return max(shortfall, 0.0) / policies


def experience_credit_debit(actual_ratio: float, expected_ratio: float, credibility: float) -> float:
    """CD = (AER - EER) / EER x Z (W&M Table 15.2, ISO CGL plan)."""
    return (actual_ratio - expected_ratio) / expected_ratio * credibility


def split_experience_mod(
    actual_primary: float,
    actual_excess: float,
    expected_primary: float,
    expected_excess: float,
    ballast: float,
    weight: float,
) -> float:
    """NCCI-style mod: (Ap + w Ae + (1 - w) Ee + B) / (E + B) (W&M ch. 15)."""
    e = expected_primary + expected_excess
    return (actual_primary + weight * actual_excess + (1 - weight) * expected_excess + ballast) / (e + ballast)


def credibility_experience_mod(
    actual_primary: float,
    actual_excess: float,
    expected_primary: float,
    expected_excess: float,
    z_primary: float,
    z_excess: float,
) -> float:
    """Generic split mod: [Zp Ap + (1-Zp) Ep + Ze Ae + (1-Ze) Ee] / E (W&M ch. 15)."""
    e = expected_primary + expected_excess
    return (z_primary * actual_primary + (1 - z_primary) * expected_primary
            + z_excess * actual_excess + (1 - z_excess) * expected_excess) / e


def split_losses(losses: Sequence[float], primary_limit: float) -> tuple[float, float]:
    """(primary, excess) totals, primary capped per loss (W&M Table 15.4)."""
    p = sum(min(x, primary_limit) for x in losses)
    return p, sum(losses) - p


def schedule_rating_factor(mods: Sequence[float], max_abs: float,
                           ranges: Sequence[tuple[float, float]] | None = None) -> float:
    """1 + capped sum of credits(-)/debits(+); each mod checked against its category range."""
    if ranges is not None:
        for m, (lo, hi) in zip(mods, ranges):
            if not lo - 1e-12 <= m <= hi + 1e-12:
                raise ValueError(f"modification {m} outside its range [{lo}, {hi}]")
    return 1.0 + max(-max_abs, min(max_abs, sum(mods)))


@dataclass(frozen=True)
class LargeDeductiblePremium:
    losses_above: float
    alae: float
    fixed: float
    processing: float
    credit_risk: float
    risk_margin: float
    premium: float


def large_deductible_premium(
    ground_up_losses: float,
    ler: float,
    alae_ratio: float,
    fixed_expense: float,
    processing_pct: float,
    credit_risk_pct: float,
    risk_margin_pct: float,
    variable_expense: float,
    profit: float,
) -> LargeDeductiblePremium:
    """(Excess losses + ALAE + fixed + processing + credit risk + risk margin) / (1 - V - Q) (W&M Table 15.16).

    ALAE is on ground-up losses (the deductible does not reduce it); processing
    and credit risk are % of losses below the deductible; risk margin % of excess losses.
    """
    above = ground_up_losses * (1 - ler)
    below = ground_up_losses * ler
    alae = alae_ratio * ground_up_losses
    proc = processing_pct * below
    cr = credit_risk_pct * below
    rm = risk_margin_pct * above
    prem = (above + alae + fixed_expense + proc + cr + rm) / (1 - variable_expense - profit)
    return LargeDeductiblePremium(above, alae, fixed_expense, proc, cr, rm, prem)


@dataclass(frozen=True)
class RetroPremium:
    basic_premium: float
    converted_losses: float
    uncapped: float  # (basic + converted losses) x tax multiplier
    minimum: float
    maximum: float
    premium: float


def retrospective_premium(
    standard_premium: float,
    limited_losses: float,
    expense_allowance: float,
    expected_loss_ratio: float,
    loss_conversion_factor: float,
    insurance_charge: float,
    insurance_savings: float,
    tax_multiplier: float,
    minimum_ratio: float,
    maximum_ratio: float,
    decimals: int | None = None,
) -> RetroPremium:
    """Retrospectively rated premium (W&M ch. 15; NCCI retrospective rating plan).

    Basic premium = SP x [e - (LCF - 1) x ELR + LCF x (charge - savings) x ELR]
    (expense allowance net of the expense the LCF provides, plus the converted
    net insurance charge). Retro premium = (basic + LCF x limited losses) x tax
    multiplier, bounded by the minimum and maximum ratios x SP. ``decimals``
    rounds the basic premium and converted losses first, as W&M Table 15.17 does (0).
    """
    elr, lcf = expected_loss_ratio, loss_conversion_factor
    basic = maybe_round(standard_premium * (expense_allowance - (lcf - 1) * elr
                                            + lcf * (insurance_charge - insurance_savings) * elr), decimals)
    converted = maybe_round(lcf * limited_losses, decimals)
    raw = (basic + converted) * tax_multiplier
    lo, hi = minimum_ratio * standard_premium, maximum_ratio * standard_premium
    return RetroPremium(basic, converted, raw, lo, hi, min(max(raw, lo), hi))
