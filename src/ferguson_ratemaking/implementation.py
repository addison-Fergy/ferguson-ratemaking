"""Turning an overall change into base rates and factors (W&M ch. 14)."""
from __future__ import annotations

from typing import Sequence


def weighted_average(values: Sequence[float], weights: Sequence[float]) -> float:
    return sum(v * w for v, w in zip(values, weights)) / sum(weights)


def average_differential_change(current: Sequence[float], proposed: Sequence[float], weights: Sequence[float]) -> float:
    """1 + change in the average rate differential for one multiplicative variable.

    Exposure-weighted approximation (W&M Table 14.8): proposed average /
    current average. Use variable premium as weights when available.
    """
    return weighted_average(proposed, weights) / weighted_average(current, weights)


def offbalance_factor(*differential_changes: float) -> float:
    """1 / product of (1 + change in average differential) over changing variables."""
    prod = 1.0
    for d in differential_changes:
        prod *= d
    return 1.0 / prod


def proposed_base_rate(
    current_base_rate: float,
    current_average_premium: float,
    target_change: float,
    current_additive_premium: float,
    proposed_additive_premium: float,
    average_differential_adjustment: float,
) -> tuple[float, float]:
    """Base rate needed to hit the target overall change (W&M Table 14.9).

    Returns (proposed base rate, base rate adjustment factor).
    adjustment = (proposed avg premium - proposed additive) /
                 (current avg premium - current additive) / (1 + change in avg differential)
    """
    proposed_avg = (1.0 + target_change) * current_average_premium
    adj = (proposed_avg - proposed_additive_premium) / (current_average_premium - current_additive_premium)
    adj /= average_differential_adjustment
    return current_base_rate * adj, adj


def minimum_premium_offset(premium_with_minimum: float, premium_without_minimum: float) -> float:
    """Factor to apply to the base rate to offset the premium a minimum premium adds."""
    effect = premium_with_minimum / premium_without_minimum - 1.0
    return 1.0 / (1.0 + effect)
