"""Loss adjustments other than development and trend (W&M ch. 6)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .audit import Selection, value_of


@dataclass(frozen=True)
class ExcessLossResult:
    excess_by_year: tuple[float, ...]
    non_excess_by_year: tuple[float, ...]
    excess_ratio: float  # total excess / total non-excess
    factor: float  # 1 + excess_ratio, applied to each year's capped losses


def excess_loss_factor(
    reported_losses: Sequence[float],
    excess_claim_counts: Sequence[int],
    ground_up_excess_losses: Sequence[float],
    threshold: float | Selection,
) -> ExcessLossResult:
    """Large-loss cap and long-run excess load (W&M Table 6.3).

    For each year: excess = ground-up losses on large claims - threshold x count;
    non-excess = reported - excess. Factor = 1 + sum(excess) / sum(non-excess).
    Use many years (W&M uses 15) so the load reflects the long run.
    """
    t = value_of(threshold)
    excess = tuple(g - t * n for g, n in zip(ground_up_excess_losses, excess_claim_counts))
    non_excess = tuple(r - e for r, e in zip(reported_losses, excess))
    ratio = sum(excess) / sum(non_excess)
    return ExcessLossResult(excess, non_excess, ratio, 1.0 + ratio)


@dataclass(frozen=True)
class RatioResult:
    by_year: tuple[float, ...]
    total: float  # sum(numerator) / sum(denominator)


def ulae_ratio(paid_loss_and_alae: Sequence[float], paid_ulae: Sequence[float]) -> RatioResult:
    """Calendar-year paid ULAE / paid loss and ALAE (W&M Table 6.23).

    The selected ratio (often the total) is a selection; the factor applied to
    loss and ALAE is 1 + selected ratio.
    """
    by_year = tuple(u / l for l, u in zip(paid_loss_and_alae, paid_ulae))
    return RatioResult(by_year, sum(paid_ulae) / sum(paid_loss_and_alae))


def ulae_factor(selected_ratio: float | Selection) -> float:
    return 1.0 + value_of(selected_ratio)


def non_modeled_cat_pure_premium(
    cat_to_aiy_ratio: float | Selection, projected_aiy_per_exposure: float
) -> float:
    """Non-modeled catastrophe provision per exposure.

    Long-run cat losses per $ of amount-of-insurance-years, times projected
    AIY per exposure (W&M ch. 6, Appendix B).
    """
    return value_of(cat_to_aiy_ratio) * projected_aiy_per_exposure
