"""Univariate rating factor (relativity) indications (W&M ch. 9; Appendix E).

Two approaches for one rating variable at a time. Both credibility-weight
the indication against a complement, rebase to the base level, and report
the premium effect of moving from current to selected relativities, which
the base rate must offset to stay revenue neutral (W&M ch. 14).
Univariate methods ignore correlation between rating variables; GLMs
(W&M ch. 10) address that and are out of scope here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .audit import Selection, value_of
from .credibility import square_root_credibility
from .implementation import weighted_average
from .rounding import maybe_round


@dataclass(frozen=True)
class RelativityRow:
    level: str
    indicated: float  # pure premium approach: relativity to the total; LR approach: indicated change
    credibility: float
    credibility_weighted: float
    at_base: float  # credibility-weighted indicated relativity rebased to the base level


@dataclass(frozen=True)
class RelativityResult:
    rows: tuple[RelativityRow, ...]
    current_average: float  # weighted average current relativity
    weights: tuple[float, ...]


def pure_premium_relativities(
    levels: Sequence[str],
    exposures: Sequence[float],
    losses: Sequence[float],
    current: Sequence[float],
    full_credibility_exposures: float | Selection,
    base_level: str,
    decimals: int | None = None,
) -> RelativityResult:
    """Pure premium approach (W&M Appendix E, Pure Premium exhibit).

    Indicated relativity = level pure premium / total pure premium.
    Complement = current relativity normalized to an exposure-weighted average of 1.00.
    ``decimals`` rounds pure premiums before dividing, as the exhibit does (cents: 2).
    """
    total_pp = maybe_round(sum(losses) / sum(exposures), decimals)
    cur_avg = weighted_average(current, exposures)
    rows = []
    for lv, x, l, c in zip(levels, exposures, losses, current):
        ind = maybe_round(l / x, decimals) / total_pp
        z = square_root_credibility(x, full_credibility_exposures)
        rows.append((lv, ind, z, z * ind + (1 - z) * c / cur_avg))
    base_cw = next(cw for lv, _, _, cw in rows if lv == base_level)
    return RelativityResult(
        tuple(RelativityRow(lv, ind, z, cw, cw / base_cw) for lv, ind, z, cw in rows),
        cur_avg, tuple(exposures),
    )


def loss_ratio_relativities(
    levels: Sequence[str],
    premium_at_current_rates: Sequence[float],
    losses: Sequence[float],
    claim_counts: Sequence[float],
    current: Sequence[float],
    full_credibility_claims: float | Selection,
    base_level: str,
    complement_change: float = 0.0,
    decimals: int | None = None,
) -> RelativityResult:
    """Loss ratio approach (W&M Appendix E, Loss Ratio exhibit).

    Indicated change = level loss ratio / total loss ratio - 1, credibility
    weighted against ``complement_change`` (usually no change), applied to the
    current relativity, then rebased. ``decimals`` rounds loss ratios before
    dividing, as the exhibit does (0.1%: 3).
    """
    total_lr = maybe_round(sum(losses) / sum(premium_at_current_rates), decimals)
    rows = []
    for lv, p, l, n, c in zip(levels, premium_at_current_rates, losses, claim_counts, current):
        ind = maybe_round(l / p, decimals) / total_lr - 1.0
        z = square_root_credibility(n, full_credibility_claims)
        cw_change = z * ind + (1 - z) * complement_change
        rows.append((lv, ind, z, (1 + cw_change) * c))
    base = next(rel for lv, _, _, rel in rows if lv == base_level)
    return RelativityResult(
        tuple(RelativityRow(lv, ind, z, rel, rel / base) for lv, ind, z, rel in rows),
        weighted_average(current, premium_at_current_rates), tuple(premium_at_current_rates),
    )


def relativity_change_with_offbalance(
    current: Sequence[float], selected: Sequence[float], weights: Sequence[float]
) -> tuple[list[float], float, list[float]]:
    """Premium effect of new relativities and the revenue-neutral change by level.

    Returns (change by level, overall change, change by level after the base rate offset).
    Overall change = weighted average of (selected / current) - 1 (W&M App. E col. 11-13).
    ``weights`` must be premium at current rates (or exposures x current
    relativity as a proxy). Plain exposure weights give the wrong overall change.
    """
    changes = [s / c - 1.0 for s, c in zip(selected, current)]
    overall = weighted_average([1 + ch for ch in changes], weights) - 1.0
    after = [(1 + ch) / (1 + overall) - 1.0 for ch in changes]
    return changes, overall, after
