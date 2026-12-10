"""Capping, premium transition and rate impact (dislocation) (W&M ch. 13-14).

* :func:`level_changes` and :func:`cap_level_change` reproduce W&M Tables
  14.10-14.13: limit the premium change for any level of one variable and
  rebalance through the base rate so the overall change still holds.
* :func:`capped_changes_exact` does the same for any number of capped levels
  (or any caps and floors) by solving for the balancing factor directly.
* :func:`transition_schedule` is a premium transition rule (W&M ch. 14).
* :func:`dislocation` summarizes the per-policy premium change distribution
  that filings show as a histogram or "disruption" table.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .audit import Selection, value_of
from .implementation import weighted_average
from .rounding import maybe_round


@dataclass(frozen=True)
class LevelChanges:
    relativity_change: tuple[float, ...]
    average_relativity_change: float  # premium-weighted
    offbalance: float
    total_change: tuple[float, ...]
    proposed_premium: tuple[float, ...]


def level_changes(
    premium: Sequence[float],
    current: Sequence[float],
    selected: Sequence[float],
    overall_change: float | Selection,
    decimals: int | None = None,
) -> LevelChanges:
    """Total change by level when one variable's relativities change (W&M Table 14.10).

    total = (selected / current) x off-balance x (1 + overall) - 1, with
    off-balance = 1 / premium-weighted average relativity change.
    ``decimals`` rounds the relativity changes, their average, the off-balance
    and the total changes as displayed, and carries the rounded values forward
    (W&M: 4, i.e. percentages to 0.01%).
    """
    o = value_of(overall_change)
    rel = [maybe_round(s / c - 1.0, decimals) for s, c in zip(selected, current)]
    avg = maybe_round(weighted_average(rel, premium), decimals)
    ob = maybe_round(1.0 / (1.0 + avg), decimals)
    tot = [maybe_round((1 + r) * ob * (1 + o) - 1, decimals) for r in rel]
    return LevelChanges(tuple(rel), avg, ob, tuple(tot), tuple(p * (1 + t) for p, t in zip(premium, tot)))


@dataclass(frozen=True)
class CappedLevels:
    uncapped: LevelChanges
    shortfall: float
    base_adjustment: float  # factor on the base rate after capping (times the original off-balance)
    relativity_adjustment: tuple[float, ...]  # factor applied to each level's selected relativity
    final_relativities: tuple[float, ...]
    final_offbalance: float  # original off-balance x base adjustment
    final_change: tuple[float, ...]  # total change by level after capping
    over_cap_after: tuple[int, ...]  # levels the rebalancing pushed over the cap (W&M's one pass can)


def cap_level_change(
    premium: Sequence[float],
    current: Sequence[float],
    selected: Sequence[float],
    overall_change: float | Selection,
    cap: float,
    base_index: int,
    decimals: int | None = None,
) -> CappedLevels:
    """W&M's one-pass capping procedure (Tables 14.11 and 14.13).

    Non-base levels over the cap: their relativity is cut to hit the cap, the
    shortfall is spread over the uncapped levels through the base rate, and
    the capped relativities are cut again to undo that base rate increase.
    Base level over the cap: the base rate is cut to hit the cap, and the
    other levels' relativities are raised to recover the shortfall and undo
    the base rate cut.
    """
    o = value_of(overall_change)
    lc = level_changes(premium, current, selected, o, decimals)
    n = len(premium)
    over = [i for i in range(n) if lc.total_change[i] > cap + 1e-12]
    shortfall = sum(premium[i] * (lc.total_change[i] - cap) for i in over)
    if not over:
        return CappedLevels(lc, 0.0, 1.0, (1.0,) * n, tuple(selected), lc.offbalance, lc.total_change, ())
    if base_index in over:
        if len(over) > 1:
            raise ValueError("base and non-base levels both over the cap; use capped_changes_exact")
        base_adj = (1 + cap) / (1 + lc.total_change[base_index])
        others = [i for i in range(n) if i != base_index]
        uncapped_prem = sum(lc.proposed_premium[i] for i in others)
        rel_up = (1 + shortfall / uncapped_prem) / base_adj
        adj = tuple(1.0 if i == base_index else rel_up for i in range(n))
    else:
        uncapped_prem = sum(lc.proposed_premium[i] for i in range(n) if i not in over)
        base_adj = 1 + shortfall / uncapped_prem
        capped_rel = {i: (1 + cap) / (lc.offbalance * (1 + o)) * current[i] for i in over}
        adj = tuple((capped_rel[i] / base_adj) / selected[i] if i in over else 1.0 for i in range(n))
    final = tuple(s * a for s, a in zip(selected, adj))
    fob = lc.offbalance * base_adj
    change = tuple((f / c) * fob * (1 + o) - 1 for f, c in zip(final, current))
    if base_index in over:
        change = tuple(cap if i == base_index else ch for i, ch in enumerate(change))
    after = tuple(i for i, ch in enumerate(change) if ch > cap + 1e-9)
    return CappedLevels(lc, shortfall, base_adj, adj, final, fob, change, after)


def capped_changes_exact(
    premium: Sequence[float],
    uncapped_change: Sequence[float],
    target_change: float,
    cap: float | None = None,
    floor: float | None = None,
    tolerance: float = 1e-12,
) -> tuple[list[float], float]:
    """Cap (and floor) per-segment changes and rebalance the rest to the target exactly.

    Finds k so that sum(P_i x clip((1 + c_i) k - 1, floor, cap)) = sum(P_i) x (1 + target).
    Works for any number of capped segments, a cap on the base level, or
    per-policy caps when segments are policies. Returns (final changes, k).
    """
    total = sum(premium)
    goal = total * (1 + target_change)

    def clip(x: float) -> float:
        if cap is not None:
            x = min(x, cap)
        if floor is not None:
            x = max(x, floor)
        return x

    def f(k: float) -> float:
        return sum(p * (1 + clip((1 + c) * k - 1)) for p, c in zip(premium, uncapped_change)) - goal

    lo, hi = 1e-6, 1.0
    while f(hi) < 0:
        hi *= 2
        if hi > 1e6:
            raise ValueError("target not reachable under the cap")
    while f(lo) > 0:
        lo /= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tolerance:
            break
    k = (lo + hi) / 2
    return [clip((1 + c) * k - 1) for c in uncapped_change], k


def transition_schedule(total_change: float, max_increase: float | None = None, max_decrease: float | None = None) -> list[float]:
    """Renewal-by-renewal changes under a premium transition rule (W&M ch. 14).

    A 20% change with a 15% cap gives [0.15, 0.0435] (1.20 / 1.15 - 1).
    """
    remaining = 1 + total_change
    steps = []
    while abs(remaining - 1) > 1e-12:
        step = remaining - 1
        if max_increase is not None:
            step = min(step, max_increase)
        if max_decrease is not None:
            step = max(step, -max_decrease)
        steps.append(step)
        remaining /= 1 + step
        if len(steps) > 100:
            raise ValueError("transition does not converge")
    return steps or [0.0]


def rerate_multiplicative(current_premium: float, additive: float, factor_ratios: Sequence[float]) -> float:
    """Proposed premium when only multiplicative pieces change; additive premium unchanged.

    (current - additive) x product(proposed factor / current factor) + additive.
    The common way filings show a sample policy's change when the full rater is not shown.
    """
    prod = 1.0
    for r in factor_ratios:
        prod *= r
    return (current_premium - additive) * prod + additive


@dataclass(frozen=True)
class Band:
    low: float | None  # change > low (None: unbounded)
    high: float | None  # change <= high
    policies: int
    current_premium: float
    proposed_premium: float

    @property
    def label(self) -> str:
        lo = "" if self.low is None else f"{self.low:+.1%}"
        hi = "" if self.high is None else f"{self.high:+.1%}"
        return f"{lo or '<'} to {hi or '>'}".strip()


@dataclass(frozen=True)
class Dislocation:
    bands: tuple[Band, ...]
    policies: int
    overall_change: float  # total proposed / total current - 1
    average_change: float  # straight average of policy changes
    minimum_change: float
    maximum_change: float
    largest_dollar_increase: float
    share_increase: float
    share_decrease: float


def dislocation(
    current: Sequence[float],
    proposed: Sequence[float],
    breakpoints: Sequence[float] = (-0.25, -0.10, -0.05, 0.0, 0.05, 0.10, 0.25),
) -> Dislocation:
    """Distribution of per-policy premium change (the filing's rate impact histogram).

    Bands are (-inf, b0], (b0, b1], ..., (b_last, inf). A change of exactly 0
    falls in the band whose upper edge is 0.
    """
    changes = [p / c - 1 for c, p in zip(current, proposed)]
    edges: list[float | None] = [None, *breakpoints, None]
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = [i for i, ch in enumerate(changes)
               if (lo is None or ch > lo + 1e-12) and (hi is None or ch <= hi + 1e-12)]
        bands.append(Band(lo, hi, len(idx), sum(current[i] for i in idx), sum(proposed[i] for i in idx)))
    n = len(changes)
    return Dislocation(
        tuple(bands), n, sum(proposed) / sum(current) - 1, sum(changes) / n, min(changes), max(changes),
        max(p - c for c, p in zip(current, proposed)),
        sum(1 for c in changes if c > 1e-12) / n, sum(1 for c in changes if c < -1e-12) / n,
    )
