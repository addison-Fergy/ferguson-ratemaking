"""Bringing historical premium to current rate level (W&M ch. 5).

Implements the parallelogram method in its general form: any policy term,
calendar-year (earned) or policy-year aggregation, any number of rate
changes. Writing is assumed uniform over time, which is the method's core
assumption; use extension of exposures when policy data allows.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from .audit import Step


@dataclass(frozen=True)
class RateChange:
    effective: float  # decimal year
    change: float  # +0.05 for a 5% increase


@dataclass(frozen=True)
class RateLevelPeriod:
    start: float  # decimal year the level took effect (-inf for the initial level)
    index: float  # cumulative rate level index (initial level = 1.00)


from .rounding import maybe_round as _rnd


def rate_level_indices(
    changes: Sequence[RateChange], initial_index: float = 1.0, decimals: int | None = None
) -> list[RateLevelPeriod]:
    """Cumulative rate level index after each change, oldest first.

    ``decimals``: exhibit convention. Many filings (and W&M Appendix A) round
    each cumulative index before using it in the next step; pass 4 to match
    them exactly. ``None`` keeps full precision.
    """
    ordered = sorted(changes, key=lambda c: c.effective)
    levels = [RateLevelPeriod(float("-inf"), initial_index)]
    idx = initial_index
    for c in ordered:
        idx = _rnd(idx * (1.0 + c.change), decimals)
        levels.append(RateLevelPeriod(c.effective, idx))
    return levels


def _integral_clamped_ramp(d: float, term: float, a: float, b: float) -> float:
    """Integral over u in [a, b] of clamp((u - d) / term, 0, 1).

    That integrand is the share of exposure being earned at time u that was
    written on or after time d (uniform writing, policy length `term`).
    """
    if d == float("-inf"):
        return b - a

    def antiderivative(u: float) -> float:
        # piecewise: 0 before d; (u-d)^2/(2 term) on [d, d+term]; then linear
        if u <= d:
            return 0.0
        if u <= d + term:
            return (u - d) ** 2 / (2.0 * term)
        return term / 2.0 + (u - d - term)

    return antiderivative(b) - antiderivative(a)


def share_written_on_or_after(
    d: float, period_start: float, period_end: float, term: float,
    basis: Literal["calendar", "policy"] = "calendar",
) -> float:
    """Share of the period's exposure written on or after date d.

    calendar: share of calendar-period *earned* exposure (parallelogram areas).
    policy:   share of policy-period *written* exposure (vertical lines).
    """
    length = period_end - period_start
    if basis == "policy":
        return min(1.0, max(0.0, (period_end - d) / length)) if d != float("-inf") else 1.0
    return _integral_clamped_ramp(d, term, period_start, period_end) / length


@dataclass(frozen=True)
class OnLevelResult:
    period_start: float
    period_end: float
    portions: tuple[float, ...]  # share of period at each rate level, oldest first
    indices: tuple[float, ...]
    average_index: float
    current_index: float
    factor: float  # on-level factor = current_index / average_index
    steps: tuple[Step, ...] = ()


def parallelogram_onlevel_factor(
    changes: Sequence[RateChange],
    period_start: float,
    period_end: float,
    term: float = 1.0,
    basis: Literal["calendar", "policy"] = "calendar",
    decimals: int | None = None,
) -> OnLevelResult:
    """On-level factor for one historical period via the parallelogram method.

    Multiply the period's earned (calendar) or written (policy) premium by
    ``factor`` to restate it at the current rate level. ``decimals`` rounds
    the cumulative and average indices the way exhibits often do.
    """
    levels = rate_level_indices(changes, decimals=decimals)
    after = [share_written_on_or_after(l.start, period_start, period_end, term, basis) for l in levels]
    after.append(0.0)
    portions = tuple(after[i] - after[i + 1] for i in range(len(levels)))
    indices = tuple(l.index for l in levels)
    avg = _rnd(sum(p * i for p, i in zip(portions, indices)), decimals)
    current = indices[-1]
    steps = (
        Step("portions", portions, "area of period written at each rate level", {"basis": basis, "term": term}, "W&M ch. 5"),
        Step("average_index", avg, "sum(portion_i * index_i)", {"indices": indices}, "W&M ch. 5"),
        Step("on_level_factor", current / avg, "current index / average index", {"current": current}, "W&M ch. 5"),
    )
    return OnLevelResult(period_start, period_end, portions, indices, avg, current, current / avg, steps)


def on_level_premium(premium: float, result: OnLevelResult) -> float:
    return premium * result.factor
