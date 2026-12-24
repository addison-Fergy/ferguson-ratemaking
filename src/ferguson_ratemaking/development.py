"""Loss development with the chain ladder method (W&M ch. 6).

A triangle maps each origin period (accident year) to its cumulative losses
at successive ages. Which average to use, the selected factors and the tail
are selections and must be passed in explicitly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .rounding import maybe_round


@dataclass(frozen=True)
class Triangle:
    ages: tuple[int, ...]  # e.g. (15, 27, 39, 51, 63) months
    rows: Mapping[int, tuple[float, ...]]  # origin -> cumulative values, oldest age first

    def __post_init__(self) -> None:
        for origin, vals in self.rows.items():
            if len(vals) > len(self.ages):
                raise ValueError(f"origin {origin} has more values than ages")

    @property
    def origins(self) -> list[int]:
        return sorted(self.rows)

    def latest(self, origin: int) -> tuple[int, float]:
        """(age, value) on the latest diagonal for an origin."""
        vals = self.rows[origin]
        if not vals:
            raise ValueError(f"origin {origin} has no observed values")
        return self.ages[len(vals) - 1], vals[-1]

    def link_ratios(self) -> dict[int, list[float | None]]:
        """Age-to-age factors per origin; None where the next age is not yet observed or nothing was there to grow from."""
        out: dict[int, list[float | None]] = {}
        for o in self.origins:
            v = self.rows[o]
            out[o] = [v[j + 1] / v[j] if j + 1 < len(v) and v[j] else None for j in range(len(self.ages) - 1)]
        return out

    def column(self, j: int) -> list[tuple[int, float, float]]:
        """(origin, value at age j, value at age j+1) for origins observed at both."""
        return [
            (o, self.rows[o][j], self.rows[o][j + 1])
            for o in self.origins
            if len(self.rows[o]) > j + 1
        ]


def _factors(
    tri: Triangle, j: int, latest_n: int | None, decimals: int | None = None
) -> list[tuple[float, float, float]]:
    """(earlier, later, link ratio) for column j. ``decimals`` rounds each link
    ratio first, as exhibits that average the displayed ratios do (W&M 6.12).
    An origin with nothing at the earlier age has no ratio and is left out."""
    col = [(o, a, b) for o, a, b in tri.column(j) if a]
    if latest_n is not None:
        col = col[-latest_n:]
    return [(a, b, maybe_round(b / a, decimals)) for _, a, b in col]


def simple_average(tri: Triangle, j: int, latest_n: int | None = None, decimals: int | None = None) -> float:
    f = [r for _, _, r in _factors(tri, j, latest_n, decimals)]
    return sum(f) / len(f)


def volume_weighted_average(tri: Triangle, j: int, latest_n: int | None = None) -> float:
    """Sum of losses at the later age / sum at the earlier age, same origins."""
    col = tri.column(j) if latest_n is None else tri.column(j)[-latest_n:]
    return sum(b for _, _, b in col) / sum(a for _, a, _ in col)


def geometric_average(tri: Triangle, j: int, latest_n: int | None = None, decimals: int | None = None) -> float:
    f = [r for _, _, r in _factors(tri, j, latest_n, decimals)]
    if min(f, default=1.0) < 0:
        raise ValueError(
            f"losses change sign after {tri.ages[j]} months; a triangle must hold running totals, not each period's change"
        )
    if 0 in f:
        return 0.0
    return math.exp(sum(math.log(x) for x in f) / len(f))


def average_excluding_high_low(tri: Triangle, j: int, latest_n: int | None = None, decimals: int | None = None) -> float:
    """Straight average after dropping the single highest and lowest factor.

    Needs at least three factors; raises ValueError otherwise.
    """
    f = sorted(r for _, _, r in _factors(tri, j, latest_n, decimals))
    if len(f) < 3:
        raise ValueError("excluding high and low needs at least three factors")
    f = f[1:-1]
    return sum(f) / len(f)


AVERAGES = {
    "simple": simple_average,
    "volume_weighted": volume_weighted_average,
    "geometric": geometric_average,
    "excl_hi_lo": average_excluding_high_low,
}


def average_table(tri: Triangle, latest_ns: Sequence[int | None] = (None, 3, 4)) -> dict[str, list[float]]:
    """All standard averages for every age column: the 'averages' block of a development exhibit."""
    out: dict[str, list[float]] = {}
    n_cols = len(tri.ages) - 1
    for name, fn in AVERAGES.items():
        for n in latest_ns:
            key = name if n is None else f"{name}_latest_{n}"
            vals = []
            for j in range(n_cols):
                try:
                    vals.append(fn(tri, j, n))
                except (ZeroDivisionError, ValueError):
                    vals.append(float("nan"))
            out[key] = vals
    return out


def age_to_ultimate(
    selected_age_to_age: Sequence[float], tail: float = 1.0, decimals: int | None = None
) -> list[float]:
    """Cumulative development factors (CDFs): product of selected factors from each age through the tail.

    ``selected_age_to_age[j]`` develops age j to age j+1. Returns one CDF per
    age, len(selected) + 1 values, the last being the tail itself.
    ``decimals`` rounds each cumulative product before the next multiplication,
    as exhibits do (W&M Appendix B: 1.0362 x 1.0186 = 1.0555, not 1.0554).
    """
    cdfs = [maybe_round(tail, decimals)]
    for f in reversed(selected_age_to_age):
        cdfs.append(maybe_round(cdfs[-1] * f, decimals))
    return list(reversed(cdfs))


@dataclass(frozen=True)
class UltimateRow:
    origin: int
    age: int
    reported: float
    cdf: float
    ultimate: float

    @property
    def ibnr(self) -> float:
        return self.ultimate - self.reported


def chain_ladder_ultimates(tri: Triangle, cdfs: Sequence[float]) -> list[UltimateRow]:
    """Ultimate = latest diagonal x age-to-ultimate factor for its age."""
    rows = []
    for o in tri.origins:
        age, val = tri.latest(o)
        cdf = cdfs[tri.ages.index(age)]
        rows.append(UltimateRow(o, age, val, cdf, val * cdf))
    return rows


def bornhuetter_ferguson_ultimate(
    reported: float, expected_ultimate: float, cdf: float, decimals: int | None = None
) -> float:
    """Reported + expected unreported: reported + expected x (1 - 1/CDF).

    ``decimals`` rounds the percent unreported, as exhibits do (W&M App. C: 47.9%, i.e. 3).
    """
    return reported + expected_ultimate * maybe_round(1.0 - 1.0 / cdf, decimals)
