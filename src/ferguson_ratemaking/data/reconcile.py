"""Do our totals agree with someone else's, and what do the triangles say about claims handling?

The outside totals are usually the annual statement: State Page 14 for premium
and losses by line and state, Schedule P by accident year.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..development import Triangle
from .schema import Definitions


@dataclass(frozen=True)
class Tie:
    key: tuple[Any, ...]
    measure: str
    ours: float
    theirs: float
    ok: bool

    @property
    def difference(self) -> float:
        return self.ours - self.theirs

    @property
    def percent(self) -> float | None:
        return None if self.theirs == 0 else self.ours / self.theirs - 1


@dataclass(frozen=True)
class Reconciliation:
    source: str
    ties: tuple[Tie, ...]
    only_ours: tuple[tuple[Any, ...], ...]
    only_theirs: tuple[tuple[Any, ...], ...]
    definition_differences: tuple[str, ...]
    explained: Mapping[str, str]

    @property
    def ok(self) -> bool:
        """Every pair is within tolerance, nothing is missing, and the two sides mean the same thing."""
        return (all(t.ok for t in self.ties) and not self.only_ours and not self.only_theirs
                and all(d.split(":")[0] in self.explained for d in self.definition_differences))

    @property
    def breaks(self) -> tuple[Tie, ...]:
        return tuple(sorted((t for t in self.ties if not t.ok), key=lambda t: -abs(t.difference)))


def reconcile(
    ours: pd.DataFrame,
    theirs: pd.DataFrame,
    *,
    on: Sequence[str],
    measures: Sequence[str],
    source: str,
    tolerance: float = 0.005,
    floor: float = 1.0,
    our_definitions: Definitions = Definitions(),
    their_definitions: Definitions = Definitions(),
    explained: Mapping[str, str] | None = None,
) -> Reconciliation:
    """Compare totals by ``on``. A pair ties within ``tolerance`` or ``floor`` units, whichever is larger.

    Different definitions (net against direct, say) stop the reconciliation from
    passing even when the numbers happen to agree, unless ``explained`` gives the
    reason for that difference.
    """
    on, measures = list(on), list(measures)
    a, b = (f.groupby(on, dropna=False)[measures].sum() for f in (ours, theirs))
    tup = lambda k: k if isinstance(k, tuple) else (k,)
    ties = []
    for k in a.index.intersection(b.index):
        for m in measures:
            x, y = float(a.at[k, m]), float(b.at[k, m])
            ties.append(Tie(tup(k), m, x, y, abs(x - y) <= max(abs(y) * tolerance, floor)))
    return Reconciliation(source, tuple(ties), tuple(tup(k) for k in a.index.difference(b.index)),
                          tuple(tup(k) for k in b.index.difference(a.index)),
                          our_definitions.differences(their_definitions), dict(explained or {}))


# ---- what the triangles say ------------------------------------------------------

@dataclass(frozen=True)
class Signal:
    measure: str
    age: int
    origin: int
    value: float
    usual: float  # average of the earlier origins at that age
    message: str


@dataclass(frozen=True)
class Diagnostics:
    """Ratios that stay level down each column when claims handling is steady."""

    paid_to_incurred: Triangle
    closure_rate: Triangle
    average_case: Triangle  # case reserve per open claim
    average_paid: Triangle  # paid per claim closed with payment
    signals: tuple[Signal, ...]


def _ratio(top: Triangle, bottom: Triangle) -> Triangle:
    return Triangle(top.ages, {o: tuple(a / b if b else math.nan for a, b in zip(top.rows[o], bottom.rows[o])) for o in top.origins})


def triangle_diagnostics(
    paid: Triangle, incurred: Triangle, reported: Triangle, closed: Triangle, closed_with_pay: Triangle,
    *, severity_trend: float = 0.0, limit: float = 0.10,
) -> Diagnostics:
    """Signs of a change in settlement speed or case reserve adequacy.

    The two shares (paid to incurred, closure rate) signal when the latest
    diagonal is more than ``limit`` (absolute) from the average of the earlier
    origins at that age, the two averages when it is more than 2 x ``limit``
    (relative) after ``severity_trend`` a year is taken out. These are the
    changes a Berquist-Sherman adjustment is for (W&M ch. 6).
    """
    case = Triangle(paid.ages, {o: tuple(i - p for i, p in zip(incurred.rows[o], paid.rows[o])) for o in paid.origins})
    open_ = Triangle(paid.ages, {o: tuple(r - c for r, c in zip(reported.rows[o], closed.rows[o])) for o in paid.origins})
    shares = {"paid to incurred": _ratio(paid, incurred), "closure rate": _ratio(closed, reported)}
    averages = {"average case reserve": _ratio(case, open_), "average paid": _ratio(paid, closed_with_pay)}
    out: list[Signal] = []
    for name, tri in {**shares, **averages}.items():
        for j, age in enumerate(tri.ages):
            col = [(o, tri.rows[o][j]) for o in tri.origins if len(tri.rows[o]) > j and not math.isnan(tri.rows[o][j])]
            if len(col) < 4:
                continue
            (last, value), before = col[-1], col[:-1]
            if len(tri.rows[last]) != j + 1:
                continue  # the latest diagonal has no value here
            if name in shares:
                usual = sum(v for _, v in before) / len(before)
                off, big = value - usual, limit
                text = f"{name} at {age} months is {value:.0%} for {last}, against {usual:.0%} before"
            else:
                usual = sum(v * (1 + severity_trend) ** (last - o) for o, v in before) / len(before)
                off, big = (value / usual - 1 if usual else 0.0), 2 * limit
                text = f"{name} at {age} months is {value:,.0f} for {last}, against {usual:,.0f} expected"
            if abs(off) > big:
                out.append(Signal(name, age, last, value, usual, text))
    return Diagnostics(shares["paid to incurred"], shares["closure rate"], averages["average case reserve"], averages["average paid"], tuple(out))


@dataclass(frozen=True)
class Outlier:
    where: str
    value: float
    usual: float
    score: float  # robust standard deviations away


def link_ratio_outliers(tri: Triangle, limit: float = 3.5) -> tuple[Outlier, ...]:
    """Link ratios far from the others at their age, by median and median deviation."""
    out = []
    for j in range(len(tri.ages) - 1):
        col = [(o, b / a) for o, a, b in tri.column(j) if a > 0 and b > 0]
        if len(col) < 4:
            continue
        logs = np.log([r for _, r in col])
        mid = float(np.median(logs))
        spread = max(1.4826 * float(np.median(np.abs(logs - mid))), 0.005)  # half a percent: below that nothing is unusual
        for (o, r), x in zip(col, logs):
            score = (x - mid) / spread
            if abs(score) > limit:
                out.append(Outlier(f"{o} {tri.ages[j]}-{tri.ages[j + 1]}", r, math.exp(mid), float(score)))
    return tuple(sorted(out, key=lambda x: -abs(x.score)))


def trend_outliers(values: Sequence[float], labels: Sequence[Any] | None = None, limit: float = 3.5) -> tuple[Outlier, ...]:
    """Points far from the exponential trend through the others (each point judged with itself left out)."""
    y = np.asarray(values, float)
    if (y <= 0).any():
        raise ValueError("trend points must be above 0")
    n, x, ly = len(y), np.arange(len(y), dtype=float), np.log(y)
    if n < 6:
        return ()
    names = [str(v) for v in (labels if labels is not None else range(1, n + 1))]
    out = []
    for i in range(n):
        keep = np.arange(n) != i
        slope, start = np.polyfit(x[keep], ly[keep], 1)
        rest = ly[keep] - (start + slope * x[keep])
        dx = x[keep] - x[keep].mean()
        se = math.sqrt(float(rest @ rest) / (n - 3) * (1 + 1 / (n - 1) + (x[i] - x[keep].mean()) ** 2 / float(dx @ dx)))
        score = (ly[i] - (start + slope * x[i])) / max(se, 1e-9)
        if abs(score) > limit and abs(ly[i] - (start + slope * x[i])) > 0.005:
            out.append(Outlier(names[i], float(y[i]), math.exp(start + slope * x[i]), float(score)))
    return tuple(sorted(out, key=lambda o: -abs(o.score)))
