"""How good a trend fit is, and the adjustments around it.

``trend`` fits the line and gives its annual change. This module says how far
to trust it: standard errors, p-values, intervals and residual tests, with
optional season and one-time-event terms. It also has the leveraged effect of
trend on limited and excess losses, and blends of outside indices.

Selecting the trend stays with the actuary.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from ._linalg import inverse, quadratic
from .audit import Selection, value_of


# ---- Student's t, without another library ----------------------------------------

def _beta_fraction(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz's method)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)), -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def t_two_sided(t: float, dof: float) -> float:
    """Chance of a t statistic at least this far from zero when there is no effect."""
    if math.isinf(t):
        return 0.0
    x = dof / (dof + t * t)
    if x >= 1.0:
        return 1.0
    a, b = dof / 2, 0.5
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _beta_fraction(a, b, x) / a
    return 1.0 - front * _beta_fraction(b, a, 1 - x) / b


def t_critical(level: float, dof: float) -> float:
    """Half-width of a two-sided interval, in standard errors."""
    lo, hi = 0.0, 1.0
    while t_two_sided(hi, dof) > 1 - level:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_two_sided(mid, dof) > 1 - level else (lo, mid)
    return (lo + hi) / 2


# ---- regression ------------------------------------------------------------------

@dataclass(frozen=True)
class Term:
    name: str
    estimate: float
    standard_error: float
    t: float
    p_value: float


@dataclass(frozen=True)
class TrendRegression:
    kind: str  # exponential | linear
    terms: tuple[Term, ...]
    annual_change: float  # exponential: %, linear: amount
    interval: tuple[float, float]  # for the annual change
    level: float
    r_squared: float
    adjusted_r_squared: float
    sigma: float  # residual standard error, on the fitted scale
    degrees_of_freedom: int
    fitted: tuple[float, ...]
    residuals: tuple[float, ...]  # on the fitted scale
    durbin_watson: float  # near 2: independent errors; well below 2: neighboring points move together
    seasonal_factors: tuple[float, ...] | None  # by position in the year, averaging 1 (or 0 for linear)
    outliers: tuple[int, ...]  # points more than two standard errors away
    covariance: tuple[tuple[float, ...], ...]

    def term(self, name: str) -> Term:
        return next(t for t in self.terms if t.name == name)


def trend_regression(
    values: Sequence[float],
    *,
    periods_per_year: int = 4,
    kind: str = "exponential",
    last_n: int | None = None,
    seasonal: bool = False,
    level_shifts: Mapping[str, int] | None = None,
    exclude: Sequence[int] = (),
    level: float = 0.95,
    weights: Sequence[float] | None = None,
) -> TrendRegression:
    """Least squares trend with its statistics.

    With no options the annual change equals ``trend.exponential_fit`` or
    ``linear_fit``. ``seasonal`` adds a term per position in the year.
    ``level_shifts`` maps a name (a law change, a new claims system) to the
    first point it affects and measures its one-time effect. ``exclude`` drops
    points without moving the others in time. Positions count from the first
    point given, before ``last_n``. ``weights``, such as claim counts, let a
    quarter with many claims say more than a quarter with few.

    Rolling-year points overlap, so their errors are not independent: the
    p-values and intervals are then too favorable, which the Durbin-Watson
    statistic will show. Use separate quarters or years to test significance.
    """
    if kind not in ("exponential", "linear"):
        raise ValueError(f"unknown trend kind '{kind}'")
    n_all = len(values)
    start = n_all - last_n if last_n else 0
    if start < 0:
        raise ValueError("last_n is more than the number of points")
    used = [i for i in range(start, n_all) if i not in set(exclude)]
    if kind == "exponential" and any(values[i] <= 0 for i in used):
        raise ValueError("an exponential trend needs positive values")
    names = ["intercept", "trend"]
    columns: list[Callable[[int], float]] = [lambda i: 1.0, lambda i: float(i - start)]
    if seasonal:
        for s in range(1, periods_per_year):
            names.append(f"season {s + 1}")
            columns.append(lambda i, s=s: 1.0 if i % periods_per_year == s else 0.0)
    for name, first in (level_shifts or {}).items():
        names.append(name)
        columns.append(lambda i, first=first: 1.0 if i >= first else 0.0)
    x = [[c(i) for c in columns] for i in used]
    y = [math.log(values[i]) if kind == "exponential" else float(values[i]) for i in used]
    given = [1.0] * len(used) if weights is None else [float(weights[i]) for i in used]
    if min(given, default=1.0) <= 0:
        raise ValueError("every point used needs a positive weight; exclude the others")
    w = [v * len(given) / sum(given) for v in given]  # averaging 1, so equal weights change nothing
    k = len(names)
    dof = len(used) - k
    if dof < 1:
        raise ValueError(f"{len(used)} points cannot support {k} terms and leave anything to measure error with")
    inv = inverse([[sum(u * r[a] * r[b] for u, r in zip(w, x)) for b in range(k)] for a in range(k)])
    xy = [sum(u * r[a] * v for u, r, v in zip(w, x, y)) for a in range(k)]
    beta = [sum(inv[a][b] * xy[b] for b in range(k)) for a in range(k)]
    fit = [sum(b * v for b, v in zip(beta, r)) for r in x]
    res = [a - b for a, b in zip(y, fit)]
    ss = sum(u * e * e for u, e in zip(w, res))
    mean = sum(u * v for u, v in zip(w, y)) / len(y)
    total = sum(u * (v - mean) ** 2 for u, v in zip(w, y))
    r2 = 1.0 - ss / total if total else 1.0
    s2 = ss / dof
    cov = [[s2 * v for v in row] for row in inv]
    terms = []
    for a, name in enumerate(names):
        se = math.sqrt(max(cov[a][a], 0.0))
        t = beta[a] / se if se else math.copysign(math.inf, beta[a])
        terms.append(Term(name, beta[a], se, t, t_two_sided(t, dof)))
    half = t_critical(level, dof) * terms[1].standard_error

    def annual(b: float) -> float:
        return math.exp(b * periods_per_year) - 1.0 if kind == "exponential" else b * periods_per_year
    season = None
    if seasonal:
        raw = [0.0] + beta[2: 1 + periods_per_year]
        middle = sum(raw) / len(raw)
        season = tuple(math.exp(v - middle) if kind == "exponential" else v - middle for v in raw)
        if kind == "exponential":
            season = tuple(v * len(season) / sum(season) for v in season)
    sigma = math.sqrt(s2)
    return TrendRegression(
        kind, tuple(terms), annual(beta[1]), (annual(beta[1] - half), annual(beta[1] + half)), level, r2,
        1.0 - (1.0 - r2) * (len(used) - 1) / dof, sigma, dof, tuple(math.exp(v) if kind == "exponential" else v for v in fit), tuple(res),
        sum((b - a) ** 2 for a, b in zip(res, res[1:])) / sum(e * e for e in res) if ss else 2.0, season,
        tuple(i for i, e in zip(used, res) if sigma and abs(e) > 2 * sigma), tuple(map(tuple, cov)))


def seasonality_test(values: Sequence[float], *, periods_per_year: int = 4, kind: str = "exponential", last_n: int | None = None) -> tuple[float, float]:
    """(F statistic, p-value) for whether season terms belong in the trend."""
    plain = trend_regression(values, periods_per_year=periods_per_year, kind=kind, last_n=last_n)
    full = trend_regression(values, periods_per_year=periods_per_year, kind=kind, last_n=last_n, seasonal=True)
    a, b = sum(e * e for e in plain.residuals), sum(e * e for e in full.residuals)
    d1, d2 = periods_per_year - 1, full.degrees_of_freedom
    if b <= 0:
        return math.inf, 0.0
    f = max((a - b) / d1 / (b / d2), 0.0)
    return f, _f_upper(f, d1, d2)


def _f_upper(f: float, d1: int, d2: int) -> float:
    x = d2 / (d2 + d1 * f)
    if x >= 1.0:
        return 1.0
    if x <= 0.0:
        return 0.0
    a, b = d2 / 2, d1 / 2
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _beta_fraction(a, b, x) / a
    return 1.0 - front * _beta_fraction(b, a, 1 - x) / b


def projection_interval(fit: TrendRegression, position: float, level: float | None = None) -> tuple[float, float, float]:
    """(low, expected, high) for a new observation ``position`` periods after the first fitted point.

    For fits without season or event terms.
    """
    if len(fit.terms) != 2:
        raise ValueError("projection intervals are for a plain trend, without season or event terms")
    row = [1.0, position]
    centre = fit.terms[0].estimate + fit.terms[1].estimate * position
    half = t_critical(level or fit.level, fit.degrees_of_freedom) * math.sqrt(fit.sigma ** 2 + quadratic(row, fit.covariance))
    out = (centre - half, centre, centre + half)
    return tuple(math.exp(v) for v in out) if fit.kind == "exponential" else out  # type: ignore[return-value]


# ---- trend at limits -------------------------------------------------------------

@dataclass(frozen=True)
class LeveragedTrend:
    ground_up: float
    limited: float  # losses capped at the limit
    excess: float | None  # losses above it; None when there are none now


def leveraged_trend(losses: Sequence[float], limit: float, ground_up_trend: float | Selection, years: float = 1.0) -> LeveragedTrend:
    """What a ground-up severity trend does below and above a fixed limit.

    Every claim grows by the same trend. Losses under the limit grow by less,
    because large claims are already capped, and losses above it by more. The
    trends returned are for the whole period of ``years``, not a year.
    """
    if limit <= 0:
        raise ValueError("the limit must be positive")
    g = (1.0 + value_of(ground_up_trend)) ** years
    below, above = sum(min(x, limit) for x in losses), sum(max(x - limit, 0.0) for x in losses)
    if below <= 0:
        raise ValueError("there are no losses to trend")
    top = sum(max(x * g - limit, 0.0) for x in losses)
    return LeveragedTrend(g - 1.0, sum(min(x * g, limit) for x in losses) / below - 1.0, top / above - 1.0 if above > 0 else None)


def leveraged_trend_from_severity(limited_severity: Callable[[float], float], mean: float, limit: float, ground_up_trend: float | Selection, years: float = 1.0) -> LeveragedTrend:
    """The same from a fitted severity curve: ``limited_severity(L)`` = E[min(X, L)].

    After growth g, E[min(gX, L)] = g x E[min(X, L / g)].
    """
    g = (1.0 + value_of(ground_up_trend)) ** years
    now, later = limited_severity(limit), g * limited_severity(limit / g)
    above = mean - now
    return LeveragedTrend(g - 1.0, later / now - 1.0, (g * mean - later) / above - 1.0 if above > 1e-12 * mean else None)


# ---- outside indices -------------------------------------------------------------

@dataclass(frozen=True)
class BlendedIndex:
    values: tuple[float, ...]  # first point = 1
    weights: Mapping[str, float]
    annual_change_by_index: Mapping[str, float]  # fitted, per index


def blend_indices(indices: Mapping[str, Sequence[float]], weights: Mapping[str, float], *, periods_per_year: int = 4) -> BlendedIndex:
    """One cost index from several, e.g. 60% medical care and 40% wages.

    Each index is restated to 1 at the first point and then averaged with
    fixed weights, which must add to 1.
    """
    from .trend import exponential_fit
    if set(indices) != set(weights):
        raise ValueError("every index needs a weight, and every weight an index")
    if abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ValueError(f"the weights add to {sum(weights.values()):.4f}, not 1")
    lengths = {len(v) for v in indices.values()}
    if len(lengths) != 1:
        raise ValueError("the indices must cover the same periods")
    n = lengths.pop()
    values = tuple(sum(weights[k] * v[i] / v[0] for k, v in indices.items()) for i in range(n))
    return BlendedIndex(values, dict(weights), {k: exponential_fit(v, periods_per_year).annual_change for k, v in indices.items()})


def credibility_weighted_trend(own: float | Selection, outside: float | Selection, credibility: float | Selection) -> float:
    """Own trend x Z + outside trend x (1 - Z)."""
    z = value_of(credibility)
    if not 0.0 <= z <= 1.0:
        raise ValueError("credibility must be between 0 and 1")
    return z * value_of(own) + (1.0 - z) * value_of(outside)
