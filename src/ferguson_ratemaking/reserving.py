"""Ultimate loss methods beyond the plain chain ladder, and how uncertain they are.

``development`` holds the chain ladder and Bornhuetter-Ferguson. This module
adds the methods an actuary reaches for when those two are not enough:

- Cape Cod and Benktander, when recent years are thin
- fitted tails, when the oldest year is not finished
- Clark's growth curves, which give development, tail and error in one model
- Berquist-Sherman, when case reserving or claim closing speed has changed
- Mack and bootstrap error estimates for the chain ladder

Sources: Friedland, "Estimating Unpaid Claims Using Basic Techniques" (CAS);
Clark, "LDF Curve-Fitting and Stochastic Reserving" (CAS Forum, Fall 2003);
Berquist and Sherman (PCAS 1977); Mack (ASTIN Bulletin 1993); England and
Verrall (Insurance: Mathematics and Economics 1999).

Which method to use is a selection. Nothing here picks one.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from ._linalg import inverse, quadratic
from .audit import Selection, value_of
from .development import Triangle, bornhuetter_ferguson_ultimate, volume_weighted_average


# ---- Cape Cod and Benktander -----------------------------------------------------

@dataclass(frozen=True)
class CapeCodRow:
    origin: int
    exposure: float
    reported: float
    cdf: float
    used_up: float  # exposure x percent reported
    loss_ratio: float  # this origin's own reported / used up, at the common level
    expected_loss_ratio: float  # applied to this origin, at its own level
    expected: float
    ultimate: float


@dataclass(frozen=True)
class CapeCod:
    rows: tuple[CapeCodRow, ...]
    expected_loss_ratio: float  # all origins, at the common level

    @property
    def ultimate(self) -> float:
        return sum(r.ultimate for r in self.rows)


def cape_cod(
    exposure: Mapping[int, float],
    reported: Mapping[int, float],
    cdf: Mapping[int, float],
    *,
    to_common_level: Mapping[int, float] | None = None,
    decay: float | Selection = 1.0,
    minimum_cdf: float | None = 1.0,
) -> CapeCod:
    """Expected loss ratio from the data itself, then Bornhuetter-Ferguson with it.

    ``exposure`` is premium at current rates (or any measure of expected loss).
    ``to_common_level`` multiplies each origin's losses to one cost level, e.g.
    loss trend to the latest year; the expected losses are brought back to the
    origin's own level. ``decay`` below 1 gives nearer years more weight when
    setting each year's ratio (the generalized Cape Cod); 1 is the standard
    method. Factors below ``minimum_cdf`` are raised to it, as Friedland does.
    """
    d = value_of(decay)
    if not 0.0 <= d <= 1.0:
        raise ValueError("decay must be between 0 and 1")
    years = sorted(exposure)
    f = {y: cdf[y] if minimum_cdf is None else max(cdf[y], minimum_cdf) for y in years}
    used = {y: exposure[y] / f[y] for y in years}
    if sum(used.values()) <= 0:
        raise ValueError("there is no exposure to measure a loss ratio against")
    level = {y: 1.0 if to_common_level is None else to_common_level[y] for y in years}
    adjusted = {y: reported[y] * level[y] for y in years}

    def ratio(at: int | None) -> float:
        w = {y: 1.0 if at is None else d ** abs(y - at) for y in years}
        below = sum(w[y] * used[y] for y in years)
        return sum(w[y] * adjusted[y] for y in years) / below if below else 0.0
    rows = []
    for y in years:
        elr = ratio(None if d == 1.0 else y) / level[y]
        expected = elr * exposure[y]
        rows.append(CapeCodRow(y, exposure[y], reported[y], f[y], used[y], adjusted[y] / used[y] if used[y] else 0.0, elr, expected,
                               bornhuetter_ferguson_ultimate(reported[y], expected, f[y])))
    return CapeCod(tuple(rows), ratio(None))


def benktander_ultimate(reported: float, expected_ultimate: float, cdf: float, iterations: int = 2) -> float:
    """Bornhuetter-Ferguson repeated, each time expecting the last answer.

    One iteration is Bornhuetter-Ferguson, two is Benktander, and many approach
    the chain ladder (for factors above 1).
    """
    if iterations < 1:
        raise ValueError("at least one iteration is needed")
    u = expected_ultimate
    for _ in range(iterations):
        u = bornhuetter_ferguson_ultimate(reported, u, cdf)
    return u


# ---- tails -----------------------------------------------------------------------

@dataclass(frozen=True)
class TailFit:
    kind: str
    intercept: float
    slope: float
    r_squared: float
    points: int
    tail: float
    fitted: tuple[float, ...]  # factor for each fitted age, to set beside the actual ones
    projected: tuple[float, ...]  # factors after the last age


def fit_tail(
    ages: Sequence[float],
    age_to_age: Sequence[float],
    kind: str = "exponential decay",
    *,
    first: int = 0,
    periods: int = 100,
) -> TailFit:
    """Extend development past the data by a curve through the known factors.

    ``ages[j]`` is the age factor j develops from. ``exponential decay`` fits
    ln(f - 1) = a + b x age, ``inverse power`` fits ln(f - 1) = a + b x ln(age).
    Factors at or below 1.000 cannot be fitted and are left out. ``first``
    skips the earliest factors, which often follow another shape. ``periods``
    is how many further steps the tail covers; the inverse power curve falls
    slowly, so its tail depends on this choice.
    """
    if kind not in ("exponential decay", "inverse power"):
        raise ValueError(f"unknown tail curve '{kind}'")
    if len(ages) < len(age_to_age):
        raise ValueError("every factor needs the age it starts from")
    x = (lambda t: t) if kind == "exponential decay" else math.log
    pts = [(x(t), math.log(f - 1.0)) for t, f in list(zip(ages, age_to_age))[first:] if f > 1.0]
    if len(pts) < 2:
        raise ValueError("a tail curve needs at least two factors above 1.000")
    mx, my = sum(p for p, _ in pts) / len(pts), sum(q for _, q in pts) / len(pts)
    slope = sum((p - mx) * (q - my) for p, q in pts) / sum((p - mx) ** 2 for p, _ in pts)
    a = my - slope * mx
    if slope >= 0:
        raise ValueError("the factors do not fall with age, so a tail cannot be projected from them")
    if kind == "inverse power" and slope > -1:
        # the product of these factors never settles, so the tail is whatever `periods` makes it
        raise ValueError("the inverse power curve falls too slowly here for its tail to settle")
    total = sum((q - my) ** 2 for _, q in pts)
    r2 = 1.0 - sum((q - a - slope * p) ** 2 for p, q in pts) / total if total else 1.0
    step = ages[1] - ages[0]
    last = ages[len(age_to_age) - 1]

    def curve(t: float) -> float:
        return 1.0 + math.exp(a + slope * x(t))
    after = tuple(curve(last + step * (k + 1)) for k in range(periods))
    return TailFit(kind, a, slope, r2, len(pts), math.prod(after), tuple(curve(t) for t in ages[: len(age_to_age)]), after)


def paid_to_incurred_tail(incurred: float, paid: float, incurred_tail: float = 1.0) -> float:
    """Paid tail that brings the oldest year's paid losses to its incurred ultimate."""
    return incurred * incurred_tail / paid


# ---- Clark growth curves ---------------------------------------------------------

def _growth(curve: str, age: float, omega: float, theta: float) -> tuple[float, float, float]:
    """(G, dG/dz, d2G/dz2) with z = omega x ln(age / theta)."""
    if age <= 0:
        return 0.0, 0.0, 0.0
    z = omega * math.log(age / theta)
    if curve == "loglogistic":
        g = 1.0 / (1.0 + math.exp(-z)) if z > -700 else 0.0
        return g, g * (1 - g), g * (1 - g) * (1 - 2 * g)
    if curve == "weibull":
        u = math.exp(min(z, 700.0))
        e = math.exp(-u) if u < 700 else 0.0
        return 1.0 - e, u * e, (u - u * u) * e
    raise ValueError(f"unknown growth curve '{curve}'")


def _growth_derivatives(curve: str, age: float, w: float, t: float) -> tuple[float, float, float, float, float, float]:
    """G and its derivatives: omega, theta, omega-omega, omega-theta, theta-theta."""
    g, d1, d2 = _growth(curve, age, w, t)
    if age <= 0:
        return (0.0,) * 6
    zw, zt = math.log(age / t), -w / t
    return g, d1 * zw, d1 * zt, d2 * zw * zw, d2 * zw * zt - d1 / t, d2 * zt * zt + d1 * w / (t * t)


@dataclass(frozen=True)
class ClarkRow:
    origin: int
    age: int
    reported: float
    growth: float  # share of ultimate reported so far
    expected: float  # expected ultimate the reserve is based on
    ultimate: float  # reported + reserve
    reserve: float
    process_sd: float
    parameter_sd: float

    @property
    def sd(self) -> float:
        return math.hypot(self.process_sd, self.parameter_sd)


@dataclass(frozen=True)
class ClarkFit:
    method: str  # LDF | Cape Cod
    curve: str  # loglogistic | weibull
    omega: float
    theta: float
    expected_loss_ratio: float | None
    scale: float  # variance / mean of one cell
    degrees_of_freedom: int
    covariance: tuple[tuple[float, ...], ...]  # parameters: origins' ultimates (LDF) or the loss ratio, then omega, theta
    rows: tuple[ClarkRow, ...]
    truncation_age: float | None
    process_sd: float
    parameter_sd: float
    residuals: tuple[tuple[int, int, float, float], ...]  # origin, age, expected increment, standardized residual

    @property
    def reserve(self) -> float:
        return sum(r.reserve for r in self.rows)

    @property
    def ultimate(self) -> float:
        return sum(r.ultimate for r in self.rows)

    @property
    def sd(self) -> float:
        return math.hypot(self.process_sd, self.parameter_sd)

    def growth(self, age: float) -> float:
        """Share of ultimate reported at an evaluation age in months."""
        return _growth(self.curve, _average_age(age), self.omega, self.theta)[0]

    def factor_to_ultimate(self, age: float) -> float:
        top = 1.0 if self.truncation_age is None else self.growth(self.truncation_age)
        return top / self.growth(age)


def _average_age(age: float) -> float:
    """Accident-year losses at 24 months happened, on average, 18 months ago."""
    return age - 6.0 if age > 12 else age / 2.0


def _minimize(f: Callable[[list[float]], float], start: list[float], step: float = 0.2, tolerance: float = 1e-13) -> list[float]:
    """Nelder-Mead. Deterministic, and enough for two smooth parameters."""
    pts = [start] + [[v + (step if i == j else 0.0) for j, v in enumerate(start)] for i in range(len(start))]
    vals = [(f(p), p) for p in pts]
    for _ in range(2000):
        vals.sort(key=lambda v: v[0])
        best, worst = vals[0], vals[-1]
        if max(abs(a - b) for _, p in vals for a, b in zip(p, best[1])) < 1e-10 and abs(worst[0] - best[0]) <= tolerance * (1 + abs(best[0])):
            break
        c = [sum(p[k] for _, p in vals[:-1]) / (len(vals) - 1) for k in range(len(start))]

        def at(s: float) -> tuple[float, list[float]]:
            p = [a + s * (b - a) for a, b in zip(c, worst[1])]
            return f(p), p
        r = at(-1.0)
        if r[0] < best[0]:
            e = at(-2.0)
            vals[-1] = min(e, r, key=lambda v: v[0])
        elif r[0] < vals[-2][0]:
            vals[-1] = r
        else:
            k = at(-0.5) if r[0] < worst[0] else at(0.5)
            if k[0] < min(r[0], worst[0]):
                vals[-1] = k
            else:
                vals = [best] + [(f(q), q) for q in ([(a + b) / 2 for a, b in zip(p, best[1])] for _, p in vals[1:])]
    return min(vals, key=lambda v: v[0])[1]


def clark(
    tri: Triangle,
    curve: str = "loglogistic",
    *,
    premium: Mapping[int, float] | None = None,
    truncation_age: float | None = None,
) -> ClarkFit:
    """Fit a growth curve to the triangle's increments by maximum likelihood.

    With ``premium`` (at current rates and trend) this is Clark's Cape Cod
    method, with one expected loss ratio for all years. Without it, his LDF
    method, with an ultimate per year; that has many more parameters and so a
    wider range. ``truncation_age`` stops development at an age in months
    instead of running the curve to infinity.

    Accident-year triangles with first age 12 months or later. Assumes the
    increments are independent, and that one curve fits every year.
    """
    if curve not in ("loglogistic", "weibull"):
        raise ValueError(f"unknown growth curve '{curve}'")
    if tri.ages[0] < 12:
        raise ValueError("the first age must be at least 12 months, when the accident year is complete")
    years = [y for y in tri.origins if tri.rows[y]]
    cells = []  # origin index, start age, end age, increment
    for i, y in enumerate(years):
        v = tri.rows[y]
        for j, c in enumerate(v):
            cells.append((i, _average_age(tri.ages[j - 1]) if j else 0.0, _average_age(tri.ages[j]), c - (v[j - 1] if j else 0.0)))
    observed = [tri.rows[y][-1] for y in years]
    if any(v <= 0 for v in observed) and premium is None:
        raise ValueError("a year has no losses, so it has no ultimate of its own: use premium")
    count = len(years) + 2 if premium is None else 3
    dof = len(cells) - count
    if dof < 1:
        raise ValueError(f"{len(cells)} cells cannot support {count} parameters")
    weight = [1.0] * len(years) if premium is None else [float(premium[y]) for y in years]

    def means(w: float, t: float) -> tuple[list[float], list[float]]:
        """Ultimate per origin (the best one for this curve) and the mean of every cell."""
        share = [_growth(curve, b, w, t)[0] - _growth(curve, a, w, t)[0] for _, a, b, _ in cells]
        if premium is None:
            seen = [0.0] * len(years)
            for (i, *_), s in zip(cells, share):
                seen[i] += s
            ult = [o / s if s > 0 else math.inf for o, s in zip(observed, seen)]
        else:
            elr = sum(observed) / sum(weight[i] * s for (i, *_), s in zip(cells, share))
            ult = [elr * p for p in weight]
        return ult, [ult[i] * s for (i, *_), s in zip(cells, share)]

    def loss(p: list[float]) -> float:
        try:
            _, mu = means(math.exp(p[0]), math.exp(p[1]))
        except (OverflowError, ZeroDivisionError):
            return math.inf
        if any(not m > 0 or math.isinf(m) for m in mu):
            return math.inf
        return -sum(c * math.log(m) - m for (*_, c), m in zip(cells, mu))
    middle = _average_age(tri.ages[len(tri.ages) // 2])
    w, t = (math.exp(v) for v in _minimize(loss, [math.log(1.3), math.log(middle)]))
    ult, mu = means(w, t)
    chi = [(c - m) ** 2 / m for (*_, c), m in zip(cells, mu)]
    scale = sum(chi) / dof

    # observed information: sum of (1 - c/mu) mu_pq + c/mu^2 mu_p mu_q
    k = count - 2
    slot = (lambda i: i) if premium is None else (lambda i: 0)
    info = [[0.0] * count for _ in range(count)]
    for (i, a, b, c), m in zip(cells, mu):
        lo, hi = _growth_derivatives(curve, a, w, t), _growth_derivatives(curve, b, w, t)
        g, gw, gt, gww, gwt, gtt = (h - l for h, l in zip(hi, lo))
        first = {slot(i): weight[i] * g, k: ult[i] * gw, k + 1: ult[i] * gt}
        second = {(k, k): ult[i] * gww, (k, k + 1): ult[i] * gwt, (k + 1, k + 1): ult[i] * gtt,
                  (slot(i), k): weight[i] * gw, (slot(i), k + 1): weight[i] * gt}
        for p in first:
            for q in first:
                mixed = second.get((p, q), second.get((q, p), 0.0))
                info[p][q] += (1 - c / m) * mixed + c / (m * m) * first[p] * first[q]
    cov = [[scale * v for v in row] for row in inverse(info)]

    end = None if truncation_age is None else _average_age(truncation_age)
    top = (1.0, 0.0, 0.0) if end is None else _growth_derivatives(curve, end, w, t)[:3]
    rows, total = [], [0.0] * count
    for i, y in enumerate(years):
        age = tri.ages[len(tri.rows[y]) - 1]
        if truncation_age is not None and truncation_age < age:
            raise ValueError("development cannot stop before the oldest year's age")
        g, gw, gt = _growth_derivatives(curve, _average_age(age), w, t)[:3]
        reserve = ult[i] * (top[0] - g)
        grad = [0.0] * count
        grad[slot(i)] = weight[i] * (top[0] - g)
        grad[k], grad[k + 1] = ult[i] * (top[1] - gw), ult[i] * (top[2] - gt)
        total = [a + b for a, b in zip(total, grad)]
        rows.append(ClarkRow(y, age, observed[i], g, ult[i], observed[i] + reserve, reserve,
                             math.sqrt(scale * reserve), math.sqrt(max(quadratic(grad, cov), 0.0))))
    ages = [(years[i], tri.ages[j]) for i, y in enumerate(years) for j in range(len(tri.rows[y]))]
    return ClarkFit(
        "LDF" if premium is None else "Cape Cod", curve, w, t, None if premium is None else ult[0] / weight[0], scale, dof,
        tuple(map(tuple, cov)), tuple(rows), truncation_age, math.sqrt(scale * sum(r.reserve for r in rows)), math.sqrt(max(quadratic(total, cov), 0.0)),
        tuple((y, a, m, (c - m) / math.sqrt(scale * m)) for (y, a), (*_, c), m in zip(ages, cells, mu)))


# ---- Berquist-Sherman ------------------------------------------------------------

def _same_shape(a: Triangle, *others: Triangle) -> None:
    for b in others:
        if a.ages != b.ages or {y: len(v) for y, v in a.rows.items()} != {y: len(v) for y, v in b.rows.items()}:
            raise ValueError("the triangles must have the same years and ages")


@dataclass(frozen=True)
class CaseAdequacy:
    average_case: Triangle  # as reserved at the time
    adjusted_average_case: Triangle  # at today's adequacy
    adjusted_reported: Triangle


def berquist_sherman_case(
    reported: Triangle, paid: Triangle, open_counts: Triangle, severity_trend: float | Selection
) -> CaseAdequacy:
    """Restate old case reserves to today's adequacy (Friedland ch. 13, Exhibit I).

    The latest diagonal's average open reserve at each age is carried back at
    ``severity_trend`` a year. Adjusted reported = open claims x that average +
    paid. The latest diagonal does not change. The trend is a selection and
    the answer is sensitive to it, so test several.
    """
    _same_shape(reported, paid, open_counts)
    g = 1.0 + value_of(severity_trend)
    actual = {y: tuple((r - p) / n if n else 0.0 for r, p, n in zip(reported.rows[y], paid.rows[y], open_counts.rows[y])) for y in reported.origins}
    latest: dict[int, tuple[int, float]] = {}  # by age: the last year seen there, and its average
    for y in reported.origins:
        for j, v in enumerate(actual[y]):
            latest[j] = (y, v)
    average = {y: tuple(latest[j][1] / g ** (latest[j][0] - y) for j in range(len(actual[y]))) for y in reported.origins}
    # the newest year at each age keeps its own reported losses, even with no open claims
    adjusted = {y: tuple(reported.rows[y][j] if latest[j][0] == y else a * open_counts.rows[y][j] + paid.rows[y][j]
                         for j, a in enumerate(average[y])) for y in reported.origins}
    return CaseAdequacy(Triangle(reported.ages, actual), Triangle(reported.ages, average), Triangle(reported.ages, adjusted))


@dataclass(frozen=True)
class SettlementRate:
    disposal_rates: Triangle  # closed / ultimate claims
    selected_rates: tuple[float, ...]
    adjusted_closed: Triangle
    adjusted_paid: Triangle


def berquist_sherman_paid(
    paid: Triangle,
    closed_counts: Triangle,
    ultimate_counts: Mapping[int, float],
    *,
    disposal_rates: Sequence[float] | None = None,
    interpolation: str = "exponential",
) -> SettlementRate:
    """Restate old paid losses to today's closing speed (Friedland ch. 13, Exhibit II).

    ``disposal_rates`` is the share of ultimate claims closed at each age; by
    default the latest diagonal's. Paid losses at the adjusted closed counts
    are read off a curve (paid = a x e^(b x closed), or a straight line)
    through the two nearest points of the same year.
    """
    _same_shape(paid, closed_counts)
    if interpolation not in ("exponential", "linear"):
        raise ValueError(f"unknown interpolation '{interpolation}'")
    rate = {y: tuple(c / ultimate_counts[y] for c in closed_counts.rows[y]) for y in paid.origins}
    if disposal_rates is None:
        last: dict[int, float] = {}
        for y in paid.origins:
            last.update(enumerate(rate[y]))
        chosen = tuple(last[j] for j in sorted(last))
    else:
        chosen = tuple(disposal_rates)
    closed = {y: tuple(chosen[j] * ultimate_counts[y] for j in range(len(rate[y]))) for y in paid.origins}

    def read(y: int, x: float) -> float:
        xs, ps = closed_counts.rows[y], paid.rows[y]
        for a, b in zip(xs, ps):
            if math.isclose(a, x, rel_tol=1e-9):
                return b
        distinct = [(a, b) for k, (a, b) in enumerate(zip(xs, ps)) if k == 0 or a != xs[k - 1]]
        if len(distinct) < 2:
            return ps[-1] * x / xs[-1] if xs[-1] else ps[-1]  # one point: same paid per closed claim
        k = next((k for k in range(1, len(distinct)) if x <= distinct[k][0]), len(distinct) - 1)
        (x0, y0), (x1, y1) = distinct[k - 1], distinct[k]
        if interpolation == "exponential" and y0 > 0 and y1 > 0:
            return y0 * (y1 / y0) ** ((x - x0) / (x1 - x0))
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    adjusted = {y: tuple(read(y, x) for x in closed[y]) for y in paid.origins}
    return SettlementRate(Triangle(paid.ages, rate), chosen, Triangle(paid.ages, closed), Triangle(paid.ages, adjusted))


# ---- error of the chain ladder ---------------------------------------------------

@dataclass(frozen=True)
class MackRow:
    origin: int
    latest: float
    ultimate: float
    reserve: float
    sd: float


@dataclass(frozen=True)
class Mack:
    factors: tuple[float, ...]
    sigma_squared: tuple[float, ...]
    rows: tuple[MackRow, ...]
    sd: float  # all origins together, including their shared factors

    @property
    def reserve(self) -> float:
        return sum(r.reserve for r in self.rows)


def mack(tri: Triangle) -> Mack:
    """Standard error of the all-year volume weighted chain ladder (Mack 1993).

    Applies to those factors only: a different selection, or a tail, has error
    this does not measure.
    """
    n = len(tri.ages)
    f, s2, base = [], [], []
    for j in range(n - 1):
        col = tri.column(j)
        if not col or any(a <= 0 for _, a, _ in col):
            raise ValueError(f"every loss at age {tri.ages[j]} must be positive")
        r = volume_weighted_average(tri, j)
        f.append(r)
        base.append(sum(a for _, a, _ in col))
        s2.append(sum(a * (b / a - r) ** 2 for _, a, b in col) / (len(col) - 1) if len(col) > 1 else math.nan)
    for j, v in enumerate(s2):
        if math.isnan(v):  # one factor shows no spread: Mack's rule from the two columns before
            if j < 2:
                raise ValueError("too few years to measure how much the factors vary")
            s2[j] = min(s2[j - 1] ** 2 / s2[j - 2] if s2[j - 2] else 0.0, s2[j - 2], s2[j - 1])
    start = {y: len(tri.rows[y]) - 1 for y in tri.origins}
    ult, rows, total = {}, [], 0.0
    for y in tri.origins:
        c, risk = tri.rows[y][-1], 0.0
        for j in range(start[y], n - 1):
            risk += s2[j] / f[j] ** 2 * (1 / c + 1 / base[j])
            c *= f[j]
        ult[y] = c
        rows.append(MackRow(y, tri.rows[y][-1], c, c - tri.rows[y][-1], c * math.sqrt(risk)))
        total += c * c * risk
    for a in tri.origins:
        for b in tri.origins:
            if a < b:
                shared = sum(s2[j] / f[j] ** 2 / base[j] for j in range(max(start[a], start[b]), n - 1))
                total += 2 * ult[a] * ult[b] * shared
    return Mack(tuple(f), tuple(s2), tuple(rows), math.sqrt(total))


@dataclass(frozen=True)
class Bootstrap:
    scale: float
    residuals: tuple[tuple[int, int, float], ...]  # origin, age, unscaled Pearson residual
    origins: tuple[int, ...]
    expected: tuple[float, ...]  # chain ladder reserve by origin
    simulated: tuple[tuple[float, ...], ...]  # one tuple per simulation, reserve by origin
    redrawn: int  # samples that could not be developed and were drawn again

    @property
    def totals(self) -> list[float]:
        return sorted(sum(s) for s in self.simulated)

    @property
    def mean(self) -> float:
        return sum(self.totals) / len(self.simulated)

    @property
    def sd(self) -> float:
        m, t = self.mean, self.totals
        return math.sqrt(sum((v - m) ** 2 for v in t) / (len(t) - 1))

    def percentile(self, p: float) -> float:
        """Total reserve not exceeded in a share ``p`` of the simulations."""
        t = self.totals
        k = p * (len(t) - 1)
        lo = int(k)
        return t[lo] + (t[min(lo + 1, len(t) - 1)] - t[lo]) * (k - lo)


def bootstrap(tri: Triangle, simulations: int = 1000, seed: int = 1) -> Bootstrap:
    """Distribution of the chain ladder reserve (over-dispersed Poisson bootstrap).

    Residuals from the fitted increments are resampled to make new triangles,
    each is developed again, and future increments are drawn from a gamma with
    the same variance to mean ratio. The same seed gives the same answer.
    """
    n = len(tri.ages)
    years = tri.origins

    def factors(rows: Mapping[int, Sequence[float]]) -> list[float] | None:
        out = []
        for j in range(n - 1):
            a = sum(rows[y][j] for y in years if len(rows[y]) > j + 1)
            b = sum(rows[y][j + 1] for y in years if len(rows[y]) > j + 1)
            if a <= 0 or b <= 0:
                return None
            out.append(b / a)
        return out
    f = factors(tri.rows)
    if f is None:
        raise ValueError("an age has no positive losses to develop")

    def increments(v: Sequence[float]) -> list[float]:
        return [c - (v[j - 1] if j else 0.0) for j, c in enumerate(v)]
    fitted = {}
    for y in years:
        back = [tri.rows[y][-1]]
        for j in range(len(tri.rows[y]) - 2, -1, -1):
            back.append(back[-1] / f[j])
        fitted[y] = increments(back[::-1])
    cells = [(y, j) for y in years for j in range(len(tri.rows[y]))]
    dof = len(cells) - (len(years) + n - 1)
    if dof < 1:
        raise ValueError("too few cells to measure how much the losses vary")
    raw = {(y, j): (x - m) / math.sqrt(abs(m)) if m else 0.0
           for y in years for j, (x, m) in enumerate(zip(increments(tri.rows[y]), fitted[y]))}
    scale = sum(r * r for r in raw.values()) / dof
    # the first year's last cell and the newest year's only cell fit exactly, so they carry no information
    exact = {(y, j) for y, j in cells if abs(raw[y, j]) < 1e-9 * math.sqrt(scale)} if scale else set()
    pool = [raw[c] * math.sqrt(len(cells) / dof) for c in cells if c not in exact] or [0.0]

    def reserves(rows: Mapping[int, Sequence[float]], g: Sequence[float], draw: Callable[[float], float]) -> tuple[float, ...]:
        out = []
        for y in years:
            c, r = rows[y][-1], 0.0
            for j in range(len(rows[y]) - 1, n - 1):
                nxt = c * g[j]
                r += draw(nxt - c)
                c = nxt
            out.append(r)
        return tuple(out)
    rng = random.Random(seed)

    def noise(m: float) -> float:
        if not m or not scale:
            return m
        v = rng.gammavariate(abs(m) / scale, scale)
        return v if m > 0 else v + 2 * m  # same mean and variance when a mean is negative
    sims: list[tuple[float, ...]] = []
    redrawn = 0
    while len(sims) < simulations:
        if redrawn > 10 * simulations + 100:
            raise ValueError("resampled triangles keep failing to develop: the data is too thin for this method")
        rows = {}
        for y in years:
            c, v = 0.0, []
            for m in fitted[y]:
                c += m + rng.choice(pool) * math.sqrt(abs(m))
                v.append(c)
            rows[y] = v
        g = factors(rows)
        if g is None:
            redrawn += 1
            continue
        sims.append(reserves(rows, g, noise))
    return Bootstrap(scale, tuple((y, tri.ages[j], raw[y, j]) for y, j in cells), tuple(years), reserves(tri.rows, f, lambda m: m), tuple(sims), redrawn)
