"""California class plans: the sequential analysis, territory bands and factor weights.

Rating factors are analyzed one at a time in the order the regulations set
(10 CCR 2632.7): driving safety record, miles driven, years of driving
experience, then the optional factors, with the frequency and severity bands
last. Each factor is measured only on the losses the factors before it have
not explained. The factors' weights then have to fall in the same order
(2632.8), every optional factor below the third mandatory one.

The input is a table with a row for each vehicle and coverage, or for each
combination of categories: ``coverage``, ``exposure``, ``claims``, ``loss``, a
column for every factor, and ``zip`` when bands are built. Losses should
already be limited, developed and trended the way the exhibit will describe.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .california import factor_order_violations, factor_weight_by_level, good_driver_relativities
from .credibility import square_root_credibility
from .plan.expressions import Look
from .plan.model import Plan
from .plan.tables import Table
from .rounding import maybe_round

MANDATORY = ("driving safety record", "annual mileage", "years of driving experience")
FREQUENCY, SEVERITY = "relative claims frequency", "relative claims severity"
OPTIONAL = (  # as page CP-5 of the application lists them
    "type of vehicle", "vehicle performance", "type of use of vehicle", "percent use", "multi-car households", "academic standing", "driver training",
    "vehicle characteristics", "persistency", "non-smoker", "secondary driver characteristics", "multi-policy", FREQUENCY, SEVERITY)
NO_LONGER_ALLOWED = ("gender", "marital status")  # still on the 2019 application
MOST_BANDS = 20  # each for frequency and severity, page CP-7
FEW_CLAIMS, BIG_MOVE = 30, 0.10  # a category that moves this much on this few claims needs a look
METHODS = ("loss residual", "prior relativities")


@dataclass(frozen=True)
class ClassFactor:
    """A rating factor. ``current`` holds its factors by coverage, then category, as the manual prints them."""

    name: str
    kind: str
    column: str
    current: Mapping[str, Mapping[str, float]]
    tables: Mapping[str, str] = field(default_factory=dict)  # coverage -> the plan's table

    def __post_init__(self) -> None:
        if self.kind in NO_LONGER_ALLOWED:
            raise ValueError(f"{self.name}: California no longer allows {self.kind} as a rating factor; take it out of the plan")
        if self.kind not in (*MANDATORY, *OPTIONAL):
            raise ValueError(f"{self.name}: '{self.kind}' is not a rating factor California allows; they are {', '.join((*MANDATORY, *OPTIONAL))}")
        for c, levels in self.current.items():
            bad = [k for k, v in levels.items() if not v > 0]
            if bad:
                raise ValueError(f"{self.name}, {c}: the factor for {bad[0]} is not above zero")


def factors_from_plan(plan: Plan, kinds: Mapping[str, str], coverages: Sequence[str] | None = None) -> tuple[ClassFactor, ...]:
    """Factors of a rating plan. ``kinds`` maps a table, such as "symbol", to the rating factor it is.

    A table is found under its own name with a coverage column, or as one table
    for each coverage, such as "BI symbol".
    """
    out, names = [], {t.name: t for t in plan.tables}
    for name, kind in kinds.items():
        current: dict[str, dict[str, float]] = {}
        tables: dict[str, str] = {}
        column = name
        for c in coverages or plan.coverages:
            t = names.get(f"{c} {name}") or names.get(name)
            if t is None:
                continue
            keys = [k for k in t.keys if k.name != "coverage"]
            if len(keys) != 1 or keys[0].kind not in ("exact", "range"):
                raise ValueError(f"table '{t.name}' does not list one category to a row; combine its columns into one first")
            levels = {cells[-1] if len(cells) == 1 else next(x for x, k in zip(cells, t.keys) if k.name != "coverage"): float(v)
                      for cells, v in t.rows if len(t.keys) == 1 or cells[next(i for i, k in enumerate(t.keys) if k.name == "coverage")] == c}
            if levels:
                current[c], tables[c], column = {str(k): v for k, v in levels.items()}, t.name, getattr(keys[0].expr, "name", keys[0].name)
        if not current:
            raise ValueError(f"the plan has no table for '{name}'")
        out.append(ClassFactor(name.replace("_", " "), kind, column, current, tables))
    return in_order(out)


def in_order(factors: Iterable[ClassFactor]) -> tuple[ClassFactor, ...]:
    """The order of analysis: the three mandatory factors, the optional ones as given, the bands last."""
    place = lambda f: MANDATORY.index(f.kind) if f.kind in MANDATORY else {FREQUENCY: 90, SEVERITY: 91}.get(f.kind, 10)
    return tuple(sorted(factors, key=place))


# ---- the sequential analysis ----------------------------------------------------------


@dataclass(frozen=True)
class Level:
    category: str
    exposure: float
    claims: float
    loss: float
    prior: float  # average relativity of the factors already analyzed
    credibility: float
    complement: float  # the current factor, balanced
    current: float
    indicated: float  # what is left to explain: actual against expected, 1.00 on average
    weighted: float  # credibility weighted
    selected: float  # as the manual will print it
    balanced: float  # selected, balanced to 1.00


@dataclass(frozen=True)
class Pass:
    """One factor of one coverage."""

    number: int
    coverage: str
    factor: str
    kind: str
    levels: tuple[Level, ...]
    average_loss: float  # the coverage's losses per exposure, or claims per exposure for the frequency bands
    average_prior: float
    by_hand: str = ""  # the reason, when a person set the factors
    correction: float = 1.0  # pumping (above 1) or tempering (below 1), applied after the analysis

    @property
    def exposure(self) -> float:
        return sum(x.exposure for x in self.levels)

    def average(self, what: str) -> float:
        return sum(getattr(x, what) * x.exposure for x in self.levels) / self.exposure

    def loss_relativity(self, x: Level) -> float:
        """Prior relativities method: losses against the average, before allowing for other factors."""
        return x.indicated * x.prior / self.average_prior

    def expected(self, x: Level) -> float:
        """Loss residual method: the pure premium the prior factors already explain."""
        return self.average_loss * x.prior / self.average_prior


def _check(data: pd.DataFrame, factors: Sequence[ClassFactor], coverage: str, extra: Sequence[str] = ()) -> pd.DataFrame:
    need = ["coverage", "exposure", "claims", "loss", *extra, *(f.column for f in factors if coverage in f.current)]
    gone = [c for c in dict.fromkeys(need) if c not in data]
    if gone:
        raise ValueError(f"the class plan experience has no column {', '.join(gone)}")
    d = data[data.coverage == coverage]
    if not d.exposure.sum() > 0 or not d.loss.sum() > 0 or (d.exposure < 0).any() or not d.claims.sum() > 0:
        raise ValueError(f"the class plan experience has no usable exposures, claims and losses for {coverage}")
    return d


def _one_pass(number: int, coverage: str, factor: ClassFactor, d: pd.DataFrame, prior: np.ndarray, full: float, decimals: int, by_hand: tuple[Mapping[str, float], str] | None) -> tuple[Pass, np.ndarray]:
    current = {str(k): float(v) for k, v in factor.current[coverage].items()}
    names = d[factor.column].astype(str)
    lost = sorted(set(names) - set(current))
    if lost:
        raise ValueError(f"{factor.name}, {coverage}: the experience has categories the plan does not: {', '.join(lost[:5])}")
    x, n, loss = d.exposure.to_numpy(float), d.claims.to_numpy(float), d.loss.to_numpy(float)
    what = n if factor.kind == FREQUENCY else loss  # the severity bands follow, and explain the size of claims
    sums = pd.DataFrame({"x": x, "n": n, "l": loss, "w": what, "p": x * prior}).groupby(names.to_numpy()).sum()
    whole, actual = float(sums.p.sum()), float(sums.w.sum())
    ex = {k: float(sums.x.get(k, 0.0)) for k in current}
    total = sum(ex.values())
    average_now = sum(current[k] * ex[k] for k in current) / total
    raw = {}
    for k, v in current.items():
        base = v / average_now
        if ex[k] > 0:
            r = sums.loc[k]
            z, ind = square_root_credibility(r.n, full), (r.w / actual) / (r.p / whole)
            raw[k] = (float(r.n), float(r.l), float(r.p / r.x), z, base, float(ind), float(z * ind + (1 - z) * base))
        else:
            raw[k] = (0.0, 0.0, 0.0, 0.0, base, 0.0, base)
    selected = {k: maybe_round(r[6] * average_now, decimals) for k, r in raw.items()}
    why = ""
    if by_hand is not None:
        given, why = by_hand
        odd = sorted(set(map(str, given)) - set(current))
        if odd:
            raise ValueError(f"{factor.name}, {coverage}: no category is called {', '.join(odd)}")
        selected |= {str(k): float(v) for k, v in given.items()}
    levels = _levels(current, raw, ex, selected)
    p = Pass(number, coverage, factor.name, factor.kind, levels, actual / total, whole / total, why)
    balanced = {v.category: v.balanced for v in levels}
    return p, prior * names.map(balanced).to_numpy(float)


def _levels(current: Mapping[str, float], raw: Mapping[str, tuple], ex: Mapping[str, float], selected: Mapping[str, float]) -> tuple[Level, ...]:
    if min(selected.values()) <= 0:
        raise ValueError("a selected factor is not above zero")
    average = sum(selected[k] * ex[k] for k in current) / sum(ex.values())
    return tuple(Level(k, ex[k], r[0], r[1], r[2], r[3], r[4], current[k], r[5], r[6], selected[k], selected[k] / average) for k, r in raw.items())


# ---- territory bands --------------------------------------------------------------------


@dataclass(frozen=True)
class BandRule:
    """How ZIP codes become bands.

    Each ZIP code's claim frequency, and separately its average claim, is
    compared with what the other rating factors explain, weighted by
    credibility with ``complement``, and grouped into ``count`` bands so that the ZIP
    codes in a band differ as little as possible. The complement is what is
    expected of the ZIP code without its own data, 1.00 being the average: values from
    the Department's band manual, for one. Without any, it is the band the ZIP
    code is in now.
    """

    count: int = 10
    full_frequency: float = 1082.0  # claims for full credibility
    full_severity: float = 1082.0
    complement: Mapping[str, tuple[float, float]] | None = None  # ZIP code -> (frequency, severity)
    complement_source: str = ""
    zip: str = "zip"
    by_hand: Mapping[str, Mapping[str, str]] = field(default_factory=dict)  # "relative claims frequency" or "severity" -> ZIP code -> band
    reason: str = ""  # for the bands set by hand

    def __post_init__(self) -> None:
        if not 1 < self.count <= MOST_BANDS:
            raise ValueError(f"California allows up to {MOST_BANDS} bands each for frequency and severity")
        if self.complement is not None and not self.complement_source.strip():
            raise ValueError("say where the complement comes from; Exhibit 5 has to")
        if set(self.by_hand) - {FREQUENCY, SEVERITY}:
            raise ValueError(f"bands set by hand are for '{FREQUENCY}' or '{SEVERITY}'")
        if self.by_hand and not self.reason.strip():
            raise ValueError("give the reason for the bands set by hand")


@dataclass(frozen=True)
class ZipRow:
    zip: str
    exposure: float
    claims: float
    loss: float
    indicated: float | None  # None: nothing to measure
    credibility: float
    complement: float
    index: float
    now: str  # the band today, blank for none
    band: str


@dataclass(frozen=True)
class Banding:
    kind: str
    factor: str
    rule: BandRule
    rows: tuple[ZipRow, ...]
    explained: float  # share of the spread between ZIP codes that the bands keep

    @property
    def assignment(self) -> dict[str, str]:
        return {r.zip: r.band for r in self.rows}

    @property
    def moved(self) -> tuple[ZipRow, ...]:
        return tuple(r for r in self.rows if r.now and r.now != r.band)


def group_values(values: Sequence[float], weights: Sequence[float], count: int) -> list[int]:
    """Group numbers into ``count`` runs of neighbors with the least weighted spread inside them. Returns each one's group, lowest first."""
    v, w = np.asarray(values, float), np.maximum(np.asarray(weights, float), 1e-9)
    uniq, back = np.unique(v, return_inverse=True)
    uw = np.bincount(back, w)
    n, count = len(uniq), min(count, len(uniq))
    a, b, c = (np.concatenate([[0.0], np.cumsum(t)]) for t in (uw, uw * uniq, uw * uniq * uniq))
    best = np.full((count + 1, n + 1), np.inf)
    cut = np.zeros((count + 1, n + 1), int)
    best[0, 0] = 0.0
    for g in range(1, count + 1):
        for j in range(g, n + 1):
            i = np.arange(g - 1, j)
            cost = best[g - 1, i] + (c[j] - c[i]) - (b[j] - b[i]) ** 2 / (a[j] - a[i])
            k = int(np.argmin(cost))
            best[g, j], cut[g, j] = cost[k], i[k]
    group, j = np.zeros(n, int), n
    for g in range(count, 0, -1):
        i = cut[g, j]
        group[i:j] = g - 1
        j = i
    return [int(x) for x in group[back]]


def build_bands(kind: str, factor: ClassFactor, data: pd.DataFrame, prior: Mapping[str, np.ndarray], rule: BandRule) -> Banding:
    """Assign every ZIP code a band, on all of ``data``'s coverages together.

    ``prior`` is the relativity the factors before the bands give each row, by coverage.
    """
    parts = []
    for c, p in prior.items():
        d = data[data.coverage == c]
        # each coverage is put on its own average first, so a frequent or costly coverage does not decide where a ZIP code goes
        expected = d.exposure.to_numpy(float) * p
        frequency, size = d.claims.sum() / expected.sum(), d.loss.sum() / d.claims.sum()
        parts.append(pd.DataFrame({"zip": d[rule.zip].astype(str), "band": d[factor.column].astype(str), "exposure": d.exposure, "claims": d.claims, "loss": d.loss,
                                   "expected": expected * frequency, "expected_loss": d.claims * size}))
    all_ = pd.concat(parts)
    by = all_.groupby("zip")
    z = by[["exposure", "claims", "loss", "expected", "expected_loss"]].sum()
    now = by.band.agg(lambda s: s.iloc[0] if s.nunique() == 1 else "")
    top, bottom, full = ("claims", "expected", rule.full_frequency) if kind == FREQUENCY else ("loss", "expected_loss", rule.full_severity)
    level = z[top].sum() / z[bottom].sum()
    held = _band_average(now, z, top, bottom, level, full)
    at = 0 if kind == FREQUENCY else 1
    rows, unknown = [], []
    for name, r in z.iterrows():
        ind = float(r[top] / r[bottom] / level) if r[bottom] > 0 else None
        cred = square_root_credibility(r.claims, full) if ind is not None else 0.0
        if rule.complement is None:
            other = held.get(now[name], 1.0)
        elif name in rule.complement:
            other = float(rule.complement[name][at])
        else:
            unknown.append(name)
            continue
        rows.append([name, float(r.exposure), float(r.claims), float(r.loss), ind, cred, other, (cred * ind if ind is not None else 0.0) + (1 - cred) * other, now[name]])
    if unknown:
        raise ValueError(f"the complement has nothing for {len(unknown)} ZIP codes, such as {', '.join(unknown[:5])}")
    groups = group_values([r[7] for r in rows], [r[1] for r in rows], rule.count)
    set_, place = {str(k): str(v) for k, v in rule.by_hand.get(kind, {}).items()}, {r[0]: i for i, r in enumerate(rows)}
    odd = [k for k, v in set_.items() if k not in place or v not in {str(g + 1) for g in groups}]
    if odd:
        raise ValueError(f"cannot set the band of ZIP code {odd[0]}: the ZIP code or the band does not exist")
    for k, v in set_.items():
        groups[place[k]] = int(v) - 1
    index, weight, g = np.array([r[7] for r in rows]), np.array([r[1] for r in rows]), np.array(groups)
    mean = np.average(index, weights=weight)
    means = {k: np.average(index[g == k], weights=weight[g == k]) for k in set(groups)}
    spread = float((weight * (index - mean) ** 2).sum())
    kept = sum(float(weight[g == k].sum()) * (m - mean) ** 2 for k, m in means.items())
    return Banding(kind, factor.name, rule, tuple(ZipRow(*r, str(k + 1)) for r, k in zip(rows, groups)), kept / spread if spread > 0 else 1.0)


def _band_average(now: pd.Series, z: pd.DataFrame, top: str, bottom: str, level: float, full: float) -> dict[str, float]:
    """What each band of today shows, itself credibility weighted with the average."""
    out = {}
    for b, g in z.groupby(now):
        if g[bottom].sum() > 0:
            cred = square_root_credibility(g.claims.sum(), full)
            out[b] = float(cred * g[top].sum() / g[bottom].sum() / level + (1 - cred))
    return out


# ---- weights ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Weight:
    factor: str
    kind: str
    initial: float
    correction: float
    final: float


@dataclass(frozen=True)
class Weights:
    coverage: str  # "BI + PD" when combined
    parts: tuple[str, ...]
    rows: tuple[Weight, ...]
    good_driver: float  # the discount's weight, part of the driving safety record

    def _of(self, what: str) -> tuple[list[float], dict[str, float]]:
        m = [sum(getattr(r, what) for r in self.rows if r.kind == k) + (self.good_driver if i == 0 else 0.0) for i, k in enumerate(MANDATORY)]
        return m, {r.factor: getattr(r, what) for r in self.rows if r.kind not in MANDATORY}

    def mandatory(self, what: str = "final") -> list[float]:
        return self._of(what)[0]

    def violations(self, what: str = "final") -> list[str]:
        """Pairs out of the order 2632.8(d) sets."""
        return factor_order_violations(*self._of(what))

    @property
    def close(self) -> tuple[str, ...]:
        """Optional factors of one kind that pass alone, but together would outweigh the years of driving experience."""
        m, _ = self._of("final")
        kinds: dict[str, list[Weight]] = {}
        for r in self.rows:
            if r.kind not in MANDATORY:
                kinds.setdefault(r.kind, []).append(r)
        return tuple(k for k, rs in kinds.items() if len(rs) > 1 and sum(r.final for r in rs) >= m[2] > max(r.final for r in rs))


@dataclass(frozen=True)
class Separated:
    """The weights of factors rated together with the years of driving experience, taken apart as 10 CCR 2632.5(e) asks."""

    coverage: str
    factors: tuple[str, ...]  # the years of driving experience first
    rows: tuple[Mapping[str, Any], ...]  # each combination: its categories by factor, "exposure" and "combined"
    average: Mapping[str, tuple[float, ...]]  # factor -> its own relativity on each row
    distance: Mapping[str, float]  # factor -> average distance from 1.00, which times B is its weight


def separate(coverage: str, factors: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> Separated:
    """The steps of the state's Combined Mandatory-Optional Factor Weights template.

    The combined relativities are balanced, and averaged over each category of
    the first factor for its own relativities. What is left after dividing by
    them is averaged over the next factor within each category of the first,
    and so on.
    """
    t = pd.DataFrame(list(rows))
    x = t["exposure"].to_numpy(float)
    if not x.sum() > 0:
        raise ValueError(f"{coverage}: no exposure to separate the factors with")
    left = t["combined"].to_numpy(float) / np.average(t["combined"], weights=x)
    average, distance = {}, {}
    for i, f in enumerate(factors):
        by = [factors[0]] if i == 0 else [factors[0], f]
        g = pd.DataFrame({**{k: t[k] for k in by}, "x": x, "rx": left * x}).groupby(by, sort=False)[["x", "rx"]].transform("sum")
        own = np.where(g.x > 0, g.rx / g.x.where(g.x > 0, 1.0), 1.0)
        average[f], distance[f] = tuple(map(float, own)), float((np.abs(own - 1) * x).sum() / x.sum())
        left = left / own
    return Separated(coverage, tuple(factors), tuple(dict(r) for r in t.to_dict("records")), average, distance)


MARGIN = 0.005  # how far apart a correction leaves two weights


def corrections(w: Weights, how: str, what: str = "initial") -> dict[str, float]:
    """The factor each rating factor's distance from 1.00 is multiplied by to put the weights in order.

    ``temper`` pulls the weights that are too large down to the one before.
    ``pump`` pushes the mandatory factors that are too small up instead. A
    weight moves in proportion, because it is the average distance from 1.00.
    """
    if how not in ("temper", "pump"):
        raise ValueError(f"unknown correction '{how}'; use temper or pump")
    (one, two, three), optional = w._of(what)
    out: dict[str, float] = {}
    if how == "temper":
        goal2 = min(two, one * (1 - MARGIN))
        goal3 = min(three, goal2 * (1 - MARGIN))
        goals = {MANDATORY[0]: (one, one), MANDATORY[1]: (two, goal2), MANDATORY[2]: (three, goal3)}
        out |= {k: goal3 * (1 - MARGIN) / v for k, v in optional.items() if v > goal3 * (1 - MARGIN)}
    else:
        goal3 = max([three, *(v * (1 + MARGIN) for v in optional.values())])
        goal2 = max(two, goal3 * (1 + MARGIN))
        goals = {MANDATORY[0]: (one, max(one, goal2 * (1 + MARGIN))), MANDATORY[1]: (two, goal2), MANDATORY[2]: (three, goal3)}
    for i, k in enumerate(MANDATORY):
        fixed = w.good_driver if i == 0 else 0.0  # the discount is set by law
        now, goal = goals[k]
        for r in w.rows:
            if r.kind == k and goal != now and now > fixed:
                out[r.factor] = (goal - fixed) / (now - fixed)
    return out


# ---- the whole plan ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassPlan:
    factors: tuple[ClassFactor, ...]
    passes: Mapping[str, tuple[Pass, ...]]  # by coverage, in order; selected factors include any correction
    initial: Mapping[str, tuple[Pass, ...]]  # as the analysis left them
    average_rates: Mapping[str, float]
    good_driver_share: float | None
    weights: tuple[Weights, ...]
    bandings: tuple[Banding, ...] = ()
    separated: tuple[Separated, ...] = ()
    combined: Mapping[str, tuple[float, float]] = field(default_factory=dict)  # coverage -> average of every factor together, current and proposed
    correction: str = ""  # temper, pump, or blank for none
    full_credibility: float = 3000.0
    decimals: int = 3

    @property
    def coverages(self) -> tuple[str, ...]:
        return tuple(self.passes)

    def offset(self, coverage: str) -> float:
        """What to multiply the base rate by so that the new factors alone bring in the same premium."""
        now, new = self.combined[coverage]
        return now / new

    @property
    def thin(self) -> tuple[tuple[str, str, str, float, float], ...]:
        """Categories that move a lot on few claims, usually one large loss: coverage, factor, category, claims, change."""
        return tuple((c, p.factor, x.category, x.claims, x.weighted / x.complement - 1) for c, ps in self.initial.items() for p in ps if not p.by_hand for x in p.levels
                     if x.claims < FEW_CLAIMS and x.exposure > 0 and abs(x.weighted / x.complement - 1) > BIG_MOVE)

    @property
    def violations(self) -> dict[str, list[str]]:
        return {w.coverage: v for w in self.weights if (v := w.violations())}

    def proposed(self) -> dict[str, dict[str, dict[str, float]]]:
        """Selected factors: factor, coverage, category."""
        out: dict[str, dict[str, dict[str, float]]] = {}
        for c, ps in self.passes.items():
            for p in ps:
                out.setdefault(p.factor, {})[c] = {x.category: x.selected for x in p.levels}
        return out

    def new_plan(self, plan: Plan) -> Plan:
        """The rating plan with the selected factors.

        New bands replace the rows of the band tables. A new table gives each
        ZIP code's band, and the band tables read it, so the plan needs the ZIP
        code of a risk and not a band worked out before.
        """
        banded = {b.factor: b for b in self.bandings}
        for f in self.factors:
            for c, name in f.tables.items():
                t: Table = plan.table(name)
                chosen = self.proposed()[f.name][c]
                at = next((i for i, k in enumerate(t.keys) if k.name == "coverage"), None)
                mine = lambda cells: at is None or cells[at] == c
                level = lambda cells: str(next(x for i, x in enumerate(cells) if i != at))
                if f.name in banded:
                    rows = [(((k,) if at is None else (c, k) if at == 0 else (k, c)), v) for k, v in chosen.items()]
                    kept = tuple(r for r in t.rows if not mine(r[0]))
                    if any(cells[at] not in f.tables for cells, _ in kept if at is not None):
                        raise ValueError(f"table '{t.name}' has coverages the class plan leaves out, and their rows would lose their bands")
                    b, where = banded[f.name], f"{f.name} by ZIP code"
                    if all(x.name != where for x in plan.tables):
                        plan = replace(plan, tables=(*plan.tables, Table.of(where, b.rule.zip, dict(sorted(b.assignment.items())))))
                    t = replace(t, keys=tuple(k if i == at else replace(k, source=Look(where)) for i, k in enumerate(t.keys)), rows=(*kept, *rows))
                else:
                    t = t.map_values(lambda cells, v: chosen[level(cells)] if mine(cells) else v)
                plan = plan.with_table(t)
        return plan


def analyze(
    factors: Sequence[ClassFactor],
    data: pd.DataFrame,
    average_rates: Mapping[str, float],
    *,
    full_credibility: float = 3000.0,
    decimals: int = 3,
    by_hand: Mapping[tuple[str, str], tuple[Mapping[str, float], str]] | None = None,
    bands: BandRule | None = None,
    good_driver_share: float | None = None,
    combine: Sequence[Sequence[str]] = (),
    changes: Mapping[str, float] | None = None,
    correct: str = "",
    weight_exposures: Mapping[tuple[str, str], Mapping[str, float]] | None = None,
    linked: Sequence[str] = (),
) -> ClassPlan:
    """Run the analysis for every coverage in ``average_rates``.

    ``average_rates`` is the latest trended premium at current rates for one
    exposure, before ``changes``, the rate change proposed for each coverage.
    ``by_hand`` gives factors a person chose, by factor and coverage, with the
    reason. ``combine`` adds the weights of coverages, such as ("BI", "PD").
    ``good_driver_share`` is the share of exposure with the good driver
    discount. ``weight_exposures`` weighs with other exposures than the
    analysis, such as vehicles in force, by factor and coverage. ``linked``
    names optional factors whose categories depend on the years of driving
    experience, whose weights are then separated from it.
    """
    factors, by_hand, changes = in_order(factors), dict(by_hand or {}), dict(changes or {})
    for k in MANDATORY:
        for c in average_rates:
            if not any(f.kind == k and c in f.current for f in factors):
                raise ValueError(f"{c}: every class plan needs {k}")
    for (f, c), (_, why) in by_hand.items():
        if not why.strip():
            raise ValueError(f"{f}, {c}: give the reason for the factors set by hand")
        if not any(x.name == f and c in x.current for x in factors) or c not in average_rates:
            raise ValueError(f"{f}, {c}: the plan has no such factor")
    band_kinds = [f for f in factors if f.kind in (FREQUENCY, SEVERITY)]
    if bands is not None and {f.kind for f in band_kinds} != {FREQUENCY, SEVERITY}:
        raise ValueError("building bands needs one factor for relative claims frequency and one for severity")
    frames, prior, passes = {}, {}, {}
    for c in average_rates:
        frames[c] = _check(data, factors, c, (bands.zip,) if bands else ())
        prior[c], passes[c] = np.ones(len(frames[c])), []
        for f in factors:
            if c in f.current and f not in band_kinds:
                p, prior[c] = _one_pass(len(passes[c]) + 1, c, f, frames[c], prior[c], full_credibility, decimals, by_hand.get((f.name, c)))
                passes[c].append(p)
    bandings, final, original, today = [], {f.name: f for f in factors}, dict(frames), {f.name: f for f in factors}
    for f in band_kinds:
        if bands is not None:
            b = build_bands(f.kind, f, pd.concat([frames[c] for c in average_rates if c in f.current]), {c: prior[c] for c in average_rates if c in f.current}, bands)
            bandings.append(b)
            f = _on_new_bands(f, b, frames)
            for c in f.current:
                frames[c] = frames[c].assign(**{f.column: frames[c][bands.zip].astype(str).map(b.assignment)})
            final[f.name] = f
        for c in average_rates:
            if c in f.current:
                p, prior[c] = _one_pass(len(passes[c]) + 1, c, f, frames[c], prior[c], full_credibility, decimals, by_hand.get((f.name, c)))
                passes[c].append(p)
    first = {c: tuple(ps) for c, ps in passes.items()}
    factors = tuple(final[f.name] for f in factors)
    groups = [tuple(g) for g in combine] + [(c,) for c in average_rates if not any(c in g for g in combine)]
    if any(c not in average_rates for g in groups for c in g):
        raise ValueError("a coverage to combine is not in the plan")
    unknown = [f for f in linked if f not in {x.name for x in factors} or next(x for x in factors if x.name == f).kind in MANDATORY]
    if unknown:
        raise ValueError(f"no optional factor is called {', '.join(unknown)}")
    if linked and weight_exposures:
        raise ValueError("linked factors are weighed with the data of the analysis, so no other exposures can be given")
    apart = lambda ps: {c: _separation(c, factors, ps[c], frames[c], linked) for c in ps} if linked else {}

    def weigh(then: Mapping[str, Sequence[Pass]]) -> tuple[Weights, ...]:
        before, after = apart(first), apart(then)
        return tuple(_weights(g, first, then, average_rates, changes, good_driver_share, weight_exposures or {}, before, after) for g in groups)

    weights, last = weigh(first), first
    if correct:
        moved: dict[str, dict[str, float]] = {c: {} for c in first}
        for _ in range(10):  # rounding, or factors rated together, can leave a weight just out of place
            if not any(w.violations() for w in weights):
                break
            for w in weights:
                for f, k in corrections(w, correct, "final").items() if w.violations() else ():
                    for c in w.parts:
                        moved[c][f] = moved[c].get(f, 1.0) * k
            last = {c: tuple(_corrected(p, moved[c].get(p.factor, 1.0), decimals) for p in ps) for c, ps in first.items()}
            weights = weigh(last)
    order = list(average_rates)
    weights = tuple(sorted(weights, key=lambda w: order.index(w.parts[0])))
    return ClassPlan(factors, last, first, dict(average_rates), good_driver_share, weights, tuple(bandings), tuple(apart(last).values()), _together(last, today, final, original, frames), correct, full_credibility, decimals)


def _together(passes: Mapping[str, Sequence[Pass]], today: Mapping[str, ClassFactor], new: Mapping[str, ClassFactor], original: Mapping[str, pd.DataFrame], frames: Mapping[str, pd.DataFrame]) -> dict[str, tuple[float, float]]:
    """Every factor multiplied together on each row, averaged over the exposures, before and after."""
    out = {}
    for c, ps in passes.items():
        x = original[c].exposure.to_numpy(float)
        now, then = np.ones(len(x)), np.ones(len(x))
        for p in ps:
            now = now * original[c][today[p.factor].column].astype(str).map({str(k): v for k, v in today[p.factor].current[c].items()}).to_numpy(float)
            then = then * frames[c][new[p.factor].column].astype(str).map({v.category: v.selected for v in p.levels}).to_numpy(float)
        out[c] = (float(np.average(now, weights=x)), float(np.average(then, weights=x)))
    return out


def _on_new_bands(f: ClassFactor, b: Banding, frames: Mapping[str, pd.DataFrame]) -> ClassFactor:
    """Each new band starts from the average of today's factors for the ZIP codes in it."""
    out = {}
    for c, now in f.current.items():
        if c not in frames:
            continue
        d = frames[c]
        band, factor, x = d[b.rule.zip].astype(str).map(b.assignment), d[f.column].astype(str).map({str(k): v for k, v in now.items()}), d.exposure
        if factor.isna().any():
            raise ValueError(f"{f.name}, {c}: the experience has bands the plan does not: {', '.join(sorted(set(d[f.column].astype(str)[factor.isna()]))[:5])}")
        t = pd.DataFrame({"band": band, "x": x, "fx": factor * x}).groupby("band")[["x", "fx"]].sum()
        whole = float((factor * x).sum() / x.sum())
        out[c] = {k: float(t.fx[k] / t.x[k]) if k in t.index and t.x[k] > 0 else whole for k in sorted(set(b.assignment.values()), key=int)}
    return replace(f, current=out)


def _corrected(p: Pass, k: float, decimals: int) -> Pass:
    if k == 1.0:
        return p
    average = p.average("selected")
    chosen = {x.category: maybe_round((1 + k * (x.balanced - 1)) * average, decimals) for x in p.levels}
    if min(chosen.values()) <= 0:
        raise ValueError(f"{p.factor}, {p.coverage}: pumping by {k:.2f} takes a factor to zero or below; temper the optional factors instead")
    after = sum(chosen[x.category] * x.exposure for x in p.levels) / p.exposure
    return replace(p, levels=tuple(replace(x, selected=chosen[x.category], balanced=chosen[x.category] / after) for x in p.levels), correction=k)


def _weights(group: tuple[str, ...], before: Mapping[str, Sequence[Pass]], after: Mapping[str, Sequence[Pass]], rates: Mapping[str, float], changes: Mapping[str, float], share: float | None, other: Mapping, apart: Mapping[str, Separated], apart_after: Mapping[str, Separated]) -> Weights:
    total: dict[str, list] = {}
    discount = 0.0
    for c in group:
        b = rates[c] * (1 + changes.get(c, 0.0))
        for p, q in zip(before[c], after[c]):
            row = total.setdefault(p.factor, [p.kind, 0.0, q.correction, 0.0])
            for i, one, split in ((1, p, apart), (3, q, apart_after)):
                if c in split and p.factor in split[c].distance:
                    row[i] += split[c].distance[p.factor] * b
                else:
                    row[i] += sum(factor_weight_by_level([x.selected for x in one.levels], weighing(one, other), b))
        if share is not None:
            discount += sum(factor_weight_by_level(good_driver_relativities(share), [1 - share, share], b))
    return Weights(" + ".join(group), group, tuple(Weight(f, *v) for f, v in total.items()), discount)


def _separation(c: str, factors: Sequence[ClassFactor], passes: Sequence[Pass], d: pd.DataFrame, linked: Sequence[str]) -> Separated:
    by = {f.name: f for f in factors}
    names = [*(p.factor for p in passes if p.kind == MANDATORY[2]), *(p.factor for p in passes if p.factor in linked)]
    selected = {p.factor: {x.category: x.selected for x in p.levels} for p in passes}
    t = pd.DataFrame({n: d[by[n].column].astype(str).to_numpy() for n in names}).assign(exposure=d.exposure.to_numpy(float)).groupby(names, as_index=False).exposure.sum()
    t = t[t.exposure > 0]
    t["combined"] = np.prod([t[n].map(selected[n]).to_numpy(float) for n in names], axis=0)
    return separate(c, names, t.to_dict("records"))


def weighing(p: Pass, other: Mapping[tuple[str, str], Mapping[str, float]]) -> list[float]:
    """The exposures a factor is weighed with, by category."""
    mine = other.get((p.factor, p.coverage))
    return [x.exposure for x in p.levels] if mine is None else [float(mine.get(x.category, 0.0)) for x in p.levels]


__all__ = ["BandRule", "Banding", "ClassFactor", "ClassPlan", "FREQUENCY", "Level", "MANDATORY", "OPTIONAL", "Pass", "SEVERITY", "Separated", "Weight", "Weights", "ZipRow",
           "analyze", "build_bands", "corrections", "factors_from_plan", "group_values", "in_order", "separate", "weighing"]
