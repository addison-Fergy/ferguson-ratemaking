"""The experience steps: data checks, premium at current rates, losses, development, trend and ultimates."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..data.aggregate import Cap, loss_summary, first_full_quarter, premium_by_period, quarter_totals, roll, triangle, year_lag, year_of, year_start
from ..data import summary as totals
from ..data.checks import Report, run_checks, standard_checks
from ..data.reports import compare_reports
from ..data.schema import DataException, Loaded
from ..development import (
    Triangle,
    age_to_ultimate,
    average_excluding_high_low,
    bornhuetter_ferguson_ultimate,
    geometric_average,
    simple_average,
    volume_weighted_average,
)
from ..reserving import benktander_ultimate, cape_cod, fit_tail
from ..timeutil import year_fraction
from ..trend import exponential_fit, trend_factor
from ..trend_tests import TrendRegression, credibility_weighted_trend, t_critical, trend_regression
from . import growth
from .choices import Decided, Pick, decide
from .industry import plausibility_checks
from .results import Development, GrowthView, PremiumSeries, PremiumTrend, TrendChoice, TrendSeries, UltimateYear
from .settings import RUN_TABLES, Sources

ULTIMATE_METHODS = ("chain ladder", "bornhuetter-ferguson", "benktander", "cape cod")
REPEATED = "repeated claim number"  # the one error that can never stand
LOSS_BASES = {"incurred": ("incurred_loss", "incurred_alae"), "paid": ("paid_loss", "paid_alae")}


def _reports(data: Sequence[str], reports: Sequence[str]):
    """The carrier's own summaries, beside the tables the run reads."""

    def step(g: Mapping[str, Any]) -> tuple[DataException, ...]:
        said = g["report definitions"]
        given = {k: Loaded(k, g[k], (), "", (), said[k]) if k in said else g[k] for k in reports}
        return compare_reports({k: g[k] for k in data}, given, g["settings.valuation"], year_begins=g["settings.year_begins"])

    return step


def _checks(g: Mapping[str, Any]) -> Report:
    tables = {k: g[k] for k in RUN_TABLES if k in g}
    checks = standard_checks(g["settings.valuation"], g["settings.year_begins"], **plausibility_checks(g["settings.line"]))
    base = run_checks(tables, (*checks, *g["extra checks"]))
    compared = g["report comparison"] if "report comparison" in g else ()
    return replace(base, exceptions=tuple(g["loading exceptions"]) + base.exceptions + tuple(compared))


def _gate(g: Mapping[str, Any]) -> tuple[str, ...]:
    """Nothing is calculated on data with open errors. Accepted ones are carried with their reasons."""
    accepted = g["settings.accepted"] or {}
    if REPEATED in accepted and (found := g["data checks"].of(REPEATED)):
        raise ValueError(
            f"{found[0].message}: claim numbers that appear twice cannot be accepted, because their losses would be counted twice. "
            "Take out the copies with without_repeated_claims, or number the claims apart"
        )
    open_ = [e for e in g["data checks"].exceptions if e.severity == "error" and e.check not in accepted]
    if open_:
        raise ValueError(
            f"{len(open_)} data errors are open: "
            + "; ".join(f"{e.check} ({e.message})" for e in open_[:3])
            + ". Fix the data, or accept each one with a reason"
            + ("; repeated claim numbers have to be fixed, and without_repeated_claims takes out exact copies" if any(e.check == REPEATED for e in open_) else "")
        )
    return tuple(f"{k}: {v}" for k, v in accepted.items())


def _for(frame: pd.DataFrame, coverage: str) -> pd.DataFrame:
    return frame[frame.coverage == coverage]


def _premium(c: str):
    def step(g: Mapping[str, Any]) -> pd.DataFrame:
        begins = g["settings.year_begins"]
        f = premium_by_period(_for(g["policy_transactions"], c), g["settings.valuation"], year_begins=begins)
        return (
            f.assign(year=year_of(f.period_start, begins))
            .drop(columns=["period_start", "coverage"])
            .set_index("year", drop=False)
        )

    return step


def _premium_totals(c: str):
    def step(g: Mapping[str, Any]) -> pd.DataFrame:
        return totals.premium_years(
            totals.one_coverage(g["premium_summary"], c, "premium summary"), g["settings.valuation"], g["settings.year_begins"]
        )

    return step


def _loss_totals(c: str):
    def step(g: Mapping[str, Any]) -> pd.DataFrame:
        s = totals.losses(
            totals.one_coverage(g["loss_summary"], c, "loss summary"), g["settings.valuation"], g["settings.loss_cap"], g["settings.year_begins"]
        )
        if "reported" not in s or s.reported.isna().any():
            raise ValueError("the loss summary needs reported claim counts; credibility rests on them")
        return s

    return step


def _losses(c: str):
    def step(g: Mapping[str, Any]) -> pd.DataFrame:
        cl = _for(g["claims"], c)
        cap = g["settings.loss_cap"]
        return loss_summary(
            cl,
            g["claim_transactions"][g["claim_transactions"].claim_id.isin(cl.claim_id)],
            g["settings.valuation"],
            cap=None if cap is None else Cap(cap),
            year_begins=g["settings.year_begins"],
        )

    return step


def development_averages(tri: Triangle) -> dict[str, tuple[float, ...]]:
    """The usual averages. A short column uses the years it has, and a year with nothing to grow from has no factor."""
    n = len(tri.ages) - 1
    out = {}
    for label, f, last in (
        ("volume weighted, all years", volume_weighted_average, None),
        ("volume weighted, last 3", volume_weighted_average, 3),
        ("volume weighted, last 5", volume_weighted_average, 5),
        ("simple, all years", simple_average, None),
        ("simple, last 3", simple_average, 3),
        ("geometric, all years", geometric_average, None),
        ("simple, excluding high and low", average_excluding_high_low, None),
    ):
        row = []
        for j in range(n):
            pairs = [a for _, a, _ in tri.column(j) if a or f is volume_weighted_average]
            if not pairs or (f is volume_weighted_average and sum(pairs[-(last or len(pairs)) :]) == 0):
                row.append(1.0)  # nothing to measure at this age
            elif f is average_excluding_high_low and len(pairs) < 3:
                row.append(simple_average(tri, j))
            else:
                row.append(f(tri, j, min(last, len(pairs)) if last else None))
        out[label] = tuple(row)
    return out


def _tail(choice: Any, ages: Sequence[int], selected: Sequence[float]) -> float:
    """A number, or a curve through the selected factors: Pick("exponential decay") or Pick("inverse power")."""
    return float(choice) if not isinstance(choice, Pick) else fit_tail(ages, selected, choice.label).tail


def _development(c: str):
    def step(g: Mapping[str, Any]) -> Development:
        basis = g[f"choice.loss basis/{c}"]
        earned = g[f"premium/{c}"].earned_premium
        # a year that earned premium and had no claims is experience too: it stays, at zero
        tri = triangle(g[f"losses/{c}"], LOSS_BASES[basis], years=[int(y) for y in earned.index[earned > 0]])
        averages = development_averages(tri)
        d = decide(g[f"choice.development/{c}"], averages)
        if len(d.value) != len(tri.ages) - 1:
            raise ValueError(f"{len(d.value)} development factors for {len(tri.ages) - 1} ages")
        for age, f in zip(tri.ages, d.value):
            if f <= 0:
                raise ValueError(
                    f"the factor after {age} months is {f:.3f}, so losses fall to nothing or below; "
                    "check that the triangle holds running totals, not each period's change"
                )
        tail = _tail(g[f"choice.tail/{c}"], tri.ages, d.value)
        return Development(basis, tri, averages, tuple(d.value), d.label, tail, tuple(age_to_ultimate(d.value, tail)))

    return step


def _on_level(c: str):
    """Factor to today's rates by calendar year.

    ``by policy`` applies to each transaction every change made after its term
    began. ``parallelogram`` assumes even writing (W&M ch. 5).
    """

    def step(g: Mapping[str, Any]) -> Decided:
        t = _for(g["policy_transactions"], c)
        r, begins = _changes(g, c), g["settings.year_begins"]
        level = (
            premium_by_period(t.assign(written_premium=t.written_premium * _by_policy(t, r)), g["settings.valuation"], year_begins=begins)
            .assign(year=lambda d: year_of(d.period_start, begins))
            .set_index("year")
            .earned_premium
        )
        earned = g[f"premium/{c}"].earned_premium
        by_policy = {int(y): float(level[y] / earned[y]) if earned[y] else 1.0 for y in earned.index}
        by_area = _parallelogram(term_mix(t), r, _years(by_policy, begins))
        choice = g[f"choice.on-level method/{c}"]
        return decide(
            Pick(choice) if isinstance(choice, str) else choice, {"by policy": by_policy, "parallelogram": by_area}
        )

    return step


def _by_policy(t: pd.DataFrame, r: pd.DataFrame) -> np.ndarray:
    """For each transaction, every rate change made after its term began."""
    began = t.term_effective_date if "term_effective_date" in t else t.effective_date
    factor = np.ones(len(t))
    renewal = r.renewal_date.fillna(r.effective_date) if "renewal_date" in r else r.effective_date
    is_new = (began == began.groupby(t.policy_id).transform("min")).to_numpy()
    for new_from, renew_from, change in zip(r.effective_date, renewal, r.change):
        before = np.where(is_new, began < new_from, began < renew_from)
        factor *= np.where(before, 1.0 + change, 1.0)
    return factor


def _changes(g: Mapping[str, Any], c: str) -> pd.DataFrame:
    """The coverage's rate changes, oldest first."""
    r = g["rate_changes"]
    if "coverage" in r and r.coverage.notna().any():
        r = r[(r.coverage == c) | r.coverage.isna()]
    # every change in force before the new rates start, including one after the valuation date
    return r[r.effective_date < pd.Timestamp(g["settings.effective"])].sort_values("effective_date")


def _on_level_totals(c: str):
    """Yearly premium cannot be split by policy: the parallelogram method, or the carrier's own restated premium."""

    def step(g: Mapping[str, Any]) -> Decided:
        prem = g[f"premium/{c}"]
        options = {"parallelogram": _parallelogram(_past_terms(g), _changes(g, c), _years(prem.index, g["settings.year_begins"]))}
        if "on_level_premium" in prem:
            options["carrier's own"] = {
                int(y): float(a / b) if b else 1.0
                for y, a, b in zip(prem.index, prem.on_level_premium, prem.earned_premium)
            }
        choice = g[f"choice.on-level method/{c}"]
        if choice == "by policy":
            raise ValueError("premium by policy needs policy transactions; yearly totals can use the parallelogram")
        return decide(Pick(choice) if isinstance(choice, str) else choice, options)

    return step


def term_mix(t: pd.DataFrame) -> pd.Series:
    """Share of premium by policy length in months."""
    whole = t[t.transaction_type.isin(["new", "renewal"])]
    months = ((whole.expiration_date - whole.effective_date).dt.days / 30.4375).round().astype(int).clip(lower=1)
    share = whole.written_premium.groupby(months).sum()
    return share[share > 0.01 * share.sum()] / share[share > 0.01 * share.sum()].sum()


def _past_terms(g: Mapping[str, Any]) -> pd.Series:
    mix = g["settings.past_terms"] or {g["settings.term_months"]: 1.0}
    if abs(sum(mix.values()) - 1) > 1e-6 or min(mix.values()) < 0:
        raise ValueError("the shares of past policy lengths must add to 1")
    return pd.Series(dict(mix), dtype=float)


def _years(years: Iterable[int], begins: int) -> dict[int, tuple[float, float]]:
    """Each year's first and last moment, in decimal years."""
    return {int(y): (y - year_lag(begins), y + 1 - year_lag(begins)) for y in years}


def _parallelogram(share: pd.Series, r: pd.DataFrame, periods: Mapping[Any, tuple[float, float]]) -> dict[Any, float]:
    """Each policy length on its own, weighted by its premium. ``periods``: name -> start and end in decimal years."""
    from ..onlevel import RateChange, parallelogram_onlevel_factor

    changes = [RateChange(year_fraction(d.date()), float(x)) for d, x in zip(r.effective_date, r.change)]
    out = {}
    for y, (start, end) in periods.items():
        # weights are at historical rates, so average the inverse factors
        out[y] = 1 / sum(
            w / (parallelogram_onlevel_factor(changes, float(start), float(end), m / 12).factor if changes else 1.0)
            for m, w in share.items()
        )
    return out


def _premium_series(c: str, sources: Sources):
    """Average premium at current rates by quarter where the tables have quarters, otherwise by year."""

    def step(g: Mapping[str, Any]) -> PremiumSeries:
        try:
            return own(g)
        except ValueError as e:  # said again if the trend turns out to need it; an entered trend does not
            return PremiumSeries(pd.DataFrame(columns=["quarter_end", "average_premium"]), 4, {"none": 0.0}, None, (), str(e))

    def own(g: Mapping[str, Any]) -> PremiumSeries:
        valuation, begins = g["settings.valuation"], g["settings.year_begins"]
        if sources.premium == "detail":
            t, r = _for(g["policy_transactions"], c), _changes(g, c)
            if g[f"on-level/{c}"].label != "parallelogram":
                q = growth.leveled_detail(t, _by_policy(t, r), valuation)
                return growth.premium_series(q.assign(as_charged=growth.leveled_detail(t, np.ones(len(t)), valuation).earned_premium), 4)
            q = growth.leveled_detail(t, np.ones(len(t)), valuation)
            q = q.assign(as_charged=q.earned_premium)
            return growth.premium_series(q.assign(earned_premium=q.earned_premium * pd.Series(_parallelogram(term_mix(t), r, _spans(q.index, 3)))), 4)
        p = totals.one_coverage(g["premium_summary"], c, "premium summary")
        own = g[f"on-level/{c}"].label == "carrier's own"
        if growth.is_quarterly(p):
            q = p.groupby("period_start")[["earned_exposure", "earned_premium", *(("on_level_premium",) if own else ())]].sum()
            months = 3
        else:
            q = g[f"premium/{c}"]
            q = q.set_axis([year_start(y, begins) for y in q.index])
            months = 12
        if "earned_exposure" not in q:
            raise ValueError("a premium trend needs earned exposures beside earned premium")
        level = q.on_level_premium if own else q.earned_premium * pd.Series(_parallelogram(_past_terms(g), _changes(g, c), _spans(q.index, months)))
        q = growth.finished(q[["earned_exposure"]].assign(earned_premium=level, as_charged=q.earned_premium), valuation, months)
        return growth.premium_series(q, 12 // months)

    return step


def _spans(starts: Iterable[pd.Timestamp], months: int) -> dict[pd.Timestamp, tuple[float, float]]:
    return {d: (d.year + (d.month - 1) / 12, d.year + (d.month - 1 + months) / 12) for d in starts}


def _premium_trend(c: str, tied: bool = False):
    """``tied``: the state wants the same number of points as the loss trend."""

    def step(g: Mapping[str, Any]) -> PremiumTrend:
        s: PremiumSeries = g[f"premium series/{c}"]
        d = growth.premium_trend(s, g[f"choice.premium trend/{c}"], g[f"trend/{c}"] if tied else None)
        return PremiumTrend(float(d.value), d.label, s.options, s.data, s.range, s.concerns)

    return step


LONGEST, SHORTEST = growth.LONGEST, growth.SHORTEST
WIDEST = 0.03  # a 95% range more than this many points a year either side is a weak trend
APART = 0.03  # how far coverages' true yearly trends usually lie from each other
KEEP = {"frequency and severity": 1.0, "half of frequency, and severity": 0.5, "a quarter of frequency, and severity": 0.25, "severity only": 0.0}
STARTING = 0.25  # share of the frequency change in the default trend
RECENT = 0.05  # the last three years, or the industry, this far from the default means history does not settle the trend
WEIGHTED = "weighted with the book"
INDUSTRY = "weighted with the industry"


def _trend_series(c: str, sources: Sources):
    """The coverage's own experience, before anything is chosen from it."""

    def step(g: Mapping[str, Any]) -> TrendSeries:
        try:
            return _own_series(c, sources, g)
        except ValueError as e:  # said again if the trend turns out to need it; an entered trend does not
            none = pd.DataFrame(columns=["claims", "loss", "frequency", "severity", "pure_premium"])
            return TrendSeries(none, 4 if sources.quarterly else 1, {}, (), str(e))

    return step


def _own_series(c: str, sources: Sources, g: Mapping[str, Any]) -> TrendSeries:
    """By quarter where the tables allow it, otherwise from the triangles' diagonals, a point a year."""
    valuation = g["settings.valuation"]
    if sources.detail:
        q = quarter_totals(
            _for(g["policy_transactions"], c), g["claims"], g["claim_transactions"], valuation, coverage=c
        )
    elif not sources.quarterly:
        years = totals.yearly_trend(g[f"losses/{c}"], g[f"premium/{c}"], valuation, g["settings.year_begins"])
        points = years.rename(columns={"exposure": "earned_exposure"}).set_index("quarter_end")
        points.index = pd.DatetimeIndex([d + pd.Timedelta(days=1) - pd.DateOffset(years=1) for d in points.index])
        begins = totals.first_full_period(g[f"losses/{c}"])  # the diagonals hold no accident year before the first
        return TrendSeries(years, 1, *_separate(points, 1, begins))
    else:
        premium = (
            premium_by_period(_for(g["policy_transactions"], c), valuation, period="Q")
            if sources.premium == "detail"
            else totals.one_coverage(g["premium_summary"], c, "premium summary")
        )
        if sources.losses == "totals":
            quarters = totals.one_coverage(g["quarterly_losses"], c, "quarterly losses")
        else:
            quarters = totals.quarterly_losses(
                g["claims"][g["claims"].coverage == c],
                g["claim_transactions"],
                valuation,
                sorted(premium.period_start.unique()),
            )
        q = totals.quarter_totals(quarters, premium, valuation)
    begins = None
    if sources.losses == "detail" and len(q):
        begins = first_full_quarter(
            g["claims"], g["claim_transactions"], valuation, coverage=c, first_exposure=q.index[0]
        )
    elif len(q) and totals.leaves_out_older(q, g[f"losses/{c}"], g["settings.year_begins"]):
        begins = totals.first_full_period(g[f"losses/{c}"])
    return TrendSeries(roll(q), 4, *_separate(q, 4, begins), quarters=q)


def _separate(
    points: pd.DataFrame, per_year: int, begins: pd.Timestamp | None
) -> tuple[dict[str, TrendRegression], tuple[str, ...]]:
    """Frequency and severity fitted to points that share no claims, and what makes them weak.

    A quarter counts by its claims, seasons have their own terms, and the history is as long as
    there is (up to ``LONGEST`` years), so one odd stretch such as the pandemic cannot set the trend alone.
    """
    unit = "quarters" if per_year == 4 else "years"
    p, notes = points.iloc[-LONGEST * per_year :], []
    if begins is not None:
        n = max(int((p.index >= begins).sum()), min(SHORTEST[per_year], len(p)))
        p = p.iloc[-n:]
        early = int((p.index < begins).sum())
        if early:
            notes.append(
                f"the file has no claims from before {points.index[0].date()}, so quarters before {begins.date()} miss some "
                f"closings, and {early} of them had to be used"
            )
    claims, loss, cars = (p[k].to_numpy(float) for k in ("claims", "loss", "earned_exposure"))
    # claims reported show a change in frequency sooner than claims closed, and do not move with the speed of closing
    counts = p.reported.to_numpy(float) if "reported" in p and (p.reported > 0).all() else claims
    empty = np.flatnonzero(~((claims > 0) & (loss > 0) & (cars > 0)))
    good = len(p) - len(empty)
    if good < SHORTEST[per_year] or good < 0.6 * len(p):
        return {}, (f"only {good} {unit} have paid claims, too few to fit a trend",)
    fits = {
        name: trend_regression(
            [a / b if b > 0 else 0.0 for a, b in zip(top, bottom)],
            periods_per_year=per_year,
            seasonal=per_year == 4,
            exclude=empty.tolist(),
            weights=weights.tolist(),
        )
        for name, top, bottom, weights in (("frequency", counts, cars, counts), ("severity", loss, claims, claims))
    }
    low, high = _range(fits, per_year)
    if (high - low) / 2 > WIDEST:
        notes.insert(
            0,
            f"{good} {unit} with {claims.sum():,.0f} paid claims put this coverage's own trend anywhere from {low:+.1%} to {high:+.1%} a year",
        )
    return fits, tuple(notes)


def _own(fits: Mapping[str, TrendRegression], per_year: int, keep: float = STARTING) -> tuple[float, float]:
    """Yearly trend in logs with ``keep`` of the frequency change, and its standard error."""
    f, s = fits["frequency"].term("trend"), fits["severity"].term("trend")
    return per_year * (keep * f.estimate + s.estimate), per_year * math.hypot(keep * f.standard_error, s.standard_error)


def _range(fits: Mapping[str, TrendRegression], per_year: int) -> tuple[float, float]:
    mid, error = _own(fits, per_year)
    half = t_critical(0.95, fits["severity"].degrees_of_freedom) * error
    return math.expm1(mid - half), math.expm1(mid + half)


def _with_the_book(c: str, series: Mapping[str, TrendSeries]) -> float | None:
    """The coverage's own trend, credibility weighted with the trend of all the run's coverages.

    Each coverage counts by how closely its data fixes its trend, allowing for coverages whose
    true trends differ by about ``APART``. A coverage with many claims keeps nearly its own.
    """
    known = {k: _own(s.fits, s.per_year) for k, s in series.items() if s.fits}
    if not known:
        return None
    weight = {k: 1.0 / (APART**2 + e**2) for k, (_, e) in known.items()}
    book = sum(weight[k] * m for k, (m, _) in known.items()) / sum(weight.values())
    if c not in known:
        return math.expm1(book)
    own, error = known[c]
    z = APART**2 / (APART**2 + error**2)
    return math.expm1(credibility_weighted_trend(own, book, z))


def _industry_series(c: str):
    def step(g: Mapping[str, Any]) -> TrendSeries:
        q = totals.one_coverage(g["industry_losses"], c, "industry losses").set_index("period_start").sort_index()
        q = q[["earned_exposure", "claims", "loss"]]
        q = q[q.index + pd.DateOffset(months=3) <= pd.Timestamp(g["settings.valuation"]) + pd.Timedelta(days=1)]
        gone = pd.date_range(q.index.min(), q.index.max(), freq="QS").difference(q.index) if len(q) else ()
        if len(gone):
            raise ValueError(f"the industry losses have no quarter starting {gone[0].date()} for {c}")
        fits, notes = _separate(q, 4, None) if len(q) else ({}, ())
        if not fits:
            raise ValueError(f"the industry losses for {c} have only {len(q)} quarters by the valuation date, and a trend needs {SHORTEST[4]}")
        return TrendSeries(roll(q.assign(earned_premium=0.0)), 4, fits, notes)

    return step


def _with_the_industry(mine: TrendSeries, industry: TrendSeries) -> float:
    """The coverage's own trend, credibility weighted with the industry's for the same coverage."""
    outside, _ = _own(industry.fits, 4)
    if not mine.fits:
        return math.expm1(outside)
    own, error = _own(mine.fits, mine.per_year)
    return math.expm1(credibility_weighted_trend(own, outside, APART**2 / (APART**2 + error**2)))


def _unsettled(start: float, recent: Mapping[str, float], industry: TrendSeries | None) -> tuple[tuple[str, float], ...]:
    """Where other readings of the history sit far from the default, and the trend each gives. A steady but wrong trend shows only here.

    Neither side is known to be right: after a one-time change the last three years mislead as often as they help.
    """
    out = []
    if recent:
        k, far = max(recent.items(), key=lambda x: abs(x[1] - start))
        if abs(far - start) > RECENT:
            out.append((f"the engine starts from {start:+.1%} a year, but {k} give {far:+.1%}; it may be too {'low' if far > start else 'high'}", far))
    if industry is not None:
        theirs = math.expm1(_own(industry.fits, 4)[0])
        if abs(theirs - start) > RECENT:
            out.append((f"the engine starts from {start:+.1%} a year, but industry data gives {theirs:+.1%}", theirs))
    return tuple(out)


def _growth(c: str, coverages: Sequence[str], has_industry: bool, rule: growth.WindowRule | None):
    """The trends the state allows, and the engine's recommendation. None when no trend can be fitted at all."""

    def step(g: Mapping[str, Any]) -> GrowthView | None:
        series = {k: g[f"trend series/{k}"] for k in coverages}
        mine, industry = series[c], g[f"industry trend/{c}"] if has_industry else None
        start = _with_the_book(c, series) if industry is None else _with_the_industry(mine, industry)
        if start is None or mine.error:
            return None
        label = f"{WEIGHTED if industry is None else INDUSTRY}, separate {'quarters' if mine.per_year == 4 else 'years'}"
        windows = {} if rule is None else growth.window_options(mine, industry, rule)
        return growth.growth_view(start, label, g[f"premium series/{c}"], windows, has_industry, rule)

    return step


def _trend(c: str, coverages: Sequence[str], has_industry: bool = False, rule: growth.WindowRule | None = None):
    def step(g: Mapping[str, Any]) -> TrendChoice:
        series = {k: g[f"trend series/{k}"] for k in coverages}
        mine, choice, view = series[c], g[f"choice.loss trend/{c}"], g[f"growth/{c}"]
        if mine.error and isinstance(choice, Pick) and choice.label != "none":
            raise ValueError(mine.error)
        if choice == Pick(growth.RECOMMENDED):
            if view is None:
                raise ValueError("there are too few claims to fit a loss trend; enter one with a reason")
            choice = Pick(view.recommended)
        return _fit_trend(mine, choice, _with_the_book(c, series), g[f"industry trend/{c}"] if has_industry else None, view if rule else None)

    return step


def _fit_trend(
    series: TrendSeries, choice: Any, weighted: float | None, industry: TrendSeries | None = None, view: GrowthView | None = None
) -> TrendChoice:
    q, per_year = series.data, series.per_year
    empty = np.flatnonzero(~((q.claims > 0) & (q.loss > 0)).to_numpy())
    usable = q.iloc[
        empty[-1] + 1 if len(empty) else 0 :
    ]  # points must be evenly spaced, so start after the last empty window
    f, s, p, fit = {}, {}, {}, {}
    sizes = (
        [(f"{n} points", n) for n in (6, 8, 12, 16, 20, 24)]
        if per_year == 4
        else [*((f"last {n} years", n) for n in (3, 5) if n < len(usable)), ("all years", len(usable))]
    )
    for label, n in sizes:
        if len(usable) >= max(n, 3):
            a, b = (exponential_fit(usable[k].tolist(), per_year, n) for k in ("frequency", "severity"))
            f[label], s[label], p[label] = (
                a.annual_change,
                b.annual_change,
                exponential_fit(usable.pure_premium.tolist(), per_year, n).annual_change,
            )
            fit[label] = (a.r_squared, b.r_squared)
    options, recent, lately = {"none": 0.0}, {}, "12 points" if per_year == 4 else "last 3 years"
    known = "reported_frequency" in usable and (usable.reported_frequency > 0).all()
    for k, n in sizes:
        if k not in f:
            continue
        options[f"frequency and severity, {k}"] = (1 + f[k]) * (1 + s[k]) - 1
        if known:
            new = exponential_fit(usable.reported_frequency.tolist(), per_year, n).annual_change
            options[f"reported frequency and severity, {k}"] = (1 + new) * (1 + s[k]) - 1
        if "closed_severity" in usable:
            whole = exponential_fit(usable.closed_severity.tolist(), per_year, n).annual_change if (usable.closed_severity.iloc[-n:] > 0).all() else None
            if whole is not None:
                options[f"frequency and closed severity, {k}"] = (1 + f[k]) * (1 + whole) - 1
                if known:
                    options[f"reported frequency and closed severity, {k}"] = (1 + new) * (1 + whole) - 1
        options[f"pure premium, {k}"] = p[k]
    for name, label in (("paid claims", "frequency and severity"), ("reported claims", "reported frequency and severity")):
        if f"{label}, {lately}" in options:
            recent[f"the last three years of {name}"] = options[f"{label}, {lately}"]
    k = "separate quarters" if per_year == 4 else "separate years"
    span = None
    if series.fits:
        a, b = series.fits["frequency"], series.fits["severity"]
        f[k], s[k], fit[k] = a.annual_change, b.annual_change, (a.r_squared, b.r_squared)
        p[k] = (1 + f[k]) * (1 + s[k]) - 1
        options |= {f"{name}, {k}": math.expm1(_own(series.fits, per_year, keep)[0]) for name, keep in KEEP.items()}
        span = _range(series.fits, per_year)
    start = weighted
    if weighted is not None:
        options[f"{WEIGHTED}, {k}"] = weighted
    if industry is not None:
        start = options[f"{INDUSTRY}, {k}"] = _with_the_industry(series, industry)
        options["industry alone"] = math.expm1(_own(industry.fits, 4)[0])
    if view is not None:  # what the state allows, with the credibility it gives
        options |= {o.label: o.loss for o in view.options}
        start = options[view.recommended]
    noise = [None] * len(series.concerns)
    if span is not None and start is not None and (span[1] - span[0]) / 2 > WIDEST:
        noise[0] = max(span, key=lambda x: abs(x - start))  # type: ignore[call-overload]
        z = next((o.credibility for o in view.options if o.label == view.recommended), None) if view is not None else None
        if z is not None:  # the state's rule already gives the rest of the weight to the industry
            noise[0] = start + z * (noise[0] - start)
    others = [*zip(series.concerns, noise), *(_unsettled(start, recent, industry) if start is not None else ())]
    d = decide(choice, options)
    return TrendChoice(
        float(d.value), d.label, f, s, p, fit, q, options, series.fits, span, tuple(m for m, _ in others), tuple(x for _, x in others), start
    )


def _counted(s: pd.DataFrame, without_zero: bool) -> pd.DataFrame:
    """Claims for credibility: every claim reported, or only those not closed without payment."""
    if without_zero and "closed" in s and "closed_with_pay" in s and s[["closed", "closed_with_pay"]].notna().all().all():
        return s.assign(_count=s.reported - (s.closed - s.closed_with_pay))
    return s.assign(_count=s.reported)


def _ultimates(c: str, without_zero: bool = False):
    """``without_zero``: California leaves claims closed without payment out of the count behind credibility."""

    def step(g: Mapping[str, Any]) -> tuple[UltimateYear, ...]:
        dev: Development = g[f"development/{c}"]
        method, elr = g[f"choice.ultimate method/{c}"], g[f"choice.expected loss ratio/{c}"]
        if method not in ULTIMATE_METHODS:
            raise ValueError(f"unknown ultimate method '{method}'")
        prem, level, trend = g[f"premium/{c}"], g[f"on-level/{c}"].value, g[f"trend/{c}"].annual
        counts = triangle(_counted(g[f"losses/{c}"], without_zero), "_count", years=dev.triangle.origins)
        rows = []
        for y in dev.triangle.origins:
            age, reported = dev.triangle.latest(y)
            f = dev.to_ultimate[dev.triangle.ages.index(age)]
            rows.append((y, age, reported, f, reported * f, counts.latest(y)[1]))
        last = rows[-1][0]
        on = {y: float(prem.earned_premium.get(y, 0.0)) * level.get(y, 1.0) for y, *_ in rows}
        if elr is None:
            # the mature years' own experience at current rates and the latest year's cost level
            base = [(cl * trend_factor(trend, last - y), on[y]) for y, _, _, f, cl, _ in rows if f < 2.0 and on[y] > 0]
            elr = sum(a for a, _ in base) / sum(b for _, b in base) if base else None
        used = [r for r in rows if on[r[0]] > 0]  # Cape Cod takes its expected loss ratio from every year with premium
        cc = (
            {
                r.origin: r.ultimate
                for r in cape_cod(
                    {r[0]: on[r[0]] for r in used},
                    {r[0]: r[2] for r in used},
                    {r[0]: r[3] for r in used},
                    to_common_level={r[0]: trend_factor(trend, last - r[0]) for r in used},
                    minimum_cdf=None,
                ).rows
            }
            if used
            else {}
        )
        out = []
        for y, age, reported, f, cl, n in rows:
            expected = None if elr is None else float(elr) * on[y] / trend_factor(trend, last - y)
            bf = None if expected is None else bornhuetter_ferguson_ultimate(reported, expected, f)
            gb = None if expected is None else benktander_ultimate(reported, expected, f)
            chosen = dict(zip(ULTIMATE_METHODS, (cl, bf, gb, cc.get(y))))[method]
            if chosen is None:
                raise ValueError(
                    "Cape Cod needs premium in every year"
                    if method == "cape cod"
                    else f"{method.title()} needs an expected loss ratio"
                )
            out.append(UltimateYear(y, age, reported, f, cl, expected, bf, chosen, n, cc.get(y), gb))
        return tuple(out)

    return step
