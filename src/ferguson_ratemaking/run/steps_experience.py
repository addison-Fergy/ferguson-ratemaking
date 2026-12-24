"""The experience steps: data checks, premium at current rates, losses, development, trend and ultimates."""

from __future__ import annotations

from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..data.aggregate import Cap, loss_summary, premium_by_period, trend_data, triangle
from ..data import summary as totals
from ..data.checks import Report, run_checks, standard_checks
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
from .choices import Decided, Pick, decide
from .results import Development, TrendChoice, UltimateYear
from .settings import RUN_TABLES, Sources

ULTIMATE_METHODS = ("chain ladder", "bornhuetter-ferguson", "benktander", "cape cod")
LOSS_BASES = {"incurred": ("incurred_loss", "incurred_alae"), "paid": ("paid_loss", "paid_alae")}


def _checks(g: Mapping[str, Any]) -> Report:
    tables = {k: g[k] for k in RUN_TABLES if k in g}
    base = run_checks(tables, (*standard_checks(g["settings.valuation"]), *g["extra checks"]))
    return replace(base, exceptions=tuple(g["loading exceptions"]) + base.exceptions)


def _gate(g: Mapping[str, Any]) -> tuple[str, ...]:
    """Nothing is calculated on data with open errors. Accepted ones are carried with their reasons."""
    accepted = g["settings.accepted"] or {}
    open_ = [e for e in g["data checks"].exceptions if e.severity == "error" and e.check not in accepted]
    if open_:
        raise ValueError(
            f"{len(open_)} data errors are open: "
            + "; ".join(f"{e.check} ({e.message})" for e in open_[:3])
            + ". Fix the data, or accept each one with a reason"
        )
    return tuple(f"{k}: {v}" for k, v in accepted.items())


def _for(frame: pd.DataFrame, coverage: str) -> pd.DataFrame:
    return frame[frame.coverage == coverage]


def _premium(c: str):
    def step(g: Mapping[str, Any]) -> pd.DataFrame:
        f = premium_by_period(_for(g["policy_transactions"], c), g["settings.valuation"])
        return (
            f.assign(year=f.period_start.dt.year)
            .drop(columns=["period_start", "coverage"])
            .set_index("year", drop=False)
        )

    return step


def _premium_totals(c: str):
    def step(g: Mapping[str, Any]) -> pd.DataFrame:
        return totals.premium_years(
            totals.one_coverage(g["premium_summary"], c, "premium summary"), g["settings.valuation"]
        )

    return step


def _loss_totals(c: str):
    def step(g: Mapping[str, Any]) -> pd.DataFrame:
        s = totals.losses(
            totals.one_coverage(g["loss_summary"], c, "loss summary"), g["settings.valuation"], g["settings.loss_cap"]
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
        r = _changes(g, c)
        began = t.term_effective_date if "term_effective_date" in t else t.effective_date
        factor = np.ones(len(t))
        renewal = r.renewal_date.fillna(r.effective_date) if "renewal_date" in r else r.effective_date
        is_new = (began == began.groupby(t.policy_id).transform("min")).to_numpy()
        for new_from, renew_from, change in zip(r.effective_date, renewal, r.change):
            before = np.where(is_new, began < new_from, began < renew_from)
            factor *= np.where(before, 1.0 + change, 1.0)
        level = (
            premium_by_period(t.assign(written_premium=t.written_premium * factor), g["settings.valuation"])
            .assign(year=lambda d: d.period_start.dt.year)
            .set_index("year")
            .earned_premium
        )
        earned = g[f"premium/{c}"].earned_premium
        by_policy = {int(y): float(level[y] / earned[y]) if earned[y] else 1.0 for y in earned.index}
        by_area = _parallelogram(term_mix(t), r, list(by_policy))
        choice = g[f"choice.on-level method/{c}"]
        return decide(
            Pick(choice) if isinstance(choice, str) else choice, {"by policy": by_policy, "parallelogram": by_area}
        )

    return step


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
        mix = g["settings.past_terms"] or {g["settings.term_months"]: 1.0}
        if abs(sum(mix.values()) - 1) > 1e-6 or min(mix.values()) < 0:
            raise ValueError("the shares of past policy lengths must add to 1")
        options = {
            "parallelogram": _parallelogram(
                pd.Series(dict(mix), dtype=float), _changes(g, c), [int(y) for y in prem.index]
            )
        }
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


def _parallelogram(share: pd.Series, r: pd.DataFrame, years: Iterable[int]) -> dict[int, float]:
    """Each policy length on its own, weighted by its premium."""
    from ..onlevel import RateChange, parallelogram_onlevel_factor

    changes = [RateChange(year_fraction(d.date()), float(x)) for d, x in zip(r.effective_date, r.change)]
    out = {}
    for y in years:
        # weights are at historical rates, so average the inverse factors
        out[y] = 1 / sum(
            w / (parallelogram_onlevel_factor(changes, float(y), float(y + 1), m / 12).factor if changes else 1.0)
            for m, w in share.items()
        )
    return out


def _trend(c: str):
    def step(g: Mapping[str, Any]) -> TrendChoice:
        return _fit_trend(
            trend_data(
                _for(g["policy_transactions"], c),
                g["claims"],
                g["claim_transactions"],
                g["settings.valuation"],
                coverage=c,
            ),
            g[f"choice.loss trend/{c}"],
        )

    return step


def _trend_totals(c: str, sources: Sources):
    """From quarterly totals when there are some, otherwise from the triangles' diagonals, a point a year."""

    def step(g: Mapping[str, Any]) -> TrendChoice:
        choice, valuation = g[f"choice.loss trend/{c}"], g["settings.valuation"]
        if sources.losses == "totals" and not sources.quarterly:
            try:
                q = totals.yearly_trend(g[f"losses/{c}"], g[f"premium/{c}"], valuation)
            except ValueError:
                if isinstance(choice, Pick) and choice.label != "none":
                    raise
                q = pd.DataFrame(
                    columns=["claims", "loss", "frequency", "severity", "pure_premium"]
                )  # an entered trend needs no series
            return _fit_trend(q, choice, per_year=1)
        premium = (
            premium_by_period(_for(g["policy_transactions"], c), valuation, period="Q")
            if sources.premium == "detail"
            else (totals.one_coverage(g["premium_summary"], c, "premium summary"))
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
        return _fit_trend(totals.quarterly_trend(quarters, premium, valuation), choice)

    return step


def _fit_trend(q: pd.DataFrame, choice: Any, per_year: int = 4) -> TrendChoice:
    empty = np.flatnonzero(~((q.claims > 0) & (q.loss > 0)).to_numpy())
    usable = q.iloc[
        empty[-1] + 1 if len(empty) else 0 :
    ]  # points must be evenly spaced, so start after the last empty window
    f, s, p, fit = {}, {}, {}, {}
    sizes = (
        [(f"{n} points", n) for n in (6, 8, 12, 16, 20)]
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
    options = {"none": 0.0}
    for k in f:
        options[f"frequency and severity, {k}"] = (1 + f[k]) * (1 + s[k]) - 1
        options[f"pure premium, {k}"] = p[k]
    d = decide(choice, options)
    return TrendChoice(float(d.value), d.label, f, s, p, fit, q)


def _ultimates(c: str):
    def step(g: Mapping[str, Any]) -> tuple[UltimateYear, ...]:
        dev: Development = g[f"development/{c}"]
        method, elr = g[f"choice.ultimate method/{c}"], g[f"choice.expected loss ratio/{c}"]
        if method not in ULTIMATE_METHODS:
            raise ValueError(f"unknown ultimate method '{method}'")
        prem, level, trend = g[f"premium/{c}"], g[f"on-level/{c}"].value, g[f"trend/{c}"].annual
        counts = triangle(g[f"losses/{c}"], "reported", years=dev.triangle.origins)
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
