"""The steps of a rate filing, connected.

Data checks, premium at current rates, development, trend, expenses, the
indication by coverage, credibility, the filed change, the proposed rating plan
and the effect on customers. Coverages, periods and dates are settings; every
judgment is a named choice. No line of business or state is built in: a state
formula or another method plugs in as a replacement step.

    run = FilingRun(settings, tables, choices=[...])
    run["indication/BI"].indicated_change
    other = run.choose("loss trend/BI", 0.05, "actuary", "recent quarters")
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from functools import cached_property
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..capping import dislocation
from ..credibility import classical_full_credibility_claims, credibility_weighted, square_root_credibility
from ..data.aggregate import Cap, loss_summary, premium_by_period, trend_data, triangle
from ..data import summary as totals
from ..data.checks import Check, Report, run_checks, standard_checks
from ..data.schema import DataException, Loaded
from ..development import (
    Triangle, age_to_ultimate, average_excluding_high_low, bornhuetter_ferguson_ultimate, geometric_average, simple_average,
    volume_weighted_average,
)
from ..indication import ExperienceYear, LossRatioIndication, loss_ratio_indicated_change, loss_ratio_indication
from ..plan.balance import rebalance
from ..plan.book import Book
from ..plan.model import Plan
from ..reserving import benktander_ultimate, cape_cod, fit_tail
from ..timeutil import year_fraction
from ..trend import average_accident_date_future, average_written_date_future, exponential_fit, trend_factor
from ..modeling.model import RatingModel
from . import approvals as sign_off
from .choices import Choice, Decided, Pick, Selected, decide
from .factors import EXPERIENCE, FactorSelection, FactorStudy, factor_evidence, select_factors
from .methods import California, ModeledCat, Permitted, PurePremium, Reinsurance, TargetReturn, TrendTest, california, check_inputs, pure_premium, trend_tests
from .graph import Cache, Event, Graph, Step, content_hash, engine_version, evaluate

RUN_TABLES = ("policy_transactions", "claims", "claim_transactions", "rate_changes", "expenses", "premium_summary", "loss_summary", "quarterly_losses")
ULTIMATE_METHODS = ("chain ladder", "bornhuetter-ferguson", "benktander", "cape cod")
LOSS_BASES = {"incurred": ("incurred_loss", "incurred_alae"), "paid": ("paid_loss", "paid_alae")}


@dataclass(frozen=True)
class ExpenseRule:
    """How one expense category enters the rates."""

    basis: str = "written"  # premium it relates to: written | earned
    fixed: float = 0.0  # share that does not vary with premium
    include: bool = True  # False for costs a filing may not count


@dataclass(frozen=True)
class Settings:
    coverages: tuple[str, ...]
    valuation: date
    effective: date  # when the new rates start
    years: int = 5  # accident years in the indication
    term_months: int = 12  # policy length going forward
    in_effect_months: int = 12  # how long the new rates are expected to last
    loss_cap: float | None = None  # per claim (or occurrence); the excess is spread over all years
    ulae_category: str | None = "ulae"
    expense_rules: Mapping[str, ExpenseRule] | None = None  # by category; None treats all as variable with written premium
    past_terms: Mapping[int, float] | None = None  # policy length in months -> share of premium, for yearly premium totals; None is term_months
    accepted: Mapping[str, str] | None = None  # data check -> why its errors may stand
    method: str = "loss ratio"  # loss ratio | pure premium | california
    california: Mapping[str, California] | None = None  # the Department's figures, by coverage
    modeled_cat: Mapping[str, ModeledCat] | None = None  # by coverage
    reinsurance: Mapping[str, Reinsurance] | None = None
    target_return: TargetReturn | None = None  # makes "target return" a choice for the profit provision
    plan_changes: bool = True  # build the proposed plan when a rating plan and book are given


@dataclass(frozen=True)
class Development:
    basis: str
    triangle: Triangle
    averages: Mapping[str, tuple[float, ...]]
    selected: tuple[float, ...]
    label: str
    tail: float
    to_ultimate: tuple[float, ...]


@dataclass(frozen=True)
class UltimateYear:
    year: int
    age: int
    reported: float
    factor: float
    chain_ladder: float
    expected: float | None
    bornhuetter_ferguson: float | None
    selected: float
    claims: float
    cape_cod: float | None = None
    benktander: float | None = None


@dataclass(frozen=True)
class TrendChoice:
    annual: float
    label: str
    frequency: Mapping[str, float]  # annual change by number of points fitted
    severity: Mapping[str, float]
    pure_premium: Mapping[str, float]
    r_squared: Mapping[str, tuple[float, float]]
    data: pd.DataFrame


@dataclass(frozen=True)
class Expenses:
    fixed: float
    variable: float
    by_category: Mapping[str, tuple[float, float, float]]  # ratio, fixed, variable
    ulae: float  # to loss and ALAE
    fixed_per_exposure: Mapping[int, float] | None = None  # by calendar year, where exposures are known


@dataclass(frozen=True)
class CoverageIndication:
    exhibit: LossRatioIndication  # losses below the cap, no catastrophes
    excess_load: float  # factor on losses below the cap
    cat_ratio: float  # catastrophe loss and LAE to premium at current rates
    loss_ratio: float  # with excess and catastrophe loads
    indicated_change: float
    claims: float
    credibility: float
    complement: float
    credibility_weighted_change: float
    modeled_ratio: float = 0.0  # catastrophe model and reinsurance cost, to premium at current rates
    reinsurance_ratio: float = 0.0
    method: str = "loss ratio"
    pure_premium: PurePremium | None = None
    permitted: Permitted | None = None


@dataclass(frozen=True)
class Impact:
    change_by_coverage: Mapping[str, float]
    overall_change: float
    bands: Any  # capping.Dislocation
    policies: int
    not_priced: int
    current: np.ndarray
    proposed: np.ndarray


@dataclass(frozen=True)
class Sources:
    """Which tables the run reads. Detailed records are used where they are given, totals where they are not."""

    premium: str  # detail | totals
    losses: str
    quarterly: bool = True  # is there a quarterly loss series to fit trends to

    @classmethod
    def of(cls, tables: Mapping[str, Any]) -> "Sources":
        gone = []
        premium = "detail" if "policy_transactions" in tables else "totals" if "premium_summary" in tables else ""
        losses = "detail" if {"claims", "claim_transactions"} <= set(tables) else "totals" if "loss_summary" in tables else ""
        if not premium:
            gone.append("policy_transactions or premium_summary")
        if not losses:
            gone.append("claims and claim_transactions, or loss_summary")
        gone += [t for t in ("rate_changes", "expenses") if t not in tables]
        if gone:
            raise ValueError(f"the run needs {'; '.join(gone)}")
        return cls(premium, losses, losses == "detail" or "quarterly_losses" in tables)

    @property
    def tables(self) -> tuple[str, ...]:
        return (*(("policy_transactions",) if self.premium == "detail" else ("premium_summary",)),
                *(("claims", "claim_transactions") if self.losses == "detail" else ("loss_summary",)),
                *(("quarterly_losses",) if self.losses == "totals" and self.quarterly else ()))


DETAIL = Sources("detail", "detail")


def standard_choices(s: Settings, *, profit: float = 0.05, sources: Sources = DETAIL) -> tuple[Choice, ...]:
    """A starting point for every judgment, marked as not reviewed."""
    trend = "frequency and severity, 12 points" if sources.quarterly else "frequency and severity, all years"
    if s.target_return is not None and s.method != "california":
        profit = Pick("target return")  # type: ignore[assignment]
    level = "by policy" if sources.premium == "detail" else "parallelogram"
    out = [Choice("profit provision", profit), Choice("full credibility claims", round(classical_full_credibility_claims(0.90, 0.05)))]
    for c in s.coverages:
        out += [Choice(f"development/{c}", Pick("volume weighted, all years")), Choice(f"tail/{c}", 1.0),
                Choice(f"loss basis/{c}", "incurred"), Choice(f"ultimate method/{c}", "chain ladder"), Choice(f"expected loss ratio/{c}", None),
                Choice(f"loss trend/{c}", Pick(trend)), Choice(f"premium trend/{c}", 0.0),
                Choice(f"on-level method/{c}", level), Choice(f"excess load/{c}", Pick("all years")),
                Choice(f"catastrophe ratio/{c}", Pick("none" if c in (s.modeled_cat or {}) else "all years")),  # a model already covers what history would
                Choice(f"complement/{c}", Pick("net trend since the prior rates" if s.method == "california" else "no change")),
                Choice(f"filed change/{c}", Pick("credibility weighted"))]
        if s.method == "pure premium":
            out += [Choice(f"fixed expense/{c}", Pick("latest year")), Choice(f"fixed expense trend/{c}", 0.0), Choice(f"outside pure premium/{c}", None)]
    return tuple(out)


# ---- the steps -------------------------------------------------------------------

def _checks(g: Mapping[str, Any]) -> Report:
    tables = {k: g[k] for k in RUN_TABLES if k in g}
    base = run_checks(tables, (*standard_checks(g["settings.valuation"]), *g["extra checks"]))
    return replace(base, exceptions=tuple(g["loading exceptions"]) + base.exceptions)


def _gate(g: Mapping[str, Any]) -> tuple[str, ...]:
    """Nothing is calculated on data with open errors. Accepted ones are carried with their reasons."""
    accepted = g["settings.accepted"] or {}
    open_ = [e for e in g["data checks"].exceptions if e.severity == "error" and e.check not in accepted]
    if open_:
        raise ValueError(f"{len(open_)} data errors are open: " + "; ".join(f"{e.check} ({e.message})" for e in open_[:3])
                         + ". Fix the data, or accept each one with a reason")
    return tuple(f"{k}: {v}" for k, v in accepted.items())


def _for(frame: pd.DataFrame, coverage: str) -> pd.DataFrame:
    return frame[frame.coverage == coverage]


def _premium(c: str):
    def step(g: Mapping[str, Any]) -> pd.DataFrame:
        f = premium_by_period(_for(g["policy_transactions"], c), g["settings.valuation"])
        return f.assign(year=f.period_start.dt.year).drop(columns=["period_start", "coverage"]).set_index("year", drop=False)
    return step


def _premium_totals(c: str):
    def step(g: Mapping[str, Any]) -> pd.DataFrame:
        return totals.premium_years(totals.one_coverage(g["premium_summary"], c, "premium summary"), g["settings.valuation"])
    return step


def _loss_totals(c: str):
    def step(g: Mapping[str, Any]) -> pd.DataFrame:
        s = totals.losses(totals.one_coverage(g["loss_summary"], c, "loss summary"), g["settings.valuation"], g["settings.loss_cap"])
        if "reported" not in s or s.reported.isna().any():
            raise ValueError("the loss summary needs reported claim counts; credibility rests on them")
        return s
    return step


def _losses(c: str):
    def step(g: Mapping[str, Any]) -> pd.DataFrame:
        cl = _for(g["claims"], c)
        cap = g["settings.loss_cap"]
        return loss_summary(cl, g["claim_transactions"][g["claim_transactions"].claim_id.isin(cl.claim_id)], g["settings.valuation"],
                            cap=None if cap is None else Cap(cap))
    return step


def development_averages(tri: Triangle) -> dict[str, tuple[float, ...]]:
    """The usual averages. A short column uses the years it has."""
    n = len(tri.ages) - 1
    out = {}
    for label, f, last in (("volume weighted, all years", volume_weighted_average, None), ("volume weighted, last 3", volume_weighted_average, 3),
                           ("volume weighted, last 5", volume_weighted_average, 5), ("simple, all years", simple_average, None),
                           ("simple, last 3", simple_average, 3), ("geometric, all years", geometric_average, None),
                           ("simple, excluding high and low", average_excluding_high_low, None)):
        row = []
        for j in range(n):
            pairs = [a for _, a, _ in tri.column(j)]
            if not pairs or (f is volume_weighted_average and sum(pairs[-(last or len(pairs)):]) == 0) or (f is not volume_weighted_average and 0 in pairs):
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
        tri = triangle(g[f"losses/{c}"], LOSS_BASES[basis])
        averages = development_averages(tri)
        d = decide(g[f"choice.development/{c}"], averages)
        if len(d.value) != len(tri.ages) - 1:
            raise ValueError(f"{len(d.value)} development factors for {len(tri.ages) - 1} ages")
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
        level = premium_by_period(t.assign(written_premium=t.written_premium * factor), g["settings.valuation"]).assign(
            year=lambda d: d.period_start.dt.year).set_index("year").earned_premium
        earned = g[f"premium/{c}"].earned_premium
        by_policy = {int(y): float(level[y] / earned[y]) if earned[y] else 1.0 for y in earned.index}
        by_area = _parallelogram(term_mix(t), r, list(by_policy))
        choice = g[f"choice.on-level method/{c}"]
        return decide(Pick(choice) if isinstance(choice, str) else choice, {"by policy": by_policy, "parallelogram": by_area})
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
        options = {"parallelogram": _parallelogram(pd.Series(dict(mix), dtype=float), _changes(g, c), [int(y) for y in prem.index])}
        if "on_level_premium" in prem:
            options["carrier's own"] = {int(y): float(a / b) if b else 1.0 for y, a, b in zip(prem.index, prem.on_level_premium, prem.earned_premium)}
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
        out[y] = 1 / sum(w / (parallelogram_onlevel_factor(changes, float(y), float(y + 1), m / 12).factor if changes else 1.0) for m, w in share.items())
    return out


def _trend(c: str):
    def step(g: Mapping[str, Any]) -> TrendChoice:
        return _fit_trend(trend_data(_for(g["policy_transactions"], c), g["claims"], g["claim_transactions"], g["settings.valuation"], coverage=c),
                          g[f"choice.loss trend/{c}"])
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
                q = pd.DataFrame(columns=["claims", "loss", "frequency", "severity", "pure_premium"])  # an entered trend needs no series
            return _fit_trend(q, choice, per_year=1)
        premium = premium_by_period(_for(g["policy_transactions"], c), valuation, period="Q") if sources.premium == "detail" else (
            totals.one_coverage(g["premium_summary"], c, "premium summary"))
        if sources.losses == "totals":
            quarters = totals.one_coverage(g["quarterly_losses"], c, "quarterly losses")
        else:
            quarters = totals.quarterly_losses(g["claims"][g["claims"].coverage == c], g["claim_transactions"], valuation, sorted(premium.period_start.unique()))
        return _fit_trend(totals.quarterly_trend(quarters, premium, valuation), choice)
    return step


def _fit_trend(q: pd.DataFrame, choice: Any, per_year: int = 4) -> TrendChoice:
    empty = np.flatnonzero(~((q.claims > 0) & (q.loss > 0)).to_numpy())
    usable = q.iloc[empty[-1] + 1 if len(empty) else 0:]  # points must be evenly spaced, so start after the last empty window
    f, s, p, fit = {}, {}, {}, {}
    sizes = [(f"{n} points", n) for n in (6, 8, 12, 16, 20)] if per_year == 4 else [
        *((f"last {n} years", n) for n in (3, 5) if n < len(usable)), ("all years", len(usable))]
    for label, n in sizes:
        if len(usable) >= max(n, 3):
            a, b = (exponential_fit(usable[k].tolist(), per_year, n) for k in ("frequency", "severity"))
            f[label], s[label], p[label] = a.annual_change, b.annual_change, exponential_fit(usable.pure_premium.tolist(), per_year, n).annual_change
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
        counts = triangle(g[f"losses/{c}"], "reported")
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
        cc = {r.origin: r.ultimate for r in cape_cod(
            {r[0]: on[r[0]] for r in used}, {r[0]: r[2] for r in used}, {r[0]: r[3] for r in used},
            to_common_level={r[0]: trend_factor(trend, last - r[0]) for r in used}, minimum_cdf=None).rows} if used else {}
        out = []
        for y, age, reported, f, cl, n in rows:
            expected = None if elr is None else float(elr) * on[y] / trend_factor(trend, last - y)
            bf = None if expected is None else bornhuetter_ferguson_ultimate(reported, expected, f)
            gb = None if expected is None else benktander_ultimate(reported, expected, f)
            chosen = dict(zip(ULTIMATE_METHODS, (cl, bf, gb, cc.get(y))))[method]
            if chosen is None:
                raise ValueError("Cape Cod needs premium in every year" if method == "cape cod"
                                 else f"{method.title()} needs an expected loss ratio")
            out.append(UltimateYear(y, age, reported, f, cl, expected, bf, chosen, n, cc.get(y), gb))
        return tuple(out)
    return step


def _total_premium(g: Mapping[str, Any], sources: Sources) -> pd.DataFrame:
    """Every coverage together, by calendar year."""
    if sources.premium == "totals":
        return totals.premium_years(g["premium_summary"], g["settings.valuation"])
    return premium_by_period(g["policy_transactions"], g["settings.valuation"], by=()).assign(year=lambda d: d.period_start.dt.year).set_index("year")


def _paid(g: Mapping[str, Any], sources: Sources, c: str | None, years: Sequence[int]) -> float:
    """Loss and ALAE paid in the calendar years, by coverage or in all."""
    if sources.losses == "totals":
        s = g["loss_summary"]
        grew = totals.calendar_paid(totals.losses(s if c is None else totals.one_coverage(s, c, "loss summary"), g["settings.valuation"], g["settings.loss_cap"]), g["settings.valuation"])
        gone = [str(y) for y in years if y not in grew.index]
        if gone:
            raise ValueError(f"payments in {', '.join(gone)} cannot be read from the triangles, and ULAE is measured against them")
        return float(grew[list(years)].sum())
    t = g["claim_transactions"]
    if c is not None:
        cl = g["claims"]
        t = t[t.claim_id.isin(cl.claim_id[cl.coverage == c])]
    return float((t.paid_loss + t.paid_alae)[t.transaction_date.dt.year.isin(years)].sum())


def _expenses(c: str, sources: Sources = DETAIL):
    def step(g: Mapping[str, Any]) -> Expenses:
        e, rules = g["expenses"], g["settings.expense_rules"]
        prem = g[f"premium/{c}"]
        by_cov = "coverage" in e and e.coverage.notna().any()
        e = _for(e, c) if by_cov else e
        years = sorted(set(e.calendar_year.astype(int)) & set(prem.index))[-3:]
        if not years:
            raise ValueError("no expense year matches a premium year")
        base = prem if by_cov else _total_premium(g, sources)
        denominators = {k: base[f"{k}_premium"] for k in ("written", "earned") if f"{k}_premium" in base}
        table = e[e.calendar_year.isin(years)].groupby("category").amount.sum()
        ulae_name = g["settings.ulae_category"]
        parts, fixed, variable = {}, 0.0, 0.0
        each = {y: 0.0 for y in years}  # fixed dollars this coverage carries, by year
        for cat, amount in table.items():
            if cat == ulae_name:
                continue
            rule = (rules or {}).get(cat) if rules is not None else ExpenseRule()
            if rule is None:
                raise ValueError(f"there is no rule for the expense category '{cat}'")
            if rule.basis not in denominators:
                raise ValueError(f"'{cat}' is measured against {rule.basis} premium, which the premium summary does not have")
            if not rule.include:
                parts[cat] = (float(amount / denominators[rule.basis].loc[years].sum()), 0.0, 0.0)
                continue
            ratio = float(amount / denominators[rule.basis].loc[years].sum())
            parts[cat] = (ratio, ratio * rule.fixed, ratio * (1 - rule.fixed))
            spent = e[e.category == cat].groupby("calendar_year").amount.sum()
            for y in years:
                share = 1.0 if by_cov else float(prem[f"{rule.basis}_premium"][y] / denominators[rule.basis][y])
                each[y] += float(spent.get(y, 0.0)) * rule.fixed * share
            fixed, variable = fixed + ratio * rule.fixed, variable + ratio * (1 - rule.fixed)
        ulae = 0.0
        if ulae_name is not None and ulae_name in table:
            paid = _paid(g, sources, c if by_cov else None, years)
            ulae = float(table[ulae_name]) / paid if paid > 0 else 0.0
        known = "earned_exposure" in prem and all(prem.earned_exposure[y] > 0 for y in years)
        return Expenses(fixed, variable, parts, ulae, {int(y): each[y] / float(prem.earned_exposure[y]) for y in years} if known else None)
    return step


def _loads(c: str):
    def step(g: Mapping[str, Any]) -> dict[str, Decided]:
        s = g[f"losses/{c}"]
        now = s[s.evaluation_date == s.evaluation_date.max()].assign(year=lambda d: d.origin_start.dt.year)
        plain, cat = now[~now["cat"]].set_index("year"), now[now["cat"]].groupby("year")[["incurred_loss", "incurred_alae"]].sum().sum(axis=1)
        excess = plain.incurred_excess if "incurred_excess" in plain else plain.incurred_loss * 0.0
        below = plain.incurred_loss + plain.incurred_alae
        prem, level = g[f"premium/{c}"].earned_premium, g[f"on-level/{c}"].value
        on = pd.Series({y: float(p) * level.get(y, 1.0) for y, p in prem.items()})
        n = g["settings.years"]

        def options(top: pd.Series, bottom: pd.Series) -> dict[str, float]:
            out = {"none": 0.0}
            for label, last in (("all years", None), (f"last {n} years", n)):
                b = bottom if last is None else bottom.iloc[-last:]
                out[label] = float(top.reindex(b.index).fillna(0).sum() / b.sum()) if b.sum() > 0 else 0.0
            return out
        return {"excess": decide(g[f"choice.excess load/{c}"], options(excess, below)),
                "catastrophe": decide(g[f"choice.catastrophe ratio/{c}"], options(cat, on))}
    return step


def _profit(g: Mapping[str, Any]) -> Decided:
    target = g["settings.target_return"]
    return decide(g["choice.profit provision"], {} if target is None else {"target return": target.provision})


def _outside_loads(c: str):
    """Modeled catastrophe loss and the net cost of reinsurance, per exposure."""
    def step(g: Mapping[str, Any]) -> dict[str, float]:
        cat, ri = (g["settings.modeled_cat"] or {}).get(c), (g["settings.reinsurance"] or {}).get(c)
        return {"modeled": 0.0 if cat is None else cat.per_exposure, "reinsurance": 0.0 if ri is None else ri.per_exposure}
    return step


def _indication(c: str, method: str = "loss ratio"):
    def step(g: Mapping[str, Any]) -> CoverageIndication:
        term, life = g["settings.term_months"] / 12, g["settings.in_effect_months"] / 12
        start = year_fraction(g["settings.effective"])
        to_loss, to_prem = average_accident_date_future(start, term, life), average_written_date_future(start, life)
        trend, ptrend = g[f"trend/{c}"].annual, float(g[f"choice.premium trend/{c}"])
        prem, level, exp = g[f"premium/{c}"], g[f"on-level/{c}"].value, g[f"expenses/{c}"]
        ult = {u.year: u for u in g[f"ultimates/{c}"]}
        years = [y for y in sorted(ult) if y in prem.index and prem.earned_premium[y] > 0][-g["settings.years"]:]
        if not years:
            raise ValueError("no year has both premium and losses")
        ulae = 0.0 if method == "california" else exp.ulae  # that formula's expense standard already covers it
        rows = []
        for y in years:
            u = ult[y]
            # shown as a factor on reported losses, whichever method set the ultimate
            shown = u.selected / u.reported if u.reported else 1.0
            rows.append(ExperienceYear(y, float(prem.earned_premium[y]), level.get(y, 1.0),
                                       trend_factor(ptrend, max(to_prem - (y + 0.5 - term / 2), 0.0)), u.reported if u.reported else u.selected,
                                       shown, trend_factor(trend, max(to_loss - (y + 0.5), 0.0)), 1.0 + ulae))
        loads = g[f"loads/{c}"]
        profit = float(g["profit provision"].value)
        base = loss_ratio_indication(rows, exp.fixed, exp.variable, profit)
        excess, cat = float(loads["excess"].value), float(loads["catastrophe"].value) * (1.0 + ulae)
        outside = g[f"outside loads/{c}"]
        now = 0.0  # average projected premium at current rates
        if any(outside.values()) or method == "pure premium":
            if "earned_exposure" not in prem or not prem.earned_exposure[years].sum() > 0:
                raise ValueError("this needs earned exposures beside earned premium")
            now = sum(r.projected_premium for r in rows) / float(prem.earned_exposure[years].sum())
        modeled, reinsured = (outside[k] / now if outside[k] else 0.0 for k in ("modeled", "reinsurance"))
        ratio = base.selected_loss_ratio * (1.0 + excess) + cat + modeled + reinsured
        change = loss_ratio_indicated_change(ratio, exp.fixed, exp.variable, profit)
        n = sum(ult[y].claims for y in years)
        z = square_root_credibility(n, float(g["choice.full credibility claims"]))
        permissible = 1 - exp.variable - profit
        options = {"no change": 0.0, "net trend over the rate period": (1 + trend) ** life / (1 + ptrend) ** life - 1}
        by_exposure = band = None
        if method == "pure premium":
            if exp.fixed_per_exposure is None:
                raise ValueError("the pure premium method needs earned exposures in the expense years")
            grow = float(g[f"choice.fixed expense trend/{c}"])
            spent = {y: v * trend_factor(grow, max(to_prem - (y + 0.5), 0.0)) for y, v in exp.fixed_per_exposure.items()}
            f = decide(g[f"choice.fixed expense/{c}"], {"latest year": spent[max(spent)], "average of the years": sum(spent.values()) / len(spent)})
            other = g[f"choice.outside pure premium/{c}"]
            by_exposure = pure_premium(sum(r.projected_loss_and_lae for r in rows), sum(r.projected_premium for r in rows), {y: float(prem.earned_exposure[y]) for y in years},
                                       excess=excess, catastrophe=cat * now, modeled=outside["modeled"], reinsurance=outside["reinsurance"], fixed_expense=float(f.value),
                                       variable_expense=exp.variable, profit=profit, outside=None if other is None else float(other))
            change = by_exposure.change
            if by_exposure.outside_change is not None:
                options["outside pure premium"] = by_exposure.outside_change
        elif method == "california":
            band = california(ratio, z, trend, ptrend, g["settings.effective"], g["settings.california"][c])
            change, permissible = band.maximum_own, band.band.max_denom / (1 - band.band.fixed_investment_income)
            options = {"net trend since the prior rates": band.complement}  # the regulation leaves no other
        complement = decide(g[f"choice.complement/{c}"], options)
        if band is not None and complement.label not in options:
            raise ValueError("California sets the complement of credibility; it cannot be entered")
        return CoverageIndication(replace(base, variable_permissible_loss_ratio=permissible), excess, cat, ratio, change, n, z,
                                  float(complement.value), credibility_weighted(z, change, float(complement.value)), modeled, reinsured, method, by_exposure, band)
    return step


def _filed(c: str):
    def step(g: Mapping[str, Any]) -> Decided:
        i: CoverageIndication = g[f"indication/{c}"]
        options = {"credibility weighted": i.credibility_weighted_change, "indicated": i.indicated_change, "none": 0.0}
        if i.permitted is not None:
            options |= {"highest permitted": i.permitted.maximum, "lowest permitted": i.permitted.minimum}
        return decide(g[f"choice.filed change/{c}"], options)
    return step


def _overall(coverages: Sequence[str]):
    def step(g: Mapping[str, Any]) -> dict[str, float]:
        """Changes weighted by the latest year's premium at current rates."""
        w = {c: g[f"premium/{c}"].earned_premium.iloc[-1] * list(g[f"on-level/{c}"].value.values())[-1] for c in coverages}
        total = sum(w.values())
        return {"indicated": sum(w[c] * g[f"indication/{c}"].indicated_change for c in coverages) / total,
                "credibility weighted": sum(w[c] * g[f"indication/{c}"].credibility_weighted_change for c in coverages) / total,
                "filed": sum(w[c] * g[f"filed/{c}"].value for c in coverages) / total}
    return step


def _factor_evidence(study: FactorStudy):
    def step(g: Mapping[str, Any]) -> Any:
        return factor_evidence(study, g["new plan"].table(study.table), {m: g[f"model/{m}"] for m in study.models},
                               None if study.model else g[EXPERIENCE], float(g["choice.full credibility claims"]))
    return step


def _factors(name: str):
    def step(g: Mapping[str, Any]) -> FactorSelection:
        return select_factors(g["new plan"].table(name), g[f"factor evidence/{name}"], g[f"choice.factors/{name}"])
    return step


def factor_steps(studies: Sequence[FactorStudy]) -> list[Step]:
    out = []
    for s in studies:
        needs = tuple(f"model/{m}" for m in dict.fromkeys(s.models)) or (EXPERIENCE,)
        out += [Step(f"factor evidence/{s.table}", _factor_evidence(s), ("new plan", f"study/{s.table}", *needs, "choice.full credibility claims"), f"Indicated factors, {s.table}"),
                Step(f"factors/{s.table}", _factors(s.table), ("new plan", f"factor evidence/{s.table}", f"choice.factors/{s.table}"), f"Selected factors, {s.table}")]
    return out


def _proposed(coverages: Sequence[str], studied: Sequence[str] = ()):
    def step(g: Mapping[str, Any]) -> tuple[Plan, Impact]:
        current: Plan = g["current plan"]
        new = g["new plan"]
        for t in (*g["new factors"], *(g[f"factors/{n}"].table for n in studied)):
            new = new.with_table(t)
        out = rebalance(current, new, g["book"], {c: g[f"filed rate/{c}"] for c in coverages if c in current.coverages})
        a, b = out.current_book.premium[out.counted], out.solve.rated.premium[out.counted]
        paying = a > 0
        return out.solve.plan, Impact(out.change, out.overall_change, dislocation(a[paying].tolist(), b[paying].tolist()),
                                      int(out.counted.sum()), len(out.excluded), a, b)
    return step


def filing_steps(s: Settings, has_plan: bool, sources: Sources = DETAIL, studies: Sequence[FactorStudy] = ()) -> list[Step]:
    data = sources.tables
    detail = sources == DETAIL
    steps = [
        Step("data checks", _checks, (*data, "rate_changes", "expenses", "extra checks", "loading exceptions", "settings.valuation"), "Data checks"),
        Step("data accepted", _gate, ("data checks", "settings.accepted"), "Data checks"),
        Step("profit provision", _profit, ("settings.target_return", "choice.profit provision"), "Profit provision"),
    ]
    for c in s.coverages:
        k = lambda *names: tuple(f"choice.{n}/{c}" for n in names)
        steps += [
            Step(f"premium/{c}", _premium(c), ("data accepted", "policy_transactions", "settings.valuation"), f"Premium, {c}") if sources.premium == "detail"
            else Step(f"premium/{c}", _premium_totals(c), ("data accepted", "premium_summary", "settings.valuation"), f"Premium, {c}"),
            Step(f"losses/{c}", _losses(c), ("data accepted", "claims", "claim_transactions", "settings.valuation", "settings.loss_cap"), f"Losses, {c}") if sources.losses == "detail"
            else Step(f"losses/{c}", _loss_totals(c), ("data accepted", "loss_summary", "settings.valuation", "settings.loss_cap"), f"Losses, {c}"),
            Step(f"development/{c}", _development(c), (f"losses/{c}", *k("development", "tail", "loss basis")), f"Loss development, {c}"),
            Step(f"on-level/{c}", _on_level(c), ("policy_transactions", "rate_changes", "settings.valuation", "settings.effective", f"premium/{c}", *k("on-level method")), f"Premium at current rates, {c}") if sources.premium == "detail"
            else Step(f"on-level/{c}", _on_level_totals(c), ("rate_changes", "settings.effective", "settings.past_terms", "settings.term_months", f"premium/{c}", *k("on-level method")), f"Premium at current rates, {c}"),
            Step(f"trend/{c}", _trend(c), ("data accepted", *data, "settings.valuation", *k("loss trend")), f"Loss trend, {c}") if detail
            else Step(f"trend/{c}", _trend_totals(c, sources), ("data accepted", *data, f"losses/{c}", f"premium/{c}", "settings.valuation", *k("loss trend")), f"Loss trend, {c}"),
            Step(f"ultimates/{c}", _ultimates(c), (f"losses/{c}", f"development/{c}", f"premium/{c}", f"on-level/{c}", f"trend/{c}", *k("ultimate method", "expected loss ratio")), f"Ultimate losses, {c}"),
            Step(f"expenses/{c}", _expenses(c, sources), ("expenses", *data, f"premium/{c}", "settings.expense_rules", "settings.ulae_category", "settings.valuation", *(() if sources.losses == "detail" else ("settings.loss_cap",))), f"Expenses, {c}"),
            Step(f"loads/{c}", _loads(c), (f"losses/{c}", f"premium/{c}", f"on-level/{c}", "settings.years", *k("excess load", "catastrophe ratio")), f"Large loss and catastrophe loads, {c}"),
            Step(f"outside loads/{c}", _outside_loads(c), ("settings.modeled_cat", "settings.reinsurance"), f"Modeled catastrophe and reinsurance, {c}"),
            Step(f"indication/{c}", _indication(c, s.method), (
                f"premium/{c}", f"on-level/{c}", f"trend/{c}", f"ultimates/{c}", f"expenses/{c}", f"loads/{c}", "settings.years", "settings.term_months",
                "settings.in_effect_months", "settings.effective", "profit provision", f"outside loads/{c}", "choice.full credibility claims", *k("premium trend", "complement"),
                *(k("fixed expense", "fixed expense trend", "outside pure premium") if s.method == "pure premium" else ("settings.california",) if s.method == "california" else ())), f"Indication, {c}"),
            Step(f"filed/{c}", _filed(c), (f"indication/{c}", *k("filed change")), f"Filed change, {c}"),
            # the number alone, so an indication that moves under a hand-entered change does not rebuild the plan
            Step(f"filed rate/{c}", lambda g, c=c: float(g[f"filed/{c}"].value), (f"filed/{c}",), f"Filed change, {c}"),
        ]
    each = tuple(f"{n}/{c}" for c in s.coverages for n in ("premium", "on-level", "indication", "filed"))
    steps.append(Step("overall change", _overall(s.coverages), each, "Overall change"))
    steps += factor_steps(studies)
    if has_plan:
        studied = [x.table for x in studies]
        steps.append(Step("proposed plan", _proposed(s.coverages, studied), ("current plan", "new plan", "new factors", *(f"factors/{t}" for t in studied), "book", *(f"filed rate/{c}" for c in s.coverages)), "Proposed rating plan"))
    return steps


# ---- a run -----------------------------------------------------------------------

@dataclass(frozen=True)
class LogEntry:
    when: str
    what: str


class FilingRun:
    """One set of data, settings and choices, and every number that follows from them.

    A run never changes. ``choose``, ``with_settings`` and ``with_tables`` give a
    new run that shares finished work with this one.
    """

    def __init__(
        self,
        settings: Settings,
        tables: Mapping[str, pd.DataFrame | Loaded],
        choices: Iterable[Choice] = (),
        *,
        current_plan: Plan | None = None,
        book: Book | None = None,
        new_plan: Plan | None = None,
        new_factors: Sequence[Any] = (),
        studies: Sequence[FactorStudy] = (),
        models: Mapping[str, RatingModel] | None = None,
        approvals: Sequence[sign_off.Approval] = (),
        extra_checks: Sequence[Check] = (),
        replace_steps: Sequence[Step] = (),
        cache: Cache | None = None,
        log: Sequence[LogEntry] = (),
        clock: Any = None,
    ) -> None:
        self.settings, self.cache = settings, cache if cache is not None else Cache()
        self._clock = clock or (lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.log = tuple(log) or (LogEntry(self._clock(), "run created"),)
        self.sources = Sources.of(tables)
        check_inputs(settings.method, settings.coverages, settings.california, settings.modeled_cat, settings.reinsurance)
        self.tables = dict(tables)
        self.approvals = tuple(approvals)
        self.studies, self.models = tuple(studies), dict(models or {})
        self.current_plan, self.new_plan = current_plan, new_plan
        _check_studies(self.studies, self.models, self.starting_plan if current_plan is not None else None, new_factors)
        chosen = {c.name: c for c in (*standard_choices(settings, sources=self.sources), *(Choice(f"factors/{s.table}", s.default) for s in self.studies))}
        for c in choices:
            if c.name not in chosen:
                raise KeyError(f"there is no choice named '{c.name}'")
            chosen[c.name] = c
        self.choices: dict[str, Choice] = chosen
        self.book, self.new_factors = book, tuple(new_factors)
        self.extra_checks, self.replace_steps = tuple(extra_checks), tuple(replace_steps)
        if new_plan is not None:
            odd = set(new_plan.coverages) ^ set(current_plan.coverages if current_plan is not None else ())
            if odd:
                raise ValueError(f"the new and current plans must price the same coverages to measure a change; {', '.join(sorted(odd))} is in only one")
        has_plan = settings.plan_changes and current_plan is not None and book is not None
        steps = {s.name: s for s in filing_steps(settings, has_plan, self.sources, self.studies)}
        for s in self.replace_steps:
            steps[s.name] = s
        self.graph = Graph(list(steps.values()))
        given: dict[str, Any] = {f"settings.{k}": getattr(settings, k) for k in settings.__dataclass_fields__}
        given |= {f"choice.{k}": c.value for k, c in chosen.items()}
        given |= {k: t.frame if isinstance(t, Loaded) else t for k, t in tables.items()}
        given["loading exceptions"] = tuple(e for t in tables.values() if isinstance(t, Loaded) for e in t.exceptions) + _mismatched(tables, settings, self.sources)
        given["extra checks"] = self.extra_checks
        if has_plan:
            given |= {"current plan": current_plan, "new plan": self.starting_plan, "book": book, "new factors": self.new_factors}
        if self.studies:
            given |= {"new plan": self.starting_plan} | {f"study/{s.table}": s for s in self.studies} | {f"model/{k}": m for k, m in self.models.items()}
        self._given = given
        self._values: dict[str, Any] = {}
        self._hashes: dict[str, str] = {}
        self.events: list[Event] = []

    # ---- results ----
    def __getitem__(self, step: str) -> Any:
        if step not in self._values:
            if not self._hashes:
                self._hashes = {k: _hash_once(self.cache, v) for k, v in self._given.items()}
            values, self._hashes, log = evaluate(self.graph, [step], self._given | self._values, self.cache, self._hashes)
            self._values |= {k: v for k, v in values.items() if k not in self._given}
            self.events += log
        return self._values[step]

    def complete(self) -> "FilingRun":
        for s in self.graph.steps:
            self[s]
        return self

    def trend_tests(self, coverage: str) -> tuple[TrendTest, ...]:
        """P-values, intervals and residual checks for every trend the run fitted."""
        t: TrendChoice = self[f"trend/{coverage}"]
        return trend_tests(t.data, list(t.frequency), 4 if self.sources.quarterly else 1)

    @property
    def not_permitted(self) -> tuple[str, ...]:
        """Coverages filed outside the band the California formula allows."""
        return tuple(c for c in self.settings.coverages if (p := self[f"indication/{c}"].permitted) is not None and not p.allows(float(self[f"filed/{c}"].value)))

    @property
    def unreviewed(self) -> tuple[str, ...]:
        """Judgments nobody has looked at yet."""
        return tuple(c.name for c in self.choices.values() if not c.reviewed)

    @cached_property
    def id(self) -> str:
        """Same data, settings, choices, approvals and engine: same id."""
        self.complete()
        return content_hash([engine_version(), {k: self._hashes[k] for k in sorted(self._given)}, {k: (c.source, c.rationale) for k, c in sorted(self.choices.items())},
                             *([self.approvals] if self.approvals else [])])[:16]

    def output_hashes(self) -> dict[str, str]:
        self.complete()
        return {s: self._hashes[s] for s in self.graph.steps}

    # ---- approval ----
    def review(self) -> tuple[sign_off.Review, ...]:
        """Every judgment with who approved it, and whether that still stands."""
        return sign_off.review(self)

    @property
    def not_approved(self) -> tuple[str, ...]:
        return tuple(r.item for r in self.review() if not r.approved)

    def approve(self, items: str | Sequence[str], by: str, note: str = "") -> "FilingRun":
        """``by`` has looked at these judgments as they stand now, and the evidence behind them."""
        names = [items] if isinstance(items, str) else list(items)
        return self._with(f"approved by {by}: {', '.join(names)}" + (f" ({note})" if note else ""), approvals=sign_off.approve(self, names, by, self._clock(), note))

    def withdraw_approval(self, items: str | Sequence[str], by: str, reason: str = "") -> "FilingRun":
        names = {items} if isinstance(items, str) else set(items)
        return self._with(f"approval withdrawn by {by}: {', '.join(sorted(names))}" + (f" ({reason})" if reason else ""), approvals=tuple(a for a in self.approvals if a.item not in names))

    # ---- changes ----
    def _with(self, note: str, **changes: Any) -> "FilingRun":
        now = dict(settings=self.settings, tables=self.tables, choices=list(self.choices.values()), current_plan=self.current_plan, book=self.book, new_plan=self.new_plan,
                   new_factors=self.new_factors, studies=self.studies, models=self.models, approvals=self.approvals, extra_checks=self.extra_checks, replace_steps=self.replace_steps) | changes
        return FilingRun(**now, cache=self.cache, clock=self._clock, log=(*self.log, LogEntry(self._clock(), note)))

    def choose(self, name: str, value: Any, source: str, rationale: str = "") -> "FilingRun":
        if name not in self.choices:
            raise KeyError(f"there is no choice named '{name}'")
        old = self.choices[name]
        note = f"{name}: {_show(old.value)} to {_show(value)} by {source}" + (f" ({rationale})" if rationale else "")
        return self._with(note, choices=[*(c for c in self.choices.values() if c.name != name), Choice(name, value, source, rationale)])

    def with_settings(self, **changes: Any) -> "FilingRun":
        s = replace(self.settings, **changes)
        keep = {c.name for c in standard_choices(s, sources=self.sources)} | {f"factors/{x.table}" for x in self.studies}
        was = {c.name: c for c in standard_choices(self.settings, sources=self.sources)}  # a default nobody touched follows the new settings
        return self._with("settings: " + ", ".join(f"{k} to {_show(v)}" for k, v in changes.items()), settings=s,
                          choices=[c for c in self.choices.values() if c.name in keep and c != was.get(c.name)])

    def with_tables(self, **tables: Any) -> "FilingRun":
        now = self.tables | tables
        same = Sources.of(now) == self.sources  # another kind of data starts from its own defaults
        return self._with("new data: " + ", ".join(tables), tables=now, choices=[c for c in self.choices.values() if same or c.reviewed])

    def with_new_factors(self, factors: Sequence[Any]) -> "FilingRun":
        return self._with("new factors: " + ", ".join(t.name for t in factors), new_factors=tuple(factors))

    def with_studies(self, studies: Sequence[FactorStudy], models: Mapping[str, RatingModel] | None = None) -> "FilingRun":
        """Other evidence for the factors. Selections stay for the tables still studied."""
        keep = {f"factors/{s.table}" for s in studies}
        return self._with("factor studies: " + ", ".join(s.table for s in studies), studies=tuple(studies), models=self.models if models is None else models,
                          choices=[c for c in self.choices.values() if not c.name.startswith("factors/") or (c.name in keep and c.reviewed)])

    def set_factor(self, table: str, row: Any, value: float, source: str, reason: str = "") -> "FilingRun":
        """One factor set by hand; the others stay as they were selected."""
        name, cells = f"factors/{table}", row if isinstance(row, tuple) else (row,)
        if name not in self.choices:
            raise KeyError(f"table '{table}' is not being studied")
        now = self.choices[name]
        old = now.value if isinstance(now.value, Selected) else Selected(now.value)
        before = self[name].values
        if cells not in before:
            raise KeyError(f"table '{table}' has no row {cells}")
        new = Selected(old.start, (*(h for h in old.by_hand if h[0] != cells), (cells, float(value), reason)))
        note = f"{table}, {' / '.join(map(str, cells))}: {before[cells]} to {value} by {source}" + (f" ({reason})" if reason else "")
        return self._with(note, choices=[*(c for c in self.choices.values() if c.name != name), Choice(name, new, source, now.rationale)])

    def with_new_plan(self, plan: Plan | None) -> "FilingRun":
        """File another structure: variables added, dropped or rated differently. Base rates still solve to the filed change."""
        return self._with("new plan: " + ("the current one" if plan is None else plan.name), new_plan=plan)

    @property
    def starting_plan(self) -> Plan | None:
        """What the proposed plan starts from: the new structure when there is one."""
        return self.new_plan if self.new_plan is not None else self.current_plan

    @property
    def changed_tables(self) -> tuple[Any, ...]:
        """Every factor table set on the starting plan, however it was chosen."""
        return (*self.new_factors, *(self[f"factors/{s.table}"].table for s in self.studies))


def _check_studies(studies: Sequence[FactorStudy], models: Mapping[str, RatingModel], plan: Plan | None, given: Sequence[Any]) -> None:
    names = [s.table for s in studies]
    if studies and plan is None:
        raise ValueError("factors are studied against the current rating plan, which is not given")
    for s in studies:
        if names.count(s.table) > 1:
            raise ValueError(f"table '{s.table}' is studied twice")
        if s.table in {t.name for t in given}:
            raise ValueError(f"table '{s.table}' is both studied and given in new_factors")
        if s.table in plan.base_tables:  # type: ignore[union-attr]
            raise ValueError(f"'{s.table}' holds base rates, which follow from the filed change")
        plan.table(s.table)  # type: ignore[union-attr]
        for m in s.models:
            if m not in models:
                raise KeyError(f"table '{s.table}' uses model '{m}', which is not given")


def _mismatched(tables: Mapping[str, Any], s: Settings, sources: Sources) -> tuple[DataException, ...]:
    """Premium and losses have to be measured the same way, as their files say they are."""
    out = []
    used = {k: tables[k].definitions for k in sources.tables if isinstance(tables[k], Loaded)}
    p, l = (next((used[k] for k in names if k in used), None) for names in (("policy_transactions", "premium_summary"), ("claim_transactions", "loss_summary")))
    if p is not None and l is not None and p.premium != l.losses:
        out.append(DataException("premium and losses on one basis", "error", "loss_summary" if sources.losses == "totals" else "claim_transactions",
                                 f"premium is {p.premium} but losses are {l.losses}"))
    if sources.losses == "totals" and l is not None and l.large_loss_cap is not None and l.large_loss_cap != s.loss_cap:
        out.append(DataException("large loss cap agrees", "error", "loss_summary",
                                 f"the carrier capped losses at {l.large_loss_cap:,.0f}, but the run " + ("has no cap" if s.loss_cap is None else f"caps at {s.loss_cap:,.0f}")))
    return tuple(out)


def _show(v: Any) -> str:
    return v.label if isinstance(v, Pick) else str(v)


def _hash_once(cache: Cache, value: Any) -> str:
    """Large inputs are hashed once per cache, by identity (inputs are never edited in place)."""
    if not isinstance(value, (pd.DataFrame, Book)):
        return content_hash(value)
    known = cache.__dict__.setdefault("_inputs", {})
    if id(value) not in known:
        known[id(value)] = (value, content_hash(value))  # the reference keeps the id from being reused
    return known[id(value)][1]


@dataclass(frozen=True)
class Comparison:
    choices: Mapping[str, tuple[Any, Any]]
    settings: Mapping[str, tuple[Any, Any]]
    data: tuple[str, ...]  # inputs that differ
    steps: tuple[str, ...]  # results that differ
    changes: Mapping[str, tuple[float, float]]  # indicated, credibility weighted and filed, overall and by coverage


def compare(a: FilingRun, b: FilingRun) -> Comparison:
    """What differs between two runs, from the judgments to the filed change."""
    ha, hb = a.output_hashes(), b.output_hashes()

    def headline(r: FilingRun) -> dict[str, float]:
        out = {f"{k}, overall": v for k, v in r["overall change"].items()}
        for c in r.settings.coverages:
            out[f"indicated, {c}"], out[f"filed, {c}"] = r[f"indication/{c}"].indicated_change, float(r[f"filed/{c}"].value)
        return out
    x, y = headline(a), headline(b)
    return Comparison(
        {k: (a.choices[k].value, b.choices[k].value) for k in a.choices if k in b.choices and a.choices[k].value != b.choices[k].value},
        {k: (getattr(a.settings, k), getattr(b.settings, k)) for k in a.settings.__dataclass_fields__ if getattr(a.settings, k) != getattr(b.settings, k)},
        tuple(k for k in a._given if not k.startswith(("choice.", "settings.")) and a._hashes[k] != b._hashes.get(k)),
        tuple(k for k in ha if hb.get(k) != ha[k]), {k: (x[k], y[k]) for k in x if k in y})


def sensitivity(run: FilingRun, choice: str, alternatives: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """The overall change under each alternative, everything else unchanged."""
    return {label: run.choose(choice, v, "sensitivity test")["overall change"] for label, v in alternatives.items()}
