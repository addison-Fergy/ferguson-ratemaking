"""Do the carrier's own summary reports agree with the records the rates are built on?

A reserving study, a data mart total or a bureau submission counts the same
claims and premium another way. Agreement is good evidence the records are
complete. A gap is a finding, and its shape often says why: a report at 75% of
the detail in every year is net of a quota share; one that matches once claim
expenses are left out holds losses only; one that parts from the detail in the
oldest years points to claims missing from the file.

``compare_reports`` puts every report beside the tables in use and returns one
finding for each figure that does not agree. A report changes no number.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .aggregate import Cap, loss_summary, premium_by_period, year_of
from .schema import DataException, Loaded

CHECK = "report agrees with the detail"
KINDS = ("loss_report", "premium_report", "loss_summary", "premium_summary")
TIES = 0.005  # share of the total that may be off, added up without letting high and low cancel
SERIOUS = 0.02  # above this the finding stops the run until someone accepts it with a reason
NAMES = {"paid": "paid losses", "incurred": "incurred losses", "reported": "claims reported", "written_premium": "written premium",
         "earned_premium": "earned premium", "written_exposure": "written exposure", "earned_exposure": "earned exposure"}


@dataclass(frozen=True)
class Reading:
    """One way of adding up our records, and how far the report is from it."""

    how: str  # "" for the plain one
    gap: float  # sum of the differences, all counted as positive, to the report's total
    ratio: float  # the report's figures to ours
    even: bool  # whether every cell is that same share
    cells: pd.DataFrame  # ours, theirs by coverage, year


def report_name(table: str) -> tuple[str, str]:
    """"loss_report@reserving study" is a loss report called "reserving study"."""
    kind, _, name = table.partition("@")
    return kind, name or kind.replace("_", " ")


def is_report(table: str, in_use: tuple[str, ...]) -> bool:
    """A table given beside the ones the run reads, to be compared with them."""
    kind, _, name = table.partition("@")
    if name and (kind not in KINDS or not re.fullmatch(r"[\w .-]+", name)):
        raise ValueError(f"'{table}' is not a report; name it {' or '.join(KINDS[:2])}, then @ and a name in plain letters")
    return bool(name) or (kind in KINDS and table not in in_use)


def compare_reports(tables: Mapping[str, Any], reports: Mapping[str, Any], valuation: Any, *, year_begins: int = 1) -> tuple[DataException, ...]:
    """Findings for every report. ``tables`` are the ones in use: detailed records, or the summary that stands in for them."""
    ours = {k: t.frame if isinstance(t, Loaded) else t for k, t in tables.items()}
    out: list[DataException] = []
    for table, given in reports.items():
        kind, name = report_name(table)
        frame, d = (given.frame, given.definitions) if isinstance(given, Loaded) else (given, None)
        check = f"{CHECK}: {name}"
        note = lambda text, severity="warning": DataException(check, severity, table, text)
        try:
            if kind.startswith("loss"):
                found = _losses(ours, frame, d, pd.Timestamp(valuation), year_begins)
            else:
                found = _premium(ours, frame, pd.Timestamp(valuation), year_begins)
        except ValueError as e:
            out.append(note(f"{name} could not be compared: {e}"))
            continue
        if not found:
            out.append(note(f"{name} has no figures, coverages and dates in common with the detail"))
        net = d is not None and d.losses != "direct" and kind.startswith("loss")
        for measure, when, readings, missing in found:
            plain = readings[0]
            if missing:
                out.append(note(f"{name} has {NAMES[measure]} for {missing}, and the detail has none", "error"))
            if plain.gap <= TIES:
                continue
            severity = "warning" if plain.gap <= SERIOUS or net else "error"
            text = f"{name}, {NAMES[measure]}{when}: {plain.cells.theirs.sum():,.0f} against {plain.cells.ours.sum():,.0f} in the detail"
            out.append(DataException(check, severity, table, f"{text}. {_why(readings, net)}", int((_apart(plain.cells) > 0).sum()),
                                     amount=round(float(plain.cells.theirs.sum() - plain.cells.ours.sum()), 2)))
    return tuple(out)


# ---- reading each side -------------------------------------------------------------


def _losses(ours: Mapping[str, pd.DataFrame], r: pd.DataFrame, d: Any, valuation: pd.Timestamp, begins: int) -> list[tuple]:
    r = r[r.evaluation_date <= valuation]
    if r.empty:
        raise ValueError("it has nothing valued by the valuation date")
    last, cap = r.evaluation_date.max(), None if d is None else d.large_loss_cap
    r = r.assign(year=year_of(r.origin_start, begins))
    if "case_loss" in r:
        r = r.assign(incurred_loss=r.paid_loss + r.case_loss, incurred_alae=r.paid_alae + r.case_alae)
    r = r[r.evaluation_date == last]
    theirs = _add(r, {"paid": ("paid_loss", "paid_alae"), "incurred": ("incurred_loss", "incurred_alae"), "reported": ("reported",)})
    split = "cat" in r and r.cat.notna().any()
    if {"claims", "claim_transactions"} <= set(ours):
        t, build = ours["claim_transactions"], lambda net: loss_summary(ours["claims"], ours["claim_transactions"], last, cap=None if cap is None else Cap(cap), net_of_recoveries=net, year_begins=begins, step_months=1200)
        frames = {"": build(True)}
        if "recovered" in t and (t.recovered.fillna(0.0) != 0).any():
            frames["before salvage and subrogation"] = build(False)
        own = {k: f[f.evaluation_date == last].assign(year=year_of(f.origin_start, begins)[f.evaluation_date == last]) for k, f in frames.items()}
    else:
        f = ours["loss_summary"]
        f = f[f.evaluation_date == last]
        if f.empty:
            raise ValueError(f"the loss summary in use has no valuation at {last.date()}")
        own = {"": f.assign(year=year_of(f.origin_start, begins), cat=f["cat"].fillna(False).astype(bool) if "cat" in f else False, incurred_loss=f.paid_loss + f.case_loss, incurred_alae=f.paid_alae + f.case_alae)}
    no_alae = d is not None and d.alae == "not included"
    out = []
    for m, t in theirs.items():
        parts = {"paid": ("paid_loss", "paid_alae"), "incurred": ("incurred_loss", "incurred_alae"), "reported": ("reported",)}[m]
        if any(p not in own[""] or own[""][p].isna().any() for p in parts):
            continue
        ways = []
        for before, f in own.items():
            for cats in (True, False):
                for alae in ((not no_alae, no_alae) if len(parts) > 1 else (True,)):
                    if not cats and not f["cat"].any():
                        continue
                    how = [x for x in (before, "" if cats else "without catastrophes", "" if alae != no_alae or len(parts) == 1 else "with claim expenses" if no_alae else "without claim expenses") if x]
                    ways.append((" and ".join(how), f if cats else f[~f["cat"]], parts if alae else parts[:1]))
        if split:  # the report says which rows are catastrophes, so both sides hold them
            ways = [w for w in ways if "catastrophes" not in w[0]]
        ways.sort(key=lambda w: (bool(w[0]), w[0].count(" and "), w[0]))
        out.append(_figure(m, f" at {last.date()}", t, [(how, _add(f, {m: cols})[m]) for how, f, cols in ways]))
    return [x for x in out if x]


def _premium(ours: Mapping[str, pd.DataFrame], r: pd.DataFrame, valuation: pd.Timestamp, begins: int) -> list[tuple]:
    measures = {m: (m,) for m in ("written_premium", "earned_premium", "written_exposure", "earned_exposure")}
    own = premium_by_period(ours["policy_transactions"], valuation, period="Q") if "policy_transactions" in ours else ours["premium_summary"]
    last = _ends(r.period_start)
    r = r[last <= valuation]
    if r.empty:
        raise ValueError("it has no full period by the valuation date")
    # only years both sides hold whole
    own, r = (f.assign(year=year_of(f.period_start, begins)) for f in (own[_ends(own.period_start) <= valuation], r))
    a = _add(own, measures)
    return [x for m, t in _add(r, measures).items() if m in a for x in [_figure(m, "", t, [("", a[m])])] if x]


def _ends(starts: pd.Series) -> pd.Series:
    d = np.sort(starts.dropna().unique())
    months = 12 if len(d) < 2 else int(round(float(np.diff(d).min() / np.timedelta64(1, "D")) / 30.4375))
    return starts + pd.DateOffset(months=min(max(months, 1), 12)) - pd.Timedelta(days=1)


def _add(f: pd.DataFrame, measures: Mapping[str, tuple[str, ...]]) -> dict[str, pd.Series]:
    """Each measure by coverage and year. A table that names no coverage is one total."""
    by = [f.coverage.fillna("") if "coverage" in f else pd.Series("", index=f.index, name="coverage"), f.year]
    out = {}
    for m, cols in measures.items():
        have = [c for c in cols if c in f and f[c].notna().any()]
        if have and have[0] == cols[0]:
            out[m] = f[have].fillna(0.0).sum(axis=1).groupby(by).sum()
    return out


def _figure(measure: str, when: str, theirs: pd.Series, ways: list[tuple[str, pd.Series]]) -> tuple | None:
    whole = set(theirs.index.get_level_values(0)) == {""}
    if whole:
        ways = [(how, pd.concat({"": s.groupby(level=1).sum()}, names=["coverage"])) for how, s in ways]
    plain = ways[0][1]
    theirs = theirs[theirs.index.get_level_values(0).isin(plain.index.get_level_values(0))]  # a coverage the filing leaves out is not compared
    years = sorted(set(theirs.index.get_level_values(1)[theirs != 0]) - set(plain.index.get_level_values(1)))
    readings = []
    for how, s in ways:
        # the report may start later than the detail, or list only some coverages
        both = theirs.index.union(s.index)
        both = both[both.get_level_values(0).isin(theirs.index.get_level_values(0)) & both.get_level_values(1).isin(theirs.index.get_level_values(1)) & ~both.get_level_values(1).isin(years)]
        cells = pd.DataFrame({"ours": s.reindex(both).fillna(0.0), "theirs": theirs.reindex(both).fillna(0.0)})
        if cells.empty or not cells.theirs.abs().sum():
            return None
        readings.append(_reading(how, cells))
    return measure, when, readings, _span(years)


def _apart(cells: pd.DataFrame) -> pd.Series:
    d = (cells.ours - cells.theirs).abs()
    return d.where(d > np.maximum(TIES * cells.theirs.abs(), 1.0), 0.0)


def _reading(how: str, cells: pd.DataFrame) -> Reading:
    a, b = cells.ours.abs().sum(), cells.theirs.abs().sum()
    ratio = float(b / a) if a else float("inf")
    even = bool(a) and float((cells.theirs - ratio * cells.ours).abs().sum()) <= 2 * TIES * b
    return Reading(how, float((cells.ours - cells.theirs).abs().sum() / b), ratio, even, cells)


def _span(years: list[int]) -> str:
    if not years:
        return ""
    return str(years[0]) if len(years) == 1 else f"{years[0]} to {years[-1]}" if years[-1] - years[0] == len(years) - 1 else ", ".join(map(str, years))


# ---- what the gap looks like --------------------------------------------------------

UNITS = {0.001: "in thousands", 0.01: "in hundreds", 1000.0: "a thousand times the detail, so one of them has the wrong units", 100.0: "a hundred times the detail, so one of them has the wrong units"}


def _why(readings: list[Reading], net: bool) -> str:
    """The simplest explanation the figures support, or where the largest gaps are."""
    for r in readings:
        if r.how and r.gap <= TIES:
            return f"They agree {r.how}, so the report counts something else"
    for r in readings:
        if r.even:
            also = f", {r.how}" if r.how else ""
            for unit, words in UNITS.items():
                if abs(r.ratio / unit - 1) < 0.02:
                    return f"The report is {words}{also}"
            share = "it says it is net of reinsurance" if net else "as a report net of a quota share would be" if r.ratio < 1 else "so the detail may leave out part of the book"
            return f"The report is {r.ratio:.1%} of the detail in every year and coverage{also}, {share}"
    c = readings[0].cells
    since = _from_a_year(c)
    if since:
        year, share = since
        tail = "it says it is net of reinsurance" if net else "as if a quota share started then" if share < 1 else "so the detail may leave out part of the book since then"
        return f"The report agrees before {year} and is {share:.1%} of the detail in every coverage from {year} on, {tail}"
    off = _apart(c)
    by_year = c.assign(off=off).groupby(level=1)[["ours", "theirs", "off"]].sum().sort_index()
    wrong = by_year.index[by_year.off > TIES * by_year.theirs.abs()].tolist()
    short, whole = by_year.ours[wrong].sum(), by_year.theirs[wrong].sum()
    oldest = len(wrong) >= 1 and wrong == by_year.index[: len(wrong)].tolist() and len(wrong) < len(by_year)
    if oldest and (by_year.ours < by_year.theirs)[wrong].all():
        return f"The detail has only {short / whole:.0%} of the report in {_span(wrong)} and agrees after that, so older records may be missing from the file"
    if oldest and (by_year.ours > by_year.theirs)[wrong].all():
        return f"The report has only {whole / short:.0%} of the detail in {_span(wrong)} and agrees after that, so it may leave out older claims already closed"
    top = off[off > 0].sort_values(ascending=False).head(3).index
    words = ", ".join(f"{(cov + ' ') if cov else ''}{y} ({c.theirs[cov, y]:,.0f} against {c.ours[cov, y]:,.0f})" for cov, y in top)
    return f"The largest gaps are {words}"


def _from_a_year(c: pd.DataFrame) -> tuple[int, float] | None:
    """A first year from which the report is one steady share of the detail, having agreed until then."""
    year = c.index.get_level_values(1)
    for y in sorted(set(year))[1:]:
        before, after = c[year < y], c[year >= y]
        if _reading("", before).gap > TIES:
            return None
        r = _reading("", after)
        if r.even and r.gap > SERIOUS and _reading("", c[year == y]).gap > SERIOUS:
            return int(y), r.ratio
    return None


__all__ = ["CHECK", "KINDS", "compare_reports", "is_report", "report_name"]
