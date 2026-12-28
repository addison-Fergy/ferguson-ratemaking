"""The run's own numbers, said the way an answer to the Department needs them.

Each function in ``EVIDENCE`` takes a run, a coverage and the package, if there
is one. ``lines`` may go in a letter: every number in them is read from the run.
``notes`` are for the person who signs, such as a weakness in the data, and
stay out of the letter. ``missing`` says what the run does not hold.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import pandas as pd

from ..exhibits.filing import Package
from ..exhibits.final import contents
from ..run.filing import FilingRun
from ..run.growth import points_in
from ..run.steps_experience import LOSS_BASES, development_averages, triangle
from .bank import topic
from .state_checks import SHOWN, Finding, diagonal_changes, state_checks, yearly
from .workbook import StandardExhibits, from_run


@dataclass(frozen=True)
class Evidence:
    lines: tuple[str, ...] = ()
    exhibits: tuple[str, ...] = ()  # the engine's documents that show it
    notes: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()  # "{c}" stands for the coverage, so that the same gap in several is said once


@dataclass(frozen=True)
class Source:
    """A run, its package, and the state's comparisons on it, worked out once."""

    run: FilingRun
    package: Package | None = None
    exhibits: StandardExhibits | None = None
    findings: tuple[Finding, ...] = ()

    @classmethod
    def of(cls, run: FilingRun, package: Package | None = None, workbook: StandardExhibits | None = None) -> "Source":
        """``workbook``: the filled Standard Exhibits, which hold more than the run does."""
        e = workbook or from_run(run)
        return cls(run, package, e, state_checks(e))

    def about(self, topics: tuple[str, ...], coverage: str) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.topic in topics and f.coverage in (coverage, ""))


def _numbered(s: Source, name: str, otherwise: tuple[str, ...]) -> tuple[str, ...]:
    """The state's own exhibits by that number where the package holds them, else the engine's documents."""
    return tuple(e.id for e in (s.package.exhibits if s.package else ()) if e.id == name or e.id.startswith((name + " ", name + ","))) or otherwise


def _percent(x: float) -> str:
    return f"{x:+.1%}"


def _table(head: tuple[str, ...], rows: list[tuple[str, ...]]) -> list[str]:
    return [" | ".join(head), *(" | ".join(r) for r in rows)]


def by_year(run: FilingRun, c: str) -> pd.DataFrame:
    """Frequency and severity for whole years back from the latest, oldest first."""
    t = run[f"trend series/{c}"]
    return t.data.iloc[:: -t.per_year].iloc[::-1].reset_index(drop=True) if len(t.data) else t.data


def ultimates(run: FilingRun, c: str) -> dict[str, dict[int, float]]:
    """Paid and incurred ultimates by year on the same average, and the run's tail."""
    d, out = run[f"development/{c}"], {}
    for basis, columns in LOSS_BASES.items():
        t = triangle(run[f"losses/{c}"], columns, years=list(d.triangle.origins))
        averages = development_averages(t)
        factors = averages.get(d.label) or averages["volume weighted, last 3"]
        if basis == d.basis:
            factors = d.selected
        rest = {}
        f = d.tail
        for age, x in zip(t.ages[::-1], (1.0, *factors[::-1])):
            f *= x
            rest[age] = f
        out[basis] = {y: t.latest(y)[1] * rest[t.latest(y)[0]] for y in t.origins}
    return out


# ---- one kind of evidence each ------------------------------------------------------------

def growth(s: Source, c: str) -> Evidence:
    t, p, view = s.run[f"trend/{c}"], s.run[f"premium trend/{c}"], s.run[f"growth/{c}"]
    net = (1 + t.annual) / (1 + p.annual) - 1
    how = lambda label: "entered by hand" if label == "entered" else label
    lines = [f"{c}: losses {_percent(t.annual)} a year ({how(t.label)}), average premium {_percent(p.annual)} a year ({how(p.label)}), {_percent(net)} a year net."]
    notes, missing = list(t.concerns) + list(p.concerns), []
    options = view.options if view is not None else ()
    if options:
        measure = t.label.split(",")[0] if points_in(t.label) else ""
        same = [o for o in options if o.label.split(",")[0] == measure] or list(options)
        lines += ["Every length California allows" + (", on the same measures:" if measure else ":"),
                  *_table(("Trend", "Losses", "Premium", "Net", "Credibility"),
                          [(o.label + (" (chosen)" if o.label == t.label else ""), _percent(o.loss), _percent(o.premium), _percent(o.net), f"{o.credibility:.0%}") for o in sorted(same, key=lambda o: (o.points, o.label))])]
        if t.label == view.recommended:
            notes.append("this is the engine's recommendation: " + "; ".join(view.reasons[1:3]))
        elif t.label != "entered":
            notes.append(f"the engine recommended {view.recommended}")
    else:
        missing.append("the fits for other lengths of {c}: the run has no quarterly history to make them")
    return Evidence(tuple(lines), (f"Trend, {c}", f"Premium trend, {c}", f"Allowed trends, {c}"), tuple(notes), tuple(missing))


def development(s: Source, c: str) -> Evidence:
    d = s.run[f"development/{c}"]
    both = ultimates(s.run, c)
    last = max(both[d.basis])
    other = "paid" if d.basis == "incurred" else "incurred"
    lines = [f"{c}: {d.basis} losses with DCCE, developed with {'factors entered by hand' if d.label == 'entered' else 'the ' + d.label + ' average'} and {d.tail:.3f} after the last age."]
    head = ("Average", *(f"{a} to {b}" for a, b in zip(d.triangle.ages, d.triangle.ages[1:])))
    keep = [k for k in ("volume weighted, all years", "volume weighted, last 3", "volume weighted, last 5", "simple, last 3") if k in d.averages and k != d.label]
    lines += _table(head, [("selected", *(f"{x:.3f}" for x in d.selected)), *((k, *(f"{x:.3f}" for x in d.averages[k])) for k in keep)])
    a, b = both[d.basis], both[other]
    lines += [f"Ultimate losses on both bases, with {'the same average' if d.label in d.averages else 'a three year average for the ' + other + ' losses'}:",
              *_table(("Year", d.basis.capitalize(), other.capitalize(), "Difference"), [(str(y), f"{a[y]:,.0f}", f"{b[y]:,.0f}", f"{b[y] / a[y] - 1:+.1%}" if a[y] else "") for y in sorted(a)[-5:]])]
    notes = [f"the {other} ultimate for {last} is {abs(b[last] / a[last] - 1):.0%} {'above' if b[last] > a[last] else 'below'} the {d.basis} one"] if a[last] and abs(b[last] / a[last] - 1) > 0.05 else []
    return Evidence(tuple(lines), (f"Triangle, {c}", f"Development, {c}", f"Ultimates, {c}"), tuple(notes))


def claim_history(s: Source, c: str) -> Evidence:
    y = by_year(s.run, c)
    if not len(y):
        return Evidence(missing=("claims by year for {c}",))
    reported = "reported_frequency" in y
    rows = []
    for i, r in y.iterrows():
        before = y.iloc[i - 1] if i else None
        move = lambda k: f" ({r[k] / before[k] - 1:+.0%})" if before is not None and before[k] else ""
        rows.append((str(pd.Timestamp(r.quarter_end).date()), f"{1000 * r.frequency:.1f}{move('frequency')}", *((f"{1000 * r.reported_frequency:.1f}{move('reported_frequency')}",) if reported else ()),
                     f"{r.severity:,.0f}{move('severity')}"))
    head = ("Year ending", "Claims closed with payment per 1,000 exposures", *(("Reported per 1,000",) if reported else ()), "Paid per closed claim")
    return Evidence((f"{c}, by year, with the change from the year before:", *_table(head, rows)), (f"Trend, {c}",))


def experience_credibility(s: Source, c: str) -> Evidence:
    i, standard = s.run[f"indication/{c}"], float(s.run.choices["full credibility claims"].value)
    zero = " without claims closed for nothing," if s.run.settings.method == "california" else ""
    return Evidence((f"{c}: {i.claims:,.0f} claims in {s.run.settings.years_for(c)} years,{zero} against {standard:,.0f} give {i.credibility:.1%} (square root rule).",), (f"Change, {c}",))


def years_needed(claims: Sequence[float], full: float) -> int:
    """Years of data for the rate, from each year's claims, oldest first (10 CCR 2642.6, as the Department's letters apply it).

    The latest years up to the first that make the data fully credible, and at most three; more, up to six, only while
    three are less than 25% credible. It gives the number filed for all 31 coverages of the four rate filings tested.
    """
    z = [min(1.0, math.sqrt(sum(claims[-k:]) / full)) for k in range(1, min(len(claims), 6) + 1)]
    whole = next((k for k, x in enumerate(z[:3], 1) if x >= 1.0), None)
    return whole or next((k for k, x in enumerate(z, 1) if k >= 3 and x >= 0.25), len(z))


def years(s: Source, c: str) -> Evidence:
    full = float(s.run.choices["full credibility claims"].value)
    claims = [u.claims for u in s.run[f"ultimates/{c}"]]
    z = [min(1.0, math.sqrt(sum(claims[-k:]) / full)) for k in range(1, min(len(claims), 6) + 1)]
    used, need = s.run.settings.years_for(c), years_needed(claims, full)
    lines = [f"{c}: this filing uses {used} years. Credibility by number of years: " + ", ".join(f"{k} {x:.0%}" for k, x in enumerate(z, 1)) + "."]
    return Evidence(tuple(lines), (f"Change, {c}",), missing=() if used == need else (f"why {{c}} uses {used} years, where the rule on credibility gives {need}",))


def trend_credibility(s: Source, c: str) -> Evidence:
    t, view = s.run[f"trend/{c}"], s.run[f"growth/{c}"]
    o = next((o for o in (view.options if view is not None else ()) if o.label == t.label), None)
    if o is None:
        return Evidence(missing=("the credibility behind the trend entered for {c}",))
    q = s.run[f"trend series/{c}"].quarters
    n = float(q["reported" if t.label.startswith("reported") else "claims"].iloc[-(o.points + 3):].sum())
    kind = "reported claims" if t.label.startswith("reported") else "claims closed with payment"
    return Evidence((f"{c}: {n:,.0f} {kind} in the {o.points + 3} quarters behind {o.points} points, against 6,000, give {o.credibility:.1%}.",), (f"Allowed trends, {c}",))


def exhibits_7_and_8(s: Source, c: str) -> Evidence:
    try:
        e = s.exhibits[c]
    except (StopIteration, TypeError):
        return Evidence(missing=("{c} in the exhibits given",))
    rows = []
    closed = e.triangles.get("closed with payment", {})
    for name, t, k in (("paid losses with DCCE", e.triangles.get("paid", {}), "paid"), ("reported claims", e.triangles.get("reported count", {}), "reported"), ("claims closed with payment", closed, "closed")):
        a, b = diagonal_changes(t), yearly(e, k)
        rows += [(name, str(y), f"{a[y]:,.0f}", f"{b[y]:,.0f}", f"{a[y] - b[y]:+,.0f}" + (f" ({a[y] / b[y] - 1:+.2%})" if b[y] else "")) for y in sorted(a) if y in b]
    if not rows:
        return Evidence(missing=("triangles and quarterly losses for the same years of {c}",))
    off = s.about(("exhibit 7 against exhibit 8",), c)
    said = "; ".join(f.message for f in off) if off else f"no difference above {SHOWN:.2%}, the smallest the Department's letters name"
    lines = [f"{c}: {said}.", *_table(("Measure", "Year ending (YYYYQ)", "Exhibit 7 by calendar year", "Exhibit 8", "Difference"), rows)]
    notes = ["where Exhibit 8 is the larger, claims from before Exhibit 7's first year are one likely cause"] if off else []
    return Evidence(tuple(lines), (f"Triangle, {c}", f"Trend, {c}"), tuple(notes))


def claim_checks(s: Source, c: str) -> Evidence:
    kinds = ("claim counts out of order", "loss triangles out of order", "paid counts equal closed counts", "closed claims without dollars", "negative amounts", "no dcce shown", "incurred dcce equals paid dcce", "development at the last age")
    off = s.about(kinds, c)
    paid = s.exhibits is not None and any("paid count" in e.triangles for e in s.exhibits.coverages)
    missing = () if paid else ("the paid claim count triangle, which the run does not hold: check it in the filled workbook",)
    if off:
        return Evidence(tuple(f"{c}: {f.message}." for f in off), (f"Triangle, {c}",), missing=missing)
    return Evidence((f"{c}: the same checks on this filing's data found nothing.",), (f"Triangle, {c}",), missing=missing)


def rate_history(s: Source, c: str) -> Evidence:
    t = s.run.tables["rate_changes"]
    t = getattr(t, "frame", t)
    mine = t[(t.coverage == c) | t.coverage.isna()] if "coverage" in t else t
    d = s.run[f"on-level/{c}"]
    if not len(mine):
        return Evidence((f"{c}: premium came already restated to current rates, with no list of rate changes.",), missing=("the rate changes behind the restated premium for {c}",))
    lines = [f"{c}: rate changes used, by effective date: " + "; ".join(f"{pd.Timestamp(r.effective_date).date()} {_percent(r.change)}" for r in mine.sort_values("effective_date").itertuples()) + ".",
             f"Factors to current rates ({'entered by hand' if d.label == 'entered' else d.label}): " + ", ".join(f"{y} {f:.4f}" for y, f in sorted(d.value.items())) + "."]
    return Evidence(tuple(lines), ("Rate history", f"Indication, {c}"))


def premium(s: Source, c: str) -> Evidence:
    p, level = s.run[f"premium/{c}"], s.run[f"on-level/{c}"].value
    e = p.earned_exposure if "earned_exposure" in p else None
    rows, before = [], None
    for y in p.index:
        x = float(e[y]) if e is not None else 0.0
        rows.append((str(y), f"{x:,.0f}" + (f" ({x / before - 1:+.0%})" if before else ""), f"{p.earned_premium[y]:,.0f}", f"{p.earned_premium[y] * level.get(y, 1.0) / x:,.2f}" if x else ""))
        before = x
    return Evidence((f"{c}, by year:", *_table(("Year", "Earned exposures", "Earned premium", "Average premium at current rates"), rows)), (f"Indication, {c}", f"Premium trend, {c}"))


def permitted(s: Source, c: str) -> Evidence:
    i, filed = s.run[f"indication/{c}"], float(s.run[f"filed/{c}"].value)
    if i.permitted is None:
        return Evidence((f"{c}: filed {_percent(filed)}, indicated {_percent(i.credibility_weighted_change)}.",), ("Summary", f"Change, {c}"))
    lo, hi = i.permitted.minimum, i.permitted.maximum
    where = "inside" if i.permitted.allows(filed) else "OUTSIDE"
    return Evidence((f"{c}: filed {_percent(filed)}, {where.lower()} the permitted range of {_percent(lo)} to {_percent(hi)}.",), ("Summary", f"Change, {c}"),
                    () if where == "inside" else ("a variance, or a change inside the range, for {c}",))


def catastrophe(s: Source, c: str) -> Evidence:
    d = s.run[f"loads/{c}"]["catastrophe"]
    value = float(s.run[f"indication/{c}"].cat_ratio)
    others = "; ".join(f"{k} {v:.2%}" for k, v in d.alternatives.items() if k != d.label and isinstance(v, (int, float)))
    held = bool(s.run[f"losses/{c}"]["cat"].any())
    lines = [f"{c}: catastrophe load {value:.2%} of premium at current rates ({'entered by hand' if d.label == 'entered' else d.label})." + (f" Others: {others}." if others and held else "")]
    if not value:
        return Evidence((f"{c}: no catastrophe load.",))
    return Evidence(tuple(lines), (f"Change, {c}",), missing=() if held else ("catastrophe losses for {c}: the data marks none, so the history behind the load has to come from the carrier",))


def periods(s: Source, c: str) -> Evidence:
    x = s.run.settings
    whole = (pd.Timestamp(x.effective) - pd.Timestamp(x.valuation) - pd.Timedelta(days=1)).days / 365.25 + 0.5 + (x.in_effect_months + x.term_months) / 24
    return Evidence((f"New rates start {x.effective}, last {x.in_effect_months} months, on policies of {x.term_months} months. The latest year ends {x.valuation}, so its trend period is {whole:.3f} years, and one year more for each earlier year.",), (f"Change, {c}",))


def fees(s: Source, c: str) -> Evidence:
    if not s.run.sources.fees:
        return Evidence(missing=("a table of fees",))
    f = s.run[f"fees/{c}"]
    items = getattr(f, "items", lambda: ())()
    return Evidence((f"{c}: fees counted as premium: " + ", ".join(f"{y} {v:,.0f}" for y, v in items) + ".",), (f"Change, {c}",))


# these look at the whole filing, whatever the coverage

def impact(s: Source, c: str) -> Evidence:
    if s.package is None or s.package.impact is None:
        return Evidence(missing=("the effect on each policy: it needs the rating plan and the policies in force",))
    x = s.package.impact
    d = x.change
    a, b = float(x.current.sum()), float(x.proposed.sum())
    n = int((d >= 0.25 - 1e-9).sum())
    lines = [f"{len(d):,} policies in force: premium {a:,.0f} now and {b:,.0f} proposed, {_percent(b / a - 1)}; {a / len(d):,.2f} and {b / len(d):,.2f} on average.",
             f"The largest increase is {_percent(float(d.max()))} and the largest decrease {_percent(float(d.min()))}. {n:,} policies rise 25% or more."]
    if x.drivers:
        lines.append(f"The largest effects on one policy come from {', '.join(k.name for k in x.drivers[:3])}.")
    return Evidence(tuple(lines), _numbered(s, "Exhibit 20", ("Rate impact, uncapped", "Rate impact drivers", "Sample risks")))


def base_rates(s: Source, c: str) -> Evidence:
    if "proposed plan" not in s.run.graph.steps:
        return Evidence(missing=("current and proposed base rates: they need the rating plan and the policies in force",))
    old, new = s.run.current_plan, s.run["proposed plan"][0]
    was = {t.name: dict(t.rows) for t in old.tables if t.name in old.base_tables}
    lines = []
    for t in new.tables:
        if t.name in new.base_tables and t.name in was:
            for cells, v in t.rows:
                b = was[t.name].get(cells)
                if b is not None and (not cells or c in cells or c.lower() in t.name.lower()):
                    lines.append(f"{t.name}{' ' + ' / '.join(map(str, cells)) if cells else ''}: {b:,.4g} now, {v:,.4g} proposed ({v / b - 1:+.1%}).")
    return Evidence(tuple(lines), _numbered(s, "Exhibit 14", ("Off-balance",)), missing=() if lines else ("base rates for {c}",))


def factors(s: Source, c: str) -> Evidence:
    if not s.run.studies:
        return Evidence(missing=("support for rating factors: this run studies none",))
    lines = []
    for x in s.run.studies:
        choice = s.run.choices[f"factors/{x.table}"]
        lines.append(f"{x.table}: {choice.value}" + (f", chosen by {choice.source}" if choice.reviewed else ", not reviewed") + ".")
    return Evidence(tuple(lines), tuple(f"Factor support: {x.table}" for x in s.run.studies))


def package(s: Source, c: str) -> Evidence:
    if s.package is None:
        return Evidence(missing=("the package of exhibits, to compare with the state's list",))
    rows = [e for e in contents(s.run, s.package) if e.status != "not needed"]
    have, open_ = [e for e in rows if e.status in ("supplied", "numbers ready")], [e for e in rows if e.status not in ("supplied", "numbers ready")]
    return Evidence((f"Numbers are ready for: {'; '.join(e.document.title for e in have) or 'none'}.",), ("Contents",), missing=tuple(f"{e.document.title}: {e.next}" for e in open_))


def samples(s: Source, c: str) -> Evidence:
    n = 0 if s.package is None else len(s.package.samples)
    return Evidence((f"{n} sample policies are priced step by step on current and proposed rates.",), ("Sample risks",)) if n else Evidence(missing=("sample policies: they need the rating plan and the policies in force",))


EVIDENCE: Mapping[str, Callable[[Source, str], Evidence]] = {
    "growth": growth, "development": development, "claim history": claim_history, "experience credibility": experience_credibility, "years": years, "trend credibility": trend_credibility,
    "exhibits 7 and 8": exhibits_7_and_8, "claim checks": claim_checks, "rate history": rate_history, "premium": premium, "range": permitted, "catastrophe": catastrophe,
    "periods": periods, "fees": fees, "impact": impact, "base rates": base_rates, "factors": factors, "package": package, "samples": samples,
}
WHOLE = ("periods", "impact", "factors", "package", "samples")  # said once, not for each coverage


def reason(run: FilingRun, name: str) -> tuple[str, str]:
    """(who chose, why) for a judgment; both empty while it stands on the engine's default."""
    c = run.choices.get(name)
    return (c.source, c.rationale.strip()) if c is not None and c.reviewed else ("", "")


def general(why: str) -> bool:
    """Too little to stand as an answer: a few words with neither a number nor a cause. The Department asks again when it gets one."""
    return len(why.split()) < 6


def judgments(topic_id: str, run: FilingRun, coverage: str) -> tuple[str, ...]:
    """The run's choices that a topic asks to be explained."""
    return tuple(n for k in topic(topic_id).choices for n in ((k,) if k in run.choices else (f"{k}/{coverage}",)) if n in run.choices)


__all__ = ["EVIDENCE", "WHOLE", "Evidence", "Source", "by_year", "general", "judgments", "reason", "ultimates", "years_needed"]

