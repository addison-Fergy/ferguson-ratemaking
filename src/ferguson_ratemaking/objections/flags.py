"""Objections to expect, before a filing is sent.

``likely_objections`` runs the state's own comparisons on a filing, looks at the
choices the Department asks about most, and sets each beside what it would take
to answer. What contradicts itself or breaks a rule comes first, then what was
asked most often in real filings.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..california import years_needed
from ..exhibits.filing import Package
from ..exhibits.final import contents
from ..exhibits.sheet import Column, Exhibit, exhibit
from ..run.filing import FilingRun
from ..run.growth import points_in
from .bank import Topic, filings_read, topic, topics
from .evidence import Source, by_year, general, judgments, reason
from .state_checks import Finding
from .workbook import StandardExhibits

SHARP = 0.15  # a year's frequency or severity moving more than this; the letters asked about moves of 37%, 50% and 78%
GROWTH = 0.10  # the same for exposures
HEARING = 0.07  # Insurance Code 1861.05(c): above this for personal lines, a hearing must be held if the public asks in time
PROFILES = 0.25  # policies rising this much or more need their risk profiles explained
COMMON = 5  # asked in at least this many of the filings read: listed even where the data cannot show it

FIX, EXPLAIN, EXPECT = "fix", "explain", "expect"


@dataclass(frozen=True)
class Flag:
    topic: Topic
    kind: str  # fix: numbers contradict each other or a rule | explain: a reason must be ready | expect: asked often, not visible in the data
    coverages: tuple[str, ...]
    findings: tuple[Finding, ...]
    waiting: tuple[str, ...] = ()  # judgments with no reason recorded, or one too general to stand

    @property
    def answered(self) -> bool:
        """Every judgment behind it has a reason on record."""
        return self.kind == EXPLAIN and bool(self.topic.choices) and not self.waiting

    @property
    def asked(self) -> str:
        return f"{self.topic.filings} of {filings_read()} filings" if self.topic.filings else "not in the filings read"

    @property
    def message(self) -> str:
        """What was found, coverage by coverage."""
        if not self.findings:
            return self.topic.prevent
        return "; ".join(dict.fromkeys(f"{f.coverage}: {f.message}" if f.coverage else f.message for f in self.findings))


def from_the_run(s: Source) -> tuple[Finding, ...]:
    """What the run itself shows that the exhibits' comparisons do not."""
    run, out = s.run, []

    def add(t: str, c: str, message: str, size: float | None = None, must: bool = False) -> None:
        out.append(Finding(t, c, "", message, size=size, must_fix=must))

    for c in run.settings.coverages:
        y = by_year(run, c)
        for k, name in (("reported_frequency" if "reported_frequency" in y else "frequency", "claim frequency"), ("severity", "severity")):
            moves = [(str(b.quarter_end)[:10], b[k] / a[k] - 1) for (_, a), (_, b) in zip(y.iloc[:-1].iterrows(), y.iloc[1:].iterrows()) if a[k]]
            big = [(d, m) for d, m in moves[-3:] if abs(m) > SHARP]  # the years a person will read
            if big:
                add("sharp change in claims", c, f"{name} moved " + ", ".join(f"{m:+.0%} in the year to {d}" for d, m in big), max(abs(m) for _, m in big))
        p = run[f"premium/{c}"]
        if "earned_exposure" in p and len(p) > 1 and p.earned_exposure.iloc[-2] > 0:
            m = float(p.earned_exposure.iloc[-1] / p.earned_exposure.iloc[-2] - 1)
            if abs(m) > GROWTH:
                add("changing exposures", c, f"earned exposures moved {m:+.0%} in the latest year", abs(m))
        t = run[f"trend/{c}"]
        if points_in(t.label) is None:
            add("trend selection", c, f"the loss trend of {t.annual:+.1%} was entered by hand" if t.label == "entered" else f"the loss trend is {t.label}")
        if run.settings.method == "california":
            used, need = run.years_for(c), years_needed([u.claims for u in run[f"ultimates/{c}"]], float(run.choices["full credibility claims"].value))
            if used != need:
                add("years of data", c, f"the rate uses {used} years of data, and the rule on credibility gives {need}")
        load = float(run[f"indication/{c}"].cat_ratio)
        if load:
            add("catastrophe load", c, f"a catastrophe load of {load:.2%} of premium", load)
        d = run[f"development/{c}"]
        if abs(d.tail - 1.0) > 1e-9:
            add("development at the last age", c, f"a factor of {d.tail:.3f} after the last age", abs(d.tail - 1))
        filed = float(run[f"filed/{c}"].value)
        if c in run.not_permitted:
            band = run[f"indication/{c}"].permitted
            add("outside permitted range", c, f"the filed change of {filed:+.1%} is outside {band.minimum:+.1%} to {band.maximum:+.1%}", must=True)
    for x in run.concerns:
        if "needs a variance" in x.message:
            add("variance", x.item.split("/", 1)[-1], x.message, must=True)
    overall = float(run["overall change"]["filed"])
    if overall > HEARING:
        add("size of the change", "", f"the overall change of {overall:+.1%} is above 7%, so the public can call for a hearing", overall)
    if s.package is not None:
        if s.package.impact is not None:
            d = s.package.impact.change
            n = int(np.sum(d >= PROFILES - 1e-9))
            if n:
                add("exhibit 20", "", f"{n:,} of {len(d):,} policies rise 25% or more, the most by {float(d.max()):+.0%}; the state asks who they are", float(d.max()))
        open_ = [e.document.title for e in contents(run, s.package) if e.status in ("to do", "confirm")]
        if open_:
            add("missing exhibits", "", "still to be made or confirmed: " + ", ".join(open_))
    return tuple(out)


def likely_objections(run: FilingRun, package: Package | None = None, *, workbook: StandardExhibits | None = None) -> tuple[Flag, ...]:
    """Most pressing first. ``workbook``, from ``read_workbook``, lets the checks see paid claim counts and the industry's data."""
    s = Source.of(run, package, workbook)
    found: dict[str, list[Finding]] = {}
    for f in (*s.findings, *from_the_run(s)):
        found.setdefault(f.topic, []).append(f)
    out = []
    for id, fs in found.items():
        covers = tuple(dict.fromkeys(f.coverage for f in fs if f.coverage))
        names = dict.fromkeys(n for c in covers or run.settings.coverages for n in judgments(id, run, c))
        waiting = tuple(n for n in names if not (r := reason(run, n))[0] or general(r[1]))
        out.append(Flag(topic(id), FIX if any(f.must_fix for f in fs) else EXPLAIN, covers, tuple(fs), waiting))
    studied = bool(run.studies)
    out += [Flag(t, EXPECT, (), ()) for t in topics() if t.id not in found and t.filings >= COMMON and (t.stage != "class plan" or studied)]
    order = {FIX: 0, EXPLAIN: 1, EXPECT: 2}
    return tuple(sorted(out, key=lambda f: (order[f.kind], -f.topic.filings, f.topic.title)))


def objections_exhibit(flags: tuple[Flag, ...]) -> Exhibit:
    """The list as a working paper. It is for the carrier, not for the filing."""
    do = {FIX: "fix before filing", EXPLAIN: "have the reason ready", EXPECT: "check"}
    cols = [Column("topic", "Likely question", "text"), Column("kind", "What to do", "text"), Column("found", "What was found", "text"), Column("asked", "Asked in", "text"),
            Column("prevent", "How to avoid it", "text"), Column("waiting", "No reason recorded", "text")]
    rows: list[dict[str, Any]] = [{"topic": f.topic.title, "kind": "answered" if f.answered else do[f.kind], "found": f.message if f.findings else "", "asked": f.asked, "prevent": f.topic.prevent,
                                   "waiting": ", ".join(f.waiting)} for f in flags]
    return exhibit("Likely objections", "Objections to expect", cols, rows, footnotes=[f"counts are of {filings_read()} California personal auto filings with objection letters on SERFF", "a working paper, not part of the filing"])


__all__ = ["EXPECT", "EXPLAIN", "FIX", "Flag", "from_the_run", "likely_objections", "objections_exhibit"]
