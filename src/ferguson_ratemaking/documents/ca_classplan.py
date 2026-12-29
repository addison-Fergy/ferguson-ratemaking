"""A California class plan as a folder: Exhibits 4 to 10, the write-ups for Exhibits 1 and 3, and the application.

The instructions ask Exhibit 1, the Explanatory Memorandum, for the purpose of
the filing and a summary of the changes, and Exhibit 3, Data Availability, for
reasons when the insurer's own data could not be used. Numbers come from the
analysis. What only a person can say, such as why data are not available, shows
as a gap and in the list of missing items.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Mapping

from ..classplan import FREQUENCY, MANDATORY, SEVERITY, ClassPlan
from ..data.class_experience import OPEN, ClassExperience
from ..exhibits.classplan import class_plan_exhibits, relativities_exhibit
from ..exhibits.classplan_manual import Example, RateDevelopment, RatingLogic, develop_manual, rating_logic
from ..exhibits.consistency import ConsistencyReport, check_consistency
from ..exhibits.sheet import Column, Exhibit, exhibit
from ..forms import ca_class_plan
from ..forms.questions import Missing
from ..plan.book import Book
from ..plan.model import Plan
from . import excel, word
from .california import merge, missing_exhibit, notes_exhibit
from .writeup import Drafting, Gap, Writeup

SOURCES = {  # the choices on page CP-6
    "own": "the insurer's own data",
    "own and one other": "the insurer's own data and the data of one other primary source",
    "one other": "the data of one other primary source",
    "adopted": "the indicated relativities of another insurer's approved class plan",
    "department": "data published by the Department",
    "department and own": "data published by the Department and the insurer's own data",
}
ANSWERS = {  # id -> (what to ask, who, where it is found)
    "company": ("The insurer's name", "carrier", "the insurer"),
    "program": ("The name of the program", "carrier", "the insurer's last filing"),
    "purpose": ("Why the insurer is changing its class plan now, in one or two sentences", "carrier", "the insurer's management"),
    "experience": ("Which policies, claims and dates the data cover", "carrier", "whoever prepared the data"),
    "loss adjustments": ("How losses were adjusted: liability capped at the minimum limits, physical damage put on one deductible and adjusted for the vehicle, the effect of anything that is not a rating factor taken out", "carrier", "whoever prepared the data"),
    "category reasons": ("How the categories of each factor were chosen, or that they are those of the approved plan", "carrier", "the insurer's last class plan"),
    "rate filing": ("The number of the rate filing that goes with this one, or that the plan changes no premium overall", "carrier", "the rate filing"),
}
OTHER_DATA = {  # asked only when the insurer's own data were not enough
    "other source": ("Which other source the data come from, and its CDI file number", "carrier", "page CP-6 of the application"),
    "why unavailable": ("Why the insurer's own data are not available or not enough, and what comparable insurers do", "carrier", "the insurer's data and pricing teams"),
    "why suitable": ("Why the substitute data suit this insurer's book, with support for every change made to them", "us", "the actuary's judgment"),
    "alternatives": ("Which other sources could have been used, and why they were not", "us", "the actuary's judgment"),
    "collection plan": ("The plan and dates for collecting the missing data", "carrier", "the insurer's data team"),
}
CARRIER_EXHIBITS = {
    "class plan application": ("The Department's blank class plan application, to be filled in", "us", "insurance.ca.gov"),
    "class plan exhibit 2": ("Exhibit 2: rate, class plan and symbol filings of the last three years", "carrier", "the insurer's filing records"),
    "class plan exhibit 9": ("Exhibit 9: how the rate manual was developed from the relativities and base rates", "engine", "the current rating plan and the policies in force"),
    "class plan exhibit 10": ("Exhibit 10: the four rating profiles of page CP-9, worked step by step", "engine", "the current rating plan and the policies in force"),
    "class plan exhibit 11": ("Exhibit 11: good driver discount guidelines", "carrier", "the insurer's rule manual"),
    "class plan exhibit 12": ("Exhibit 12: the rate manual", "carrier", "the insurer's manual"),
    "class plan exhibit 13": ("Exhibit 13: underwriting guidelines", "carrier", "the insurer's underwriting manual"),
    "class plan exhibit 14": ("Exhibit 14: symbols and vehicle series", "carrier", "the insurer's manual or its symbol vendor"),
}
APPLICATION = {q.id for q in (*ca_class_plan.QUESTIONS, *ca_class_plan.CHOICES)}
SAME_DATA = "the same data used to perform the sequential analysis"
_LOWER = lambda s: s[:1].lower() + s[1:]


def facts(plan: ClassPlan) -> dict[str, Any]:
    out: dict[str, Any] = {"full credibility": plan.full_credibility, "factors": len(plan.factors), "coverages": len(plan.coverages)}
    if plan.good_driver_share is not None:
        out["good driver share"] = plan.good_driver_share
    for c in plan.coverages:
        first = plan.initial[c][0]
        z = [x.credibility for p in plan.initial[c] for x in p.levels if x.exposure > 0]
        out |= {f"exposures/{c}": first.exposure, f"claims/{c}": sum(x.claims for x in first.levels), f"premium effect/{c}": plan.combined[c][1] / plan.combined[c][0] - 1, f"offset/{c}": plan.offset(c),
                f"credible categories/{c}": sum(v >= 1 for v in z) / len(z), f"average credibility/{c}": sum(x.credibility * x.exposure for x in first.levels) / first.exposure}
    for w in plan.weights:
        for i, (k, v) in enumerate(zip(MANDATORY, w.mandatory())):
            out[f"weight {i + 1}/{w.coverage}"] = v
        rest = [r for r in w.rows if r.kind not in MANDATORY]
        out[f"largest optional weight/{w.coverage}"] = max((r.final for r in rest), default=0.0)
        out |= {f"correction/{r.factor}/{w.coverage}": r.correction for r in w.rows if r.correction != 1}
    for b in plan.bandings:
        out |= {f"bands/{b.kind}": len(set(b.assignment.values())), f"zip codes/{b.kind}": len(b.rows), f"zip codes moved/{b.kind}": len(b.moved), f"spread kept/{b.kind}": b.explained,
                f"full credibility/{b.kind}": b.rule.full_frequency if b.kind == FREQUENCY else b.rule.full_severity}
    return out


def _put(answers: Mapping[str, Any], table: Mapping[str, tuple], k: str, prefix: str = "") -> Any:
    return str(answers[k]) if answers.get(k) else Gap(*table[k], id=f"{prefix}{k}")


def _head(answers: Mapping[str, Any], effective: date | None) -> tuple[str, ...]:
    return (str(answers.get("company") or "[insurer]"), "Private passenger automobile" + (f", {answers['program']}" if answers.get("program") else ""), f"Proposed effective date: {effective:%B %-d, %Y}" if effective else "Proposed effective date: [to be set]")


def _summary(plan: ClassPlan, say: Mapping[str, str]) -> Exhibit:
    rows = []
    for f in plan.factors:
        r: dict[str, Any] = {"factor": f.name, "kind": f.kind}
        moves = {c: [x.selected / x.current - 1 for x in p.levels if x.exposure > 0] for c in plan.coverages for p in plan.passes[c] if p.factor == f.name}
        for c, m in moves.items():
            r[c] = "none" if max(map(abs, m)) < 5e-5 else f"{min(m):+.1%} to {max(m):+.1%}"
        rows.append(r)
    return exhibit("Class plan changes", "Range of the changes in each factor's relativities, by coverage", [Column("factor", "Factor", "text"), Column("kind", "Rating factor under the regulations", "text"), *(Column(c, say.get(c, c), "text") for c in plan.coverages)], rows,
                   footnotes=["categories with exposure only; Exhibit 6 lists every relativity", *(["for new bands, the change is from the average of today's factors for the ZIP codes in them"] if plan.bandings else [])])


def explanatory_memorandum(plan: ClassPlan, answers: Mapping[str, Any] | None = None, *, names: Mapping[str, str] | None = None, effective: date | None = None, source: str = "own", method: str = "loss residual", removed: Mapping[str, str] | None = None) -> Writeup:
    """Exhibit 1. ``removed`` names rating factors the plan drops, with the reason for each."""
    a, say = dict(answers or {}), names or {}
    _known(a, source)
    said, name = (lambda k: _put(a, ANSWERS, k)), (lambda c: say.get(c, c))
    d = Drafting("class plan exhibit 1", "Exhibit 1: Explanatory Memorandum", _head(a, effective), facts(plan))
    who = [Gap(*ANSWERS[k], id=k) for k in ("company", "program") if not a.get(k)]
    d.section("purpose", "Purpose", said("purpose"), "This filing revises the relativities of {{factors|number}} rating factors for {{coverages|number}} coverages." + (" It also builds new frequency and severity bands from ZIP code data." if plan.bandings else ""), *who)
    d.section("changes", "Summary of proposed changes", _summary(plan, say), *[f"* {_cap(k)} is no longer a rating factor. {why}" for k, why in (removed or {}).items()])
    hand = [f"* {_cap(p.factor)}, {name(c)}: some factors were chosen by hand. The reason: {_LOWER(p.by_hand)}{'' if p.by_hand.endswith('.') else '.'}" for c in plan.coverages for p in plan.initial[c] if p.by_hand]
    d.section("method", "How the relativities were set",
              f"Exhibit 4 analyzes the rating factors one at a time by the {method} method, in this order: {_join([f.name for f in plan.factors])}. Each factor is measured only on what the factors before it do not explain, and each is balanced to 1.00.",
              "Indicated relativities are weighted by credibility with the current ones. Full credibility takes {{full credibility|number}} claims in a category.",
              *(["The selected relativities are the credibility weighted ones, except where noted here:", *hand] if hand else ["The selected relativities are the credibility weighted ones throughout."]), said("category reasons"),
              Gap(f"{len(plan.thin)} categories move more than 10% on fewer than 30 claims, so one large loss may be behind them. Look at them in the notes of Exhibit 4, and cap the losses or set the factors by hand", "us", "Exhibit 4", "thin categories") if plan.thin else None)
    d.section("data", "Data", f"The analysis uses {SOURCES[source]}." + ("" if source == "own" else " Exhibit 3 gives the reasons."), said("experience"), said("loss adjustments"),
              *(f"* {name(c)}: {{{{exposures/{c}|number}}}} exposures and {{{{claims/{c}|number}}}} claims." for c in plan.coverages))
    if plan.bandings:
        lines = []
        for b in plan.bandings:
            what = "frequency" if b.kind == FREQUENCY else "severity"
            lines.append(f"* The {what} bands: {{{{zip codes/{b.kind}|number}}}} ZIP codes in {{{{bands/{b.kind}|number}}}} bands, which keep {{{{spread kept/{b.kind}|percent}}}} of the spread between ZIP codes. Full credibility takes {{{{full credibility/{b.kind}|number}}}} claims in a ZIP code.")
        source_ = plan.bandings[0].rule.complement_source or "what the ZIP code's current band shows"
        d.section("bands", "Frequency and severity bands", "Exhibit 5 compares each ZIP code's claims with what the other rating factors explain, all coverages together, and groups ZIP codes with similar results.", f"A ZIP code without enough claims of its own is weighted with {_LOWER(source_)}.", *lines,
                  Gap("Whether any ZIP code's band should be changed by hand, for one so that neighbors stay together, and why", "us", "the actuary's judgment, with Exhibit 5", "band review") if not (a.get("band review") or plan.bandings[0].rule.by_hand) else a.get("band review") or f"Some bands were set by hand. The reason: {_LOWER(plan.bandings[0].rule.reason)}")
    weights = []
    for w in plan.weights:
        weights.append(f"* {_join([name(c) for c in w.parts])}: driving safety record {{{{weight 1/{w.coverage}|number 2}}}}, annual mileage {{{{weight 2/{w.coverage}|number 2}}}}, years of driving experience {{{{weight 3/{w.coverage}|number 2}}}}, and at most {{{{largest optional weight/{w.coverage}|number 2}}}} for an optional factor.")
    bad = plan.violations
    order = "In every case the weights fall in the order the regulations require." if not bad else None
    fixes = [f"* {_cap(r.factor)}, {_join([name(c) for c in w.parts])}: each category's distance from 1.00 was multiplied by {{{{correction/{r.factor}/{w.coverage}|factor 4}}}}." for w in plan.weights for r in w.rows if r.correction != 1]
    d.section("weights", "Factor weights", "Exhibit 7 works out the weight of each rating factor from the proposed relativities.", *weights, order,
              *(["The weights the analysis gave were not in that order, so these factors were corrected:", *fixes] if fixes else []),
              *([Gap(f"The weights are out of order: {'; '.join(f'{c}, {v}' for c, vs in bad.items() for v in vs)}. Choose to temper or pump the relativities", "us", "Exhibit 7; analyze(correct=\"temper\") or \"pump\"", "weight correction")] if bad else []),
              "The weight of the driving safety record includes the good driver discount, with {{good driver share|percent}} of the exposure qualifying." if plan.good_driver_share is not None else
              Gap("The share of vehicles that get the good driver discount, whose weight belongs to the driving safety record", "carrier", "the insurer's policies in force", "good driver share"))
    d.section("premium", "Effect on premium", "Before any offset, the new relativities alone would change premium as follows. Exhibit 8 has the base rate offsets that take the effect out.",
              *(f"* {name(c)}: {{{{premium effect/{c}|percent 1+}}}}, offset by a base rate factor of {{{{offset/{c}|factor 4}}}}." for c in plan.coverages), said("rate filing"))
    return d.done()


def data_availability(plan: ClassPlan, answers: Mapping[str, Any] | None = None, *, names: Mapping[str, str] | None = None, effective: date | None = None, source: str = "own") -> Writeup:
    """Exhibit 3. With the insurer's own data for every factor, it says that it does not apply."""
    a, say = dict(answers or {}), names or {}
    _known(a, source)
    d = Drafting("class plan exhibit 3", "Exhibit 3: Data Availability", _head(a, effective), facts(plan))
    evidence = [f"* {say.get(c, c)}: {{{{claims/{c}|number}}}} claims. {{{{credible categories/{c}|percent}}}} of the categories reach full credibility, and the {plan.initial[c][0].factor} categories average {{{{average credibility/{c}|percent}}}}." for c in plan.coverages]
    if source == "own":
        d.section("applies", "Does this exhibit apply?", "The sequential analysis uses the insurer's own data for every rating factor, so no substitute data are used and this exhibit does not apply.")
        d.section("credibility", "Credibility of the insurer's data", "Where a category has too few claims for full credibility, the remaining weight goes to its current relativity, not to other data.", *evidence)
        return d.done()
    more = lambda k: _put(a, OTHER_DATA, k)
    d.section("used", "Data used", f"The sequential analysis uses {SOURCES[source]}.", more("other source"))
    d.section("reasons", "Why the insurer's own data were not used alone" if "own" in source else "Why the insurer's own data were not used", more("why unavailable"), *(["The data used have this much behind them:", *evidence] if evidence else []))
    d.section("substitute", "Why the substitute data are suitable", more("why suitable"))
    d.section("alternatives", "Other sources considered", more("alternatives"))
    d.section("plan", "Plan for collecting the data", more("collection plan"))
    return d.done()


def _known(answers: Mapping[str, Any], source: str) -> None:
    if source not in SOURCES:
        raise ValueError(f"unknown data source '{source}'; page CP-6 offers {', '.join(SOURCES)}")
    odd = sorted(set(answers) - set(ANSWERS) - set(OTHER_DATA) - APPLICATION - {"band review"})
    if odd:
        raise KeyError(f"the class plan has no place for {', '.join(odd)}")


_cap = lambda s: s[:1].upper() + s[1:]


def _join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


@dataclass(frozen=True)
class ClassPlanFiling:
    plan: ClassPlan
    memorandum: Writeup  # Exhibit 1
    availability: Writeup  # Exhibit 3
    exhibits: tuple[Exhibit, ...]  # Exhibits 4 to 10
    missing: tuple[Missing, ...]
    header: str
    application: ca_class_plan.Application | None = None
    development: RateDevelopment | None = None  # Exhibit 9, with the proposed rating plan
    logic: RatingLogic | None = None  # Exhibit 10
    notes: tuple[str, ...] = ()  # what to look at before the filing goes out

    def check(self) -> ConsistencyReport:
        """Every number in the write-ups and exhibits against the analysis."""
        return check_consistency([*self.exhibits, self.memorandum.statements, self.availability.statements], facts(self.plan) | dict(self.development.facts if self.development else {}) | dict(self.logic.facts if self.logic else {}))

    def missing_exhibit(self) -> Exhibit:
        return missing_exhibit(self.missing)

    def write(self, folder: str | Path, *, pdfs: bool = False) -> tuple[Path, ...]:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        out = [excel.write(folder / "0 What is still missing.xlsx", [self.missing_exhibit(), *([notes_exhibit({"Class plan": self.notes})] if self.notes else [])], title="What is still missing", header=self.header, contents=False),
               word.write(folder / "Exhibit 1 Explanatory Memorandum.docx", self.memorandum), word.write(folder / "Exhibit 3 Data Availability.docx", self.availability)]
        titles = {4: "Sequential Analysis", 5: "Frequency and Severity Bands", 6: "Relativities for Each Rating Factor", 7: "Factor Weights", 8: "Revenue Neutral", 9: "Development of Rate Manual", 10: "Rating Logic"}
        if self.application:
            out.insert(1, self.application.save(folder / "Class Plan Application.xls"))
        for n, title in titles.items():
            mine = [e for e in self.exhibits if re.match(rf"Class plan exhibit {n}\b", e.id)]
            if mine:
                out.append(excel.write(folder / f"Exhibit {n} {title}.xlsx", mine, title=f"Exhibit {n}: {title}", header=self.header))
        if pdfs:  # the application is made into a PDF in Excel, where its check boxes print as they should
            out += [word.pdf(p) for p in out if not p.name.startswith("0 ") and p.suffix != ".xls"]
        return tuple(out)


def prepare_class_plan(plan: ClassPlan, answers: Mapping[str, Any] | None = None, *, names: Mapping[str, str] | None = None, effective: date | None = None, source: str = "own", method: str = "loss residual",
                       removed: Mapping[str, str] | None = None, changes: Mapping[str, float] | None = None, weight_source: str = SAME_DATA, weight_exposures: Mapping | None = None,
                       experience: ClassExperience | None = None, current: Plan | None = None, book: Book | None = None, examples: Mapping[int, Example] | None = None, term_months: int | None = None, good_driver: str = "good driver",
                       blank: str | Path | None = None, weights_from: str = "", kind: str = "revision", form_coverages: Mapping[str, str] | None = None) -> ClassPlanFiling:
    """Exhibits, write-ups, the application and what is still missing.

    ``answers`` takes the ids of ``ANSWERS``, ``OTHER_DATA`` and the questions
    of ``forms.ca_class_plan``. ``changes`` and ``weight_exposures`` are those
    given to ``analyze``. ``experience`` describes the data for Exhibit 1.
    ``current``, the rating plan, and ``book``, the policies in force, give
    Exhibit 9. With them, ``examples`` of page CP-9 as the carrier rates them
    give Exhibit 10. ``blank`` is the Department's application, to be filled in.
    """
    a = {**(experience.answers(names) if experience else {}), **(answers or {})}
    if (current is None) != (book is None):
        raise ValueError("Exhibits 9 and 10 need both the current rating plan and the policies in force")
    if examples and current is None:
        raise ValueError("the examples of page CP-9 need the current rating plan and the policies in force")
    memo = explanatory_memorandum(plan, a, names=names, effective=effective, source=source, method=method, removed=removed)
    other = data_availability(plan, a, names=names, effective=effective, source=source)
    exhibits = class_plan_exhibits(plan, method=method, names=names, weight_source=weight_source, weight_exposures=weight_exposures, changes=changes)
    if not plan.bandings:  # page CP-7 asks for the bands' factors in Exhibit 5 even when no ZIP code moves
        exhibits = (*exhibits, *(replace(e, id=f"Class plan exhibit 5, {f.name}", title=e.title.replace("Exhibit 6", "Exhibit 5"), footnotes=(*e.footnotes, "the ZIP codes of each band are those of the approved class plan"))
                                 for f in plan.factors if f.kind in (FREQUENCY, SEVERITY) for e in [relativities_exhibit(plan, f.name, names)]))
    development = logic = application = None
    have, more, notes = set(), [], []
    if current is not None and book is not None:
        development = develop_manual(plan, current, book, changes, names=names)
        logic = rating_logic(current, development.proposed, examples, term_months=term_months, good_driver=good_driver, names=names)
        exhibits = (*exhibits, *development.exhibits, *logic.exhibits)
        have |= {"class plan exhibit 9", "class plan exhibit 10"}
        more += logic.missing
        notes += [f"Exhibit 10: {p}" for p in logic.problems]
    if blank is not None:
        if not weights_from:
            weights_from = "analysis" if weight_source == SAME_DATA else "department file" if "10,000" in weight_source else "own vehicles"
        application = ca_class_plan.fill(blank, plan, {k: v for k, v in a.items() if k in APPLICATION}, development=development, logic=logic, book=book, source=source, method=method, weights_from=weights_from, kind=kind, coverages=form_coverages)
        have.add("class plan application")
        more += application.missing
        notes += application.notes
    if experience:
        more += [Missing("Class plan data", f"{OPEN[k].capitalize()}, for {_join([(names or {}).get(c, c) for c in cs])}", "us", "the adjustments given to build_experience", f"data adjustment/{k}") for k, cs in experience.open.items()]
        notes += [f"class plan data: {f.message}" for f in experience.findings]
    missing = [Missing("Class plan checklist", *what, f"checklist/{k}") for k, what in CARRIER_EXHIBITS.items() if k not in have]
    if source == "adopted":
        missing.append(Missing("Class plan checklist", "Exhibit 15: a copy of the adopted plan's sequential analysis", "carrier", "the other insurer's approved filing", "checklist/class plan exhibit 15"))
    header = f"{a.get('company') or '[insurer]'}, private passenger automobile class plan" + (f", effective {effective:%B %-d, %Y}" if effective else "")
    return ClassPlanFiling(plan, memo, other, exhibits, merge([*missing, *more, *memo.missing, *other.missing]), header, application, development, logic, tuple(notes))


__all__ = ["ANSWERS", "ClassPlanFiling", "OTHER_DATA", "SOURCES", "data_availability", "explanatory_memorandum", "facts", "prepare_class_plan"]
