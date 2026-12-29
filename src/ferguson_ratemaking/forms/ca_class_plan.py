"""California's Private Passenger Auto Class Plan Application, pages CP-1 to CP-10, edition of February 1, 2019.

The analysis answers the rating factors (CP-5), the method (CP-6), the bands
(CP-7) and the weights (CP-8). Pricing the policies in force and the state's
examples answers CP-9 and CP-10. Facts about the insurer are questions, and
one without an answer stays blank and is listed as missing. Nobody but the
insurer can sign page CP-1, so the signature is never filled in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..classplan import MANDATORY, ClassPlan
from ..exhibits.classplan_manual import RateDevelopment, RatingLogic
from ..plan.book import Book, rate_book
from ..plan.model import Calculation, Plan
from .old_excel import OldForm, changes
from .questions import Missing, Question, check_answers, write_answers
from .workbook import Difference, FormError

TITLE = "Class Plan Application"
SIGNATURE = Missing(TITLE, "The signature, date and telephone number on page CP-1. The application is sworn under penalty of perjury", "carrier", "an officer of the insurer", "application signature")
LANDMARKS = {
    ("CP1", "A27"): "Company Name", ("CP1", "A13"): "Latest applicable CDI File No", ("CP1", "A49"): "Mailing Address", ("CP2", "A10"): "Company Name", ("CP3", "B22"): "Revision to Existing Class Plan",
    ("CP3", "C28"): "Change in zip code", ("CP4", "B33"): "Exhibit 10", ("CP4", "B42"): "Programs", ("CP5", "B12"): "Driver Safety Record", ("CP5", "B31"): "Relative Claims Severity", ("CP5", "U11"): "Coll",
    ("CP6", "D10"): "The Insurer's own data", ("CP6", "I38"): "Prior Relativities", ("CP7", "B40"): "5. Provide an explanation", ("CP8a", "C7"): "Coverage: Bodily Injury", ("CP8b", "G7"): "Coverage: UM",
    ("CP8c", "G7"): "Coverage: Collision", ("CP8c", "A29"): "Relative Claims Severity", ("CP9", "A15"): "Example 4", ("CP9", "A56"): "Company assumptions", ("CP10", "B11"): "-50% or more", ("CP10", "B22"): "0% to +5%", ("CP10", "B32"): "+50% or more",
}
FACTOR_ROWS = {  # rating factor -> its row on page CP-5; two higher on CP-8
    **{k: 12 + i for i, k in enumerate(MANDATORY)}, "type of vehicle": 16, "vehicle performance": 17, "type of use of vehicle": 18, "percent use": 19, "multi-car households": 20, "academic standing": 21, "driver training": 22,
    "vehicle characteristics": 23, "persistency": 26, "non-smoker": 27, "secondary driver characteristics": 28, "multi-policy": 29, "relative claims frequency": 30, "relative claims severity": 31,
}
COVERAGES = ("BI", "PD", "MED", "UMBI", "UMPD", "Comp", "Coll")  # the columns of page CP-5
KNOWN_AS = {"bi": "BI", "bodily injury": "BI", "pd": "PD", "property damage": "PD", "mp": "MED", "med": "MED", "medpay": "MED", "med pay": "MED", "medical payments": "MED", "um": "UMBI", "umbi": "UMBI", "uninsured motorists": "UMBI",
            "umpd": "UMPD", "comp": "Comp", "comprehensive": "Comp", "coll": "Coll", "collision": "Coll"}
WEIGHT_PAGES = {"BI": ("CP8a", "CDE"), "PD": ("CP8a", "GHI"), "MED": ("CP8b", "CDE"), "UMBI": ("CP8b", "GHI"), "UMPD": ("CP8b", "GHI"), "Comp": ("CP8c", "CDE"), "Coll": ("CP8c", "GHI")}
SOURCE_BOXES = {"CP8a": ((1, 4), (2, 5), (3, 6)), "CP8b": ((1, 2), (3, 4), (5, 6)), "CP8c": ((1, 5), (3, 6), (4, 7))}  # own vehicles, analysis data, state file: (yes, no)
DATA_BOXES = {"own": 1, "own and one other": 6, "one other": 7, "adopted": 8}
METHOD_BOXES = {"loss residual": 11, "prior relativities": 12}
IMPACT_COLUMNS = {"BI": "C", "PD": "D", "UMBI": "E", "UMPD": "E", "MED": "F", "Coll": "G", "Comp": "H"}
ASSUMPTION_BOXES = {1: (3, 4), 2: (9, 10), 3: (5, 6), 4: (7, 8)}
VEHICLE_BOXES = {"private passenger auto": 2, "motorcycle": 1, "classic and collector auto": 3, "other": 4}
SEND_BOXES = {"SERFF": 1, "CD": 2, "paper": 3}
TYPE_BOXES = {"new program": 5, "revision": 6}
OURS = (1, 3, 4, 5, 6, 7, 8, 9, 10)  # exhibits this package drafts
WEIGHTS_FROM = ("own vehicles", "analysis", "department file")
_NAIC = "the insurer's annual statement"


def _q(id: str, asks: str, sheet: str, cell: str, source: str = "the insurer", kind: str = "text", who: str = "carrier", **k: Any) -> Question:
    return Question(id, asks, who, source, sheet, ((cell,),), kind, **k)


QUESTIONS = (
    _q("our file number", "Our own file number", "CP1", "B7", "the person preparing the filing", who="us"),
    _q("latest class plan file number", "The Department's file number of the latest class plan filing for this program", "CP1", "E13", "the insurer's last filing"),
    _q("company", "The insurer's name", "CP1", "C27"),
    _q("group name", "The name of the insurer's group", "CP1", "I27", needed=False),
    _q("naic company code", "The insurer's NAIC company code", "CP1", "C29", _NAIC, "number"),
    _q("naic group code", "The NAIC group code", "CP1", "I29", _NAIC, "number"),
    _q("state of organization", "The state the insurer is organized in", "CP1", "E31", _NAIC),
    _q("program", "The name of the program", "CP1", "D36", "the insurer's last filing"),
    _q("home office", "The insurer's home office", "CP1", "C38", _NAIC),
    _q("california office", "The insurer's main administrative office in California", "CP1", "E40"),
    _q("contact", "The contact person's name and title", "CP1", "D43"),
    _q("phone", "A toll free phone number", "CP1", "C45"),
    _q("fax", "A fax number", "CP1", "I45", needed=False),
    _q("email", "The contact person's email address", "CP1", "D47", needed=False),
    _q("mailing address", "The insurer's mailing address", "CP1", "C49"),
)
CHOICES = (  # answers that become a tick or a list
    Question("sent by", "How the filing is sent: SERFF, CD or paper", "us", "the person preparing the filing", kind="choice", cells=(("",),), choices=tuple(SEND_BOXES)),
    Question("vehicles", "Which vehicles the program insures: private passenger auto, motorcycle, classic and collector auto, other", "carrier", "the insurer's underwriting manual"),
    Question("group companies", "For a group filing, each company's name and NAIC code, in alphabetical order", "carrier", _NAIC, needed=False),
    Question("programs", "Every approved class plan of the insurer or its group, with its latest CDI file number", "carrier", "the insurer's filing records"),
    Question("attached exhibits", "Which of Exhibits 2 and 11 to 15 the insurer has supplied, by number", "carrier", "the class plan checklist", needed=False),
    Question("vehicles as of", "The date of the policies in force that the factor weights use", "carrier", "whoever prepared the data", needed=False),
    Question("band source", "The data sources behind the frequency and severity bands", "carrier", "whoever prepared the data", needed=False),
    Question("other source name", "The name of the other data source, or of the insurer whose plan is adopted", "carrier", "the insurer's data team", needed=False),
    Question("other source file number", "Its CDI file number", "carrier", "the insurer's data team", needed=False),
    Question("adopted plan changes", "What differs from the adopted plan; a blank text for nothing", "carrier", "the insurer's pricing team", needed=False),
)


@dataclass
class Application:
    """The filled form, what it still needs, and how it was filled where the form leaves room for doubt."""

    form: OldForm
    blank: OldForm
    missing: tuple[Missing, ...]
    notes: tuple[str, ...]
    impact: Mapping[str, tuple[float, ...]] = field(default_factory=dict)  # page CP-10: column -> share by row

    def altered(self) -> tuple[Difference, ...]:
        return changes(self.blank, self.form)

    def save(self, path: str | Path) -> Path:
        bad = self.altered()
        if bad:
            raise FormError(f"{TITLE}: {bad[0].sheet} {bad[0].cell} {bad[0].what}; a state's form may only be filled in")
        return self.form.save(path)


def columns_for(coverages: Sequence[str], given: Mapping[str, str] | None = None) -> dict[str, str]:
    """The form's coverage column for each coverage of the plan."""
    out = {}
    for c in coverages:
        to = (given or {}).get(c) or KNOWN_AS.get(c.lower().strip())
        if to not in COVERAGES:
            raise ValueError(f"say which column of the application is for coverage '{c}': {', '.join(COVERAGES)}")
        out[c] = to
    return out


def bucket(change: float) -> int:
    """The row of page CP-10 for a change in premium. A change on a line between two rows goes to the larger one; none at all is in "0% to +5%"."""
    n = min(math.floor(abs(change) / 0.05 + 1e-7), 10)
    return 22 + n if change > -1e-9 else 21 - n


def market_impact(current: Plan, proposed: Plan, book: Book, columns: Mapping[str, str]) -> tuple[dict[str, tuple[float, ...]], int, str]:
    """Page CP-10: by column, the share of vehicles in each row from 11 to 32; how many were counted; and the record counted.

    The last column is the share of today's premium that belongs to vehicles whose total premium changes by that much.
    """
    if current.coverage_premium is None or proposed.coverage_premium is None:
        raise ValueError("page CP-10 needs premiums by coverage, and the plan does not name a coverage_premium")
    now, new = rate_book(current, book), rate_book(proposed, book)
    level = next(c.level for c in current.calculations if isinstance(c, Calculation) and c.name == current.coverage_premium)
    get = lambda r, p, c: np.array([math.nan if v is None else float(v) for v in r.result(p.coverage_premium, c)])
    a, b = ({c: get(r, p, c) for c in columns} for r, p in ((now, current), (new, proposed)))
    ok = np.logical_and.reduce([~np.isnan(x) for x in (*a.values(), *b.values())])
    out: dict[str, tuple[float, ...]] = {}

    def shares(x: np.ndarray, y: np.ndarray, by_premium: bool = False) -> tuple[float, ...]:
        mine = ok & (x > 0) & (y > 0)
        total = np.zeros(22)
        np.add.at(total, [bucket(v) - 11 for v in y[mine] / x[mine] - 1], x[mine] if by_premium else 1.0)
        return tuple(total / total.sum()) if total.sum() else ()

    for letter in dict.fromkeys(IMPACT_COLUMNS[f] for f in columns.values()):
        cs = [c for c, f in columns.items() if IMPACT_COLUMNS[f] == letter]
        out[letter] = shares(sum(a[c] for c in cs), sum(b[c] for c in cs))
    out["I"] = shares(sum(a.values()), sum(b.values()), True)
    return {k: v for k, v in out.items() if v}, int(ok.sum()), level


def fill(blank: str | Path, plan: ClassPlan, answers: Mapping[str, Any] | None = None, *, development: RateDevelopment | None = None, logic: RatingLogic | None = None, book: Book | None = None, source: str = "own", method: str = "loss residual",
         weights_from: str = "analysis", kind: str = "revision", coverages: Mapping[str, str] | None = None) -> Application:
    """Fill in the application.

    ``development`` and ``logic`` are Exhibits 9 and 10; ``book`` is the
    policies in force. ``coverages`` maps the plan's coverages to the form's
    columns where their names do not say it. ``answers`` takes the ids of
    ``QUESTIONS`` and ``CHOICES``.
    """
    a = {k: v for k, v in (answers or {}).items() if v is not None}
    check_answers(a, QUESTIONS, CHOICES)
    if kind not in TYPE_BOXES:
        raise ValueError(f"this fills applications for a {' or a '.join(TYPE_BOXES)}, not '{kind}'")
    if weights_from not in WEIGHTS_FROM:
        raise ValueError(f"page CP-8 allows weights from {', '.join(WEIGHTS_FROM)}, not '{weights_from}'")
    form, clean = OldForm.read(blank), OldForm.read(blank)
    form.expect(LANDMARKS)
    notes: list[str] = []
    missing = [*write_answers(form, QUESTIONS, a, TITLE), SIGNATURE]
    missing += [Missing(TITLE, q.asks, q.who, q.source, q.id) for q in CHOICES if q.needed and q.id not in a]
    if a.get("company"):
        for s in form.sheets[1:]:
            form.store(s, "G1", str(a["company"]))
    every = tuple(development.current.coverages) if development else plan.coverages
    column = columns_for(every, coverages)
    if any(f == "UMBI" and c.lower().strip() != "umbi" for c, f in column.items() if c in plan.coverages) and "UMPD" not in column.values():
        notes.append("the plan has one uninsured motorists coverage; page CP-5 shows it under UMBI. Tick UMPD too if it covers property damage")
    _first_pages(form, a, development, logic, plan, kind)
    for f in plan.factors:
        for c in f.current:
            if c in plan.coverages:
                form.tick("CP5", 7 * (FACTOR_ROWS[f.kind] - 12) + COVERAGES.index(column[c]) + 1, f"{f.name}, {c}")
    if development:
        used = {n for f in plan.factors for n in f.tables.values()} | set(development.current.base_tables)
        rest = {t.name.removeprefix(f"{c} ") for t in development.current.tables if t.name not in used for c in every if t.name.startswith(f"{c} ")} | {t.name for t in development.current.tables if t.name not in used and not any(t.name.startswith(f"{c} ") for c in every)}
        if rest:
            notes.append(f"the manual also has tables the class plan does not analyze, and page CP-5 does not count them: {', '.join(sorted(rest))}. Any that is a rating factor, and not a limit, a deductible or the good driver discount, belongs in the analysis")
    _data_pages(form, a, plan, source, method, missing)
    _weights(form, plan, column, weights_from, a, missing, notes)
    if logic:
        _examples(form, logic)
    else:
        missing.append(Missing(TITLE, "Page CP-9: the premiums of the state's four examples", "engine", "Exhibit 10", "application page CP-9"))
    shown: dict[str, tuple[float, ...]] = {}
    if development and book is not None:
        shown, count, level = market_impact(development.current, development.proposed, book, column)
        for letter, shares in shown.items():
            for i, v in enumerate(shares):
                form.put("CP10", f"{letter}{11 + i}", v, "share by size of change")
            form.store("CP10", f"{letter}33", math.fsum(shares))
        notes.append(f"page CP-10 counts {count:,} {level} records in force. The column for total premium shows the share of today's premium paid for vehicles whose total premium changes by that much; the form does not say how it is to be read")
        if any(development.changes.values()):
            notes.append("page CP-10 shows the class plan and the rate change together, before any cap on renewals")
    else:
        missing.append(Missing(TITLE, "Page CP-10: the share of vehicles by size of premium change", "engine", "the policies in force and both rate manuals", "application page CP-10"))
    return Application(form, clean, tuple(missing), tuple(notes), shown)


def _names(v: Any) -> tuple[str, ...]:
    return (v,) if isinstance(v, str) else tuple(v)


def _first_pages(form: OldForm, a: Mapping[str, Any], development: RateDevelopment | None, logic: RatingLogic | None, plan: ClassPlan, kind: str) -> None:
    group = a.get("group companies") or ()
    if "sent by" in a:
        if a["sent by"] not in SEND_BOXES:
            raise ValueError(f"sent by: {a['sent by']!r} is not one of {', '.join(SEND_BOXES)}")
        form.tick("CP1", SEND_BOXES[a["sent by"]], "how the filing is sent")
    form.tick("CP1", 4 if group else 5, "group data")
    if {"BI", "PD"} & {KNOWN_AS.get(c.lower(), c) for c in plan.coverages}:
        form.tick("CP1", 6, "auto liability")
    if {"Comp", "Coll"} & {KNOWN_AS.get(c.lower(), c) for c in plan.coverages}:
        form.tick("CP1", 7, "auto physical damage")
    if len(group) > 10:
        raise ValueError("page CP-2 has room for 10 companies; copy the page for the rest")
    for i, (name, code) in enumerate(group):
        row = 54 if i == 9 else 10 + 5 * i
        form.put("CP2", f"C{row}", name, "company name")
        form.put("CP2", f"E{row + 2}", code, "NAIC company code")
    for v in _names(a.get("vehicles", ())):
        if v not in VEHICLE_BOXES:
            raise ValueError(f"vehicles: {v!r} is not one of {', '.join(VEHICLE_BOXES)}")
        form.tick("CP3", VEHICLE_BOXES[v], v)
    form.tick("CP3", TYPE_BOXES[kind], "purpose of the filing")
    if kind == "revision":
        if development and any(development.changes.values()):
            form.tick("CP3", 7, "a rate change is filed with it")
        if any(b.moved for b in plan.bandings):
            form.tick("CP3", 8, "ZIP codes change band")
    for page in range(1, 11):
        if page != 2 or group:
            form.tick("CP4", page, f"page CP-{page}")
    have = set(OURS) - (set() if development else {9}) - (set() if logic else {10}) - (set() if any(f.kind.startswith("relative claims") for f in plan.factors) else {5})
    given = {int(n) for n in a.get("attached exhibits", ())}
    if given - {2, *range(11, 16)}:
        raise ValueError("attached exhibits: the insurer supplies Exhibits 2 and 11 to 15")
    for n in sorted(have | given):
        form.tick("CP4", 10 + n, f"Exhibit {n}")
    programs = a.get("programs", ())
    if len(programs) > 5:
        raise ValueError("page CP-4 has room for 5 programs")
    for i, (name, number) in enumerate(programs):
        form.put("CP4", f"B{43 + i}", name, "program")
        form.put("CP4", f"G{43 + i}", number, "latest file number")


def _data_pages(form: OldForm, a: Mapping[str, Any], plan: ClassPlan, source: str, method: str, missing: list[Missing]) -> None:
    if source in DATA_BOXES:
        form.tick("CP6", DATA_BOXES[source], "data source")
    else:  # the form has no box beside the last two
        form.put("CP6", {"department": "C33", "department and own": "C35"}[source], "X", "data source")
    form.tick("CP6", METHOD_BOXES[method], "method")
    where = {"own and one other": ("", "H14"), "one other": ("I17", "H18"), "adopted": ("F22", "I23"), "department": ("G36", ""), "department and own": ("G36", "")}.get(source)
    if where:
        name, number = a.get("other source name"), a.get("other source file number")
        if name and source == "own and one other":
            form.put("CP6", "D15", name, "other data source")
        elif name:
            form.put("CP6", where[0], name, "other data source")
        if number and where[1]:
            form.put("CP6", where[1], number, "its file number")
        for q in CHOICES:
            if q.id not in a and (q.id == "other source name" or q.id == "other source file number" and where[1] or q.id == "adopted plan changes" and source == "adopted"):
                missing.append(Missing(TITLE, q.asks, q.who, q.source, q.id))
    if source == "adopted" and "adopted plan changes" in a:
        said = str(a["adopted plan changes"]).strip()
        form.tick("CP6", 9 if said else 10, "changes to the adopted plan")
        if said:
            _lines(form, "CP6", "D", range(26, 31), said, "changes to the adopted plan")
    banded = [f for f in plan.factors if f.kind.startswith("relative claims")]
    if plan.bandings:
        for box, what in ((1, "data sources"), (2, "how the bands were built is in Exhibit 5"), (3, "the bands' factors are in Exhibit 5")):
            form.tick("CP7", box, what)
        if any(b.moved for b in plan.bandings):
            form.tick("CP7", 4, "ZIP codes change band; Exhibit 5 lists them")
        other = plan.bandings[0].rule.complement_source
        _lines(form, "CP7", "B", range(12, 16), a.get("band source") or "The insurer's own policies and claims by ZIP code, the data of the sequential analysis." + (f" Complement of credibility: {other}" if other else ""), "data sources of the bands")
    elif banded:
        form.tick("CP7", 3, "the bands' factors are in Exhibit 5")
        form.tick("CP7", 5, "no band changes")
        _lines(form, "CP7", "B", range(41, 46), "The ZIP codes of each frequency and severity band are those of the approved class plan and do not change. Only the factors of the bands are revised; Exhibit 5 lists them.", "why the rest of the page does not apply")
    else:
        form.tick("CP7", 5, "no bands")
        _lines(form, "CP7", "B", range(41, 46), "The class plan does not use frequency or severity bands.", "why the page does not apply")


def _lines(form: OldForm, sheet: str, column: str, rows: range, text: str, meaning: str, width: int = 85) -> None:
    """A text over the ruled lines of the form."""
    import textwrap

    lines = textwrap.wrap(text, width)
    if len(lines) > len(rows):
        lines = [*lines[: len(rows) - 1], " ".join(lines[len(rows) - 1 :])]
    for r, line in zip(rows, lines):
        form.put(sheet, f"{column}{r}", line, meaning)


def _weights(form: OldForm, plan: ClassPlan, column: Mapping[str, str], weights_from: str, a: Mapping[str, Any], missing: list[Missing], notes: list[str]) -> None:
    pages: dict[str, set[str]] = {}
    done: set[tuple[str, str]] = set()
    combined = {"CP8a": False, "CP8c": False}
    for w in plan.weights:
        forms = {column[c] for c in w.parts}
        if len(forms) > 1 and forms not in ({"BI", "PD"}, {"Comp", "Coll"}, {"UMBI", "UMPD"}):
            raise ValueError(f"page CP-8 lets BI be combined with PD and comprehensive with collision, not {w.coverage}")
        lead = next(f for f in COVERAGES if f in forms)
        page, letters = WEIGHT_PAGES[lead]
        if (page, letters) in done:
            notes.append(f"page CP-8 has one column for uninsured motorists; the weights of {w.coverage} are in Exhibit 7 only")
            continue
        done.add((page, letters))
        pages.setdefault(page, set()).update(forms)
        if len(forms) > 1 and page in combined:
            combined[page] = True
        first, last = w.mandatory("initial"), w.mandatory()
        rows = {k: (first[i], last[i], [r.correction for r in w.rows if r.kind == k]) for i, k in enumerate(MANDATORY)}
        for r in w.rows:
            if r.kind not in MANDATORY:
                x = rows.get(r.kind, (0.0, 0.0, []))
                rows[r.kind] = (x[0] + r.initial, x[1] + r.final, [*x[2], r.correction])
        for k, (start, end, corrections) in rows.items():
            row = FACTOR_ROWS[k] - 2
            form.put(page, f"{letters[0]}{row}", round(start, 2), f"initial weight, {w.coverage}")
            if any(c != 1 for c in corrections):
                form.put(page, f"{letters[1]}{row}", round(corrections[0] if len(corrections) == 1 else end / start, 4), f"correction, {w.coverage}")
                if len(corrections) > 1:
                    notes.append(f"{w.coverage}, {k}: several factors share the row, so the correction shown is the final weight over the initial one; Exhibit 7 has each factor's own")
            form.put(page, f"{letters[2]}{row}", round(end, 2), f"final weight, {w.coverage}")
        if w.violations():
            missing.append(Missing(TITLE, f"Factor weights in the order the regulations require for {w.coverage}", "us", "Exhibit 7", f"weight order/{w.coverage}"))
    if plan.good_driver_share is not None:
        notes.append("on page CP-8 the weight of the driving safety record includes the good driver discount")
    chosen = WEIGHTS_FROM.index(weights_from)
    for page in pages:
        for i, (yes, no) in enumerate(SOURCE_BOXES[page]):
            form.tick(page, yes if i == chosen else no, WEIGHTS_FROM[i])
        if weights_from == "own vehicles" and "vehicles as of" in a:
            when = a["vehicles as of"]
            form.put(page, "E35", f"{when:%B} {when.day}, {when.year}" if isinstance(when, date) else str(when), "date of the vehicles")
    if weights_from == "own vehicles" and "vehicles as of" not in a:
        q = next(q for q in CHOICES if q.id == "vehicles as of")
        missing.append(Missing(TITLE, q.asks, q.who, q.source, q.id))
    if "CP8a" in pages:
        form.tick("CP8a", 7 if combined["CP8a"] else 8, "BI and PD combined")
    if "CP8c" in pages:  # no boxes here, only the headings YES and NO above
        form.put("CP8c", "H39" if combined["CP8c"] else "J39", "X", "comprehensive and collision combined")


def _examples(form: OldForm, logic: RatingLogic) -> None:
    for n in range(1, 5):
        x = logic.examples.get(n)
        if n in logic.premiums:
            for letter, v in zip("BD", logic.premiums[n]):
                form.put("CP9", f"{letter}{11 + n}", round(v, 2), f"premium of example {n}")
        elif x is not None and x.not_applicable:
            for letter in "BD":
                form.put("CP9", f"{letter}{11 + n}", "n/a", f"example {n} does not apply")
        if n in logic.premiums or (x is not None and x.not_applicable):
            yes, no = ASSUMPTION_BOXES[n]
            form.tick("CP9", yes if x is not None and (x.assumptions or x.not_applicable) else no, f"assumptions for example {n}")
    if logic.term_months:
        form.tick("CP9", 1 if logic.term_months == 6 else 2, "premium term")


__all__ = ["Application", "CHOICES", "COVERAGES", "QUESTIONS", "bucket", "columns_for", "fill", "market_impact"]
