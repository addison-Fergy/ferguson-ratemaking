"""California's Prior Approval Rate Application, and the Stacked Rate Change Template.

The application is mostly facts about the insurer, so most of it is questions.
The engine supplies the effective date, the impact page and the premium by year.
Page 3 of the form works out which documents this filing needs from its own
rules; ``checklist`` reads that list, and ``fill`` ticks what is attached and
reports the rest as missing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..run.filing import FilingRun
from .questions import Filled, Missing, Question, check_answers, write_answers
from .workbook import Form, FormError, at

TITLE = "Prior Approval Rate Application"
STACKED = "Stacked Rate Change Template"
GENERAL, TYPE, IMPACT, RECONCILE, PROGRAM, STATUTORY, FEES, FORMS, RULES = (
    "1.General", "3.Filing Type and Checklist", "4.Proposed Impact", "5.Reconciliation", "6.Program Detail", "7.Statutory Data", "8.Miscellaneous Fees", "9.Forms", "10.Rules",
)
MOST = 10
LANDMARKS = {
    (GENERAL, "A45"): "Company Name", (GENERAL, "A48"): "NAIC Company Code", (GENERAL, "A62"): "Mailing Address", (TYPE, "A8"): "3.    Is this a Rate filing", (TYPE, "C70"): "Rating Samples",
    (IMPACT, "C11"): "Indicated % Change", (IMPACT, "E11"): "Adjusted Earned Premium", (RECONCILE, "A20"): "Statutory Page 14", (PROGRAM, "B15"): "Total - All Programs",
    (STATUTORY, "B31"): "(f) other expenses", (FEES, "A20"): "SR-22", (FEES, "A29"): "Installment Finance Charge",
}
YES = ("Y", "N")
FEE_ROWS = {
    "fixed expense fee": 12, "policy fee": 13, "installment fee": 14, "endorsement fee": 15, "inspection fee": 16, "cancellation fee": 17, "reinstatement fee": 18, "late fee": 19, "sr-22": 20,
    "installment finance charge": 29, "non-sufficient funds fee": 30, "membership dues": 31, "premium finance revenues": 32,
}
_carrier = lambda id, asks, cell, source, **k: Question(id, asks, "carrier", source, GENERAL, ((cell,),), "text", **k)
_NAIC = "the insurer's annual statement"
_THREE = lambda first: tuple(tuple(at(c, r) for c in "CDEG") for r in range(first, first + 3))
STATUTORY_LINES = {
    10: "claims outstanding at the beginning of the year", 11: "claims during the year", 12: "claims closed during the year", 14: "unearned premium", 15: "claims paid, in dollars", 16: "net case reserves",
    17: "net reserves for claims not yet reported", 18: "incurred loss ratio with claims not yet reported", 19: "net investment gain and other income of the line", 21: "policies in force on the last day",
    22: "policies canceled", 23: "policies non-renewed", 24: "net underwriting gain", 26: "commissions and brokerage", 27: "other acquisition costs", 28: "general office expenses",
    29: "taxes, licenses and fees", 30: "loss adjustment expense", 31: "other expenses",
}
QUESTIONS = (
    Question("prepared by", "Who completed the forms", "us", "the person preparing the filing", GENERAL, (("B7",),), "text"),
    Question("date completed", "The date the forms were completed", "us", "the person preparing the filing", GENERAL, (("E7",),), "date"),
    Question("file number", "Our own file number, up to 15 characters", "us", "the person preparing the filing", GENERAL, (("B9",),), "text"),
    _carrier("subline", "The subline as filed before", "B32", "the insurer's last filing"),
    _carrier("program", "The name of the program", "B34", "the insurer's last filing"),
    _carrier("latest file number", "The Department's file number of the latest filing for this program", "C37", "the insurer's last filing"),
    _carrier("company", "The insurer's name", "B45", "the insurer"),
    _carrier("group name", "The name of the insurer's group", "B46", "the insurer", needed=False),
    Question("naic company code", "The insurer's NAIC company code", "carrier", _NAIC, GENERAL, (("B48",),), "number"),
    Question("naic group code", "The NAIC group code", "carrier", _NAIC, GENERAL, (("B49",),), "number"),
    Question("group company code", "The group company code", "carrier", _NAIC, GENERAL, (("B50",),), "number"),
    _carrier("state of organization", "The state the insurer is organized in", "C52", _NAIC),
    _carrier("home office", "The insurer's home office", "B54", _NAIC),
    _carrier("contact", "The contact person's name and title", "B56", "the insurer"),
    _carrier("phone", "A toll free phone number", "B58", "the insurer"),
    _carrier("fax", "A fax number", "G58", "the insurer", needed=False),
    _carrier("email", "The contact person's email address", "B60", "the insurer"),
    _carrier("mailing address", "The insurer's mailing address", "B62", "the insurer"),
    Question("new or changed rules", "Whether the filing changes rating rules or eligibility guidelines: Y or N", "carrier", "the rule manual", TYPE, (("E9",),), "choice", YES),
    Question("rules change rates", "Whether the rule changes have a rate impact: Y or N", "carrier", "the rule manual", TYPE, (("E10",),), "choice", YES, needed=False),
    Question("new or changed forms", "Whether the filing changes policy forms: Y or N", "carrier", "the policy forms", TYPE, (("E11",),), "choice", YES),
    Question("forms change rates", "Whether the form changes have a rate impact: Y or N", "carrier", "the policy forms", TYPE, (("E12",),), "choice", YES, needed=False),
    Question("statutory page 14", "Earned premium of the line on Statutory Page 14 for the last three calendar years, oldest first", "carrier", _NAIC, RECONCILE, (("D20", "E20", "F20"),)),
    Question("premium differences", "Why the program's premium differs from Statutory Page 14", "carrier", "the insurer's finance team", RECONCILE, (("A24",),), "text", needed=False),
    Question("statement line by year", "The annual statement line for three calendar years, latest first: written premium, earned premium, incurred loss, defense cost", "carrier", _NAIC, PROGRAM, _THREE(6)),
    Question("program by year", "This program for the same three years: written premium, earned premium, incurred loss, defense cost", "carrier", "the insurer's finance team", PROGRAM, _THREE(26)),
    *(Question(f"statutory: {v}", f"For the latest calendar year: {v}", "carrier", _NAIC, STATUTORY, ((f"E{r}",),), "number") for r, v in STATUTORY_LINES.items()),
)
OWN = ("latest calendar year", "fees", "super group", "models", "latest file numbers by coverage", "calendar premium by coverage")  # handled in ``fill``


SAME = {  # the checklist's titles -> ids in the package lists
    "filing memorandum": "memorandum", "prior approval rate template": "rate template", "standard exhibits template": "standard exhibits", "stacked rate change template": "stacked rate changes",
    "complete underwriting guidelines": "eligibility guidelines", "complete printed rate and rule manual pages": "rate manual", "insurer group information": "group information",
    "catastrophe and/or non-catastrophe model form": "model forms",
}


@dataclass(frozen=True)
class Item:
    """One document on the form's own checklist."""

    title: str
    row: int
    pdf: bool
    excel: bool
    must: bool  # False: the form says it may be needed

    @property
    def id(self) -> str:
        """``exhibit 14`` or the title, in small letters."""
        found = re.match(r"Exhibit (\d+)", self.title)
        name = re.sub(r"\d(,\d)*$", "", self.title).split(", Page")[0].strip().lower()
        return f"exhibit {found.group(1)}" if found else SAME.get(name, name)


def checklist(filled: Filled) -> tuple[Item, ...]:
    """The documents the Department's form asks for, by its own rules for this kind of filing."""
    worked, out = filled.worked_out(), []
    for r in range(8, 59):
        v = lambda column: worked.get(("References", at(column, r)))
        row = v("M")
        if not isinstance(row, (int, float)) or not v("V"):
            continue
        said = filled.form.formula(TYPE, f"H{int(row)}") or ""
        out.append(Item(str(filled.form.value(TYPE, f"C{int(row)}") or "").strip(), int(row), v("T") == 1, v("U") == 1, "ERROR" in said))
    return tuple(sorted(out, key=lambda i: i.row))


def _general(form: Form, run: FilingRun, answers: Mapping[str, Any]) -> None:
    general = [form.value("References", at("F", r)) for r in range(6, 29)].index("Auto Liability and Physical Damage") + 1
    form.put("References", "D5", 2, "line type: Personal")
    form.put("References", "F5", general, "general line: Auto Liability and Physical Damage")
    models = answers.get("models", 0)
    if not isinstance(models, int) or not 0 <= models <= 10:
        raise ValueError("models: how many models the filing discloses, 0 to 10")
    form.put("References", "Y4", models + 1, "number of models used")
    for m in range(1, 11):
        form.show(f"12.{m}Model Disclosure", m <= models)
    if "super group" in answers:
        form.put(GENERAL, "K39", 2 if answers["super group"] == "Y" else 3, "whether the insurer is part of a super group")
    form.put(TYPE, "E8", "Y", "this is a rate filing")


def _impact(form: Form, run: FilingRun, say: Any) -> None:
    after = 0.0
    for n, c in enumerate(run.settings.coverages):
        i, filed, row = run[f"indication/{c}"], float(run[f"filed/{c}"].value), 12 + n
        y = i.exhibit.years[-1]
        after += y.projected_premium * (1 + filed)
        for column, v, what in (("B", say(c), "coverage"), ("C", i.credibility_weighted_change, "indicated change"), ("D", filed, "proposed change"), ("E", y.projected_premium, "latest year's premium at current rates and trended")):
            form.put(IMPACT, f"{column}{row}", v, f"{c}, {what}")
    cars = max(float(run[f"premium/{c}"].earned_exposure.iloc[-1]) for c in run.settings.coverages)
    form.put(IMPACT, "D8", after / cars, "proposed premium per insured car, all coverages together")
    form.put(IMPACT, "D9", run.settings.effective, "proposed effective date")


def _reconcile(form: Form, run: FilingRun, answers: Mapping[str, Any], say: Any, lack: Any) -> None:
    latest = answers.get("latest calendar year")
    if latest is None:
        lack("The latest calendar year with an annual statement", "carrier", _NAIC, "latest calendar year")
        return
    for sheet, cell in ((RECONCILE, "F8"), (PROGRAM, "B6"), (STATUTORY, "E9")):
        form.put(sheet, cell, int(latest), "latest calendar year")
    numbers, given, none = answers.get("latest file numbers by coverage") or {}, answers.get("calendar premium by coverage") or {}, []
    for n, c in enumerate(run.settings.coverages):
        form.put(RECONCILE, f"B{9 + n}", say(c), "coverage")
        if c in numbers:
            form.put(RECONCILE, f"C{9 + n}", numbers[c], f"{c}, latest file number")
        premium = run[f"premium/{c}"].earned_premium
        mine = [float(premium[y]) for y in (latest - 2, latest - 1, latest)] if run.year_begins == 1 and all(y in premium.index for y in (latest - 2, latest - 1, latest)) else None
        values = given.get(c, mine)
        if values is None:
            none.append(say(c))
            continue
        for column, v in zip("DEF", values, strict=True):
            form.put(RECONCILE, f"{column}{9 + n}", v, f"{c}, earned premium by calendar year")
    if none:
        lack(f"Earned premium by calendar year, {latest - 2} to {latest}, for {', '.join(none)}; the filing's own years end in another month", "carrier", _NAIC, "calendar premium by coverage")


def _fees(form: Form, fees: Mapping[str, Any] | None, lack: Any) -> None:
    if fees is None:
        lack("Every fee and its amount for new and renewal business, or that there are none", "carrier", "the rule manual", "fees")
        return
    if not fees:
        form.put("Settings", "B27", True, "no fees apply")
    spare = {"other": iter(range(22, 26))}
    for name, amounts in fees.items():
        row = FEE_ROWS.get(name.lower())
        if row is None:
            row = next(spare["other"], None)
            if row is None:
                raise FormError("page 8 has room for four other fees; put the rest in Exhibit 6")
            form.put(FEES, f"A{row}", name, "another fee")
        new, renewal = amounts if isinstance(amounts, (list, tuple)) else (amounts, amounts)
        for column, box, v in (("D", "H", new), ("F", "I", renewal)):
            if v is not None:
                form.put(FEES, f"{column}{row}", v, name)
                form.put(FEES, f"{box}{row}", True, f"{name} applies")


def fill(blank: str | Path | Form, run: FilingRun, answers: Mapping[str, Any] | None = None, *, names: Mapping[str, str] | None = None, attached: Mapping[str, str] | Iterable[str] = ()) -> Filled:
    """The application for a rate filing.

    ``answers`` takes the ids of ``QUESTIONS`` and of ``OWN``: ``fees`` is a
    mapping of fee to one amount or (new, renewal), empty when there are none;
    ``models`` counts the models disclosed. ``attached`` names checklist
    documents that are ready, by ``Item.id``; map one to "pdf" or "excel" when
    only that copy is.
    """
    names, answers, s = dict(names or {}), dict(answers or {}), run.settings
    own = {k: answers.pop(k) for k in OWN if k in answers}
    check_answers(answers, QUESTIONS)
    if len(s.coverages) > MOST:
        raise FormError(f"the application holds {MOST} coverages, and this filing has {len(s.coverages)}")
    path = blank.path if isinstance(blank, Form) else blank
    first, form = Form.read(path), Form.read(path)
    form.expect(LANDMARKS)
    say = lambda c: names.get(c, c)
    missing, notes = write_answers(form, QUESTIONS, answers, TITLE), []
    lack = lambda asks, who, source="", id="": missing.append(Missing(TITLE, asks, who, source, id))
    for c in run.undecided:
        lack(f"{names.get(c, c)}: the change to file; the highest permitted change stands in", "us", "the insurer's management", f"filed change/{c}")
    _general(form, run, own)
    _impact(form, run, say)
    _reconcile(form, run, own, say, lack)
    _fees(form, own.get("fees"), lack)
    if "super group" not in own:
        lack("Whether the insurer belongs to a super group, with sister companies that also sell auto insurance in California: Y or N", "carrier", "the insurer's group structure", "super group")
    if own.get("models"):
        lack(f"Page 12, a disclosure for each of the {own['models']} models", "us", "the model's documentation", "model disclosure")
    for what, page, cells in (("rules", "page 10", "new or changed rules"), ("forms", "page 9", "new or changed forms")):
        if answers.get(cells) == "Y":
            lack(f"The changed {what} on {page}, each with its reason and rate impact", "carrier", f"the {what} themselves", f"{what} page")
    out = Filled(TITLE, form, first, (), (), {**answers, **own})
    ready = dict(attached) if isinstance(attached, Mapping) else {k: "both" for k in attached}
    items = checklist(out)
    odd = sorted(set(ready) - {i.id for i in items})
    if odd:
        notes.append(f"not on the checklist for this filing: {', '.join(odd)}")
    for i in items:
        have = ready.get(i.id, "both" if re.search(r", Page \d", i.title) else "")
        left = []
        for want, column, kind in ((i.pdf, "I", "pdf"), (i.excel, "J", "excel")):
            if want and have in (kind, "both"):
                form.put(TYPE, f"{column}{i.row}", True, f"{i.title}: {kind} attached")
            elif want:
                left.append(kind.upper() if kind == "pdf" else "Excel")
        if left and i.must:
            missing.append(Missing(TITLE, f"Checklist: {re.sub(r'[0-9](,[0-9])*$', '', i.title) if not i.title[:1].isdigit() else i.title}, {' and '.join(left)}", "us", "the package itself", f"checklist/{i.id}"))
    form.show_rows(TYPE, range(19, 73), True)
    keep = {i.row for i in items}
    form.show_rows(TYPE, [r for r in range(20, 71) if r != 35 and r not in keep], False)
    notes.append("the boxes on page 3 are drawn by the form's own macro; open it in Excel, choose Y again for question 3, and they appear with these answers")
    out.missing, out.notes, out._answers = tuple(missing), tuple(notes), None
    return out


# ---- Stacked Rate Change Template -------------------------------------------------

_SHEET = "StackedRateChanges"
STACKED_LANDMARKS = {(_SHEET, "A17"): "Company Tracking Number", (_SHEET, "A21"): "Proposed Impact of Filing", (_SHEET, "A26"): "CDI File Number", (_SHEET, "A33"): "PROPOSED IMPACT OF NEW APPLICATION"}
STACKED_QUESTIONS = (
    Question("company tracking number", "Our tracking number of the new application in SERFF", "us", "SERFF, when the filing is entered", _SHEET, (("C17",),), "text"),
    Question("serff submission date", "The day the application goes into SERFF", "us", "the person submitting the filing", _SHEET, (("C19",),), "date"),
    Question("prior file number", "The Department's file number of the last approved application", "carrier", "the insurer's last filing", _SHEET, (("C26",),), "text"),
    Question("prior approved impact", "The approved change of that application", "carrier", "the insurer's last filing", _SHEET, (("C28",),), "share"),
    Question("prior effective date", "The effective date of that application", "carrier", "the insurer's last filing", _SHEET, (("C30",),), "date"),
)


def fill_stacked(blank: str | Path | Form, run: FilingRun, answers: Mapping[str, Any] | None = None) -> Filled:
    """The Stacked Rate Change Template: this change together with one the insurer's customers are still receiving."""
    answers = dict(answers or {})
    check_answers(answers, STACKED_QUESTIONS)
    path = blank.path if isinstance(blank, Form) else blank
    first, form = Form.read(path), Form.read(path)
    form.expect(STACKED_LANDMARKS)
    missing = write_answers(form, STACKED_QUESTIONS, answers, STACKED)
    form.put(_SHEET, "C21", float(run["overall change"]["filed"]), "proposed overall change")
    return Filled(STACKED, form, first, tuple(missing), (), answers)


__all__ = ["Item", "OWN", "QUESTIONS", "STACKED", "STACKED_QUESTIONS", "TITLE", "checklist", "fill", "fill_stacked"]
