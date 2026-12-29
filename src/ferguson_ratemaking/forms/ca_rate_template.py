"""California's Prior Approval Rate Template, filled in from a filing run.

The Department's workbook works out the lowest and highest permitted change
again from the same data. ``fill`` writes a page 6 for every coverage and
whatever company figures are known; ``compare`` sets the workbook's own answers
beside the run's. ``department_figures`` reads the standards, reserve ratios,
yields and returns the workbook applies, so a run can start from them and not
from figures copied by hand.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from ..data.aggregate import year_of
from ..run import department
from ..run.department import DAMAGE, LIABILITY
from ..run.filing import FilingRun
from ..run.methods import California
from ..run.steps_experience import LOSS_BASES
from .questions import Filled, Missing, Question, check_answers, write_answers
from .workbook import Form, FormError, at

TITLE = "Prior Approval Rate Template"
EDITION = "09/15/2026"  # the edition the cell map was read from
GENERAL, SUMMARY, BONDS, YIELD, EXCLUDED, EXCLUDED2, PARAMETERS = (
    "1.General", "2.Summary", "3.1YieldFIT", "3.2YieldFIT", "4.1Excluded Exp", "4.2Excluded Exp", "5.CDI Parameters",
)
MOST = 10  # coverages
YEARS = "DEFGHI"  # fifth prior year to most recent
EFFICIENCY, LEVERAGE, RESERVES = "Efficiency Standard", "Leverage Factor", "Reserves Ratio"
LANDMARKS = {
    (GENERAL, "A8"): "Completed by", (GENERAL, "A13"): "Company Name", (GENERAL, "A23"): "Proposed Effective Date", (GENERAL, "A29"): "Most Recent Year of Experience Data",
    (GENERAL, "D32"): "Proposed % Impact", (GENERAL, "E32"): "Prior Effective Date", (SUMMARY, "E8"): "Change at Minimum", (SUMMARY, "F8"): "Change at Maximum",
    (SUMMARY, "A21"): "Combined Total Earned Exposures", (BONDS, "B9"): "U.S. Government", (BONDS, "B16"): "Structured Securities", (YIELD, "D7"): "Currently Available Yield",
    (YIELD, "B21"): "Common Stock", (YIELD, "B27"): "Cash", (YIELD, "B37"): "Loss Reserves", (YIELD, "B40"): "Surplus", (EXCLUDED, "A10"): "Countrywide direct earned premium",
    (EXCLUDED, "A20"): "1st Highest Paid", (EXCLUDED, "A41"): "Total Advertising", (EXCLUDED2, "A11"): "CCR §2644.10 (a)", (EXCLUDED2, "A17"): "CCR §2644.10 (g)",
    ("6.1Ratemaking Data", "B15"): "California Direct Written Premium", ("6.1Ratemaking Data", "B21"): "Historic Losses", ("6.1Ratemaking Data", "B27"): "Catastrophe Adjustment",
    ("6.1Ratemaking Data", "B29"): "Ancillary Income", ("7.1Rate Change Calculation", "A69"): "CHANGE_AT_MAX", ("7.1Rate Change Calculation", "A65"): "Max_Denom",
}

_grid = lambda columns, rows: tuple(tuple(at(c, r) for c in columns) for r in rows)
STATEMENT = "the insurer group's latest consolidated Annual Statement"
QUESTIONS = (
    Question("company", "The insurer's name", "carrier", "the insurer", GENERAL, (("C13",),), "text"),
    Question("prepared by", "Who completed the forms", "us", "the person preparing the filing", GENERAL, (("C8",),), "text"),
    Question("date completed", "The date the forms were completed", "us", "the person preparing the filing", GENERAL, (("F8",),), "date"),
    Question("filing date", "The date of the first submission in SERFF", "us", "set when the filing is sent", GENERAL, (("F10",),), "date"),
    Question("marketing system", "The share of business sold by captive agents, directly, and by independent agents", "carrier", "written premium by distribution channel", GENERAL, (("D16", "E16", "F16"),), "share"),
    Question("bonds", "Bonds held, by issuer (8 rows) and time to maturity (5 columns)", "carrier", f"Schedule D, Part 1A, Section 1 of {STATEMENT}", BONDS, _grid("CDEFG", range(9, 17))),
    Question("bond funds", "SVO-identified bond funds, with no maturity date", "carrier", f"Schedule D, Part 1A of {STATEMENT}, lines 14.7 and 15.7", BONDS, (("H17",),)),
    Question("other investments", "Common stock, preferred stock, mortgage loans, real estate, cash and other invested assets", "carrier", f"page 2 (Assets) of {STATEMENT}", YIELD,
             tuple((f"C{r}",) for r in (21, 24, 25, 26, 27, 28))),
    Question("investment expense", "Investment expense", "carrier", f"page 11, line 25 of {STATEMENT}", YIELD, (("E32",),)),
    Question("reserves and surplus", "Loss reserves, loss adjustment expense reserves, unearned premium reserves and surplus", "carrier", f"page 3 (Liabilities) of {STATEMENT}", YIELD, tuple((f"C{r}",) for r in range(37, 41))),
    Question("latest calendar year", "The latest calendar year of the excluded expenses", "carrier", "the Insurance Expense Exhibit used", EXCLUDED, (("G9",),), "number"),
    Question("premium under Proposition 103", "Countrywide direct earned premium for lines subject, and not subject, to Proposition 103, last three years", "carrier", "the Insurance Expense Exhibit, Part III", EXCLUDED, _grid("EFG", (10, 11))),
    Question("executive pay", "Salary and bonus of the five highest paid executives, last three years", "carrier", "the Supplemental Compensation Exhibit", EXCLUDED, _grid("BCDEFG", range(20, 25))),
    Question("advertising", "Institutional and other advertising, last three years", "carrier", "the Insurance Expense Exhibit, Part I, line 4", EXCLUDED, _grid("BCDEFG", (41,))),
    Question("political spending", "Political contributions and lobbying, last three years", "carrier", "the insurer's ledger; 10 CCR 2644.10(a)", EXCLUDED2, _grid("CDE", (11,))),
    Question("bad faith", "Bad faith judgments and their defense costs, last three years", "carrier", "the insurer's ledger; 10 CCR 2644.10(c)", EXCLUDED2, _grid("CDE", (13,))),
    Question("discrimination defense", "Costs of unsuccessful defense of discrimination claims, last three years", "carrier", "the insurer's ledger; 10 CCR 2644.10(d)", EXCLUDED2, _grid("CDE", (14,))),
    Question("fines", "Fines and penalties, last three years", "carrier", "the insurer's ledger; 10 CCR 2644.10(e)", EXCLUDED2, _grid("CDE", (15,))),
    Question("affiliate payments", "Excessive payments to affiliates, last three years", "carrier", "the insurer's ledger; 10 CCR 2644.10(g)", EXCLUDED2, _grid("CDE", (17,))),
    Question("yields", "The Department's yields, if newer than the template's: 15 yields down column 2 of page 3.2", "us", "the Department's bondYields.xlsx", YIELD,
             tuple((f"D{r}",) for r in (10, 11, 12, 14, 15, 16, 18, 19, 20, 22, 23, 24, 25, 26, 27)) + (("D29",), ("D30",)), "share", suggested=True, needed=False),
    Question("risk free rate", "The Department's risk free rate of return, if newer than the template's", "us", "the Department's bondYields.xlsx", PARAMETERS, (("J31",),), "share", suggested=True, needed=False),
    Question("yield month", "The month of those yields, such as November 2026", "us", "the Department's bondYields.xlsx", YIELD, (("G48",),), "text", suggested=True, needed=False),
)
PHYSICAL = re.compile(r"\b(comp|coll|otc|comprehensive|collision|physical|rental|road|towing|glass)", re.I)


def line_of(coverage: str) -> str:
    """Which of the Department's two private passenger auto lines a coverage belongs to, by its usual name; the closest where the name is unclear."""
    return department.line_of(coverage) or (DAMAGE if PHYSICAL.search(coverage) else LIABILITY)


def published(blank: str | Path | Form) -> department.Published:
    """The Department's figures as a blank template carries them. ``to_dict`` of it is what ``run/data/ca_department.json`` holds."""
    form = _open(blank)
    row = lambda sheet, code: next(r for r in range(10, 80) if str(form.value(sheet, f"A{r}")) == code)
    lines = {}
    for name, code in ((LIABILITY, "19.2"), (DAMAGE, "21.1")):
        e, v, r = (row(sheet, code) for sheet in (EFFICIENCY, LEVERAGE, RESERVES))
        lines[name] = {"captive": form.value(EFFICIENCY, f"B{e}"), "direct": form.value(EFFICIENCY, f"C{e}"), "independent": form.value(EFFICIENCY, f"D{e}"),
                       "leverage": form.value(LEVERAGE, f"B{v}"), "unearned premium": form.value(RESERVES, f"B{r}"), "losses": form.value(RESERVES, f"C{r}")}
    day = lambda x: x if isinstance(x, date) else date(1899, 12, 30) + timedelta(days=int(x))
    dates = {name: f"{form.value(sheet, 'B4'):.0f} data, revised {day(form.value(sheet, 'B6')):%Y-%m-%d}"
             for name, sheet in (("efficiency standard", EFFICIENCY), ("leverage factor", LEVERAGE), ("reserves ratios", RESERVES))}
    rows = [10, 11, 12, 14, 15, 16, 18, 19, 20, 22, 23, 24, 25, 26, 27, 29, 30]
    names = [n for n, _ in department.ASSETS]
    got = department.Published(lines, {n: form.value(YIELD, f"D{r}") for n, r in zip(names, rows)}, {n: form.value(YIELD, f"F{r}") for n, r in zip(names, rows)}, form.value(YIELD, "F32"),
                               form.value("7.1Rate Change Calculation", "H36"), form.value(PARAMETERS, "J31"), department._month(form.value(YIELD, "G48")), dates, f"{TITLE}, {EDITION}")
    empty = [k for part in (got.yields, got.tax, *lines.values()) for k, v in part.items() if not isinstance(v, (int, float))]
    if empty or not all(isinstance(x, (int, float)) for x in (got.expense_tax, got.underwriting_tax, got.risk_free)):
        raise FormError(f"the template carries no figure for {', '.join(dict.fromkeys(empty)) or 'the tax or risk free rate'}; use the blank one from the Department")
    return got


def year_quarter(end: date) -> int:
    """The Department's YYYYQ for the quarter that ends on this day."""
    if (pd.Timestamp(end) + pd.Timedelta(days=1)).month % 3 != 1:
        raise FormError(f"the Department's forms need data ending with a calendar quarter, and this ends {end}")
    return end.year * 10 + (end.month + 2) // 3


def defense_share(run: FilingRun, c: str) -> dict[int, float] | None:
    """Defense cost as a share of loss and defense cost at the latest valuation, by year. None when the data does not separate them."""
    s = run[f"losses/{c}"]
    now = s[(s.evaluation_date == s.evaluation_date.max()) & ~s["cat"].astype(bool)]
    loss, alae = (now[k].groupby(year_of(now.origin_start, run.year_begins)).sum() for k in LOSS_BASES[run[f"development/{c}"].basis])
    if not (alae != 0).any():
        return None
    return {int(y): float(alae[y] / (loss[y] + alae[y])) if loss[y] + alae[y] else 0.0 for y in loss.index}


def page_six(run: FilingRun, c: str) -> dict[int, dict[int, float]]:
    """Page 6 for one coverage: year -> line of the page (its row number) -> number."""
    i, prem = run[f"indication/{c}"], run[f"premium/{c}"]
    if i.permitted is None:
        raise FormError("the rate template follows California's formula; run the filing with method 'california'")
    if i.modeled_ratio or i.reinsurance_ratio:
        raise FormError(f"{c}: the rate template has no line for a catastrophe model or reinsurance in private passenger auto")
    share = defense_share(run, c) or {}
    years = i.exhibit.years
    premium = sum(y.projected_premium for y in years)
    losses = sum(y.projected_loss_and_lae for y in years)
    # the template has one factor for losses outside the development data, so the excess load goes in with catastrophes
    cat = (1.0 + i.excess_load) + (i.cat_ratio * premium / losses if losses else 0.0)
    if i.cat_ratio and not losses:
        raise FormError(f"{c}: a catastrophe load cannot be shown as a factor on losses of zero")
    out = {}
    for y in years:
        d = share.get(y.year, 0.0)
        out[y.year] = {
            16: y.earned_premium, 17: y.current_rate_level_factor, 18: y.premium_trend_factor, 19: y.fees, 20: float(prem.earned_exposure[y.year]),
            21: y.reported_loss_and_alae * (1 - d), 22: y.reported_loss_and_alae * d, 23: y.loss_development_factor, 24: y.loss_development_factor,
            25: y.loss_trend_factor, 26: y.loss_trend_factor, 27: cat, 29: run.settings.california[c].ancillary_income * y.projected_premium,  # type: ignore[index]
        }
        if "written_premium" in prem and pd.notna(prem.written_premium.get(y.year)):
            out[y.year][15] = float(prem.written_premium[y.year])
    return out


def _open(blank: str | Path | Form) -> Form:
    form = blank if isinstance(blank, Form) else Form.read(blank)
    form.expect(LANDMARKS)
    return form


def _general(form: Form, coverages: tuple[str, ...], names: Mapping[str, str]) -> None:
    if len(coverages) > MOST:
        raise FormError(f"the rate template holds {MOST} coverages, and this filing has {len(coverages)}; file it in two templates")
    general = [form.value("References", at("F", r)) for r in range(6, 29)].index("Auto Liability and Physical Damage") + 1
    form.put("References", "D5", 2, "line type: Personal")
    form.put("References", "F5", general, "general line: Auto Liability and Physical Damage")
    lines = [form.value("References", at("H", r)) for r in range(6, 38)]
    for n, c in enumerate(coverages):
        form.put(GENERAL, f"A{34 + n}", lines.index(line_of(c)) + 1, f"detailed line of {c}")
        form.put(GENERAL, f"C{34 + n}", names.get(c, c), "coverage")
        for page in (f"6.{n + 1}Ratemaking Data", f"7.{n + 1}Rate Change Calculation"):
            form.show(page)
        form.show_rows(f"6.{n + 1}Ratemaking Data", range(42, 47), False)  # reinsurance, for other lines
        form.show_rows(f"7.{n + 1}Rate Change Calculation", range(70, 80), False)


def fill(blank: str | Path | Form, run: FilingRun, answers: Mapping[str, Any] | None = None, *, names: Mapping[str, str] | None = None) -> Filled:
    """The rate template with a page 6 for every coverage of the run.

    ``answers`` holds the company figures by the ids in ``QUESTIONS``; those not
    given are listed in ``missing``. ``names`` gives a coverage the name the
    Department should see: ``{"BI": "Bodily Injury"}``.
    """
    names, answers, s = dict(names or {}), dict(answers or {}), run.settings
    ours = department.published()
    if {q.yield_month for q in (s.california or {}).values()} == {ours.yield_month}:  # the workbook has to use the yields the run did
        answers = ours.form_answers() | answers
    check_answers(answers, QUESTIONS)
    first, form = _open(blank), _open(blank if not isinstance(blank, Form) else Form.read(blank.path))
    _general(form, s.coverages, names)
    missing, notes = write_answers(form, QUESTIONS, answers, TITLE), []
    latest = year_quarter(s.valuation)
    form.put(GENERAL, "D23", s.effective, "proposed effective date")
    form.put(GENERAL, "C29", latest, "most recent year of experience")
    last, most = int(year_of(pd.Series([pd.Timestamp(s.valuation)]), run.year_begins)[0]), 0.0
    for n, c in enumerate(s.coverages):
        sheet = f"6.{n + 1}Ratemaking Data"
        if c in run.undecided:
            missing.append(Missing(TITLE, f"{names.get(c, c)}: the change to file; the highest permitted change stands in", "us", "the insurer's management", f"filed change/{c}"))
        form.put(GENERAL, f"D{34 + n}", round(float(run[f"filed/{c}"].value), 6), "proposed change")
        form.put(GENERAL, f"E{34 + n}", s.california[c].prior_effective, "prior effective date")  # type: ignore[index]
        if run[f"trend/{c}"].annual <= -1 or run[f"premium trend/{c}"].annual <= -1:
            raise FormError(f"{c}: a trend of -100% a year or less cannot be filed")
        page = page_six(run, c)
        early = [y for y in page if y <= last - len(YEARS)]
        if early:
            raise FormError(f"{c}: the rate template holds {len(YEARS)} years, and this filing uses {len(page)}")
        for y, rows in page.items():
            for row, v in rows.items():
                form.put(sheet, at(YEARS[len(YEARS) - 1 - (last - y)], row), v, f"{c}, {y}")
            if 15 not in rows:
                missing.append(Missing(TITLE, f"{names.get(c, c)}: written premium for {y}", "carrier", "premium by year", f"written premium/{c}/{y}"))
        form.put(sheet, "J18", run[f"premium trend/{c}"].annual, f"{c}, annual premium trend")
        for cell in ("J25", "J26"):
            form.put(sheet, cell, run[f"trend/{c}"].annual, f"{c}, annual loss trend")
        form.put(sheet, "J28", run[f"indication/{c}"].credibility, f"{c}, credibility")
        most = max(most, float(run[f"premium/{c}"].earned_exposure.get(last, 0.0)))
        if defense_share(run, c) is None:
            notes.append(f"{names.get(c, c)}: the data does not separate defense cost from losses, so line 8 shows zero and line 7 holds both")
        if run[f"indication/{c}"].excess_load:
            notes.append(f"{names.get(c, c)}: the load for losses above the cap is inside line 13, because the template has no line of its own for it")
    form.put(SUMMARY, "C21", most, "earned exposures of the coverage with the most, latest year")
    if "yields" not in answers or "risk free rate" not in answers:
        notes.append(f"yields and the risk free rate are the template's own, for {form.value(YIELD, 'G48')}; the Department wants the latest month")
    return Filled(TITLE, form, first, tuple(missing), tuple(notes), answers)


# ---- reading the Department's side -------------------------------------------------------


def _figures(worked: Mapping[tuple[str, str], Any], n: int, prior: date, ancillary: float) -> California:
    page = f"7.{n + 1}Rate Change Calculation"
    label = {worked.get((page, f"A{r}")): worked.get((page, f"H{r}")) for r in range(31, 46)}
    want = ("EffStd_Final", "Yield", "FIT_Inv", "FIT_UW", "ResRatio_Loss", "ResRatio_UPR", "SurplusRatio", "LevFact_Final", "ROR_Max", "ROR_Min")
    gone = [k for k in want if not isinstance(label.get(k), (int, float))]
    if gone:
        raise FormError(f"the template cannot work out {', '.join(gone)}; it needs the marketing system, investments and excluded expenses first")
    return California(prior, *(float(label[k]) for k in want), ancillary_income=ancillary)


def department_figures(blank: str | Path | Form, coverages: tuple[str, ...], answers: Mapping[str, Any], prior_effective: date | Mapping[str, date],
                       ancillary_income: float | Mapping[str, float] = 0.0) -> dict[str, California]:
    """What the Department's workbook applies to each coverage, for ``Settings.california``. ``answers`` needs the company's figures."""
    check_answers(answers, QUESTIONS)
    form = _open(blank if not isinstance(blank, Form) else Form.read(blank.path))
    _general(form, tuple(coverages), {})
    write_answers(form, QUESTIONS, answers, TITLE)
    worked = recalculate_pages(form, len(coverages))
    pick = lambda x, c: x[c] if isinstance(x, Mapping) else x
    return {c: _figures(worked, n, pick(prior_effective, c), pick(ancillary_income, c)) for n, c in enumerate(coverages)}


def recalculate_pages(form: Form, n: int) -> dict[tuple[str, str], Any]:
    from .workbook import recalculate

    return recalculate(form, [f"7.{k + 1}Rate Change Calculation" for k in range(n)])


@dataclass(frozen=True)
class Agreement:
    """One number as the engine and the state's workbook have it."""

    coverage: str
    what: str
    engine: float
    form: float | None

    @property
    def agrees(self) -> bool:
        return self.form is not None and abs(self.engine - self.form) <= 5e-5  # the same to a hundredth of a percent


def compare(filled: Filled, run: FilingRun) -> tuple[Agreement, ...]:
    """The permitted range and the Department's figures behind it, from both. They differ when the run was given other figures than the workbook applies."""
    worked, out = filled.worked_out(), []
    for n, c in enumerate(run.settings.coverages):
        i, page = run[f"indication/{c}"].permitted, f"7.{n + 1}Rate Change Calculation"
        cell = lambda r: v if isinstance(v := worked.get((page, f"H{r}")), (int, float)) else None
        out += [Agreement(c, "highest permitted change", i.maximum, cell(69)), Agreement(c, "lowest permitted change", i.minimum, cell(68))]
        try:
            theirs = _figures(worked, n, date(2000, 1, 1), 0.0)
        except FormError:
            continue
        ours = run.settings.california[c]  # type: ignore[index]
        for what in ("efficiency_standard", "yield_", "investment_tax_rate", "loss_reserves_ratio", "uep_reserves_ratio", "leverage_factor", "max_rate_of_return"):
            out.append(Agreement(c, what.strip("_").replace("_", " "), getattr(ours, what), getattr(theirs, what)))
    return tuple(out)


__all__ = ["Agreement", "QUESTIONS", "TITLE", "compare", "department_figures", "fill", "line_of", "published", "year_quarter"]
