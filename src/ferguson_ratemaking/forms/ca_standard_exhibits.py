"""California's Standard Exhibits Template, filled in from a filing run.

One workbook holds Exhibits 1 (filing history), 2 (rate changes), 3 (policy
terms), 5 (premium trend), 7 (development), 8 (loss trend) and 10
(credibility). ``fill`` writes the data and the selections; the workbook fits
the trends and factors again, and ``compare`` sets its answers beside the run's.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from ..data.aggregate import claims_as_of, year_of, year_start
from ..run import growth
from ..run.filing import FilingRun, term_mix
from .ca_rate_template import Agreement, defense_share, line_of, year_quarter
from .questions import Filled, Missing, Question, check_answers, write_answers
from .workbook import Form, FormError, at, column_number

TITLE = "Standard Exhibits Template"
EDITION = "12/18/2026"  # the edition the cell map was read from; the 4/21/2026 edition has the same cells
GENERAL, HISTORY, CHANGES, TERMS, PREMIUM, DEVELOPMENT, TREND, CREDIBILITY = (
    "1.General", "2.Exhibit 1", "3.Exhibit 2", "4.Exhibit 3", "5.Exhibit 5", "6.Exhibit 7 - Annual", "7.Exhibit 8", "8.Exhibit 10",
)
MOST, QUARTERS, YEARS = 10, 27, 10
WIDE = {PREMIUM: 11, DEVELOPMENT: 12, TREND: 18}  # columns from one coverage to the next
TRIANGLES = {  # first row of each triangle on Exhibit 7
    "paid loss and defense cost": 36, "paid loss": 71, "paid defense cost": 106, "incurred loss and defense cost": 179, "incurred loss": 214, "incurred defense cost": 249,
    "claims reported": 322, "claims paid": 357, "claims closed with payment": 392, "claims closed without payment": 427,
}
LANDMARKS = {
    (GENERAL, "A10"): "Proposed Effective Date", (GENERAL, "A37"): "Most Recent Fiscal Period in Loss and Premium", (GENERAL, "A61"): "What is the average policy term",
    (HISTORY, "A18"): "Filing Date", (CHANGES, "B10"): "Effective Date", (CHANGES, "M10"): "Combined Rate Change", (TERMS, "A6"): "Policy Term", (PREMIUM, "B40"): "Selected",
    (PREMIUM, "B51"): "Most Recent Year", (DEVELOPMENT, "A31"): "Non-Catastrophe Paid Loss & DCCE", (DEVELOPMENT, "A209"): "Non-Catastrophe Incurred Loss Development",
    (DEVELOPMENT, "A422"): "Non-Catastrophe Closed Without Payment", (TREND, "E10"): "Closed Claims", (TREND, "F10"): "Reported Claims", (TREND, "B43"): "Pure Premium",
    (TREND, "E95"): "Complement Trend", (CREDIBILITY, "A7"): "Credibility (Z)", (CREDIBILITY, "A19"): "Credibility (Z)",
}
QUESTIONS = (
    Question("company", "The insurer's name", "carrier", "the insurer", GENERAL, (("C12",),), "text"),
    Question("prepared by", "Who completed the forms", "us", "the person preparing the filing", GENERAL, (("B8",),), "text"),
    Question("date completed", "The date the forms were completed", "us", "the person preparing the filing", GENERAL, (("F8",),), "date"),
    Question("program file number", "The Department's file number of the program's first application", "carrier", "the insurer's filing records", HISTORY, (("E10",),), "text"),
    Question("filing history", "Every rate, rule, form and class plan filing of the last three years: date filed, file number, type, program, approved, effective, notes", "carrier",
             "the insurer's filing records, or its earlier filings in SERFF", HISTORY, tuple(tuple(at(c, r) for c in "ABCDEFG") for r in range(19, 61)), "any", up_to=True),
    Question("expenses split as the NAIC asks", "Whether loss adjustment expense is split into defense and other cost as the NAIC defines them: Yes or No", "carrier", "the insurer's accounting", GENERAL,
             (("C59",),), "choice", ("Yes", "No")),
)
BY_COVERAGE = ("trend complement source", "combined rate changes", "complement includes defense cost")  # asked for in ``fill``


def _block(sheet: str, n: int, column: str) -> str:
    """The column of the nth coverage that matches ``column`` of the first."""
    from .workbook import column_letters

    return column_letters(column_number(column) + n * WIDE[sheet])


def window(label: str) -> tuple[str, str, str] | None:
    """A loss trend by its name in the run, as the three choices of Exhibit 8. None when the form has no such trend."""
    n = growth.points_in(label)
    if n not in growth.CALIFORNIA_WINDOWS.points or "frequency and" not in label or label.startswith(("half", "a quarter")):
        return None
    return f"{n} pt", "Reported" if label.startswith("reported") else "Closed", "Total Paid (w/Partials)" if "closed severity" in label else "Paid"


def paid_claims(run: FilingRun, c: str) -> pd.DataFrame | None:
    """Claims with any payment, open or closed, by origin and valuation. Totals cannot show it."""
    if run.sources.losses != "detail":
        return None
    frame = lambda k: getattr(run.tables[k], "frame", run.tables[k])
    claims = frame("claims")
    claims = claims[(claims.coverage == c) & (claims.cat_code.isna() if "cat_code" in claims else True)]
    moves = frame("claim_transactions")
    moves = moves[moves.claim_id.isin(claims.claim_id)]
    out = []
    for when in sorted(run[f"losses/{c}"].evaluation_date.unique()):
        now = claims_as_of(claims, moves[moves.transaction_date <= when], when)
        now = now[(now.paid_loss + now.paid_alae) > 0]
        years = year_of(now.loss_date, run.year_begins)
        out.append(pd.DataFrame({"evaluation_date": when, "origin_start": [year_start(y, run.year_begins) for y in years], "paid_claims": 1}))
    return pd.concat(out).groupby(["origin_start", "evaluation_date"], as_index=False).paid_claims.sum()


def triangles(run: FilingRun, c: str) -> dict[str, pd.DataFrame]:
    """The triangles of Exhibit 7 without catastrophes: year -> age in months -> amount."""
    s = run[f"losses/{c}"]
    s = s[~s["cat"].astype(bool)]
    if ((s.age % 12) != 0).any():
        raise FormError(f"{c}: Exhibit 7 needs years that end with the latest quarter; let the run's years begin after {run.settings.valuation:%B}")
    split = defense_share(run, c) is not None
    s = s.assign(year=year_of(s.origin_start, run.year_begins))
    want = {"paid loss and defense cost": s.paid_loss + s.paid_alae, "incurred loss and defense cost": s.incurred_loss + s.incurred_alae, "claims reported": s.reported}
    if split:
        want |= {"paid loss": s.paid_loss, "paid defense cost": s.paid_alae, "incurred loss": s.incurred_loss, "incurred defense cost": s.incurred_alae}
    if "closed_with_pay" in s and s.closed_with_pay.notna().all():
        want["claims closed with payment"] = s.closed_with_pay
        if "closed" in s and s.closed.notna().all():
            want["claims closed without payment"] = s.closed - s.closed_with_pay
    paid = paid_claims(run, c)
    if paid is not None:
        want["claims paid"] = s.merge(paid, how="left", on=["origin_start", "evaluation_date"]).paid_claims.fillna(0).set_axis(s.index)
    return {k: v.groupby([s.year, s.age]).sum().unstack("age") for k, v in want.items()}


def _policy_terms(run: FilingRun) -> dict[int, float]:
    if run.sources.premium == "detail":
        t = run.tables["policy_transactions"]
        return {int(m): float(v) for m, v in term_mix(getattr(t, "frame", t)).items()}
    return {int(m): float(v) for m, v in (run.settings.past_terms or {}).items()}


def _quarter(start: Any) -> int:
    return pd.Timestamp(start).year * 10 + (pd.Timestamp(start).month + 2) // 3


def fill(blank: str | Path | Form, run: FilingRun, answers: Mapping[str, Any] | None = None, *, names: Mapping[str, str] | None = None) -> Filled:
    """The Standard Exhibits with data and selections for every coverage of the run.

    Besides the ids in ``QUESTIONS``, ``answers`` may hold ``trend complement
    source`` (coverage -> text such as "Fast Track Bodily Injury"), ``combined
    rate changes`` (effective date -> change for all coverages together) and
    ``complement includes defense cost`` (Yes or No).
    """
    names, answers, s = dict(names or {}), dict(answers or {}), run.settings
    extra = {k: answers.pop(k) for k in BY_COVERAGE if k in answers}
    check_answers(answers, QUESTIONS)
    path = blank.path if isinstance(blank, Form) else blank
    first, form = Form.read(path), Form.read(path)
    form.expect(LANDMARKS)
    if s.method != "california":
        raise FormError("the Standard Exhibits follow California's formula; run the filing with method 'california'")
    if len(s.coverages) > MOST:
        raise FormError(f"the Standard Exhibits hold {MOST} coverages, and this filing has {len(s.coverages)}")
    missing, notes = write_answers(form, QUESTIONS, answers, TITLE), []
    say = lambda c: names.get(c, c)
    lack = lambda asks, who, source="", id="": missing.append(Missing(TITLE, asks, who, source, id))

    # ---- page 1
    general = [form.value("References", at("F", r)) for r in range(6, 29)].index("Auto Liability and Physical Damage") + 1
    for cell, v, what in (("D5", 2, "line type: Personal"), ("F5", general, "general line: Auto Liability and Physical Damage"), ("L5", 1, "accident year data")):
        form.put("References", cell, v, what)
    lines = [form.value("References", at("I", r)) for r in range(6, 38)]
    latest = year_quarter(s.valuation)
    terms = _policy_terms(run)
    years = min(len(run[f"premium/{c}"]) for c in s.coverages)
    form.put(GENERAL, "B10", s.effective, "proposed effective date")
    form.put(GENERAL, "C34", "Yes" if years < 6 else "No", "fewer than six years of experience")
    form.put(GENERAL, "C37", latest, "latest quarter of premium and loss trend")
    form.put(GENERAL, "C38", latest, "latest quarter of development")
    split = all(defense_share(run, c) is not None for c in s.coverages)
    for cell, v, what in (
        ("C41", "Earned", "premium trend basis"), ("C43", "Includes DCCE", "loss trend includes defense cost"), ("C47", "Yes", "reported counts hold claims closed without payment"),
        ("C49", "Yes", "paid counts hold open and closed claims"), ("C51", "No", "paid counts hold no claims closed without payment"), ("C53", "Yes", "closed counts leave out claims closed without payment"),
        ("C55", "Yes", "reported counts hold claims closed without payment"), ("C57", "Yes" if split else "No", "defense cost is tracked by itself"),
    ):
        form.put(GENERAL, cell, v, what)
    form.show(CREDIBILITY)
    if terms:
        form.put(GENERAL, "C61", round(sum(m * w for m, w in terms.items()), 4), "average policy term")
        for k, (m, w) in enumerate(sorted(terms.items())):
            form.put(TERMS, f"A{7 + k}", m, "policy term in months")
            form.put(TERMS, f"B{7 + k}", w, "share of policies")
    else:
        lack("The policy terms sold and the share of business in each", "carrier", "policy counts by term", "policy terms")

    # ---- Exhibit 2
    _rate_changes(form, run, extra.get("combined rate changes") or {}, lack)

    source = extra.get("trend complement source") or {}
    industry = run.sources.industry
    if industry:
        form.put(GENERAL, "C39", _latest_industry(run), "latest quarter of the complement")
        if "complement includes defense cost" in extra:
            form.put(GENERAL, "C45", f"{'Includes' if extra['complement includes defense cost'] == 'Yes' else 'Excludes'} DCCE", "whether the complement holds defense cost")
        else:
            lack("Whether the industry loss trend data includes defense cost: Yes or No", "carrier", "the notes to the Fast Track report used", "complement includes defense cost")
    else:
        lack("Industry losses by coverage and quarter for the complement of the loss trend, with their latest quarter and whether they include defense cost", "carrier",
             "ISO Fast Track for California", "industry losses")
    for n, c in enumerate(s.coverages):
        form.put("References", f"Q{6 + n}", lines.index(line_of(c)) + 1, f"detailed line of {c}")
        form.put(GENERAL, f"C{21 + n}", say(c), "coverage")
        if c in source:
            form.put(GENERAL, f"G{21 + n}", source[c], f"{c}, source of the trend complement")
        else:
            lack(f"{say(c)}: the source of the industry loss trend, such as Fast Track Bodily Injury", "carrier", "the Fast Track report used", f"trend complement source/{c}")
        _premium_trend(form, run, n, c, say(c), lack)
        _development(form, run, n, c, say(c), lack)
        _loss_trend(form, run, n, c, say(c), c in industry, lack)
    if s.loss_cap is not None:
        notes.append(f"losses in Exhibit 7 stop at the run's cap of {s.loss_cap:,.0f} a claim; the Department asks for full losses, so the memorandum has to explain it or the run has to go without a cap")
    if years < 6:
        notes.append(f"the data holds {years} years, so the form asks for an Exhibit 10 of the insurer's own making")
    return Filled(TITLE, form, first, tuple(missing), tuple(notes), {**answers, **extra})


def _rate_changes(form: Form, run: FilingRun, combined: Mapping[date, float], lack: Any) -> None:
    methods = {run[f"on-level/{c}"].label for c in run.settings.coverages}
    form.put(CHANGES, "H6", "Parallelogram" if methods == {"parallelogram"} else "Other", "how premium is brought to current rates")
    if run.sources.restated or "rate_changes" not in run.tables:
        lack("Rate changes by coverage with file numbers, long enough to bring premium to the current level", "carrier", "the insurer's earlier filings", "rate changes")
        return
    t = getattr(run.tables["rate_changes"], "frame", run.tables["rate_changes"])
    t = t[t.effective_date < pd.Timestamp(run.settings.effective)]
    no_number, no_total = [], []
    days = sorted(t.effective_date.unique(), reverse=True)
    if len(days) > 42:
        raise FormError(f"Exhibit 2 has room for 42 rate changes, and there are {len(days)}")
    for k, when in enumerate(days):
        row, now, day = 11 + k, t[t.effective_date == when], pd.Timestamp(when).date()
        number = now.filing_id.dropna().unique() if "filing_id" in now else []
        form.put(CHANGES, f"B{row}", day, "effective date")
        if len(number):
            form.put(CHANGES, f"A{row}", ", ".join(map(str, number)), "file number")
        else:
            no_number.append(day)
        whole = now[now.coverage.isna()].change if "coverage" in now else now.change
        for n, c in enumerate(run.settings.coverages):
            own = now[now.coverage == c].change if "coverage" in now else whole
            both = [*own, *whole] if "coverage" in now else list(whole)
            if both:
                total = 1.0
                for x in both:
                    total *= 1 + float(x)
                form.put(CHANGES, f"{'CDEFGHIJKL'[n]}{row}", total - 1, f"{c}, rate change")
        if day in combined:
            form.put(CHANGES, f"M{row}", combined[day], "change for all coverages together")
        else:
            no_total.append(day)
    if no_number:
        lack(f"The Department's file number for {len(no_number)} rate changes, from {min(no_number)} to {max(no_number)}", "carrier", "the insurer's earlier filings", "rate change file numbers")
    if no_total:
        lack(f"The change for all coverages together for {len(no_total)} rate changes, from {min(no_total)} to {max(no_total)}", "carrier", "the insurer's earlier filings", "combined rate changes")


def _rows(quarters: pd.DataFrame, latest: int, first: int) -> dict[Any, int]:
    """Quarter -> its row, the latest in the last of 27 rows."""
    n = lambda q: (q // 10) * 4 + q % 10
    rows = {d: first + QUARTERS - 1 - (n(latest) - n(_quarter(d))) for d in quarters.index}
    return {d: r for d, r in rows.items() if first <= r < first + QUARTERS}


def _short(have: int, what: str, name: str, lack: Any, id: str) -> None:
    if have < QUARTERS:
        lack(f"{name}: {what} for {QUARTERS} quarters; there are {have}", "carrier", "quarterly data back seven years, or a variance", id)


def _premium_trend(form: Form, run: FilingRun, n: int, c: str, name: str, lack: Any) -> None:
    s = run[f"premium series/{c}"]
    if s.per_year != 4 or s.quarters is None:
        lack(f"{name}: earned premium and exposure by quarter", "carrier", f"{QUARTERS} quarters of premium", f"quarterly premium/{c}")
        return
    rows = _rows(s.quarters, year_quarter(run.settings.valuation), 11)
    for d, row in rows.items():
        q = s.quarters.loc[d]
        for column, v in (("D", q.earned_exposure), ("E", q.as_charged), ("F", q.at_current_rates)):
            form.put(PREMIUM, at(_block(PREMIUM, n, column), row), float(v), f"{c}, {_quarter(d)}")
    _short(len(rows), "earned premium and exposure", name, lack, f"quarterly premium/{c}")
    points = growth.points_in(run[f"premium trend/{c}"].label)
    if points in growth.CALIFORNIA_WINDOWS.points:
        form.put(PREMIUM, f"{_block(PREMIUM, n, 'D')}40", f"{points} pt", f"{c}, premium trend selected")
    else:
        lack(f"{name}: a premium trend fitted to 8, 12, 16, 20 or 24 points; the run uses '{run[f'premium trend/{c}'].label}'", "engine", "choose one with FilingRun.choose_growth", f"premium trend/{c}")
    if run.settings.trend_period is not None:
        form.put(PREMIUM, f"{_block(PREMIUM, n, 'G')}42", run.settings.trend_period, f"{c}, trend period entered in the run", replace_default=True)


def _development(form: Form, run: FilingRun, n: int, c: str, name: str, lack: Any) -> None:
    form.put(DEVELOPMENT, f"{_block(DEVELOPMENT, n, 'D')}7", f"{run[f'development/{c}'].basis.capitalize()} - Loss & DCCE", f"{c}, triangle selected")
    form.put(DEVELOPMENT, f"{_block(DEVELOPMENT, n, 'D')}8", "NA", f"{c}, defense cost is developed with losses")
    last = int(year_of(pd.Series([pd.Timestamp(run.settings.valuation)]), run.year_begins)[0])
    made = triangles(run, c)
    years = set()
    for what, t in made.items():
        for y, row in t.iterrows():
            r = TRIANGLES[what] + YEARS - 1 - (last - int(y))
            if r < TRIANGLES[what]:
                continue
            years.add(int(y))
            for age in range(12, 12 * (last - int(y) + 1) + 1, 12):
                v = row.get(age)
                form.put(DEVELOPMENT, at(_block(DEVELOPMENT, n, "BCDEFGHIJKL"[age // 12]), r), 0.0 if v is None or pd.isna(v) else float(v), f"{c}, {what}, {y} at {age} months")
    gone = [k for k in TRIANGLES if k not in made]
    if gone:
        lack(f"{name}: triangles of {', '.join(gone)}", "carrier", "claim detail, or triangles with those columns", f"triangles/{c}")
    if len(years) < YEARS:
        lack(f"{name}: triangles for {YEARS} years; there are {len(years)}", "carrier", "ten accident years at every year-end, or a variance", f"triangle years/{c}")


def _loss_trend(form: Form, run: FilingRun, n: int, c: str, name: str, outside: bool, lack: Any) -> None:
    column = lambda x: _block(TREND, n, x)
    series, chosen = run[f"trend series/{c}"], run[f"trend/{c}"]
    if series.per_year != 4 or series.quarters is None:
        lack(f"{name}: claims closed, claims reported and losses paid by quarter", "carrier", f"{QUARTERS} quarters of losses", f"quarterly losses/{c}")
        return
    rows = _rows(series.quarters, year_quarter(run.settings.valuation), 11)
    want = {"D": "earned_exposure", "E": "claims", "F": "reported", "G": "loss", "H": "closed_loss"}
    for d, row in rows.items():
        for x, k in want.items():
            if k in series.quarters:
                form.put(TREND, at(column(x), row), float(series.quarters[k][d]), f"{c}, {_quarter(d)}")
    _short(len(rows), "claims and paid losses", name, lack, f"quarterly losses/{c}")
    for k, words in (("reported", "claims reported by quarter"), ("closed_loss", "everything paid on the claims closed in each quarter, partial payments included")):
        if k not in series.quarters:
            lack(f"{name}: {words}", "carrier", "quarterly losses", f"{k}/{c}")
    picked = window(chosen.label)
    view = run[f"growth/{c}"]
    z = next((o.credibility for o in view.options if o.label == chosen.label), None) if view is not None else None
    if picked is None or z is None:
        lack(f"{name}: a loss trend the Department allows; the run uses '{chosen.label}'", "engine", "choose one with FilingRun.choose_growth", f"loss trend/{c}")
        return
    for cell, v in zip(("D40", "D41", "D42"), picked):
        form.put(TREND, column("D") + cell[1:], v, f"{c}, loss trend selected")
    form.put(TREND, f"{column('F')}43", z, f"{c}, credibility of the loss trend")
    if outside:
        q = run[f"industry trend/{c}"].quarters
        t = getattr(run.tables["industry_losses"], "frame", run.tables["industry_losses"]) if q is None else None
        if t is not None:
            t = t[(t.coverage == c)] if "coverage" in t and t.coverage.notna().any() else t
            q = t.set_index("period_start").sort_index()
        for d, row in _rows(q, _latest_industry(run), 66).items():
            for x, k in (("D", "earned_exposure"), ("E", "claims"), ("G", "loss")):
                form.put(TREND, at(column(x), row), float(q[k][d]), f"{c}, industry, {_quarter(d)}")
        for cell, v in (("95", picked[0]), ("96", "Closed"), ("97", "Paid")):
            form.put(TREND, column("D") + cell, v, f"{c}, industry trend selected")
    elif z < 1:
        lack(f"{name}: industry losses by quarter; the coverage's own claims give {z:.0%} credibility, and the state wants the rest from outside data", "carrier",
             "ISO Fast Track for California", f"industry losses/{c}")


def _latest_industry(run: FilingRun) -> int:
    t = getattr(run.tables["industry_losses"], "frame", run.tables["industry_losses"])
    known = t.period_start[t.period_start + pd.DateOffset(months=3) <= pd.Timestamp(run.settings.valuation) + pd.Timedelta(days=1)]
    return _quarter(known.max())


def compare(filled: Filled, run: FilingRun) -> tuple[Agreement, ...]:
    """Trends, credibility and development factors, as the workbook and the run have them."""
    worked, out = filled.worked_out(), []
    number = lambda sheet, cell: v if isinstance(v := worked.get((sheet, cell)), (int, float)) and not isinstance(v, bool) else None
    last = int(year_of(pd.Series([pd.Timestamp(run.settings.valuation)]), run.year_begins)[0])
    for n, c in enumerate(run.settings.coverages):
        i, d = run[f"indication/{c}"], run[f"development/{c}"]
        out += [
            Agreement(c, "premium trend", run[f"premium trend/{c}"].annual, number(PREMIUM, f"{_block(PREMIUM, n, 'E')}40")),
            Agreement(c, "loss trend", run[f"trend/{c}"].annual, number(TREND, f"{_block(TREND, n, 'H')}43")),
            Agreement(c, "credibility", i.credibility, number(CREDIBILITY, f"{'BCDEFGHIJK'[n]}19")),
        ]
        if not out[-1].agrees:  # the state adds years, up to six, until the claims reach 25% credibility
            out.append(Agreement(c, "years of experience", len(i.exhibit.years), number(CREDIBILITY, f"{'BCDEFGHIJK'[n]}23")))
        view = run[f"growth/{c}"]
        z = next((o.credibility for o in view.options if o.label == run[f"trend/{c}"].label), None) if view is not None else None
        if z is not None:
            out.append(Agreement(c, "credibility of the loss trend", z, number(CREDIBILITY, f"{'BCDEFGHIJK'[n]}7")))
        for y in i.exhibit.years:
            back = last - y.year
            if back < 6:
                out.append(Agreement(c, f"premium trend factor, {y.year}", y.premium_trend_factor, number(PREMIUM, f"{_block(PREMIUM, n, 'D')}{51 - back}")))
                out.append(Agreement(c, f"loss trend factor, {y.year}", y.loss_trend_factor, number(TREND, f"{_block(TREND, n, 'E')}{55 - back}")))
            age = 12 * (back + 1)
            if age in d.triangle.ages:
                out.append(Agreement(c, f"development factor, {y.year}", y.loss_development_factor, number(DEVELOPMENT, f"{_block(DEVELOPMENT, n, 'CDEFGHIJKL'[YEARS - 1 - back])}25")))
    return tuple(out)


__all__ = ["QUESTIONS", "TITLE", "TRIANGLES", "compare", "fill", "triangles", "window"]
