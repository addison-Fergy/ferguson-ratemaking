"""The exhibits California numbers and the Department's templates do not make.

Exhibits 1, 2, 3, 5, 7, 8 and 10 come from the Standard Exhibits Template
(``forms.ca_standard_exhibits``). The rest are the insurer's own: 4 premium
adjustment, 6 fees, 9 catastrophes, 11 ancillary income, 14 rate distribution
and 20 customer dislocation. Exhibit 5 is made here too, so the premium trend
can be read, and put in the memorandum, without the template.
"""

from __future__ import annotations

import math
from datetime import timedelta
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..california import trend_period
from ..data.aggregate import year_of, year_start
from ..plan.balance import Rebalance
from ..run import growth
from ..run.filing import FilingRun
from ..run.steps_indication import average_term
from .impact import Impact
from .sheet import TOTAL, Column, Exhibit, Live, exhibit

NOT_APPLICABLE = {  # exhibits the instructions leave out for private passenger auto, with the words the filing uses
    "exhibit 12": "Exhibit 12, Reinsurance Premium and Recoverables, does not apply: the Department allows a reinsurance provision only for earthquake and for medical malpractice facultative and excess covers, and this is private passenger auto.",
    "exhibit 15": "Exhibit 15, Rate Classification Relativities, does not apply: rating factors for private passenger auto are filed in the class plan.",
    "exhibit 21": "Exhibit 21, Insurer's Ratemaking Calculations, does not apply: it is for specialty filings under Insurance Code 2642.7.",
}


def _average_term(run: FilingRun) -> float:
    s = run.settings
    detail = run.sources.premium == "detail"
    return average_term({"settings.past_terms": s.past_terms, "settings.term_months": s.term_months} | ({"policy_transactions": run.tables["policy_transactions"]} if detail else {}), detail)


def trend_years(run: FilingRun, year: int) -> float:
    """Years of trend the run gave an experience year, for losses and premium alike."""
    s = run.settings
    last = int(year_of(pd.Series([pd.Timestamp(s.valuation)]), run.year_begins)[0])
    first = s.trend_period
    if first is None:
        first = trend_period(s.effective, (year_start(last + 1, run.year_begins) - timedelta(days=1)).date(), _average_term(run), s.in_effect_months / 12)
    return max(first + last - year, 0.0)


def _quarter(d: Any, per_year: int) -> str:
    d = pd.Timestamp(d)
    return f"{d.year} Q{(d.month + 2) // 3}" if per_year == 4 else f"{d:%b %Y} year"


def premium_trend_exhibits(run: FilingRun, c: str) -> tuple[Exhibit, ...]:
    """Exhibit 5: 27 quarters of exposure and premium, the fitted trends, the selection, and the factor for each year.

    Empty when the run has no premium series, which happens when premium has no exposures beside it.
    """
    series, chosen = run[f"premium series/{c}"], run[f"premium trend/{c}"]
    if series.quarters is None or not len(series.quarters):
        return ()
    n, unit = series.per_year, "quarters" if series.per_year == 4 else "years"
    q = series.quarters.iloc[-27:] if n == 4 else series.quarters
    average = {pd.Timestamp(d): float(v) for d, v in zip(series.data.quarter_end, series.data.average_premium)}
    ends = [d + pd.DateOffset(months=12 // n) - pd.Timedelta(days=1) for d in q.index]
    points = growth.points_in(chosen.label)
    fitted: dict[int, float] = {}
    rows_ = len(q)
    if points and n == 4 and points <= rows_:
        window = np.log([average[e] for e in ends[-points:]])
        slope, start = np.polyfit(np.arange(points), window, 1)
        fitted = {rows_ - points + k: math.exp(start + slope * k) for k in range(points)}
    charged = "as_charged" in q
    cols = [
        Column("quarter", "Quarter" if n == 4 else "Year", "text"), Column("exposure", "Earned exposures", "number", 0, "(1)"),
        *([Column("charged", "Earned premium", "money", 0, "(2)")] if charged else []), Column("level", "Earned premium at current rates", "money", 0, "(3)"),
        Column("single", f"Average, single {unit[:-1]}", "money", 2, "(3) / (1)"), Column("average", "Average, four quarters ending" if n == 4 else "Average", "money", 2, "(5)"),
        Column("fitted", f"Fitted, {points} points" if points else "Fitted", "money", 2, "(6)"),
    ]
    rows = [
        {"quarter": _quarter(d, n), "exposure": float(r.earned_exposure), "level": float(r.at_current_rates), "single": float(r.at_current_rates / r.earned_exposure) if r.earned_exposure else None,
         "average": average.get(e) if n == 1 or i >= 3 else None, "fitted": fitted.get(i)} | ({"charged": float(r.as_charged)} if charged else {})
        for i, ((d, r), e) in enumerate(zip(q.iterrows(), ends))
    ]
    live = [Live(i, "average", f"SUM({{level@{i - 3}:{i}}})/SUM({{exposure@{i - 3}:{i}}})") for i in range(3, rows_) if n == 4 and rows[i]["average"] is not None]
    if fitted:
        a = f"{{average@{rows_ - points}:{rows_ - 1}}}"  # type: ignore[operator]
        live += [Live(i, "fitted", f"GROWTH({a},,{i - rows_ + points + 1})") for i in fitted]  # type: ignore[operator]
    data = exhibit(
        f"Exhibit 5, {c}", f"Premium trend, {c}", cols, rows, live=live,
        footnotes=["premium is before the rate change this filing asks for", *([f"{rows_} {unit} are shown; the Department asks for 27 quarters"] if n != 4 or rows_ < 27 else [])],
    )
    fits = []
    for label, annual in chosen.options.items():
        k = growth.points_in(label)
        fits.append({"fit": label, "annual": annual, "allowed": "" if run.settings.method != "california" else "yes" if k in growth.CALIFORNIA_WINDOWS.points else "", "chosen": "selected" if label == chosen.label else ""})
    fit_live = [
        Live(i, "annual", f"INDEX(LOGEST({{Exhibit 5, {c}!average@{rows_ - k}:{rows_ - 1}}}),1)^4-1")
        for i, r in enumerate(fits) if n == 4 and (k := growth.points_in(r["fit"])) and k <= rows_ - 3
    ]
    names = [Column("fit", "Fit", "text"), Column("annual", "Annual change", "percent", 2), Column("allowed", "Allowed by the state", "text"), Column("chosen", "", "text")]
    why = run.choices[f"premium trend/{c}"].rationale if f"premium trend/{c}" in run.choices else ""
    selection = exhibit(
        f"Exhibit 5 selection, {c}", f"Premium trend selected, {c}", names, [*fits, {"fit": "selected", "annual": chosen.annual, "chosen": chosen.label}], live=fit_live, facts={},
        footnotes=[*([f"why: {why}"] if why else []), *([f"the state wants the points of the loss trend, which is '{run[f'trend/{c}'].label}'"] if run.settings.method == "california" else []),
                   *([f"the fitted trend lies between {chosen.range[0]:.1%} and {chosen.range[1]:.1%} a year (95% range)"] if chosen.range else []), *chosen.concerns],
    )
    out = [data, _with_mark(selection, len(fits), "annual", f"premium trend/{c}")]
    if run.settings.method == "california":
        years = run[f"indication/{c}"].exhibit.years
        rows2 = [{"year": str(y.year), "years": trend_years(run, y.year), "annual": chosen.annual, "factor": y.premium_trend_factor} for y in years]
        out.append(exhibit(
            f"Exhibit 5 factors, {c}", f"Premium trend factors, {c}",
            [Column("year", "Experience year", "text"), Column("years", "Years of trend", "factor", 3, "(1)"), Column("annual", "Annual change", "percent", 2, "(2)"), Column("factor", "Factor", "factor", 4, "(1 + (2)) ^ (1)")],
            rows2, footnotes=["from the middle of the experience year to the middle of the period the new rates cover, as the Department's Exhibit 5 counts it"]))
    return tuple(out)


def _with_mark(e: Exhibit, row: int, column: str, fact: str) -> Exhibit:
    from dataclasses import replace

    from .sheet import Mark

    return replace(e, marks=(*e.marks, Mark(row, column, fact)))


def premium_adjustment_exhibit(run: FilingRun) -> Exhibit:
    """Exhibit 4: premium brought to current rates."""
    rows = [{"coverage": c, "year": str(y.year), "premium": y.earned_premium, "factor": y.current_rate_level_factor, "level": y.earned_premium * y.current_rate_level_factor}
            for c in run.settings.coverages for y in run[f"indication/{c}"].exhibit.years]
    how = sorted({run[f"on-level/{c}"].label for c in run.settings.coverages})
    return exhibit("Exhibit 4", "Premium adjustment factor", [
        Column("coverage", "Coverage", "text"), Column("year", "Year", "text"), Column("premium", "Earned premium", "money", 0, "(1)"), Column("factor", "Current rate factor", "factor", 4, "(2)"),
        Column("level", "Earned premium at current rates", "money", 0, "(1) x (2)")], rows,
        footnotes=[f"method: {', '.join(how)}, from the rate changes in Exhibit 2"])


def fees_exhibit(run: FilingRun) -> Exhibit | None:
    """Exhibit 6: fees that count as premium, by year. None when the run has no fees table."""
    if not run.sources.fees:
        return None
    rows = [{"coverage": c, "year": str(y.year), "fees": y.fees, "premium": y.earned_premium, "share": y.fees / y.earned_premium if y.earned_premium else 0.0}
            for c in run.settings.coverages for y in run[f"indication/{c}"].exhibit.years]
    return exhibit("Exhibit 6", "Miscellaneous fees and other charges", [
        Column("coverage", "Coverage", "text"), Column("year", "Year", "text"), Column("fees", "Fees", "money", 0, "(1)", adds=True), Column("premium", "Earned premium", "money", 0, "(2)", adds=True),
        Column("share", "Fees to premium", "percent", 2, "(1) / (2)")], rows, total=True, footnotes=["a fee on the whole policy is shared among coverages by earned premium"])


def catastrophe_exhibit(run: FilingRun) -> Exhibit:
    """Exhibit 9: catastrophe losses beside premium by year, and the ratio used."""
    rows, notes = [], []
    for c in run.settings.coverages:
        s = run[f"losses/{c}"]
        now = s[(s.evaluation_date == s.evaluation_date.max()) & s["cat"].astype(bool)]
        by = (now.incurred_loss + now.incurred_alae).groupby(year_of(now.origin_start, run.year_begins)).sum()
        used = run[f"loads/{c}"]["catastrophe"]
        prem, level = run[f"premium/{c}"].earned_premium, run[f"on-level/{c}"].value
        fee = run[f"fees/{c}"] if run.sources.fees else {}
        rows += [{"coverage": c, "year": str(y), "loss": float(by.get(y, 0.0)), "premium": float(p) * level.get(y, 1.0) + fee.get(y, 0.0),
                  "ratio": float(by.get(y, 0.0)) / (float(p) * level.get(y, 1.0) + fee.get(y, 0.0)) if p else None} for y, p in prem.items()]
        rows.append({"coverage": c, "year": f"used: {used.label}", "ratio": float(used.value)})
        if float(used.value) and len(prem) < 10:
            notes.append(f"{c}: {len(prem)} years; the Department asks for at least ten for physical damage")
    return exhibit("Exhibit 9", "Catastrophe adjustment", [
        Column("coverage", "Coverage", "text"), Column("year", "Year", "text"), Column("loss", "Catastrophe loss and defense cost", "money", 0, "(1)"),
        Column("premium", "Premium at current rates", "money", 0, "(2)"), Column("ratio", "Ratio", "percent", 2, "(1) / (2)")], rows,
        footnotes=["the Department makes no catastrophe adjustment for private passenger auto liability", *notes])


def ancillary_exhibit(run: FilingRun) -> Exhibit:
    """Exhibit 11: the ancillary income provision in the permitted range."""
    ca = run.settings.california or {}
    rows = []
    for c in run.settings.coverages:
        y, r = run[f"indication/{c}"].exhibit.years[-1], ca[c].ancillary_income
        rows.append({"coverage": c, "premium": y.projected_premium, "ratio": r, "income": r * y.projected_premium})
    return exhibit("Exhibit 11", "Ancillary income", [
        Column("coverage", "Coverage", "text"), Column("premium", "Adjusted earned premium, latest year", "money", 0, "(1)", adds=True), Column("ratio", "Ancillary income to premium", "percent", 3, "(2)"),
        Column("income", "Ancillary income", "money", 0, "(1) x (2)", adds=True)], rows, total=True, footnotes=["finance charges, NSF fees and dues that are not premium"])


def distribution_exhibit(run: FilingRun, balance: Rebalance | None = None, impact: Impact | None = None) -> Exhibit:
    """Exhibit 14: where the overall change comes from, coverage by coverage."""
    rows = []
    for c in run.settings.coverages:
        i, y = run[f"indication/{c}"], run[f"indication/{c}"].exhibit.years[-1]
        row = {"coverage": c, "premium": y.projected_premium, "indicated": i.credibility_weighted_change, "filed": float(run[f"filed/{c}"].value)}
        row["after"] = y.projected_premium * (1 + row["filed"])
        if balance is not None and c in balance.current:
            row |= {"inforce": balance.current[c], "factors": balance.before[c] / balance.current[c] - 1, "base": balance.solve.factor[c] - 1,
                    "newforce": balance.solve.achieved[c]}
        rows.append(row)
    overall = run["overall change"]
    total: dict[str, Any] = {"indicated": overall["credibility weighted"], "filed": overall["filed"]}
    cols = [Column("coverage", "Coverage", "text"), Column("premium", "Adjusted earned premium", "money", 0, "(1)", adds=True),
            Column("indicated", "Highest permitted change" if run.settings.method == "california" else "Indicated change", "percent", 1, "(2)"),
            Column("filed", "Proposed change", "percent", 1, "(3)"), Column("after", "Premium after the change", "money", 0, "(1) x (1 + (3))", adds=True)]
    notes = ["premium, indicated and proposed changes are those of page 4 of the application"]
    if balance is not None:
        now, before = sum(balance.current.values()), sum(balance.before.values())
        cols += [Column("inforce", "In-force premium today", "money", 0, "(5)", adds=True), Column("factors", "From rating factors", "percent", 2, "(6)"), Column("base", "From base rates", "percent", 2, "(7)"),
                 Column("newforce", "In-force premium, proposed", "money", 0, "(8)", adds=True)]
        total |= {"factors": before / now - 1, "base": sum(balance.solve.achieved.values()) / before - 1}
        notes += [f"in-force premium is the book as it stands on {run.settings.valuation:%B %-d, %Y}; every policy is priced on both plans"]
    n = len(rows)
    live = (Live(TOTAL, "indicated", f"SUMPRODUCT({{premium@0:{n - 1}}},{{indicated@0:{n - 1}}})/SUM({{premium@0:{n - 1}}})"), Live(TOTAL, "filed", "{after@total}/{premium@total}-1"))
    return exhibit("Exhibit 14", "Rate distribution", cols, rows, total=total, footnotes=notes, live=live,
                   facts={"premium": "premium at current rates/{}", "indicated": "credibility weighted change/{}", "filed": "filed change/{}"},
                   total_facts={"premium": "premium at current rates", "indicated": "overall credibility weighted change", "filed": "overall filed change"})


def base_rate_exhibit(run: FilingRun, proposed: Any) -> Exhibit | None:
    """Current and proposed base rates by coverage, for Exhibit 14."""
    current, rows = run.current_plan, []
    for name in current.base_tables:
        new = dict(proposed.table(name).rows)
        rows += [{"table": name, "cell": ", ".join(map(str, k)) or "all", "now": float(v), "new": float(new[k]), "change": float(new[k]) / float(v) - 1 if v else None} for k, v in current.table(name).rows if k in new]
    if not rows:
        return None
    return exhibit("Exhibit 14 base rates", "Base rates", [
        Column("table", "Table", "text"), Column("cell", "Rate", "text"), Column("now", "Current", "money", 2, "(1)"), Column("new", "Proposed", "money", 2, "(2)"), Column("change", "Change", "percent", 1, "(2) / (1) - 1")], rows)


def customer_exhibit(run: FilingRun, before: np.ndarray, after: np.ndarray, *, id: str = "Exhibit 20", title: str = "Customer dislocation, all coverages", facts: bool = False, width: float = 0.05) -> Exhibit:
    """Exhibit 20: every policy by size of change, in 5% steps with no open-ended step."""
    held = before > 0
    a, b = before[held], after[held]
    change = np.round(b / a - 1.0, 10)
    step = np.where(change == 0, 0, np.where(change > 0, np.ceil(change / width - 1e-9), np.floor(change / width + 1e-9))).astype(int)
    rows = []
    for k in range(min(int(step.min()), 0), max(int(step.max()), 0) + 1):
        on = step == k
        label = "no change" if k == 0 else f"more than {(k - 1) * width:.0%}, up to {k * width:.0%}" if k > 0 else f"less than {(k + 1) * width:.0%}, down to {k * width:.0%}"
        x, y, n = float(a[on].sum()), float(b[on].sum()), int(on.sum())
        rows.append({"band": label.replace("-0%", "0%"), "policies": n, "share": n / len(a), "now": x, "new": y}
                    | ({"anow": x / n, "anew": y / n, "average": y / x - 1, "highest": float(change[on].max())} if n else {}))
    s = run.settings
    n, x, y = len(a), float(a.sum()), float(b.sum())
    last = len(rows) - 1
    total = {"share": 1.0, "anow": x / n, "anew": y / n, "average": y / x - 1, "highest": float(change.max())}
    live = (*(Live(i, "share", f"{{policies@{i}}}/{{policies@total}}") for i in range(last + 1)), Live(TOTAL, "share", f"SUM({{share@0:{last}}})"), Live(TOTAL, "anow", "{now@total}/{policies@total}"),
            Live(TOTAL, "anew", "{new@total}/{policies@total}"), Live(TOTAL, "average", "{new@total}/{now@total}-1"), Live(TOTAL, "highest", f"MAX({{highest@0:{last}}})"))
    return exhibit(id, title, [
        Column("band", "Change", "text"), Column("policies", "Policies", "number", 0, "(1)", adds=True), Column("share", "Share of policies", "percent", 1, "(2)"), Column("now", "Current premium", "money", 0, "(3)", adds=True),
        Column("new", "Proposed premium", "money", 0, "(4)", adds=True), Column("anow", "Current average", "money", 0, "(3) / (1)"), Column("anew", "Proposed average", "money", 0, "(4) / (1)"),
        Column("average", "Average change", "percent", 1, "(4) / (3) - 1"), Column("highest", "Highest change", "percent", 1, "(8)")], rows, total=total, live=live,
        footnotes=[f"policies in force on {s.valuation:%B %-d, %Y}, priced on the current and the proposed plan, before any cap on renewals"],
        total_facts={"policies": "policies in force", "now": "in-force premium, current", "new": "in-force premium, proposed uncapped", "average": "overall rate impact, uncapped"} if facts else None)


def increase_profile_exhibit(run: FilingRun, impact: Impact, over: float = 0.25, count: int = 10) -> Exhibit:
    """The policies above ``over``: how many, and what they have in common that the rest do not."""
    high = impact.change > over + 1e-12
    why = np.array(impact.main_reason(), dtype=object)
    rows = []
    for reason in sorted({w for w, h in zip(why, high) if h and w}, key=lambda r: -int((why[high] == r).sum()))[:count]:
        on = high & (why == reason)
        a, b = float(impact.current[on].sum()), float(impact.proposed[on].sum())
        rows.append({"what": reason, "policies": int(on.sum()), "share": float(on.sum()) / int(high.sum()), "average": b / a - 1, "highest": float(impact.change[on].max())})
    return exhibit("Exhibit 20 increases", f"Customers with increases over {over:.0%}", [
        Column("what", "Main reason", "text"), Column("policies", "Policies", adds=True), Column("share", "Share of these policies", "percent", 1), Column("average", "Average change", "percent", 1),
        Column("highest", "Highest change", "percent", 1)], rows, total={} if rows else None,
        footnotes=[f"{int(high.sum()):,} of {len(high):,} policies, {high.mean():.1%}, rise by more than {over:.0%}",
                   "a policy's main reason is the one table whose change, on its own, moves its premium most in the direction it moved"])


def state_exhibits(run: FilingRun, balance: Rebalance | None = None, impact: Impact | None = None, proposed: Any = None) -> tuple[Exhibit, ...]:
    """Every exhibit above that this run can make, in the state's order."""
    trend = [e for c in run.settings.coverages for e in premium_trend_exhibits(run, c)]
    out: list[Exhibit | None] = [premium_adjustment_exhibit(run), *trend, fees_exhibit(run), catastrophe_exhibit(run), ancillary_exhibit(run), distribution_exhibit(run, balance, impact)]
    if proposed is not None:
        out.append(base_rate_exhibit(run, proposed))
    if impact is not None:
        out.append(customer_exhibit(run, impact.current, impact.proposed, facts=True))
        out += [customer_exhibit(run, *impact.by_coverage[c], id=f"Exhibit 20, {c}", title=f"Customer dislocation, {c}") for c in run.settings.coverages if c in impact.by_coverage and (impact.by_coverage[c][0] > 0).any()]
        if (impact.change > 0.25 + 1e-12).any():
            out.append(increase_profile_exhibit(run, impact))
    return tuple(e for e in out if e is not None)


__all__ = ["NOT_APPLICABLE", "customer_exhibit", "premium_trend_exhibits", "state_exhibits", "trend_years"]
