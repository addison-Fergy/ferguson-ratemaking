"""Every step of a filing run, in order, with what each one uses.

A step reads only the results it names in ``needs`` and gives back one result,
so the run can redo exactly what a change affects. The calculations are in
``steps_experience`` and ``steps_indication``; factors and the proposed plan are here.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd

from ..capping import dislocation
from ..plan.balance import rebalance
from ..plan.charged import NAME as CHARGED, ChargedCheck, check_charged
from ..plan.model import Plan
from .factors import EXPERIENCE, FactorSelection, FactorStudy, factor_evidence, select_factors
from .results import Impact
from .settings import DETAIL, Settings, Sources
from .graph import Step
from .growth import CALIFORNIA_WINDOWS
from .steps_experience import (
    _checks,
    _reports,
    _gate,
    _premium,
    _premium_totals,
    _loss_totals,
    _losses,
    _development,
    _on_level,
    _on_level_totals,
    _trend,
    _growth,
    _premium_series,
    _premium_trend,
    _industry_series,
    _trend_series,
    _ultimates,
)
from .steps_indication import _expenses, _fees, _loads, _years, _profit, _outside_loads, _indication, _filed, _overall


def _factor_evidence(study: FactorStudy):
    def step(g: Mapping[str, Any]) -> Any:
        return factor_evidence(
            study,
            g["new plan"].table(study.table),
            {m: g[f"model/{m}"] for m in study.models},
            None if study.model else g[EXPERIENCE],
            float(g["choice.full credibility claims"]),
        )

    return step


def _factors(name: str):
    def step(g: Mapping[str, Any]) -> FactorSelection:
        return select_factors(g["new plan"].table(name), g[f"factor evidence/{name}"], g[f"choice.factors/{name}"])

    return step


def factor_steps(studies: Sequence[FactorStudy]) -> list[Step]:
    out = []
    for s in studies:
        needs = tuple(f"model/{m}" for m in dict.fromkeys(s.models)) or (EXPERIENCE,)
        out += [
            Step(
                f"factor evidence/{s.table}",
                _factor_evidence(s),
                ("new plan", f"study/{s.table}", *needs, "choice.full credibility claims"),
                f"Indicated factors, {s.table}",
            ),
            Step(
                f"factors/{s.table}",
                _factors(s.table),
                ("new plan", f"factor evidence/{s.table}", f"choice.factors/{s.table}"),
                f"Selected factors, {s.table}",
            ),
        ]
    return out


def _manual_check(g: Mapping[str, Any]) -> ChargedCheck:
    """The manual against the premiums charged, for policies rated since the last rate change."""
    r, plan = g["rate_changes"], g["current plan"]
    r = r[r.effective_date < pd.Timestamp(g["settings.effective"])]
    days = [d for d in (r.effective_date.max(), plan.effective_new, *((r.renewal_date.max(),) if "renewal_date" in r else ()), plan.effective_renewal) if d is not None and d == d]
    return check_charged(plan, g["book"], g["charged_premium"], since=max(map(pd.Timestamp, days)) if days else None)


def _manual_gate(g: Mapping[str, Any]) -> str:
    """New rates are not built on a manual that does not give today's premiums."""
    check: ChargedCheck = g["rate manual check"]
    reason = (g["settings.accepted"] or {}).get(CHARGED, "")
    if check.status == "differs" and not reason:
        raise ValueError(f"the rate manual does not give the premiums customers are charged: {check.message}. Fix the manual, or accept '{CHARGED}' with a reason")
    return reason if check.status == "differs" else ""


def _proposed(coverages: Sequence[str], studied: Sequence[str] = ()):
    def step(g: Mapping[str, Any]) -> tuple[Plan, Impact]:
        current: Plan = g["current plan"]
        new = g["new plan"]
        for t in (*g["new factors"], *(g[f"factors/{n}"].table for n in studied)):
            new = new.with_table(t)
        out = rebalance(current, new, g["book"], {c: g[f"filed rate/{c}"] for c in coverages if c in current.coverages})
        a, b = out.current_book.premium[out.counted], out.solve.rated.premium[out.counted]
        paying = a > 0
        return out.solve.plan, Impact(
            out.change,
            out.overall_change,
            dislocation(a[paying].tolist(), b[paying].tolist()),
            int(out.counted.sum()),
            len(out.excluded),
            a,
            b,
        )

    return step


def filing_steps(
    s: Settings, has_plan: bool, sources: Sources = DETAIL, studies: Sequence[FactorStudy] = (), reports: Sequence[str] = ()
) -> list[Step]:
    data = sources.tables
    detail = sources.detail
    rule = CALIFORNIA_WINDOWS if s.method == "california" else None
    steps = [
        *(
            (Step("report comparison", _reports(data, reports), (*data, *reports, "report definitions", "settings.valuation", "settings.year_begins"), "Summary reports against the detail"),)
            if reports
            else ()
        ),
        Step(
            "data checks",
            _checks,
            (*data, "rate_changes", *(("expenses",) if sources.expenses else ()), *(("charged_premium",) if sources.charged else ()), *(("report comparison",) if reports else ()), "extra checks", "loading exceptions", "settings.valuation", "settings.year_begins", "settings.line"),
            "Data checks",
        ),
        Step("data accepted", _gate, ("data checks", "settings.accepted"), "Data checks"),
        Step("profit provision", _profit, ("settings.target_return", "choice.profit provision"), "Profit provision"),
    ]
    for c in s.coverages:
        k = lambda *names: tuple(f"choice.{n}/{c}" for n in names)
        steps += [
            Step(
                f"premium/{c}",
                _premium(c),
                ("data accepted", "policy_transactions", "settings.valuation", "settings.year_begins"),
                f"Premium, {c}",
            )
            if sources.premium == "detail"
            else Step(
                f"premium/{c}",
                _premium_totals(c),
                ("data accepted", "premium_summary", "settings.valuation", "settings.year_begins"),
                f"Premium, {c}",
            ),
            Step(
                f"losses/{c}",
                _losses(c),
                ("data accepted", "claims", "claim_transactions", "settings.valuation", "settings.loss_cap", "settings.year_begins"),
                f"Losses, {c}",
            )
            if sources.losses == "detail"
            else Step(
                f"losses/{c}",
                _loss_totals(c),
                ("data accepted", "loss_summary", "settings.valuation", "settings.loss_cap", "settings.year_begins"),
                f"Losses, {c}",
            ),
            Step(
                f"development/{c}",
                _development(c),
                (f"losses/{c}", f"premium/{c}", *k("development", "tail", "loss basis")),
                f"Loss development, {c}",
            ),
            Step(
                f"on-level/{c}",
                _on_level(c),
                (
                    "policy_transactions",
                    "rate_changes",
                    "settings.valuation",
                    "settings.effective",
                    "settings.year_begins",
                    f"premium/{c}",
                    *k("on-level method"),
                ),
                f"Premium at current rates, {c}",
            )
            if sources.premium == "detail"
            else Step(
                f"on-level/{c}",
                _on_level_totals(c),
                (
                    "rate_changes",
                    "settings.effective",
                    "settings.past_terms",
                    "settings.term_months",
                    "settings.year_begins",
                    f"premium/{c}",
                    *k("on-level method"),
                ),
                f"Premium at current rates, {c}",
            ),
            Step(
                f"trend series/{c}",
                _trend_series(c, sources),
                (
                    "data accepted",
                    *data,
                    "settings.valuation",
                    *(() if detail else (f"losses/{c}", f"premium/{c}", "settings.year_begins")),
                ),
                f"Loss trend, {c}",
            ),
            *(
                (
                    Step(
                        f"industry trend/{c}",
                        _industry_series(c),
                        ("data accepted", "industry_losses", "settings.valuation"),
                        f"Loss trend, {c}",
                    ),
                )
                if c in sources.industry
                else ()
            ),
            Step(
                f"premium series/{c}",
                _premium_series(c, sources),
                ("data accepted", "policy_transactions", "rate_changes", f"on-level/{c}", "settings.valuation", "settings.effective", "settings.year_begins")
                if sources.premium == "detail"
                else (
                    "data accepted",
                    "premium_summary",
                    "rate_changes",
                    f"premium/{c}",
                    f"on-level/{c}",
                    "settings.valuation",
                    "settings.effective",
                    "settings.past_terms",
                    "settings.term_months",
                    "settings.year_begins",
                ),
                f"Premium trend, {c}",
            ),
            Step(
                f"growth/{c}",
                _growth(c, s.coverages, c in sources.industry, rule),
                (
                    *(f"trend series/{x}" for x in s.coverages),
                    *((f"industry trend/{c}",) if c in sources.industry else ()),
                    f"premium series/{c}",
                    "settings.method",
                ),
                f"Allowed growth, {c}",
            ),
            Step(
                f"premium trend/{c}",
                _premium_trend(c, rule is not None),
                (f"premium series/{c}", *((f"trend/{c}",) if rule else ()), "settings.method", *k("premium trend")),
                f"Premium trend, {c}",
            ),
            *(
                (Step(f"fees/{c}", _fees(c, sources), (*data, f"premium/{c}", "settings.valuation", "settings.year_begins"), f"Fees, {c}"),)
                if sources.fees
                else ()
            ),
            Step(
                f"trend/{c}",
                _trend(c, s.coverages, c in sources.industry, rule),
                (
                    f"growth/{c}",
                    *(f"trend series/{x}" for x in s.coverages),
                    *((f"industry trend/{c}",) if c in sources.industry else ()),
                    "settings.method",
                    *k("loss trend"),
                ),
                f"Loss trend, {c}",
            ),
            Step(
                f"ultimates/{c}",
                _ultimates(c, s.method == "california"),
                (
                    "settings.method",
                    f"losses/{c}",
                    f"development/{c}",
                    f"premium/{c}",
                    f"on-level/{c}",
                    f"trend/{c}",
                    *k("ultimate method", "expected loss ratio"),
                ),
                f"Ultimate losses, {c}",
            ),
            Step(
                f"expenses/{c}",
                _expenses(c, sources),
                (
                    *(("expenses",) if sources.expenses else ()),
                    *data,
                    f"premium/{c}",
                    "settings.expense_rules",
                    "settings.ulae_category",
                    "settings.valuation",
                    "settings.year_begins",
                    *(() if sources.losses == "detail" else ("settings.loss_cap",)),
                ),
                f"Expenses, {c}",
            ),
            Step(
                f"years/{c}",
                _years(c, s.method == "california"),
                ("settings.years", *((f"ultimates/{c}", f"premium/{c}", "choice.full credibility claims") if s.method == "california" else ())),
                f"Years of data, {c}",
            ),
            Step(
                f"loads/{c}",
                _loads(c, sources.fees),
                (
                    f"losses/{c}",
                    f"premium/{c}",
                    f"on-level/{c}",
                    *((f"fees/{c}",) if sources.fees else ()),
                    f"years/{c}",
                    "settings.year_begins",
                    *k("excess load", "catastrophe ratio"),
                ),
                f"Large loss and catastrophe loads, {c}",
            ),
            Step(
                f"outside loads/{c}",
                _outside_loads(c),
                ("settings.modeled_cat", "settings.reinsurance"),
                f"Modeled catastrophe and reinsurance, {c}",
            ),
            Step(
                f"indication/{c}",
                _indication(c, s.method, sources.fees, sources.premium == "detail"),
                (
                    f"premium/{c}",
                    f"on-level/{c}",
                    f"trend/{c}",
                    f"ultimates/{c}",
                    f"expenses/{c}",
                    f"loads/{c}",
                    f"premium trend/{c}",
                    *((f"fees/{c}",) if sources.fees else ()),
                    f"years/{c}",
                    "settings.year_begins",
                    "settings.term_months",
                    "settings.in_effect_months",
                    "settings.effective",
                    "profit provision",
                    f"outside loads/{c}",
                    "choice.full credibility claims",
                    *k("complement"),
                    *(
                        k("fixed expense", "fixed expense trend", "outside pure premium")
                        if s.method == "pure premium"
                        else ("settings.california", "settings.valuation", "settings.trend_period", "settings.past_terms", *(("policy_transactions",) if sources.premium == "detail" else ()))
                        if s.method == "california"
                        else ()
                    ),
                ),
                f"Indication, {c}",
            ),
            Step(f"filed/{c}", _filed(c), (f"indication/{c}", *k("filed change")), f"Filed change, {c}"),
            # the number alone, so an indication that moves under a hand-entered change does not rebuild the plan
            Step(f"filed rate/{c}", lambda g, c=c: float(g[f"filed/{c}"].value), (f"filed/{c}",), f"Filed change, {c}"),
        ]
    each = tuple(f"{n}/{c}" for c in s.coverages for n in ("premium", "on-level", "indication", "filed"))
    steps.append(Step("overall change", _overall(s.coverages), each, "Overall change"))
    steps += factor_steps(studies)
    if has_plan:
        studied = [x.table for x in studies]
        if sources.charged:
            steps += [
                Step("rate manual check", _manual_check, ("current plan", "book", "charged_premium", "rate_changes", "settings.effective"), "Rate manual check"),
                Step("rate manual accepted", _manual_gate, ("rate manual check", "settings.accepted"), "Rate manual check"),
            ]
        steps.append(
            Step(
                "proposed plan",
                _proposed(s.coverages, studied),
                (
                    "current plan",
                    "new plan",
                    "new factors",
                    *(f"factors/{t}" for t in studied),
                    "book",
                    *(("rate manual accepted",) if sources.charged else ()),
                    *(f"filed rate/{c}" for c in s.coverages),
                ),
                "Proposed rating plan",
            )
        )
    return steps
