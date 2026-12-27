"""Fixed and variable expense by coverage."""
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from ferguson_ratemaking.run.choices import Choice
from ferguson_ratemaking.run.filing import ExpenseRule, FilingRun, Settings
from ferguson_ratemaking.run.graph import StepFailed
from ferguson_ratemaking.run.store import load_run, replay, save_run

OTHERS = {k: ExpenseRule() for k in ("commission", "other_acquisition", "premium_tax", "licenses_fees")} | {
    k: ExpenseRule(include=False) for k in ("excluded_expense", "installment_fee_income")}
COVERAGES = ("BI", "PD", "MP", "UM", "Comp", "Coll")
TRENDS = [Choice(f"loss trend/{c}", 0.05, "actuary", "test") for c in COVERAGES]


def run_with(carrier, rule, **tables):
    s = Settings(COVERAGES, date(2025, 12, 31), date(2026, 7, 1), years=3, loss_cap=100_000.0, plan_changes=False, expense_rules=OTHERS | {"general": rule})
    return FilingRun(s, carrier["tables"] | tables, TRENDS)


def dollars(run, part):
    """General expense over all coverages, in dollars."""
    return sum(run[f"expenses/{c}"].by_category["general"][part] * run[f"premium/{c}"].earned_premium[[2023, 2024, 2025]].sum() for c in COVERAGES)


def test_spread_by_exposure(carrier):
    flat, spread = (run_with(carrier, ExpenseRule("earned", 0.7, spread=x)) for x in ("premium", "exposure"))
    total = carrier["tables"]["expenses"].frame
    total = total[(total.category == "general") & total.calendar_year.between(2023, 2025)].amount.sum()
    # the same money in total, the same fixed part, divided differently
    for r in (flat, spread):
        assert dollars(r, 0) == pytest.approx(total) and dollars(r, 1) == pytest.approx(0.7 * total)
    # the same fixed dollars for a car whichever coverage it is, and one variable ratio
    x = {c: spread[f"expenses/{c}"] for c in COVERAGES}
    cost = [e.fixed_per_exposure[2025] for e in x.values()]
    assert max(cost) == pytest.approx(min(cost))
    assert len({round(e.by_category["general"][2], 12) for e in x.values()}) == 1
    # medical payments has the smallest premium, so nearly all of its general expense is fixed
    ratio, fixed, _ = x["MP"].by_category["general"]
    assert fixed / ratio > 0.9 and fixed > flat["expenses/MP"].fixed


def test_it_does_not_depend_on_how_the_carrier_split_the_total(carrier):
    e = carrier["tables"]["expenses"].frame
    whole = e.groupby(["calendar_year", "category"]).amount.sum().reset_index()
    rule = ExpenseRule("earned", 0.7, spread="exposure")
    a, b = run_with(carrier, rule), run_with(carrier, rule, expenses=whole)
    for c in COVERAGES:
        assert b[f"expenses/{c}"].by_category["general"] == pytest.approx(a[f"expenses/{c}"].by_category["general"])


def test_a_share_for_each_coverage(carrier, tmp_path):
    rule = ExpenseRule("earned", {"BI": 0.6, "PD": 0.6, "MP": 0.95, "UM": 0.9, "Comp": 0.6, "Coll": 0.4})
    run = run_with(carrier, rule)
    ratio, fixed, variable = run["expenses/MP"].by_category["general"]
    assert fixed == pytest.approx(0.95 * ratio) and variable == pytest.approx(0.05 * ratio)
    saved = save_run(run, tmp_path)
    assert replay(saved).same and load_run(saved).settings == run.settings
    with pytest.raises(StepFailed, match="no fixed share for UM"):
        run_with(carrier, ExpenseRule("earned", {"BI": 0.6}))["expenses/UM"]


def test_one_share_for_a_coverage_that_plainly_differs_is_said(carrier):
    run = run_with(carrier, ExpenseRule("earned", 0.7))
    said = {c.item: c.message for c in run.concerns if c.item.startswith("expenses/")}
    assert "expenses/MP" in said and "general is" in said["expenses/MP"] and "expenses/Coll" not in said
    assert "expense warnings" in {r.item for r in run.review()}
    assert not [c for c in run_with(carrier, ExpenseRule("earned", 0.7, spread="exposure")).concerns if c.item.startswith("expenses/")]


def test_rules_that_make_no_sense_are_refused():
    with pytest.raises(ValueError, match="between 0 and 1"):
        ExpenseRule(fixed=75)
    with pytest.raises(ValueError, match="premium or exposure"):
        ExpenseRule(spread="cars")
    with pytest.raises(ValueError, match="not both"):
        ExpenseRule(fixed={"BI": 0.5}, spread="exposure")
