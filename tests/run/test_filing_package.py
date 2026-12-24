"""The synthetic carrier's whole filing package, and every way it could stop agreeing with itself."""
import random
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from ferguson_ratemaking.exhibit_checks import DislocationRow, check_dislocation_rows
from ferguson_ratemaking.exhibits.consistency import check_consistency
from ferguson_ratemaking.exhibits.filing import facts, package
from ferguson_ratemaking.exhibits.impact import dislocation_exhibit, pick_samples, policy_impact
from ferguson_ratemaking.exhibits.sheet import TOTAL, Statement
from ferguson_ratemaking.run.choices import Choice, Pick
from ferguson_ratemaking.run.filing import ExpenseRule, FilingRun, Settings

COVERAGES = ("BI", "PD", "MP", "UM", "Comp", "Coll")
RULES = {"commission": ExpenseRule(), "other_acquisition": ExpenseRule(fixed=0.5), "general": ExpenseRule("earned", 0.75), "premium_tax": ExpenseRule(),
         "licenses_fees": ExpenseRule(), "excluded_expense": ExpenseRule(include=False), "installment_fee_income": ExpenseRule(include=False)}


@pytest.fixture(scope="module")
def run(carrier):
    low = {"0-999", "1000-1999", "2000-2999"}
    newer = carrier["plan"].table("PD annual_mileage").map_values(lambda cells, v: round(v * 1.15, 4) if low & set(map(str, cells)) else v)
    changes = zip(COVERAGES, (0.09, 0.06, 0.0, 0.03, -0.04, 0.06))
    return FilingRun(Settings(COVERAGES, date(2025, 12, 31), date(2026, 7, 1), years=3, loss_cap=100_000.0, expense_rules=RULES), carrier["tables"],
                     [Choice(f"filed change/{c}", x, "actuary", "market") for c, x in changes] + [Choice("loss trend/UM", 0.08, "actuary", "same as BI")],
                     current_plan=carrier["plan"], book=carrier["book"], new_factors=[newer], clock=lambda: "t").complete()


@pytest.fixture(scope="module")
def pack(run):
    return package(run, maximum_increase=0.05)


def test_the_package_agrees_with_itself(pack):
    r = pack.check()
    assert r.clean and r.checked > 3000
    assert {p.table for p in pack.manual.changed} == {"BI base rate", "PD base rate", "UM base rate", "Comp base rate", "Coll base rate", "PD annual_mileage"}
    assert pack.manual.rule_changes == ()


def test_any_edited_number_is_caught(pack):
    """One display unit, in any cell of any document."""
    rng = random.Random(7)
    for d in pack.documents:
        cells = [(i, c) for i, r in enumerate((*d.rows, *((d.total,) if d.total else ()))) for c in d.columns if isinstance(r.get(c.key), (int, float))]
        if not cells:
            continue
        i, c = rng.choice(cells)
        row = TOTAL if i == len(d.rows) else i
        edited = pack.with_exhibit(d.with_cell(row, c.key, d.cell(row, c.key) + 10.0 ** -c.places))
        assert edited.check().mismatches, (d.id, i, c.key)


def test_two_documents_are_compared_without_the_run(pack):
    """Every fact said twice is caught when one of the two is off, wherever the two are."""
    said = {}
    for d in pack.documents:
        for m in d.marks:
            if not isinstance(d.cell(m.row, m.column), (str, type(None))):
                said.setdefault(m.fact, []).append((d, m))
    twice = {k: v for k, v in said.items() if len({d.id for d, _ in v}) > 1}
    pairs = {frozenset((a[0].id, b[0].id)) for v in twice.values() for a in v for b in v if a[0].id != b[0].id}
    assert len(twice) > 60 and len(pairs) > 40
    for fact, where in twice.items():
        (a, _), (b, m) = where[0], next(w for w in where if w[0].id != where[0][0].id)
        unit = 10.0 ** -max(0, min(x.column(k.column).places for x, k in where))
        wrong = b.with_cell(m.row, m.column, b.cell(m.row, m.column) + 2 * unit)
        assert fact in {x.fact for x in check_consistency([a, wrong]).mismatches}, fact


def test_a_memo_joins_the_check(pack, run):
    memo = [Statement("Memo", "opening", "overall filed change", round(run["overall change"]["filed"], 3), 3), Statement("Memo", "page 4", "loss trend/BI", 0.05, 2)]
    r = pack.check(memo)
    assert {m.fact for m in r.mismatches} == {"loss trend/BI"}
    assert not pack.check([Statement("Memo", "page 9", "a number nobody has", 1.0, 0)]).clean


def test_exhibits_from_an_older_run_do_not_pass(pack, run):
    later = package(run.choose("profit provision", 0.04, "actuary"), maximum_increase=0.05)
    mixed = later.with_exhibit(pack.exhibit("Change, BI"))
    assert {"profit provision", "indicated change/BI"} <= {m.fact for m in mixed.check().mismatches}


def test_impact_adds_up_and_ties_to_the_book(pack):
    i = pack.impact
    for name, after in (("uncapped", i.proposed), ("capped", i.capped)):
        e = pack.exhibit(f"Rate impact, {name}")
        assert sum(r["policies"] for r in e.rows) == len(i.rows) == e.total["policies"]
        assert e.total["proposed"] == pytest.approx(after.sum())
        bands = [r for r in e.rows if r["policies"] and r["band"] != "no change"]
        low = lambda s: float(s.split("%")[0]) / 100
        rows = [DislocationRow(low(r["band"]), low(r["band"]) + 0.05, r["policies"], r["current"], r["proposed"], average_dollar_change=r["dollars"], shown_change=r["average"]) for r in bands]
        assert check_dislocation_rows(rows, change_decimals=3) == []
    assert i.capped_change.max() <= 0.05 + 1e-12 < i.change.max()
    # each driver alone, multiplied together, comes back to the whole change (rounding of premiums aside)
    product = np.prod([1 + e for e in i.effects.values()], axis=0) - 1
    assert np.abs(product - i.change).max() < 0.01
    # the policies that moved most did so because of the mileage factor and base rates, and the reasons say one of them
    assert set(i.main_reason()) <= {"base rates", "PD annual_mileage", ""}


def test_no_change_has_its_own_line(pack):
    same = policy_impact(pack.impact.current_plan, pack.impact.current_plan, pack.impact.book)
    e = dislocation_exhibit(same)
    assert [(r["band"], r["policies"]) for r in e.rows] == [("no change", len(same.rows))] and same.effects == {}


def test_wide_changes_fall_in_open_ended_lines(pack):
    i = replace(pack.impact, proposed=pack.impact.current * np.linspace(0.3, 2.0, len(pack.impact.rows)), effects={})
    e = dislocation_exhibit(i)
    assert e.rows[0]["band"] == "-50% or less" and e.rows[-1]["band"] == "more than +50%"
    assert sum(r["policies"] for r in e.rows) == len(i.rows) and check_consistency([e], None).mismatches == ()


def test_sample_risks_cover_the_range_and_show_every_step(pack):
    i, s = pack.impact, pack.samples
    assert len(s) == 10 and [x.row for x in s] == pick_samples(i)
    assert s[0].change == pytest.approx(i.change.min()) and s[-1].change == pytest.approx(i.change.max())
    for x in s:
        assert len(x.worksheet.rows) == len(x.proposed.lines) == len(x.current.lines)
        assert x.worksheet.total["r1"] == x.proposed.premium


def test_facts_come_from_the_steps(run, pack):
    f = facts(run)
    assert f["filed change/BI"] == 0.09 and f["overall filed change"] == run["overall change"]["filed"]
    # filing 4.9% overall: weighted by historical premium in the run, measured on today's book in the rate impact
    assert pack.facts["overall rate impact, uncapped"] == pytest.approx(f["overall filed change"], abs=0.005)


def test_a_run_without_a_plan_still_has_its_indication_exhibits(run):
    p = package(run.with_settings(plan_changes=False).choose("ultimate method/BI", "cape cod", "actuary").choose("loss trend/BI", Pick("none"), "actuary"))
    assert p.manual is None and p.samples == () and p.check().mismatches == ()
    assert p.exhibit("Ultimates, BI").footnotes == ("selected method: cape cod",)
