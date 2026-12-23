"""Exhibits, rate pages, factor support, state data and the model checklist, by hand."""
import importlib.util
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest

from ferguson_ratemaking.exhibits.consistency import check_consistency
from ferguson_ratemaking.exhibits.factors import factor_support
from ferguson_ratemaking.exhibits.model_review import checklist, checklist_exhibit, review
from ferguson_ratemaking.exhibits.pages import check_pages, plan_from_pages, rate_manual, rate_page, rule_changes, with_page
from ferguson_ratemaking.exhibits.sheet import TOTAL, Column, Exhibit, Statement, exhibit
from ferguson_ratemaking.exhibits.states import UnknownRequirement, for_filing, notices, parse, require, requirements, stale
from ferguson_ratemaking.plan import Rounding, Table

COLS = [Column("cov", "Coverage", "text"), Column("premium", "Premium", "money", adds=True), Column("change", "Change", "percent", 1)]


def summary(id="Summary", bi=0.0625, total=0.0412):
    return exhibit(id, id, COLS, [{"cov": "BI", "premium": 1000.4, "change": bi}, {"cov": "PD", "premium": 2000.4, "change": 0.03}], total={"change": total},
                   facts={"change": "filed change/{}"}, total_facts={"change": "overall filed change"})


# ---- the exhibit itself ----------------------------------------------------------

def test_display_rounds_half_up_like_a_spreadsheet():
    e = summary()
    assert e.table() == [["Coverage", "Premium", "Change"], ["BI", "$1,000", "6.3%"], ["PD", "$2,000", "3.0%"], ["Total", "$3,001", "4.1%"]]
    assert e.cell(0, "change") == 0.063 and e.rows[0]["change"] == 0.0625  # full precision stays underneath
    assert Column("x", "x", "money", 2).show(-1234.565) == "-$1,234.57" and Column("x", "x", "percent", 1).show(-0.0001) == "0.0%"
    assert Column("x", "x", "factor", 3).show(None) == ""
    assert Exhibit.from_json(e.to_json()) == e
    assert e.text().splitlines()[2].startswith("Coverage")


def test_exhibit_refuses_loose_ends():
    with pytest.raises(ValueError, match="unknown columns"):
        exhibit("a", "a", COLS, [{"cov": "BI", "other": 1}])
    with pytest.raises(ValueError, match="does not exist"):
        replace(summary(), rows=())
    with pytest.raises(ValueError, match="unknown column style"):
        Column("a", "a", "fraction")


# ---- consistency -----------------------------------------------------------------

def test_agreement_allows_rounding_only():
    memo = [Statement("Memo", "page 1", "filed change/BI", 0.06, 2), Statement("Memo", "page 1", "overall filed change", 0.041, 3)]
    r = check_consistency([summary(), memo, summary("Form")], {"filed change/BI": 0.0625, "filed change/PD": 0.03, "overall filed change": 0.0412})
    assert r.clean and r.checked == 8
    memo[1] = replace(memo[1], shown=0.042)
    r = check_consistency([summary(), memo])
    assert [m.fact for m in r.mismatches] == ["overall filed change"] and "Memo (page 1) shows 0.042" in str(r.mismatches[0])
    assert [s.fact for s in r.unchecked] == ["filed change/PD"]  # said once, and there is no run to compare with


def test_both_documents_wrong_the_same_way_is_still_caught():
    stale_run = {"filed change/BI": 0.05, "filed change/PD": 0.03, "overall filed change": 0.0412}
    r = check_consistency([summary(), summary("Form")], stale_run)
    assert {m.kind for m in r.mismatches} == {"against the run"} and len(r.mismatches) == 2


def test_totals_add_up_as_shown():
    assert check_consistency([summary()], {}).mismatches == ()  # 1,000 + 2,000 = 3,001 is rounding
    off = check_consistency([summary().with_cell(TOTAL, "premium", 3010)]).mismatches
    assert len(off) == 1 and off[0].kind == "total"


# ---- rate pages ------------------------------------------------------------------

def test_rate_page_marks():
    old = Table.of("territory", "territory", {1: 0.80, 2: 1.00, 3: 1.25, 4: 1.50})
    new = Table.of("territory", "territory", {1: 0.85, 2: 1.00, 3: 1.20, 5: 1.60})
    p = rate_page(old, new)
    assert [(r["_cell"], r["mark"]) for r in p.page.rows] == [("1", "(I)"), ("2", ""), ("3", "(R)"), ("5", "(N)"), ("4", "(D)")]
    assert (p.increases, p.reductions, p.new, p.deleted, p.other) == (1, 1, 1, 1, 0)
    assert p.page.table()[1] == ["1", "0.80", "0.85", "6.3%", "(I)"]
    assert not rate_page(old, old).changed
    assert rate_page(old, None).deleted == 4 and rate_page(None, new).new == 4


def _calcas():
    path = Path(__file__).parents[1] / "golden" / "test_serff_ca_calcas_rating.py"
    spec = importlib.util.spec_from_file_location("calcas", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_a_filed_manual_survives_the_trip_through_its_pages():
    """California Casualty's plan: bands, wildcards, several keys and amounts past the last row."""
    m = _calcas()
    plan = m.PLAN
    manual = rate_manual(plan, plan)
    assert manual.changed == () and manual.rule_changes == ()
    assert plan_from_pages(plan, manual) == plan and check_pages(plan, manual) == []


def test_any_misprinted_rate_is_found():
    plan = _calcas().PLAN
    manual = rate_manual(plan, plan)
    for p in manual.pages:
        for i in {0, len(p.page.rows) // 2, len(p.page.rows) - 1}:
            v = p.page.rows[i]["proposed"]
            wrong = with_page(manual, p.table, p.page.with_cell(i, "proposed", v + 10 ** -p.page.column("proposed").places if isinstance(v, (int, float)) else v + "x"))
            assert len(check_pages(plan, wrong)) == 1
        short = with_page(manual, p.table, replace(p.page, rows=p.page.rows[:-1], marks=()))
        assert "no such row" in check_pages(plan, short)[0].first


def test_rule_changes_are_said_in_words():
    plan = _calcas().PLAN
    calc = next(c for c in plan.calculations if hasattr(c, "steps") and len(c.steps) > 2)
    first = replace(calc.steps[1], round=Rounding(1))
    changed = replace(plan, calculations=tuple(replace(c, steps=(c.steps[0], first, *c.steps[2:-1])) if c is calc else c for c in plan.calculations))
    said = rule_changes(plan, changed)
    assert any("(rounding)" in s for s in said) and any("is removed" in s for s in said)


# ---- factor support --------------------------------------------------------------

def test_factor_support_flags_what_needs_a_reason():
    r = factor_support("territory", {"A": 1.0, "B": 1.20, "C": 0.90, "D": 1.10}, {"A": 2.0, "B": 2.90, "C": 1.60, "D": 2.40}, {"A": 1.0, "B": 1.25, "C": 0.85, "D": 1.05},
                       base="A", interval={k: (v * 0.9, v * 1.1) for k, v in {"A": 2.0, "B": 2.90, "C": 1.60, "D": 2.40}.items()}, reasons={"B": "limited to a 5% move"})
    assert [round(x["indicated"], 3) for x in r.exhibit.rows] == [1.0, 1.45, 0.8, 1.2]  # restated to base A
    assert r.flagged == ("B", "D")  # 1.25 against 1.45, 1.05 against 1.20
    assert r.against_the_indication == ("D",)  # the data says up, the selection goes down
    assert r.unexplained == ("D",)
    assert r.exhibit.rows[1]["low"] == pytest.approx(1.45 * 0.9)
    with pytest.raises(ValueError, match="different levels"):
        factor_support("x", {"A": 1.0}, {"A": 1.0, "B": 1.0}, {"A": 1.0, "B": 1.0})


def test_selected_factors_tie_to_the_rate_page():
    old, new = Table.of("territory", "territory", {"A": 1.0, "B": 1.2}), Table.of("territory", "territory", {"A": 1.0, "B": 1.3})
    support = factor_support("Territory", {"A": 1.0, "B": 1.2}, {"A": 1.0, "B": 1.35}, {"A": 1.0, "B": 1.3}, table="territory", decimals=1)
    page = rate_page(old, new).page
    assert check_consistency([support.exhibit, page]).clean
    assert not check_consistency([support.exhibit.with_cell(1, "selected", 1.4), page]).clean


# ---- states ----------------------------------------------------------------------

def test_every_requirement_has_a_source_and_a_date():
    for r in requirements():
        assert r.citation and r.url.startswith("https://") and r.summary and r.last_checked >= date(2026, 12, 23)
    with pytest.raises(ValueError, match="needs a citation"):
        parse([{"state": "ZZ", "topic": "filing system", "summary": "x", "url": "https://x", "last_checked": "2026-01-01", "lines": ["all"]}])


def test_unknown_states_are_refused_not_guessed():
    with pytest.raises(UnknownRequirement, match="no requirements are recorded for WY"):
        for_filing("WY", "homeowners", date(2027, 1, 1))
    with pytest.raises(UnknownRequirement):  # New York's rule changed, and the older one is not recorded
        require("NY", "personal auto", "filing system", date(2026, 1, 1))
    with pytest.raises(UnknownRequirement):
        require("IL", "homeowners", "filing system", date(2027, 1, 1))  # that law starts July 2027
    assert require("IL", "homeowners", "filing system", date(2027, 8, 1)).values["objection_days"] == 60


def test_notices():
    filed = date(2027, 1, 4)

    def said(state, line, days, change):
        return [n.message for n in notices(state, line, filed=filed, effective=filed + timedelta(days=days), overall_change=change)]
    assert any("hearing" in m for m in said("CA", "personal auto", 200, 0.071)) and not any("hearing" in m for m in said("CA", "personal auto", 200, 0.07))
    assert not any("hearing" in m for m in said("CA", "commercial auto", 200, 0.10))
    assert said("FL", "homeowners", 60, 0.05) and not said("FL", "homeowners", 90, 0.05) and not said("FL", "personal auto", 60, 0.05)
    assert "may take effect without" in said("NY", "personal auto", 30, -0.05)[0] and "until approved" in said("NY", "personal auto", 30, 0.02)[0]
    assert "until approved" in said("NY", "personal auto", 30, -0.06)[0] and not said("TX", "homeowners", 0, 0.20)


def test_old_entries_ask_to_be_checked_again():
    assert stale(date(2027, 1, 1)) == () and len(stale(date(2027, 12, 1))) == len(requirements())


# ---- model checklist -------------------------------------------------------------

STATS = {"form": {"family": "tweedie", "link": "log", "variance_power": 1.6, "predicts": "loss cost", "terms": ["age", "territory"], "fixed_factors": ["limit"]},
         "coefficients": [{}] * 9, "factors": {}, "term_tests": [{}, {}], "fit": {"deviance": 1.0}, "warnings": [], "not_significant": ["territory = 7"],
         "validation": {"train_rows": 7000, "test_rows": 3000, "actual_over_expected": 1.01, "gini": {"model": 0.31, "current_rates": 0.27, "model_on_training_data": 0.33},
                        "deviance_explained": 0.05, "lift": [{}] * 10, "double_lift": {"model_error": 0.03, "current_error": 0.11, "buckets": []}}}


def test_checklist_says_what_is_ready_and_what_is_not():
    items = {i.id: i for i in review(STATS, answers={"A.1.a": "Policy and claim extracts, 2021 to 2025"}, impact=True, samples=True)}
    assert len(items) == len(checklist()) == 76
    assert items["A.1.a"].status == "answered" and items["B.3.d"].status == "needs a person"
    assert "Gini 0.310 against 0.270" in items["B.5.b"].evidence and "territory = 7" in items["B.4.c"].evidence and "power 1.6" in items["B.2.d"].evidence
    assert items["C.7.d"].status == "numbers ready" and items["C.8.a"].status == "needs a person"
    without = {i.id: i for i in review({k: v for k, v in STATS.items() if k != "validation"})}
    assert without["B.4.a"].status == "needs a person"  # nothing is claimed that was not measured
    assert len(checklist_exhibit(tuple(items.values())).rows) == 76
    with pytest.raises(KeyError, match="no checklist item"):
        review(STATS, answers={"Z.9.z": "?"})
