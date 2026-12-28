"""A whole California filing written from the synthetic carrier: forms, memorandum, exhibits and what is missing."""

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

pytest.importorskip("docx")
openpyxl = pytest.importorskip("openpyxl")

from ferguson_ratemaking.documents import ca_memorandum, california, excel, word
from ferguson_ratemaking.documents.writeup import Drafting, Gap
from ferguson_ratemaking.exhibits.california import customer_exhibit
from ferguson_ratemaking.exhibits.filing import package
from ferguson_ratemaking.exhibits.sheet import TOTAL, Column, Exhibit, exhibit
from ferguson_ratemaking.forms import ca_standard_exhibits
from ferguson_ratemaking.forms.questions import Missing
from ferguson_ratemaking.forms.workbook import calculator, recalculate
from ferguson_ratemaking.run.filing import FilingRun, Settings
from ferguson_ratemaking.run.methods import California

from .conftest import COVERAGES

FORMS = Path(__file__).parents[1] / "data" / "forms"
BLANKS = {"rate template": FORMS / "ca_rate_template_2026-09-15.xlsm", "standard exhibits": FORMS / "ca_standard_exhibits_2026-12-18.xlsm",
          "application": FORMS / "ca_application.xlsm", "stacked rate changes": FORMS / "ca_stacked_rate_change.xlsx"}


THIN = ("BI", "MP", "UM")  # under 25% credible on three years, so the state wants more


@pytest.fixture(scope="module")
def run(carrier):
    figures = California(date(2025, 1, 1), 0.34, 0.04, 0.19, 0.21, 1.2, 0.3, 1.2, 0.8, 0.10, -0.06, 0.004)
    years = {c: 5 if c in THIN else 3 for c in COVERAGES}
    s = Settings(COVERAGES, date(2025, 12, 31), date(2026, 7, 1), years=years, method="california", california={c: figures for c in COVERAGES})
    return FilingRun(s, carrier["tables"], current_plan=carrier["plan"], book=carrier["book"])


@pytest.fixture(scope="module")
def filing(run):
    pytest.importorskip("lxml")
    if calculator() is None:
        pytest.skip("needs LibreOffice")
    return california.prepare(run, BLANKS, {"company": "Example Insurance", "program": "Standard Auto", "new or changed forms": "N", "new or changed rules": "N"})


@pytest.fixture(scope="module")
def pack(run):
    return package(run)


def test_every_number_in_the_memorandum_is_checked_against_the_exhibits(filing, run):
    assert filing.check().clean and len(filing.memorandum.statements) > 40
    wrong = run.facts if hasattr(run, "facts") else dict(filing.pack.facts)
    wrong["overall filed change"] = 0.5
    memo = replace(filing.memorandum, sections=())
    d = Drafting("m", "Edited", [], wrong)
    d.section("a", "A", "The change is {{overall filed change|percent 1}}.")
    assert not filing.pack.check(d.done().statements).clean
    assert memo.statements == ()


def test_the_states_formulas_and_the_engine_agree(filing, run):
    assert filing.disagreements(run) == ()
    assert all(f.altered() == () for f in filing.forms.values())


@pytest.mark.skipif(calculator() is None, reason="needs LibreOffice")
def test_too_few_years_for_a_thin_coverage_is_pointed_out(run):
    short = FilingRun(replace(run.settings, years=3), run.tables, current_plan=run.current_plan)
    form = ca_standard_exhibits.fill(BLANKS["standard exhibits"], short)
    wrong = {(a.coverage, a.what): (a.engine, a.form) for a in ca_standard_exhibits.compare(form, short) if a.form is not None and not a.agrees}
    assert {c for c, _ in wrong} == set(THIN)
    assert wrong["BI", "years of experience"] == (3, 6)


def test_missing_items_say_who_supplies_them(filing):
    items = {m.id: m for m in filing.missing}
    assert items["naic company code"].who == "carrier" and items["prepared by"].who == "us"
    assert items["checklist/affidavit"].who == "carrier"
    assert "company" not in items and "checklist/exhibit 20" not in items and "checklist/rating samples" not in items
    table = filing.missing_exhibit()
    assert [r["who"] for r in table.rows] == sorted((r["who"] for r in table.rows))  # the carrier's come first
    assert not any(m.id.startswith("blank/") for m in filing.missing)


def test_the_folder_holds_every_document(filing, tmp_path):
    names = [p.name for p in filing.write(tmp_path)]
    assert len(names) == len(set(names)) == 10
    assert {n[0] for n in names} == set("0123456789")
    text = "\n".join(p.text for p in __import__("docx").Document(str(tmp_path / "5 Filing Memorandum.docx")).paragraphs)
    assert "Example Insurance" in text and "TO COMPLETE" in text and "{{" not in text


def test_a_misspelled_answer_is_refused(run):
    with pytest.raises(KeyError):
        california.prepare(run, {}, {"compny": "x"})
    with pytest.raises(KeyError):
        california.prepare(run, {"rate form": "x"})


def test_what_several_coverages_need_is_one_line():
    a, b = (Missing("Form", f"{c}: triangles", "carrier", "", f"triangles/{c}") for c in ("BI", "PD"))
    other = Missing("Memo", "Triangles, for BI, PD", "carrier", "", "triangles")
    (one,) = california.merge([a, b, other])
    assert one.asks == "Triangles, for BI, PD" and one.document == "Form; Memo"


# ---- the memorandum ------------------------------------------------------------------


def test_a_recorded_reason_is_printed_and_an_absent_one_is_asked_for(run, pack):
    before = ca_memorandum.memorandum(run, pack)
    assert any(m.id == "reason/loss trend/BI" and m.who == "us" for m in before.missing)
    label = run["trend/BI"].label
    after = ca_memorandum.memorandum(run.choose_growth("BI", label, "A. Actuary", "The longer windows hold years before the 2023 rate change.") if run["growth/BI"].options else run, pack)
    assert "the longer windows hold years before the 2023 rate change." in after.plain()
    assert not any(m.id == "reason/loss trend/BI" for m in after.missing)


def test_rewritten_text_can_only_use_the_runs_numbers(run, pack):
    memo = ca_memorandum.memorandum(run, pack)
    new = memo.rewrite("purpose", ["Costs rose. We ask for {{overall filed change|percent 1+}}."], "a model")
    assert new.section("purpose").by == "a model" and "Costs rose." in new.plain()
    assert any(isinstance(p, Gap) for p in new.section("purpose").parts)  # rewriting does not hide what is missing
    with pytest.raises(KeyError):
        memo.rewrite("purpose", ["We ask for {{invented number|percent 1}}."], "a model")


def test_the_memorandum_names_every_coverage_and_its_change(run, pack):
    text = ca_memorandum.memorandum(run, pack).plain()
    change = pack.exhibit("Exhibit 14")
    for i, c in enumerate(COVERAGES):
        assert f"## {c}" in text and change.column("filed").show(change.rows[i]["filed"]) in text


# ---- the numbered exhibits -------------------------------------------------------------


def test_the_premium_trend_exhibit_shows_the_data_the_fits_and_the_factors(run, pack):
    data, fits, factors = (pack.exhibit(f"Exhibit 5{x}, BI") for x in ("", " selection", " factors"))
    series = run["premium series/BI"]
    assert len(data.rows) == min(27, len(series.quarters))
    assert data.rows[-1]["average"] == pytest.approx(series.data.average_premium.iloc[-1])
    assert [r["fit"] for r in fits.rows if r.get("chosen") == "selected"] == [run["premium trend/BI"].label]
    for r in factors.rows:
        assert (1 + r["annual"]) ** r["years"] == pytest.approx(r["factor"], rel=1e-9)


def test_customer_dislocation_has_no_open_ended_step_and_loses_nobody(run, pack):
    e = pack.exhibit("Exhibit 20")
    assert sum(r["policies"] for r in e.rows) == len(pack.impact.current) == e.total["policies"]
    assert not any(w in r["band"] for r in e.rows for w in ("or more", "or less"))
    for c in COVERAGES:
        held = pack.impact.by_coverage[c][0] > 0
        assert pack.exhibit(f"Exhibit 20, {c}").total["policies"] == held.sum()
    import numpy as np

    one = customer_exhibit(run, np.array([100.0, 100, 100, 100]), np.array([105.0, 105.01, 100, 95]))
    assert {r["band"]: r["policies"] for r in one.rows} == {"less than 0%, down to -5%": 1, "no change": 1, "more than 0%, up to 5%": 1, "more than 5%, up to 10%": 1}


def test_overall_change_is_weighted_as_page_4_weighs_it(run):
    w = {c: run[f"indication/{c}"].exhibit.years[-1].projected_premium for c in COVERAGES}
    want = sum(w[c] * run[f"filed/{c}"].value for c in COVERAGES) / sum(w.values())
    assert run["overall change"]["filed"] == pytest.approx(want)


# ---- Excel -----------------------------------------------------------------------------


@pytest.mark.skipif(calculator() is None, reason="needs LibreOffice")
def test_every_formula_in_the_workbook_gives_the_engines_number(pack, tmp_path):
    path = excel.write(tmp_path / "e.xlsx", pack.exhibits, title="Exhibits")
    worked, book, names = recalculate(path), openpyxl.load_workbook(path), excel.sheet_names(pack.exhibits)
    count = 0
    for e in pack.exhibits:
        for r, row in enumerate([*e.rows, *([e.total] if e.total else [])], 5):
            for i, c in enumerate(e.columns, 1):
                f = book[names[e.id]].cell(r, i)
                if f.data_type == "f":
                    count += 1
                    assert worked[names[e.id], f.coordinate] == pytest.approx(row[c.key], rel=1e-6, abs=1e-6), (e.id, f.coordinate, f.value)
    assert count > 500


def test_a_formula_that_would_not_give_the_number_is_left_out():
    cols = [Column("a", "A", "text"), Column("x", "X", "number", 0, "(1)"), Column("y", "Y", "number", 0, "(2)"), Column("z", "Z", "number", 2, "(1) x (2)")]
    e = exhibit("E", "E", cols, [{"a": "right", "x": 2, "y": 3, "z": 6}, {"a": "wrong", "x": 2, "y": 3, "z": 7}, {"a": "=1+1", "x": 2}])
    ws = excel.workbook([e], title="T", contents=False)["E"]
    assert ws["D5"].value == "=B5 * C5" and ws["D6"].value == 7 and ws["A7"].data_type == "s"


def test_an_exhibit_with_live_cells_survives_saving(pack):
    e = pack.exhibit("Exhibit 14")
    assert any(x.row == TOTAL for x in e.live) and Exhibit.from_json(e.to_json()).live == e.live


@pytest.mark.skipif(calculator() is None, reason="needs LibreOffice")
def test_a_pdf_can_be_made(run, pack, tmp_path):
    made = word.pdf(word.write(tmp_path / "m.docx", ca_memorandum.memorandum(run, pack)))
    assert made.read_bytes()[:4] == b"%PDF"
