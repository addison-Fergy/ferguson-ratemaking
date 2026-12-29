"""The Department's blank forms filled in from CSAA's 2023 filing, and worked out by the forms' own formulas."""

from datetime import date
from pathlib import Path

import pytest

pytest.importorskip("lxml")
pytest.importorskip("openpyxl")

from ferguson_ratemaking.forms import ca_application, ca_rate_template, ca_standard_exhibits
from ferguson_ratemaking.forms.questions import Question
from ferguson_ratemaking.forms.workbook import Form, FormError, _upward_ranges, as_of, calculator, differences

FORMS = Path(__file__).parents[1] / "data" / "forms"
RATE, STANDARD, APPLICATION, STACKED = (FORMS / n for n in ("ca_rate_template_2026-09-15.xlsm", "ca_standard_exhibits_2026-12-18.xlsm", "ca_application.xlsm", "ca_stacked_rate_change.xlsx"))
excel = pytest.mark.skipif(calculator() is None, reason="needs LibreOffice")


@pytest.fixture(scope="module")
def run():
    from golden import test_serff_ca_native_runs as filed
    from ferguson_ratemaking.run.filing import FilingRun

    tables = filed.tables("csaa_exchange_2023")
    tables["premium_summary"]["written_premium"] = tables["premium_summary"].earned_premium  # the filing's tables do not hold it
    # the engine's own choice among the trends the state allows, which the form can fit again
    chosen = [c for c in filed.selections("csaa_exchange_2023") if not c.name.startswith(("loss trend", "premium trend"))]
    return FilingRun(filed.settings("csaa_exchange_2023"), tables, chosen)


# ---- the form itself -------------------------------------------------------------


def test_only_cells_meant_to_be_typed_into_can_be_filled():
    form = Form.read(RATE)
    page = "7.1Rate Change Calculation"
    locked = next(c for c in form.cells(page) if form.formula(page, c))
    with pytest.raises(FormError):
        form.put(page, locked, 1.0)


def test_a_filled_form_keeps_every_formula_macro_and_page(tmp_path, run):
    f = ca_application.fill_stacked(STACKED, run, {"prior file number": "24-1"})
    assert f.altered() == ()
    again, blank = Form.read(f.form.save(tmp_path / "s.xlsx")), Form.read(STACKED)
    assert set(again.parts) == set(blank.parts) and differences(blank, again) == ()
    assert again.value("StackedRateChanges", "C26") == "24-1"
    assert {m.id for m in f.missing} == {"company tracking number", "serff submission date", "prior approved impact", "prior effective date"}


def test_a_changed_formula_is_noticed(run):
    f = ca_application.fill_stacked(STACKED, run)
    s = f.form._sheet("StackedRateChanges")
    cell = next(c for c in f.form.cells("StackedRateChanges") if f.form.formula("StackedRateChanges", c))
    s.cells[cell].find("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}f").text = "1"
    assert f.altered()
    with pytest.raises(FormError):
        f.save("nowhere.xlsx", answers=False)


def test_another_edition_is_refused(run):
    with pytest.raises(FormError):
        ca_standard_exhibits.fill(RATE, run)


def test_upward_ranges_are_said_another_way_only_for_the_calculator():
    assert _upward_ranges("SUM(OFFSET('7.Exhibit 8'!$E$37,0,0,-LEFT(B11, 2)-3))") == "SUM(OFFSET('7.Exhibit 8'!$E$37,1+(-LEFT(B11, 2)-3),0,-(-LEFT(B11, 2)-3)))"
    assert _upward_ranges("SUM(OFFSET(B26,0,0,B23))") == "SUM(OFFSET(B26,0,0,B23))"


def test_an_answer_has_to_fit_its_question():
    q = Question("x", "?", "carrier", "", "S", (("A1", "B1"), ("A2", "B2")), "money", up_to=True)
    assert q.rows([[1, 2]]) == ((1, 2),)
    for bad in ([[1, 2]] * 3, [[1]], [["a", 2]]):
        with pytest.raises(ValueError):
            q.rows(bad)


# ---- against the engine ------------------------------------------------------------


@excel
def test_the_standard_exhibits_reach_the_same_trends_factors_and_credibility(run):
    with as_of(date(2024, 1, 15)):
        f = ca_standard_exhibits.fill(STANDARD, run)
        got = ca_standard_exhibits.compare(f, run)
    assert f.altered() == ()
    blank = {a.coverage for a in got if a.form is None}  # needs industry data the filing's tables do not hold
    assert blank <= {"Maintenance"} and len(got) > 60
    assert [a for a in got if a.form is not None and not a.agrees] == []


@excel
def test_the_application_lists_what_this_filing_needs(run):
    f = ca_application.fill(APPLICATION, run, {"new or changed forms": "N", "new or changed rules": "N", "fees": {"policy fee": 10.0, "phone fee": (5.0, None)}, "super group": "N"}, attached=["rate template", "exhibit 14"])
    assert f.altered() == ()
    must = {i.id for i in ca_application.checklist(f) if i.must}
    assert {"affidavit", "memorandum", "rate template", "standard exhibits", "stacked rate changes", "exhibit 14", "exhibit 20", "rating samples"} <= must
    assert not {"exhibit 16", "exhibit 17", "exhibit 21"} & must
    asked = {m.id for m in f.missing}
    assert "checklist/exhibit 20" in asked and "checklist/exhibit 14" not in asked and "naic company code" in asked
    worked = f.worked_out()
    assert worked[ca_application.IMPACT, "D22"] == pytest.approx(run["overall change"]["filed"], abs=1e-9)
    assert worked[ca_application.IMPACT, "C22"] == pytest.approx(run["overall change"]["credibility weighted"], abs=1e-9)


def test_the_labels_of_allowed_trends_become_the_forms_choices():
    assert ca_standard_exhibits.window("reported frequency and closed severity, 12 points") == ("12 pt", "Reported", "Total Paid (w/Partials)")
    assert ca_standard_exhibits.window("frequency and severity, 24 points") == ("24 pt", "Closed", "Paid")
    assert ca_standard_exhibits.window("frequency and severity, 6 points") is None


def invented(questions):
    """Company figures made up for the test, in the shape each question wants."""
    out = {}
    for q in questions:
        if q.suggested or not q.needed or q.up_to:
            continue
        v = {"text": "x", "date": date(2024, 1, 10), "choice": (q.choices or ("",))[0], "share": 0.05, "number": 10.0}.get(q.kind, 1e8 if q.id in ("premium under Proposition 103", "reserves and surplus", "other investments") else 1e4)
        out[q.id] = 2023.0 if q.id == "latest calendar year" else [[v if q.kind != "share" else float(k == j == 0) for j in range(len(r))] for k, r in enumerate(q.cells)] if len(q.cells) > 1 or len(q.cells[0]) > 1 else v
    return out


@excel
def test_the_rate_template_reaches_the_engines_permitted_range(run):
    from dataclasses import replace

    from ferguson_ratemaking.run.filing import FilingRun

    answers, ca, cov = invented(ca_rate_template.QUESTIONS), run.settings.california, run.settings.coverages
    with as_of(date(2024, 1, 15)):
        state = ca_rate_template.department_figures(RATE, cov, answers, {c: ca[c].prior_effective for c in cov}, {c: ca[c].ancillary_income for c in cov})
        # the engine with the Department's figures, and the template with the engine's factors
        mine = FilingRun(replace(run.settings, california=state), run.tables, [c for c in run.choices.values() if c.source == "carrier"])
        f = ca_rate_template.fill(RATE, mine, answers)
        got = ca_rate_template.compare(f, mine)
    # what is left is the company's decision on each change; the highest permitted one stands in
    assert f.altered() == () and [m.id for m in f.missing] == [f"filed change/{c}" for c in cov]
    assert len(got) >= 16 and [a for a in got if not a.agrees] == []
