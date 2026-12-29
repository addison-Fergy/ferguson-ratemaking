"""Class plan Exhibits 9 and 10 and the application, on a small plan whose answers can be worked out by hand."""

import math
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from ferguson_ratemaking.classplan import FREQUENCY, SEVERITY, BandRule, analyze, factors_from_plan
from ferguson_ratemaking.exhibits.classplan_manual import STATE_EXAMPLES, Example, develop_manual, rating_logic
from ferguson_ratemaking.forms.ca_class_plan import FACTOR_ROWS, bucket, columns_for, fill, market_impact
from ferguson_ratemaking.forms.old_excel import OldForm, changes
from ferguson_ratemaking.forms.workbook import FormError, calculator
from ferguson_ratemaking.plan import Agg, Attr, Calculation, Entity, Plan, Ref, Table, start, times
from ferguson_ratemaking.plan.book import Book, rate_book
from ferguson_ratemaking.plan.model import DOLLAR, Rounding, plus
from ferguson_ratemaking.plan.rater import rate
from test_classplan import KIND, NOW, RATES, data  # noqa: F401  the exact experience of the class plan tests

BLANK = Path(__file__).parent / "data" / "forms" / "ca_class_plan_application_2019-02-01.xls"
KINDS = {**KIND, "fband": FREQUENCY, "sband": SEVERITY}
CHANGES = {"BI": 0.10}


def _vehicle_steps(*last):
    return (start("base rate", round=Rounding(2)), *(times(n, round=Rounding(2)) for n in (*NOW, "fband", "sband")), *last)


GOOD = times("good driver discount", round=Rounding(2))


def _plan(*last):
    both = lambda name, levels: Table.of(name, ["coverage", name], {(c, k): v for c in RATES for k, v in levels.items()})
    tables = [Table.of("base rate", "coverage", {"BI": 300.0, "Coll": 700.0}), *(both(n, v) for n, v in NOW.items()), both("fband", {"A": 1.0, "B": 1.1}), both("sband", {"A": 1.0}),
              Table.of("good driver discount", "good_driver", {"Y": 0.8, "N": 1.0})]
    by = Calculation("vehicle premium", _vehicle_steps(*last), level="vehicle", by_coverage=True)
    total = Calculation("premium", (start(Agg("sum", "vehicle", Agg("sum", "coverage", Ref("vehicle premium")))),))
    return Plan("p", tuple(tables), (by, total), "premium", "vehicle premium", (Entity("vehicle", "vehicles"),), tuple(RATES), ("base rate",))


@pytest.fixture(scope="module")
def current():
    return _plan(GOOD, plus(0.0, "final rounding", round=DOLLAR))


@pytest.fixture(scope="module")
def book(current, data):  # noqa: F811
    rng = np.random.default_rng(7)
    cells = data[data.coverage == "BI"].sample(400, weights="exposure", replace=True, random_state=3)[["record", "miles", "years", "persistency", "zip", "fband", "sband"]].to_dict("records")
    return Book.from_policies(current, [{"policy_id": str(i), "vehicles": [{**cells[i], "good_driver": "Y" if rng.random() < 0.75 else "N"}]} for i in range(400)])


@pytest.fixture(scope="module")
def plan(current, data):  # noqa: F811
    return analyze(factors_from_plan(current, KINDS), data, RATES, full_credibility=2000.0, good_driver_share=0.75, changes=CHANGES)


@pytest.fixture(scope="module")
def banded(current, data):  # noqa: F811
    return analyze(factors_from_plan(current, KINDS), data, RATES, full_credibility=2000.0, good_driver_share=0.75, changes=CHANGES, bands=BandRule(5, 100.0, 100.0))


@pytest.fixture(scope="module")
def developed(plan, current, book):
    return develop_manual(plan, current, book, CHANGES)


PROFILE = {"policy_id": "x", "vehicles": [{"record": "one", "miles": "high", "years": "0-5", "persistency": "new", "zip": "90003", "fband": "B", "sband": "A", "good_driver": "N"}]}


# ---- Exhibit 9 -----------------------------------------------------------------------------


def test_the_exhibit_walks_from_the_relativity_to_the_printed_factor(developed, plan):
    e = next(e for e in developed.exhibits if e.id == "Class plan exhibit 9 factors, BI")
    printed = {(r["category"]): r for r in e.rows}
    for r in e.rows:
        assert r["product"] == pytest.approx(r["weighted"] * r["constant"])
        assert r["selected"] == round(r["product"] + 1e-12, 3) == r["printed"]
    x = {v.category: v.exposure for v in plan.passes["BI"][0].levels}
    today = sum(NOW["record"][k] * n for k, n in x.items()) / sum(x.values())
    assert printed["clean"]["constant"] == pytest.approx(today)
    assert developed.proposed.table("record").value("BI", "one") == printed["one"]["printed"]


def test_base_rates_deliver_the_filed_change_on_the_book(developed, current, book):
    old, new = rate_book(current, book).coverage_totals(), rate_book(developed.proposed, book).coverage_totals()
    e = next(e for e in developed.exhibits if e.id == "Class plan exhibit 9, base rates")
    for r, (c, filed) in zip(e.rows, (("BI", 0.10), ("Coll", 0.0))):
        assert r["achieved"] == pytest.approx(new[c] / old[c] - 1)
        assert r["achieved"] == pytest.approx(filed, abs=0.004)
        assert r["arithmetic"] == pytest.approx(r["now"] * r["offset"] * (1 + filed))
        assert r["solved"] == pytest.approx(r["arithmetic"], rel=0.002)


def test_new_bands_are_read_from_the_zip_code(banded, current, book):
    d = develop_manual(banded, current, book, CHANGES)
    where = d.proposed.table("fband by ZIP code")
    band = banded.bandings[0].assignment["90003"]
    assert where.value("90003") == band
    steps = {l.step: l.value for l in rate(d.proposed, PROFILE).lines if l.coverage == "BI"}
    assert steps["fband"] == next(x.selected for p in banded.passes["BI"] if p.factor == "fband" for x in p.levels if x.category == band)
    how = {r["table"]: r["how"] for r in next(e for e in d.exhibits if e.id == "Class plan exhibit 9, tables").rows}
    assert how["fband by ZIP code"].startswith("New") and how["fband"].startswith("Replaced") and "not changed" in how["good driver discount"]
    assert not rate_book(d.proposed, book).exceptions
    assert d.balance.change["BI"] == pytest.approx(0.10, abs=0.004)


def test_a_shared_band_table_must_be_analyzed_whole(current, data, book):  # noqa: F811
    one = analyze(factors_from_plan(current, KINDS, ["BI"]), data, {"BI": 400.0}, bands=BandRule(5))
    with pytest.raises(ValueError, match="coverages the class plan leaves out"):
        one.new_plan(current)


# ---- Exhibit 10 ----------------------------------------------------------------------------


def test_the_examples_are_priced_step_by_step_and_the_rest_is_asked_for(developed, current):
    r = rating_logic(current, developed.proposed, {1: Example(PROFILE, ["No medical payments are sold"]), 2: Example({"vehicles": [{"record": "clean"}]}), 4: Example(not_applicable="No motorcycles are insured.")}, term_months=6)
    by_hand = 0
    for base in (300.0, 700.0):
        x = base
        for f in (1.3, 1.1, 1.3, 1.0, 1.1, 1.0, 1.0):
            x = math.floor(x * f * 100 + 0.5 + 1e-7) / 100
        by_hand += math.floor(x + 0.5)
    assert r.premiums[1][0] == by_hand
    assert not r.problems and "last factor applied to every coverage" in " ".join(next(e for e in r.exhibits if e.id.endswith("order")).footnotes)
    asks = {m.id: m.asks for m in r.missing}
    assert set(asks) == {"rating example 2", "rating example 3"}
    assert "needs miles, years, persistency, fband, sband, good_driver" in asks["rating example 2"]
    assert "licensed 28 years" in asks["rating example 3"] and "good_driver" in asks["rating example 3"]
    assert any("No motorcycles" in x["used"] for x in next(e for e in r.exhibits if e.id.endswith("assumptions")).rows)


@pytest.mark.parametrize("last, problem", [
    ((GOOD, times(0.95, "paperless discount")), "'paperless discount' comes after the good driver discount for BI, Coll"),
    ((), "no step of the manual is called"),
    ((replace(GOOD, coverages=("BI",)),), "no good driver discount is applied to Coll"),
])
def test_a_good_driver_discount_that_is_not_last_is_reported(last, problem):
    p = _plan(*last)
    assert any(problem in x for x in rating_logic(p, p, term_months=12).problems)


def test_a_good_driver_discount_below_twenty_percent_is_reported(current):
    small = current.with_table(current.table("good driver discount").with_values({"Y": 0.85}))
    good = {"vehicles": [{**PROFILE["vehicles"][0], "good_driver": "Y"}]}
    assert any("15.0%, below the 20%" in x for x in rating_logic(small, small, {1: Example(good)}, term_months=6).problems)
    assert not rating_logic(current, current, {1: Example(good)}, term_months=6).problems


def test_the_term_is_asked_for_when_nobody_gave_it(current):
    assert "policy term" in {m.id for m in rating_logic(current, current).missing}
    with pytest.raises(ValueError, match="six months or a year"):
        rating_logic(current, current, term_months=3)


def test_the_examples_here_are_those_of_the_form():
    f = OldForm.read(BLANK)
    text = " ".join(str(v) for v in f.values("CP9").values())
    for n, s in STATE_EXAMPLES.items():
        assert s.title.split(",")[0].split()[-1] in text  # the ZIP code
    for words in ("1 At Fault PD Accident", "15,000 Annual Mileage", "Licensed 22 Years", "Licensed 28 Years", "12,000 Annual Mileage", "2004 Harley Davidson"):
        assert words in text


# ---- the old Excel format --------------------------------------------------------------------


def test_the_blank_form_reads_as_another_reader_sees_it():
    xlrd = pytest.importorskip("xlrd")
    ours, theirs = OldForm.read(BLANK), xlrd.open_workbook(BLANK)
    for name in ours.sheets:
        mine, sheet = ours.values(name), theirs.sheet_by_name(name)
        other = {f"{xlrd.colname(c)}{r + 1}": sheet.cell_value(r, c) for r in range(sheet.nrows) for c in range(sheet.ncols) if sheet.cell_value(r, c) != ""}
        assert mine == other


def test_values_and_ticks_survive_saving_and_nothing_else_moves(tmp_path):
    f = OldForm.read(BLANK)
    f.put("CP1", "C27", "Señal Insurance Ω")
    f.put("CP10", "C22", 0.625)
    f.put("CP4", "G43", "24-1")
    f.store("CP5", "G1", "Señal Insurance Ω")
    for n in range(40):  # enough text to need more room in the file
        f.put("CP7", "B12", f"{n} " + "long text " * 700)
    f.tick("CP5", 9)
    again = OldForm.read(f.save(tmp_path / "a.xls"))
    assert (again.value("CP1", "C27"), again.value("CP10", "C22"), again.value("CP4", "G43"), again.value("CP5", "G1")) == ("Señal Insurance Ω", 0.625, "24-1", "Señal Insurance Ω")
    assert again.value("CP7", "B12").startswith("39 long text")
    assert [b.id for b in again.boxes("CP5") if again.ticked("CP5", b.id)] == [9]
    assert changes(OldForm.read(BLANK), again) == ()


def test_what_belongs_to_the_form_cannot_be_overwritten(tmp_path):
    f = OldForm.read(BLANK)
    for sheet, cell, why in (("CP1", "A27", "part of the form"), ("CP10", "C33", "formula"), ("CP1", "D27", "merged"), ("CP1", "Z900", "outside")):
        with pytest.raises(FormError, match=why):
            f.put(sheet, cell, "x")
    with pytest.raises(FormError, match="not the edition"):
        f.expect({("CP1", "A27"): "Something else"})
    i = f._find("CP1", "A27")[0]
    f.records[i] = f._record(26, 0, f._find("CP1", "A27")[3], "Changed")
    assert [d.cell for d in changes(OldForm.read(BLANK), f)] == ["A27"]


def test_every_box_stands_where_the_map_says():
    f = OldForm.read(BLANK)
    at = {s: {b.id: (b.row, b.column) for b in f.boxes(s)} for s in f.sheets}
    assert sum(map(len, at.values())) == 227
    letters = "HJLNPSU"
    for kind, row in FACTOR_ROWS.items():
        assert [at["CP5"][7 * (row - 12) + i + 1] for i in range(7)] == [(row, c) for c in letters], kind
    for n in range(1, 16):
        assert at["CP4"][10 + n][0] == 23 + n
    assert at["CP9"][1][0] == 12 and at["CP9"][2][0] == 13
    for n, (yes, no) in {1: (3, 4), 2: (9, 10), 3: (5, 6), 4: (7, 8)}.items():
        assert at["CP9"][yes][1] <= at["CP9"][no][1] and abs(at["CP9"][yes][0] - {1: 34, 2: 34, 3: 49, 4: 56}[n]) <= 1


# ---- the application ---------------------------------------------------------------------------


@pytest.mark.parametrize("change, label", [(0.0, "0% to +5%"), (0.049, "0% to +5%"), (0.05, "+5% to +10%"), (-0.001, "0% to -5%"), (-0.05, "-5% to -10%"), (-0.5, "-50% or more"), (0.49, "+45% to +50%"), (3.0, "+50% or more")])
def test_a_change_goes_to_the_row_the_form_labels(change, label):
    assert OldForm.read(BLANK).value("CP10", f"B{bucket(change)}").strip() == label


def test_market_impact_counts_every_vehicle(developed, current, book):
    shares, count, level = market_impact(current, developed.proposed, book, columns_for(("BI", "Coll")))
    assert (count, level) == (400, "vehicle") and set(shares) == {"C", "G", "I"}
    a, b = (np.array(rate_book(p, book).result("vehicle premium", "BI"), float) for p in (current, developed.proposed))
    want = np.bincount([bucket(x) - 11 for x in b / a - 1], minlength=22) / 400
    assert shares["C"] == pytest.approx(want)
    assert all(math.fsum(v) == pytest.approx(1) for v in shares.values())


def test_coverages_the_form_does_not_know_have_to_be_named():
    with pytest.raises(ValueError, match="coverage 'Glass'"):
        columns_for(("BI", "Glass"))
    assert columns_for(("BI", "Glass"), {"Glass": "Comp"}) == {"BI": "BI", "Glass": "Comp"}


def test_the_application_agrees_with_the_exhibits(banded, current, book, tmp_path):
    pytest.importorskip("docx")
    from ferguson_ratemaking.documents.ca_classplan import prepare_class_plan

    f = prepare_class_plan(banded, {"company": "Example", "vehicles": ["private passenger auto"], "attached exhibits": [2], "programs": [("Auto", "24-1")]}, effective=date(2027, 6, 1), changes=CHANGES, current=current, book=book,
                           examples={1: Example(PROFILE)}, term_months=12, blank=BLANK)
    assert f.check().clean
    again = OldForm.read(next(p for p in f.write(tmp_path) if p.suffix == ".xls"))
    assert changes(OldForm.read(BLANK), again) == ()
    w = next(w for w in banded.weights if w.coverage == "BI")
    assert [again.value("CP8a", f"E{r}") for r in (10, 11, 12)] == [round(x, 2) for x in w.mandatory()]
    assert again.value("CP8a", "E28") == round(next(r.final for r in w.rows if r.kind == FREQUENCY), 2)
    assert (again.value("CP9", "B12"), again.value("CP9", "D12")) == f.logic.premiums[1]
    assert again.value("CP10", "C33") == pytest.approx(1) and again.value("CP2", "G1") == "Example"
    on = lambda s: {b.id for b in again.boxes(s) if again.ticked(s, b.id)}
    assert on("CP3") == {2, 6, 7, 8} and on("CP7") == {1, 2, 3, 4} and on("CP6") == {1, 11} and on("CP9") == {2, 4}
    assert on("CP4") == {1, *range(3, 11), *(10 + n for n in range(1, 11))}
    assert {(b.row, b.column) for b in again.boxes("CP5") if b.id in on("CP5")} == {(r, c) for r in (12, 13, 14, 26, 30, 31) for c in "HU"}
    missing = {m.id for m in f.missing}
    assert {"application signature", "naic company code", "rating example 2", "checklist/class plan exhibit 12"} <= missing
    assert not {"checklist/class plan application", "checklist/class plan exhibit 9", "checklist/class plan exhibit 10", "company", "vehicles", "programs"} & missing
    names = {p.name for p in tmp_path.iterdir()}
    assert {"Exhibit 9 Development of Rate Manual.xlsx", "Exhibit 10 Rating Logic.xlsx", "Class Plan Application.xls"} <= names


@pytest.mark.skipif(calculator() is None, reason="needs LibreOffice")
def test_another_program_opens_the_form_and_adds_up_the_same(banded, current, book, tmp_path):
    import subprocess

    openpyxl = pytest.importorskip("openpyxl")
    d = develop_manual(banded, current, book, CHANGES)
    a = fill(BLANK, banded, {"company": "Example"}, development=d, book=book)
    a.save(tmp_path / "a.xls")
    subprocess.run([calculator(), f"-env:UserInstallation=file://{tmp_path}/profile", "--headless", "--convert-to", "xlsx", "--outdir", str(tmp_path), str(tmp_path / "a.xls")], capture_output=True, timeout=300, check=True)
    b = openpyxl.load_workbook(tmp_path / "a.xlsx", data_only=True)
    assert b["CP10"]["C33"].value == pytest.approx(1) and b["CP8b"]["G1"].value == "Example"
    assert [b["CP10"][f"C{r}"].value for r in range(11, 33)] == pytest.approx(list(a.impact["C"]))


@pytest.mark.parametrize("answers, words", [({"sent by": "fax"}, "not one of SERFF"), ({"vehicles": "boats"}, "not one of private"), ({"attached exhibits": [4]}, "Exhibits 2 and 11"), ({"compny": "x"}, "compny")])
def test_wrong_answers_are_refused(plan, answers, words):
    with pytest.raises((ValueError, KeyError), match=words):
        fill(BLANK, plan, answers)


def test_other_data_sources_have_their_own_lines(plan, tmp_path):
    for source, box in (("own and one other", 6), ("one other", 7), ("adopted", 8)):
        f = fill(BLANK, plan, {"other source name": "Another Insurer", "other source file number": "23-9", "adopted plan changes": "none but the base rates"}, source=source)
        assert f.form.ticked("CP6", box) and "Another Insurer" in f.form.values("CP6").values() and "23-9" in f.form.values("CP6").values()
        assert f.altered() == ()
    for source in ("department", "department and own"):
        assert "X" in fill(BLANK, plan, {}, source=source).form.values("CP6").values()
    own = fill(BLANK, plan, {"vehicles as of": date(2025, 12, 31)}, weights_from="own vehicles").form
    assert own.value("CP8a", "E35") == "December 31, 2025" and own.ticked("CP8a", 1) and not own.ticked("CP8a", 2)
