"""California class plans: sequential analysis, bands, factor weights, exhibits and write-ups."""

import json
import math
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ferguson_ratemaking.california import factor_weight
from ferguson_ratemaking.classification import sequential_step
from ferguson_ratemaking.classplan import (
    FREQUENCY, MANDATORY, SEVERITY, BandRule, ClassFactor, Weight, Weights, _one_pass, analyze, corrections, factors_from_plan, group_values, in_order, separate)
from ferguson_ratemaking.exhibits.classplan import class_plan_exhibits, sequential_exhibit

RATES = {"BI": 400.0, "Coll": 900.0}
TRUTH = {"record": {"clean": 1.0, "one": 1.5, "two": 2.2}, "miles": {"low": 0.8, "high": 1.2}, "years": {"0-5": 1.5, "6+": 1.0}, "persistency": {"new": 1.0, "loyal": 0.9}}
NOW = {"record": {"clean": 1.0, "one": 1.3, "two": 1.6}, "miles": {"low": 0.9, "high": 1.1}, "years": {"0-5": 1.3, "6+": 1.0}, "persistency": {"new": 1.0, "loyal": 0.95}}
KIND = dict(zip(NOW, (*MANDATORY, "persistency")))


def factor(name, current, kind=None):
    return ClassFactor(name, kind or KIND[name], name, {c: dict(current) for c in RATES})


@pytest.fixture(scope="module")
def data():
    """Exact experience: every cell has the claims and losses the true factors give, with new drivers rarely loyal."""
    rows = []
    for c, freq, size in (("BI", 0.05, 8000.0), ("Coll", 0.10, 4000.0)):
        for r in TRUTH["record"]:
            for m in TRUTH["miles"]:
                for y in TRUTH["years"]:
                    for p in TRUTH["persistency"]:
                        for z in range(30):
                            x = 1000.0 * {"clean": 0.8, "one": 0.15, "two": 0.05}[r] * (0.2 if y == "0-5" else 0.8) * ((0.9 if p == "new" else 0.1) if y == "0-5" else 0.5)
                            f, s = 0.8 + 0.4 * (z % 5) / 4, 0.9 + 0.2 * (z // 5) / 5
                            rel = TRUTH["record"][r] * TRUTH["miles"][m] * TRUTH["years"][y] * TRUTH["persistency"][p]
                            n = x * freq * rel * f
                            rows.append({"coverage": c, "record": r, "miles": m, "years": y, "persistency": p, "zip": f"9{z:04d}", "fband": "A" if z % 5 < 3 else "B", "sband": "A", "exposure": x, "claims": n, "loss": n * size * s, "f": f, "s": s})
    return pd.DataFrame(rows)


FACTORS = [factor(n, v) for n, v in NOW.items()]
BANDS = [factor("fband", {"A": 1.0, "B": 1.1}, FREQUENCY), factor("sband", {"A": 1.0}, SEVERITY)]


@pytest.fixture(scope="module")
def plan(data):
    return analyze(FACTORS, data, RATES, good_driver_share=0.75, full_credibility=1.0, decimals=6)


def factors_of(plan, coverage, name):
    return {x.category: x for p in plan.passes[coverage] if p.factor == name for x in p.levels}


# ---- the sequential analysis ------------------------------------------------------------


def test_each_pass_leaves_out_what_earlier_factors_explain(plan):
    record = factors_of(plan, "BI", "record")
    assert record["one"].selected / record["clean"].selected == pytest.approx(1.5, rel=1e-4)
    years, loyal = factors_of(plan, "BI", "years"), factors_of(plan, "BI", "persistency")
    # one at a time in a fixed order: years takes the part of persistency that comes with it, which later passes do not repeat
    assert years["0-5"].selected / years["6+"].selected == pytest.approx(1.5 * (0.9 + 0.1 * 0.9) / (0.5 + 0.5 * 0.9), rel=1e-4)
    assert 0.9 < loyal["loyal"].selected / loyal["new"].selected < 0.93


def test_every_factor_balances_to_one(plan):
    for ps in (*plan.passes.values(), *plan.initial.values()):
        for p in ps:
            for what in ("balanced", "complement"):
                assert p.average(what) == pytest.approx(1.0)


def test_a_pass_matches_the_step_that_reproduces_a_real_filing(data):
    d = data[data.coverage == "BI"]
    p, _ = _one_pass(1, "BI", FACTORS[0], d, np.ones(len(d)), 5000.0, 6, None)
    s = d.groupby("record")[["exposure", "claims", "loss"]].sum().loc[["clean", "one", "two"]]
    step = sequential_step(s.exposure, s.loss, [d.loss.sum() / d.exposure.sum()] * 3, [1.0, 1.3, 1.6], [x.selected for x in p.levels], 5000.0)
    assert [x.indicated for x in p.levels] == pytest.approx(step.indicated)
    assert [x.complement for x in p.levels] == pytest.approx(step.balanced_current)
    assert [x.balanced for x in p.levels] == pytest.approx(step.balanced_proposed)
    assert [x.credibility for x in p.levels] == pytest.approx([min(1, math.sqrt(n / 5000)) for n in s.claims])


def test_without_claims_the_current_factors_stay(data):
    p = analyze(FACTORS, data, RATES, full_credibility=1e18, decimals=4)
    for ps in p.passes.values():
        for q in ps:
            assert [x.selected for x in q.levels] == pytest.approx([x.current for x in q.levels])
    assert p.offset("BI") == pytest.approx(1.0)


def test_offset_keeps_the_premium(plan, data):
    d = data[data.coverage == "BI"]
    now = np.prod([d[k].map(v) for k, v in NOW.items()], axis=0)
    new = np.prod([d[k].map({c: x.selected for c, x in factors_of(plan, "BI", k).items()}) for k in NOW], axis=0)
    assert plan.offset("BI") == pytest.approx((now * d.exposure).sum() / (new * d.exposure).sum())


def test_factors_set_by_hand_need_a_reason_and_feed_the_next_pass(data):
    hand = {("record", "BI"): ({"two": 5.0}, "")}
    with pytest.raises(ValueError, match="reason"):
        analyze(FACTORS, data, RATES, by_hand=hand)
    p = analyze(FACTORS, data, RATES, by_hand={("record", "BI"): ({"two": 5.0}, "Two violations are rare here.")})
    assert factors_of(p, "BI", "record")["two"].selected == 5.0
    assert "Two violations are rare here." in " ".join(sequential_exhibit(p, "BI").footnotes)


@pytest.mark.parametrize("kind, words", [("marital status", "no longer allows"), ("gender", "no longer allows"), ("credit score", "not a rating factor California allows")])
def test_factors_california_does_not_allow_are_refused(kind, words):
    with pytest.raises(ValueError, match=words):
        factor("x", {"a": 1.0}, kind)


def test_what_is_wrong_with_the_data_is_said_plainly(data):
    with pytest.raises(ValueError, match="needs annual mileage"):
        analyze([f for f in FACTORS if f.name != "miles"], data, RATES)
    with pytest.raises(ValueError, match="no column miles"):
        analyze(FACTORS, data.drop(columns="miles"), RATES)
    with pytest.raises(ValueError, match="categories the plan does not: three"):
        analyze(FACTORS, data.replace({"record": {"two": "three"}}), RATES)
    with pytest.raises(ValueError, match="no usable"):
        analyze(FACTORS, data[data.coverage == "BI"], RATES)


def test_bands_come_last_whatever_order_they_are_given_in():
    assert [f.name for f in in_order([BANDS[1], FACTORS[3], BANDS[0], FACTORS[2], FACTORS[0], FACTORS[1]])] == ["record", "miles", "years", "persistency", "fband", "sband"]


# ---- bands -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def banded(data):
    return analyze([*FACTORS, *BANDS], data, RATES, bands=BandRule(5, 1.0, 1.0), full_credibility=1.0, good_driver_share=0.75)


def test_grouping_finds_the_least_spread():
    assert group_values([1, 9, 1.1, 5, 5.2, 9.1], [1] * 6, 3) == [0, 2, 0, 1, 1, 2]
    v, w = [0.1, 0.2, 0.25, 0.6, 0.65, 0.9], [1, 5, 2, 1, 1, 4]
    import itertools

    def cost(cuts):
        ends = [0, *cuts, 6]
        return sum(sum(w[i] * (v[i] - np.average(v[a:b], weights=w[a:b])) ** 2 for i in range(a, b)) for a, b in zip(ends, ends[1:]))

    best = min(itertools.combinations(range(1, 6), 2), key=cost)
    assert group_values(v, w, 3) == [sum(i >= c for c in best) for i in range(6)]
    assert group_values([1, 1, 2], [1, 1, 1], 10) == [0, 0, 1]


def test_bands_recover_frequency_and_severity_separately(banded, data):
    truth = data.drop_duplicates("zip").set_index("zip")
    f, s = banded.bandings
    assert f.kind == FREQUENCY and s.kind == SEVERITY and f.explained > 0.999
    for r in f.rows:
        assert int(r.band) - 1 == round((truth.f[r.zip] - 0.8) / 0.1)
        assert r.indicated == pytest.approx(truth.f[r.zip] / np.average([truth.f[q.zip] for q in f.rows]), rel=1e-3)
    assert all(r.indicated == pytest.approx(truth.s[r.zip] / 1.0, rel=2e-2) for r in s.rows)
    got = factors_of(banded, "Coll", "fband")
    assert got["5"].selected / got["1"].selected == pytest.approx(1.5, rel=2e-3)


def test_new_bands_start_from_todays_average_factor(banded):
    now = {x.category: x.current for x in factors_of(banded, "BI", "fband").values()}
    assert now["1"] == pytest.approx(1.0) and now["5"] == pytest.approx(1.1)


def test_band_rules(data):
    with pytest.raises(ValueError, match="up to 20"):
        BandRule(21)
    with pytest.raises(ValueError, match="where the complement comes from"):
        BandRule(5, complement={})
    with pytest.raises(ValueError, match="nothing for 29 ZIP codes"):
        analyze([*FACTORS, *BANDS], data, RATES, bands=BandRule(5, complement={"90000": (1, 1)}, complement_source="the band manual"))
    manual = {f"9{z:04d}": (1.7, 0.6) for z in range(30)}
    p = analyze([*FACTORS, *BANDS], data, RATES, bands=BandRule(5, 1e18, 1e18, complement=manual, complement_source="the band manual"))
    assert {round(r.index, 6) for r in p.bandings[0].rows} == {1.7}  # nothing credible, so the manual decides
    moved = BandRule(5, 1.0, 1.0, by_hand={FREQUENCY: {"90000": "5"}}, reason="Its neighbors are all in band 5.")
    assert analyze([*FACTORS, *BANDS], data, RATES, bands=moved, full_credibility=1.0).bandings[0].assignment["90000"] == "5"
    with pytest.raises(ValueError, match="reason"):
        BandRule(5, by_hand={FREQUENCY: {"90000": "5"}})


# ---- weights -----------------------------------------------------------------------------------


def test_the_states_worked_example_for_years_of_experience():
    """The Department's Factor Weight Calculation template, sheet YrsDrivingExperience (Example)."""
    openpyxl = pytest.importorskip("openpyxl")
    ws = openpyxl.load_workbook(Path(__file__).parent / "data" / "forms" / "ca_factor_weight_example.xlsx", data_only=True)["YrsDrivingExperience (Example)"]
    rows = [(ws.cell(r, 5).value, ws.cell(r, 4).value) for r in range(21, 409) if ws.cell(r, 4).value is not None]
    assert factor_weight([r for r, _ in rows], [x for _, x in rows], ws["J15"].value) == pytest.approx(ws["D15"].value, rel=1e-9)


def test_the_states_worked_example_for_factors_rated_together():
    """The Combined Mandatory-Optional Factor Weights template: 63.42 years of experience, 7.16 percent use, 14.02 academic standing."""
    years = {"00-04": 1.6, "05-12": 1.2, "13-43": 0.92, "44+": 1.1, "EV": 0.92}
    table = {("P", "N"): [(0.011, 2.85), (0.038, 1.21), (0.1045, 1.03), (0.0068, 1.08), (0.1438, 0.92)], ("P", "Y"): [(0.0003, 1.95), (0.0335, 0.95), (0.281, 0.93), (0.02, 0.99)],
             ("O", "N"): [(0.0085, 2.18), (0.0287, 1.1), (0.075, 1.07), (0.0075, 1.05)], ("O", "Y"): [(0.0002, 1.41), (0.036, 0.92), (0.1945, 0.97), (0.0107, 0.95)]}
    rows = [{"years": y, "use": u, "good": g, "exposure": e, "combined": years[y] * r} for (u, g), v in table.items() for y, (e, r) in zip(years, v)]
    s = separate("BI", ("years", "use", "good"), rows)
    assert [s.distance[f] * 325 for f in s.factors] == pytest.approx([63.419471936, 7.162754350, 14.020757905], abs=1e-8)


def test_combined_coverages_add_their_weights(data):
    one = analyze(FACTORS, data, RATES, changes={"BI": 0.1})
    both = analyze(FACTORS, data, RATES, changes={"BI": 0.1}, combine=[("BI", "Coll")])
    assert len(both.weights) == 1 and both.weights[0].coverage == "BI + Coll"
    assert both.weights[0].mandatory() == pytest.approx([a + b for a, b in zip(*(w.mandatory() for w in one.weights))])
    plain = analyze(FACTORS, data, RATES)
    assert one.weights[0].mandatory()[0] == pytest.approx(1.1 * plain.weights[0].mandatory()[0])


HEAVY = {"new": 1.0, "loyal": 0.2}


@pytest.mark.parametrize("how", ["temper", "pump"])
def test_a_correction_puts_the_weights_in_order(data, how):
    factors = [*FACTORS[:3], factor("persistency", HEAVY)]
    before = analyze(factors, data, RATES, full_credibility=1e18, good_driver_share=0.75)
    assert "persistency" in " ".join(before.violations["BI"])
    after = analyze(factors, data, RATES, full_credibility=1e18, good_driver_share=0.75, correct=how)
    assert not after.violations and after.initial == before.initial
    w = after.weights[0]
    k = {r.factor: r.correction for r in w.rows}
    assert (k["persistency"] < 1 and k["record"] <= 1) if how == "temper" else (k["persistency"] == 1 and k["years"] > 1)
    assert w.mandatory("initial") == pytest.approx(before.weights[0].mandatory())


def test_nothing_is_corrected_when_the_order_is_right():
    w = Weights("BI", ("BI",), (Weight("a", MANDATORY[0], 30, 1, 30), Weight("b", MANDATORY[1], 25, 1, 25), Weight("c", MANDATORY[2], 20, 1, 20), Weight("d", "persistency", 5, 1, 5)), 0.0)
    assert corrections(w, "temper") == corrections(w, "pump") == {} and not w.violations()


def test_factors_of_one_kind_that_only_pass_apart_are_pointed_out():
    rows = tuple(Weight(n, k, v, 1, v) for n, k, v in (("a", MANDATORY[0], 30), ("b", MANDATORY[1], 25), ("c", MANDATORY[2], 20), ("abs", "vehicle characteristics", 12), ("hybrid", "vehicle characteristics", 11)))
    w = Weights("BI", ("BI",), rows, 0.0)
    assert not w.violations() and w.close == ("vehicle characteristics",)


def test_linked_factors_are_taken_apart(data):
    p = analyze(FACTORS, data, RATES, linked=("persistency",))
    s = p.separated[0]
    assert s.factors == ("years", "persistency")
    assert {r.factor: r.final for r in p.weights[0].rows}["years"] == pytest.approx(s.distance["years"] * RATES["BI"])
    with pytest.raises(ValueError, match="no optional factor"):
        analyze(FACTORS, data, RATES, linked=("miles",))


# ---- the rating plan ---------------------------------------------------------------------------


def test_factors_come_from_and_go_back_to_a_rating_plan(data):
    from ferguson_ratemaking.plan import Plan, Table

    tables = [Table.of("base rate", "coverage", {"BI": 300.0, "Coll": 700.0}), Table.of("record", ["coverage", "record"], {(c, k): v for c in RATES for k, v in NOW["record"].items()})]
    tables += [Table.of(f"{c} {n}", n, NOW[n]) for n in ("miles", "years", "persistency") for c in RATES]
    current = Plan("p", tuple(tables), (), "premium", coverages=tuple(RATES))
    factors = factors_from_plan(current, KIND)
    assert [f.current for f in factors] == [f.current for f in FACTORS]
    new = analyze(factors, data, RATES)
    changed = new.new_plan(current)
    assert changed.table("record").value("BI", "two") == factors_of(new, "BI", "record")["two"].selected
    assert changed.table("Coll years").value("0-5") == factors_of(new, "Coll", "years")["0-5"].selected
    assert changed.table("base rate") == current.table("base rate")


# ---- exhibits and write-ups ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def corrected(data):
    factors = [*FACTORS[:3], factor("persistency", HEAVY), *BANDS]
    return analyze(factors, data, RATES, full_credibility=1e7, good_driver_share=0.75, correct="temper", bands=BandRule(5), linked=("persistency",), changes={"BI": 0.1})


def test_both_methods_of_the_instructions_reach_the_same_relativities(plan):
    a, b = (sequential_exhibit(plan, "BI", m) for m in ("loss residual", "prior relativities"))
    for x, y in zip(a.rows, b.rows):
        assert x["weighted"] == y["weighted"] and x["indicated"] == y["indicated"]
        if x["actual"]:
            assert x["actual"] / x["expected"] == pytest.approx(x["indicated"]) == pytest.approx(y["actual"] / y["expected"])
            assert x["residual"] == pytest.approx(x["actual"] - x["expected"], abs=1e-9)


def test_exhibits_show_both_the_first_and_the_corrected_weights(corrected):
    es = {e.id: e for e in class_plan_exhibits(corrected, changes={"BI": 0.1})}
    s = es["Class plan exhibit 7, BI"]
    row = next(r for r in s.rows if r["factor"] == "Persistency")
    assert row["final"] < row["initial"] and row["final"] == pytest.approx(row["initial"] * row["correction"], rel=0.1)  # rated together with experience, so not quite in proportion
    assert {"Class plan exhibit 7 calculation, BI", "Class plan exhibit 7 calculation before correction, BI", "Class plan exhibit 7 separation, BI", "Class plan exhibit 8"} <= set(es)
    total = next(r for r in es["Class plan exhibit 7 calculation, BI"].rows if r["category"] == "Total")
    assert total["weight"] == pytest.approx(next(r for r in s.rows if r["factor"] == "Record")["final"])


def test_every_formula_in_the_class_plan_workbook_gives_the_engines_number(corrected, tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    pytest.importorskip("lxml")
    from ferguson_ratemaking.documents import excel
    from ferguson_ratemaking.forms.workbook import calculator, recalculate

    if calculator() is None:
        pytest.skip("needs LibreOffice")
    es = class_plan_exhibits(corrected, changes={"BI": 0.1})
    path = excel.write(tmp_path / "c.xlsx", es, title="Class plan")
    worked, book, names, count = recalculate(path), openpyxl.load_workbook(path), excel.sheet_names(es), 0
    for e in es:
        for r, row in enumerate([*e.rows, *([e.total] if e.total else [])], 5):
            for i, c in enumerate(e.columns, 1):
                f = book[names[e.id]].cell(r, i)
                if f.data_type == "f":
                    count += 1
                    assert worked[names[e.id], f.coordinate] == pytest.approx(row[c.key], rel=1e-6, abs=1e-6), (e.id, f.coordinate, f.value)
    assert count > 500


def test_the_write_ups_agree_with_the_analysis_and_ask_for_the_rest(corrected, plan, tmp_path):
    pytest.importorskip("docx")
    from ferguson_ratemaking.documents.ca_classplan import prepare_class_plan

    f = prepare_class_plan(corrected, {"company": "Example Insurance", "purpose": "Costs by rating factor have moved."}, effective=date(2026, 9, 1), changes={"BI": 0.1}, removed={"marital status": "California no longer allows it."})
    assert f.check().clean and f.check().checked > 30
    text = f.memorandum.plain()
    assert "Costs by rating factor have moved." in text and "Marital status is no longer a rating factor." in text and "in this order: record, miles, years" in text
    assert "each category's distance from 1.00 was multiplied by" in text
    ids = {m.id for m in f.missing}
    assert {"loss adjustments", "program", "checklist/class plan exhibit 2"} <= ids and "purpose" not in ids and "weight correction" not in ids
    assert "does not apply" in f.availability.plain()
    names = [p.name for p in f.write(tmp_path)]
    assert len(names) == 8 and "Exhibit 3 Data Availability.docx" in names
    edited = replace(f, exhibits=tuple(e.with_cell(0, "offset", 0.5) if e.id == "Class plan exhibit 8" else e for e in f.exhibits))
    assert not edited.check().clean


def test_weights_out_of_order_are_never_called_in_order(data):
    pytest.importorskip("docx")
    from ferguson_ratemaking.documents.ca_classplan import prepare_class_plan

    p = analyze([*FACTORS[:3], factor("persistency", HEAVY)], data, RATES, full_credibility=1e18)
    f = prepare_class_plan(p)
    assert "In every case" not in f.memorandum.plain()
    assert {"weight correction", "good driver share"} <= {m.id for m in f.missing}


def test_other_data_have_to_be_explained(plan):
    pytest.importorskip("docx")
    from ferguson_ratemaking.documents.ca_classplan import data_availability, prepare_class_plan

    w = data_availability(plan, {"why unavailable": "The program opened in 2025."}, source="own and one other")
    assert "The program opened in 2025." in w.plain() and "does not apply" not in w.plain()
    assert {m.id: m.who for m in w.missing} == {"other source": "carrier", "why suitable": "us", "alternatives": "us", "collection plan": "carrier"}
    assert any("Exhibit 15" in m.asks for m in prepare_class_plan(plan, source="adopted").missing)
    with pytest.raises(ValueError):
        data_availability(plan, source="the 10,000 vehicle file")
    with pytest.raises(KeyError):
        prepare_class_plan(plan, {"purpse": "x"})


def test_a_large_move_on_few_claims_is_pointed_out(data):
    d = data.copy()
    d["claims"] /= 100
    d["loss"] /= 100
    one = d.index[(d.coverage == "BI") & (d.record == "two")][0]
    d.loc[one, "loss"] *= 5000
    p = analyze(FACTORS, d, RATES)
    assert any(t[:3] == ("BI", "record", "two") for t in p.thin)
    assert "few claims behind a large move: record two" in " ".join(sequential_exhibit(p, "BI").footnotes)
