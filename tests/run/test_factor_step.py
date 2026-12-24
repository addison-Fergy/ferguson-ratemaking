"""Factor selection inside the run: from evidence to selected factors, base rates and customers."""
import math
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ferguson_ratemaking.classification import loss_ratio_relativities, pure_premium_relativities
from ferguson_ratemaking.exhibits.filing import factor_exhibits, package
from ferguson_ratemaking.modeling.importer import import_model
from ferguson_ratemaking.modeling.model import RatingModel
from ferguson_ratemaking.modeling.terms import Curve, Factor, Interaction
from ferguson_ratemaking.plan.book import rate_book
from ferguson_ratemaking.plan.tables import Band, Key, Table
from ferguson_ratemaking.run.choices import Choice, Pick, Selected
from ferguson_ratemaking.run.factors import EXPERIENCE, FactorStudy, factor_evidence, select_factors
from ferguson_ratemaking.run.filing import FilingRun, Settings
from ferguson_ratemaking.run.graph import StepFailed
from ferguson_ratemaking.run.store import load_run, replay, save_run

COVERAGES = ("BI", "PD", "MP", "UM", "Comp", "Coll")
MILES, GOOD = "PD annual_mileage", "PD good_driver"


@pytest.fixture(scope="module")
def experience(carrier):
    """Exposure, claims, losses and premium at current rates by vehicle, for property damage."""
    from ferguson_ratemaking.synth.risk import exposure_pieces
    p = exposure_pieces(carrier["life"], date(2025, 12, 31))
    p = p[p.has_PD.astype(bool)]
    x = p.groupby(["policy_id", "vehicle_id", "annual_mileage", "good_driver"], as_index=False).agg(exposure=("car_years", "sum"), on_level_premium=("annual_PD", "mean"))
    x["on_level_premium"] *= x.exposure
    c = carrier["claims"].claims
    c = c[c.coverage == "PD"].groupby("vehicle_id").agg(claims=("claim_id", "nunique"), loss=("ultimate_loss", "sum"))
    first = ~x.vehicle_id.duplicated()
    x = x.join(c, on="vehicle_id")
    x[["claims", "loss"]] = x[["claims", "loss"]].where(first, 0.0).fillna(0.0)
    return x.assign(coverage="PD")[["coverage", "annual_mileage", "good_driver", "exposure", "on_level_premium", "claims", "loss"]]


@pytest.fixture(scope="module")
def run(carrier, experience):
    glm = import_model([["term", "level", "estimate", "std error"], ["(Intercept)", "", -3.0, 0.1], ["good_driver", "Y", math.log(0.72), 0.04]], family="poisson", name="PD frequency", bases={"good_driver": "N"})
    ticks = iter(range(1000))
    return FilingRun(Settings(COVERAGES, date(2025, 12, 31), date(2026, 7, 1), years=3, loss_cap=100_000.0), carrier["tables"] | {EXPERIENCE: experience},
                     [Choice(f"filed change/{c}", 0.06, "actuary", "market") for c in COVERAGES] + [Choice("loss trend/UM", 0.08, "actuary", "same as BI")],
                     current_plan=carrier["plan"], book=carrier["book"], models={"PD frequency": glm}, clock=lambda: f"t{next(ticks)}",
                     studies=[FactorStudy(MILES, coverage="PD"), FactorStudy(GOOD, model="PD frequency")]).complete()


def test_one_way_matches_the_textbook_method(run, experience):
    ev = run[f"factors/{MILES}"].evidence
    t = run.current_plan.table(MILES)
    s = experience.groupby("annual_mileage")[["exposure", "claims", "loss", "on_level_premium"]].sum()
    current = {c[0]: v for c, v in t.rows}
    seen = [r for r in ev.rows if r.indicated is not None]
    base = ev.base[None][0]
    assert base == s.exposure.idxmax()  # no row of this table is at 1.00, so the largest is held
    levels = [r.cells[0] for r in seen]
    theirs = pure_premium_relativities(levels, s.exposure[levels], s.loss[levels], [current[v] for v in levels], 1, base)
    by = {x.level: x for x in theirs.rows}
    held = current[base]
    for r in seen:
        assert r.indicated == pytest.approx(held * by[r.cells[0]].indicated / by[base].indicated)
        assert r.exposure == pytest.approx(s.exposure[r.cells[0]]) and 0 <= r.credibility <= 1
    ratio = factor_evidence(FactorStudy(MILES, coverage="PD", method="loss ratio"), t, {}, experience, 1082)
    theirs = loss_ratio_relativities(levels, s.on_level_premium[levels], s.loss[levels], s.claims[levels], [current[v] for v in levels], 1082, base)
    want = {x.level: held * x.at_base for x in theirs.rows}
    for r in ratio.rows:
        if r.indicated is not None:
            assert r.weighted == pytest.approx(want[r.cells[0]])


def test_an_imported_model_sets_the_factor_and_its_interval(run):
    s = run[f"factors/{GOOD}"]
    rows = {r.cells: r for r in s.evidence.rows}
    assert s.label == "indicated" and s.values[("N",)] == 1.0 and s.values[("Y",)] == pytest.approx(0.72)
    assert (rows[("Y",)].low, rows[("Y",)].high) == pytest.approx((0.72 * math.exp(-1.96 * 0.04), 0.72 * math.exp(1.96 * 0.04)), rel=1e-4)
    assert dict(run["proposed plan"][0].table(GOOD).rows) == s.values


def test_changing_one_factor_changes_everything_after_it(run):
    then = run["proposed plan"]
    row = (run.current_plan.table(MILES).rows[5][0])
    other = run.set_factor(MILES, row, 1.4, "actuary", "competitors are higher")
    plan, impact = other["proposed plan"]
    assert dict(plan.table(MILES).rows)[row] == 1.4 and other.choices[f"factors/{MILES}"].reviewed
    # the factor's own coverage is rebalanced to the same filed change, on lower base rates; nothing else moves
    old, new = (dict(p.table("PD base rate").rows)[("PD",)] for p in (then[0], plan))
    assert new <= old and impact.change_by_coverage["PD"] == pytest.approx(0.06, abs=0.004)
    assert plan.table("BI base rate") == then[0].table("BI base rate") and not np.array_equal(impact.proposed, then[1].proposed)
    np.testing.assert_allclose(rate_book(plan, other.book).premium, impact.proposed)
    redone = {e.step for e in other.events if e.action == "computed"}
    assert redone == {f"factors/{MILES}", "proposed plan"}
    # a second row by hand keeps the first
    again = other.set_factor(MILES, run.current_plan.table(MILES).rows[6][0], 1.1, "actuary")
    assert again[f"factors/{MILES}"].values[row] == 1.4
    assert "competitors are higher" in other.log[-1].what
    whole = other.choose(f"factors/{MILES}", Pick("current"), "actuary", "too few claims")
    assert whole[f"factors/{MILES}"].table.rows == run.current_plan.table(MILES).rows


def test_the_exhibits_show_the_selection_and_tie_to_the_rate_pages(run):
    row = next(r.cells for r in run[f"factors/{MILES}"].evidence.rows if r.indicated is not None and r.credibility > 0.2)
    new = run.set_factor(MILES, row, 1.9, "actuary").choose(f"factors/{GOOD}", Pick("current"), "actuary")
    f, = factor_exhibits(new, MILES)
    assert row[0] in f.unexplained and "" .join(f.exhibit.footnotes).count("held at its current factor") == 1
    g, = factor_exhibits(new, GOOD)
    assert g.unexplained == ("Y",)
    assert not factor_exhibits(new.set_factor(MILES, row, 1.9, "actuary", "state rule"), MILES)[0].unexplained
    p = package(new)
    assert p.check().clean
    e = p.exhibit(f"Factor support: {MILES}")
    at = next(i for i, r in enumerate(e.rows) if r["level"] == row[0])
    assert p.with_exhibit(e.with_cell(at, "selected", 1.91)).check().mismatches


def test_a_run_with_studies_is_saved_and_replayed(run, tmp_path):
    new = run.set_factor(MILES, run.current_plan.table(MILES).rows[3][0], 1.05, "actuary", "smooth")
    folder = save_run(new, tmp_path)
    back = load_run(folder)
    assert back.id == new.id and back.studies == new.studies and back.models == new.models and replay(folder).same


def test_new_evidence_keeps_reviewed_selections_only(run):
    a = run.set_factor(MILES, run.current_plan.table(MILES).rows[3][0], 1.05, "actuary")
    b = a.with_studies([FactorStudy(MILES, coverage="PD", method="loss ratio")])
    assert isinstance(b.choices[f"factors/{MILES}"].value, Selected) and f"factors/{GOOD}" not in b.choices
    assert b.with_settings(years=2).choices[f"factors/{MILES}"].reviewed
    assert dict(b["proposed plan"][0].table(GOOD).rows) == dict(run.current_plan.table(GOOD).rows)


# ---- how a model's terms meet the plan's rows ----------------------------------------

def model(*terms, coefs, name="m"):
    return RatingModel(name, "poisson", 0.0, terms, coefs)


def test_bands_curves_groups_and_interactions_land_on_the_plans_rows():
    age = Factor("age", (Band(None, 25), Band(25, 65), Band(65, None)), Band(25, 65), breaks=(25, 65))
    zone = Factor("zone", ("1-2", "3"), "3", groups=((1, "1-2"), (2, "1-2")))
    m = model(age, zone, Interaction(age, zone), Curve("score", base=700.0), coefs=((0.5, 0.2), (0.1,), (0.05, 0.0), (-0.001,)))

    def values(t, **k):
        return factor_evidence(FactorStudy(t.name, model="m", **k), t, {"m": m}, None, 1082)
    t = Table.of("age", Key("age", "range", closed="left"), {Band(16, 21): 1.5, Band(21, 25): 1.3, Band(25, 65): 1.0, Band(65, None): 1.1})
    assert [r.indicated for r in values(t).rows] == pytest.approx([math.exp(0.5)] * 2 + [1.0, math.exp(0.2)])
    # the base row is held at its current factor, whatever that is
    t = Table.of("zone", "zone", {"1": 0.9, "2": 1.2, "3": 0.8, "9": 1.4})
    ev = values(t)
    assert [r.indicated for r in ev.rows] == [pytest.approx(0.8 * math.exp(0.1)), pytest.approx(0.8 * math.exp(0.1)), pytest.approx(0.8), None]
    assert ev.silent == (("9",),) and "keep their current factor" in ev.notes[-1]
    assert select_factors(t, ev, Pick("indicated")).values[("9",)] == 1.4
    t = Table.of("score factor", Key("score", "interpolate"), {500: 1.1, 700: 1.0, 800: 0.95}, decimals=2)
    assert select_factors(t, values(t), Pick("indicated")).values == {(500,): 1.22, (700,): 1.0, (800,): 0.9}
    t = Table.of("zone and age", ["zone", Key("age", "range", closed="left")], {("3", Band(25, 65)): 1.0, ("1", Band(16, 25)): 1.6})
    assert [r.indicated for r in values(t).rows] == pytest.approx([1.0, math.exp(0.5 + 0.1 + 0.05)])
    with pytest.raises(ValueError, match="crosses the model's bands"):
        values(Table.of("age", Key("age", "range", closed="left"), {Band(16, 30): 1.5, Band(30, 65): 1.0}))
    with pytest.raises(ValueError, match="no term for table"):
        values(Table.of("symbol", "symbol", {1: 1.0}))


def test_a_table_by_coverage_takes_a_model_for_each():
    z = Factor("zone", ("A", "B"), "A")
    models = {"bi": model(z, coefs=((0.3,),)), "pd": model(z, coefs=((-0.2,),))}
    t = Table.of("zone", ["coverage", "zone"], {("BI", "A"): 1.0, ("BI", "B"): 1.1, ("PD", "A"): 2.0, ("PD", "B"): 1.9, ("MP", "A"): 1.0, ("MP", "B"): 1.3})
    ev = factor_evidence(FactorStudy("zone", model={"BI": "bi", "PD": "pd"}), t, models, None, 1082)
    assert [r.indicated for r in ev.rows] == [1.0, pytest.approx(math.exp(0.3)), 2.0, pytest.approx(2 * math.exp(-0.2)), None, None]
    data = pd.DataFrame({"coverage": ["BI", "BI", "PD", "PD", "MP", "MP"], "zone": list("ABABAB"), "exposure": 100.0, "claims": 500, "loss": [100.0, 150.0, 200.0, 100.0, 50.0, 50.0]})
    ev = factor_evidence(FactorStudy("zone"), t, {}, data, 500)
    assert [r.weighted for r in ev.rows] == pytest.approx([1.0, 1.5, 2.0, 1.0, 1.0, 1.0])


def test_what_the_evidence_cannot_support_is_refused(run, experience):
    t = run.current_plan.table(MILES)
    with pytest.raises(ValueError, match="does not: over a million"):
        factor_evidence(FactorStudy(MILES, coverage="PD"), t, {}, pd.concat([experience, experience.head(1).assign(annual_mileage="over a million")]), 1082)
    with pytest.raises(ValueError, match="no on_level_premium"):
        factor_evidence(FactorStudy(MILES, coverage="PD", method="loss ratio"), t, {}, experience.drop(columns="on_level_premium"), 1082)
    with pytest.raises(ValueError, match="which one table"):
        factor_evidence(FactorStudy(MILES), t, {}, experience, 1082)
    with pytest.raises(KeyError, match="not given"):
        run.with_studies([FactorStudy(GOOD, model="another")])
    with pytest.raises(ValueError, match="base rates"):
        run.with_studies([FactorStudy("PD base rate")])
    with pytest.raises(StepFailed, match="no alternative"):
        run.choose(f"factors/{GOOD}", Pick("credibility weighted"), "actuary")[f"factors/{GOOD}"]
    with pytest.raises(KeyError, match="no row"):
        run.set_factor(GOOD, "maybe", 1.0, "actuary")
    zero = Table.of("x", "x", {"a": 1.0, "b": 1.0})
    ev = factor_evidence(FactorStudy("x"), zero, {}, pd.DataFrame({"x": ["a", "b"], "exposure": 1.0, "claims": [5, 0], "loss": [9.0, 0.0]}), 1082)
    with pytest.raises(ValueError, match="would be 0"):
        select_factors(zero, ev, Pick("indicated"))
    assert select_factors(zero, ev, Pick("credibility weighted")).values == {("a",): 1.0, ("b",): 1.0} or ev.rows[1].weighted < 1
