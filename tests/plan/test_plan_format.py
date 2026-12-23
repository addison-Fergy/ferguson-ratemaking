"""Rating plan format v2: rules, structure, save/load, checks, versions, and v1 conversion."""
import math
from dataclasses import replace
from datetime import date

import pytest
from hypothesis import given, strategies as st

from ferguson_ratemaking import rating_plan as v1
from ferguson_ratemaking.plan import (
    ANY, DOLLAR, PENNY, Agg, Assignment, Attr, Band, Calculation, Const, Entity, Key, Look, MissingField, Plan,
    PlanLibrary, RatingError, Ref, Rounding, Step, Table, TableError, all_of, at_least, dumps, eq, fingerprint, from_v1,
    ge, greatest, if_, is_in, least, loads, lt, not_, plus, present, rate, start, times,
)
from ferguson_ratemaking.plan.rater import apply_rounding
from golden import test_wm_ch2_rating_manuals as wm


def one(steps, tables=(), entities=(), coverages=(), **kw):
    return Plan("t", tuple(tables), (Calculation("p", tuple(steps)),), "p", entities=tuple(entities), coverages=coverages, **kw)


# ---- tables ----

def test_bands_wildcards_defaults_and_text_values():
    age = Table.of("age", [Key("age", "range")], {Band(16, 29): 1.5, Band(30, 39): 1.1, Band(40, None): 1.0})
    assert [age.value(a) for a in (16, 37, 39, 40, 99)] == [1.5, 1.1, 1.1, 1.0, 1.0]
    with pytest.raises(TableError, match="age=12"):
        age.value(12)
    with pytest.raises(TableError, match="not a number"):
        age.value("37")
    score = Table.of("score", [Key("score", "range", closed="left")], {Band(None, 600): 1.3, Band(600, 700): 1.0})
    assert (score.value(599.9), score.value(600)) == (1.3, 1.0)
    rule = Table.of("zone", ["county", "zip"], {("Kern", ANY): "T1", ("Kern", 93301): "T2", (ANY, ANY): "T9"})
    assert [rule.value(*k) for k in (("Kern", 93301), ("Kern", 1), ("Inyo", 1))] == ["T2", "T1", "T9"]
    assert Table.of("x", "k", {"a": 2.0}, default=1.0).value("zzz") == 1.0


def test_table_problems_are_reported():
    t = Table("age", (Key("age", "range"),), (((Band(16, 29),), 1.5), ((Band(29, 35),), 1.2), ((Band(40, None),), 1.0)))
    assert [("overlap" in p, "nothing between" in p) for p in t.problems()] == [(True, False), (False, True)]
    assert "twice" in Table("a", (Key("a"),), (((1,), 1.0), ((1,), 2.0))).problems()[0]
    with pytest.raises(ValueError):
        Table.of("a", ["x", "y"], {1: 2.0})


def test_table_edits():
    t = Table.of("base", ["coverage", "terr"], {("BI", 1): 100.0, ("BI", 2): 120.0, ("PD", 1): 50.0}, decimals=0)
    assert dict(t.scaled({"BI": 1.055}).rows) == {("BI", 1): 106.0, ("BI", 2): 127.0, ("PD", 1): 50.0}
    assert t.with_values({("BI", 1): 99.0}).value("BI", 1) == 99.0
    with pytest.raises(KeyError):
        t.with_values({("BI", 9): 1.0})


# ---- rounding ----

@pytest.mark.parametrize("x,r,want", [
    (2.5, DOLLAR, 3), (-2.5, DOLLAR, -3), (1.295, PENNY, 1.30), (2.5, Rounding(0, "half_even"), 2),
    (2.01, Rounding(0, "up"), 3), (2.99, Rounding(0, "down"), 2), (12.5, Rounding(increment=5), 15),
    (0.1 + 0.2, Rounding(1, "up"), 0.3), (1.13, Rounding(increment=0.05), 1.15),
])
def test_rounding(x, r, want):
    assert apply_rounding(x, r) == want


# ---- rules ----

def test_conditions_subtotals_caps_and_blank_fields():
    plan = one([
        start(100.0), times(1.2, "youthful", when=lt(Attr("age"), 25), save_as="after age"),
        times(if_(all_of(eq(Attr("home"), True), ge(Attr("years"), 3)), 0.9, 1.0), "bundle"),
        Step("discount cap", "at_least", Ref("after age") * 0.95), at_least(50.0),
    ])
    assert rate(plan, dict(age=20, home=True, years=5)).premium == pytest.approx(114.0)
    with pytest.raises(RatingError, match="after age"):  # subtotal never set because the step was skipped
        rate(plan, dict(age=40, home=True, years=5))
    with pytest.raises(MissingField, match=r"policy, p, youthful: field 'age' is missing"):
        rate(plan, dict(age=float("nan"), home=True, years=5))
    p2 = one([start(if_(present(Attr("score")), 2.0, 1.0))])
    assert (rate(p2, {}).premium, rate(p2, {"score": 700}).premium) == (1.0, 2.0)
    assert rate(one([start(if_(is_in(Attr("t"), "A", "B"), 1.0, 9.0))]), {"t": "B"}).premium == 1.0


def test_renewal_cap_carries_to_the_next_term():
    plan = Plan("capped", (), (
        Calculation("uncapped", (start(Attr("rate")),)),
        Calculation("premium", (
            start(Ref("uncapped"), "uncapped"),
            Step("renewal cap", "at_most", Attr("prior_capped", 0) * 1.10, when=present(Attr("prior_capped")), round=DOLLAR),
        )),
    ), "premium", carry_forward=(("prior_capped", Ref("premium")), ("still_capped", lt(Ref("premium"), Ref("uncapped")))))
    policy, path = {"rate": 1300, "prior_capped": 1000}, []
    for _ in range(4):
        r = rate(plan, policy)
        path.append(r.premium)
        policy |= {"prior_capped": r.carry_forward["prior_capped"]}
    assert path == [1100, 1210, 1300, 1300] and r.carry_forward["still_capped"] is False


# ---- structures other than auto ----

def test_commercial_package_and_umbrella():
    """Locations with buildings and classes, a policy minimum, and an umbrella priced from what is under it."""
    plan = Plan(
        "BOP", (Table.of("building rate", ["construction"], {"frame": 0.30, "masonry": 0.20}),
                Table.of("class rate", [Key("class", source=Attr("_key"))], {"office": 0.5, "restaurant": 4.0}),
                Table.of("territory", ["territory"], {1: 1.0, 2: 1.25})),
        (
            Calculation("building premium", (start("building rate"), times(Attr("value") / 100.0, "per $100"),
                                             times("territory", round=DOLLAR)), level="building"),
            Calculation("liability premium", (start(Agg("sum", "sales", Look("class rate") * Attr("_value") / 1000.0)),
                                              times("territory", round=DOLLAR)), level="location"),
            Calculation("package premium", (
                start(Agg("sum", "building", Ref("building premium")), "buildings"),
                plus(Agg("sum", "location", Ref("liability premium")), "liability"),
                times(0.95, "3+ buildings", when=ge(Agg("count", "building"), 3), round=DOLLAR), at_least(500.0))),
            Calculation("umbrella", (start(Ref("package premium") * 0.10 + Agg("sum", "underlying", Attr("premium")) * 0.05),
                                     at_least(250.0)), when=Attr("umbrella", False)),
            Calculation("premium", (start(Ref("package premium") + Ref("umbrella")),)),
        ), "premium",
        entities=(Entity("location", "locations"), Entity("building", "buildings", "location"),
                  Entity("sales", "sales", "location"), Entity("underlying", "underlying")),
    )
    assert plan.problems() == []
    policy = dict(umbrella=True, underlying=[{"premium": 2000}], locations=[
        dict(territory=2, sales={"office": 100_000, "restaurant": 200_000},
             buildings=[dict(construction="frame", value=400_000), dict(construction="masonry", value=100_000)]),
        dict(territory=1, sales={"office": 10_000}, buildings=[dict(construction="frame", value=50_000)])])
    r = rate(plan, policy)
    # 1,500 + 250 + 150 buildings; 1.25 x 850 = 1,063 + 5 liability; x 0.95
    assert r.results["policy", "package premium", None] == round((1900 + 1063 + 5) * 0.95)
    assert r.results["location[1]/building[2]", "building premium", None] == 250
    assert r.premium == 2820 + 382.0
    assert rate(plan, dict(locations=[])).premium == 500


# ---- assignment ----

def test_each_driver_once_then_leftovers():
    def plan(**kw):
        return Plan("a", (), (Assignment("d", "car", "driver", Attr("points"), **kw),
                              Calculation("car p", (start(Attr("d.points", 0)),), level="car"),
                              Calculation("p", (start(Agg("sum", "car", Ref("car p"))),))), "p",
                    entities=(Entity("car", "cars"), Entity("driver", "drivers")))
    policy = dict(cars=[{}, {}, {}], drivers=[{"points": 2}, {"points": 7}])
    links = lambda p: [rate(p, policy).links[f"car[{i}]", "d"] for i in (1, 2, 3)]
    assert links(plan()) == ["driver[2]"] * 3
    assert links(plan(method="highest_once")) == ["driver[2]", "driver[1]", None]
    assert links(plan(method="highest_once", leftover="reuse")) == ["driver[2]", "driver[1]", "driver[2]"]
    with pytest.raises(RatingError, match="2 driver records match"):
        rate(plan(method="given"), policy)


# ---- checks and errors ----

def test_problems_found_without_a_policy():
    plan = Plan("bad", (Table.of("f", "x", {1: 1.0}),), (
        Calculation("a", (times("f"), times("missing table"), plus(Ref("later")))),
        Calculation("b", (start(1.0),), level="boat"),
        Calculation("later", (start(1.0),)),
    ), "nope", base_tables=("zzz",))
    text = "\n".join(plan.problems())
    for part in ("must start with a 'set'", "no table called 'missing table'", "'later' is not calculated before",
                 "unknown entity 'boat'", "premium 'nope'", "base table 'zzz'"):
        assert part in text


def test_error_names_the_record_and_step():
    plan = Plan("v", (Table.of("symbol", "symbol", {1: 1.0}),), (
        Calculation("v", (start("symbol"),), level="vehicle", by_coverage=True),
        Calculation("p", (start(Agg("sum", "vehicle", Agg("sum", "coverage", Ref("v")))),))), "p",
        entities=(Entity("vehicle", "vehicles"),), coverages=("BI",))
    with pytest.raises(RatingError, match=r"vehicle\[2\], v \(BI\), base rate: table 'symbol' has no entry for symbol=99"):
        rate(plan, {"vehicles": [{"symbol": 1}, {"symbol": 99}]})
    assert plan.attributes() == ("symbol",)


# ---- save, load, identify ----

def test_save_load_keeps_types_and_fingerprint_tracks_content():
    t = Table.of("two way", ["a", "b"], {(1, "x"): 1.0, (True, "y"): 2, (3.5, "z"): "T1"})
    plan = one([start("two way")], [t], effective_new=date(2026, 7, 1), version="3")
    again = loads(dumps(plan))
    assert again == plan and [type(v) for _, v in again.tables[0].rows] == [float, int, str]
    assert type(again.tables[0].rows[1][0][0]) is bool
    assert fingerprint(again) == fingerprint(plan)
    assert fingerprint(plan.with_table(t.with_values({(1, "x"): 1.01}))) != fingerprint(plan)
    with pytest.raises(ValueError, match="format"):
        loads('{"format": "other"}')
    with pytest.raises(ValueError, match="unknown item"):
        loads(dumps(plan).replace('"is": "step"', '"is": "script"'))


def test_new_and_renewal_dates_pick_the_version():
    a = one([start(1.0)], version="1", effective_new=date(2025, 1, 1))
    b = replace(a, version="2", effective_new=date(2026, 7, 1), effective_renewal=date(2026, 9, 1))
    lib = PlanLibrary((b, a))
    assert lib.in_effect(date(2026, 8, 1)).version == "2"
    assert lib.in_effect(date(2026, 8, 1), renewal=True).version == "1"
    with pytest.raises(LookupError):
        lib.in_effect(date(2024, 1, 1))


# ---- version 1 plans keep their premiums ----

WC = dict(payroll={"8810": 35_000, "8825": 75_000, "8824": 100_000, "8826": 25_000},
          schedule_mods=[-0.10, 0.0, 0.0, -0.025, -0.05, 0.0], drug_screening=True, eap=False, rtw=False)


@pytest.mark.parametrize("plan,policies", [
    (wm.HOMEOWNERS, [wm.HO_QUOTE, wm.HO_QUOTE | {"aoi": 432_500, "claims_free": True}, wm.HO_QUOTE | {"aoi": 530_000}]),
    (wm.MEDMAL, [dict(employment="employed", specialty="psychiatric", part_time=True, territory=3, claims_free=False,
                      schedule_mods=[0.0, 0.25, 0.25], limit="1M/3M", deductible=1_000, cm_year=1, group_size=6)]),
    (wm.WORKERS_COMP, [WC]),
])
def test_textbook_plans_convert(plan, policies):
    new = from_v1(plan)
    assert new.problems() == [] and loads(dumps(new)) == new
    for p in policies:
        old, r = plan.rate(p), rate(new, p)
        assert r.premium == old.premium
        assert [l.running for l in r.lines][:len(old.lines)] == [l.premium for l in old.lines]


factor = st.floats(0.5, 2.0).map(lambda x: round(x, 3))


@given(st.lists(st.tuples(factor, factor), min_size=1, max_size=5), st.floats(50, 900), factor,
       st.sampled_from([None, 0, 2]), st.sampled_from([None, 0]), st.integers(0, 1), st.floats(0, 60))
def test_random_v1_plans_convert(factors, base, k, step_dec, final_dec, level, fee):
    steps = [v1.Base(v1.Lookup("base", ("c",), {0: base, 1: base * k}))]
    steps += [v1.Multiply(v1.Lookup("f", (f"x{i}",), dict(enumerate(f)))) for i, f in enumerate(factors)]
    steps += [v1.OneMinus((v1.Attribute("d", "d"), v1.Constant("d2", 0.05)), max_total=0.2),
              v1.ScheduleMod("mods", 0.25),
              v1.Add(v1.Constant("fee", fee)), v1.Minimum(v1.Constant("min", 100.0))]
    plan = v1.RatingPlan("r", tuple(steps), step_dec, final_dec)
    policy = {"c": level, "d": 0.3 * level, "mods": [0.1, 0.3 * level], **{f"x{i}": level for i in range(len(factors))}}
    want = plan.premium(policy)
    assert rate(from_v1(plan), policy).premium == (want if step_dec is not None else pytest.approx(want, rel=1e-12))
    both = from_v1({"BI": plan, "PD": plan.scale_base(0.5)})
    r = rate(both, policy)
    assert r.coverage_premium["BI"] == pytest.approx(want, rel=1e-12)
    assert r.premium == pytest.approx(want + plan.scale_base(0.5).premium(policy), rel=1e-12)
    assert rate(both.scale_base({"PD": 2.0}), policy).coverage_premium["BI"] == r.coverage_premium["BI"]


def test_a_python_function_cannot_be_converted():
    with pytest.raises(TypeError, match="Python function"):
        from_v1(v1.RatingPlan("f", (v1.Base(lambda p: 1.0),)))
