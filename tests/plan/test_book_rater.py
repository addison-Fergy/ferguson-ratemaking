"""The book rater must give the single-policy rater's answer on every record, and list the rest."""
import math
import random

import pytest

np = pytest.importorskip("numpy")

from golden import test_serff_ca_calcas_rating as calcas
from hypothesis import given, strategies as st

from ferguson_ratemaking.plan import (
    ANY, DOLLAR, PENNY, Agg, Assignment, Attr, Band, Calculation, Entity, IsLinked, Key, Look, Plan, RatingError,
    Ref, Rounding, Step, Table, all_of, any_of, at_least, eq, ge, gt, if_, is_in, lt, ne, not_, plus, present, rate,
    round_to, start, times,
)
from ferguson_ratemaking.plan.book import Book, rate_book, round_column
from ferguson_ratemaking.plan.rater import apply_rounding, build


def same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return a == b


def assert_agree(plan, policies):
    """Every policy: same premium, same results on every record, or both refuse it."""
    out = rate_book(plan, policies)
    refused = {e.row: e for e in out.exceptions}
    results = {(c.name, cov): iter(out.result(c.name, cov)) for c in plan.calculations if isinstance(c, Calculation)
               for cov in (plan.coverages if c.by_coverage else (None,))}
    for i, p in enumerate(policies):
        try:
            one = rate(plan, p)
        except RatingError as err:
            assert i in refused, f"policy {i} should be refused: {err}"
            one = None
        else:
            assert i not in refused, f"policy {i}: {refused[i]}"
            assert same(out.premium[i], one.premium)
            for c in plan.coverages if plan.coverage_premium else ():
                assert same(out.coverage_premium[c][i], one.coverage_premium[c])
            for k, v in one.carry_forward.items():
                assert same(out.carry_forward[k][i], v)
        _, by = build(plan, p)
        for (name, cov), values in results.items():
            level = next(c.level for c in plan.calculations if isinstance(c, Calculation) and c.name == name)
            for n in by[level]:
                got = next(values)
                if one is not None:
                    assert same(got, one.results[n.path, name, cov]), (i, n.path, name, cov)
    return out


# ---- a real plan ----

def household(r):
    cars = [dict(vehicle_id=c, model=c, type="auto", model_year=2008, usage=r.choice(["Pleasure", "Short Commute", "Business"]),
                 annual_miles=r.randrange(0, 40_000), safe_driving_class=r.choice("AB"),
                 **{f"has_{c}": r.random() < 0.8 for c in calcas.COV if c != "UMPD"})
            for c in r.sample(["Accord", "Explorer", "Prius"], r.randint(1, 3))]
    drivers = [dict(assigned_vehicle=r.choice(cars)["vehicle_id"], years_licensed=r.randint(0, 60),
                    marital=r.choice(["single", "married"]), points=r.choice([0, 0, 0, 3, 5, 21]), occasional=r.random() < .3,
                    good_driver=r.random() < .8, good_student=False, driver_training=r.random() < .2) for _ in range(r.randint(1, 4))]
    for c in cars:  # everyone gets at least one driver
        if not any(d["assigned_vehicle"] == c["vehicle_id"] for d in drivers):
            drivers.append(dict(drivers[0], assigned_vehicle=c["vehicle_id"]))
    return dict(program="teachers", limits=r.choice(["100/300", "30/60"]), zip=r.choice([92612, 94605, 90036]),
                multi_car=len(cars) > 1, household=r.choice(["1x1", "3x2"]), years_with_company=0, gold_star="platinum",
                vehicles=cars, drivers=drivers)


def test_california_casualty_book_agrees_including_refusals():
    r = random.Random(5)
    book = [household(r) for _ in range(250)]
    book[3]["vehicles"][0]["usage"] = "Racing"
    book[7]["drivers"][0]["years_licensed"] = None
    book[9]["vehicles"] = []
    out = assert_agree(calcas.PLAN, book)
    assert 3 in {e.row for e in out.exceptions} and 7 in {e.row for e in out.exceptions}
    assert out.premium[9] == 75 and out.ok.sum() > 50
    bad = next(e for e in out.exceptions if e.row == 3)
    assert "vehicle[1], coverage premium" in bad.where and "usage='Racing'" in bad.message
    good = int(np.flatnonzero(out.ok)[0])
    assert out.explain(good).premium == out.premium[good]
    assert sum(n for _, n in out.exception_summary()) == len(out.exceptions) == (~out.ok).sum()


# ---- a plan that uses every feature at once ----

KITCHEN_SINK = Plan(
    "everything",
    (
        Table.of("base", ["coverage", "state"], {("A", "TX"): 100.0, ("A", ANY): 80.0, ("B", ANY): 33.3}),
        Table.of("tier", [Key("score", "range", closed="left")], {Band(None, 600): "bad", Band(600, None): "good"}),
        Table.of("tier factor", ["coverage", Key("tier", source=Ref("tier"))],
                 {("A", "bad"): 1.31, ("A", "good"): 0.87, ("B", "bad"): 1.1}, default=1.0),
        Table.of("aoi", [Key("value", "interpolate")], {100: 0.5, 200: 1.0, 500: 1.9}, beyond=(50.0, 0.05), interpolation_decimals=3),
        Table.of("class", [Key("class", source=Attr("_key"))], {"x": 0.7, "y": 1.9}),
    ),
    (
        Calculation("tier", (Step("tier", "set", Look("tier")),), otherwise="good", when=present(Attr("score"))),
        Calculation("person", (start(Attr("age") / 10.0), times(1.5, when=lt(Attr("age"), 25), round=Rounding(increment=0.25))),
                    level="person"),
        Assignment("lead", "item", "person", Ref("person") + if_(eq(Attr("item_id"), 2), Attr("bonus", 0), 0.0),
                   method="highest_once", leftover="reuse", eligible=ge(Attr("age"), 18)),
        Calculation("item", (
            start("base"),
            times("tier factor", round=PENNY, save_as="tiered"),
            times("aoi", when=gt(Attr("value"), 0)),
            times(Ref("lead.person", None), "lead", when=ge(Attr("lead.age", 0), 18), round=PENNY),
            Step("credit", "subtract", Agg("min", "part", Attr("_value"), where=gt(Attr("_value"), 1), empty=0.0)),
            Step("discount", "multiply", 1.0 - Attr("discount_{coverage}", 0.0), value_round=Rounding(1)),
            Step("floor", "at_least", Ref("tiered") * 0.25, coverages=("A",), round=Rounding(0, "up")),
            Step("cap", "at_most", Attr("limits.cap", 400)),
        ), level="item", by_coverage=True, when=any_of(eq(Attr("coverage"), "A"), Attr("wants_b", False))),
        Calculation("other people", (start(Agg("count", "person", where=not_(IsLinked("lead")))),), level="item"),
        Calculation("classes", (start(Agg("sum", "sales", round_to(Look("class") * Attr("_value"), 2))),)),
        Calculation("total", (
            start(Agg("sum", "item", Agg("sum", "coverage", Ref("item"))), round=DOLLAR), plus(Ref("classes")),
            plus(Agg("mean", "person", Attr("age"), empty=0.0), when=is_in(Attr("state"), "TX", "CA")),
            plus(Agg("sum", "part", Attr("_value")), "all parts, two levels down"),
            times(Agg("product", "item", Attr("k", 1.0))),
            times(if_(all_of(Agg("any", "person", lt(Attr("age"), 21)), ne(Attr("state"), "TX")), 1.2, 1.0)),
            at_least(Agg("max", "coverage", if_(eq(Attr("coverage"), "B"), 60.0, 50.0)), round=PENNY),
        )),
    ),
    "total", "item",
    entities=(Entity("item", "items"), Entity("person", "people"), Entity("part", "parts", "item"), Entity("sales", "sales")),
    coverages=("A", "B"), carry_forward=(("last", Ref("total")), ("tier", Ref("tier"))),
)

maybe = lambda s: st.one_of(st.none(), s)
num = st.floats(0, 900).map(lambda x: round(x, 2))
item = st.fixed_dictionaries(
    {"item_id": st.integers(1, 3), "value": st.one_of(st.sampled_from([0, 100, 200, 350]), num)},
    optional={"wants_b": maybe(st.booleans()), "k": st.sampled_from([0.9, 1.1]), "discount_A": st.sampled_from([.05, .15, .3]),
              "limits": st.fixed_dictionaries({}, optional={"cap": st.integers(5, 300)}), "state": st.sampled_from(["TX", "NV"]),
              "parts": st.lists(st.sampled_from([0.5, 1.5, 2.5, 4.0]), max_size=3)})
person = st.fixed_dictionaries({"age": st.one_of(st.integers(15, 80), st.none())}, optional={"bonus": st.integers(0, 9)})
policy = st.fixed_dictionaries(
    {"state": st.sampled_from(["TX", "CA", "OR"])},
    optional={"score": maybe(st.integers(500, 700)), "items": st.lists(item, max_size=3), "people": st.lists(person, max_size=3),
              "sales": st.dictionaries(st.sampled_from(["x", "y", "z"]), num, max_size=2), "wants_b": st.booleans()})


@given(st.lists(policy, min_size=1, max_size=8))
def test_every_feature_agrees_with_the_single_policy_rater(policies):
    assert KITCHEN_SINK.problems() == []
    assert_agree(KITCHEN_SINK, policies)


# ---- rounding ----

@given(st.lists(st.one_of(st.floats(-1e6, 1e6), st.integers(-10**6, 10**6).map(lambda n: n / 200),
                          st.integers(-10**6, 10**6).map(lambda n: n / 200 + 3e-12)), min_size=1, max_size=30),
       st.sampled_from([Rounding(0), Rounding(2), Rounding(3), Rounding(-1), Rounding(2, "up"), Rounding(0, "down"),
                        Rounding(1, "half_even"), Rounding(increment=5), Rounding(increment=0.05, mode="up")]))
def test_rounding_is_identical(xs, r):
    assert round_column(np.array(xs), r).tolist() == pytest.approx([apply_rounding(x, r) for x in xs], rel=1e-15, abs=1e-12)


# ---- building a book from flat tables ----

def test_flat_tables_match_nested_records():
    pd = pytest.importorskip("pandas")
    r = random.Random(1)
    nested = [household(r) | {"policy_id": f"P{i}"} for i in range(40)]
    flat = Book.from_tables(calcas.PLAN, {
        "policy": pd.DataFrame([{k: v for k, v in p.items() if not isinstance(v, list)} for p in nested]),
        "vehicle": pd.DataFrame([v | {"policy_id": p["policy_id"]} for p in nested for v in p["vehicles"]]),
        "driver": pd.DataFrame([d | {"policy_id": p["policy_id"]} for p in nested for d in p["drivers"]]).sample(frac=1, random_state=0).sort_values(
            "policy_id", kind="stable"),
    }, keys={"policy": "policy_id"})
    a, b = rate_book(calcas.PLAN, flat), rate_book(calcas.PLAN, nested)
    assert a.ok.tolist() == b.ok.tolist()
    np.testing.assert_array_equal(a.premium, b.premium)
    with pytest.raises(ValueError, match="not in the book"):
        Book.from_tables(calcas.PLAN, {"policy": {"policy_id": [1]}, "vehicle": {"policy_id": [2]}}, {"policy": "policy_id"})
    with pytest.raises(ValueError, match="not unique"):
        Book.from_tables(calcas.PLAN, {"policy": {"policy_id": [1, 1]}}, {"policy": "policy_id"})


def test_a_broken_plan_is_raised_not_listed():
    with pytest.raises(ValueError, match="no table called"):
        rate_book(Plan("x", (), (Calculation("p", (start("gone"),)),), "p"), [{}])
