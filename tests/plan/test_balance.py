"""Base rates solved for every coverage together, on real rules and rounding."""
import random

import pytest

np = pytest.importorskip("numpy")

from golden import test_serff_ca_calcas_rating as calcas
from plan.test_book_rater import household

from ferguson_ratemaking import base_rate, rating_plan as v1
from ferguson_ratemaking.plan import (
    Agg, Attr, Calculation, Entity, Plan, Ref, Step, Table, at_least, from_v1, rate, start, times,
)
from ferguson_ratemaking.plan.balance import rebalance, solve_base_rates
from ferguson_ratemaking.plan.book import Book, rate_book


@pytest.fixture(scope="module")
def book():
    r = random.Random(11)
    return Book.from_policies(calcas.PLAN, [household(r) for _ in range(800)])


def test_six_coverages_hit_their_own_targets(book):
    plan = calcas.PLAN
    now = rate_book(plan, book).coverage_totals()
    change = {"BI": 0.08, "PD": -0.03, "MED": 0.0, "UM": 0.25, "CMP": 0.051, "COL": 0.12}
    out = rebalance(plan, plan, book, change, decimals=None)
    assert out.change == pytest.approx(change, abs=2e-5)
    assert out.offbalance["BI"] == 1.0 and out.current["BI"] == pytest.approx(now["BI"])
    # published to a dime, as this manual prints base rates: still close, and reported honestly
    dimes = rebalance(plan, plan, book, change, decimals=1)
    assert dimes.solve.largest_miss < 0.002
    assert dimes.solve.plan.table("base rate").value("BI", "teachers") == pytest.approx(1214.1 * 1.08, abs=1.0)
    again = rate_book(dimes.solve.plan, book).coverage_totals()
    assert {c: again[c] for c in change} == pytest.approx(dimes.solve.achieved)


def test_new_factors_are_offset_and_unpriceable_policies_leave_both_sides(book):
    r = random.Random(4)
    policies = [household(r) for _ in range(300)]
    policies[5]["zip"] = 11111
    b = Book.from_policies(calcas.PLAN, policies)
    band = calcas.PLAN.table("usage")
    proposed = calcas.PLAN.with_table(band.map_values(lambda c, x: round(x * 1.10, 3) if c[1] == "Business" else x))
    out = rebalance(calcas.PLAN, proposed, b, 0.0, decimals=None)
    assert out.offbalance["all"] < 1 and out.overall_change == pytest.approx(0.0, abs=1e-5)
    assert any(e.row == 5 for e in out.excluded) and not out.counted[5]
    assert out.current["all"] == pytest.approx(sum(rate(calcas.PLAN, p).premium for i, p in enumerate(policies) if out.counted[i]))


def test_agrees_with_the_version_1_solver():
    table = {i: 0.7 + 0.1 * i for i in range(8)}
    old = v1.RatingPlan("x", (v1.Base(v1.Lookup("base", ("c",), {0: 200.0, 1: 310.0})), v1.Multiply(v1.Lookup("f", ("x",), table)),
                              v1.Add(v1.Constant("fee", 25.0)), v1.Minimum(v1.Constant("min", 220.0))))
    policies = [{"c": i % 2, "x": i % 8} for i in range(400)]
    target = 1.07 * sum(v1.rate_book(old, policies))
    k, _, _ = base_rate.solve_base_rate(old, policies, target, tolerance=1.0)
    new = from_v1(old)
    out = solve_base_rates(new, Book.from_policies(new, policies), target, decimals=None)  # version 1 does not round
    # the premium is a staircase (whole dollars, 16 kinds of policy), so compare the premium reached
    assert out.achieved["all"] == pytest.approx(sum(v1.rate_book(old.scale_base(k), policies)), rel=2e-3)
    assert abs(out.achieved["all"] - target) <= abs(sum(v1.rate_book(old.scale_base(k), policies)) - target) + 1.0


def test_policy_minimum_shared_by_coverages():
    """The minimum sits above the coverages, so one overall factor has to work harder."""
    plan = Plan("m", (Table.of("base", "coverage", {"A": 100.0, "B": 40.0}, decimals=2),), (
        Calculation("cov", (start("base"), times(Attr("f"))), level="car", by_coverage=True),
        Calculation("p", (start(Agg("sum", "car", Agg("sum", "coverage", Ref("cov")))), at_least(200.0))),
    ), "p", "cov", entities=(Entity("car", "cars"),), coverages=("A", "B"), base_tables=("base",))
    policies = [{"cars": [{"f": 1.0}]}] * 50 + [{"cars": [{"f": 2.0}, {"f": 1.5}]}] * 50
    b = Book.from_policies(plan, policies)
    out = rebalance(plan, plan, b, 0.10)
    assert out.overall_change == pytest.approx(0.10, abs=1e-4)
    assert out.solve.factor["all"] > 1.10
    only_b = rebalance(plan, plan, b, {"B": 0.5})
    assert only_b.solve.plan.table("base").value("A") == 100.0 and only_b.solve.plan.table("base").value("B") == 60.0


def test_unreachable_and_bad_targets_say_so(book):
    plan = calcas.PLAN
    with pytest.raises(ValueError, match="unknown coverages"):
        solve_base_rates(plan, book, {"XX": 1.0})
    with pytest.raises(ValueError, match="positive"):
        solve_base_rates(plan, book, 0.0)
    capped = Plan("c", (Table.of("b", [], {(): 10.0}),), (Calculation("p", (start("b"), Step("cap", "at_most", Attr("cap")))),),
                  "p", base_tables=("b",))
    with pytest.raises(ValueError, match="no base rate reaches"):
        solve_base_rates(capped, Book.from_policies(capped, [{"cap": 50.0}]), 80.0)
