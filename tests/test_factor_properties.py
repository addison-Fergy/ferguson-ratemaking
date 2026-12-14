"""Invariants for the rating factor modules (no textbook numbers)."""
import math
import random

import pytest

from ferguson_ratemaking.base_rate import average_factor_offbalance, rerate_offbalance, solve_base_rate
from ferguson_ratemaking.capping import capped_changes_exact, dislocation, transition_schedule
from ferguson_ratemaking.glm import (
    base_loss_cost, combine, credibility_blend, predict, rebase_to_largest, relativities_from_coefficients,
    variate_relativities,
)
from ferguson_ratemaking.implementation import average_differential_change, offbalance_factor
from ferguson_ratemaking.limits import las_from_censored, limited_average_severity
from ferguson_ratemaking.rating_plan import Add, Base, Constant, Lookup, Minimum, Multiply, RatingPlan, rate_book


def test_glm_rebasing_leaves_predictions_unchanged():
    intercept = -2.3
    coefs = {"terr": {"B": 0.21, "C": -0.35}, "age": {"young": 0.62, "old": 0.10}}
    terr = relativities_from_coefficients("terr", coefs["terr"], "A", base_level="B")
    age = relativities_from_coefficients("age", coefs["age"], "mid", base_level="old")
    base = base_loss_cost(intercept, [terr, age])
    for t in "ABC":
        for a in ("young", "mid", "old"):
            assert base * terr.as_dict()[t] * age.as_dict()[a] == pytest.approx(
                predict(intercept, coefs, {"terr": t, "age": a}))
    assert terr.as_dict()["B"] == 1.0
    rebased = rebase_to_largest(terr, [10, 50, 20])
    assert rebased.base_level == "B" and rebased.as_dict()["B"] == 1.0
    assert base_loss_cost(intercept, [rebase_to_largest(terr, [100, 1, 1]), age]) * rebase_to_largest(
        terr, [100, 1, 1]).as_dict()["C"] == pytest.approx(base * terr.as_dict()["C"])


def test_variate_and_combine():
    rel = variate_relativities([20, 40, 60], [0.01, -0.0001], base_value=40)
    assert rel[1] == 1.0 and rel[0] == pytest.approx(math.exp(0.01 * -20 - 0.0001 * (400 - 1600)))
    logx = variate_relativities([1_000, 2_000], [0.5], base_value=1_000, transform=lambda x: [math.log(x)])
    assert logx[1] == pytest.approx(math.sqrt(2))
    f = relativities_from_coefficients("x", {"b": 0.1}, "a")
    s = relativities_from_coefficients("x", {"b": 0.2}, "a")
    assert combine(f, s).as_dict()["b"] == pytest.approx(math.exp(0.3))


def test_credibility_blend_keeps_average():
    w = [5, 3, 2]
    out = credibility_blend([1.0, 1.4, 0.7], [1.0, 1.2, 0.9], 0.5, weights=w)
    assert sum(o * x for o, x in zip(out, w)) / sum(w) == pytest.approx(1.0)


def _plan(base, terr, minimum=None, decimals=2):
    steps = [Base(Constant("base rate", base)), Multiply(Lookup("territory", ("t",), terr)), Add(Constant("fee", 25.0))]
    if minimum:
        steps.append(Minimum(Constant("minimum premium", minimum)))
    return RatingPlan("test", tuple(steps), step_decimals=decimals, final_decimals=decimals)


BOOK = [{"t": random.Random(i).choice("ABC")} for i in range(300)]


def test_exact_rerate_matches_closed_form_without_rounding_or_minimums():
    cur = _plan(400.0, {"A": 0.8, "B": 1.0, "C": 1.3}, decimals=None)
    prop = _plan(400.0, {"A": 0.9, "B": 1.0, "C": 1.2}, decimals=None)
    res = rerate_offbalance(cur, prop, BOOK, 0.05)
    var_prop = res.proposed_total_before_offset - 25 * len(BOOK)
    assert res.base_factor == pytest.approx((res.target_total - 25 * len(BOOK)) / var_prop, rel=1e-12)
    assert res.proposed_total == pytest.approx(res.target_total, abs=1e-6)


def test_exact_rerate_honors_minimum_premium_and_rounding():
    cur = _plan(400.0, {"A": 0.8, "B": 1.0, "C": 1.3}, minimum=400.0)
    prop = _plan(400.0, {"A": 0.7, "B": 1.0, "C": 1.3}, minimum=400.0)
    res = rerate_offbalance(cur, prop, BOOK, 0.0)
    assert abs(res.proposed_total - res.target_total) <= 0.01 * len(BOOK)
    # The average-factor fallback misses because it ignores the minimum premium.
    counts = [sum(1 for b in BOOK if b["t"] == t) for t in "ABC"]
    _, ob = average_factor_offbalance({"territory": ([0.8, 1.0, 1.3], [0.7, 1.0, 1.3], counts)})
    assert ob == pytest.approx(offbalance_factor(average_differential_change([0.8, 1, 1.3], [0.7, 1, 1.3], counts)))
    assert abs(ob - res.base_factor) > 0.001


def test_solve_base_rate_with_published_rounding():
    plan = _plan(400.0, {"A": 0.8, "B": 1.0, "C": 1.3})
    target = sum(rate_book(plan, BOOK)) * 1.07
    k, solved, _ = solve_base_rate(plan, BOOK, target, base_decimals=0)
    assert solved.steps[0].source.value == round(400 * k)
    assert abs(sum(rate_book(solved, BOOK)) / target - 1) < 0.002


def test_capped_changes_exact_with_floor():
    prem = [100.0, 200.0, 300.0, 400.0]
    changes, _ = capped_changes_exact(prem, [0.40, 0.10, -0.30, 0.05], 0.05, cap=0.15, floor=-0.10)
    assert max(changes) <= 0.15 + 1e-12 and min(changes) >= -0.10 - 1e-12
    assert sum(p * (1 + c) for p, c in zip(prem, changes)) == pytest.approx(sum(prem) * 1.05, abs=1e-6)


def test_transition_compounds_to_total():
    steps = transition_schedule(-0.40, max_increase=0.10, max_decrease=0.15)
    assert all(s >= -0.15 - 1e-12 for s in steps)
    assert math.prod(1 + s for s in steps) == pytest.approx(0.60)


def test_dislocation_bands_cover_every_policy():
    rng = random.Random(7)
    cur = [rng.uniform(300, 3_000) for _ in range(1_000)]
    prop = [c * (1 + rng.gauss(0.05, 0.08)) for c in cur]
    d = dislocation(cur, prop)
    assert sum(b.policies for b in d.bands) == 1_000
    assert sum(b.proposed_premium for b in d.bands) == pytest.approx(sum(prop))
    assert d.minimum_change <= d.average_change <= d.maximum_change
    assert d.share_increase + d.share_decrease <= 1.0


def test_censored_las_equals_uncensored_when_all_policies_have_the_top_limit():
    buckets = [(500, 20_000_000, 0, 100_000), (300, 45_000_000, 100_000, 250_000), (50, 16_000_000, 250_000, 500_000)]
    las, _ = las_from_censored({500_000: buckets}, [100_000, 250_000, 500_000])
    assert las == pytest.approx([limited_average_severity(buckets, h) for h in (100_000, 250_000, 500_000)])
