"""Property-based tests (Hypothesis) for the rating factor modules.

Each test states an identity that must hold for any inputs, not a textbook
number: the off-balance identities, base rate round trips, GLM rebasing
invariance, caps never exceeded, rater monotonicity, the minimum bias
balance principle, and shape properties of LAS / LER.
"""
import math

import pytest

hyp = pytest.importorskip("hypothesis")
from hypothesis import assume, given, settings, strategies as st  # noqa: E402

from ferguson_ratemaking.base_rate import (  # noqa: E402
    premium_weighted_differential_change, rerate_offbalance, solve_base_rate,
)
from ferguson_ratemaking.capping import (  # noqa: E402
    cap_level_change, capped_changes_exact, dislocation, level_changes, transition_schedule,
)
from ferguson_ratemaking.classification import minimum_bias  # noqa: E402
from ferguson_ratemaking.glm import base_loss_cost, predict, relativities_from_coefficients  # noqa: E402
from ferguson_ratemaking.limits import limited_average_severity, loss_elimination_ratio  # noqa: E402
from ferguson_ratemaking.rating_plan import (  # noqa: E402
    Add, Base, Constant, Lookup, Minimum, Multiply, OneMinus, RatingPlan, rate_book,
)

SETTINGS = settings(max_examples=int(__import__("os").environ.get("HYPOTHESIS_EXAMPLES", 150)), deadline=None)
factor = st.floats(0.3, 3.0, allow_nan=False)
LEVELS_A, LEVELS_B = ("a1", "a2", "a3"), ("b1", "b2")


def _plan(base, fa, fb, fee=0.0, minimum=None, disc=0.0, decimals=None):
    steps = [Base(Constant("base rate", base)),
             Multiply(Lookup("A", ("a",), dict(zip(LEVELS_A, fa)))),
             Multiply(Lookup("B", ("b",), dict(zip(LEVELS_B, fb)))),
             OneMinus((Lookup("D", ("d",), {True: disc, False: 0.0}),))]
    if fee:
        steps.append(Add(Constant("fee", fee)))
    if minimum:
        steps.append(Minimum(Constant("minimum", minimum)))
    return RatingPlan("h", tuple(steps), step_decimals=decimals, final_decimals=decimals)


book_st = st.lists(
    st.fixed_dictionaries({"a": st.sampled_from(LEVELS_A), "b": st.sampled_from(LEVELS_B), "d": st.booleans()}),
    min_size=5, max_size=60)
three = st.lists(factor, min_size=3, max_size=3)
two = st.lists(factor, min_size=2, max_size=2)


@SETTINGS
@given(book=book_st, cur_a=three, prop_a=three, fb=two, base=st.floats(50, 2_000), chg=st.floats(-0.3, 0.3))
def test_offbalance_identity_multiplicative(book, cur_a, prop_a, fb, base, chg):
    """Purely multiplicative, no rounding: exact base factor = (1 + change) x current / proposed,
    and for one changing variable it equals the premium-weighted average-factor off-balance."""
    cur, prop = _plan(base, cur_a, fb, disc=0.1), _plan(base, prop_a, fb, disc=0.1)
    res = rerate_offbalance(cur, prop, book, chg)
    assert res.base_factor == pytest.approx((1 + chg) * res.current_total / res.proposed_total_before_offset, rel=1e-9)
    assert res.proposed_total == pytest.approx(res.target_total, rel=1e-9)
    prem_by_level = [sum(cur.premium(p) for p in book if p["a"] == lv) for lv in LEVELS_A]
    used = [i for i, w in enumerate(prem_by_level) if w > 0]
    avg = premium_weighted_differential_change([cur_a[i] for i in used], [prop_a[i] for i in used],
                                               [prem_by_level[i] for i in used])
    assert 1 / avg == pytest.approx(res.offbalance, rel=1e-9)


@SETTINGS
@given(book=book_st, fa=three, fb=two, base=st.floats(50, 2_000), k=st.floats(0.5, 2.0),
       fee=st.floats(0, 100), minimum=st.one_of(st.none(), st.floats(50, 500)))
def test_base_rate_solve_round_trip(book, fa, fb, base, k, fee, minimum):
    """Rate the book at base x k, then solve from base: the solve recovers the total."""
    plan = _plan(base, fa, fb, fee=fee, minimum=minimum, decimals=2)
    target = sum(rate_book(plan.scale_base(k), book))
    k_hat, solved, _ = solve_base_rate(plan, book, target)
    # Rounding and minimums make the total a step function of k: within a cent per policy.
    assert abs(sum(rate_book(solved, book)) - target) <= 0.01 * len(book) + 1e-6
    # Without rounding or minimums the total is linear in k, so k itself is recovered.
    exact = _plan(base, fa, fb, fee=fee)
    k_exact, _, _ = solve_base_rate(exact, book, sum(rate_book(exact.scale_base(k), book)), tolerance=1e-9)
    assert k_exact == pytest.approx(k, rel=1e-9)


@SETTINGS
@given(book=book_st, fa=three, fb=two, base=st.floats(50, 2_000), i=st.integers(0, 2),
       bump=st.floats(0.01, 1.0), fee=st.floats(0, 100), minimum=st.one_of(st.none(), st.floats(50, 500)))
def test_rater_monotonic_in_each_factor(book, fa, fb, base, i, bump, fee, minimum):
    lo = _plan(base, fa, fb, fee=fee, minimum=minimum, decimals=2)
    hi_a = list(fa)
    hi_a[i] += bump
    hi = _plan(base, hi_a, fb, fee=fee, minimum=minimum, decimals=2)
    for p in book:
        assert hi.premium(p) >= lo.premium(p)


@SETTINGS
@given(coefs=st.lists(st.floats(-2, 2), min_size=3, max_size=3), coefs2=st.lists(st.floats(-2, 2), min_size=2,
       max_size=2), intercept=st.floats(-5, 5), base1=st.sampled_from(["r", "x", "y", "z"]),
       base2=st.sampled_from(["r", "u", "v"]))
def test_glm_rebasing_invariance(coefs, coefs2, intercept, base1, base2):
    c1 = dict(zip("xyz", coefs))
    c2 = dict(zip("uv", coefs2))
    t1 = relativities_from_coefficients("v1", c1, "r", base_level=base1)
    t2 = relativities_from_coefficients("v2", c2, "r", base_level=base2)
    b = base_loss_cost(intercept, [t1, t2])
    assert t1.as_dict()[base1] == 1.0 and t2.as_dict()[base2] == 1.0
    for l1 in "rxyz":
        for l2 in "ruv":
            expect = predict(intercept, {"v1": c1, "v2": c2}, {"v1": l1, "v2": l2})
            assert b * t1.as_dict()[l1] * t2.as_dict()[l2] == pytest.approx(expect, rel=1e-12)


prem_st = st.lists(st.floats(1_000, 1_000_000), min_size=2, max_size=8)


@SETTINGS
@given(data=st.data(), cap=st.floats(0.05, 0.5), target=st.floats(-0.2, 0.3))
def test_exact_caps_never_exceeded_and_target_hit(data, cap, target):
    prem = data.draw(prem_st)
    chg = data.draw(st.lists(st.floats(-0.5, 1.0), min_size=len(prem), max_size=len(prem)))
    assume(target < cap - 1e-6)
    out, _ = capped_changes_exact(prem, chg, target, cap=cap)
    assert max(out) <= cap + 1e-12
    assert sum(p * (1 + c) for p, c in zip(prem, out)) == pytest.approx(sum(prem) * (1 + target), rel=1e-9)


@SETTINGS
@given(data=st.data(), cap=st.floats(0.05, 0.4), overall=st.floats(-0.1, 0.2))
def test_wm_capping_keeps_total_and_respects_cap(data, cap, overall):
    n = data.draw(st.integers(2, 5))
    prem = data.draw(st.lists(st.floats(10_000, 1_000_000), min_size=n, max_size=n))
    cur = data.draw(st.lists(st.floats(0.5, 2.0), min_size=n, max_size=n))
    sel = data.draw(st.lists(st.floats(0.5, 2.0), min_size=n, max_size=n))
    base = data.draw(st.integers(0, n - 1))
    cur[base] = sel[base] = 1.0
    lc = level_changes(prem, cur, sel, overall)
    over = [i for i, t in enumerate(lc.total_change) if t > cap]
    assume(not (base in over and len(over) > 1))
    assume(len(over) < n)
    assume(overall < cap - 1e-6)
    c = cap_level_change(prem, cur, sel, overall, cap, base)
    final = [p * (1 + ch) for p, ch in zip(prem, c.final_change)]
    assert sum(final) == pytest.approx(sum(prem) * (1 + overall), rel=1e-9)  # overall change always kept
    for i in over:
        assert c.final_change[i] == pytest.approx(cap, abs=1e-9)  # every capped level lands on the cap
    # The one-pass method can push uncapped levels over the cap; it must say so, and the
    # exact solver must then succeed.
    assert set(c.over_cap_after) == {i for i, ch in enumerate(c.final_change) if ch > cap + 1e-9}
    if c.over_cap_after:
        exact, _ = capped_changes_exact(prem, lc.total_change, overall, cap=cap)
        assert max(exact) <= cap + 1e-12


@SETTINGS
@given(cells=st.lists(st.tuples(st.floats(1, 1_000), st.floats(10, 1_000)), min_size=6, max_size=6))
def test_minimum_bias_balance_principle(cells):
    lv = [(i, j) for i in range(3) for j in range(2)]
    data = [(l, x, y) for l, (x, y) in zip(lv, cells)]
    mb = minimum_bias(data, [3, 2], [0, 0], max_iter=5_000, tolerance=1e-13)
    fit = {l: mb.base_value * mb.relativities[0][l[0]] * mb.relativities[1][l[1]] for l in lv}
    for v, n in ((0, 3), (1, 2)):
        for k in range(n):
            obs = sum(x * y for l, x, y in data if l[v] == k)
            assert sum(x * fit[l] for l, x, _ in data if l[v] == k) == pytest.approx(obs, rel=1e-6)


@SETTINGS
@given(total=st.floats(-0.6, 1.5), up=st.floats(0.02, 0.5), down=st.floats(0.02, 0.5))
def test_transition_schedule_compounds_and_respects_limits(total, up, down):
    steps = transition_schedule(total, max_increase=up, max_decrease=down)
    assert math.prod(1 + s for s in steps) == pytest.approx(1 + total, rel=1e-9)
    assert all(-down - 1e-12 <= s <= up + 1e-12 for s in steps)


@SETTINGS
@given(pairs=st.lists(st.tuples(st.floats(100, 5_000), st.floats(-0.6, 1.0)), min_size=1, max_size=200))
def test_dislocation_partitions_book(pairs):
    cur = [c for c, _ in pairs]
    prop = [c * (1 + g) for c, g in pairs]
    d = dislocation(cur, prop)
    assert sum(b.policies for b in d.bands) == len(pairs)
    assert sum(b.current_premium for b in d.bands) == pytest.approx(sum(cur))


@SETTINGS
@given(sizes=st.lists(st.floats(1, 1_000_000), min_size=1, max_size=100))
def test_las_and_ler_shapes(sizes):
    # One claim per bucket, with bucket edges at the limits we evaluate.
    limits = [1_000, 10_000, 100_000, 1_000_000]
    edges = [0, *limits]
    buckets = []
    for x in sizes:
        k = next(i for i in range(len(limits)) if x <= limits[i])
        buckets.append((1, x, edges[k], edges[k + 1]))
    las = [limited_average_severity(buckets, h) for h in limits]
    assert all(a <= b + 1e-9 for a, b in zip(las, las[1:]))  # increasing in the limit
    assert las[-1] == pytest.approx(sum(sizes) / len(sizes))
    lers = [loss_elimination_ratio(buckets, d) for d in limits]
    assert all(a <= b + 1e-12 for a, b in zip(lers, lers[1:]))
    assert all(-1e-12 <= x <= 1 + 1e-12 for x in lers)
