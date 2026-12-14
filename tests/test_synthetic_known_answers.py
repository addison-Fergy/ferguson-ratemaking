"""Synthetic books built from relativities we chose: does the engine get them back?

Covers the messy cases real data has: correlated rating variables (where
one-ways go wrong), a thin class, a level with no claims, bad records, and
a mis-keyed factor in a rating manual. Needs numpy and statsmodels.
"""

import pytest

np = pytest.importorskip("numpy")
sm = pytest.importorskip("statsmodels.api")

from ferguson_ratemaking.classification import minimum_bias, one_way_pure_premium  # noqa: E402
from ferguson_ratemaking.credibility import square_root_credibility  # noqa: E402
from ferguson_ratemaking.glm import credibility_blend, relativity_interval  # noqa: E402
from ferguson_ratemaking.rating_plan import Attribute, Base, Constant, Lookup, Multiply, RatingPlan, rate_book, tie_out  # noqa: E402

# True pure premium relativities (frequency x severity); base level first.
FREQ = {"terr": [1.0, 1.3, 1.7, 0.8], "age": [1.0, 2.2, 1.4, 0.9], "sym": [1.0, 1.2, 1.5]}
SEV = {"terr": [1.0, 1.1, 1.25, 0.95], "age": [1.0, 1.15, 1.05, 1.0], "sym": [1.0, 1.3, 1.6]}
BASE_FREQ, BASE_SEV = 0.07, 4000.0


def book(n, seed, thin_level=False):
    rng = np.random.default_rng(seed)
    terr = rng.choice(4, n, p=[0.4, 0.3, 0.2, 0.1])
    # Young drivers (age 1) live mostly in the city (terr 2): the correlation one-ways cannot see.
    p_age = np.where(terr[:, None] == 2, [0.3, 0.4, 0.2, 0.1], [0.45, 0.08, 0.27, 0.2])
    age = (rng.random(n)[:, None] > np.cumsum(p_age, axis=1)).sum(axis=1)
    sym = rng.choice(3, n, p=[0.5, 0.35, 0.15])
    if thin_level:  # symbol 2 becomes a thin class: about 40 car-years
        sym = np.where((sym == 2) & (rng.random(n) > 0.02), 1, sym)
    expo = rng.uniform(0.25, 1.0, n)
    f = BASE_FREQ * np.array(FREQ["terr"])[terr] * np.array(FREQ["age"])[age] * np.array(FREQ["sym"])[sym]
    s = BASE_SEV * np.array(SEV["terr"])[terr] * np.array(SEV["age"])[age] * np.array(SEV["sym"])[sym]
    claims = rng.poisson(f * expo)
    losses = np.array([rng.gamma(2.0, m / 2.0, c).sum() if c else 0.0 for m, c in zip(s, claims)])
    return terr, age, sym, expo, claims, losses


def cells(terr, age, sym, expo, values):
    out = {}
    for key, e, v in zip(zip(terr.tolist(), age.tolist(), sym.tolist()), expo, values):
        x, y = out.get(key, (0.0, 0.0))
        out[key] = (x + e, y + v)
    return [(k, x, y / x) for k, (x, y) in sorted(out.items())]


def true_pp(var):
    return [a * b for a, b in zip(FREQ[var], SEV[var])]


@pytest.fixture(scope="module")
def big_book():
    return book(400_000, 1)


def test_minimum_bias_recovers_true_relativities_and_one_way_does_not(big_book):
    terr, age, sym, expo, claims, losses = big_book
    mb = minimum_bias(cells(terr, age, sym, expo, losses), [4, 4, 3], [0, 0, 0], tolerance=1e-12)
    for v, est in zip(("terr", "age", "sym"), mb.relativities):
        assert est == pytest.approx(true_pp(v), rel=0.06)
    ow = one_way_pure_premium([str(i) for i in range(4)], [expo[terr == i].sum() for i in range(4)],
                              [losses[terr == i].sum() for i in range(4)], "0")
    # The one-way credits the city with the young drivers' losses: it overstates territory 2 by > 20%.
    assert ow.at_base[2] / true_pp("terr")[2] > 1.2
    assert abs(mb.relativities[0][2] / true_pp("terr")[2] - 1) < 0.06


def test_glm_intervals_cover_the_truth(big_book):
    terr, age, sym, expo, claims, _ = big_book
    X = np.column_stack([np.ones(len(terr))] + [(terr == i) * 1.0 for i in (1, 2, 3)]
                        + [(age == i) * 1.0 for i in (1, 2, 3)] + [(sym == i) * 1.0 for i in (1, 2)])
    fit = sm.GLM(claims, X, family=sm.families.Poisson(), offset=np.log(expo)).fit()
    truth = FREQ["terr"][1:] + FREQ["age"][1:] + FREQ["sym"][1:]
    covered = [relativity_interval(b, se, z=3.0)[0] <= t <= relativity_interval(b, se, z=3.0)[1]
               for b, se, t in zip(fit.params[1:], fit.bse[1:], truth)]
    assert all(covered)


def test_thin_class_credibility_beats_raw_indication():
    # 200 replications of a book whose symbol-2 class has ~40 car-years (~6 claims).
    # Blending the raw minimum bias relativity with the current manual relativity
    # (10% off the truth) by square-root credibility should cut the squared error.
    truth, current = true_pp("sym")[2], true_pp("sym")[2] * 1.10
    raw_err, blend_err = [], []
    for seed in range(200):
        terr, age, sym, expo, claims, losses = book(20_000, 100 + seed, thin_level=True)
        if claims[sym == 2].sum() == 0:
            continue  # the no-claims case is tested separately
        mb = minimum_bias(cells(terr, age, sym, expo, losses), [4, 4, 3], [0, 0, 0], tolerance=1e-10)
        raw = mb.relativities[2][2]
        z = square_root_credibility(float(claims[sym == 2].sum()), 1082)
        blended = credibility_blend([raw], [current], z)[0]
        raw_err.append((raw - truth) ** 2)
        blend_err.append((blended - truth) ** 2)
    assert len(raw_err) > 150
    assert np.mean(blend_err) < 0.25 * np.mean(raw_err)


def test_level_with_no_claims_is_flagged():
    data = [((0, 0), 100.0, 0.05), ((1, 0), 50.0, 0.08), ((0, 1), 80.0, 0.0), ((1, 1), 20.0, 0.0)]
    mb = minimum_bias(data, [2, 2], [0, 0])
    assert mb.relativities[1][1] == 0
    assert mb.warnings == ("variable 1 level 1: no losses, relativity 0",)


@pytest.mark.parametrize("bad, message", [
    ([((0,), -1.0, 0.1), ((1,), 5.0, 0.1)], "negative"),
    ([((0,), 1.0, float("nan")), ((1,), 5.0, 0.1)], "not a number"),
    ([((0,), 1.0, 0.1), ((2,), 5.0, 0.1)], "out of range"),
    ([((0,), 1.0, 0.1)], "no exposure"),
])
def test_bad_records_are_refused(bad, message):
    with pytest.raises(ValueError, match=message):
        minimum_bias(bad, [2], [0])


def test_tie_out_catches_a_mis_keyed_manual_factor(big_book):
    terr, age, sym, expo, *_ = big_book
    policies = [{"terr": t, "age": a, "sym": s, "expo": e} for t, a, s, e in
                zip(terr[:50_000].tolist(), age[:50_000].tolist(), sym[:50_000].tolist(), expo[:50_000].tolist())]

    def plan(age_table):
        return RatingPlan("synthetic", (
            Base(Constant("base", round(BASE_FREQ * BASE_SEV, 2))),
            Multiply(Lookup("terr", ("terr",), dict(enumerate(true_pp("terr"))))),
            Multiply(Lookup("age", ("age",), age_table)),
            Multiply(Lookup("sym", ("sym",), dict(enumerate(true_pp("sym"))))),
            Multiply(Attribute("exposure", "expo")),
        ), step_decimals=None, final_decimals=2)

    good = dict(enumerate(round(x, 3) for x in true_pp("age")))
    typo = {**good, 3: 9.0}  # 0.900 keyed as 9.000
    actual = rate_book(plan(good), policies)
    assert tie_out(rate_book(plan(good), policies), actual).passed
    t = tie_out(rate_book(plan(typo), policies), actual)
    assert not t.passed
    assert all(policies[i]["age"] == 3 for i, _ in t.worst)
    assert 1 - t.share_within == pytest.approx(np.mean(age[:50_000] == 3), abs=0.005)
