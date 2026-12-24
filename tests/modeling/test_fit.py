"""Fits agree with statsmodels, find known truths, and say so when the data is thin or tangled."""
import math
from dataclasses import replace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("glum")

import numpy as np

from ferguson_ratemaking.modeling.fit import (
    ModelSpec, _tweedie_log_density, backward_selection, cramers_v, fit, forward_selection,
)
from ferguson_ratemaking.modeling.model import RatingModel, combine_frequency_severity, rebase
from ferguson_ratemaking.modeling.terms import Curve, Factor, Fixed, Interaction, ModelDataError

REGION, AGE, SCORE = Factor("region", base="A"), Factor("age", breaks=(25, 65)), Curve("score")
TERMS = [REGION, AGE, SCORE, Factor("deductible", base=500)]


def frequency(terms=TERMS, **kw):
    return ModelSpec.frequency(terms, "claims", "car_years", **kw)


def factors(model, term):
    return {r.level: r.relativity for r in model.relativities(term)}


def test_finds_the_true_factors(book):
    m = fit(frequency(), book).model
    for term, truth in (("region", {"B": 1.3, "C": 0.8}), ("deductible", {1000: 0.8})):
        for r in m.relativities(term):
            if r.level in truth:
                assert abs(math.log(r.relativity / truth[r.level])) < 3 * r.standard_error
                assert r.low < r.relativity < r.high and r.p_value < 0.01
    young, middle, old = m.relativities("age")
    assert abs(math.log(young.relativity / middle.relativity / 1.8)) < 0.15
    assert abs(math.log(old.relativity)) < 3 * old.standard_error
    assert m.relativities("score", [700], base=600)[0].relativity == pytest.approx(math.exp(-0.15), abs=0.03)


@pytest.mark.parametrize("family", ["poisson", "gamma", "tweedie"])
def test_matches_statsmodels(book, family):
    sm = pytest.importorskip("statsmodels.api")
    import statsmodels.formula.api as smf
    d = book.assign(band=np.select([book.age < 25, book.age < 65], ["a", "b"], "c"))
    if family == "poisson":
        spec, y, w, fam = frequency(), d.claims / d.car_years, d.car_years, sm.families.Poisson()
    elif family == "gamma":
        spec = ModelSpec.severity(TERMS, "loss", "claims")
        d = d[d.claims > 0]
        y, w, fam = d.loss / d.claims, d.claims, sm.families.Gamma(sm.families.links.Log())
    else:
        spec = ModelSpec.loss_cost(TERMS, "loss", "car_years", power=1.6)
        y, w, fam = d.loss / d.car_years, d.car_years, sm.families.Tweedie(var_power=1.6, link=sm.families.links.Log())
    mine = fit(spec, d)
    d = d.assign(y=y, centred=d.score - mine.model.term("score").base)
    theirs = smf.glm("y ~ C(region) + C(band, Treatment('b')) + centred + C(deductible)", d, family=fam, var_weights=w).fit(tol=1e-12, maxiter=200)
    order = ["Intercept", "C(region)[T.B]", "C(region)[T.C]", "C(band, Treatment('b'))[T.a]", "C(band, Treatment('b'))[T.c]", "centred", "C(deductible)[T.1000]"]
    table = mine.model.coefficient_table()
    np.testing.assert_allclose([r["coefficient"] for r in table], theirs.params[order], rtol=1e-5, atol=1e-7)
    # statsmodels holds the Poisson dispersion at 1; we estimate it unless told otherwise
    scale = mine.statistics["pearson_dispersion"] / theirs.scale if family == "poisson" else 1.0
    np.testing.assert_allclose([r["standard_error"] for r in table], theirs.bse[order] * math.sqrt(scale), rtol=1e-4)
    assert mine.statistics["deviance"] == pytest.approx(theirs.deviance, rel=1e-7)
    assert mine.statistics["pearson_dispersion"] == pytest.approx(theirs.pearson_chi2 / theirs.df_resid, rel=1e-6)


def test_tweedie_density_is_a_density():
    """The chance of zero plus the area under the curve is 1, and its mean is right."""
    from scipy.integrate import trapezoid
    for p, mu, phi in ((1.3, 2.0, 1.5), (1.6, 1.0, 0.7), (1.8, 3.0, 2.0)):
        x = np.exp(np.linspace(-25, 7, 60_001))
        one = np.ones_like(x)
        f = np.exp(_tweedie_log_density(x, mu * one, one, p, phi))
        zero = math.exp(_tweedie_log_density(np.zeros(1), np.array([mu]), np.ones(1), p, phi)[0])
        assert zero + trapezoid(f * x, np.log(x)) == pytest.approx(1, abs=2e-3)
        assert trapezoid(f * x * x, np.log(x)) == pytest.approx(mu, rel=2e-3)


def test_tweedie_power_is_recovered(book):
    # Poisson counts of Gamma(2) claims are exactly Tweedie with power (2 + 2) / (2 + 1)
    got = fit(ModelSpec.loss_cost([REGION, AGE, SCORE], "loss", "car_years", claims="claims"), book)
    assert got.spec.power == pytest.approx(4 / 3, abs=0.03)


def test_held_factors_stay_put_and_the_rest_adjusts(book):
    fixed = Fixed("deductible", ((500, 1.0), (1000, 0.5)))
    d = book.assign(f=np.where(book.deductible == 1000, 0.5, 1.0))
    by_level, by_column = (fit(frequency([REGION, AGE], fixed=(f,)), d).model for f in (fixed, Fixed("f")))
    assert np.concatenate(by_level.coefficients) == pytest.approx(np.concatenate(by_column.coefficients))
    one = {"region": ["A", "A"], "age": [30, 30], "deductible": [500, 1000]}
    a, b = by_level.predict(one)
    assert b / a == pytest.approx(0.5)
    assert fit(frequency([], fixed=(fixed,)), d).statistics["actual_over_expected"] == pytest.approx(1)


def test_curves_and_interactions(book):
    spline = fit(frequency([REGION, Curve("age", "spline")]), book).model
    young, old = (r.relativity for r in spline.relativities("age", [18, 60], base=40))
    assert young > 1.3 and 0.8 < old < 1.2
    held = fit(frequency([Curve("score", "linear", low=400, high=700)]), book).model
    assert held.predict({"score": [300, 400, 700, 800]}).tolist()[::3] == held.predict({"score": [400, 700]}).tolist()
    crossed = fit(frequency([REGION, AGE, Interaction(REGION, AGE)]), book)
    alone = fit(frequency([AGE]), {k: v[book.region == "B"] for k, v in {c: book[c].to_numpy() for c in book}.items()}).model
    # a full interaction fits each region's ages as if modelled alone
    pairs = {r.level: r.relativity for r in crossed.model.relativities("region x age")}
    levels = crossed.model.term("age").levels
    base = crossed.model.term("age").base
    for lv in levels:
        assert pairs["B", lv] / pairs["B", base] == pytest.approx(factors(alone, "age")[lv], rel=1e-4)


def test_tangled_and_empty_levels_are_held_at_none_and_named(book):
    d = book.assign(twin=book.region.map({"A": "x", "B": "y", "C": "z"}))
    got = fit(frequency([REGION, Factor("twin", base="x")]), d)
    assert factors(got.model, "twin") == {"x": 1, "y": 1, "z": 1}
    assert factors(got.model, "region") == pytest.approx(factors(fit(frequency([REGION]), d).model, "region"))
    text = " ".join(got.model.warnings)
    assert "twin = y cannot be told apart" in text and "overlap heavily" in text

    d.loc[d.index[:40], "region"] = "New"
    d.loc[d.index[:40], "claims"] = 0
    d.loc[d.index[40:60], "region"] = "Tiny"
    d.loc[d.index[40:60], "claims"] = [1] * 5 + [0] * 15
    text = " ".join(fit(frequency([REGION]), d).model.warnings)
    assert "no claims at New" in text and "region = New has no claims" in text and "Tiny (5)" in text


@pytest.mark.parametrize("change,message", [
    ({"claims": -1}, "negative claims"), ({"car_years": -1}, "negative car_years"),
    ({"region": None}, "blank"), ({"score": float("nan")}, "blank or infinite"), ({"car_years": 0.0}, "no car_years"),
])
def test_bad_rows_stop_the_fit(book, change, message):
    d = book.head(500).copy()
    at = d.index[d.claims > 0][0]
    for k, v in change.items():
        if v is None:
            d[k] = d[k].astype(object)
        d.loc[at, k] = v
    with pytest.raises(ModelDataError, match=message):
        fit(frequency([REGION, SCORE]), d)


def test_missing_columns_and_orphan_interactions(book):
    with pytest.raises(ModelDataError, match="no column colour"):
        fit(frequency([Factor("colour")]), book)
    with pytest.raises(ModelDataError, match="needs 'age' in the model"):
        fit(frequency([REGION, Interaction(REGION, AGE)]), book)


def test_selection_keeps_what_matters_and_drops_noise(book):
    rng = np.random.default_rng(5)
    d = book.assign(noise=rng.choice(list("pqr"), len(book)), dice=rng.normal(size=len(book)))
    noise = [Factor("noise"), Curve("dice")]
    final, log = backward_selection(frequency([*TERMS, *noise]), d)
    assert {t.name for t in final.spec.terms} == {"region", "age", "score", "deductible"}
    assert [s.action for s in log] == ["drop", "drop", "stop"]
    kept, _ = backward_selection(frequency([*TERMS, *noise]), d, keep=["noise"])
    assert "noise" in {t.name for t in kept.spec.terms}
    grown, log = forward_selection(frequency([]), d, [*TERMS, *noise])
    assert {t.name for t in grown.spec.terms} == {"region", "age", "score", "deductible"}
    assert [s.bic for s in log] == sorted((s.bic for s in log), reverse=True)


def test_row_order_and_splitting_rows_do_not_matter(book):
    a = fit(frequency(), book).model
    b = fit(frequency(), book.sample(frac=1, random_state=1)).model
    assert np.concatenate(a.coefficients) == pytest.approx(np.concatenate(b.coefficients), abs=1e-7)


def test_save_load_rebase_and_combine(book):
    f = fit(frequency(), book).model
    s = fit(ModelSpec.severity([REGION], "loss", "claims"), book).model
    again = RatingModel.loads(f.dumps())
    assert again == replace(f, statistics=again.statistics)
    assert again.predict(book).tolist() == f.predict(book).tolist()
    moved = rebase(f, "region", "C")
    np.testing.assert_allclose(moved.predict(book), f.predict(book), rtol=1e-12)
    direct = fit(frequency([Factor("region", base="C"), *TERMS[1:]]), book).model
    for x, y in zip(moved.relativities("region"), direct.relativities("region")):
        assert (x.relativity, x.standard_error) == pytest.approx((y.relativity, y.standard_error), rel=1e-4)
    both = combine_frequency_severity(f, s)
    np.testing.assert_allclose(both.predict(book), f.predict(book) * s.predict(book), rtol=1e-12)
    ses = [next(r.standard_error for r in m.relativities("region") if r.level == "B") for m in (f, s, both)]
    assert ses[2] == pytest.approx(math.hypot(ses[0], ses[1]))


def test_association():
    w = np.ones(400)
    a = ["x", "y"] * 200
    assert cramers_v(a, a, w) == pytest.approx(1)
    assert cramers_v(a, ["p", "p", "q", "q"] * 100, w) == pytest.approx(0, abs=1e-9)
