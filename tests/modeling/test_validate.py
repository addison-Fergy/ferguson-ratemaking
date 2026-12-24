import json

import pytest

pytest.importorskip("numpy")
pytest.importorskip("glum")

import numpy as np

from ferguson_ratemaking.modeling.fit import ModelSpec, fit
from ferguson_ratemaking.modeling.terms import Curve, Factor, ModelDataError
from ferguson_ratemaking.modeling.validate import (
    actual_vs_expected, double_lift, gini, holdout, lift, review_statistics, stability, validate,
)

SPEC = ModelSpec.frequency([Factor("region"), Factor("age", breaks=(25,)), Curve("score")], "claims", "car_years")


def test_holdout_keeps_a_policy_together_and_never_changes(book):
    test = holdout(book, key="policy_id")
    assert test.mean() == pytest.approx(0.3, abs=0.02)
    assert (book.assign(t=test).groupby("policy_id").t.nunique() == 1).all()
    shuffled = book.sample(frac=1, random_state=2)
    assert (holdout(shuffled, key="policy_id") == test[shuffled.index]).all()
    assert set(book.year[holdout(book, by="year", after=2023)]) == {2024}


def test_by_hand():
    loss, exposure = np.array([0.0, 1.0, 3.0]), np.ones(3)
    assert gini(loss, np.array([1.0, 2.0, 3.0]), exposure) == pytest.approx(1 - (0.25 + 1.25) / 3)
    assert gini(loss, np.array([3.0, 2.0, 1.0]), exposure) == pytest.approx(-(1 - (0.25 + 1.25) / 3))
    assert gini(loss, np.ones(3), exposure) == pytest.approx(0)
    a, b = lift(np.array([1.0, 2, 3, 4]), np.array([4.0, 3, 2, 1]), np.ones(4), 2)
    assert (a.actual, a.predicted, b.actual, b.predicted) == (3.5, 1.5, 1.5, 3.5)
    # model exactly right, current flat: the double lift must see it
    d = double_lift(np.array([1.0, 3.0]), np.array([10.0, 30.0]), np.array([5.0, 5.0]), np.ones(2), 2)
    assert (d.model_error, d.current_error, d.model_wins) == (0, 0.5, True)
    young, old = actual_vs_expected(["a", "b"], np.array([2.0, 4.0]), np.array([4.0, 4.0]), np.array([1.0, 2.0]))
    assert (young.ratio, old.ratio, old.actual) == (0.5, 1.0, 2.0)


def test_model_beats_current_rates_out_of_sample(book):
    v = validate(SPEC, book, holdout(book, key="policy_id"), current="current", also_check=["deductible"])
    assert v.double_lift.model_wins and v.gini_model > v.gini_current > 0
    assert v.actual_over_expected == pytest.approx(1, abs=0.06)
    assert v.lift[-1].actual > 1.8 * v.lift[0].actual
    assert abs(v.gini_train - v.gini_model) < 0.05
    # the deductible was left out of the model, and the check shows it
    small, large = v.by_level["deductible"]
    assert small.ratio > 1.05 and large.ratio < 0.95
    # the training fit never saw the test rows
    assert v.trained.rows == v.train_rows


def test_stability_spots_a_factor_that_moves(book):
    steady = stability(fit(SPEC, book), book, "region", "year")
    assert all(r.p_value > 0.001 for r in steady if r.p_value is not None)
    rng = np.random.default_rng(3)
    extra = rng.poisson(0.35 * book.car_years) * ((book.region == "B") & (book.year == 2024))
    moved = book.assign(claims=book.claims + extra)
    row = next(r for r in stability(fit(SPEC, moved), moved, "region", "year") if r.level == "B")
    assert row.p_value < 1e-6 and row.by_period[2024] > 1.6 * row.by_period[2023]


def test_review_statistics_are_complete_and_serialisable(book):
    v = validate(SPEC, book, holdout(book, key="policy_id"), current="current")
    out = review_statistics(fit(SPEC, book), v)
    json.dumps(out, default=str, allow_nan=False)
    assert {"form", "coefficients", "factors", "term_tests", "fit", "warnings", "not_significant", "validation"} == set(out)
    assert out["validation"]["gini"]["model"] == v.gini_model
    assert "score" in {t["term"] for t in out["term_tests"]}


def test_silly_splits(book):
    with pytest.raises(ModelDataError, match="nothing to"):
        validate(SPEC, book, np.zeros(len(book), bool))
