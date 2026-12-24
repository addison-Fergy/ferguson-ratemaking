"""Fitted or imported, a model takes the same road: factors, plan, base rates, premium."""
from dataclasses import replace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("glum")

import numpy as np

from ferguson_ratemaking.modeling.fit import ModelSpec, fit
from ferguson_ratemaking.modeling.importer import import_model
from ferguson_ratemaking.modeling.model import factor_table
from ferguson_ratemaking.modeling.terms import Curve, Factor, Interaction
from ferguson_ratemaking.plan import Look, Plan, dumps, loads, start, times
from ferguson_ratemaking.plan.balance import rebalance
from ferguson_ratemaking.plan.book import Book, rate_book
from ferguson_ratemaking.plan.model import Calculation
from ferguson_ratemaking.plan.tables import Table, TableError

REGION, AGE = Factor("region", base="A"), Factor("age", breaks=(25,), base=None)


def plan_from(model, base=100.0):
    tables = [factor_table(model, "region", decimals=None), factor_table(model, "age", decimals=None),
              factor_table(model, "score", values=[300, 500, 700, 850], decimals=None)]
    base_rate = Table.of("base rate", "program", {"standard": base}, decimals=2)
    steps = (start("base rate"), *(times(Look(t.name)) for t in tables))
    return Plan("model plan", (base_rate, *tables), (Calculation("premium", steps),), "premium", base_tables=("base rate",))


def policies(plan, d):
    cols = d[["policy_id", "region", "age", "score"]].assign(policy_id=range(len(d)), program="standard")
    return Book.from_tables(plan, {"policy": cols}, {"policy": "policy_id"})


def test_plan_premiums_follow_the_model(book):
    m = fit(ModelSpec.frequency([REGION, AGE, Curve("score")], "claims", "car_years"), book).model
    table = [["term", "level", "estimate"]] + [[r["term"], r["level"], r["coefficient"]] for r in m.coefficient_table()]
    # a curve's plain-table form is the slope from zero, so move the intercept there
    slope = m.coefficients[2][0]
    table[1][2] -= slope * m.term("score").base
    table[-1] = ["score", "", slope]
    imported = import_model(table, family="poisson", data=book)
    small = book.head(400)
    knots = small.assign(score=np.array([300, 500, 700, 850])[np.arange(400) % 4])  # on the table's own points
    for model in (m, imported):
        plan = loads(dumps(plan_from(model)))
        assert not plan.problems()
        got = rate_book(plan, policies(plan, knots))
        assert got.ok.all()
        want = model.predict(knots)
        np.testing.assert_allclose(got.premium / got.premium[0], want / want[0], rtol=1e-9)


def test_base_rate_follows_so_the_book_hits_the_filed_change(book):
    small = book.head(3000)
    m = fit(ModelSpec.frequency([REGION, AGE, Curve("score")], "claims", "car_years"), book).model
    now = plan_from(replace(m, coefficients=tuple(tuple(c * 0.5 for c in cs) for cs in m.coefficients)))
    new = plan_from(m)
    b = policies(new, small)
    out = rebalance(now, new, b, 0.05, decimals=None)
    assert out.overall_change == pytest.approx(0.05, abs=1e-3)
    assert rate_book(out.solve.plan, b).premium.sum() == pytest.approx(rate_book(now, b).premium.sum() * 1.05, rel=1e-3)


def test_interaction_table_holds_both_main_effects(book):
    m = fit(ModelSpec.frequency([REGION, AGE, Interaction(REGION, AGE)], "claims", "car_years"), book).model
    t = factor_table(m, "region x age", decimals=None)
    one = m.predict({"region": ["B"], "age": [20]})[0] / m.base_value()
    assert t.value("B", 20) == pytest.approx(one)


def test_one_table_across_coverages(book):
    m = fit(ModelSpec.frequency([REGION], "claims", "car_years"), book).model
    n = fit(ModelSpec.frequency([AGE], "claims", "car_years"), book).model
    t = factor_table({"BI": m, "PD": n}, "region")
    assert t.value("PD", "B") == 1.0 and t.value("BI", "B") == round(t.value("BI", "B"), 3) != 1.0
    with pytest.raises(TableError):
        t.value("PD", "Mars")
