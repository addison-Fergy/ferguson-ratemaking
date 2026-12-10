"""Golden tests: W&M Basic Ratemaking 5th ed., chapters 9-10 (classification ratemaking).

Chapter 9 simple example (Tables 9.6-9.14): pure premium, loss ratio and
adjusted pure premium territorial relativities. Chapter 10: the minimum bias
worked example, and a cross-check that the converged multiplicative
balance-principle answer equals a Poisson GLM with log link (Mildenhall 1999),
using coefficients fitted independently with statsmodels and imported through
``glm.relativities_from_coefficients``.
"""
import pytest

from ferguson_ratemaking.classification import (
    adjusted_exposures, minimum_bias, normalize_to_average, one_way_loss_ratio, one_way_pure_premium,
)
from ferguson_ratemaking.glm import base_loss_cost, predict, relativities_from_coefficients
from ferguson_ratemaking.rounding import round_half_up as r

TERR = ["1", "2", "3"]
EXPOSURES = [294, 385, 309]
LOSSES = [15_234.96, 26_509.75, 23_255.29]  # sums of Table 9.8 by territory
PREMIUM = [21_314.57, 40_414.19, 38_271.24]
CURRENT_TERR = [0.60, 1.00, 1.30]
# Table 9.6 exposures, rows = AOI (Low, Medium, High), columns = territory.
AOI_BY_TERR = [[7, 130, 143], [108, 126, 126], [179, 129, 40]]
CURRENT_AOI = [0.80, 1.00, 1.35]


def test_table_9_9_pure_premium():
    res = one_way_pure_premium(TERR, EXPOSURES, LOSSES, "2", decimals=2, relativity_decimals=4)
    assert list(res.statistic) == [51.82, 68.86, 75.26] and res.total_statistic == 65.79
    assert [r(x, 4) for x in res.to_total] == [0.7877, 1.0467, 1.1439]
    assert [r(x, 4) for x in res.at_base] == [0.7526, 1.0000, 1.0929]


def test_table_9_11_loss_ratio():
    res = one_way_loss_ratio(TERR, PREMIUM, LOSSES, CURRENT_TERR, "2", decimals=3)
    assert list(res.statistic) == [0.715, 0.656, 0.608] and res.total_statistic == 0.650
    assert [r(x, 4) for x in res.to_total] == [1.1000, 1.0092, 0.9354]
    assert [r(x, 4) for x in res.indicated] == [0.6600, 1.0092, 1.2160]
    assert [r(x, 4) for x in res.at_base] == [0.6540, 1.0000, 1.2049]


def test_tables_9_13_9_14_adjusted_pure_premium():
    avg, adj = adjusted_exposures(AOI_BY_TERR, CURRENT_AOI, decimals=4)
    assert avg == [1.2083, 1.0497, 0.9528]
    assert [r(x, 2) for x in adj] == [355.24, 404.13, 294.42]
    res = one_way_pure_premium(TERR, adj, LOSSES, "2", decimals=2, relativity_decimals=4)
    assert list(res.statistic) == [42.89, 65.60, 78.99] and res.total_statistic == 61.68
    assert [r(x, 4) for x in res.to_total] == [0.6954, 1.0636, 1.2806]
    assert [r(x, 4) for x in res.at_base] == [0.6538, 1.0000, 1.2040]
    # "equivalent to the loss ratio approach (except for rounding)"
    lr = one_way_loss_ratio(TERR, PREMIUM, LOSSES, CURRENT_TERR, "2")
    assert res.at_base == pytest.approx(lr.at_base, abs=0.001)


def test_normalize_to_average():
    rel = normalize_to_average([0.7526, 1.0, 1.0929], EXPOSURES)
    assert sum(x * w for x, w in zip(rel, EXPOSURES)) / sum(EXPOSURES) == pytest.approx(1.0)


# Chapter 10: gender (male, female) x territory (urban, rural); base = female, rural.
CELLS = [((0, 0), 170, 650.0), ((0, 1), 90, 300.0), ((1, 0), 105, 250.0), ((1, 1), 110, 240.0)]


def test_ch10_minimum_bias_first_iteration():
    # Seed t from one-way pure premiums (497 / 267 = 1.86), solve g, then t, rounding to 2 places as printed.
    mb = minimum_bias(CELLS, [2, 2], [1, 1], base_value=100.0, decimals=2, passes=1)
    (g, t), = mb.history
    assert g == (3.39, 1.72) and t == (1.81, 1.08)
    assert mb.relativities == ((1.97, 1.00), (1.68, 1.00))
    assert r(mb.base_value, 2) == 185.76


def test_ch10_minimum_bias_converges_to_poisson_glm():
    mb = minimum_bias(CELLS, [2, 2], [1, 1], base_value=100.0)
    # statsmodels 0.15 GLM(Poisson, log link), response = pure premium, var_weights = exposure,
    # columns (intercept, male, urban); reference levels female, rural.
    intercept, b_male, b_urban = 5.21781594, 0.68971193, 0.51264312
    gender = relativities_from_coefficients("gender", {"male": b_male}, "female")
    terr = relativities_from_coefficients("territory", {"urban": b_urban}, "rural")
    assert mb.relativities[0][0] == pytest.approx(gender.as_dict()["male"], rel=1e-7)
    assert mb.relativities[1][0] == pytest.approx(terr.as_dict()["urban"], rel=1e-7)
    assert mb.base_value == pytest.approx(base_loss_cost(intercept, [gender, terr]), rel=1e-7)
    # Balance principle: fitted = observed in total for every level of every variable.
    coefs = {"gender": {"male": b_male}, "territory": {"urban": b_urban}}
    fitted = {c: predict(intercept, coefs, {"gender": "male" if c[0] == 0 else "female",
                                             "territory": "urban" if c[1] == 0 else "rural"}) for c, _, _ in CELLS}
    for v in (0, 1):
        for level in (0, 1):
            obs = sum(x * y for c, x, y in CELLS if c[v] == level)
            fit = sum(x * fitted[c] for c, x, _ in CELLS if c[v] == level)
            assert fit == pytest.approx(obs, rel=1e-6)


def test_ch10_sequential_analysis_is_order_dependent():
    # One pass, no seed: one-way for the first variable, then the second on adjusted exposures.
    a = minimum_bias(CELLS, [2, 2], [1, 1], base_value=100.0, passes=1, seed=[[1.0, 1.0], [1.0, 1.0]])
    flipped = [((t, g), x, y) for (g, t), x, y in CELLS]
    b = minimum_bias(flipped, [2, 2], [1, 1], base_value=100.0, passes=1, seed=[[1.0, 1.0], [1.0, 1.0]])
    assert a.relativities[0][0] != pytest.approx(b.relativities[1][0], rel=1e-3)
