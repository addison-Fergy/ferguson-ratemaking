"""CAS Monograph 5, Generalized Linear Models for Insurance Rating (Goldburd,
Khare, Tevet, Guller; 2nd ed., 2025 revision): the worked numbers in its text.

The monograph has no data sets, so these check the rating-factor side of the
engine against its printed coefficients and the numbers it derives from them.
"""
import math

import pytest

from ferguson_ratemaking.glm import (
    center_log_variate,
    hinge,
    interaction_relativities,
    offset_from_factors,
    relativities_from_coefficients,
    slopes_with_hinges,
    variate_relativities,
    wald_p_value,
)
from ferguson_ratemaking.rating_plan import Base, Constant, Lookup, Multiply, RatingPlan

TABLE_4 = {"SUV": (1.23, 0.149), "truck": (0.57, 0.175), "van": (-0.30, 0.436)}  # base: sedan


def test_section_2_4_factors_and_rebasing_tables_4_and_5():
    t = relativities_from_coefficients("vtype", {k: b for k, (b, _) in TABLE_4.items()}, "sedan")
    assert round(t.as_dict()["SUV"], 3) == 3.421       # "e^1.23 = 3.421", 242% greater
    assert round(t.as_dict()["van"], 3) == 0.741       # 25.9% lower
    van = relativities_from_coefficients("vtype", {k: b for k, (b, _) in TABLE_4.items()}, "sedan", "van")
    logs = {k: round(math.log(r), 2) for k, r in van.as_dict().items()}
    # Table 5: sedan 0.30, SUV 1.53, truck 0.88. The book's 0.88 comes from unrounded
    # coefficients; from the printed 0.57 and -0.30 it is 0.87.
    assert logs["sedan"] == 0.30 and logs["SUV"] == 1.53 and logs["truck"] == 0.87
    assert van.intercept_shift == pytest.approx(-0.30)  # intercept moves by b_van


def test_table_4_p_values():
    assert wald_p_value(*TABLE_4["SUV"]) < 0.0001
    assert round(wald_p_value(*TABLE_4["truck"]), 4) == 0.0011
    # 0.4914 from the printed (rounded) -0.30; the book's 0.4871 uses the unrounded estimate.
    assert wald_p_value(*TABLE_4["van"]) == pytest.approx(0.4871, abs=0.005)


def test_section_2_6_offset():
    # Territory base loss cost $265 and deductible factor 0.90: ln(265) + ln(0.90) = 5.4744.
    assert round(offset_from_factors(265, 0.90), 4) == 5.4744
    assert round(offset_from_factors(0.95), 4) == -0.0513 and round(offset_from_factors(0.90), 4) == -0.1054


def test_tables_6_and_7_hinge_functions():
    assert slopes_with_hinges(1.225, [-2.269]) == pytest.approx([1.225, -1.044])
    two = slopes_with_hinges(1.289, [-2.472, 1.170])
    assert two == pytest.approx([1.289, -1.183, -0.013])  # the second hinge nearly levels the line
    # Relativities by age of construction (AoC), base 10 years, with the Table 7 coefficients.
    coef = [1.289, -2.472, 1.170]
    g = lambda age: [math.log(age), hinge(2.75)(math.log(age)), hinge(3.60)(math.log(age))]
    peak = math.exp(2.75)                                  # about 15.6 years
    rel = variate_relativities([5, 10, peak, 40, 80], coef, 10, transform=g)
    assert rel[1] == 1.0
    assert rel[0] == pytest.approx(0.5 ** 1.289)          # below the first knot: power curve
    assert rel[2] == pytest.approx((peak / 10) ** 1.289)
    assert rel[3] < rel[2] and rel[4] == pytest.approx(rel[3] * (80 / 40) ** -0.013, rel=1e-9)  # past both knots


def test_table_9_interaction_occupancy_by_sprinklered():
    main_occ = {"2": 0.2303, "3": 0.4588, "4": 0.0701}
    main_spr = {"Yes": -0.2895}
    inter = {("2", "Yes"): -0.2847, ("3", "Yes"): -0.0244, ("4", "Yes"): 0.2622}
    table = interaction_relativities({"1": 0.0, **main_occ}, {"No": 0.0, **main_spr}, inter)
    sprinkler_factor = {o: table[(o, "Yes")] / table[(o, "No")] for o in "1234"}
    assert round(1 - sprinkler_factor["1"], 3) == 0.251   # 25.1% discount for class 1
    assert round(sprinkler_factor["2"], 3) == 0.563       # 43.7% discount for class 2
    assert sprinkler_factor["4"] == pytest.approx(1.0, abs=0.03)  # class 4: about no discount
    # The two-way table rates through the rating plan as one two-key lookup.
    plan = RatingPlan("interaction", (Base(Constant("base", math.exp(-10.8690) * 1e6)),
                                      Multiply(Lookup("occ x spr", ("occ", "spr"), table))),
                      step_decimals=None, final_decimals=None)
    p = plan.premium({"occ": "2", "spr": "Yes"})
    assert p == pytest.approx(math.exp(-10.8690 + 0.2303 - 0.2895 - 0.2847) * 1e6)


def test_tables_11_and_12_centering_log_aoi():
    # Table 11 -> Table 12: replace log(AOI) by log(AOI / 200,000).
    assert center_log_variate(-8.9456, 0.4239, 200_000) == pytest.approx(-3.7710, abs=5e-4)
    assert center_log_variate(0.7447, -0.1032, 200_000) == pytest.approx(-0.5153, abs=5e-4)
    # Same predictions either way (printed coefficients are rounded to 4 places).
    for aoi in (50_000, 200_000, 1_000_000):
        for spr in (0, 1):
            t11 = -8.9456 + 0.4239 * math.log(aoi) + spr * (0.7447 - 0.1032 * math.log(aoi))
            t12 = -3.7710 + 0.4239 * math.log(aoi / 200_000) + spr * (-0.5153 - 0.1032 * math.log(aoi / 200_000))
            assert math.exp(t11) == pytest.approx(math.exp(t12), rel=1e-3)
