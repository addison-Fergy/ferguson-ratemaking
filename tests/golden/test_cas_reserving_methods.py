"""Reserving methods against the worked examples in CAS papers.

- Friedland, "Estimating Unpaid Claims Using Basic Techniques": Cape Cod
  (ch. 10, Exhibit I), Benktander (ch. 9, Exhibit V) and both Berquist-Sherman
  adjustments (ch. 13, Exhibits I and II)
- Clark, "LDF Curve-Fitting and Stochastic Reserving", section 4
- Mack (1993) and England and Verrall (1999) on the Taylor-Ashe triangle
"""
import math

import pytest

from conftest import shown
from ferguson_ratemaking.development import Triangle, age_to_ultimate, chain_ladder_ultimates, simple_average, volume_weighted_average
from ferguson_ratemaking.reserving import (
    benktander_ultimate, berquist_sherman_case, berquist_sherman_paid, bootstrap, cape_cod, clark, fit_tail, mack, paid_to_incurred_tail,
)
from ferguson_ratemaking.rounding import round_half_up

AGES = tuple(range(12, 97, 12))


def tri(first, *rows):
    ages = tuple(range(12, 12 * len(rows[0]) + 1, 12))
    return Triangle(ages, {first + i: tuple(float(v) for v in r) for i, r in enumerate(rows)})


# ---- Friedland, U.S. industry auto ($000) ----------------------------------------

PREMIUM = dict(zip(range(1998, 2008), (68_574_209, 68_544_981, 68_907_977, 72_544_955, 79_228_887, 86_643_542, 91_763_523, 94_115_312, 95_272_279, 95_176_240)))
REPORTED = dict(zip(range(1998, 2008), (47_742_304, 51_185_767, 54_837_929, 56_299_562, 58_592_712, 57_565_344, 56_976_657, 56_786_410, 54_641_339, 48_853_563)))
CDF = dict(zip(range(1998, 2008), (1.000, 1.000, 1.001, 1.003, 1.006, 1.011, 1.023, 1.051, 1.110, 1.292)))


def test_cape_cod():
    r = cape_cod(PREMIUM, REPORTED, CDF)
    assert shown(r.expected_loss_ratio, 0.695, 3)
    ratios = (0.696, 0.747, 0.797, 0.778, 0.744, 0.672, 0.635, 0.634, 0.637, 0.663)
    assert all(shown(x.loss_ratio, v, 3) for x, v in zip(r.rows, ratios))
    assert sum(x.used_up for x in r.rows) == pytest.approx(781_488_943, abs=1)
    ultimates = (47_742_304, 51_185_767, 54_885_803, 56_450_462, 58_921_336, 58_220_945, 58_411_434, 59_962_478, 61_207_299, 63_812_849)
    assert [x.ultimate for x in r.rows] == pytest.approx(ultimates, abs=1)
    assert r.ultimate == pytest.approx(570_800_677, abs=1)


def test_generalized_cape_cod_leans_on_nearby_years():
    even, near = cape_cod(PREMIUM, REPORTED, CDF), cape_cod(PREMIUM, REPORTED, CDF, decay=0.5)
    # the ratio fell from about 78% to 64%, so a year in the middle of the fall sits between
    assert near.rows[-1].expected_loss_ratio < even.expected_loss_ratio < near.rows[3].expected_loss_ratio
    alone = cape_cod(PREMIUM, REPORTED, CDF, decay=0.0)  # each year on its own is the chain ladder
    assert [x.ultimate for x in alone.rows] == pytest.approx([REPORTED[y] * CDF[y] for y in sorted(CDF)])


def test_cape_cod_cost_level_is_undone():
    trend = {y: 1.05 ** (2007 - y) for y in PREMIUM}
    r = cape_cod(PREMIUM, REPORTED, CDF, to_common_level=trend)
    for x in r.rows:
        assert x.expected_loss_ratio == pytest.approx(r.expected_loss_ratio / trend[x.origin])


@pytest.mark.parametrize("expected, bf, reported, printed", [
    (938_067, 951_395, 933_377, 951_651), (984_970, 1_013_733, 962_808, 1_015_221),
    (1_034_219, 1_089_655, 979_922, 1_095_537), (1_085_930, 1_193_385, 931_185, 1_219_330),
])
def test_benktander(expected, bf, reported, printed):
    # factors are printed to 3 decimals but used in full, so take each from the printed Bornhuetter-Ferguson answer
    cdf = 1 / (1 - (bf - reported) / expected)
    assert benktander_ultimate(reported, expected, cdf, iterations=1) == pytest.approx(bf)
    assert benktander_ultimate(reported, expected, cdf) == pytest.approx(printed, abs=2)


def test_benktander_runs_from_expected_to_chain_ladder():
    assert benktander_ultimate(600, 1000, 1.5, 1) == pytest.approx(600 + 1000 / 3)
    assert benktander_ultimate(600, 1000, 1.5, 2) == pytest.approx(600 + (600 + 1000 / 3) / 3)
    assert benktander_ultimate(600, 1000, 1.5, 60) == pytest.approx(900)


# ---- Berquist-Sherman medical malpractice ----------------------------------------

REP = tri(1969,
    (2_897_000, 5_160_000, 10_714_000, 15_228_000, 16_611_000, 20_899_000, 22_892_000, 23_506_000),
    (4_828_000, 10_707_000, 16_907_000, 22_840_000, 26_211_000, 31_970_000, 32_216_000),
    (5_455_000, 11_941_000, 20_733_000, 30_928_000, 42_395_000, 48_377_000),
    (8_732_000, 18_633_000, 32_143_000, 57_196_000, 61_163_000),
    (11_228_000, 19_967_000, 50_143_000, 73_733_000),
    (8_706_000, 33_459_000, 63_477_000), (12_928_000, 48_904_000), (15_791_000,))
PAID = tri(1969,
    (125_000, 406_000, 1_443_000, 2_986_000, 4_467_000, 8_179_000, 12_638_000, 15_815_000),
    (43_000, 529_000, 2_016_000, 3_641_000, 7_523_000, 14_295_000, 18_983_000),
    (295_000, 1_147_000, 2_479_000, 5_071_000, 11_399_000, 17_707_000),
    (50_000, 786_000, 3_810_000, 9_771_000, 18_518_000),
    (213_000, 833_000, 3_599_000, 11_292_000),
    (172_000, 1_587_000, 6_267_000), (210_000, 1_565_000), (209_000,))
OPEN = tri(1969,
    (749, 840, 1001, 1206, 1034, 765, 533, 359), (660, 957, 1149, 1350, 1095, 755, 539), (878, 1329, 1720, 1799, 1428, 1056),
    (1043, 1561, 1828, 1894, 1522), (1088, 1388, 1540, 1877), (1033, 1418, 1663), (1138, 1472), (1196,))


def test_berquist_sherman_case_adequacy():
    r = berquist_sherman_case(REP, PAID, OPEN, 0.15)
    assert [round_half_up(v, 0) for v in r.average_case.rows[1969]] == [3701, 5660, 9262, 10151, 11745, 16627, 19238, 21423]
    assert [round_half_up(v, 0) for v in r.adjusted_average_case.rows[1969]] == [4898, 13904, 17104, 19020, 18423, 21961, 21349, 21423]
    printed = {
        1969: (3_793_504, 12_084_942, 18_563_821, 25_924_316, 23_516_364, 24_979_245, 24_016_864, 23_506_000),
        1972: (7_819_355, 33_794_110, 51_361_061, 64_559_286, 61_163_000),
        1975: (13_102_479, 48_904_000),
    }
    for y, row in printed.items():
        assert r.adjusted_reported.rows[y] == pytest.approx(row, abs=1)
    assert all(r.adjusted_reported.latest(y) == REP.latest(y) for y in REP.origins)


def test_berquist_sherman_case_changes_the_ultimate():
    def total(t):
        f = [round_half_up(simple_average(t, j), 3) for j in range(7)]
        return sum(r.ultimate for r in chain_ladder_ultimates(t, age_to_ultimate(f)))
    # Exhibit I, Sheet 8: 837.6M before the adjustment, 521.2M after
    assert total(REP) == pytest.approx(837_595_383, rel=2e-4)
    assert total(berquist_sherman_case(REP, PAID, OPEN, 0.15).adjusted_reported) == pytest.approx(521_181_558, rel=2e-4)


def test_paid_to_incurred_tail():
    assert shown(paid_to_incurred_tail(23_506_000, 15_815_000), 1.486, 3)


# ---- Berquist-Sherman auto bodily injury ($000) ----------------------------------

BI_PAID = tri(1969, (1904, 5398, 7496, 8882, 9712, 10071, 10199, 10256), (2235, 6261, 8691, 10443, 11346, 11754, 12031), (2441, 7348, 10662, 12655, 13748, 14235),
              (2503, 8173, 11810, 14176, 15383), (2838, 8712, 12728, 15278), (2405, 7858, 11771), (2759, 9182), (2801,))
BI_CLOSED = tri(1969, (4079, 6616, 7192, 7494, 7670, 7749, 7792, 7806), (4429, 7230, 7899, 8291, 8494, 8606, 8647), (4914, 8174, 9068, 9518, 9761, 9855),
                (4497, 7842, 8747, 9254, 9469), (4419, 7665, 8659, 9093), (3486, 6214, 6916), (3516, 6226), (3230,))
BI_ULTIMATE = dict(zip(range(1969, 1977), (7821, 8682, 9945, 9690, 9591, 7803, 8050, 7466)))


def test_berquist_sherman_settlement_rate():
    r = berquist_sherman_paid(BI_PAID, BI_CLOSED, BI_ULTIMATE)
    assert [round_half_up(v, 3) for v in r.selected_rates] == [0.433, 0.773, 0.886, 0.948, 0.977, 0.991, 0.996, 0.998]
    closed = {1969: (3383, 6049, 6932, 7415, 7643, 7750, 7789, 7806), 1970: (3756, 6715, 7695, 8231, 8484, 8603, 8647), 1973: (4149, 7418, 8501, 9093)}
    paid = {
        1969: (1431, 4277, 6463, 8497, 9579, 10075, 10191, 10256), 1970: (1745, 5181, 7865, 10156, 11301, 11744, 12031), 1971: (1985, 6243, 9594, 12233, 13550, 14235),
        1972: (2247, 7228, 11072, 13837, 15383), 1973: (2585, 7999, 11982, 15278), 1974: (2292, 7271, 11771), 1975: (2718, 9182), 1976: (2801,),
    }
    for y, row in closed.items():
        assert r.adjusted_closed.rows[y] == pytest.approx(row, abs=1)
    for y, row in paid.items():
        assert r.adjusted_paid.rows[y] == pytest.approx(row, abs=2), y  # the exhibit's ultimate counts are rounded
    f = [volume_weighted_average(r.adjusted_paid, j) for j in range(7)]
    assert f == pytest.approx((3.158, 1.538, 1.277, 1.114, 1.047, 1.018, 1.006), abs=6e-4)


# ---- the Taylor-Ashe triangle ----------------------------------------------------

TAYLOR_ASHE = tri(1991,
    (357848, 1124788, 1735330, 2218270, 2745596, 3319994, 3466336, 3606286, 3833515, 3901463),
    (352118, 1236139, 2170033, 3353322, 3799067, 4120063, 4647867, 4914039, 5339085),
    (290507, 1292306, 2218525, 3235179, 3985995, 4132918, 4628910, 4909315),
    (310608, 1418858, 2195047, 3757447, 4029929, 4381982, 4588268), (443160, 1136350, 2128333, 2897821, 3402672, 3873311),
    (396132, 1333217, 2180715, 2985752, 3691712), (440832, 1288463, 2419861, 3483130), (359480, 1421128, 2864498), (376686, 1363294), (344014,))
# Clark's paper prints 2,182,708 where Mack has 2,218,270, and its answers follow from the printed figure
CLARK = Triangle(TAYLOR_ASHE.ages, TAYLOR_ASHE.rows | {1991: (357848, 1124788, 1735330, 2182708, 2745596, 3319994, 3466336, 3606286, 3833515, 3901463)})
CLARK_PREMIUM = {1991 + i: 10_000_000 + 400_000 * i for i in range(10)}


def test_clark_ldf_method():
    r = clark(CLARK)
    assert (r.omega, r.theta) == pytest.approx((1.434294, 48.6249), rel=2e-6)
    assert r.degrees_of_freedom == 43 and r.scale == pytest.approx(65_029, abs=1)
    assert shown(r.growth(120), 0.7724, 4) and shown(1 / r.growth(12), 21.1073, 4)
    assert r.ultimate == pytest.approx(69_998_708, rel=1e-6) and r.reserve == pytest.approx(35_640_618, rel=1e-6)


def test_clark_ldf_method_error():
    r = clark(CLARK, truncation_age=240)
    assert r.reserve == pytest.approx(28_987_633, rel=1e-6)
    assert (r.process_sd, r.parameter_sd, r.sd) == pytest.approx((1_372_966, 4_688_826, 4_885_707), rel=1e-5)
    by_year = {x.origin: (x.reserve, x.process_sd, x.parameter_sd) for x in r.rows}
    assert by_year[1991] == pytest.approx((669_347, 208_631, 158_088), rel=1e-5)
    assert by_year[1999] == pytest.approx((5_001_855, 570_321, 1_227_880), rel=1e-5)
    assert by_year[2000] == pytest.approx((6_227_054, 636_348, 2_838_890), rel=1e-5)


def test_clark_weibull():
    r = clark(CLARK, "weibull")
    assert (r.omega, r.theta) == pytest.approx((1.296906, 48.88453), rel=2e-6)
    assert r.ultimate == pytest.approx(55_572_851, rel=1e-6) and r.reserve == pytest.approx(21_214_761, rel=3e-6)


def test_clark_cape_cod_method():
    r = clark(CLARK, premium=CLARK_PREMIUM, truncation_age=240)
    assert (r.omega, r.theta) == pytest.approx((1.447634, 48.0205), rel=2e-6)
    assert shown(r.expected_loss_ratio, 0.5978, 4) and r.degrees_of_freedom == 52 and r.scale == pytest.approx(61_577, abs=1)
    assert r.reserve == pytest.approx(29_707_484, rel=2e-6)
    assert (r.process_sd, r.parameter_sd, r.sd) == pytest.approx((1_352_515, 3_143_967, 3_422_547), rel=1e-5)
    printed = ((0.002421, -0.002997, 0.242396), (-0.002997, 0.007853, -0.401000), (0.242396, -0.401000, 33.021994))
    for a, b in zip(r.covariance, printed):
        assert a == pytest.approx(b, abs=1e-6, rel=2e-5)


def test_mack_standard_errors():
    r = mack(TAYLOR_ASHE)
    assert round(r.reserve) == 18_680_856
    assert [round(x.sd) for x in r.rows] == [0, 75_535, 121_699, 133_549, 261_406, 411_010, 558_317, 875_328, 971_258, 1_363_155]
    assert round(r.sd) == 2_447_095


def test_bootstrap_matches_the_over_dispersed_poisson_model():
    r = bootstrap(TAYLOR_ASHE, 4000, seed=3)
    assert round(r.scale) == 52_601
    assert sum(r.expected) == pytest.approx(18_680_856, abs=1)  # the chain ladder itself
    assert r.mean == pytest.approx(18_680_856, rel=0.02)
    # England and Verrall: prediction error 16%, or 2,945,646 from the fitted model's own formula
    assert r.sd == pytest.approx(2_945_646, rel=0.07)
    assert r.percentile(0.5) < r.mean < r.percentile(0.75) < r.percentile(0.95)
    assert bootstrap(TAYLOR_ASHE, 50, seed=3).simulated == r.simulated[:50]


def test_fitted_tails():
    # checked against the `chainladder` package: 1.029499 and 1.292430
    f = [volume_weighted_average(TAYLOR_ASHE, j) for j in range(9)]
    decay, power = (fit_tail(TAYLOR_ASHE.ages, f, k) for k in ("exponential decay", "inverse power"))
    assert decay.tail == pytest.approx(1.029499, abs=1e-6) and power.tail == pytest.approx(1.292430, abs=1e-6)
    assert decay.slope * 12 == pytest.approx(-0.52659, abs=1e-5) and power.slope == pytest.approx(-2.039239, abs=1e-6)
    exact = [1 + 0.8 * math.exp(-0.05 * a) for a in AGES]
    fit = fit_tail(AGES, exact)
    assert fit.r_squared == pytest.approx(1) and fit.fitted == pytest.approx(exact)
    assert fit.tail == pytest.approx(math.prod(1 + 0.8 * math.exp(-0.05 * a) for a in range(108, 2000, 12)))


def test_what_these_methods_refuse():
    with pytest.raises(ValueError, match="do not fall"):
        fit_tail(AGES, [1.01, 1.02, 1.03])
    with pytest.raises(ValueError, match="too slowly"):
        fit_tail(AGES, [1.10, 1.08, 1.07, 1.06], "inverse power")
    with pytest.raises(ValueError, match="cannot support"):
        clark(tri(2001, (100, 150), (110,)))
    with pytest.raises(ValueError, match="oldest year"):
        clark(CLARK, truncation_age=96)
    with pytest.raises(ValueError, match="same years"):
        berquist_sherman_case(REP, PAID, BI_PAID.__class__(AGES, {1969: (1.0,)}), 0.1)
    with pytest.raises(ValueError, match="must be positive"):
        mack(tri(2001, (0, 150, 170), (110, 160), (120,)))
