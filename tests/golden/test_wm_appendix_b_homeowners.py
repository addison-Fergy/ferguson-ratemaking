"""Golden end-to-end test: W&M Basic Ratemaking 5th ed., Appendix B (Homeowners).

Pure premium method, annual policies, effective 1/1/2017 for one year. Adds
what Appendix A lacks: non-modeled catastrophe load per amount of insurance,
modeled cat load, reinsurance cost, partial credibility, and the
exposure-based expense method with a fixed expense trend.
"""
from statistics import mean

from conftest import shown
from ferguson_ratemaking.credibility import credibility_weighted, square_root_credibility
from ferguson_ratemaking.development import (
    Triangle,
    age_to_ultimate,
    average_excluding_high_low,
    geometric_average,
    simple_average,
)
from ferguson_ratemaking.expenses import fixed_expense_per_exposure, permissible_loss_ratio
from ferguson_ratemaking.indication import pure_premium_indicated_rate
from ferguson_ratemaking.losses import non_modeled_cat_pure_premium, ulae_ratio
from ferguson_ratemaking.rounding import round_half_up as r
from ferguson_ratemaking.trend import (
    average_accident_date_accident_year,
    average_accident_date_future,
    exponential_fit,
    trend_factor,
    two_step_loss_trend,
)

YEARS = [2011, 2012, 2013, 2014, 2015]
EFFECTIVE, TERM = 2017.0, 1.0

# ---- Loss Development (B-9), countrywide ------------------------------------
TRI = Triangle(
    ages=(15, 27, 39, 51, 63, 75, 87),
    rows={
        2009: (45_407_811, 47_542_171, 47_840_609, 47_944_098, 48_357_583, 48_352_642, 48_350_368),
        2010: (42_964_965, 44_624_511, 45_673_824, 45_959_994, 45_908_833, 45_939_203),
        2011: (33_313_292, 34_495_215, 35_097_059, 35_141_818, 35_182_407),
        2012: (30_176_335, 31_335_306, 31_658_815, 31_908_268),
        2013: (30_613_176, 31_102_898, 31_455_116),
        2014: (30_932_080, 31_923_956),
        2015: (34_377_105,),
    },
)


def test_development_averages():
    four = lambda xs: [r(x, 4) for x in xs]  # noqa: E731
    assert four(simple_average(TRI, j, decimals=4) for j in range(4)) == [1.0346, 1.0138, 1.0044, 1.0029]
    assert four(simple_average(TRI, j, latest_n=3, decimals=4) for j in range(4)) == [1.0288, 1.0130, 1.0052, 1.0029]
    assert four(simple_average(TRI, j, latest_n=4, decimals=4) for j in range(3)) == [1.0305, 1.0156, 1.0044]
    assert four(average_excluding_high_low(TRI, j, decimals=4) for j in range(4)) == [1.0362, 1.0130, 1.0043, 1.0012]
    assert four(geometric_average(TRI, j, decimals=4) for j in range(4)) == [1.0346, 1.0137, 1.0044, 1.0029]


# The exhibit rounds each cumulative product to 4 places before the next step.
CDFS = age_to_ultimate([1.0362, 1.0130, 1.0043, 1.0012, 1.0000, 1.0000], decimals=4)


def test_age_to_ultimate():
    assert CDFS[:5] == [1.0555, 1.0186, 1.0055, 1.0012, 1.0000]
    # Full precision gives 1.0554 at 15 months: a 0.01% difference.
    assert r(age_to_ultimate([1.0362, 1.0130, 1.0043, 1.0012, 1.0000, 1.0000])[0], 4) == 1.0554


# ---- Loss Trend (B-10, B-12) ------------------------------------------------
PP = [460.03, 425.04, 423.31, 417.86, 420.80, 407.29, 400.62, 405.91, 416.38, 417.09, 418.06, 423.13,
      418.06, 420.06, 419.06, 423.26, 424.31, 428.01, 427.06, 435.57, 440.73, 442.49, 450.44, 462.98]


def test_pure_premium_trend_fits():
    printed = {24: 0.010, 20: 0.021, 16: 0.024, 12: 0.034, 8: 0.048, 6: 0.060, 4: 0.068}
    for n, t in printed.items():
        assert shown(exponential_fit(PP, last_n=n).annual_change, t, 3), n


LOSS_TREND = {2011: 1.1939, 2012: 1.1705, 2013: 1.1476, 2014: 1.1251, 2015: 1.1030}


def loss_trend_factor(y):
    projected_period = average_accident_date_future(EFFECTIVE, TERM) - 2015.5
    assert projected_period == 2.5
    t = two_step_loss_trend(0.02, 2015.5 - average_accident_date_accident_year(y), 0.04, projected_period)
    return r(r(t.current_factor, 4) * r(t.projected_factor, 4), 4)


def test_loss_trend_factors():
    assert {y: loss_trend_factor(y) for y in YEARS} == LOSS_TREND


# ---- ULAE (B-13) ------------------------------------------------------------
def test_ulae():
    u = ulae_ratio([30_985_798, 30_903_249, 34_683_131], [334_665, 238_788, 567_247])
    assert [r(x, 3) for x in u.by_year] == [0.011, 0.008, 0.016]
    assert r(1 + u.total, 3) == 1.012


# ---- Non-modeled cat and AIY projection (B-6, B-7) --------------------------
AIY = [1_752_020, 1_911_500, 2_110_710, 2_333_580, 2_494_580, 2_545_420, 2_631_470, 2_738_710, 2_858_230,
       2_927_850, 2_936_440, 2_923_330, 2_910_500, 2_944_090, 2_916_440, 2_665_300, 2_771_912, 2_882_788,
       2_998_100, 3_208_151]
CAT = [4_412, 26_236, 155_872, 38_689, 145_490, 227_118, 222_464, 833_316, 173_649, 2_668_809, 96_981,
       256_753, 54_333, 475_524, 1_230, 70_299, 485_029, 29_025, 69_868, 178_200]
EXPOSURES = {2011: 12_760, 2012: 12_766, 2013: 12_805, 2014: 12_834, 2015: 13_411}


def projected_aiy():
    # Fit to the displayed ratios (cents), then average the displayed fitted values.
    ratios = [r(a / e, 2) for a, e in zip(AIY[-5:], EXPOSURES.values())]
    assert ratios == [208.88, 217.13, 225.13, 233.61, 239.22]
    fit = exponential_fit(ratios, periods_per_year=1)
    fitted = {2011 + t: r(fit.fitted(t), 2) for t in range(8)}
    assert [fitted[y] for y in range(2011, 2019)] == [209.58, 216.93, 224.53, 232.39, 240.54, 248.97, 257.69, 266.72]
    return mean([fitted[2017], fitted[2018]])


def test_aiy_projection():
    assert r(projected_aiy(), 2) == 262.21


def test_non_modeled_cat_pure_premium():
    avg_ratio = r(mean(c / a for c, a in zip(CAT, AIY)), 3)  # cat $ per $1,000 of AIY, as displayed
    assert avg_ratio == 0.110
    per_aiy = r(avg_ratio * 1.012, 3)  # exhibit multiplies displayed values: 0.110 x 1.012
    assert per_aiy == 0.111
    assert r(non_modeled_cat_pure_premium(per_aiy, 262.21), 2) == 29.11


# ---- Reinsurance (B-8) ------------------------------------------------------
def test_reinsurance_cost_per_exposure():
    net = 673_248 - 458_673
    assert net == 214_575
    projected_exposures = 13_411 * trend_factor(0.01, 2.0)
    assert round(projected_exposures) == 13_681
    assert r(net / projected_exposures, 2) == 15.68


# ---- Expenses (B-14, B-15) --------------------------------------------------
def test_exposure_based_expenses():
    gen = fixed_expense_per_exposure([2_238_241, 2_301_402, 2_432_343], 0.75, [56_884, 57_452, 58_027])
    oa = fixed_expense_per_exposure([2_582_786, 2_715_731, 2_912_054], 0.75, [56_602, 57_740, 58_317])
    tlf = fixed_expense_per_exposure([200_879, 205_363, 210_002], 0.25, [12_820, 13_123, 13_478])
    assert [r(x, 2) for x in gen] == [29.51, 30.04, 31.44]
    assert [r(x, 2) for x in oa] == [34.22, 35.28, 37.45]
    assert [r(x, 2) for x in tlf] == [3.92, 3.91, 3.90]
    # Totals add the displayed per-category amounts (2015: 72.79; full precision 72.78).
    totals = [r(g, 2) + r(o, 2) + r(t, 2) for g, o, t in zip(gen, oa, tlf)]
    assert [r(x, 2) for x in totals] == [67.65, 69.23, 72.79]
    assert r(gen[2] + oa[2] + tlf[2], 2) == 72.78
    trend = r(0.048 * 0.50 + 0.019 * 0.50, 3)  # ECI and CPI weighted by salary share
    assert trend == 0.034
    projected = [tot * r(trend_factor(trend, (EFFECTIVE + 0.5) - (yr + 0.5)), 4) for tot, yr in zip(totals, (2013, 2014, 2015))]
    assert [r(x, 2) for x in projected] == [77.33, 76.53, 77.83]
    variable = [0.011, 0.013, 0.013, 0.101]  # selected per category (General, OA, TLF, Commissions)
    assert r(sum(variable), 3) == 0.138


# ---- PP Indication (B-5) ----------------------------------------------------
REPORTED = {2011: 5_161_624, 2012: 4_820_968, 2013: 4_112_172, 2014: 5_052_052, 2015: 6_559_224}
AGE = {2011: 4, 2012: 3, 2013: 2, 2014: 1, 2015: 0}
PROJ_LOSS_SHOWN = {2011: 6_236_412, 2012: 5_717_511, 2013: 4_802_025, 2014: 5_859_265, 2015: 7_727_993}


def test_pure_premium_indication():
    proj = {y: REPORTED[y] * CDFS[AGE[y]] * LOSS_TREND[y] * 1.012 for y in YEARS}
    for y in YEARS:
        assert abs(proj[y] - PROJ_LOSS_SHOWN[y]) < 1.0, y
    pure_premium = sum(proj.values()) / sum(EXPOSURES.values())
    assert r(pure_premium, 2) == 469.88
    z = square_root_credibility(683, 1_082)
    assert r(z, 3) == 0.795
    cw = credibility_weighted(r(z, 3), r(pure_premium, 2), 585.75)
    assert r(cw, 2) == 493.63
    total_pp = r(cw, 2) + 29.11 + 74.57  # + non-modeled cat + modeled cat (model output, an input)
    assert r(total_pp, 2) == 597.31
    assert r(permissible_loss_ratio(0.138, 0.05), 3) == 0.812
    rate = pure_premium_indicated_rate(total_pp + 15.68, 77.83, 0.138, 0.05)  # reinsurance added to numerator
    assert r(rate, 2) == 850.76
