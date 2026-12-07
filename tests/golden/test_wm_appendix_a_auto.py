"""Golden end-to-end test: W&M Basic Ratemaking 5th ed., Appendix A (Auto Indication).

Private passenger auto property damage liability, State XX, "Wicked Good
Insurance Company". Six-month policies, proposed effective date 1/1/2017,
rates in effect one year. Every exhibit A-7 to A-21 is rebuilt from its
inputs and compared with the printed values, then chained into the -6.2%
indication.

Exhibit conventions reproduced explicitly: cumulative and average rate level
indices rounded to 4 places; link ratios, CDFs and trend factors shown and
applied at 4 places; expense ratios rounded to 0.1% per category; trend fits
run on the displayed averages.
"""
import pytest

from conftest import shown
from ferguson_ratemaking.credibility import square_root_credibility, trended_present_rates_complement
from ferguson_ratemaking.development import (
    Triangle,
    age_to_ultimate,
    average_excluding_high_low,
    geometric_average,
    simple_average,
)
from ferguson_ratemaking.expenses import ExpenseCategory, permissible_loss_ratio, premium_based_projection
from ferguson_ratemaking.indication import ExperienceYear, loss_ratio_indication
from ferguson_ratemaking.losses import ulae_ratio
from ferguson_ratemaking.onlevel import RateChange, parallelogram_onlevel_factor, rate_level_indices
from ferguson_ratemaking.rounding import round_half_up as r
from ferguson_ratemaking.trend import (
    average_accident_date_accident_year,
    average_accident_date_future,
    average_written_date_future,
    combine_frequency_severity,
    exponential_fit,
    two_step_loss_trend,
    two_step_premium_trend,
)

TERM = 0.5  # six-month policies
EFFECTIVE = 2017.0
YEARS = [2011, 2012, 2013, 2014, 2015]

# ---- Current Rate Level - 1 and - 2 (A-9, A-10) -----------------------------
CHANGES = [
    RateChange(2011.25, -0.05), RateChange(2012.5, 0.10), RateChange(2013.75, 0.05),
    RateChange(2014.5, -0.02), RateChange(2015.75, 0.05), RateChange(2016.0, 0.05),
]
CRL_SHOWN = {2011: 1.2161, 2012: 1.2176, 2013: 1.1311, 2014: 1.0892, 2015: 1.0991}


def crl_factor(year):
    return r(parallelogram_onlevel_factor(CHANGES, year, year + 1, term=TERM, decimals=4).factor, 4)


def test_cumulative_rate_level_indices():
    idx = [l.index for l in rate_level_indices(CHANGES, decimals=4)]
    assert idx == [1.0, 0.95, 1.045, 1.0973, 1.0754, 1.1292, 1.1857]


def test_portions_and_crl_factors():
    r2013 = parallelogram_onlevel_factor(CHANGES, 2013, 2014, term=TERM, decimals=4)
    assert [round(p, 4) for p in r2013.portions] == [0, 0, 0.9375, 0.0625, 0, 0, 0]
    assert r2013.average_index == 1.0483
    for y in YEARS:
        assert crl_factor(y) == CRL_SHOWN[y], y


# ---- Premium Trend - 1 and - 3 (A-11, A-13) ---------------------------------
AVG_WP = [103.05, 103.58, 104.15, 104.72, 105.29, 105.84, 106.39, 106.92, 107.42, 107.96, 108.55,
          109.16, 109.75, 110.32, 110.87, 111.40, 111.95, 112.54, 113.10, 113.69, 114.25, 114.79, 115.35]
EARNED_PREMIUM = {2011: 1_122_372, 2012: 1_154_508, 2013: 1_280_545, 2014: 1_369_976, 2015: 1_397_750}
EARNED_EXPOSURE = {2011: 12_900, 2012: 13_020, 2013: 13_130, 2014: 13_258, 2015: 13_380}
PREMIUM_TREND_SHOWN = {2011: 1.1342, 2012: 1.1116, 2013: 1.0879, 2014: 1.0663, 2015: 1.0452}


@pytest.mark.parametrize("n,shown_trend", [(20, 0.021), (16, 0.021), (12, 0.020), (8, 0.020), (6, 0.020), (4, 0.019)])
def test_premium_trend_fits(n, shown_trend):
    assert shown(exponential_fit(AVG_WP, last_n=n).annual_change, shown_trend, 3)


def premium_trend_factor(year):
    avg_ep_crl = EARNED_PREMIUM[year] * crl_factor(year) / EARNED_EXPOSURE[year]
    # Latest point: year ending 4Q2015, average written date 7/1/2015.
    # Trend to: average written date of the future period, 1/1/2017 + 6 months.
    period = average_written_date_future(EFFECTIVE, 1.0) - 2015.5
    assert period == 2.0
    t = two_step_premium_trend(avg_ep_crl, 115.35, 0.02, period)
    # The exhibit shows each step at 4 places and multiplies the shown values
    # (2012: 1.0684 x 1.0404 = 1.1116; full precision gives 1.1115).
    return r(r(t.current_factor, 4) * r(t.projected_factor, 4), 4)


def test_premium_trend_factors():
    for y in YEARS:
        assert premium_trend_factor(y) == PREMIUM_TREND_SHOWN[y], y


# ---- Loss Development (A-14) ------------------------------------------------
TRI = Triangle(
    ages=(15, 27, 39, 51, 63),
    rows={
        2009: (705_088, 725_592, 738_686, 753_027, 732_239),
        2010: (712_475, 753_295, 782_248, 800_258, 813_949),
        2011: (714_196, 763_913, 855_150, 874_106, 856_495),
        2012: (764_101, 861_114, 884_498, 867_184),
        2013: (774_384, 846_167, 835_120),
        2014: (785_068, 821_509),
        2015: (797_866,),
    },
)


def test_development_averages():
    # Averages are taken over the link ratios as displayed (4 places).
    four = lambda xs: [r(x, 4) for x in xs]  # noqa: E731
    assert four(simple_average(TRI, j, decimals=4) for j in range(4)) == [1.0704, 1.0380, 1.0113, 0.9898]
    assert four(simple_average(TRI, j, latest_n=3, decimals=4) for j in range(4)) == [1.0887, 1.0445, 1.0085, 0.9898]
    assert four(simple_average(TRI, j, latest_n=4, decimals=4) for j in range(3)) == [1.0839, 1.0430, 1.0113]
    assert four(average_excluding_high_low(TRI, j, decimals=4) for j in range(4)) == [1.0665, 1.0279, 1.0208, 0.9799]
    assert four(geometric_average(TRI, j, decimals=4) for j in range(4)) == [1.0699, 1.0371, 1.0111, 0.9896]


SELECTED_LDF = [1.0665, 1.0279, 1.0208, 0.9799]  # selection: average excluding high and low
CDF_SHOWN = [1.0966, 1.0282, 1.0003, 0.9799, 1.0000]


def test_age_to_ultimate():
    assert [r(c, 4) for c in age_to_ultimate(SELECTED_LDF, tail=1.0)] == CDF_SHOWN


# ---- Loss Trend - 1 and - 5 (A-15, A-19) ------------------------------------
LOSS_TREND_SHOWN = {2011: 0.9912, 2012: 0.9962, 2013: 1.0012, 2014: 1.0062, 2015: 1.0113}


def loss_trend_factor(year):
    current = r(combine_frequency_severity(-0.01, 0.005), 3)  # selections: freq -1.0%, sev +0.5%
    projected = r(combine_frequency_severity(-0.01, 0.015), 3)  # selections: freq -1.0%, sev +1.5%
    assert (current, projected) == (-0.005, 0.005)
    # Current step: AY midpoint to the latest data point (year ending 4Q2015, midpoint 7/1/2015).
    current_period = 2015.5 - average_accident_date_accident_year(year)
    # Projected step: 7/1/2015 to the future average accident date, 1/1/2017 + 6 + 3 months.
    projected_period = average_accident_date_future(EFFECTIVE, TERM, 1.0) - 2015.5
    assert projected_period == 2.25
    return r(two_step_loss_trend(current, current_period, projected, projected_period).total_factor, 4)


def test_loss_trend_factors():
    for y in YEARS:
        assert loss_trend_factor(y) == LOSS_TREND_SHOWN[y], y


# ---- ULAE (A-20) and Expense (A-21) ------------------------------------------
def test_ulae():
    u = ulae_ratio([283_299_252, 290_213_410, 293_934_810], [41_170_520, 41_262_210, 41_959_671])
    assert [r(x, 3) for x in u.by_year] == [0.145, 0.142, 0.143]
    assert r(1 + u.total, 3) == 1.143


STATE_WP = [1_289_484, 1_380_129, 1_407_811]
CATEGORIES = [
    ExpenseCategory("General", [29_143_368, 29_940_978, 30_763_160], [466_001_205, 478_971_842, 491_904_082], 0.75),
    ExpenseCategory("Other Acquisition", [40_158_296, 40_912_479, 41_652_543], [468_850_020, 482_345_783, 495_356_701], 0.75),
    ExpenseCategory("Licenses and Fees", [3_124, 3_190, 3_229], STATE_WP, 1.0),
    ExpenseCategory("Commission and Brokerage", [145_073, 154_235, 158_712], STATE_WP, 0.0),
    ExpenseCategory("Taxes", [27_338, 27_549, 29_853], STATE_WP, 0.0),
]


def test_expense_provisions():
    p = premium_based_projection(CATEGORIES, decimals=3)
    assert p.by_category["General"] == (0.047, 0.016)
    assert p.by_category["Other Acquisition"] == (0.064, 0.021)
    assert p.by_category["Commission and Brokerage"] == (0.0, 0.112)
    assert r(p.fixed_ratio, 3) == 0.113
    assert r(p.variable_ratio, 3) == 0.170


# ---- LR Indication (A-7) and Credibility (A-8) ------------------------------
REPORTED = {2011: 856_495, 2012: 867_184, 2013: 835_120, 2014: 821_509, 2015: 797_866}
AGE_INDEX = {2011: 4, 2012: 3, 2013: 2, 2014: 1, 2015: 0}  # 63, 51, 39, 27, 15 months a/o 3/31/2016
PROJECTED_EP_SHOWN = {2011: 1_548_088, 2012: 1_562_608, 2013: 1_575_741, 2014: 1_591_109, 2015: 1_605_706}
PROJECTED_LOSS_SHOWN = {2011: 970_359, 2012: 967_578, 2013: 955_974, 2014: 971_450, 2015: 1_011_357}


def build_years():
    return [
        ExperienceYear(
            year=y,
            earned_premium=EARNED_PREMIUM[y],
            current_rate_level_factor=crl_factor(y),
            premium_trend_factor=premium_trend_factor(y),
            reported_loss_and_alae=REPORTED[y],
            loss_development_factor=CDF_SHOWN[AGE_INDEX[y]],
            loss_trend_factor=loss_trend_factor(y),
            ulae_factor=1.143,
        )
        for y in YEARS
    ]


def test_full_indication():
    years = build_years()
    for y in years:
        assert round(y.projected_premium) == PROJECTED_EP_SHOWN[y.year], y.year
        assert abs(y.projected_loss_and_lae - PROJECTED_LOSS_SHOWN[y.year]) < 1.0, y.year
    exp = premium_based_projection(CATEGORIES, decimals=3)
    ind = loss_ratio_indication(
        years,
        fixed_expense_ratio=r(exp.fixed_ratio, 3),
        variable_expense_ratio=r(exp.variable_ratio, 3),
        profit_provision=0.05,  # selection
        selected_loss_ratio=None,
    )
    assert r(ind.weighted_loss_ratio, 3) == 0.619
    assert r(ind.variable_permissible_loss_ratio, 3) == 0.780
    # Exhibit row 16 uses the selected loss ratio as displayed (61.9%).
    ind_sel = loss_ratio_indication(years, 0.113, 0.170, 0.05, selected_loss_ratio=0.619)
    assert r(ind_sel.indicated_change, 3) == -0.062
    assert r(ind.indicated_change, 3) == -0.062


def test_credibility_and_complement():
    z = square_root_credibility(3_612, 1_082)
    assert z == 1.0
    comp = trended_present_rates_complement(0.132, 0.05, 0.005, 0.02, 1.0)
    assert r(comp, 3) == 0.062
