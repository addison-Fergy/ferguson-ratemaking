"""Golden tests: W&M Basic Ratemaking 5th ed., Chapter 6 (Losses and LAE), pp. 96-123."""
import pytest

from conftest import shown
from ferguson_ratemaking.rounding import round_half_up
from ferguson_ratemaking.development import (
    Triangle,
    age_to_ultimate,
    chain_ladder_ultimates,
    geometric_average,
    simple_average,
    volume_weighted_average,
)
from ferguson_ratemaking.losses import excess_loss_factor, ulae_ratio
from ferguson_ratemaking.trend import (
    average_accident_date_accident_year,
    average_accident_date_future,
    combine_frequency_severity,
    exponential_fit,
)

# Table 6.3 Excess Loss Procedure, AY 1996-2010, threshold $1,000,000
T63_REPORTED = [118369707, 117938146, 119887865, 118488983, 122329298, 120157205, 123633881, 124854827,
                125492840, 127430355, 123245269, 123466498, 129241078, 123302570, 123408837]
T63_COUNTS = [5, 1, 3, 0, 7, 3, 0, 1, 0, 6, 3, 0, 10, 0, 3]
T63_GROUND_UP = [6232939, 1300000, 3923023, 0, 12938382, 3824311, 0, 3000000, 0, 13466986, 4642423, 0,
                 17038332, 0, 4351805]


def test_table_6_3_excess_loss_factor():
    r = excess_loss_factor(T63_REPORTED, T63_COUNTS, T63_GROUND_UP, 1_000_000)
    assert r.excess_by_year[0] == 1_232_939
    assert r.non_excess_by_year[0] == 117_136_768
    assert sum(r.excess_by_year) == 28_718_201
    assert sum(r.non_excess_by_year) == 1_812_529_158
    assert shown(r.factor, 1.016, 3)


# Table 6.11 reported losses ($000s), ages 15..75 months
T611 = Triangle(
    ages=(15, 27, 39, 51, 63, 75),
    rows={
        2002: (1000, 1500, 1925, 2145, 2190, 2188),
        2003: (1030, 1584, 2020, 2209, 2240),
        2004: (1061, 1560, 2070, 2276),
        2005: (1093, 1651, 2125),
        2006: (1126, 1662),
        2007: (1159,),
    },
)


def test_table_6_12_link_ratios_and_averages():
    lr = T611.link_ratios()
    assert [round(x, 2) for x in lr[2002]] == [1.50, 1.28, 1.11, 1.02, 1.00]
    assert round(lr[2004][0], 2) == 1.47
    # The exhibit averages the link ratios as displayed (two places): 27-39 is 1.30
    # that way and 1.29 at full precision. Rounding is an explicit convention.
    assert [round_half_up(simple_average(T611, j, decimals=2), 2) for j in range(5)] == [1.50, 1.30, 1.10, 1.02, 1.00]
    assert round(simple_average(T611, 1), 2) == 1.29
    assert [round_half_up(geometric_average(T611, j, decimals=2), 2) for j in range(5)] == [1.50, 1.29, 1.10, 1.01, 1.00]
    assert [round(volume_weighted_average(T611, j), 2) for j in range(5)] == [1.50, 1.29, 1.10, 1.02, 1.00]


def test_table_6_13_ultimates():
    selected = [1.50, 1.30, 1.10, 1.02, 1.00]  # selections in Table 6.12
    cdfs = age_to_ultimate(selected)  # tail 1.00: ultimate at 75 months
    # The exhibit displays and applies CDFs rounded to two places.
    cdfs_shown = [round(c, 2) for c in cdfs]
    assert cdfs_shown == [2.19, 1.46, 1.12, 1.02, 1.00, 1.00]
    rows = chain_ladder_ultimates(T611, cdfs_shown)
    assert [round(r.ultimate) for r in rows] == [2188, 2240, 2322, 2380, 2427, 2538]
    assert sum(round(r.ultimate) for r in rows) == 14_095  # total of displayed rows


# Table 6.14 (also Appendix A, Loss Trend - 1): 4-quarter rolling totals
EXPOSURE = [131911, 132700, 133602, 135079, 137384, 138983, 140396, 140997, 140378, 139682,
            138982, 138984, 139155, 139618, 139996, 140141, 140754, 141534, 141800, 142986]
COUNTS = [7745, 7785, 7917, 7928, 7997, 8037, 7939, 7831, 7748, 7719,
          7730, 7790, 7782, 7741, 7720, 7691, 7735, 7769, 7755, 7778]
LOSSES = [8220899, 8381016, 8594389, 8705108, 8816379, 8901163, 8873491, 8799730, 8736859, 8676220,
          8629925, 8642835, 8602105, 8535327, 8466272, 8412159, 8513679, 8614224, 8702135, 8761588]
# (points, frequency, severity, pure premium) annual exponential trends as printed
T614_FITS = [(20, -0.017, 0.005, -0.012), (16, -0.013, -0.001, -0.014), (12, -0.007, -0.002, -0.009),
             (8, -0.012, 0.012, -0.001), (6, -0.009, 0.025, 0.016), (4, -0.015, 0.033, 0.019)]


@pytest.mark.parametrize("n,freq,sev,pp", T614_FITS)
def test_table_6_14_exponential_fits(n, freq, sev, pp):
    # The textbook fits the values as displayed: frequency to 4 places, severity
    # and pure premium to cents. Fitting unrounded frequency misses the 8 and 4
    # point fits by up to 0.15 points (see test below).
    f = [round(c / e, 4) for c, e in zip(COUNTS, EXPOSURE)]
    s = [round(l / c, 2) for l, c in zip(LOSSES, COUNTS)]
    p = [round(l / e, 2) for l, e in zip(LOSSES, EXPOSURE)]
    assert shown(exponential_fit(f, last_n=n).annual_change, freq, 3)
    assert shown(exponential_fit(s, last_n=n).annual_change, sev, 3)
    assert shown(exponential_fit(p, last_n=n).annual_change, pp, 3)


def test_unrounded_frequency_fit_differs_from_exhibit():
    f = [c / e for c, e in zip(COUNTS, EXPOSURE)]
    assert round(exponential_fit(f, last_n=4).annual_change, 3) == -0.014  # exhibit shows -1.5%


def test_combined_pure_premium_trend_p111():
    assert combine_frequency_severity(-0.01, 0.02) == pytest.approx(0.0098)  # "+1%" as printed


def test_loss_trend_periods_pp_115_116():
    # AY2011, annual policies, effective 1/1/2015, one year in effect: 4.5 years
    assert average_accident_date_future(2015.0, 1.0) - average_accident_date_accident_year(2011) == pytest.approx(4.5)
    # six-month policies: 4.25 years
    assert average_accident_date_future(2015.0, 0.5) - average_accident_date_accident_year(2011) == pytest.approx(4.25)


def test_table_6_23_ulae_ratio():
    r = ulae_ratio([913467, 1068918, 1234240], [144026, 154170, 185968])
    assert [round(x, 3) for x in r.by_year] == [0.158, 0.144, 0.151]
    assert shown(1 + r.total, 1.151, 3)
