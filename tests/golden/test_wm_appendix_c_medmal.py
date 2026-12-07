"""Golden tests: W&M Basic Ratemaking 5th ed., Appendix C (Medical Malpractice).

Long-tailed line: paid and reported chain ladder with volume-weighted
averages, claim count development, Bornhuetter-Ferguson for immature years,
a combined "net trend" on losses to premium, and an all-variable expense
ratio. Annual policies, average loss date of the new rates 5/1/2017.
"""
import pytest

from conftest import shown
from ferguson_ratemaking.credibility import square_root_credibility
from ferguson_ratemaking.development import (
    Triangle,
    age_to_ultimate,
    bornhuetter_ferguson_ultimate,
    chain_ladder_ultimates,
    volume_weighted_average,
)
from ferguson_ratemaking.indication import loss_ratio_indicated_change
from ferguson_ratemaking.onlevel import RateChange, parallelogram_onlevel_factor
from ferguson_ratemaking.rounding import round_half_up as r
from ferguson_ratemaking.trend import combine_frequency_severity, exponential_fit, trend_factor

AGES = (21, 33, 45, 57, 69, 81, 93, 105, 117, 129)

# ---- Current Rate Level (C-8, C-9) -------------------------------------------
CHANGES = [RateChange(2011.75, -0.076), RateChange(2014 + 2 / 12, 0.146), RateChange(2015.5, 0.136)]
CRL = {2005: 1.2029, 2010: 1.2029, 2011: 1.2058, 2012: 1.2724, 2013: 1.3018, 2014: 1.2391, 2015: 1.1190}


def test_current_rate_level_factors():
    for y, shown_f in CRL.items():
        res = parallelogram_onlevel_factor(CHANGES, y, y + 1, term=1.0, decimals=4)
        assert r(res.factor, 4) == shown_f, y
    res2014 = parallelogram_onlevel_factor(CHANGES, 2014, 2015, term=1.0, decimals=4)
    assert [r(p, 5) for p in res2014.portions] == [0.0, 0.65278, 0.34722, 0.0]


# ---- Loss Development (C-10 to C-12, C-15) -------------------------------------
PAID = Triangle(AGES, {
    2005: (151_700, 318_200, 2_227_400, 4_029_300, 5_727_600, 5_735_000, 5_735_000, 5_735_000, 5_735_000, 5_735_000),
    2006: (7_400, 48_100, 255_300, 543_900, 906_500, 2_608_500, 2_701_000, 2_701_000, 2_701_000),
    2007: (66_600, 255_300, 1_172_900, 3_670_400, 4_014_500, 4_092_200, 4_539_900, 4_591_700),
    2008: (18_500, 288_600, 1_594_700, 4_902_500, 7_721_900, 8_269_500, 8_524_800),
    2009: (96_200, 358_900, 1_243_200, 6_327_000, 6_878_300, 7_377_800),
    2010: (25_900, 666_000, 1_191_400, 3_799_900, 7_770_000),
    2011: (11_100, 74_000, 366_300, 7_895_800),
    2012: (40_700, 436_900, 1_029_200),
    2013: (22_200, 170_200),
    2014: (873_200,),
})
REPORTED = Triangle(AGES, {
    2005: (336_700, 688_200, 3_892_400, 6_804_300, 5_727_600, 5_735_000, 5_735_000, 5_735_000, 5_735_000, 5_735_000),
    2006: (62_900, 255_300, 643_800, 876_900, 1_147_000, 2_608_500, 2_701_000, 2_701_000, 2_701_000),
    2007: (399_600, 1_032_300, 1_690_900, 4_021_900, 4_366_000, 4_406_700, 4_576_900, 4_739_700),
    2008: (640_100, 714_100, 4_092_200, 6_885_700, 8_465_600, 8_473_000, 8_543_300),
    2009: (373_700, 1_690_900, 4_972_800, 7_215_000, 7_470_300, 7_414_800),
    2010: (118_400, 5_568_500, 7_252_000, 10_848_400, 11_673_500),
    2011: (11_100, 140_600, 4_299_400, 8_191_800),
    2012: (77_700, 1_158_500, 1_954_200),
    2013: (22_200, 3_873_900),
    2014: (1_298_700,),
})
COUNTS = Triangle(AGES, {
    2005: (33, 41, 52, 59, 63, 63, 63, 63, 63, 63),
    2006: (15, 33, 48, 48, 48, 48, 48, 48, 48),
    2007: (26, 52, 74, 85, 85, 89, 93, 96),
    2008: (37, 59, 70, 85, 85, 85, 85),
    2009: (44, 81, 85, 107, 107, 107),
    2010: (19, 44, 59, 67, 67),
    2011: (15, 44, 63, 63),
    2012: (48, 59, 67),
    2013: (33, 56),
    2014: (30,),
})


def _selected_and_cdfs(tri):
    sel = [r(volume_weighted_average(tri, j), 4) for j in range(len(AGES) - 1)]
    return sel, age_to_ultimate(sel, tail=1.0, decimals=4)


@pytest.mark.parametrize("tri,sel_shown,cdf_shown", [
    (PAID, [5.9419, 3.7123, 3.8713, 1.4188, 1.1123, 1.0384, 1.0040, 1.0, 1.0],
     [140.5057, 23.6466, 6.3698, 1.6454, 1.1597, 1.0426, 1.0040, 1.0, 1.0, 1.0]),
    (REPORTED, [7.4042, 2.5602, 1.6706, 1.0600, 1.0538, 1.0157, 1.0125, 1.0, 1.0],
     [36.3768, 4.9130, 1.9190, 1.1487, 1.0837, 1.0284, 1.0125, 1.0, 1.0, 1.0]),
    (COUNTS, [1.7370, 1.2542, 1.1397, 1.0089, 1.0103, 1.0140, 1.0147, 1.0, 1.0],
     [2.6039, 1.4991, 1.1953, 1.0488, 1.0395, 1.0289, 1.0147, 1.0, 1.0, 1.0]),
], ids=["paid", "reported", "claim counts"])
def test_volume_weighted_development(tri, sel_shown, cdf_shown):
    sel, cdfs = _selected_and_cdfs(tri)
    assert sel == sel_shown
    assert cdfs == cdf_shown


def test_chain_ladder_ultimates_sheet_6():
    _, paid_cdf = _selected_and_cdfs(PAID)
    _, rep_cdf = _selected_and_cdfs(REPORTED)
    paid_ult = {u.origin: u.ultimate for u in chain_ladder_ultimates(PAID, paid_cdf)}
    rep_ult = {u.origin: u.ultimate for u in chain_ladder_ultimates(REPORTED, rep_cdf)}
    assert round(paid_ult[2011]) == 12_991_749
    assert round(rep_ult[2013]) == 19_032_471
    assert round(paid_ult[2014]) == 122_689_577
    # 2005-2011 selection: max(reported, average of paid and reported ultimates)
    assert round(max(8_543_300, (paid_ult[2008] + rep_ult[2008]) / 2)) == 8_604_495


def test_bornhuetter_ferguson_sheet_5():
    # Expected loss ratio 83.1% (2010-2011, at 2011 rate and cost level), adjusted to each year
    expected = {2012: (14_442_449, 0.9454, 1.00), 2013: (14_834_605, 0.9240, 2.00), 2014: (18_265_093, 0.9708, 3.00)}
    reported = {2012: 1_954_200, 2013: 3_873_900, 2014: 1_298_700}
    cdf = {2012: 1.9190, 2013: 4.9130, 2014: 36.3768}
    shown_ult = {2012: 8_830_625, 2013: 17_477_114, 2014: 23_371_444}
    for y, (ep, avg_rl, years) in expected.items():
        rate_adj = avg_rl / 0.9976  # shown as 0.9477 etc., applied unrounded
        trend_adj = r(trend_factor(0.133, years), 3)
        elr = r(0.831 / rate_adj * trend_adj, 3)  # 99.4%, 115.2%, 124.2%
        # The exhibit rounds the percent unreported to 0.1% (47.9%) before applying it.
        ult = bornhuetter_ferguson_ultimate(reported[y], ep * elr, cdf[y], decimals=3)
        assert round(ult) == shown_ult[y], y


# ---- Net trend (C-17, C-18) ----------------------------------------------------
SEVERITY = [91_032, 56_271, 49_372, 100_052, 69_625, 166_764, 169_710, 78_630, 217_319, 299_634]
ADJ_FREQ = [2.92, 2.22, 4.31, 3.91, 5.87, 3.90, 3.78, 4.35, 4.35, 3.45]


def test_net_trend_fits_and_selection():
    assert shown(exponential_fit(SEVERITY, periods_per_year=1).annual_change, 0.163, 3)
    assert shown(exponential_fit(SEVERITY[-5:], periods_per_year=1).annual_change, 0.152, 3)
    assert shown(exponential_fit(ADJ_FREQ, periods_per_year=1).annual_change, 0.035, 3)
    assert shown(exponential_fit(ADJ_FREQ[-5:], periods_per_year=1).annual_change, -0.010, 3)
    assert shown(exponential_fit(SEVERITY[:7], periods_per_year=1).annual_change, 0.170, 3)
    assert shown(exponential_fit(ADJ_FREQ[:7], periods_per_year=1).annual_change, 0.082, 3)
    assert r(combine_frequency_severity(-0.01, 0.10), 3) == 0.089


def test_net_trend_factors():
    # Exhibit states periods to 2 places (6.83 = 7/1/2010 to 5/1/2017) and applies them.
    printed = {2010: 1.7902, 2011: 1.6439, 2012: 1.5095, 2013: 1.3862, 2014: 1.2729}
    for y, f in printed.items():
        period = r((2017 + 4 / 12) - (y + 0.5), 2)
        assert r(trend_factor(0.089, period), 4) == f, y


# ---- LR Indication and credibility (C-7, C-20) ---------------------------------
def test_expense_and_indication():
    ue = 0.064 + 0.026 + 0.021 + 0.212  # latest-year ratios selected
    assert r(ue, 3) == 0.323
    assert r(77_778 / 3_194_078, 3) == 0.024
    ep_crl = [17_928_820, 17_477_520, 18_376_572, 19_311_689, 22_632_277]
    proj = [20_897_900, 18_413_053, 9_495_310, 25_304_794, 29_749_511]
    lr = r(sum(proj) / sum(ep_crl), 3)
    assert lr == 1.085
    change = loss_ratio_indicated_change(lr, 0.0, 0.347, -0.05)  # all-variable; profit -5%
    assert r(change, 3) == 0.543
    z = square_root_credibility(283, 683)
    assert r(z, 3) == 0.644
    assert r(change * z + 0.185 * (1 - z), 3) == 0.416
