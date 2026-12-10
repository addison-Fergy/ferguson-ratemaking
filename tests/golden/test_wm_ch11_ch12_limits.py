"""Golden tests: W&M Basic Ratemaking 5th ed., chapter 11 (special classification)
and chapter 12 excess-layer complements of credibility."""
import math

import pytest

from conftest import shown
from ferguson_ratemaking.limits import (
    coinsurance, deductible_relativity, excess_complement_ilf, excess_complement_limits,
    excess_complement_lower_limits, increased_limit_factor, las_from_censored, las_from_distribution,
    ler_between, loss_elimination_ratio, limited_average_severity, rate_per_unit_of_insurance,
)
from ferguson_ratemaking.rounding import round_half_up as r

K = 1_000.0
# Table 11.3: (claims, ground-up losses, lower, upper)
UNCENSORED = [(2_324, 117_629_223, 0, 100 * K), (1_923, 307_599_929, 100 * K, 250 * K),
              (680, 222_793_514, 250 * K, 500 * K), (73, 43_047_470, 500 * K, 1_000 * K)]


def test_ch11_ilf_from_uncensored_losses():
    las100 = limited_average_severity(UNCENSORED, 100 * K)
    las250 = limited_average_severity(UNCENSORED, 250 * K)
    assert r(las100, 0) == 77_046 and r(las250, 0) == 122_696
    assert r(increased_limit_factor(las250, las100), 2) == 1.59


def test_table_11_6_las_from_censored_losses():
    by_limit = {
        100 * K: [(2_019, 156_657_898, 0, 100 * K)],
        250 * K: [(690, 34_903_214, 0, 100 * K), (773, 142_767_479, 100 * K, 250 * K)],
        500 * K: [(712, 35_768_111, 0, 100 * K), (574, 90_009_422, 100 * K, 250 * K),
                  (232, 81_092_725, 250 * K, 500 * K)],
    }
    las, layers = las_from_censored(by_limit, [100 * K, 250 * K, 500 * K], decimals=0)
    assert las == [77_046, 121_621, 136_834]  # W&M adds layer contributions rounded to the dollar
    full, _ = las_from_censored(by_limit, [100 * K, 250 * K, 500 * K])
    assert [r(x, 0) for x in full] == [77_046, 121_620, 136_833]
    l2 = layers[1]
    assert r(l2.losses_in_layer, 0) == 132_876_901
    assert (l2.claims_in_layer, l2.claims_eligible) == (1_579, 2_981)
    assert r(l2.layer_severity, 0) == 84_153 and r(l2.contribution, 0) == 44_575
    assert r(layers[2].contribution, 0) == 15_213


def test_fitted_las_matches_closed_form():
    # Exponential with mean 10,000: LAS(H) = 10,000 x (1 - exp(-H / 10,000)).
    s = lambda x: math.exp(-x / 10_000)
    assert las_from_distribution(s, 25_000) == pytest.approx(10_000 * (1 - math.exp(-2.5)), rel=1e-9)


# Table 11.7: homeowners ground-up losses
HO_LOSSES = [(3_200, 240_365, 0, 100), (1_225, 207_588, 100, 250), (1_187, 463_954, 250, 500),
             (1_845, 1_551_938, 500, 1_000), (2_543, 11_140_545, 1_000, None)]


def test_table_11_8_loss_elimination_ratio():
    ler = loss_elimination_ratio(HO_LOSSES, 250)
    assert shown(ler, 0.135, 3)
    assert r(ler * 13_604_390, 0) == 1_841_703
    assert shown(deductible_relativity(ler), 0.865, 3)


def test_table_11_9_ler_from_net_losses():
    at_250 = [588_134, 1_176_269, 2_940_672]  # full coverage, $100, $250 policies restated to $250
    at_500 = [524_924, 1_049_848, 2_624_621]
    assert sum(at_250) == 4_705_075
    assert shown(ler_between(at_250, at_500), 0.107, 3)


ILF = {100 * K: 1.00, 250 * K: 1.75, 500 * K: 2.50, 750 * K: 3.00, 1_000 * K: 3.40}  # Table 12.6


def test_ch12_excess_complements():
    assert r(excess_complement_ilf(2_000_000, ILF[500 * K], ILF[750 * K]), 0) == 400_000
    assert r(excess_complement_lower_limits(1_500_000, ILF[250 * K], ILF[500 * K], ILF[750 * K]), 0) == 428_571
    limits = list(ILF)
    c, shares = excess_complement_limits([1_000_000, 500_000, 200_000, 200_000, 75_000], list(ILF.values()), limits,
                                         0.60, 500 * K, ILF[500 * K], ILF[750 * K], 750 * K)
    assert [r(s, 3) for s in shares] == [0.0, 0.0, 0.0, 0.167, 0.147]
    # Table 12.7 multiplies the displayed 16.7% and 14.7%: 20,040 + 6,615 = 26,655.
    assert r(120_000 * r(shares[3], 3) + 45_000 * r(shares[4], 3), 0) == 26_655
    assert c == pytest.approx(20_000 + 6_617.6, abs=1)


def test_tables_11_12_to_11_14_insurance_to_value():
    mids = [12.5 + 25 * i for i in range(10)]  # $000s, uniform losses on a $250K home
    assert r(rate_per_unit_of_insurance(0.01, mids, [0.10] * 10, 250), 2) == 5.00
    assert r(rate_per_unit_of_insurance(0.01, mids[:8], [0.125] * 8, 200), 2) == 5.00
    assert r(rate_per_unit_of_insurance(0.01, mids, [0.10] * 10, 200), 2) == 6.00  # underinsured


def test_ch11_coinsurance_examples():
    for loss, indemnity, penalty in [(200_000, 150_000, 50_000), (300_000, 225_000, 75_000),
                                     (350_000, 262_500, 37_500), (450_000, 300_000, 0)]:
        a, i, e = coinsurance(loss, 300_000, 500_000, 0.80)
        assert a == 0.75 and i == indemnity and e == penalty
