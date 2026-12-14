"""Golden test: a real filing's territory relativity exhibit.

Occidental Fire & Casualty Company of North Carolina (IAT), New York
homeowners, SERFF OCCD-133806017, Exhibit EXP-5 "Class & Territory
Indications", and Exhibit RT-2's sample policy premium changes.

EXP-5 method (from the exhibit and EXP-1):
  * loss ratio by territory = non-cat losses / earned premium
  * credibility = sqrt(exposures / 31,500), complement = statewide loss ratio
    (the exhibit does not print the standard; 31,500 is the only round value that
    reproduces all ten partial credibilities, which pin it to 31,499.9-31,504.2)
  * x loss adjustment (CDFs, trend) / premium adjustment (on-level, trend)
  * offset so the total equals EXP-1's total credibility-weighted LR of 54.0%
  * credibility-weight that adjusted LR against 54.0% (the printed "credibility
    weighted unadjusted loss ratio" columns are informational only)
  * indication = (adjusted LR + 9.0% reinsurance cost) / (1 - 35.3% - 12.6%) - 1
Adjustment factors are printed to two decimals, so adjusted loss ratios match
within 0.2 points. Indications match within 0.5 points: a fit of the printed
indications on the printed adjusted LRs gives a slope of 1.927, not
1 / (1 - 35.3% - 12.6%) = 1.919, so the filing's expense ratios carry more
digits than it prints. Indicated relativities match within 0.01.
"""
import pytest

from ferguson_ratemaking.capping import rerate_multiplicative
from ferguson_ratemaking.classification import loss_ratio_indications_by_level
from ferguson_ratemaking.rounding import round_half_up as r

# territory, non-cat losses, earned premium, exposures, premium adj, loss adj  | printed results:
# LR, Z, credibility-weighted LR, relativity, adjusted offset LR, indication, indicated relativity
EXP_5 = [
    ("3", 29_187_566, 62_764_850, 45_090, 1.76, 1.40, .465, 1.0000, .465, 1.00, .538, .205, 1.00),
    ("4", 36_623_736, 88_490_796, 59_085, 1.83, 1.42, .414, 1.0000, .414, .96, .468, .071, .89),
    ("5", 338_442, 669_631, 157, 1.85, 1.34, .505, .0706, .474, 1.00, .539, .209, 1.00),
    ("6", 9_645_811, 20_074_534, 11_311, 1.83, 1.40, .480, .5992, .477, 1.00, .537, .204, 1.00),
    ("7", 37_626_184, 88_123_059, 47_619, 1.85, 1.41, .427, 1.0000, .427, .97, .474, .083, .89),
    ("47", 2_709_011, 4_600_991, 2_325, 1.88, 1.42, .589, .2717, .504, 1.02, .569, .266, 1.05),
    ("48", 2_418_719, 3_543_493, 2_233, 1.90, 1.41, .683, .2662, .528, 1.04, .593, .312, 1.08),
    ("49", 14_157_065, 24_550_025, 16_099, 1.78, 1.39, .577, .7149, .547, 1.05, .622, .368, 1.13),
    ("60", 31_124_105, 63_683_324, 34_824, 1.75, 1.39, .489, 1.0000, .489, 1.01, .565, .259, 1.04),
    ("61", 35_799_878, 66_541_295, 38_403, 1.75, 1.41, .538, 1.0000, .538, 1.04, .630, .382, 1.14),
    ("62", 14_430_920, 25_729_345, 13_191, 1.71, 1.41, .561, .6471, .530, 1.04, .626, .376, 1.14),
    ("63", 7_910_537, 19_947_775, 10_335, 1.74, 1.40, .397, .5728, .429, .97, .496, .125, .93),
    ("92", 3_676_055, 7_976_396, 4_036, 1.71, 1.41, .461, .3579, .468, 1.00, .545, .219, 1.01),
    ("93", 1_060_640, 5_123_824, 1_633, 1.68, 1.42, .207, .2277, .412, .96, .475, .085, .90),
    ("All Other", 1_794_859, 2_281_381, 1_719, 1.65, 1.36, .787, .2336, .546, 1.05, .633, .390, 1.15),
]
col = lambda i: [row[i] for row in EXP_5]


@pytest.fixture(scope="module")
def res():
    return loss_ratio_indications_by_level(
        losses=col(1), premium=col(2), credibility_volume=col(3), full_credibility=31_500,
        premium_adjustment=col(4), loss_adjustment=col(5), overall_loss_ratio=0.540,
        variable_expense=0.353, profit=0.126, fixed_ratio=0.090,
        total_premium_adjustment=1.79, total_loss_adjustment=1.41,
    )


def test_exp5_loss_ratios_and_credibility_exact(res):
    assert r(res.total_loss_ratio, 3) == 0.472
    assert [r(x, 3) for x in res.loss_ratio] == col(6)
    assert [r(z, 4) for z in res.credibility] == col(7)
    assert [r(x, 3) for x in res.credibility_weighted] == col(8)
    # The printed "relativity" column is (1 + LR_i) / (1 + LR_total), not LR_i / LR_total
    # (territory 4: 1.414 / 1.472 = 0.96, where 41.4% / 47.2% = 0.88). It feeds nothing downstream.
    assert [r((1 + x) / (1 + res.total_loss_ratio), 2) for x in res.credibility_weighted] == col(9)


def test_exp5_adjusted_loss_ratios_and_indications(res):
    assert all(abs(a - e) <= 0.002 for a, e in zip(res.adjusted, col(10)))
    assert all(abs(a - e) <= 0.005 for a, e in zip(res.indication, col(11)))
    assert r(res.total_indication, 3) == 0.209  # EXP-1 prints 20.9%; EXP-5's total line shows 21.0%
    assert all(abs(a - e) <= 0.01 + 1e-9 for a, e in zip(res.indicated_relativity, col(12)))


def test_rt2_sample_policy_changes():
    # Largest % change: territory 49 base rate 567 -> 658, condition rating factor 1.075 -> 1.160.
    assert r(rerate_multiplicative(6_127, 40, [658 / 567, 1.160 / 1.075]), 0) == 7_662
    # (The "smallest change" example, territory 7, prints inputs that do not reproduce its own
    # result: (4,173 - 2,013) x 859 / 774 + 2,013 = 4,410, not 4,346. Left out.)
    # Largest $ change: territory 93 base rate 973 -> 1,080.
    assert r(rerate_multiplicative(35_318, 172, [1_080 / 973]), 0) == 39_183
