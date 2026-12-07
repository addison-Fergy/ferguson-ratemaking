"""Golden tests: W&M Basic Ratemaking 5th ed., Appendix D (Workers Compensation).

An industry loss cost filing (rating bureau style): premium is adjusted for
payroll (wage) growth and experience-mod levels, indemnity and medical losses
are developed and restated to the benefit level of the future period, ALAE and
ULAE are loaded as ratios, and the target loss ratio is 100%. A company then
converts the industry loss cost change into its own rate change with an
expense/profit multiplier and a deviation factor.

The exhibits chain 3-decimal factors and round at every step, so the tests
pass `decimals=3` where the exhibit does.
"""
from conftest import shown, within_display_unit
from ferguson_ratemaking.development import age_to_ultimate
from ferguson_ratemaking.rounding import round_half_up as r

YEARS = (2012, 2013, 2014, 2015, 2016)


def chain_backward(annual_changes: list[float], last: float = 1.0, decimals: int = 3) -> list[float]:
    """Column = [1 + change in next row] x (column in next row), rounded each step.

    `annual_changes[i]` is the change that applies *after* year i (the next
    row's change). Returns the factors oldest first, ending at `last`.
    """
    out = [last]
    for ch in reversed(annual_changes):
        out.append(r((1 + ch) * out[-1], decimals))
    return list(reversed(out))


# ---- Premium exhibit (D-6) --------------------------------------------------
LOSS_COST_PREMIUM = [3_900_972_841, 4_148_612_420, 4_334_300_493, 4_659_789_168, 4_795_461_580]
PAYROLL_CHANGE = [0.025, 0.030, 0.037, 0.042, 0.035]
EXP_MOD_HIST = [0.991, 0.985, 0.981, 0.982, 0.957]
EXP_MOD_PROJ = 0.970
PROJ_PREMIUM = [4_665_972_903, 4_845_326_599, 4_902_840_541, 5_053_925_714, 5_157_100_516]


def projected_premium():
    future = r(1.03**2 - 1, 3)  # 6.1%
    cumulative = chain_backward(PAYROLL_CHANGE[1:])
    composite = [r(c * (1 + future), 3) for c in cumulative]
    return future, cumulative, composite, [
        p * c * EXP_MOD_PROJ / m for p, c, m in zip(LOSS_COST_PREMIUM, composite, EXP_MOD_HIST)
    ]


def test_premium_exhibit():
    future, cumulative, composite, prem = projected_premium()
    assert future == 0.061
    assert cumulative == [1.152, 1.118, 1.078, 1.035, 1.000]
    assert composite == [1.222, 1.186, 1.144, 1.098, 1.061]
    assert [round(p) for p in prem] == PROJ_PREMIUM
    # The printed total adds the displayed (whole-dollar) rows.
    assert sum(round(p) for p in prem) == 24_625_166_273


# ---- Loss development (D-7, D-10) -------------------------------------------
IND_SELECTED_12_TO_252 = [1.792, 1.247, 1.100, 1.055, 1.035, 1.022, 1.013, 1.009, 1.006, 1.004,
                          1.003, 1.002, 1.001, 1.001, 1.001, 1.000, 1.001, 1.001, 1.001, 1.001]
IND_CUMULATIVE = [2.883, 1.609, 1.290, 1.173, 1.112, 1.074, 1.051, 1.038, 1.028, 1.022, 1.018,
                  1.015, 1.013, 1.012, 1.011, 1.010, 1.010, 1.009, 1.008, 1.007, 1.006]
MED_SELECTED_12_TO_252 = [1.512, 1.177, 1.095, 1.061, 1.051, 1.039, 1.033, 1.027, 1.020, 1.017,
                          1.012, 1.011, 1.008, 1.007, 1.007, 1.005, 1.005, 1.007, 1.007, 1.007]
MED_CUMULATIVE = [2.811, 1.859, 1.580, 1.443, 1.360, 1.294, 1.245, 1.205, 1.174, 1.151, 1.132,
                  1.118, 1.106, 1.097, 1.090, 1.082, 1.077, 1.071, 1.064, 1.056, 1.049]


def test_indemnity_cdfs():
    # Unlike Appendices B and C, this exhibit multiplies at full precision and
    # only rounds for display. The text extract stops at 264 months, so the
    # printed 252-to-ultimate factor stands in as the tail for earlier ages.
    cdfs = age_to_ultimate(IND_SELECTED_12_TO_252, tail=1.006)
    assert [r(x, 3) for x in cdfs] == IND_CUMULATIVE


def test_medical_cdfs():
    # Starting from the *rounded* 1.049 puts two middle ages one unit off
    # (1.131 vs 1.132, 1.089 vs 1.090); the true unrounded tail would fix it.
    cdfs = age_to_ultimate(MED_SELECTED_12_TO_252, tail=1.049)
    assert [r(x, 3) for x in cdfs][:10] == MED_CUMULATIVE[:10]
    assert within_display_unit(cdfs, MED_CUMULATIVE, 3)


# ---- Benefit level factors (D-8, D-11) --------------------------------------
def test_indemnity_benefit_factors():
    legislative = [0.0, 0.0, -0.30, 0.0, 0.0]
    wage = [0.010, 0.020, 0.020, 0.015, 0.009]
    combined = [r((1 + a) * (1 + b) - 1, 3) for a, b in zip(legislative, wage)]
    assert combined == [0.010, 0.020, -0.286, 0.015, 0.009]
    projected = r(1.01**2 - 1, 3)  # 2.0%
    factors = chain_backward(combined[1:] + [projected])[:-1]
    assert factors == [0.760, 0.745, 1.044, 1.029, 1.020]


def test_medical_benefit_factors():
    fee_schedule = [0.0, 0.0, -0.20, 0.0, 0.10]
    other_medical = [0.025, 0.020, 0.040, 0.041, 0.039]
    subject_share = [0.75, 0.75, 0.70, 0.70, 0.70]
    combined = [r(f * s + o * (1 - s), 3) for f, o, s in zip(fee_schedule, other_medical, subject_share)]
    assert combined == [0.006, 0.005, -0.128, 0.012, 0.082]
    proj_other = r(1.04**2 - 1, 3)  # 8.2%
    projected = r(0.0 * 0.70 + proj_other * 0.30, 3)
    assert projected == 0.025
    factors = chain_backward(combined[1:] + [projected])[:-1]
    assert factors == [0.983, 0.978, 1.122, 1.109, 1.025]


# ---- Loss ratios (D-9, D-12) ------------------------------------------------
IND_REPORTED = [1_678_705_592, 1_982_528_857, 1_345_482_170, 931_871_212, 668_971_913]
IND_DEV = [1.112, 1.173, 1.290, 1.609, 2.883]
IND_BEN = [0.760, 0.745, 1.044, 1.029, 1.020]
MED_REPORTED = [2_188_888_983, 1_908_889_082, 1_576_129_809, 1_449_781_011, 954_283_007]
MED_DEV = [1.360, 1.443, 1.580, 1.859, 2.811]
MED_BEN = [0.983, 0.978, 1.122, 1.109, 1.025]


def _ultimates(rep, dev, ben):
    return [a * b * c for a, b, c in zip(rep, dev, ben)]


def test_indemnity_loss_ratios():
    ult = _ultimates(IND_REPORTED, IND_DEV, IND_BEN)
    assert [round(u) for u in ult] == [1_418_707_670, 1_732_502_230, 1_812_041_567, 1_542_862_823, 1_967_218_946]
    lrs = [u / p for u, p in zip(ult, PROJ_PREMIUM)]
    assert [r(x, 3) for x in lrs] == [0.304, 0.358, 0.370, 0.305, 0.381]
    assert shown(sum(ult) / sum(PROJ_PREMIUM), 0.344, 3)


def test_medical_loss_ratios():
    ult = _ultimates(MED_REPORTED, MED_DEV, MED_BEN)
    assert [round(u) for u in ult] == [2_926_281_904, 2_693_927_353, 2_794_099_880, 2_988_913_475, 2_749_551_771]
    lrs = [u / p for u, p in zip(ult, PROJ_PREMIUM)]
    assert [r(x, 3) for x in lrs] == [0.627, 0.556, 0.570, 0.591, 0.533]
    assert shown(sum(ult) / sum(PROJ_PREMIUM), 0.575, 3)


# ---- ALAE and ULAE (D-14, D-15) ---------------------------------------------
def test_alae_ratio():
    loss_ult = [a + b for a, b in zip(_ultimates(IND_REPORTED, IND_DEV, IND_BEN),
                                       _ultimates(MED_REPORTED, MED_DEV, MED_BEN))]
    paid_alae = [350_034_124, 336_178_599, 201_330_551, 155_896_057, 93_338_368]
    alae_dev = [1.469, 1.676, 2.075, 3.102, 6.992]
    alae_ult = [a * d for a, d in zip(paid_alae, alae_dev)]
    assert [round(x) for x in alae_ult] == [514_200_128, 563_435_332, 417_760_893, 483_589_569, 652_621_869]
    assert [r(a / l, 3) for a, l in zip(alae_ult, loss_ult)] == [0.118, 0.127, 0.091, 0.107, 0.138]
    assert shown(sum(alae_ult) / sum(loss_ult), 0.116, 3)


def test_ulae_ratio():
    paid_loss = [4_306_514_977, 4_007_631_598, 3_641_833_560, 3_203_661_824, 3_034_498_823]
    paid_ulae = [288_536_503, 272_518_949, 320_481_353, 288_329_564, 273_104_894]
    assert [r(u / l, 3) for u, l in zip(paid_ulae, paid_loss)] == [0.067, 0.068, 0.088, 0.090, 0.090]
    assert shown(sum(paid_ulae) / sum(paid_loss), 0.079, 3)


# ---- Indication (D-16) and company conversion (D-5 text, D-17) --------------
def test_industry_indication():
    ind, med, alae, ulae = [0.304, 0.358, 0.370, 0.305, 0.381], [0.627, 0.556, 0.570, 0.591, 0.533], 0.116, 0.090
    by_year = [r((i + m) * (1 + alae + ulae), 3) for i, m in zip(ind, med)]
    assert by_year == [1.123, 1.102, 1.134, 1.081, 1.102]
    total = r((0.344 + 0.575) * (1 + alae + ulae), 3)
    assert total == 1.108
    assert r(total - 1.0, 3) == 0.108  # target loss ratio is 100% for a loss cost filing


def test_company_rate_change():
    expense_and_profit = 0.30
    multiplier = r(1 / (1 - expense_and_profit), 3)
    assert multiplier == 1.429
    adjusted = r(multiplier * (1 - 0.05), 3)  # -5% operational difference vs industry
    assert adjusted == 1.358
    current_deviation = 1.400
    assert r(1.108 * adjusted / current_deviation - 1, 3) == 0.075
