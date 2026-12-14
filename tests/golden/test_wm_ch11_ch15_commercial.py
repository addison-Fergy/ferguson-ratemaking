"""Golden tests: W&M Basic Ratemaking 5th ed., size-of-risk factors (ch. 11) and
commercial individual risk rating (ch. 15)."""
import pytest

from conftest import shown
from ferguson_ratemaking.commercial import (
    credibility_experience_mod, experience_credit_debit, large_deductible_premium, loss_constant, premium_discount,
    schedule_rating_factor, split_experience_mod, split_losses,
)
from ferguson_ratemaking.rounding import round_half_up as r


def test_table_11_10_premium_discount():
    total, layers = premium_discount(400_000, [0, 5_000, 100_000, 500_000], [0.33, 0.28, 0.23, 0.18], 0.08)
    assert [l.premium_in_layer for l in layers] == [5_000, 95_000, 300_000, 0]
    assert [r(l.discount_pct, 3) for l in layers] == [0.0, 0.054, 0.109, 0.163]
    # The exhibit multiplies the displayed 5.4% and 10.9%: $5,130 + $32,700 = $37,830.
    assert sum(l.premium_in_layer * r(l.discount_pct, 3) for l in layers) == pytest.approx(37_830)
    assert r(total, 0) == 37_772  # full precision (5.43% and 10.87%)


def test_table_11_11_loss_constant():
    assert shown(loss_constant(1_000, 1_000_000, 750_000, 0.70), 71.43, 2)
    assert loss_constant(1_000, 5_000_000, 3_500_000, 0.70) == 0.0


def test_table_15_2_iso_experience_rating():
    aer = r((141_500 + 58_762) / 181_366, 3)
    assert aer == 1.104
    assert shown(experience_credit_debit(aer, 0.888, 0.44), 0.107, 3)


def test_tables_15_3_detrend_and_unreported():
    # Detrend factor for the 7/1/08 policy period: two years at 4.5%.
    assert shown(1 / 1.045 ** 2, 0.916, 3)
    assert r(18_850 * 0.916, 0) == 17_267
    assert r(17_267 * 0.888 * 0.639, 0) == 9_798


def test_tables_15_4_15_5_ncci_split_mod():
    losses = [15_000, 100_000, 25_000, 45_000, 50_000, 10_000, 20_000, 55_000]
    primary, excess = split_losses(losses, 5_000)
    assert (primary, excess) == (40_000, 280_000)
    expected = [r(p / 100 * 3.52, 0) for p in (1_956_000, 2_128_000, 2_317_000)]
    assert expected == [68_851, 74_906, 81_558]
    ep = [r(e * 0.24, 0) for e in expected]
    assert ep == [16_524, 17_977, 19_574]
    e_primary, e_excess = sum(ep), sum(expected) - sum(ep)
    assert (e_primary, e_excess) == (54_075, 171_240)
    m = split_experience_mod(primary, excess, e_primary, e_excess, ballast=30_000, weight=0.25)
    assert shown(m, 1.051, 3)
    # Same mod in the Zp / Ze form: Zp = E / (E + B), Ze = w x Zp.
    e = e_primary + e_excess
    zp = e / (e + 30_000)
    assert credibility_experience_mod(primary, excess, e_primary, e_excess, zp, 0.25 * zp) == pytest.approx(m)


def test_schedule_rating_caps():
    assert schedule_rating_factor([-0.10, 0.0, 0.0, -0.025, -0.05, 0.0], 0.25) == pytest.approx(0.825)  # Table 2.28
    assert schedule_rating_factor([0.0, 0.25, 0.25], 0.25) == pytest.approx(1.25)  # Table 2.22
    ranges = [(-0.10, 0.10), (-0.15, 0.15), (-0.05, 0.05), (-0.15, 0.15), (-0.15, 0.15)]  # Table 15.6
    assert schedule_rating_factor([-0.10, -0.15, -0.05, -0.15, -0.15], 0.25, ranges) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        schedule_rating_factor([0.12, 0, 0, 0, 0], 0.25, ranges)


def test_tables_15_14_to_15_16_large_deductible():
    res = large_deductible_premium(1_000_000, ler=0.95, alae_ratio=0.11, fixed_expense=50_000, processing_pct=0.04,
                                   credit_risk_pct=0.01, risk_margin_pct=0.10, variable_expense=0.13, profit=0.02)
    assert (r(res.losses_above, 0), r(res.alae, 0), r(res.processing, 0), r(res.credit_risk, 0),
            r(res.risk_margin, 0)) == (50_000, 110_000, 38_000, 9_500, 5_000)
    assert r(res.premium, 0) == 308_824


def test_wm_table_15_17_retrospective_premium():
    from ferguson_ratemaking.commercial import retrospective_premium

    r = retrospective_premium(769_231, 153_000, 0.20, 0.65, 1.10, 0.42, 0.03, 1.03, 0.60, 1.40, decimals=0)
    assert round(r.basic_premium) == 318_346
    assert round(r.converted_losses) == 168_300
    assert round(r.uncapped) == 501_245
    assert (round(r.minimum), round(r.maximum)) == (461_539, 1_076_923)
    assert round(r.premium) == 501_245
    capped = retrospective_premium(769_231, 900_000, 0.20, 0.65, 1.10, 0.42, 0.03, 1.03, 0.60, 1.40)
    assert capped.premium == capped.maximum
