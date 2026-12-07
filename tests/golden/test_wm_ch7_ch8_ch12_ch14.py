"""Golden tests: W&M Basic Ratemaking 5th ed., chapters 7, 8, 12 and 14."""
import pytest

from conftest import shown
from ferguson_ratemaking.credibility import classical_full_credibility_claims, square_root_credibility
from ferguson_ratemaking.expenses import (
    ExpenseCategory,
    fixed_expense_per_exposure,
    permissible_loss_ratio,
    premium_based_projection,
)
from ferguson_ratemaking.implementation import (
    average_differential_change,
    offbalance_factor,
    proposed_base_rate,
    weighted_average,
)
from ferguson_ratemaking.indication import loss_ratio_indicated_change, pure_premium_indicated_rate


def test_table_7_4_premium_based_general_expense():
    gen = ExpenseCategory("General", [26_531_974, 28_702_771, 31_195_169],
                          [450_000_000, 490_950_000, 530_000_000], 0.75)
    assert [round(r, 3) for r in gen.ratios()] == [0.059, 0.058, 0.059]
    assert shown(gen.straight_average_ratio(), 0.059, 3)
    p = premium_based_projection([gen], {"General": 0.059})
    assert shown(p.fixed_ratio, 0.044, 3)
    assert shown(p.variable_ratio, 0.015, 3)


def test_table_7_5_exposure_based_fixed_expense():
    per_exp = fixed_expense_per_exposure([26_531_974, 28_702_771, 31_195_169], 0.75,
                                         [4_378_500, 4_665_500, 4_872_000])
    assert [round(x, 2) for x in per_exp] == [4.54, 4.61, 4.80]
    assert shown(sum(per_exp) / 3, 4.65, 2)


def test_ch8_pure_premium_example_p144():
    assert pure_premium_indicated_rate(300, 25, 0.25, 0.10) == pytest.approx(500.0)


def test_ch8_loss_ratio_example_p146():
    assert loss_ratio_indicated_change(0.65, 0.065, 0.25, 0.10) == pytest.approx(0.10)


def test_ch12_classical_standard():
    assert round(classical_full_credibility_claims(0.90, 0.05)) == 1082


def test_table_14_8_average_differential_changes():
    r1 = average_differential_change([0.80, 1.00, 1.20], [0.90, 1.00, 1.25], [152_500, 570_000, 147_000])
    r2 = average_differential_change([1.00, 1.05, 1.20], [1.00, 0.95, 1.30], [235_000, 480_000, 154_500])
    d1c = weighted_average([0.05, 0.0], [156_625, 712_875])
    d2c = weighted_average([0.10, 0.0], [153_625, 715_875])
    d1p = weighted_average([0.05, 0.0], [156_625, 712_875])
    d2p = weighted_average([0.05, 0.0], [153_625, 715_875])
    disc = (1 - d1p - d2p) / (1 - d1c - d2c)
    assert shown(r1, 1.0260, 4)
    assert shown(r2, 0.9648, 4)
    assert shown(disc, 1.0091, 4)
    total = r1 * r2 * disc
    assert shown(total, 0.9989, 4)
    assert offbalance_factor(r1, r2, disc) == pytest.approx(1 / total)


def test_table_14_9_proposed_base_rate():
    base, adj = proposed_base_rate(210.00, 242.13, 0.0325, 25.00, 25.00, 0.9989)
    assert shown(adj, 1.0374, 4)
    assert shown(base, 217.85, 2)
