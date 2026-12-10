"""Golden tests: W&M Basic Ratemaking 5th ed., chapter 14 (implementation):
expense fees, base rate derivation, capping and transition, bureau / competitor rates.
Appendix D's company exhibit (loss cost multiplier) is checked through ``bureau``."""
import pytest

from conftest import shown
from ferguson_ratemaking.base_rate import (
    approximated_average_differential, base_rate_from_average_differential, base_rate_from_seed,
    base_rate_no_differential_change, expense_fee, fixed_expense_from_ratio, rerate_offbalance,
    target_average_premium,
)
from ferguson_ratemaking.bureau import (
    company_rate_change, competitor_fee_adjustment, competitor_vplr_adjustment, expense_and_profit_multiplier,
    loss_cost_multiplier,
)
from ferguson_ratemaking.capping import cap_level_change, capped_changes_exact, level_changes, transition_schedule
from ferguson_ratemaking.rating_plan import Add, Attribute, Base, Constant, Lookup, Multiply, OneMinus, RatingPlan, rate_book
from ferguson_ratemaking.rounding import round_half_up as r


def test_tables_14_2_14_3_expense_fee():
    assert expense_fee(20.00, 0.15, 0.05) == pytest.approx(25.00)
    assert expense_fee(fixed_expense_from_ratio(0.08, 250.00), 0.15, 0.05) == pytest.approx(25.00)


def test_ch14_base_rate_with_flat_premium_and_no_differential_change():
    # Flat premium 10% of average and unchanged: a 5% overall change needs +5.56% on the base rate.
    assert shown(base_rate_no_differential_change(1.0, 100.0, 105.0, 10.0, 10.0) - 1, 0.0556, 4)


# Table 14.4: (exposures, R1, R2, D1, D2)
TABLE_14_4 = [
    (10_000, 1, "A", "Y", "Y"), (7_500, 2, "A", "Y", "Y"), (3_000, 3, "A", "Y", "Y"),
    (9_000, 1, "B", "Y", "Y"), (20_000, 2, "B", "Y", "Y"), (5_000, 3, "B", "Y", "Y"),
    (1_875, 1, "C", "Y", "Y"), (5_000, 2, "C", "Y", "Y"), (2_000, 3, "C", "Y", "Y"),
    (3_500, 1, "A", "N", "Y"), (7_500, 2, "A", "N", "Y"), (3_500, 3, "A", "N", "Y"),
    (15_000, 1, "B", "N", "Y"), (36_000, 2, "B", "N", "Y"), (9_000, 3, "B", "N", "Y"),
    (3_750, 1, "C", "N", "Y"), (10_000, 2, "C", "N", "Y"), (2_000, 3, "C", "N", "Y"),
    (3_500, 1, "A", "Y", "N"), (7_500, 2, "A", "Y", "N"), (3_500, 3, "A", "Y", "N"),
    (15_000, 1, "B", "Y", "N"), (36_000, 2, "B", "Y", "N"), (9_000, 3, "B", "Y", "N"),
    (3_750, 1, "C", "Y", "N"), (10_000, 2, "C", "Y", "N"), (5_000, 3, "C", "Y", "N"),
    (48_000, 1, "A", "N", "N"), (112_500, 2, "A", "N", "N"), (25_000, 3, "A", "N", "N"),
    (11_000, 1, "B", "N", "N"), (250_000, 2, "B", "N", "N"), (65_000, 3, "B", "N", "N"),
    (28_125, 1, "C", "N", "N"), (68_000, 2, "C", "N", "N"), (15_000, 3, "C", "N", "N"),
]
PRINTED_14_4 = [
    1_991_500.00, 1_638_750.00, 800_625.00, 1_713_982.50, 4_176_500.00, 1_273_960.00, 471_365.63, 1_382_750.00,
    678_875.00, 730_887.50, 1_719_375.00, 981_093.75, 2_994_667.50, 7_885_350.00, 2_407_873.50, 989_896.88,
    2_905_250.00, 713_834.00, 730_887.50, 1_719_375.00, 981_093.75, 2_994_667.50, 7_885_350.00, 2_407_873.50,
    989_896.88, 2_905_250.00, 1_784_585.00, 10_488_000.00, 27_000_000.00, 7_343_750.00, 2_297_075.00,
    57_312_500.00, 18_220_312.50, 7_777_968.75, 20_706_000.00, 5_615_625.00,
]
BOOK = [dict(exposures=x, r1=a, r2=b, d1=c, d2=d) for x, a, b, c, d in TABLE_14_4]


def plan(base, r1, r2, d1, d2, fee=25.0):
    """[[B x R1 x R2 x (1 - D1 - D2)] + A] x X, full precision (Table 14.4 does not round)."""
    return RatingPlan("W&M ch. 14 example", (
        Base(Constant("base rate", base)),
        Multiply(Lookup("R1", ("r1",), dict(zip((1, 2, 3), r1)))),
        Multiply(Lookup("R2", ("r2",), dict(zip("ABC", r2)))),
        OneMinus((Lookup("D1", ("d1",), {"Y": d1, "N": 0.0}), Lookup("D2", ("d2",), {"Y": d2, "N": 0.0}))),
        Add(Constant("expense fee", fee)),
        Multiply(Attribute("exposures", "exposures")),
    ), step_decimals=None, final_decimals=None)


PROPOSED = dict(r1=(0.90, 1.00, 1.25), r2=(1.00, 0.95, 1.30), d1=0.05, d2=0.05)
CURRENT = dict(r1=(0.80, 1.00, 1.20), r2=(1.00, 1.05, 1.20), d1=0.05, d2=0.10)


def test_tables_14_4_14_5_extension_of_exposures():
    seed = plan(215.0, **PROPOSED)
    rows = rate_book(seed, BOOK)
    mismatched = [i for i, (a, b) in enumerate(zip(rows, PRINTED_14_4)) if abs(a - b) > 0.0051]
    # 7 of the 36 printed rows do not follow the table's own formula, by $21.50 to $161.25
    # (row 6: 5,000 x (215 x 1.25 x 0.95 x 0.90 + 25) = $1,273,906.25, printed $1,273,960.00).
    # Every other row matches to the cent; the average premium and base rate are unaffected.
    assert mismatched == [5, 12, 14, 17, 21, 23, 26]
    assert r(sum(PRINTED_14_4), 2) == 214_616_746.64  # printed total 746.63
    assert sum(rows) / sum(PRINTED_14_4) - 1 == pytest.approx(0, abs=2e-6)
    exposures = sum(b["exposures"] for b in BOOK)
    assert exposures == 869_500
    avg = sum(rows) / exposures
    assert shown(avg, 246.83, 2)
    assert shown(base_rate_from_seed(215.0, avg, 250.00, 25.00), 218.07, 2)
    # Table 14.6: same answer from the loss ratio method's target change.
    assert shown(base_rate_from_seed(215.0, avg, target_average_premium(242.13, 0.0325), 25.00), 218.07, 2)


def test_table_14_7_approximated_average_differential():
    x_r1, x_r2 = [152_500, 570_000, 147_000], [235_000, 480_000, 154_500]
    x_d1, x_d2 = [156_625, 712_875], [153_625, 715_875]
    s = approximated_average_differential(
        [(PROPOSED["r1"], x_r1), (PROPOSED["r2"], x_r2)], [([0.05, 0.0], x_d1), ([0.05, 0.0], x_d2)])
    assert shown(s, 1.0323, 4)
    assert shown(base_rate_from_average_differential(250.00, 25.00, s), 217.96, 2)


def test_exact_rerate_offbalance_matches_extension_of_exposures():
    # Current plan at $210 against the proposed plan, target +3.25% on the re-rated book.
    cur, prop = plan(210.0, **CURRENT), plan(210.0, **PROPOSED)
    res = rerate_offbalance(cur, prop, BOOK, 0.0325)
    exposures = sum(b["exposures"] for b in BOOK)
    assert res.proposed_total == pytest.approx(res.target_total, abs=0.01)
    seed_avg = res.proposed_total_before_offset / exposures
    target_avg = res.target_total / exposures
    assert 210.0 * res.base_factor == pytest.approx(base_rate_from_seed(210.0, seed_avg, target_avg, 25.0), rel=1e-9)


# Tables 14.10-14.13: overall +15%, no level's change above +20%
PREMIUM = [138_000, 659_000, 203_000]
CURRENT_REL = [0.80, 1.00, 1.20]


def test_table_14_10_before_capping():
    lc = level_changes(PREMIUM, CURRENT_REL, [0.90, 1.00, 1.25], 0.15, decimals=4)
    assert [r(x, 4) for x in lc.relativity_change] == [0.1250, 0.0, 0.0417]
    assert shown(lc.average_relativity_change, 0.0257, 4) and shown(lc.offbalance, 0.9749, 4)
    assert [r(x, 4) for x in lc.total_change] == [0.2613, 0.1211, 0.1679]
    assert [r(x, 0) for x in lc.proposed_premium] == [174_059, 738_805, 237_084]


def test_table_14_11_cap_non_base_level():
    c = cap_level_change(PREMIUM, CURRENT_REL, [0.90, 1.00, 1.25], 0.15, 0.20, base_index=1, decimals=4)
    assert r(c.shortfall, 0) == 8_459
    assert shown(c.base_adjustment, 1.0087, 4)
    assert shown(c.final_relativities[0] * c.base_adjustment, 0.8563, 4)  # relativity that meets the cap
    assert shown(c.final_relativities[0], 0.8489, 4)
    assert c.final_relativities[1:] == (1.00, 1.25)


def test_tables_14_12_14_13_cap_base_level():
    c = cap_level_change(PREMIUM, CURRENT_REL, [0.65, 1.00, 1.05], 0.15, 0.20, base_index=1, decimals=4)
    lc = c.uncapped
    assert [r(x, 4) for x in lc.total_change] == [-0.0151, 0.2122, 0.0607]
    assert shown(lc.offbalance, 1.0541, 4)
    assert r(c.shortfall, 0) == 8_040
    assert shown(c.base_adjustment, 0.9899, 4)
    assert shown(c.relativity_adjustment[0], 1.0333, 4)
    assert [r(x, 4) for x in c.final_relativities] == [0.6716, 1.0000, 1.0850]


def test_exact_capping_hits_cap_and_target():
    lc = level_changes(PREMIUM, CURRENT_REL, [0.90, 1.00, 1.25], 0.15)
    changes, k = capped_changes_exact(PREMIUM, lc.total_change, 0.15, cap=0.20)
    assert changes[0] == pytest.approx(0.20)
    total = sum(p * (1 + c) for p, c in zip(PREMIUM, changes))
    assert total == pytest.approx(1_150_000, abs=0.01)
    assert shown(k, 1.0087, 4)  # same base adjustment as W&M's one-pass method


def test_ch14_premium_transition_rule():
    steps = transition_schedule(0.20, max_increase=0.15)
    assert steps[0] == 0.15 and shown(steps[1], 0.043, 3)


def test_ch14_competitor_adjustments():
    assert 25.00 * competitor_fee_adjustment(-0.10) == pytest.approx(22.50)
    assert shown(competitor_vplr_adjustment(0.15, 0.05, 0.20, 0.05), 1.067, 3)


def test_appendix_d_company_exhibit_via_loss_cost_multiplier():
    mult = r(expense_and_profit_multiplier(0.30), 3)
    assert mult == 1.429
    lcm = r(mult * (1 - 0.05), 3)
    assert lcm == 1.358
    assert shown(loss_cost_multiplier(0.30, 0.0, -0.05), 1.357, 3)  # full precision: 0.95 / 0.70
    assert shown(company_rate_change(0.108, lcm, 1.400), 0.075, 3)
