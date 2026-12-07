"""Property and consistency tests that do not depend on textbook numbers."""
import pytest

from ferguson_ratemaking.exposure import Policy, earned, in_force, unearned, written
from ferguson_ratemaking.onlevel import RateChange, parallelogram_onlevel_factor, rate_level_indices
from ferguson_ratemaking.indication import loss_ratio_indicated_change, pure_premium_indicated_rate
from ferguson_ratemaking.rounding import round_half_up


def test_written_earned_unearned_annual_policy():
    p = [Policy(effective=2024.25, term=1.0, premium=1200.0)]
    assert written(p, 2024, 2025) == 1200.0
    assert earned(p, 2024, 2025) == pytest.approx(900.0)
    assert earned(p, 2025, 2026) == pytest.approx(300.0)
    assert unearned(p, 2025.0) == pytest.approx(300.0)
    assert in_force(p, 2025.0) == 1.0


def test_no_rate_changes_means_factor_one():
    r = parallelogram_onlevel_factor([], 2020, 2021)
    assert r.factor == 1.0


def _book(changes, term, start=2018.0, end=2023.0, per_year=1200):
    """Uniformly written book: one policy per step, priced at the rate in force on its effective date."""
    levels = rate_level_indices(changes)
    step = 1.0 / per_year
    pols, t = [], start
    while t < end:
        idx = [l.index for l in levels if l.start <= t][-1]
        pols.append(Policy(effective=t, term=term, premium=100.0 * idx))
        t += step
    return pols, levels[-1].index


@pytest.mark.parametrize("term", [1.0, 0.5])
def test_parallelogram_matches_extension_of_exposures_on_uniform_book(term):
    """Under its own assumption (uniform writing, uniform changes), the parallelogram
    method must agree with re-rating every policy (extension of exposures)."""
    changes = [RateChange(2019.5, 0.05), RateChange(2020.0, 0.10), RateChange(2021.25, -0.01)]
    pols, current = _book(changes, term)
    for year in (2020, 2021, 2022):
        actual_ep = earned(pols, year, year + 1)
        rerated = [Policy(p.effective, p.term, 100.0 * current) for p in pols]
        ep_at_current = earned(rerated, year, year + 1)
        r = parallelogram_onlevel_factor(changes, year, year + 1, term=term)
        assert actual_ep * r.factor == pytest.approx(ep_at_current, rel=2e-3)


def test_loss_ratio_and_pure_premium_methods_agree():
    """W&M ch. 8: the two methods are equivalent with consistent inputs."""
    exposures, current_avg_premium = 1000.0, 500.0
    loss_and_lae, fixed_per_exposure, v, q = 330_000.0, 25.0, 0.25, 0.05
    lr = loss_and_lae / (exposures * current_avg_premium)
    f = fixed_per_exposure / current_avg_premium
    change_lr = loss_ratio_indicated_change(lr, f, v, q)
    rate_pp = pure_premium_indicated_rate(loss_and_lae / exposures, fixed_per_exposure, v, q)
    assert rate_pp / current_avg_premium - 1 == pytest.approx(change_lr)


def test_round_half_up_matches_exhibits():
    assert round(1.295, 2) == 1.29  # Python's banker's/binary rounding
    assert round_half_up(1.295, 2) == 1.30
    assert round_half_up(0.75 * 0.95 + 0.25 * 1.045, 4) == 0.9738
    assert round_half_up(-0.0615, 3) == -0.062
