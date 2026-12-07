"""Golden tests: W&M Basic Ratemaking 5th ed., Chapter 5 (Premium), pp. 74-88."""
import pytest

from conftest import shown
from ferguson_ratemaking.onlevel import RateChange, parallelogram_onlevel_factor, rate_level_indices
from ferguson_ratemaking.trend import (
    average_written_date_calendar_year_earned,
    average_written_date_future,
    average_written_date_policy_year,
    trend_factor,
    two_step_premium_trend,
)

# Table 5.16: rate changes 7/1/10 +5%, 1/1/11 +10%, 4/1/12 -1%
CHANGES = [RateChange(2010.5, 0.05), RateChange(2011.0, 0.10), RateChange(2012.25, -0.01)]


def test_table_5_19_cumulative_indices():
    idx = [l.index for l in rate_level_indices(CHANGES)]
    assert [round(i, 4) for i in idx] == [1.0000, 1.0500, 1.1550, 1.1435]


def test_cy2011_annual_policies_areas_and_factor():
    r = parallelogram_onlevel_factor(CHANGES, 2011, 2012, term=1.0)
    assert [round(p, 3) for p in r.portions] == [0.125, 0.375, 0.500, 0.0]
    assert shown(r.average_index, 1.0963, 4)
    assert shown(r.factor, 1.0431, 4)


def test_cy2011_six_month_policies():
    r = parallelogram_onlevel_factor(CHANGES, 2011, 2012, term=0.5)
    assert [round(p, 3) for p in r.portions] == [0.0, 0.250, 0.750, 0.0]
    assert shown(r.average_index, 1.1288, 4)
    assert shown(r.factor, 1.0130, 4)


def test_py2012_annual_policies():
    # Exhibit convention: indices rounded to 4 places (1.1435, not 1.14345).
    r = parallelogram_onlevel_factor(CHANGES, 2012, 2013, term=1.0, basis="policy", decimals=4)
    assert [round(p, 2) for p in r.portions] == [0.0, 0.0, 0.25, 0.75]
    assert shown(r.average_index, 1.1464, 4)
    assert shown(r.factor, 0.9975, 4)


def test_one_step_premium_trend_periods_and_factor():
    # CY2011 EP, annual policies, rates effective 1/1/2013 for one year (pp. 84-86)
    to = average_written_date_future(2013.0, 1.0)
    assert to - average_written_date_calendar_year_earned(2011, 1.0) == pytest.approx(2.5)
    assert to - average_written_date_calendar_year_earned(2011, 0.5) == pytest.approx(2.25)
    assert to - average_written_date_policy_year(2011) == pytest.approx(2.0)
    assert average_written_date_future(2013.0, 2.0) - average_written_date_calendar_year_earned(2011, 1.0) == pytest.approx(3.0)
    assert shown(trend_factor(0.02, 2.5), 1.0508, 4)


def test_table_5_29_two_step_premium_trend():
    avg_ep = 1_440_788 / 1_947
    assert shown(avg_ep, 740.00, 2)
    t = two_step_premium_trend(avg_ep, 753.00, -0.01, 1.625)
    assert shown(t.current_factor, 1.0176, 4)
    assert shown(t.projected_factor, 0.9838, 4)
    assert shown(t.total_factor, 1.0011, 4)
    # The exhibit applies the factor as displayed (rounded to 4 places).
    assert round(1_440_788 * round(t.total_factor, 4)) == 1_442_373
