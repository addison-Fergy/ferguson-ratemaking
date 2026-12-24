"""Trend statistics, trend at limits, catastrophe loads and the profit provision."""
import math

import pytest

from ferguson_ratemaking import california
from ferguson_ratemaking.catastrophe import Layer, excess_wind, layer_recovery, modeled_catastrophe, net_cost_of_reinsurance
from ferguson_ratemaking.limits import las_from_distribution
from ferguson_ratemaking.profit import implied_return, policyholder_funds, target_return_provision
from ferguson_ratemaking.trend import exponential_fit, linear_fit
from ferguson_ratemaking.trend_tests import (
    blend_indices, credibility_weighted_trend, leveraged_trend, leveraged_trend_from_severity, projection_interval, seasonality_test, t_critical, t_two_sided,
    trend_regression,
)

NOISE = (0.010, -0.014, 0.004, 0.012, -0.009, -0.003, 0.015, -0.006, 0.002, -0.011, 0.008, 0.001, -0.007, 0.013, -0.010, 0.005)
SEVERITY = [5000 * 1.05 ** (i / 4) * math.exp(e) for i, e in enumerate(NOISE)]
WINTER = (1.10, 0.97, 0.94, 0.99)
SEASONAL = [v * WINTER[i % 4] for i, v in enumerate(SEVERITY)]


# ---- regression ------------------------------------------------------------------

def test_the_plain_trend_is_the_existing_one():
    r = trend_regression(SEVERITY)
    old = exponential_fit(SEVERITY)
    assert r.annual_change == pytest.approx(old.annual_change, abs=1e-12) and r.r_squared == pytest.approx(old.r_squared, abs=1e-10)
    assert trend_regression(SEVERITY, kind="linear", last_n=8).annual_change == pytest.approx(linear_fit(SEVERITY, last_n=8).annual_change)
    assert r.interval[0] < 0.05 < r.interval[1]


def test_statistics_match_statsmodels():
    np = pytest.importorskip("numpy")
    sm = pytest.importorskip("statsmodels.api")
    from statsmodels.stats.stattools import durbin_watson
    n = len(SEASONAL)
    shift, gone = 9, 5
    keep = [i for i in range(n) if i != gone]
    x = np.array([[1, i, i % 4 == 1, i % 4 == 2, i % 4 == 3, i >= shift] for i in keep], dtype=float)
    m = sm.OLS(np.log([SEASONAL[i] for i in keep]), x).fit()
    r = trend_regression(SEASONAL, seasonal=True, level_shifts={"new law": shift}, exclude=[gone])
    assert [t.estimate for t in r.terms] == pytest.approx(m.params.tolist(), rel=1e-8)
    assert [t.standard_error for t in r.terms] == pytest.approx(m.bse.tolist(), rel=1e-8)
    assert [t.p_value for t in r.terms] == pytest.approx(m.pvalues.tolist(), rel=1e-6, abs=1e-14)
    assert r.adjusted_r_squared == pytest.approx(m.rsquared_adj) and r.durbin_watson == pytest.approx(durbin_watson(m.resid))
    low, high = m.conf_int()[1]
    assert r.interval == pytest.approx((math.exp(4 * low) - 1, math.exp(4 * high) - 1))
    plain = trend_regression(SEVERITY)
    p = sm.OLS(np.log(SEVERITY), sm.add_constant(np.arange(16.0))).fit().get_prediction([[1, 20]]).summary_frame()
    assert projection_interval(plain, 20) == pytest.approx([math.exp(p[k].iloc[0]) for k in ("obs_ci_lower", "mean", "obs_ci_upper")])


def test_t_distribution():
    # printed t table values
    for dof, value in ((1, 12.706), (5, 2.571), (10, 2.228), (30, 2.042)):
        assert round(t_critical(0.95, dof), 3) == value
    assert t_two_sided(0.0, 7) == 1.0 and t_two_sided(math.inf, 7) == 0.0


def test_seasonality():
    f, p = seasonality_test(SEASONAL)
    assert p < 0.001 and seasonality_test(SEVERITY)[1] > 0.05
    r = trend_regression(SEASONAL, seasonal=True)
    assert r.seasonal_factors == pytest.approx(WINTER, abs=0.015)
    assert abs(r.annual_change - 0.05) < 0.01
    assert r.sigma < trend_regression(SEASONAL).sigma / 2


def test_a_one_time_change_is_not_trend():
    jump = [v * (1.2 if i >= 8 else 1.0) for i, v in enumerate(SEVERITY)]
    r = trend_regression(jump, level_shifts={"reform": 8})
    assert math.exp(r.term("reform").estimate) == pytest.approx(1.2, abs=0.03) and r.term("reform").p_value < 0.001
    assert r.annual_change == pytest.approx(0.05, abs=0.02) and trend_regression(jump).annual_change > 0.10


def test_trend_outliers_and_refusals():
    odd = list(SEVERITY)
    odd[4] *= 1.3
    assert trend_regression(odd).outliers == (4,)
    assert trend_regression(odd, exclude=[4]).annual_change == pytest.approx(0.05, abs=0.01)
    with pytest.raises(ValueError, match="positive"):
        trend_regression([100, 0, 110, 120])
    with pytest.raises(ValueError, match="cannot support"):
        trend_regression([100, 105, 110, 120], seasonal=True)
    with pytest.raises(ValueError, match="not independent"):  # an event at the first point is the intercept
        trend_regression(SEVERITY, level_shifts={"start": 0})


# ---- trend at limits -------------------------------------------------------------

def test_leveraged_trend_by_hand():
    # 10% on 10, 20, 24 and 50 thousand with a 25,000 limit: 11, 22, 25 (capped) and 25; above it 1.4 and 30 against 25
    t = leveraged_trend([10_000, 20_000, 24_000, 50_000], 25_000, 0.10)
    assert t.ground_up == pytest.approx(0.10)
    assert t.limited == pytest.approx(83_000 / 79_000 - 1) and t.excess == pytest.approx(31_400 / 25_000 - 1)
    assert t.limited < t.ground_up < t.excess
    assert leveraged_trend([1000, 2000], 25_000, 0.10).excess is None


def test_leveraged_trend_from_a_curve():
    mean = 10_000.0  # exponential severity: E[min(X, L)] = mean x (1 - e^(-L / mean))
    las = lambda limit: mean * (1 - math.exp(-limit / mean))
    t = leveraged_trend_from_severity(las, mean, 25_000, 0.05, years=2)
    grown = mean * 1.05 ** 2
    assert t.limited == pytest.approx(grown * (1 - math.exp(-25_000 / grown)) / las(25_000) - 1)
    assert t.excess == pytest.approx(grown * math.exp(-25_000 / grown) / (mean * math.exp(-2.5)) - 1)
    assert las(25_000) == pytest.approx(las_from_distribution(lambda x: math.exp(-x / mean), 25_000), rel=1e-5)


def test_index_blend():
    medical, wages = [100 * 1.06 ** (i / 4) for i in range(13)], [250 * 1.02 ** (i / 4) for i in range(13)]
    b = blend_indices({"medical": medical, "wages": wages}, {"medical": 0.6, "wages": 0.4})
    assert b.values[0] == 1.0 and b.values[4] == pytest.approx(0.6 * 1.06 + 0.4 * 1.02)
    assert b.annual_change_by_index == pytest.approx({"medical": 0.06, "wages": 0.02})
    assert credibility_weighted_trend(0.08, 0.04, 0.25) == pytest.approx(0.05)
    with pytest.raises(ValueError, match="add to"):
        blend_indices({"a": medical, "b": wages}, {"a": 0.6, "b": 0.6})


# ---- catastrophe -----------------------------------------------------------------

def test_excess_wind_load_replaces_what_it_takes_out():
    other = {y: 1000.0 for y in range(2001, 2021)}
    wind = {y: 100.0 for y in other} | {2005: 1100.0, 2017: 700.0}
    r = excess_wind(wind, other)
    average = (18 * 0.1 + 1.1 + 0.7) / 20
    assert r.threshold == pytest.approx(average)
    assert r.without_excess(2005) == pytest.approx(1000 * (1 + average)) and r.without_excess(2001) == pytest.approx(1100)
    # with level losses, loading the average back gives the same total as before
    assert sum(r.without_excess(y) for y in other) * r.factor == pytest.approx(sum(wind.values()) + sum(other.values()))
    assert excess_wind(wind, other, threshold=2.0).factor == 1.0
    with pytest.raises(ValueError, match="too short"):
        excess_wind({2001: 1.0}, {2001: 5.0})


def test_modeled_catastrophe():
    r = modeled_catastrophe({"coast": {"hurricane": 900.0, "storm": 100.0}, "inland": {"hurricane": 0.0, "storm": 250.0}}, {"coast": 100.0, "inland": 400.0},
                            demand_surge={"hurricane": 0.10, "storm": 0.0}, lae_ratio=0.08, growth=1.05)
    coast, inland = r.territories
    assert coast.loss == pytest.approx((990 + 100) * 1.05) and coast.pure_premium == pytest.approx(1090 * 1.05 * 1.08 / 100)
    assert r.loss_and_lae == pytest.approx(coast.loss + coast.lae + inland.loss + inland.lae) and coast.share + inland.share == pytest.approx(1)
    assert r.pure_premium == pytest.approx(r.loss_and_lae / 500)
    with pytest.raises(ValueError, match="no modeled loss"):
        modeled_catastrophe({"coast": {"storm": 1.0}}, {"coast": 1.0, "inland": 1.0})
    with pytest.raises(ValueError, match="no exposure"):
        modeled_catastrophe({"coast": {"storm": 1.0}, "island": {"storm": 1.0}}, {"coast": 1.0})
    with pytest.raises(ValueError, match="demand surge"):
        modeled_catastrophe({"coast": {"flood": 1.0}}, {"coast": 1.0}, demand_surge={"storm": 0.1})


def test_net_cost_of_reinsurance():
    layer = Layer("20 xs 10", 10e6, 20e6, premium=2e6, placed=0.9, reinstatement=1.0, ceding_commission=0.05)
    events = [(0.05, 25e6), (0.01, 80e6), (0.20, 8e6)]  # 15m, 20m and nothing in the layer
    assert [layer_recovery(x, layer) for _, x in events] == pytest.approx([13.5e6, 18e6, 0.0])
    r = net_cost_of_reinsurance([layer], events, allocation={"coast": 3.0, "inland": 1.0})
    recovery = 0.05 * 13.5e6 + 0.01 * 18e6
    c = r.layers[0]
    assert c.expected_recovery == pytest.approx(recovery) and c.rate_on_line == pytest.approx(2 / 18)
    assert c.expected_reinstatement == pytest.approx(2e6 * recovery / 18e6)
    assert r.net_cost == pytest.approx(1.9e6 + c.expected_reinstatement - recovery)
    assert r.by_territory == pytest.approx({"coast": r.net_cost * 0.75, "inland": r.net_cost * 0.25})
    with pytest.raises(ValueError, match="placed share"):
        net_cost_of_reinsurance([Layer("a", 1.0, 1.0, 1.0, placed=1.2)], events)


# ---- profit ----------------------------------------------------------------------

def test_pre_tax_provision_by_hand():
    # 12% on 0.5 of surplus per premium dollar is 6.0; 4% on 0.9 + 0.5 is 5.6; underwriting owes 0.4
    p = target_return_provision(0.12, surplus_to_premium=0.5, funds_to_premium=0.9, investment_yield=0.04)
    assert p.underwriting_profit == pytest.approx(0.004)
    assert target_return_provision(0.08, surplus_to_premium=0.5, funds_to_premium=0.9, investment_yield=0.04).underwriting_profit < 0


def test_provision_earns_its_target_after_tax():
    funds = policyholder_funds(unearned_premium_reserve=50.0, loss_reserves=70.0, earned_premium=100.0, prepaid_expense_ratio=0.2, receivable_ratio=0.1)
    assert (funds.unearned_premium, funds.loss_reserves) == pytest.approx((0.35, 0.70))
    p = target_return_provision(0.10, surplus_to_premium=0.6, funds_to_premium=funds, investment_yield=0.035, tax_underwriting=0.21, tax_investment=0.19)
    premium, surplus = 1000.0, 600.0
    after_tax = 0.79 * p.underwriting_profit * premium + 0.81 * 0.035 * (1.05 * premium + surplus)
    assert after_tax / surplus == pytest.approx(0.10)
    assert implied_return(p, p.underwriting_profit) == pytest.approx(0.10) and implied_return(p, 0.05) > implied_return(p, 0.0)
    restated = policyholder_funds(unearned_premium_reserve=50.0, loss_reserves=70.0, earned_premium=100.0, incurred_losses=80.0, permissible_loss_ratio=0.6)
    assert restated.loss_reserves == pytest.approx(70 / 80 * 0.6)


def test_the_general_form_agrees_with_californias():
    """The §2644 premium leaves exactly this module's profit provision."""
    losses, expense, y, tax_i, tax_u = 700.0, 0.30, 0.0412, 0.1918, 0.21
    unearned, reserves_to_losses, surplus, target = 0.45, 1.1, 0.7, 0.09
    denominator = california.denominator(expense, california.profit_factor(target, 1 / surplus, tax_u),
                                         california.variable_investment_income_factor(y, tax_i, tax_u, unearned, surplus))
    premium = california.permitted_earned_premium(losses, california.fixed_investment_income_factor(y, tax_i, tax_u, reserves_to_losses), 0.0, denominator)
    ours = target_return_provision(target, surplus_to_premium=surplus, funds_to_premium=unearned + reserves_to_losses * losses / premium,
                                   investment_yield=y, tax_underwriting=tax_u, tax_investment=tax_i)
    assert ours.underwriting_profit == pytest.approx(1 - expense - losses / premium, abs=1e-12)
