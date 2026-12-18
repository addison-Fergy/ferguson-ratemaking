"""Generator step 7: expenses and investment income."""
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ferguson_ratemaking.synth import load_carrier
from ferguson_ratemaking.synth.develop import develop
from ferguson_ratemaking.synth.finance import build_finance, cpi_factor, portfolio_yield
from ferguson_ratemaking.synth.risk import generate


@pytest.fixture(scope="module")
def run():
    carrier, template = load_carrier("ca_auto_example")
    carrier = replace(carrier.resized(1000), years_history=5, rate_changes=3, history_start=date(2021, 1, 1))
    life, cl = generate(carrier, template)
    d = develop(carrier, template, cl)
    return carrier, template, life, cl, d, build_finance(carrier, template, life, cl, d)


def test_allocation_adds_up_and_covers_every_year(run):
    *_, f = run
    assert f.checks["allocated_sums_match"]
    assert sorted(f.expenses.calendar_year.unique()) == list(range(2021, 2026))
    by_item = f.expenses.groupby(["calendar_year", "item"]).amount.sum().unstack()
    s = f.summary.set_index("calendar_year")
    for item in by_item.columns:
        assert np.allclose(by_item[item], s[item], atol=1.0), item


def test_premium_tax_is_the_statutory_rate(run):
    _, t, *_, f = run
    s = f.summary
    assert np.allclose(s.premium_tax, t.raw["expenses"]["variable"]["premium_tax_rate"] * s.written_premium, rtol=1e-3)


def test_expense_ratio_is_plausible_for_california_auto(run):
    *_, f = run
    r = f.summary.total_expense_ratio_excl_dcc
    assert ((r > 0.24) & (r < 0.40)).all()
    assert f.checks["expense_ratio_last_3_years"] < f.checks["cdi_efficiency_standard_weighted"] + 0.03


def test_inflation_and_yield_inputs():
    c = cpi_factor(range(2018, 2026))
    assert c.loc[2025] == pytest.approx(1.0) and c.is_monotonic_increasing
    y = portfolio_yield(range(2018, 2026)).set_index("calendar_year").portfolio_yield
    assert y.loc[2021] < y.loc[2019] < y.loc[2024]          # low rates in 2021, higher after 2022
    assert ((y > 0.005) & (y < 0.07)).all()


def test_reproducible(run):
    carrier, t, life, cl, d, f = run
    again = build_finance(carrier, t, life, cl, d)
    pd.testing.assert_frame_equal(f.expenses, again.expenses)
