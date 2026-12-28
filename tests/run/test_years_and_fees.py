"""Years that do not end in December, years and fees by coverage, no expense table in California, and the premium trend."""

from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ferguson_ratemaking.data.summary import summarize
from ferguson_ratemaking.run.choices import Pick
from ferguson_ratemaking.run.filing import ExpenseRule, FilingRun, Settings
from ferguson_ratemaking.run.graph import StepFailed
from ferguson_ratemaking.run.growth import CALIFORNIA_WINDOWS, growth_view, points_in, premium_series
from ferguson_ratemaking.run.readiness import CALIFORNIA, readiness

RULES = {
    "commission": ExpenseRule(),
    "other_acquisition": ExpenseRule(fixed=0.5),
    "general": ExpenseRule("earned", 0.75),
    "premium_tax": ExpenseRule(),
    "licenses_fees": ExpenseRule(),
    "excluded_expense": ExpenseRule(include=False),
    "installment_fee_income": ExpenseRule(include=False),
}
JUNE = date(2025, 6, 30)
FISCAL = Settings(("PD", "Coll"), JUNE, date(2026, 1, 1), years=3, expense_rules=RULES, plan_changes=False, year_begins=7)


@pytest.fixture(scope="module")
def frames(carrier):
    return {k: getattr(t, "frame", t) for k, t in carrier["tables"].items()}


@pytest.fixture(scope="module")
def fiscal(frames):
    return FilingRun(FISCAL, frames)


def test_detail_adds_up_by_the_years_asked_for(fiscal, frames):
    end = pd.Timestamp(JUNE)
    c, t = frames["claims"], frames["claim_transactions"]
    t = t[t.transaction_date <= end].sort_values("transaction_date")
    mine = c[(c.coverage == "PD") & (c.loss_date > pd.Timestamp("2024-06-30")) & (c.loss_date <= end)]
    paid = t[t.claim_id.isin(mine.claim_id)][["paid_loss", "paid_alae"]].sum().sum()
    last = fiscal["ultimates/PD"][-1]
    assert last.year == 2025 and last.reported >= paid > 0  # named for the year it ends in
    assert fiscal["development/PD"].triangle.ages[0] == 12
    p = fiscal["premium/PD"]
    whole = FilingRun(replace(FISCAL, valuation=date(2025, 12, 31), year_begins=1), frames)["premium/PD"]
    assert p.earned_premium[2025] == pytest.approx((whole.earned_premium[2024] + whole.earned_premium[2025]) / 2, rel=0.1)
    assert np.isfinite(fiscal["overall change"]["indicated"])


def test_the_triangles_set_the_year_and_the_settings_cannot_contradict_them(frames):
    s = summarize(frames, date(2025, 12, 31)) | {k: frames[k] for k in ("rate_changes", "expenses")}
    assert FilingRun(replace(FISCAL, valuation=date(2025, 12, 31), year_begins=None), s).year_begins == 1
    with pytest.raises(ValueError, match="July.*January"):
        FilingRun(replace(FISCAL, valuation=date(2025, 12, 31)), s)


def test_years_by_coverage(frames):
    s = replace(FISCAL, valuation=date(2025, 12, 31), year_begins=None)
    three, two = FilingRun(s, frames), FilingRun(replace(s, years=2), frames)
    mixed = FilingRun(replace(s, years={"PD": 2, "Coll": 3}), frames)
    assert mixed["indication/PD"].indicated_change == pytest.approx(two["indication/PD"].indicated_change)
    assert mixed["indication/Coll"].indicated_change == pytest.approx(three["indication/Coll"].indicated_change)
    with pytest.raises(ValueError, match="for every coverage"):
        replace(s, years={"PD": 2})


# ---- fees ------------------------------------------------------------------------


def test_fees_raise_the_premium_side_only(frames):
    s = replace(FISCAL, valuation=date(2025, 12, 31), year_begins=None, years=2)
    plain = FilingRun(s, frames)
    starts = [pd.Timestamp(y, 1, 1) for y in (2024, 2025)]
    fees = pd.DataFrame({"period_start": starts * 2, "coverage": ["PD"] * 2 + ["Coll"] * 2, "amount": [5000.0, 7000.0, 0.0, 0.0]})
    run = FilingRun(s, frames | {"fees": fees})
    assert run["fees/PD"] == {2024: 5000.0, 2025: 7000.0}
    assert run["indication/PD"].loss_ratio < plain["indication/PD"].loss_ratio
    assert run["indication/Coll"].indicated_change == pytest.approx(plain["indication/Coll"].indicated_change)
    # one amount for the book is shared by earned premium
    shared = FilingRun(s, frames | {"fees": pd.DataFrame({"period_start": starts, "amount": [6000.0, 6000.0]})})
    both = [shared[f"fees/{c}"][2025] for c in ("PD", "Coll")]
    premium = [shared[f"premium/{c}"].earned_premium[2025] for c in ("PD", "Coll")]
    assert both[0] / both[1] == pytest.approx(premium[0] / premium[1])


def test_a_year_used_without_a_fee_is_refused(frames):
    s = replace(FISCAL, valuation=date(2025, 12, 31), year_begins=None, years=2)
    fees = pd.DataFrame({"period_start": [pd.Timestamp(2025, 1, 1)], "coverage": ["PD"], "amount": [5000.0]})
    with pytest.raises(StepFailed, match="2024"):
        FilingRun(s, frames | {"fees": fees})["indication/PD"]


# ---- what California does not need --------------------------------------------------


def test_only_california_runs_without_expenses(frames):
    rest = {k: v for k, v in frames.items() if k != "expenses"}
    with pytest.raises(ValueError, match="expenses"):
        FilingRun(FISCAL, rest)
    assert "expenses" in readiness(rest, valuation=JUNE)["expense provisions"].missing[0]
    ready = readiness(rest, valuation=JUNE, abilities=CALIFORNIA)
    assert ready["overall indication"].ready and not ready["fees counted as premium"].ready


# ---- premium trend --------------------------------------------------------------------


def quarters(growth, n=24, noise=0.0):
    when = pd.date_range("2020-01-01", periods=n, freq="QS")
    season = np.array([1.02, 0.99, 0.98, 1.01])[np.arange(n) % 4]
    level = 250 * (1 + growth) ** (np.arange(n) / 4) * season * np.exp(noise * np.random.default_rng(1).normal(size=n))
    exposure = np.linspace(1000, 2000, n)
    return pd.DataFrame({"earned_exposure": exposure, "earned_premium": exposure * level}, index=when)


def test_premium_growth_is_found_through_seasons():
    s = premium_series(quarters(0.04), 4)
    assert s.options["fitted"] == pytest.approx(0.04, abs=1e-9) and s.options["12 points"] == pytest.approx(0.04, abs=0.002)
    assert s.options["none"] == 0 and not s.concerns
    noisy = premium_series(quarters(0.04, noise=0.2), 4)
    low, high = noisy.range
    assert low < 0.04 < high and noisy.concerns


def test_too_little_premium_assumes_no_growth_and_says_so():
    s = premium_series(quarters(0.04, n=8), 4)
    assert s.options["fitted"] == 0 and "too few" in s.concerns[0]


def test_a_run_fits_the_premium_trend_by_default(frames):
    run = FilingRun(replace(FISCAL, valuation=date(2025, 12, 31), year_begins=None), frames)
    t = run["premium trend/PD"]
    assert t.label == "fitted" and t.annual == run["premium series/PD"].options["fitted"] != 0
    assert run.choose("premium trend/PD", 0.0, "actuary", "test")["indication/PD"].indicated_change != run["indication/PD"].indicated_change


# ---- which allowed trend is recommended -------------------------------------------------


def test_the_recommendation_is_the_allowed_trend_nearest_the_estimate():
    premium = SimpleNamespace(options={"fitted": 0.02, "8 points": 0.05, "12 points": 0.01, "none": 0.0})
    windows = {"frequency and severity, 8 points": (8, 0.10, 1.0, 0.10), "frequency and severity, 12 points": (12, 0.02, 0.6, 0.01)}
    view = growth_view(0.07, "separate quarters", premium, windows, False, CALIFORNIA_WINDOWS)
    # 7% against 2% is 4.9% net; the first option is 4.8% net and the second 1.0%
    assert view.recommended == "frequency and severity, 8 points" and view.premium == "8 points"
    assert not any("credibility" in r for r in view.reasons)
    other = growth_view(0.02, "separate quarters", premium, windows, False, CALIFORNIA_WINDOWS)
    assert other.recommended.endswith("12 points") and any("60% credibility" in r and "give industry losses" in r for r in other.reasons)
    free = growth_view(0.07, "separate quarters", premium, windows, False, None)
    assert free.options == () and free.recommended == "separate quarters" and free.premium == "fitted"
    assert points_in("frequency and severity, 8 points") == 8 and points_in("none") is None and Pick("x").label == "x"
