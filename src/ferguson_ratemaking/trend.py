"""Premium and loss trend (W&M ch. 5 and 6).

Fitting is deterministic least squares. Choosing which fit to use, and the
selected trend rate, is a selection made by the actuary (or proposed by an
agent and approved), never done inside these functions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .audit import Selection, value_of


@dataclass(frozen=True)
class TrendFit:
    points: int
    slope: float  # per period, on ln(y) for exponential or on y for linear
    intercept: float
    annual_change: float  # exponential: annual % change; linear: annual amount
    r_squared: float
    kind: str

    def fitted(self, t: float) -> float:
        """Fitted value at period index t (0 = first point used in the fit).

        Use t beyond the last point to project, e.g. the AIY projection in
        W&M Appendix B.
        """
        if self.kind == "exponential":
            return math.exp(self.intercept + self.slope * t)
        return self.intercept + self.slope * t


def _least_squares(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float, float]:
    n = len(xs)
    if n < 2:
        raise ValueError("need at least two points")
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot else 1.0
    return slope, intercept, r2


def exponential_fit(values: Sequence[float], periods_per_year: int = 4, last_n: int | None = None) -> TrendFit:
    """Fit ln(y) = a + b*t to equally spaced points (quarterly by default).

    Annual change = exp(b * periods_per_year) - 1. ``last_n`` fits only the
    latest n points (the "20 pt, 12 pt, 6 pt" columns in trend exhibits).
    """
    ys = list(values)[-last_n:] if last_n else list(values)
    xs = list(range(len(ys)))
    b, a, r2 = _least_squares(xs, [math.log(y) for y in ys])
    return TrendFit(len(ys), b, a, math.exp(b * periods_per_year) - 1.0, r2, "exponential")


def linear_fit(values: Sequence[float], periods_per_year: int = 4, last_n: int | None = None) -> TrendFit:
    """Fit y = a + b*t. Annual change is an amount (b * periods_per_year), not a %."""
    ys = list(values)[-last_n:] if last_n else list(values)
    xs = list(range(len(ys)))
    b, a, r2 = _least_squares(xs, ys)
    return TrendFit(len(ys), b, a, b * periods_per_year, r2, "linear")


def combine_frequency_severity(frequency_trend: float | Selection, severity_trend: float | Selection) -> float:
    """Pure premium trend = (1 + freq) * (1 + sev) - 1 (W&M ch. 6)."""
    return (1.0 + value_of(frequency_trend)) * (1.0 + value_of(severity_trend)) - 1.0


def trend_factor(annual_trend: float | Selection, years: float) -> float:
    """(1 + trend) ^ years."""
    return (1.0 + value_of(annual_trend)) ** years


# --- Trend periods. All dates are decimal years. -------------------------

def average_written_date_future(effective: float, rates_in_effect_years: float = 1.0) -> float:
    """Average written date of policies written while the new rates are in effect."""
    return effective + rates_in_effect_years / 2.0


def average_accident_date_future(effective: float, term: float, rates_in_effect_years: float = 1.0) -> float:
    """Average accident date for the future policy period ("trend to" for losses)."""
    return effective + rates_in_effect_years / 2.0 + term / 2.0


def average_written_date_calendar_year_earned(year: int, term: float) -> float:
    """Average written date of premium earned in calendar year ``year``.

    Annual policies: Jan 1 of the year. Six-month policies: Apr 1.
    """
    return year + 0.5 - term / 2.0


def average_written_date_policy_year(year: int) -> float:
    return year + 0.5


def average_accident_date_accident_year(year: int) -> float:
    return year + 0.5


@dataclass(frozen=True)
class TwoStepTrend:
    current_factor: float
    projected_factor: float
    total_factor: float


def two_step_premium_trend(
    historical_avg_earned_premium: float,
    latest_avg_written_premium: float,
    projected_trend: float | Selection,
    projected_period_years: float,
) -> TwoStepTrend:
    """Two-step premium trend (W&M ch. 5, Table 5.29).

    Step 1 brings the year's average earned premium (at current rate level)
    to the latest observed average written premium. Step 2 projects from
    there to the future average written date.
    """
    current = latest_avg_written_premium / historical_avg_earned_premium
    projected = trend_factor(projected_trend, projected_period_years)
    return TwoStepTrend(current, projected, current * projected)


def two_step_loss_trend(
    current_trend: float | Selection,
    current_period_years: float,
    projected_trend: float | Selection,
    projected_period_years: float,
) -> TwoStepTrend:
    """Two-step loss trend (W&M ch. 6; Appendix A, Loss Trend - 5)."""
    c = trend_factor(current_trend, current_period_years)
    p = trend_factor(projected_trend, projected_period_years)
    return TwoStepTrend(c, p, c * p)
