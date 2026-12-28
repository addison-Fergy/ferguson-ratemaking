"""Growth: the premium trend fitted from the data, and the growth rates a state allows for a coverage.

Losses and premium both grow between the experience and the new rates, and only
the difference moves a rate. ``premium_series`` fits the growth in average
premium at current rates. ``growth_view`` lists each trend a filing may use
beside the premium trend that goes with it, and recommends one with reasons.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..credibility import square_root_credibility
from ..data.aggregate import premium_by_period
from ..trend import exponential_fit
from ..trend_tests import trend_regression, t_critical
from .choices import Decided, Pick, decide
from .results import GrowthOption, GrowthView, PremiumSeries, TrendChoice, TrendSeries

FITTED = "fitted"
SAME_POINTS = "same points as the loss trend"
RECOMMENDED = "recommended"
LONGEST = 8  # years of history behind a fitted trend
SHORTEST = {4: 12, 1: 3}  # points it needs, by points a year
UNCERTAIN = 0.02  # a 95% range more than this many points a year either side is worth a look


@dataclass(frozen=True)
class WindowRule:
    """How a state limits the trends a filing may choose."""

    state: str
    points: tuple[int, ...]  # lengths, in rolling four-quarter points
    full_credibility: float  # claims for a loss trend to stand on its own
    rule: str


# CDI Standard Exhibits, instructions for Exhibits 5 and 8. The credibility is 10 CCR 2644.7's square root rule; the count
# behind it, every claim in the quarters the window covers, is the one nearly every partly credible trend in 15 filings used.
CALIFORNIA_WINDOWS = WindowRule("California", (8, 12, 16, 20, 24), 6000.0, "loss and premium trends must use the same number of points")


# ---- premium ----------------------------------------------------------------------


def premium_series(quarters: pd.DataFrame, per_year: int) -> PremiumSeries:
    """Growth in average premium at current rates. ``quarters`` has earned exposure and premium already at current rates,
    and ``as_charged``, the premium before that, where an exhibit is to show it.

    The starting point is fitted to quarters that share nothing, with seasons, over all the history up to eight years.
    One year ahead on 20 California filings it missed by 2.8 points a year, against 3.8 for assuming no growth.
    """
    q = quarters[(quarters.earned_exposure > 0) & (quarters.earned_premium > 0)].iloc[-LONGEST * per_year :]
    unit = "quarters" if per_year == 4 else "years"
    average = q.earned_premium / q.earned_exposure
    if per_year == 4:
        r = quarters.rolling(4).sum().dropna()
        r = r[r.earned_exposure > 0]
        data = pd.DataFrame({"quarter_end": r.index + pd.DateOffset(months=3) - pd.Timedelta(days=1), "average_premium": r.earned_premium / r.earned_exposure}).reset_index(drop=True)
    else:
        data = pd.DataFrame({"quarter_end": q.index + pd.DateOffset(years=1) - pd.Timedelta(days=1), "average_premium": average}).reset_index(drop=True)
    options: dict[str, float] = {}
    span, concerns = None, []
    even = len(q) > 1 and len(q) == len(pd.date_range(q.index[0], q.index[-1], freq=pd.DateOffset(months=12 // per_year)))
    if len(q) < SHORTEST[per_year] or not even:
        options[FITTED] = 0.0
        concerns.append(f"only {len(q)} {unit} of premium can be used, too few to fit a premium trend, so none is assumed")
    else:
        fit = trend_regression(average.tolist(), periods_per_year=per_year, seasonal=per_year == 4, weights=q.earned_exposure.tolist())
        slope, error = fit.term("trend").estimate * per_year, fit.term("trend").standard_error * per_year
        half = t_critical(0.95, fit.degrees_of_freedom) * error
        options[FITTED], span = math.expm1(slope), (math.expm1(slope - half), math.expm1(slope + half))
        if half > UNCERTAIN:
            concerns.append(f"{len(q)} {unit} put the premium trend anywhere from {span[0]:+.1%} to {span[1]:+.1%} a year")
    values = data.average_premium
    for n in (6, 8, 12, 16, 20, 24) if per_year == 4 else (3, 5):
        if len(values) >= n and (values.iloc[-n:] > 0).all():
            options[f"{n} points" if per_year == 4 else f"last {n} years"] = exponential_fit(values.tolist(), per_year, n).annual_change
    options["none"] = 0.0
    return PremiumSeries(data, per_year, options, span, tuple(concerns), quarters=quarters.rename(columns={"earned_premium": "at_current_rates"}))


def points_in(label: str) -> int | None:
    """The window a trend was fitted to, from its name: "severity only, 12 points" is 12."""
    words = label.split()
    return int(words[-2]) if len(words) > 1 and words[-1] == "points" and words[-2].isdigit() else None


def premium_trend(series: PremiumSeries, choice: Any, loss: TrendChoice | None) -> Decided:
    """``loss`` is the coverage's chosen loss trend, where a state ties the premium trend to it."""
    if loss is not None and choice == Pick(SAME_POINTS):
        label = f"{points_in(loss.label)} points"
        choice = Pick(label if label in series.options else FITTED)
    if series.error and isinstance(choice, Pick) and choice.label != "none":
        raise ValueError(series.error)
    return decide(choice, series.options)


# ---- what a state allows ------------------------------------------------------------


def window_options(series: TrendSeries, industry: TrendSeries | None, rule: WindowRule) -> dict[str, tuple[int, float, float, float]]:
    """name -> (points, trend, credibility, the coverage's own trend), for every window and measure the state allows."""
    q = series.data
    if series.per_year != 4 or series.quarters is None or not len(q):
        return {}
    out = {}
    counts = [("frequency", "claims", "")] + ([("reported_frequency", "reported", "reported ")] if "reported_frequency" in q else [])
    costs = [("severity", "severity")] + ([("closed_severity", "closed severity")] if "closed_severity" in q else [])
    for n in rule.points:
        if len(q) < n:
            continue
        w = q.iloc[-n:]
        for f, count, name in counts:
            for s, cost in costs:
                if not ((w[f] > 0) & (w[s] > 0)).all():
                    continue
                own = (1 + exponential_fit(w[f].tolist(), 4, n).annual_change) * (1 + exponential_fit(w[s].tolist(), 4, n).annual_change) - 1
                z = square_root_credibility(float(series.quarters[count].iloc[-(n + 3) :].sum()), rule.full_credibility)
                outside = _industry_window(industry, n)
                value = own if z >= 1 or outside is None else z * own + (1 - z) * outside
                out[f"{name}frequency and {cost}, {n} points"] = (n, value, z, own)
    return out


def _industry_window(industry: TrendSeries | None, n: int) -> float | None:
    if industry is None:
        return None
    x = industry.data.iloc[-min(n, len(industry.data)) :]
    if len(x) < 4 or not ((x.frequency > 0) & (x.severity > 0)).all():
        return None
    f, s = (exponential_fit(x[k].tolist(), 4, len(x)).annual_change for k in ("frequency", "severity"))
    return (1 + f) * (1 + s) - 1


def _net(loss: float, premium: float) -> float:
    return (1 + loss) / (1 + premium) - 1


def growth_view(estimate: float, estimate_label: str, premium: PremiumSeries, windows: Mapping[str, tuple[int, float, float, float]], has_industry: bool, rule: WindowRule | None) -> GrowthView:
    """The options, the engine's own estimate and the option it recommends.

    No window predicted growth well: on 20 filings every one missed by 12 to 25 points a year. The allowed option closest to
    the engine's estimate, after premium growth, did better on average than any fixed window or the middle of them, so it is the starting point.
    """
    own_premium = premium.options.get(FITTED, 0.0)
    net = _net(estimate, own_premium)
    if rule is None:
        return GrowthView((), estimate, own_premium, net, estimate_label, FITTED, ("no limit on the choice of trend is recorded for this method, so the engine's own estimate stands",))
    options = tuple(
        GrowthOption(k, n, value, premium.options[f"{n} points"], _net(value, premium.options[f"{n} points"]), z, own)
        for k, (n, value, z, own) in windows.items()
        if f"{n} points" in premium.options
    )
    if not options:
        return GrowthView((), estimate, own_premium, net, estimate_label, FITTED, (f"{rule.state} fits trends to 8 to 24 rolling quarters, and the data does not reach that far, so this is not a trend it would accept",))
    ranked = sorted(options, key=lambda o: abs(o.net - net))
    best = ranked[0]
    low, high = min(options, key=lambda o: o.net), max(options, key=lambda o: o.net)
    reasons = [
        f"the engine's estimate is {estimate:+.1%} a year for losses and {own_premium:+.1%} for premium, {net:+.1%} net, from up to {LONGEST} years of separate quarters",
        f"of {len(options)} trends {rule.state} allows, this comes closest, at {best.loss:+.1%} for losses and {best.premium:+.1%} for premium, {best.net:+.1%} net",
        f"the allowed trends run from {low.net:+.1%} net ({low.label}) to {high.net:+.1%} ({high.label})",
    ]
    other = next((o for o in ranked if o.points != best.points), None)
    if other is not None:
        reasons.append(f"the closest with another length is {other.label}, {other.net:+.1%} net")
    if best.credibility < 1:
        reasons.append(
            f"claims give this trend {best.credibility:.0%} credibility; "
            + ("the rest is the industry's trend" if has_industry else "give industry losses for the rest, because the coverage's own trend is used alone")
        )
    return GrowthView(options, estimate, own_premium, net, best.label, f"{best.points} points", tuple(reasons))


# ---- average premium at current rates, by quarter --------------------------------------


def leveled_detail(t: pd.DataFrame, factor: np.ndarray, valuation: Any) -> pd.DataFrame:
    q = premium_by_period(t.assign(written_premium=t.written_premium * factor), valuation, period="Q").set_index("period_start")[["earned_exposure", "earned_premium"]]
    return finished(q, valuation, 3)


def finished(q: pd.DataFrame, valuation: Any, months: int) -> pd.DataFrame:
    end = pd.Timestamp(valuation) + pd.Timedelta(days=1)
    return q[q.index + pd.DateOffset(months=months) <= end]


def is_quarterly(p: pd.DataFrame) -> bool:
    """Whether every quarter between the first and last has a row of its own."""
    s = pd.DatetimeIndex(sorted(p.period_start.unique()))
    return len(s) > 1 and bool((s.month % 3 == 1).all()) and len(s) == len(pd.date_range(s[0], s[-1], freq="QS"))


__all__ = [
    "CALIFORNIA_WINDOWS", "FITTED", "RECOMMENDED", "SAME_POINTS", "WindowRule", "finished", "growth_view", "is_quarterly", "leveled_detail",
    "points_in", "premium_series", "premium_trend", "window_options",
]
