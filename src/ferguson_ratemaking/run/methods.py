"""The other ways a filing run can reach an indication, and the loads that go with it.

``loss ratio`` is the usual method. ``pure premium`` works per exposure, so it
needs no premium at current rates for the rate itself. ``california`` gives the
lowest and highest premium that state's formula permits. Catastrophe model
output, reinsurance and a target return are inputs a carrier may have; each is
a setting, and leaving it out leaves the run as it was.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .. import california as ca
from ..catastrophe import Layer, modeled_catastrophe, net_cost_of_reinsurance
from ..indication import pure_premium_indicated_rate
from ..profit import target_return_provision
from ..trend_tests import TrendRegression, trend_regression

METHODS = ("loss ratio", "pure premium", "california")


# ---- what a carrier brings ---------------------------------------------------------

@dataclass(frozen=True)
class ModeledCat:
    """A catastrophe model's average annual loss, by territory and peril, with the exposure it was run on."""

    average_annual_loss: Mapping[str, Mapping[str, float]]
    exposure: Mapping[str, float]
    demand_surge: float = 0.0
    lae_ratio: float = 0.0
    growth: float = 1.0

    @property
    def per_exposure(self) -> float:
        return modeled_catastrophe(self.average_annual_loss, self.exposure, demand_surge=self.demand_surge, lae_ratio=self.lae_ratio, growth=self.growth).pure_premium


@dataclass(frozen=True)
class Reinsurance:
    """The catastrophe program, the model's events as (annual rate, loss), and the exposure it protects."""

    layers: tuple[Layer, ...]
    events: tuple[tuple[float, float], ...]
    exposure: float

    @property
    def per_exposure(self) -> float:
        if not self.exposure > 0:
            raise ValueError("the reinsured exposure must be more than 0")
        return net_cost_of_reinsurance(self.layers, self.events).net_cost / self.exposure


@dataclass(frozen=True)
class TargetReturn:
    """What the underwriting profit has to be for the company to earn its target return."""

    target_return: float  # after tax, on surplus
    surplus_to_premium: float
    funds_to_premium: float  # unearned premium and loss reserves that can be invested
    investment_yield: float
    tax_underwriting: float = 0.0
    tax_investment: float = 0.0

    @property
    def provision(self) -> float:
        return target_return_provision(self.target_return, surplus_to_premium=self.surplus_to_premium, funds_to_premium=self.funds_to_premium,
                                       investment_yield=self.investment_yield, tax_underwriting=self.tax_underwriting, tax_investment=self.tax_investment).underwriting_profit


@dataclass(frozen=True)
class California:
    """What the California formula takes from the Department and the company, for one coverage.

    The Department publishes and updates the efficiency standard, leverage
    factor, reserve ratios and returns, so none has a default. ``department.Company``
    works them out from its published figures.
    """

    prior_effective: date  # when the current rates took effect
    efficiency_standard: float  # after excluded expenses
    yield_: float
    investment_tax_rate: float
    underwriting_tax_rate: float
    loss_reserves_ratio: float
    uep_reserves_ratio: float
    surplus_ratio: float
    leverage_factor: float
    max_rate_of_return: float
    min_rate_of_return: float
    ancillary_income: float = 0.0  # to projected premium
    source: str = ""  # the edition of the Department's figures; blank when they were entered
    yield_month: str = ""  # "2026-07", the month of its yields

    def range(self, losses_and_dcce: float) -> ca.PermittedRange:
        """The band for losses per dollar of projected premium."""
        return ca.permitted_range(losses_and_dcce, self.ancillary_income, efficiency_standard=self.efficiency_standard, yield_=self.yield_,
                                  investment_tax_rate=self.investment_tax_rate, underwriting_tax_rate=self.underwriting_tax_rate, loss_reserves_ratio=self.loss_reserves_ratio,
                                  uep_reserves_ratio=self.uep_reserves_ratio, surplus_ratio=self.surplus_ratio, leverage_factor=self.leverage_factor,
                                  max_rate_of_return=self.max_rate_of_return, min_rate_of_return=self.min_rate_of_return)


INPUTS = (ModeledCat, Reinsurance, Layer, TargetReturn, California)  # what a saved run may hold


# ---- the pure premium method --------------------------------------------------------

@dataclass(frozen=True)
class PurePremium:
    """Dollars per exposure. The change is measured against the average projected premium at current rates."""

    exposures: Mapping[int, float]
    loss: float  # projected loss and LAE below the cap
    excess: float
    catastrophe: float  # from the book's own history
    modeled: float
    reinsurance: float
    fixed_expense: float
    current_rate: float  # average projected premium at current rates
    indicated_rate: float
    outside_change: float | None  # the change if the outside pure premium replaced the book's own losses

    @property
    def total(self) -> float:
        return self.loss + self.excess + self.catastrophe + self.modeled + self.reinsurance

    @property
    def change(self) -> float:
        return self.indicated_rate / self.current_rate - 1.0


def pure_premium(losses: float, premium: float, exposures: Mapping[int, float], *, excess: float, catastrophe: float, modeled: float, reinsurance: float,
                 fixed_expense: float, variable_expense: float, profit: float, outside: float | None) -> PurePremium:
    """``catastrophe``, ``modeled`` and ``reinsurance`` are per exposure; ``excess`` is a share of losses."""
    n = sum(exposures.values())
    if not n > 0:
        raise ValueError("the pure premium method needs earned exposures")
    own, now = losses / n, premium / n
    rest = catastrophe + modeled + reinsurance

    def rate(pp: float) -> float:
        return pure_premium_indicated_rate(pp * (1.0 + excess) + rest, fixed_expense, variable_expense, profit)
    return PurePremium(dict(exposures), own, own * excess, catastrophe, modeled, reinsurance, fixed_expense, now, rate(own),
                       None if outside is None else rate(outside) / now - 1.0)


# ---- California -----------------------------------------------------------------------

@dataclass(frozen=True)
class Permitted:
    """Changes from current rates that the formula allows, with and without credibility."""

    band: ca.PermittedRange  # per dollar of projected premium, on credibility weighted losses
    minimum: float
    maximum: float
    maximum_own: float  # on the book's own losses
    complement: float  # net trend since the prior rates, at most four years of it
    complement_losses: float  # the losses that would put current rates, trended, at the maximum

    def allows(self, change: float, tolerance: float = 5e-7) -> bool:
        return self.minimum - tolerance <= change <= self.maximum + tolerance


def california(loss_ratio: float, credibility: float, loss_trend: float, premium_trend: float, effective: date, inputs: California) -> Permitted:
    """10 CCR 2644: ``loss_ratio`` is projected loss and defense cost to projected premium, without ULAE."""
    net = ca.net_annual_trend(loss_trend, premium_trend)
    years = ca.complement_trend_years(inputs.prior_effective, effective)
    if years < 0:
        raise ValueError("the prior rates took effect after the proposed ones")
    trend = ca.complement_trend(net, years)
    own = inputs.range(loss_ratio)
    comp = ca.complement_loss_and_dcce(1.0, trend, own.max_denom, inputs.ancillary_income, own.fixed_investment_income)
    band = inputs.range(credibility * loss_ratio + (1.0 - credibility) * comp)
    low, high = band.change_at(1.0)
    return Permitted(band, low, high, own.change_at(1.0)[1], trend, comp)


# ---- trend tests ------------------------------------------------------------------------

@dataclass(frozen=True)
class TrendTest:
    """How far one fitted trend can be trusted.

    Rolling years share quarters, which makes any test on them too favorable.
    So significance is measured on years that do not overlap, where there are
    enough of them, and the rolling fit gives only its own annual change and
    the Durbin-Watson statistic.
    """

    measure: str  # frequency | severity | pure premium
    points: str
    annual: float
    durbin_watson: float
    years: int  # separate years behind the test; 0 when there are too few
    p_value: float | None = None
    low: float | None = None  # 95% interval for the annual change, from the separate years
    high: float | None = None

    @property
    def significant(self) -> bool | None:
        return None if self.p_value is None else self.p_value < 0.05


def trend_tests(data: pd.DataFrame, labels: Sequence[str], per_year: int = 4) -> tuple[TrendTest, ...]:
    """One test per measure and fitted length. ``labels`` are the trend step's: "12 points", "last 3 years", "all years"."""
    ok = ((data.claims > 0) & (data.loss > 0)).to_numpy()
    empty = np.flatnonzero(~ok)
    usable = data.iloc[empty[-1] + 1 if len(empty) else 0:]
    out = []
    for label in labels:
        n = len(usable) if label == "all years" else int(next(w for w in label.split() if w.isdigit()))
        if n < 3 or n > len(usable):
            continue
        for measure in ("frequency", "severity", "pure premium"):
            values = usable[measure.replace(" ", "_")].iloc[-n:].tolist()
            fit = trend_regression(values, periods_per_year=per_year)
            apart = values[::-per_year][::-1]
            if len(apart) < 3:
                out.append(TrendTest(measure, label, fit.annual_change, fit.durbin_watson, 0))
                continue
            alone = trend_regression(apart, periods_per_year=1)
            out.append(TrendTest(measure, label, fit.annual_change, fit.durbin_watson, len(apart), alone.term("trend").p_value, *alone.interval))
    return tuple(out)


def separate_tests(fits: Mapping[str, TrendRegression], per_year: int) -> tuple[TrendTest, ...]:
    """The same for fits to quarters or years that share nothing, whose own statistics can be used as they are."""
    unit = "separate quarters" if per_year == 4 else "separate years"
    return tuple(TrendTest(m, unit, f.annual_change, f.durbin_watson, len(f.fitted) // per_year, f.term("trend").p_value, *f.interval) for m, f in fits.items())


def check_inputs(method: str, coverages: Sequence[str], california_inputs: Any, *others: Any) -> None:
    if method not in METHODS:
        raise ValueError(f"unknown indication method '{method}'; choose from {', '.join(METHODS)}")
    if method == "california":
        gone = [c for c in coverages if c not in (california_inputs or {})]
        if gone:
            raise ValueError(f"the California formula needs the Department's figures for {', '.join(gone)}")
    for given in (california_inputs, *others):
        odd = set(given or {}) - set(coverages)
        if odd:
            raise ValueError(f"inputs are given for {', '.join(sorted(odd))}, which is not in this run")
