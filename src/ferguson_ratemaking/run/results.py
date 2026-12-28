"""What the calculation steps give back, with everything an exhibit needs to show."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..development import Triangle
from ..indication import LossRatioIndication
from ..trend_tests import TrendRegression
from .methods import Permitted, PurePremium


@dataclass(frozen=True)
class Development:
    basis: str
    triangle: Triangle
    averages: Mapping[str, tuple[float, ...]]
    selected: tuple[float, ...]
    label: str
    tail: float
    to_ultimate: tuple[float, ...]


@dataclass(frozen=True)
class UltimateYear:
    year: int
    age: int
    reported: float
    factor: float
    chain_ladder: float
    expected: float | None
    bornhuetter_ferguson: float | None
    selected: float
    claims: float
    cape_cod: float | None = None
    benktander: float | None = None


@dataclass(frozen=True)
class TrendSeries:
    """One coverage's experience for trend, and what can be said about it before anyone chooses."""

    data: pd.DataFrame  # rolling years by quarter, or single years
    per_year: int  # points a year: 4 or 1
    fits: Mapping[str, TrendRegression]  # frequency, severity: fits to quarters (or years) that share nothing; empty when there are too few
    concerns: tuple[str, ...]  # why the data may not support a trend
    error: str = ""  # why there is no series at all
    quarters: pd.DataFrame | None = None  # the single quarters behind ``data``


@dataclass(frozen=True)
class TrendChoice:
    annual: float
    label: str
    frequency: Mapping[str, float]  # annual change by number of points fitted
    severity: Mapping[str, float]
    pure_premium: Mapping[str, float]
    r_squared: Mapping[str, tuple[float, float]]
    data: pd.DataFrame
    options: Mapping[str, float] = field(default_factory=dict)  # every trend on offer, by name
    separate: Mapping[str, TrendRegression] = field(default_factory=dict)  # as in TrendSeries.fits
    range: tuple[float, float] | None = None  # 95% range for the annual trend, from this coverage's own data
    concerns: tuple[str, ...] = ()  # why the data may not support a trend; empty when it does
    others: tuple[float | None, ...] = ()  # for each concern, the trend it points to instead, where it points to one
    start: float | None = None  # the engine's own starting trend, whatever was chosen


@dataclass(frozen=True)
class PremiumSeries:
    """Average premium at current rates, and the yearly growth fitted to it."""

    data: pd.DataFrame  # quarter_end, average_premium: rolling years by quarter, or single years
    per_year: int
    options: Mapping[str, float]
    range: tuple[float, float] | None  # 95% range of the fitted trend
    concerns: tuple[str, ...]
    error: str = ""  # why there is no series at all
    quarters: pd.DataFrame | None = None  # single quarters (or years) behind ``data``: exposure, premium as charged and at current rates


@dataclass(frozen=True)
class PremiumTrend:
    annual: float
    label: str
    options: Mapping[str, float]
    data: pd.DataFrame
    range: tuple[float, float] | None
    concerns: tuple[str, ...]


@dataclass(frozen=True)
class GrowthOption:
    """One trend a state allows, with the premium trend that has to go with it."""

    label: str
    points: int
    loss: float  # a year, credibility weighted with the industry where the claims are too few
    premium: float
    net: float
    credibility: float
    own: float  # the coverage's own loss trend


@dataclass(frozen=True)
class GrowthView:
    options: tuple[GrowthOption, ...]  # empty where no state rule limits the choice
    estimate_loss: float  # the engine's own estimates, whether or not a state allows them
    estimate_premium: float
    estimate_net: float
    recommended: str  # name of the loss trend
    premium: str  # name of the premium trend that goes with it
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Expenses:
    fixed: float
    variable: float
    by_category: Mapping[str, tuple[float, float, float]]  # ratio, fixed, variable
    ulae: float  # to loss and ALAE
    fixed_per_exposure: Mapping[int, float] | None = None  # by calendar year, where exposures are known
    concerns: tuple[str, ...] = ()  # why the split may be wrong for this coverage


@dataclass(frozen=True)
class CoverageIndication:
    exhibit: LossRatioIndication  # losses below the cap, no catastrophes
    excess_load: float  # factor on losses below the cap
    cat_ratio: float  # catastrophe loss and LAE to premium at current rates
    loss_ratio: float  # with excess and catastrophe loads
    indicated_change: float
    claims: float
    credibility: float
    complement: float
    credibility_weighted_change: float
    modeled_ratio: float = 0.0  # catastrophe model and reinsurance cost, to premium at current rates
    reinsurance_ratio: float = 0.0
    method: str = "loss ratio"
    pure_premium: PurePremium | None = None
    permitted: Permitted | None = None


@dataclass(frozen=True)
class Impact:
    change_by_coverage: Mapping[str, float]
    overall_change: float
    bands: Any  # capping.Dislocation
    policies: int
    not_priced: int
    current: np.ndarray
    proposed: np.ndarray
