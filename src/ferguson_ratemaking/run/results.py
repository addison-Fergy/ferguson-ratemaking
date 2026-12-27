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
