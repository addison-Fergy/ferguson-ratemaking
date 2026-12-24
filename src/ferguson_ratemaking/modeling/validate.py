"""Does the model work on data it has not seen, and beat today's rates?

Every measure is the arithmetic a regulator or reviewing actuary would redo,
returned as numbers (charts can be drawn from them later).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np

from .fit import Fit, ModelSpec, deviance, fit
from .model import RatingModel
from .terms import Factor, Interaction, ModelDataError, as_columns, numeric


def holdout(data: Any, *, share: float = 0.3, key: str | None = None, by: str | None = None, after: Any = None,
            seed: str = "ferguson") -> np.ndarray:
    """Mask of rows to hold out.

    Out of time: ``by="year", after=2023`` holds out later years. Otherwise a
    fixed ``share``, chosen by a hash of ``key`` (say policy_id) so that all of a
    policy's rows land on the same side and the split never changes between runs.
    """
    cols = as_columns(data)
    if by is not None:
        return np.array([v > after for v in cols[by].tolist()])
    if not 0 < share < 1:
        raise ValueError("share must be between 0 and 1")
    n = len(next(iter(cols.values())))
    ids = cols[key].tolist() if key else range(n)
    seen: dict[Any, bool] = {}
    for v in ids:
        if v not in seen:
            seen[v] = int(hashlib.sha256(f"{seed}|{v}".encode()).hexdigest()[:12], 16) / 16 ** 12 < share
    return np.array([seen[v] for v in ids])


def rows(data: Any, mask: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[mask] for k, v in as_columns(data).items()}


def gini(actual: np.ndarray, predicted: np.ndarray, exposure: np.ndarray) -> float:
    """How well the prediction sorts risks: 0 is no better than chance.

    Twice the area between the diagonal and the Lorenz curve (share of loss
    against share of exposure, lowest predicted first). Tied predictions are
    taken together, so row order cannot change the answer.
    """
    order = np.argsort(predicted, kind="stable")
    _, group = np.unique(predicted[order], return_inverse=True)
    e = np.bincount(group, weights=exposure[order])
    a = np.bincount(group, weights=actual[order])
    if a.sum() <= 0:
        raise ModelDataError("no losses to sort")
    x, y = np.r_[0, np.cumsum(e) / e.sum()], np.r_[0, np.cumsum(a) / a.sum()]
    return float(1 - np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1])))


@dataclass(frozen=True)
class LiftBucket:
    bucket: int
    exposure: float
    predicted: float  # per unit of exposure
    actual: float
    current: float | None = None  # today's rates, scaled to the same total loss


def _buckets(order_by: np.ndarray, exposure: np.ndarray, n: int) -> np.ndarray:
    order = np.argsort(order_by, kind="stable")
    mid = np.cumsum(exposure[order]) - exposure[order] / 2
    out = np.empty(len(order), np.int64)
    out[order] = np.minimum((mid / exposure.sum() * n).astype(int), n - 1)
    return out


def _bucket_rows(which: np.ndarray, n: int, exposure, predicted, actual, current=None) -> tuple[LiftBucket, ...]:
    e, p, a = (np.bincount(which, weights=x, minlength=n) for x in (exposure, predicted, actual))
    c = None if current is None else np.bincount(which, weights=current, minlength=n)
    return tuple(LiftBucket(i + 1, float(e[i]), float(p[i] / e[i]), float(a[i] / e[i]), None if c is None else float(c[i] / e[i]))
                 for i in range(n) if e[i] > 0)


def lift(actual: np.ndarray, predicted: np.ndarray, exposure: np.ndarray, buckets: int = 10) -> tuple[LiftBucket, ...]:
    """Equal-exposure groups from lowest to highest prediction: does actual loss climb with it?

    ``actual`` and ``predicted`` are totals per row (not per unit of exposure).
    """
    return _bucket_rows(_buckets(predicted / exposure, exposure, buckets), buckets, exposure, predicted, actual)


@dataclass(frozen=True)
class DoubleLift:
    buckets: tuple[LiftBucket, ...]  # sorted by model / current: most overpriced today first
    model_error: float  # exposure-weighted average absolute error of the model, as a share of average loss
    current_error: float

    @property
    def model_wins(self) -> bool:
        return self.model_error < self.current_error


def double_lift(actual: np.ndarray, predicted: np.ndarray, current: np.ndarray, exposure: np.ndarray,
                buckets: int = 10) -> DoubleLift:
    """Where the model and today's rates disagree, which one is right?

    ``current`` is premium at current rates per row. Both are scaled to the
    actual total, so only the spread between risks is compared.
    """
    total = actual.sum()
    if not (current > 0).all():
        raise ModelDataError("current premium must be above 0 on every row")
    p, c = predicted * total / predicted.sum(), current * total / current.sum()
    b = _bucket_rows(_buckets(p / c, exposure, buckets), buckets, exposure, p, actual, c)
    e, mean = np.array([x.exposure for x in b]), total / exposure.sum()
    err = lambda f: float(sum(w * abs(f(x) - x.actual) for w, x in zip(e, b)) / e.sum() / mean)
    return DoubleLift(b, err(lambda x: x.predicted), err(lambda x: x.current))


@dataclass(frozen=True)
class LevelCheck:
    level: Any
    exposure: float
    actual: float  # per unit
    expected: float
    ratio: float  # actual / expected
    claims: float | None = None


def actual_vs_expected(values: Sequence[Any], actual: np.ndarray, predicted: np.ndarray, exposure: np.ndarray,
                       claims: np.ndarray | None = None) -> tuple[LevelCheck, ...]:
    """By level of any variable, in the model or not. A pattern in one left out says it is missing."""
    vals = list(values)
    levels = sorted(set(vals), key=lambda v: (isinstance(v, str), getattr(v, "low", v) if getattr(v, "low", v) is not None else -math.inf))
    at = {v: i for i, v in enumerate(levels)}
    code, n = np.array([at[v] for v in vals]), len(levels)
    e, a, p = (np.bincount(code, weights=x, minlength=n) for x in (exposure, actual, predicted))
    c = None if claims is None else np.bincount(code, weights=claims, minlength=n)
    return tuple(LevelCheck(v, float(e[i]), float(a[i] / e[i]), float(p[i] / e[i]), float(a[i] / p[i]) if p[i] else math.nan,
                            None if c is None else float(c[i])) for v, i in at.items())


@dataclass(frozen=True)
class StabilityRow:
    level: Any
    overall: float
    by_period: Mapping[Any, float]  # relativity fitted on that period alone
    p_value: float | None  # chance of differences this large if the true factor never moved


def stability(fitted: Fit, data: Any, term: str, period: str) -> tuple[StabilityRow, ...]:
    """The term's factors refitted on each period, everything else about the model unchanged.

    The test asks whether the periods differ by more than their standard errors
    explain. It treats the periods as independent.
    """
    from scipy.stats import chi2
    t = fitted.model.term(term)
    if not isinstance(t, Factor):
        raise ValueError("stability is shown for terms with levels; band the curve to look at it")
    cols = as_columns(data)
    found: dict[Any, dict[Any, Any]] = {}
    for p in sorted(set(cols[period].tolist())):
        part = rows(cols, np.array([v == p for v in cols[period].tolist()]))
        present = set(t.level_of(part[t.variable]).tolist())
        if t.base not in present:
            continue
        # let each period keep only the levels it has, with the same base
        terms = tuple(_only_present(u, part) for u in fitted.spec.terms if not isinstance(u, Interaction))
        m = fit(replace(fitted.spec, terms=terms), part).model
        found[p] = {r.level: r for r in m.relativities(term)}
    out = []
    for r in fitted.model.relativities(term):
        by = {p: f[r.level] for p, f in found.items() if r.level in f and f[r.level].standard_error}
        p_value = None
        if len(by) > 1:
            b = np.array([math.log(x.relativity) for x in by.values()])
            w = np.array([x.standard_error ** -2 for x in by.values()])
            p_value = float(chi2.sf(np.sum(w * (b - b @ w / w.sum()) ** 2), len(by) - 1))
        out.append(StabilityRow(r.level, r.relativity, {p: f[r.level].relativity for p, f in found.items() if r.level in f}, p_value))
    return tuple(out)


def _only_present(t: Any, part: Mapping[str, np.ndarray]) -> Any:
    if not isinstance(t, Factor):
        return t
    here = set(t.level_of(part[t.variable]).tolist())
    levels = tuple(v for v in t.levels if v in here)
    return replace(t, levels=levels, base=t.base if t.base in levels else None)


@dataclass(frozen=True)
class Validation:
    """Out-of-sample results: the model is refitted without the held-out rows."""

    train_rows: int
    test_rows: int
    actual_over_expected: float  # on the held-out rows, before any rescaling
    gini_model: float
    gini_current: float | None
    gini_train: float  # on the rows it was fitted to; a big drop on the test rows means overfitting
    deviance_explained: float  # on the held-out rows, against a flat rate
    lift: tuple[LiftBucket, ...]
    double_lift: DoubleLift | None
    by_level: Mapping[str, tuple[LevelCheck, ...]]
    trained: Fit


def validate(spec: ModelSpec, data: Any, test: np.ndarray, *, current: str | None = None,
             also_check: Sequence[str] = (), buckets: int = 10) -> Validation:
    """Refit on the rows outside ``test`` and measure on the rows inside it.

    ``current`` names premium at current rate level (the column to beat).
    ``also_check`` adds variables that are not in the model to the by-level view.
    """
    cols = as_columns(data)
    test = np.asarray(test, bool)
    if not test.any() or test.all():
        raise ModelDataError("the split leaves nothing to train on or nothing to test on")
    trained = fit(spec, rows(cols, ~test))
    out = rows(cols, test)
    exposure, actual = numeric(out[spec.exposure], spec.exposure), numeric(out[spec.target], spec.target)
    ok = exposure > 0
    if spec.family == "gamma":
        ok &= actual > 0
    if not ok.any():
        raise ModelDataError("the held-out rows have nothing to measure")
    out, exposure, actual = rows(out, ok), exposure[ok], actual[ok]
    predicted = trained.model.predict(out) * exposure
    p = trained.model.power
    flat = np.full(len(actual), actual.sum() / exposure.sum())
    y = actual / exposure
    cur = None if current is None else numeric(out[current], current)
    inside = rows(cols, ~test)
    fitted = trained.fitted
    keep = trained.used
    e_in, a_in = numeric(inside[spec.exposure], spec.exposure)[keep], numeric(inside[spec.target], spec.target)[keep]
    levels: dict[str, tuple[LevelCheck, ...]] = {}
    for t in trained.spec.terms:
        if isinstance(t, Factor):
            levels[t.name] = actual_vs_expected(t.level_of(out[t.variable]).tolist(), actual, predicted, exposure)
    for v in also_check:
        levels[v] = actual_vs_expected(out[v].tolist(), actual, predicted, exposure)
    return Validation(
        int((~test).sum()), int(ok.sum()), float(actual.sum() / predicted.sum()),
        gini(actual, predicted / exposure, exposure), None if cur is None else gini(actual, cur / exposure, exposure),
        gini(a_in, fitted[keep], e_in),
        1 - deviance(y, predicted / exposure, exposure, p) / deviance(y, flat, exposure, p),
        lift(actual, predicted, exposure, buckets),
        None if cur is None else double_lift(actual, predicted, cur, exposure, buckets), levels, trained,
    )


def review_statistics(fitted: Fit, validation: Validation | None = None) -> dict[str, Any]:
    """The numbers a regulator usually asks for about a filed model, in one place.

    Covers the model form, every coefficient with its standard error, p-value and
    interval, whole-term tests, fit measures, data warnings and out-of-sample
    results. What a model review needs in words (purpose, data sources, why each
    variable is sensible) has to be written by a person.
    """
    m = fitted.model
    factors = {}
    for t in m.terms:
        if isinstance(t, Factor):
            factors[t.name] = [vars(r) for r in m.relativities(t.name)]
    out: dict[str, Any] = {
        "form": {"family": m.family, "link": "log", "variance_power": m.power, "predicts": m.predicts,
                 "terms": [t.name for t in m.terms], "fixed_factors": [f.variable for f in m.fixed]},
        "coefficients": m.coefficient_table(),
        "factors": factors,
        "term_tests": [vars(t) for t in fitted.tests],
        "fit": dict(m.statistics),
        "warnings": list(m.warnings),
        "not_significant": [r["term"] + (f" = {r['level']}" if r["level"] else "") for r in m.coefficient_table()
                            if r["p_value"] is not None and r["p_value"] > 0.05 and r["term"] != "(Intercept)"],
    }
    if validation is not None:
        out["validation"] = {
            "train_rows": validation.train_rows, "test_rows": validation.test_rows,
            "actual_over_expected": validation.actual_over_expected,
            "gini": {"model": validation.gini_model, "current_rates": validation.gini_current, "model_on_training_data": validation.gini_train},
            "deviance_explained": validation.deviance_explained,
            "lift": [vars(b) for b in validation.lift],
            "double_lift": None if validation.double_lift is None else {
                "model_error": validation.double_lift.model_error, "current_error": validation.double_lift.current_error,
                "buckets": [vars(b) for b in validation.double_lift.buckets]},
        }
    return out
