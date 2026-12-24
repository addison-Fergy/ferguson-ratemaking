"""What goes into a rating model: levels, bands, curves, interactions, fixed factors.

Each term turns policy columns into the model's columns. The same code is used
to fit, to predict and to read factors back out, so they cannot drift apart.
A term is data (frozen, comparable, saved with the model).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence, Union

import numpy as np

from ..plan.tables import Band

CURVES = ("linear", "log", "polynomial", "hinge", "spline")


class ModelDataError(ValueError):
    """The data cannot support what was asked of it."""


@dataclass(frozen=True)
class Factor:
    """A category, or a number cut into bands. One coefficient per level except the base.

    ``groups`` merges levels before fitting: ``{"A": "A-C", "B": "A-C"}``.
    ``breaks`` bands a number: (25, 65) gives under 25, 25 to under 65, 65 and over.
    ``levels`` and ``base`` are filled in from the data when left out; the base
    defaults to the level with the most exposure.
    """

    variable: str
    levels: tuple[Any, ...] = ()
    base: Any = None
    groups: tuple[tuple[Any, Any], ...] = ()
    breaks: tuple[float, ...] = ()

    @property
    def name(self) -> str:
        return self.variable

    @property
    def variables(self) -> tuple[str, ...]:
        return (self.variable,)

    def level_of(self, values: Any) -> np.ndarray:
        """Each row's level, after banding and grouping (object array)."""
        if self.breaks:
            x = numeric(values, self.variable)
            edges = [None, *self.breaks, None]
            bands = [Band(a, b) for a, b in zip(edges, edges[1:])]
            out = np.empty(len(bands), object)
            out[:] = bands
            return out[np.searchsorted(self.breaks, x, side="right")]
        a = np.asarray(values, dtype=object)
        if any(_blank(v) for v in set(a.tolist())):
            raise ModelDataError(f"'{self.variable}' has blank values; give them a level or drop the rows")
        if self.groups:
            g = dict(self.groups)
            a = np.array([g.get(v, v) for v in a.tolist()] + [None], dtype=object)[:-1]
        return a

    def freeze(self, values: Any, weight: np.ndarray) -> "Factor":
        lv = self.level_of(values)
        total: dict[Any, float] = {}
        for v, w in zip(lv.tolist(), weight.tolist()):
            total[v] = total.get(v, 0.0) + w
        if self.breaks:
            edges = [None, *self.breaks, None]
            found = [b for b in (Band(a, c) for a, c in zip(edges, edges[1:])) if b in total]
        else:
            found = sorted(total, key=lambda v: (isinstance(v, str), v))
        levels = self.levels or tuple(found)
        base = self.base if self.base is not None else max(levels, key=lambda v: total.get(v, 0.0))
        if base not in levels:
            raise ModelDataError(f"base level {base!r} of '{self.variable}' is not in the data")
        return replace(self, levels=levels, base=base)

    @property
    def fitted_levels(self) -> tuple[Any, ...]:
        return tuple(v for v in self.levels if v != self.base)

    def labels(self) -> list[tuple[str, ...]]:
        return [(level_text(v),) for v in self.fitted_levels]

    def columns(self, data: Mapping[str, Any]) -> np.ndarray:
        lv = self.level_of(data[self.variable])
        at = {v: i for i, v in enumerate(self.fitted_levels)} | {self.base: -1}
        new = sorted({level_text(v) for v in set(lv.tolist()) if v not in at})
        if new:
            raise ModelDataError(f"'{self.variable}' has levels the model was not built with: {', '.join(new[:5])}")
        codes = np.array([at[v] for v in lv.tolist()], np.int64)
        out = np.zeros((len(codes), len(self.fitted_levels)))
        hit = codes >= 0
        out[np.flatnonzero(hit), codes[hit]] = 1.0
        return out


@dataclass(frozen=True)
class Curve:
    """A number used as a number.

    ``linear``, ``log``, ``polynomial`` (``degree``), ``hinge`` (a line whose slope
    changes at each knot) or ``spline`` (restricted cubic: smooth, and straight
    beyond the outer knots; needs 3 or more knots, filled in from the data when
    left out). ``low`` and ``high`` hold the curve flat outside a range. ``base``
    is the value whose relativity is 1.00 (default: the weighted median).
    """

    variable: str
    kind: str = "linear"
    degree: int = 2
    knots: tuple[float, ...] = ()
    low: float | None = None
    high: float | None = None
    base: float | None = None
    scale: float = 1.0  # x is divided by this first, for numerical comfort

    def __post_init__(self) -> None:
        if self.kind not in CURVES:
            raise ValueError(f"unknown curve {self.kind!r}")
        if list(self.knots) != sorted(set(self.knots)):
            raise ValueError("knots must increase")

    @property
    def name(self) -> str:
        return self.variable

    @property
    def variables(self) -> tuple[str, ...]:
        return (self.variable,)

    def freeze(self, values: Any, weight: np.ndarray) -> "Curve":
        x = np.clip(numeric(values, self.variable), -np.inf if self.low is None else self.low,
                    np.inf if self.high is None else self.high)
        order = np.argsort(x)
        cum = np.cumsum(weight[order]) / weight.sum()

        def quantile(q: float) -> float:
            return float(x[order][min(np.searchsorted(cum, q), len(x) - 1)])

        knots = self.knots
        if self.kind == "spline" and not knots:
            knots = tuple(sorted({quantile(q) for q in (0.05, 0.275, 0.5, 0.725, 0.95)}))
        if self.kind == "spline" and len(knots) < 3:
            raise ModelDataError(f"'{self.variable}' needs at least 3 distinct spline knots")
        if self.kind == "hinge" and not knots:
            raise ModelDataError(f"'{self.variable}': a hinge curve needs its knots")
        if self.kind == "log" and x.min() <= 0:
            raise ModelDataError(f"'{self.variable}' has values at or below 0, so it has no log; set low=")
        scale = self.scale
        if scale == 1.0 and self.kind in ("polynomial", "spline"):
            scale = max(float(np.abs(x).max()), 1e-12)
        return replace(self, knots=knots, base=quantile(0.5) if self.base is None else self.base, scale=scale)

    def basis(self, values: Any) -> np.ndarray:
        x = np.clip(numeric(values, self.variable), -np.inf if self.low is None else self.low,
                    np.inf if self.high is None else self.high)
        if self.kind == "log":
            if len(x) and x.min() <= 0:
                raise ModelDataError(f"'{self.variable}' has values at or below 0, so it has no log")
            return np.log(x / self.scale)[:, None]
        x = x / self.scale
        k = np.array(self.knots) / self.scale
        if self.kind == "polynomial":
            return np.column_stack([x ** (p + 1) for p in range(self.degree)])
        if self.kind == "hinge":
            return np.column_stack([x, *(np.maximum(0.0, x - t) for t in k)])
        if self.kind == "spline":
            def cube(t: float) -> np.ndarray:
                return np.maximum(0.0, x - t) ** 3
            last, prev = k[-1], k[-2]
            return np.column_stack([x, *((cube(t) - cube(prev) * (last - t) / (last - prev)
                                          + cube(last) * (prev - t) / (last - prev)) / (last - k[0]) ** 2 for t in k[:-2])])
        return x[:, None]

    def labels(self) -> list[tuple[str, ...]]:
        n = {"linear": 1, "log": 1, "polynomial": self.degree, "hinge": 1 + len(self.knots),
             "spline": max(len(self.knots) - 1, 1)}[self.kind]
        return [(f"{self.kind}" if n == 1 else f"{self.kind} {i + 1}",) for i in range(n)]

    def columns(self, data: Mapping[str, Any]) -> np.ndarray:
        """Measured from the base value, so the intercept is the base risk."""
        return self.basis(data[self.variable]) - self.basis([self.base])


@dataclass(frozen=True)
class Interaction:
    """The effect of two terms together, on top of each one's own effect."""

    a: Union[Factor, Curve]
    b: Union[Factor, Curve]

    @property
    def name(self) -> str:
        return f"{self.a.name} x {self.b.name}"

    @property
    def variables(self) -> tuple[str, ...]:
        return self.a.variables + self.b.variables

    def labels(self) -> list[tuple[str, ...]]:
        return [x + y for x in self.a.labels() for y in self.b.labels()]

    def columns(self, data: Mapping[str, Any]) -> np.ndarray:
        x, y = self.a.columns(data), self.b.columns(data)
        return (x[:, :, None] * y[:, None, :]).reshape(len(x), -1)


Term = Union[Factor, Curve, Interaction]


@dataclass(frozen=True)
class Fixed:
    """A factor held at a given value while the rest of the model fits around it.

    ``factors`` maps levels to factors (current deductible relativities, say). Left
    empty, the column itself holds each row's factor, such as a trend or
    development factor.
    """

    variable: str
    factors: tuple[tuple[Any, float], ...] = ()

    def values(self, data: Mapping[str, Any]) -> np.ndarray:
        if self.factors:
            f = dict(self.factors)
            raw = np.asarray(data[self.variable], dtype=object).tolist()
            new = sorted({str(v) for v in set(raw) if v not in f})
            if new:
                raise ModelDataError(f"no fixed factor for '{self.variable}' = {', '.join(new[:5])}")
            out = np.array([f[v] for v in raw], float)
        else:
            out = numeric(data[self.variable], self.variable)
        if len(out) and out.min() <= 0:
            raise ModelDataError(f"fixed factors for '{self.variable}' must be above 0")
        return out


def level_text(level: Any) -> str:
    """How a level is printed. Model bands include their lower end and stop short of the upper."""
    if not isinstance(level, Band):
        return str(level)
    if level.low is None:
        return "all" if level.high is None else f"under {level.high:g}"
    return f"{level.low:g} and over" if level.high is None else f"{level.low:g} to under {level.high:g}"


def numeric(values: Any, name: str) -> np.ndarray:
    try:
        x = np.asarray(values, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        raise ModelDataError(f"'{name}' has values that are not numbers") from None
    if not np.isfinite(x).all():
        raise ModelDataError(f"'{name}' has {int((~np.isfinite(x)).sum())} blank or infinite values")
    return x


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def as_columns(data: Any) -> dict[str, np.ndarray]:
    """A DataFrame, or a mapping of columns, as named arrays."""
    names: Sequence[str] = list(data.columns) if hasattr(data, "columns") else list(data)
    out = {str(c): (data[c].to_numpy() if hasattr(data[c], "to_numpy") else np.asarray(data[c])) for c in names}
    if len({len(v) for v in out.values()}) > 1:
        raise ModelDataError("columns differ in length")
    return out
