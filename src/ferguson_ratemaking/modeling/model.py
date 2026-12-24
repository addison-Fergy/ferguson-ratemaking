"""A rating model, fitted here or imported: one object, one path into the rating plan.

Log link throughout: prediction = exp(intercept + sum of coefficients x columns)
x fixed factors. Every relativity is the ratio of two predictions, and its
standard error comes from the covariance of the same two column vectors, so
levels, bands, curves and interactions are all read the same way.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields, replace
from typing import Any, Mapping, Sequence

import numpy as np

from ..plan.tables import Band, Key, Table
from ..rounding import maybe_round
from .terms import Curve, Factor, Fixed, Interaction, Term, as_columns

FORMAT = "ferguson.glm/1"
FAMILIES = {"poisson": 1.0, "gamma": 2.0, "tweedie": None}


@dataclass(frozen=True)
class Relativity:
    level: Any
    relativity: float
    low: float | None  # confidence interval, relative to the base level
    high: float | None
    standard_error: float | None  # of the log relativity
    p_value: float | None


@dataclass(frozen=True)
class RatingModel:
    name: str
    family: str  # poisson | gamma | tweedie
    intercept: float
    terms: tuple[Term, ...]
    coefficients: tuple[tuple[float, ...], ...]  # one tuple per term, in the order of term.labels()
    fixed: tuple[Fixed, ...] = ()
    power: float = 1.0  # variance power: 1 Poisson, 2 Gamma, between for Tweedie
    covariance: tuple[tuple[float, ...], ...] | None = None  # intercept first, then coefficients in order
    dispersion: float | None = None
    predicts: str = ""  # "claim count per exposure", ...
    source: str = ""  # "fitted by Ferguson", or the imported file
    statistics: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    standard_errors: tuple[float | None, ...] | None = None  # imported without a covariance: intercept, then coefficients

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"unknown family {self.family!r}")
        if len(self.terms) != len(self.coefficients):
            raise ValueError("each term needs its coefficients")
        for t, b in zip(self.terms, self.coefficients):
            if len(t.labels()) != len(b):
                raise ValueError(f"term '{t.name}' has {len(t.labels())} columns but {len(b)} coefficients")
        if self.covariance is not None and len(self.covariance) != 1 + sum(map(len, self.coefficients)):
            raise ValueError("covariance does not match the coefficients")
        if self.standard_errors is not None and len(self.standard_errors) != 1 + sum(map(len, self.coefficients)):
            raise ValueError("standard errors do not match the coefficients")

    # ---- access ----
    def term(self, name: str) -> Term:
        return self.terms[self._position(name)]

    def _position(self, name: str) -> int:
        for i, t in enumerate(self.terms):
            if t.name == name:
                return i
        raise KeyError(f"model '{self.name}' has no term '{name}'")

    def _slice(self, i: int) -> slice:
        start = 1 + sum(len(b) for b in self.coefficients[:i])
        return slice(start, start + len(self.coefficients[i]))

    @property
    def variables(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(v for t in self.terms for v in t.variables))

    def coefficient_table(self) -> list[dict[str, Any]]:
        """One row per coefficient, as GLM software prints it."""
        se = self.standard_errors if self.covariance is None else np.sqrt(np.maximum(np.diag(np.array(self.covariance)), 0.0))
        rows = [("(Intercept)", "", self.intercept)]
        rows += [(t.name, " / ".join(l), b) for t, bs in zip(self.terms, self.coefficients) for l, b in zip(t.labels(), bs)]
        out = []
        for i, (term, level, b) in enumerate(rows):
            s = None if se is None or not se[i] else float(se[i])
            out.append({"term": term, "level": level, "coefficient": b, "standard_error": s,
                        "p_value": None if s is None else math.erfc(abs(b / s) / math.sqrt(2)),
                        "exp": math.exp(b)})
        return out

    # ---- prediction ----
    def linear_predictor(self, data: Any) -> np.ndarray:
        data = as_columns(data)
        n = len(next(iter(data.values())))
        eta = np.full(n, self.intercept)
        for t, b in zip(self.terms, self.coefficients):
            eta += t.columns(data) @ np.array(b)
        for f in self.fixed:
            eta += np.log(f.values(data))
        return eta

    def predict(self, data: Any) -> np.ndarray:
        """Expected value per unit (claims per car-year, dollars per claim, loss per exposure)."""
        return np.exp(self.linear_predictor(data))

    # ---- factors ----
    def relativities(self, name: str, levels: Sequence[Any] | None = None, base: Any = None,
                     confidence: float = 0.95) -> list[Relativity]:
        """Factors for one term, relative to its base (or to ``base``), with intervals.

        For a curve, ``levels`` are the values to read off. For an interaction
        they are pairs, and each relativity includes both main effects.
        """
        term = self.term(name)
        if levels is None:
            if isinstance(term, Interaction):
                if not (isinstance(term.a, Factor) and isinstance(term.b, Factor)):
                    raise ValueError(f"'{name}' needs the pairs of values to read off")
                levels = [(x, y) for x in term.a.levels for y in term.b.levels]
            elif isinstance(term, Curve):
                raise ValueError(f"'{name}' is a curve, so say which values to read off")
            else:
                levels = term.levels
        if base is None:
            base = (term.a.base, term.b.base) if isinstance(term, Interaction) else term.base
        rows = np.vstack([self._row(term, lv) for lv in [*levels, base]])
        d = rows[:-1] - rows[-1]
        beta = np.concatenate([[self.intercept], *(np.array(b, float) for b in self.coefficients)])
        logs = d @ beta
        ses = None
        if self.covariance is not None:
            ses = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, np.array(self.covariance), d), 0.0))
        elif self.standard_errors is not None:
            # Without the covariance, only a single coefficient against the model's own base has a known error.
            ses = [_single(row, self.standard_errors) for row in d]
        z = _normal_quantile((1 + confidence) / 2)
        out = []
        for i, lv in enumerate(levels):
            b, s = float(logs[i]), None if ses is None or ses[i] is None else float(ses[i])
            out.append(Relativity(lv, math.exp(b), None if s is None else math.exp(b - z * s),
                                  None if s is None else math.exp(b + z * s), s,
                                  None if not s else math.erfc(abs(b / s) / math.sqrt(2))))
        return out

    def _row(self, term: Term, level: Any) -> np.ndarray:
        """The model row that isolates ``term`` at ``level`` (its main effects too, for an interaction)."""
        parts = {}
        if isinstance(term, Interaction):
            parts = {term.a.name: _one(term.a, level[0]), term.b.name: _one(term.b, level[1])}
            parts[term.name] = (parts[term.a.name][:, None] * parts[term.b.name][None, :]).reshape(-1)
        else:
            parts[term.name] = _one(term, level)
        row = np.zeros(1 + sum(map(len, self.coefficients)))
        for i, t in enumerate(self.terms):
            if t.name in parts:
                row[self._slice(i)] = parts[t.name]
        return row

    def base_value(self) -> float:
        """The prediction for a risk at every base level, before fixed factors."""
        return math.exp(self.intercept)

    # ---- save and load ----
    def to_dict(self) -> dict[str, Any]:
        def enc(x: Any) -> Any:
            if isinstance(x, Band):
                return {"band": [x.low, x.high]}
            if isinstance(x, (Factor, Curve, Interaction, Fixed)):
                return {"term": type(x).__name__.lower(), **{f.name: enc(getattr(x, f.name)) for f in fields(x)}}
            if isinstance(x, Mapping):
                return {str(k): enc(v) for k, v in x.items()}
            if isinstance(x, (tuple, list)):
                return [enc(v) for v in x]
            return x.item() if hasattr(x, "item") else x
        return {"format": FORMAT, **{f.name: enc(getattr(self, f.name)) for f in fields(self)}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RatingModel":
        if d.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file (format is {d.get('format')!r})")
        kinds = {"factor": Factor, "curve": Curve, "interaction": Interaction, "fixed": Fixed}

        def dec(x: Any) -> Any:
            if isinstance(x, dict) and "band" in x:
                return Band(*x["band"])
            if isinstance(x, dict) and "term" in x:
                return kinds[x["term"]](**{k: dec(v) for k, v in x.items() if k != "term"})
            if isinstance(x, list):
                return tuple(dec(v) for v in x)
            return x
        return cls(**{k: dict(v) if k == "statistics" else dec(v) for k, v in d.items() if k != "format"})

    def dumps(self) -> str:
        return json.dumps(self.to_dict(), indent=1, allow_nan=False)

    @classmethod
    def loads(cls, text: str) -> "RatingModel":
        return cls.from_dict(json.loads(text))


def _one(term: Factor | Curve, level: Any) -> np.ndarray:
    if isinstance(term, Factor):
        if level not in term.levels:
            raise KeyError(f"'{term.variable}' has no level {level!r}")
        return np.array([1.0 if v == level else 0.0 for v in term.fitted_levels])
    return term.columns({term.variable: [level]})[0]


def _single(row: np.ndarray, errors: Sequence[float | None]) -> float | None:
    at = np.flatnonzero(row)
    if len(at) == 0:
        return 0.0
    e = errors[at[0]] if len(at) == 1 else None
    return None if e is None else abs(float(row[at[0]])) * e


def _normal_quantile(p: float) -> float:
    from statistics import NormalDist
    return NormalDist().inv_cdf(p)


# ---- combining models ----------------------------------------------------------

def combine_frequency_severity(frequency: RatingModel, severity: RatingModel, name: str = "") -> RatingModel:
    """Loss cost = frequency x severity: coefficients add, term by term.

    A variable in both models must be the same term in both (same levels and
    base, same knots). The covariance adds too, treating the two models as
    independent, which is the usual working assumption.
    """
    terms = list(frequency.terms)
    for t in severity.terms:
        same = next((u for u in terms if u.name == t.name), None)
        if same is None:
            terms.append(t)
        elif same != t:
            raise ValueError(f"'{t.name}' is built differently in the two models; refit one with the other's levels and base")
    coefs = []
    for t in terms:
        parts = [np.array(m.coefficients[m._position(t.name)]) for m in (frequency, severity)
                 if any(u.name == t.name for u in m.terms)]
        coefs.append(tuple(float(x) for x in sum(parts)))
    cov = None
    if frequency.covariance is not None and severity.covariance is not None:
        size = 1 + sum(map(len, coefs))
        total = np.zeros((size, size))
        starts, at = {}, 1
        for t, b in zip(terms, coefs):
            starts[t.name], at = at, at + len(b)
        for m in (frequency, severity):
            idx = [0] + [starts[t.name] + j for t, b in zip(m.terms, m.coefficients) for j in range(len(b))]
            total[np.ix_(idx, idx)] += np.array(m.covariance)
        cov = tuple(map(tuple, total.tolist()))
    return RatingModel(name or f"{frequency.name} x {severity.name}", "tweedie", frequency.intercept + severity.intercept,
                       tuple(terms), tuple(coefs), frequency.fixed + tuple(f for f in severity.fixed if f not in frequency.fixed),
                       1.5, cov, None, "loss per exposure", f"{frequency.source}; {severity.source}",
                       {}, frequency.warnings + severity.warnings)


# ---- into the rating plan --------------------------------------------------------

def factor_table(
    models: RatingModel | Mapping[str, RatingModel],
    term: str,
    *,
    table_name: str | None = None,
    values: Sequence[float] | None = None,
    decimals: int | None = 3,
) -> Table:
    """A rating plan table from a term of one model, or of one model per coverage.

    Levels become exact rows and bands become range rows. A curve becomes an
    interpolated table through ``values``, held flat past its ends when the
    curve is capped there. An interaction becomes a two-way table that already
    includes both main effects, so leave those two tables out of the plan.
    """
    by_cov = isinstance(models, Mapping)
    pairs = list(models.items()) if by_cov else [(None, models)]
    rows: list[tuple[tuple, float]] = []
    keys: tuple[Key, ...] = ()
    for cov, m in pairs:
        if by_cov and all(t.name != term for t in m.terms):
            continue
        t = m.term(term)
        k = _keys(t)
        if keys and k != keys:
            raise ValueError(f"'{term}' is not built the same way in every coverage's model")
        keys = k
        for r in m.relativities(term, values):
            cells = r.level if isinstance(r.level, tuple) else (r.level,)
            rows.append(((cov, *cells) if by_cov else cells, maybe_round(r.relativity, decimals)))
    if not rows:
        raise KeyError(f"no model has a term '{term}'")
    if by_cov:  # a coverage whose model leaves the variable out gets 1.00 at every known level, and still refuses unknown ones
        have = {c[0] for c, _ in rows}
        known = dict.fromkeys(c[1:] for c, _ in rows)
        rows += [((cov, *rest), 1.0) for cov, _ in pairs if cov not in have for rest in known]
    interp = any(k.kind == "interpolate" for k in keys)
    return Table(table_name or term, (Key("coverage"), *keys) if by_cov else keys, tuple(rows),
                 interpolation_decimals=decimals if interp else None, decimals=decimals)


def _keys(t: Term) -> tuple[Key, ...]:
    if isinstance(t, Interaction):
        return _keys(t.a) + _keys(t.b)
    if isinstance(t, Curve):
        return (Key(t.variable, "interpolate"),)
    return (Key(t.variable, "range", closed="left") if t.breaks else Key(t.variable),)


def ungrouped(term: Factor) -> dict[Any, Any]:
    """Original level -> fitted level, for printing a grouped factor on the carrier's own levels."""
    inside = {g for _, g in term.groups}
    out = {v: v for v in term.levels if v not in inside}
    return out | dict(term.groups)


def rebase(model: RatingModel, term: str, base: Any) -> RatingModel:
    """The same model with another base level. Every prediction is unchanged."""
    i = model._position(term)
    t = model.terms[i]
    if not isinstance(t, Factor):
        raise ValueError("only a factor with levels can be rebased; set base= on a curve")
    if any(isinstance(u, Interaction) and term in (u.a.name, u.b.name) for u in model.terms):
        raise ValueError(f"'{term}' is in an interaction; refit with the base you want")
    if base not in t.levels:
        raise KeyError(f"'{term}' has no level {base!r}")
    new_t = replace(t, base=base)
    old = dict(zip(t.fitted_levels, model.coefficients[i])) | {t.base: 0.0}
    size = 1 + sum(map(len, model.coefficients))
    a = np.eye(size)  # new coefficients = a @ old coefficients
    sl = model._slice(i)
    pos = {v: sl.start + j for j, v in enumerate(t.fitted_levels)}
    if base != t.base:
        a[0, pos[base]] = 1.0
    for j, v in enumerate(new_t.fitted_levels):
        a[sl.start + j] = 0.0
        if v != t.base:
            a[sl.start + j, pos[v]] = 1.0
        if base != t.base:
            a[sl.start + j, pos[base]] -= 1.0
    cov = None if model.covariance is None else tuple(map(tuple, (a @ np.array(model.covariance) @ a.T).tolist()))
    coefs = list(model.coefficients)
    coefs[i] = tuple(old[v] - old[base] for v in new_t.fitted_levels)
    terms = list(model.terms)
    terms[i] = new_t
    return replace(model, intercept=model.intercept + old[base], terms=tuple(terms), coefficients=tuple(coefs), covariance=cov,
                   standard_errors=model.standard_errors if base == t.base else None)
