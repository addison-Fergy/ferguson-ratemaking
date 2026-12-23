"""Fit claim frequency, severity and loss cost models (needs numpy, scipy and glum).

The coefficients come from glum, an open-source GLM library; standard errors,
tests and fit statistics are computed here from its solution. Everything is
deterministic: same data and same specification, same model.
"""
from __future__ import annotations

import math
import warnings as _warnings
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np

from .model import RatingModel
from .terms import Curve, Factor, Fixed, Interaction, ModelDataError, Term, as_columns, level_text, numeric


@dataclass(frozen=True)
class ModelSpec:
    """What to fit. ``target`` divided by ``exposure`` is modelled, weighted by ``exposure``.

    * frequency: ``ModelSpec.frequency(terms, claims="claims", exposure="car_years")``
    * severity: ``ModelSpec.severity(terms, loss="loss", claims="claims")``
    * loss cost: ``ModelSpec.loss_cost(terms, loss="loss", exposure="car_years")``
    """

    name: str
    family: str
    target: str
    exposure: str
    terms: tuple[Term, ...]
    fixed: tuple[Fixed, ...] = ()
    power: float | None = None  # Tweedie only; None estimates it from the data
    dispersion: float | None = None  # None estimates it (Pearson); 1.0 is the textbook Poisson assumption
    thin_claims: float = 30.0  # warn about levels with fewer claims than this
    claims: str | None = None  # claim counts, for the thin-data checks on a loss cost model

    @classmethod
    def frequency(cls, terms: Sequence[Term], claims: str, exposure: str, name: str = "frequency", **kw: Any) -> "ModelSpec":
        return cls(name, "poisson", claims, exposure, tuple(terms), power=1.0, claims=claims, **kw)

    @classmethod
    def severity(cls, terms: Sequence[Term], loss: str, claims: str, name: str = "severity", **kw: Any) -> "ModelSpec":
        return cls(name, "gamma", loss, claims, tuple(terms), power=2.0, claims=claims, **kw)

    @classmethod
    def loss_cost(cls, terms: Sequence[Term], loss: str, exposure: str, name: str = "loss cost", **kw: Any) -> "ModelSpec":
        return cls(name, "tweedie", loss, exposure, tuple(terms), **kw)


@dataclass(frozen=True)
class TermTest:
    """Does the whole term earn its place? (all its coefficients at once)"""

    term: str
    parameters: int
    chi_square: float  # Wald statistic, already divided by the dispersion
    p_value: float


@dataclass(frozen=True)
class Fit:
    model: RatingModel
    spec: ModelSpec  # with levels, bases and knots filled in
    tests: tuple[TermTest, ...]
    rows: int
    fitted: np.ndarray = field(repr=False, compare=False, default=None)  # expected value per unit, by input row
    used: np.ndarray = field(repr=False, compare=False, default=None)  # rows that entered the fit

    @property
    def statistics(self) -> Mapping[str, Any]:
        return self.model.statistics


PREDICTS = {"poisson": "claims per exposure", "gamma": "loss per claim", "tweedie": "loss per exposure"}


def prepare(spec: ModelSpec, data: Any) -> tuple[ModelSpec, dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Check the data and settle the specification: (spec, rows used, y, weight, mask, warnings)."""
    cols = as_columns(data)
    need = {spec.target, spec.exposure, *(v for t in spec.terms for v in t.variables), *(f.variable for f in spec.fixed)}
    if spec.claims:
        need.add(spec.claims)
    gone = sorted(need - set(cols))
    if gone:
        raise ModelDataError(f"the data has no column {', '.join(gone)}")
    names = [t.name for t in spec.terms]
    if len(set(names)) != len(names):
        raise ModelDataError("a term appears twice")
    for t in spec.terms:
        if isinstance(t, Interaction):
            for side in (t.a, t.b):
                if side.name not in names:
                    raise ModelDataError(f"the interaction '{t.name}' needs '{side.name}' in the model on its own too")
    target, weight = numeric(cols[spec.target], spec.target), numeric(cols[spec.exposure], spec.exposure)
    notes: list[str] = []
    if (weight < 0).any():
        raise ModelDataError(f"{int((weight < 0).sum())} rows have negative {spec.exposure}")
    if (target < 0).any():
        raise ModelDataError(f"{int((target < 0).sum())} rows have negative {spec.target}; net them before modelling")
    used = weight > 0
    if spec.family == "gamma":
        zero = used & (target <= 0)
        if zero.any():
            notes.append(f"{int(zero.sum())} rows with claims but no loss were left out of the severity model")
        used &= target > 0
    else:
        lost = ~used & (target > 0)
        if lost.any():
            raise ModelDataError(f"{int(lost.sum())} rows have {spec.target} but no {spec.exposure}")
        if (~used).any():
            notes.append(f"{int((~used).sum())} rows with no {spec.exposure} were left out")
    if not used.any() or target[used].sum() <= 0:
        raise ModelDataError(f"no {spec.target} to model")
    cols = {k: v[used] for k, v in cols.items()}
    y, w = target[used] / weight[used], weight[used]
    # Settle main effects first, then let interactions use the same levels, bases and knots.
    main = {t.name: t.freeze(cols[t.variable], w) for t in spec.terms if not isinstance(t, Interaction)}
    terms = tuple(replace(t, a=main[t.a.name], b=main[t.b.name]) if isinstance(t, Interaction) else main[t.name]
                  for t in spec.terms)
    return replace(spec, terms=terms), cols, y, w, used, notes


def fit(spec: ModelSpec, data: Any) -> Fit:
    """Fit the model. Problems a modeller should see are in ``model.warnings``."""
    spec, cols, y, w, used, notes = prepare(spec, data)
    if spec.family == "tweedie" and spec.power is None:
        spec = replace(spec, power=estimate_power(spec, cols, y, w))
    if spec.family == "tweedie" and not 1.0 < spec.power < 2.0:
        raise ValueError("the Tweedie power must be between 1 and 2")
    p = float(spec.power)
    notes += _thin(spec, cols, y, w)
    x, offset, yc, wc, back = _design(spec, cols, y, w)
    beta, cov, aliased = _solve(x, yc, wc, offset, p)
    claimless = set(_claimless(x, yc, wc))
    for col in aliased:
        why = "has no claims" if col in claimless else "cannot be told apart from the other terms"
        notes.append(f"{_label(spec, col)} {why}, so its effect is set to none (1.00)")
    mu = np.exp(np.asarray(x @ beta).reshape(-1) + offset)[back]
    k = len(beta) - len(aliased)
    pearson = float(np.sum(w * (y - mu) ** 2 / mu ** p) / max(len(y) - k, 1))
    phi = pearson if spec.dispersion is None else float(spec.dispersion)
    cov = cov * phi
    coefs, at = [], 1
    for t in spec.terms:
        n = len(t.labels())
        coefs.append(tuple(beta[at:at + n].tolist()))
        at += n
    held = np.exp(offset)[back]
    base_mu = held * _flat(y, w, held, p)
    dev, null_dev = deviance(y, mu, w, p), deviance(y, base_mu, w, p)
    ll = log_likelihood(spec.family, y, mu, w, p, phi)
    stats = {
        "rows": int(len(y)), "parameters": k, "exposure": float(w.sum()), "target": float(y @ w),
        "deviance": dev, "null_deviance": null_dev, "deviance_explained": 1.0 - dev / null_dev if null_dev > 0 else 0.0,
        "pearson_dispersion": pearson, "dispersion_used": phi, "log_likelihood": ll,
        "aic": 2 * k - 2 * ll, "bic": k * math.log(len(y)) - 2 * ll,
        "actual_over_expected": float(y @ w) / float(mu @ w),
    }
    notes += _overlap(spec, cols, w)
    model = RatingModel(
        spec.name, spec.family, float(beta[0]), spec.terms, tuple(coefs), spec.fixed, p,
        tuple(map(tuple, cov.tolist())), phi, PREDICTS[spec.family], "fitted by Ferguson", stats, tuple(notes),
    )
    everywhere = np.full(len(used), np.nan)
    everywhere[used] = mu
    return Fit(model, spec, tuple(_term_tests(model, set(aliased))), len(y), everywhere, used)


# ---- the numbers behind a fit ----------------------------------------------------

def _design(spec: ModelSpec, cols: Mapping[str, np.ndarray], y: np.ndarray, w: np.ndarray):
    """Model columns with identical rows merged (same answer, far fewer rows).

    Returns (matrix, offset, mean target, weight, merged row of each input row).
    """
    from scipy import sparse
    main = [t for t in spec.terms if not isinstance(t, Interaction)]
    combo = np.zeros(len(y), np.int64)
    for v in [_codes(cols[t.variable], t) for t in main] + [_codes(f.values(cols), None) for f in spec.fixed]:
        combo = combo * (int(v.max()) + 1) + v
        _, combo = np.unique(combo, return_inverse=True)
        combo = combo.reshape(-1)
    _, first, back = np.unique(combo, return_index=True, return_inverse=True)
    back = back.reshape(-1)
    small = {k: v[first] for k, v in cols.items()}
    wc = np.bincount(back, weights=w)
    yc = np.bincount(back, weights=w * y) / wc
    offset = np.zeros(len(first))
    for f in spec.fixed:
        offset += np.log(f.values(small))
    x = sparse.hstack([sparse.csr_matrix(np.ones((len(first), 1))), *(sparse.csr_matrix(t.columns(small)) for t in spec.terms)],
                      format="csc")
    return x, offset, yc, wc, back


def _codes(values: np.ndarray, term: Term | None) -> np.ndarray:
    if isinstance(term, Factor):
        at: dict[Any, int] = {}
        return np.array([at.setdefault(v, len(at)) for v in term.level_of(values).tolist()], np.int64)
    return np.unique(numeric(values, getattr(term, "name", "fixed factor")), return_inverse=True)[1].reshape(-1)


def _flat(y: np.ndarray, w: np.ndarray, offset_factor: np.ndarray, p: float) -> float:
    """The best single multiplier on the fixed factors."""
    return float(np.sum(w * y * offset_factor ** (1 - p)) / np.sum(w * offset_factor ** (2 - p)))


def _solve(x: Any, y: np.ndarray, w: np.ndarray, offset: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """(coefficients, unscaled covariance, columns that carry no information of their own)."""
    from glum import GeneralizedLinearRegressor, TweedieDistribution
    # A level with no claims has no finite log-link coefficient: treat it like an aliased column.
    empty = _claimless(x, y, w)
    keep = [j for j in range(x.shape[1]) if j not in empty]
    keep = _independent(x, w, keep)
    aliased = [j for j in range(x.shape[1]) if j not in keep]
    beta = np.zeros(x.shape[1])
    if len(keep) == 1:
        beta[0] = math.log(_flat(y, w, np.exp(offset), p))
    else:
        family = "poisson" if p == 1 else "gamma" if p == 2 else TweedieDistribution(p)
        design = x[:, keep[1:]].toarray() if x.shape[0] * len(keep) < 5e7 else x[:, keep[1:]]
        reg = GeneralizedLinearRegressor(alpha=0, family=family, link="log", fit_intercept=True, gradient_tol=1e-9,
                                         max_iter=300, solver="irls-ls")
        with _warnings.catch_warnings():  # judged by the slope below, not by the solver's own stopping rule
            _warnings.simplefilter("ignore")
            reg.fit(design, y, sample_weight=w, offset=offset)
        beta[0], beta[keep[1:]] = reg.intercept_, reg.coef_
        mu = np.exp(np.asarray(x @ beta).reshape(-1) + offset)
        xk = x[:, keep]
        slope = np.asarray(xk.T @ (w * (y - mu) * mu ** (1 - p))).reshape(-1)
        size = np.sqrt(np.asarray(xk.multiply(xk).T @ (w * mu ** (2 - p))).reshape(-1) * np.sum(w * mu ** (2 - p)))
        if not np.all(np.abs(slope) <= 1e-5 * size):
            raise ModelDataError("the fit did not settle; look for levels with very few claims")
    mu = np.exp(np.asarray(x @ beta).reshape(-1) + offset)
    xk = x[:, keep]
    info = np.asarray((xk.T @ xk.multiply((w * mu ** (2 - p))[:, None])).todense())
    d = 1 / np.sqrt(np.diag(info))
    cov = np.zeros((x.shape[1], x.shape[1]))
    cov[np.ix_(keep, keep)] = np.linalg.inv(info * d[:, None] * d[None, :]) * d[:, None] * d[None, :]
    return beta, (cov + cov.T) / 2, aliased


def _claimless(x: Any, y: np.ndarray, w: np.ndarray) -> list[int]:
    return np.flatnonzero(np.asarray((x.multiply((w * y)[:, None]) != 0).sum(axis=0)).reshape(-1) == 0).tolist()


def _independent(x: Any, w: np.ndarray, cols: Sequence[int]) -> list[int]:
    """Columns kept in order, skipping any that earlier columns already determine."""
    xs = x[:, cols]
    g = np.asarray((xs.T @ xs.multiply(w[:, None])).todense())
    d = np.sqrt(np.diag(g))
    d[d == 0] = 1.0
    g = g / d[:, None] / d[None, :]
    kept: list[int] = []
    low = np.zeros_like(g)
    for j in range(len(cols)):  # Cholesky, one column at a time
        m = len(kept)
        r = np.zeros(m)
        for a in range(m):
            r[a] = (g[kept[a], j] - low[a, :a] @ r[:a]) / low[a, a]
        rest = g[j, j] - r @ r
        if rest > 1e-9:
            low[m, :m], low[m, m] = r, math.sqrt(rest)
            kept.append(j)
    return [cols[j] for j in kept]


def deviance(y: np.ndarray, mu: np.ndarray, w: np.ndarray, p: float) -> float:
    if p == 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(y > 0, y * np.log(y / mu), 0.0)
        return float(2 * np.sum(w * (a - (y - mu))))
    if p == 2:
        return float(2 * np.sum(w * ((y - mu) / mu - np.log(y / mu))))
    return float(2 * np.sum(w * (np.maximum(y, 0) ** (2 - p) / ((1 - p) * (2 - p)) - y * mu ** (1 - p) / (1 - p)
                                 + mu ** (2 - p) / (2 - p))))


def log_likelihood(family: str, y: np.ndarray, mu: np.ndarray, w: np.ndarray, p: float, phi: float) -> float:
    from scipy.special import gammaln
    if family == "poisson":
        n = y * w
        return float(np.sum(n * np.log(mu * w) - mu * w - gammaln(n + 1)))
    if family == "gamma":
        a = w / phi
        return float(np.sum(a * np.log(a * y / mu) - a * y / mu - np.log(y) - gammaln(a)))
    return float(np.sum(_tweedie_log_density(y, mu, w, p, phi)))


def _tweedie_log_density(y: np.ndarray, mu: np.ndarray, w: np.ndarray, p: float, phi: float) -> np.ndarray:
    """Compound Poisson-Gamma density by its series (Dunn & Smyth 2005). Probability at y = 0, density above."""
    from scipy.special import gammaln, logsumexp
    f = phi / w
    out = -(mu ** (2 - p)) / (2 - p) / f
    pos = np.flatnonzero(y > 0)
    if len(pos):
        yy, ff, a = y[pos], f[pos], (2 - p) / (p - 1)
        log_z = a * np.log(yy) - a * math.log(p - 1) - (1 + a) * np.log(ff) - math.log(2 - p)
        top = np.maximum(yy ** (2 - p) / ((2 - p) * ff), 1.0)  # where the series peaks
        spread = np.sqrt(top) * 8 + 12
        lo, hi = np.maximum(np.floor(top - spread), 1), np.ceil(top + spread)
        w_log = np.empty(len(pos))
        for part in np.array_split(np.argsort(hi - lo), max(len(pos) // 2000, 1)):
            j = np.arange(int((hi - lo)[part].max()) + 1)[None, :] + lo[part][:, None]
            w_log[part] = logsumexp(j * log_z[part][:, None] - gammaln(j + 1) - gammaln(a * j), axis=1)
        out[pos] += yy * mu[pos] ** (1 - p) / (1 - p) / ff - np.log(yy) + w_log
    return out


def estimate_power(spec: ModelSpec, cols: Mapping[str, np.ndarray], y: np.ndarray, w: np.ndarray,
                   low: float = 1.05, high: float = 1.95, tolerance: float = 0.005) -> float:
    """The Tweedie power with the highest likelihood, refitting the model at each try."""
    from scipy.optimize import minimize_scalar
    if not (y == 0).any():
        raise ModelDataError("every row has losses; a loss cost model needs rows without any, or give the power")
    x, offset, yc, wc, back = _design(spec, cols, y, w)

    def worst(p: float) -> float:
        beta, _, _ = _solve(x, yc, wc, offset, p)
        mu = np.exp(np.asarray(x @ beta).reshape(-1) + offset)[back]
        start = float(np.sum(w * (y - mu) ** 2 / mu ** p) / len(y))
        best = minimize_scalar(lambda s: -float(np.sum(_tweedie_log_density(y, mu, w, p, math.exp(s)))),
                               bracket=(math.log(start) - 0.5, math.log(start) + 0.5), tol=1e-4)
        return float(best.fun)

    return round(float(minimize_scalar(worst, bounds=(low, high), method="bounded", options={"xatol": tolerance}).x), 3)


def _label(spec: ModelSpec, col: int) -> str:
    at = 1
    for t in spec.terms:
        n = len(t.labels())
        if col < at + n:
            return f"{t.name} = {' / '.join(t.labels()[col - at])}"
        at += n
    return "the intercept"


def _term_tests(model: RatingModel, aliased: set[int]) -> list[TermTest]:
    from scipy.stats import chi2
    cov = np.array(model.covariance)
    out = []
    for i, t in enumerate(model.terms):
        sl = model._slice(i)
        idx = [j for j in range(sl.start, sl.stop) if j not in aliased]
        if not idx:
            out.append(TermTest(t.name, 0, 0.0, 1.0))
            continue
        b = np.array(model.coefficients[i])[[j - sl.start for j in idx]]
        stat = float(b @ np.linalg.solve(cov[np.ix_(idx, idx)], b))
        out.append(TermTest(t.name, len(idx), stat, float(chi2.sf(stat, len(idx)))))
    return out


def _thin(spec: ModelSpec, cols: Mapping[str, np.ndarray], y: np.ndarray, w: np.ndarray) -> list[str]:
    counts = numeric(cols[spec.claims], spec.claims) if spec.claims else np.where(y > 0, 1.0, 0.0)
    out = []
    for t in spec.terms:
        if not isinstance(t, Factor):
            continue
        lv = t.level_of(cols[t.variable]).tolist()
        n: dict[Any, float] = {v: 0.0 for v in t.levels}
        for v, c in zip(lv, counts.tolist()):
            n[v] = n.get(v, 0.0) + c
        none = [level_text(v) for v, c in n.items() if c == 0]
        thin = [f"{level_text(v)} ({c:g})" for v, c in n.items() if 0 < c < spec.thin_claims]
        if none:
            out.append(f"{t.name}: no claims at {', '.join(none)}; group {'it' if len(none) == 1 else 'them'} with a neighbour")
        if thin:
            out.append(f"{t.name}: fewer than {spec.thin_claims:g} claims at {', '.join(thin)}")
    return out


def cramers_v(a: Sequence[Any], b: Sequence[Any], weight: np.ndarray) -> float:
    """0 = the two variables are unrelated, 1 = one determines the other."""
    ca, cb = (np.unique([str(v) for v in s], return_inverse=True)[1].reshape(-1) for s in (a, b))
    ka, kb = int(ca.max()) + 1, int(cb.max()) + 1
    if min(ka, kb) < 2:
        return 0.0
    t = np.bincount(ca * kb + cb, weights=weight, minlength=ka * kb).reshape(ka, kb)
    t /= t.sum()
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True)
    return float(np.sqrt(np.sum((t - e) ** 2 / e) / (min(ka, kb) - 1)))


def _overlap(spec: ModelSpec, cols: Mapping[str, np.ndarray], w: np.ndarray, limit: float = 0.7) -> list[str]:
    main = [t for t in spec.terms if not isinstance(t, Interaction)]
    lv = {}
    for t in main:
        if isinstance(t, Factor):
            lv[t.name] = t.level_of(cols[t.variable]).tolist()
        else:
            x = numeric(cols[t.variable], t.variable)
            lv[t.name] = np.searchsorted(np.unique(np.quantile(x, np.linspace(0.1, 0.9, 9))), x).tolist()
    out = []
    names = list(lv)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            v = cramers_v(lv[a], lv[b], w)
            if v > limit:
                out.append(f"{a} and {b} overlap heavily (association {v:.2f}); their separate effects are uncertain")
    return out


# ---- choosing variables ----------------------------------------------------------

@dataclass(frozen=True)
class SelectionStep:
    action: str  # "add", "drop" or "stop"
    term: str
    p_value: float | None
    bic: float


def backward_selection(spec: ModelSpec, data: Any, *, keep: Sequence[str] = (), p_limit: float = 0.01) -> tuple[Fit, tuple[SelectionStep, ...]]:
    """Start with every term and drop the weakest until all that remain pass ``p_limit``.

    ``keep`` names terms that stay whatever the data says (required by a rule or
    a judgment). An interaction goes before the terms it is built from. The log
    shows each drop, so the actuary can overrule it.
    """
    now, log = fit(spec, data), []
    spec = replace(spec, power=now.spec.power)
    while True:
        inside = {n for t in now.spec.terms if isinstance(t, Interaction) for n in (t.a.name, t.b.name)}
        free = [t for t in now.tests if t.term not in keep and t.term not in inside and t.p_value > p_limit]
        if not free:
            log.append(SelectionStep("stop", "", None, now.statistics["bic"]))
            return now, tuple(log)
        out = max(free, key=lambda t: (t.p_value, -t.chi_square))
        spec = replace(spec, terms=tuple(t for t in spec.terms if t.name != out.term))
        now = fit(spec, data)
        log.append(SelectionStep("drop", out.term, out.p_value, now.statistics["bic"]))


def forward_selection(spec: ModelSpec, data: Any, candidates: Sequence[Term], *, max_terms: int = 12) -> tuple[Fit, tuple[SelectionStep, ...]]:
    """Start from ``spec`` and add the candidate that lowers BIC most, until none does."""
    now, log, left = fit(spec, data), [], list(candidates)
    spec = replace(spec, power=now.spec.power)
    while left and len(spec.terms) < max_terms:
        have = {t.name for t in spec.terms}
        ready = [t for t in left if not isinstance(t, Interaction) or {t.a.name, t.b.name} <= have]
        tries = [(fit(replace(spec, terms=(*spec.terms, t)), data), t) for t in ready]
        if not tries:
            break
        best, term = min(tries, key=lambda x: x[0].statistics["bic"])
        if best.statistics["bic"] >= now.statistics["bic"]:
            break
        now, spec = best, replace(spec, terms=(*spec.terms, term))
        left.remove(term)
        log.append(SelectionStep("add", term.name, best.tests[-1].p_value, best.statistics["bic"]))
    log.append(SelectionStep("stop", "", None, now.statistics["bic"]))
    return now, tuple(log)
