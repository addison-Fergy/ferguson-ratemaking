"""Cross-check the factor math on more public motor books (CASdatasets).

Datasets (R package CASdatasets, GPL >= 2, fetched at run time from the
package's GitHub repository and cached; not stored in this repo):

* ``beMTPL97``: Belgian MTPL, 163,212 policies, 1997.
* ``ausprivauto0405``: Australian private motor, 67,856 policies, 2004-05.
* ``pg15training``: French pricing game 2015, 100,021 policy-years (TPPD cover).
* ``swmotorcycle``: Swedish motorcycle (Wasa), 64,548 policies.

For each book, on its usual rating variables (banded):

1. Frequency (Poisson, exposure offset) and severity (Gamma, log link,
   claim-count weights) are fitted three ways: statsmodels, glum and, where
   ``Rscript`` is installed, R's own ``glm()``. The coefficients must agree.
2. ``minimum_bias`` (balance for frequency, ``method="average"`` for severity)
   must converge to the same relativities and base.
3. GLM import (``relativities_from_coefficients`` -> ``rebase_to_largest`` ->
   ``base_loss_cost``) and ``combine`` must reproduce the fitted pure premium
   of every policy.
4. A ``RatingPlan`` with the relativities rounded to 3 decimals must tie out
   to the unrounded model premiums (``tie_out``).

    python scripts/crosscheck_books.py [dataset ...]
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ferguson_ratemaking.classification import minimum_bias
from ferguson_ratemaking.glm import FactorTable, base_loss_cost, combine, rebase_to_largest, relativities_from_coefficients
from ferguson_ratemaking.rating_plan import Attribute, Base, Constant, Lookup, Multiply, RatingPlan, rate_book, tie_out

RAW = "https://raw.githubusercontent.com/dutangc/CASdatasets/master/data/{}.rda"
CACHE = Path(os.environ.get("CASDATASETS_CACHE", Path.home() / ".cache" / "ferguson" / "casdatasets"))


def fetch(name: str) -> pd.DataFrame:
    import pyreadr

    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.rda"
    if not path.exists():
        with urllib.request.urlopen(RAW.format(name), timeout=120) as r, open(path, "wb") as fh:
            shutil.copyfileobj(r, fh)
    return pyreadr.read_r(str(path))[name]


def cut(s: pd.Series, edges: list[float], labels: list[str]) -> pd.Series:
    return pd.cut(s, [-np.inf, *edges, np.inf], labels=labels).astype(str)


@dataclass
class Book:
    name: str
    df: pd.DataFrame  # one row per policy: variables, "expo", "n", "amount"
    variables: tuple[str, ...]


def be_mtpl97() -> Book:
    d = fetch("beMTPL97")
    df = pd.DataFrame({
        "coverage": d.coverage.astype(str), "sex": d.sex.astype(str), "fuel": d.fuel.astype(str),
        "use": d.use.astype(str), "fleet": d.fleet.astype(str),
        "ageph": cut(d.ageph, [25, 35, 50, 65], ["18-25", "26-35", "36-50", "51-65", "66+"]),
        "bm": cut(d.bm, [0, 3, 7, 11], ["00", "01-03", "04-07", "08-11", "12+"]),
        "power": cut(d.power, [50, 70, 90], ["<=50", "51-70", "71-90", "91+"]),
        "agec": cut(d.agec, [3, 7, 12], ["00-03", "04-07", "08-12", "13+"]),
        "expo": d.expo, "n": d.nclaims, "amount": d.amount,
    })
    return Book("beMTPL97", df, ("coverage", "sex", "fuel", "use", "fleet", "ageph", "bm", "power", "agec"))


def aus_privauto0405() -> Book:
    d = fetch("ausprivauto0405")
    body = d.VehBody.astype(str)
    thin = body.map(body.value_counts()) < 1000  # Bus, Roadster, Convertible ... grouped, as a manual would
    df = pd.DataFrame({
        "VehAge": d.VehAge.astype(str), "VehBody": body.where(~thin, "Other"), "Gender": d.Gender.astype(str),
        "DrivAge": d.DrivAge.astype(str),
        "VehValue": cut(d.VehValue, [1.0, 1.5, 2.5], ["<=1.0", "1.0-1.5", "1.5-2.5", "2.5+"]),
        "expo": d.Exposure, "n": d.ClaimNb, "amount": d.ClaimAmount,
    })
    return Book("ausprivauto0405", df, ("VehAge", "VehBody", "Gender", "DrivAge", "VehValue"))


def pg15() -> Book:
    d = fetch("pg15training")
    df = pd.DataFrame({
        "CalYear": d.CalYear.astype(str), "Gender": d.Gender.astype(str), "Type": d.Type.astype(str),
        "Category": d.Category.astype(str), "Occupation": d.Occupation.astype(str),
        "Age": cut(d.Age, [25, 35, 50, 65], ["18-25", "26-35", "36-50", "51-65", "66+"]),
        "Bonus": cut(d.Bonus, [-1, 0, 50, 100], ["<0", "0", "1-50", "51-100", "100+"]),
        "Group2": d.Group2.astype(str),
        "expo": d.Exppdays / 365.0, "n": d.Numtppd, "amount": d.Indtppd,
    })
    return Book("pg15training", df, ("CalYear", "Gender", "Type", "Category", "Occupation", "Age", "Bonus", "Group2"))


def sw_motorcycle() -> Book:
    d = fetch("swmotorcycle")
    d = d[d.Exposure > 0]
    df = pd.DataFrame({
        "Gender": d.Gender.astype(str), "Area": d.Area.astype(str).str[:20],
        "RiskClass": d.RiskClass.astype(str),
        "OwnerAge": cut(d.OwnerAge, [25, 35, 50], ["<=25", "26-35", "36-50", "51+"]),
        "VehAge": cut(d.VehAge, [5, 12], ["0-5", "6-12", "13+"]),
        "expo": d.Exposure, "n": d.ClaimNb, "amount": d.ClaimAmount.astype(float),
    })
    # Areas outside the cities have too few claims for a severity level of their own.
    df["Area"] = df.Area.where(df.Area.map(df.groupby("Area").n.sum()) >= 60, "Rural/other")
    return Book("swmotorcycle", df, ("Gender", "Area", "RiskClass", "OwnerAge", "VehAge"))


BOOKS: dict[str, Callable[[], Book]] = {
    "beMTPL97": be_mtpl97, "ausprivauto0405": aus_privauto0405, "pg15training": pg15, "swmotorcycle": sw_motorcycle,
}


def design(df: pd.DataFrame, variables, levels, reference) -> tuple[np.ndarray, list]:
    cols, names = [np.ones(len(df))], [("const", None)]
    for v in variables:
        for lv in levels[v]:
            if lv != reference[v]:
                cols.append((df[v].to_numpy() == lv).astype(float))
                names.append((v, lv))
    return np.column_stack(cols), names


def r_glm(cells: pd.DataFrame, variables, reference, family: str, y: str, weight: str, offset: str | None):
    """Fit the same model with R's glm() (IRLS in R's own C/Fortran). None if R is absent."""
    rscript = shutil.which("Rscript")
    if rscript is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        cells.to_csv(Path(tmp) / "cells.csv", index=False)
        relevel = "".join(f'd${v} <- relevel(factor(d${v}), ref="{reference[v]}")\n' for v in variables)
        fam = "poisson(link='log')" if family == "poisson" else "Gamma(link='log')"
        off = f", offset=log(d${offset})" if offset else ""
        wt = f", weights=d${weight}" if weight else ""
        code = (f'd <- read.csv("{tmp}/cells.csv", colClasses=c({",".join(repr(v) + "=" + repr("character") for v in variables)}))\n'
                f"{relevel}"
                f"f <- glm({y} ~ {' + '.join(variables)}, family={fam}{wt}{off}, data=d,"
                f" control=glm.control(epsilon=1e-15, maxit=200))\n"
                f'write.csv(data.frame(name=names(coef(f)), b=unname(coef(f))), "{tmp}/coef.csv", row.names=FALSE)\n')
        (Path(tmp) / "fit.R").write_text(code)
        subprocess.run([rscript, str(Path(tmp) / "fit.R")], check=True, capture_output=True)
        out = pd.read_csv(Path(tmp) / "coef.csv")
    b = {}
    for name, val in zip(out.name, out.b):
        if name == "(Intercept)":
            b[("const", None)] = val
            continue
        for v in variables:
            if name.startswith(v) and name[len(v):] in cells[v].values:
                b[(v, name[len(v):])] = val
                break
    return b


def fit_tables(params, names, variables, levels, reference, weights) -> tuple[dict[str, FactorTable], float]:
    coef = {v: {} for v in variables}
    for (v, lv), b in zip(names[1:], params[1:]):
        coef[v][lv] = float(b)
    tables = {}
    for v in variables:
        t = relativities_from_coefficients(v, coef[v], reference[v])
        t = FactorTable(v, tuple(levels[v]), tuple(t.as_dict()[lv] for lv in levels[v]), t.base_level, t.intercept_shift)
        tables[v] = rebase_to_largest(t, weights[v])
    return tables, base_loss_cost(float(params[0]), list(tables.values()))


def run_book(book: Book) -> dict:
    import glum
    import statsmodels.api as sm

    df, V = book.df, book.variables
    df = df[df.expo > 0]
    levels = {v: sorted(df[v].unique()) for v in V}
    expo_by = {v: [float(df.expo[df[v] == lv].sum()) for lv in levels[v]] for v in V}
    reference = {v: levels[v][int(np.argmax(expo_by[v]))] for v in V}
    out: dict = {"policies": int(len(df)), "claims": int(df.n.sum()), "variables": list(V),
                 "parameters": 1 + sum(len(levels[v]) - 1 for v in V)}

    # Frequency on aggregated cells (same MLE as policy level for categorical variables).
    fc = df.groupby(list(V), observed=True).agg(expo=("expo", "sum"), n=("n", "sum")).reset_index()
    X, names = design(fc, V, levels, reference)
    sm_f = sm.GLM(fc.n.to_numpy(), X, family=sm.families.Poisson(), offset=np.log(fc.expo.to_numpy())).fit(tol=1e-13)
    gl_f = glum.GeneralizedLinearRegressor(family="poisson", alpha=0, fit_intercept=False, gradient_tol=1e-11)
    gl_f.fit(X, fc.n.to_numpy() / fc.expo.to_numpy(), sample_weight=fc.expo.to_numpy())
    f_tables, f_base = fit_tables(np.asarray(sm_f.params), names, V, levels, reference, expo_by)

    # Severity: cells of claims with average severity, claim-count weights (Gamma score equations).
    sc = df[df.n > 0].groupby(list(V), observed=True).agg(n=("n", "sum"), amount=("amount", "sum")).reset_index()
    sc = sc[sc.amount > 0]
    sc["sev"] = sc.amount / sc.n
    Xs, names_s = design(sc, V, levels, reference)
    sm_s = sm.GLM(sc.sev.to_numpy(), Xs, family=sm.families.Gamma(sm.families.links.Log()),
                  var_weights=sc.n.to_numpy()).fit(tol=1e-13, maxiter=300)
    gl_s = glum.GeneralizedLinearRegressor(family="gamma", link="log", alpha=0, fit_intercept=False,
                                           gradient_tol=1e-11)
    gl_s.fit(Xs, sc.sev.to_numpy(), sample_weight=sc.n.to_numpy())
    s_tables, s_base = fit_tables(np.asarray(sm_s.params), names_s, V, levels, reference, expo_by)

    for label, fit, gl, cells, fam, y, w, off, nm in (
        ("frequency", sm_f, gl_f, fc, "poisson", "n", None, "expo", names),
        ("severity", sm_s, gl_s, sc, "gamma", "sev", "n", None, names_s),
    ):
        res = {"cells": int(len(cells)),
               "statsmodels_vs_glum_max_abs_coef": float(np.max(np.abs(np.asarray(fit.params) - gl.coef_)))}
        rb = r_glm(cells, V, reference, fam, y, w, off)
        if rb is not None:
            res["statsmodels_vs_R_max_abs_coef"] = float(max(abs(rb[n] - b) for n, b in zip(nm, fit.params)))
        out[label] = res

    # Minimum bias on the same cells.
    idx = lambda cells: [tuple(levels[v].index(x) for v, x in zip(V, row)) for row in cells[list(V)].itertuples(index=False)]
    base_idx = [levels[v].index(f_tables[v].base_level) for v in V]
    counts = [len(levels[v]) for v in V]
    mb_f = minimum_bias(list(zip(idx(fc), fc.expo, fc.n / fc.expo)), counts, base_idx, tolerance=1e-13, max_iter=20_000)
    mb_s = minimum_bias(list(zip(idx(sc), sc.n, sc.sev)), counts, base_idx, tolerance=1e-13, max_iter=20_000,
                        method="average")
    for label, mb, tables, base in (("frequency", mb_f, f_tables, f_base), ("severity", mb_s, s_tables, s_base)):
        out[label]["minimum_bias_vs_glm_max_rel"] = float(max(
            np.max(np.abs(np.asarray(mb.relativities[i]) / np.asarray(tables[v].relativities) - 1))
            for i, v in enumerate(V)))
        out[label]["minimum_bias_base_vs_glm_rel"] = abs(mb.base_value / base - 1)
        out[label]["minimum_bias_iterations"] = mb.iterations

    # Import: every policy's fitted pure premium.
    Xp, _ = design(df, V, levels, reference)
    fitted = sm_f.predict(Xp, offset=np.log(df.expo.to_numpy())) * sm_s.predict(Xp)
    pp_tables = {v: combine(f_tables[v], s_tables[v]) for v in V}
    pp_base = f_base * s_base
    ours = np.full(len(df), pp_base) * df.expo.to_numpy()
    for v in V:
        ours = ours * df[v].map(pp_tables[v].as_dict()).to_numpy()
    out["import_max_rel_vs_statsmodels"] = float(np.max(np.abs(ours / fitted - 1)))

    # Rater: relativities as a manual prints them (3, then 4 decimals), base rate to cents.
    records = df[[*V, "expo"]].to_dict("records")
    for places in (3, 4):
        steps = [Base(Constant("base pure premium", round(pp_base, 2)))]
        steps += [Multiply(Lookup(v, (v,), {lv: round(r, places) for lv, r in pp_tables[v].as_dict().items()}))
                  for v in V]
        steps += [Multiply(Attribute("exposure", "expo"))]
        plan = RatingPlan(book.name, tuple(steps), step_decimals=None, final_decimals=2)
        t = tie_out(rate_book(plan, records), list(fitted))
        out[f"rater_{places}dp"] = {"share_within_1": t.share_within, "total_difference": t.total_difference,
                                    "passed": t.passed, "worst": round(abs(t.worst[0][1]), 2)}
    out["average_premium"] = float(fitted.mean())
    out["max_premium"] = float(fitted.max())
    out["pure_premium_relativities"] = {v: {lv: round(r, 3) for lv, r in pp_tables[v].as_dict().items()} for v in V}
    out["base_levels"] = {v: f_tables[v].base_level for v in V}
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or list(BOOKS)
    print(json.dumps({n: run_book(BOOKS[n]()) for n in names}, indent=2, default=float))
