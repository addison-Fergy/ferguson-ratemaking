"""Cross-check the factor math on real data: French motor TPL (freMTPL2).

Data: freMTPL2freq (678,013 policies) and freMTPL2sev (26,639 claims) from
the R package CASdatasets, as published on OpenML (datasets 41214 and 41215,
ARFF). The files are not in the repo (licence); point this script at a local
copy:

    python scripts/crosscheck_fremtpl.py path/to/freq.arff path/to/sev.arff

or set FREMTPL_FREQ / FREMTPL_SEV and run tests/test_fremtpl_crosscheck.py.

Rating variables are banded the usual way for this data set (Noll, Salzmann
and Wuthrich 2018): exposure capped at 1 year, claim counts at 4.

Checks:
1. One-way pure premiums (``one_way_pure_premium``) equal a direct group-by.
2. Frequency: statsmodels and glum Poisson GLMs agree; ``minimum_bias``
   (balance principle) on the aggregated cells converges to the same answer.
3. Severity: statsmodels and glum Gamma GLMs agree; ``minimum_bias`` with
   ``method="average"`` (claim-count weights) converges to the same answer.
4. GLM import: coefficients -> ``relativities_from_coefficients`` ->
   ``rebase_to_largest`` -> ``base_loss_cost`` reproduces statsmodels'
   prediction for every policy; rebased standard errors equal statsmodels'
   own contrast standard errors; ``combine`` gives frequency x severity.
5. Rater: a ``RatingPlan`` built from the pure premium relativities, rounded
   to 3 decimals as a manual would print them, ties out to the unrounded
   model premiums (``tie_out``: 99% of policies within $1, total within 0.1%).
6. Base rate: ``solve_base_rate`` on the rounded plan hits the modelled total.
"""
from __future__ import annotations

import io
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ferguson_ratemaking.base_rate import solve_base_rate
from ferguson_ratemaking.classification import minimum_bias, one_way_pure_premium
from ferguson_ratemaking.glm import (
    FactorTable,
    base_loss_cost,
    combine,
    rebase_to_largest,
    rebased_standard_error,
    relativities_from_coefficients,
)
from ferguson_ratemaking.rating_plan import Attribute, Base, Constant, Lookup, Multiply, RatingPlan, rate_book, tie_out

VARIABLES = ("Area", "VehGas", "VehPowerB", "VehAgeB", "DrivAgeB", "BonusMalusB")


def read_arff(path: str) -> pd.DataFrame:
    with open(path) as fh:
        lines = fh.read().splitlines()
    cols = [ln.split()[1] for ln in lines if ln.lower().startswith("@attribute")]
    start = next(i for i, ln in enumerate(lines) if ln.lower().startswith("@data")) + 1
    return pd.read_csv(io.StringIO("\n".join(lines[start:])), header=None, names=cols, quotechar="'")


def band(series: pd.Series, edges: list[float], labels: list[str]) -> pd.Series:
    return pd.cut(series, [-np.inf, *edges, np.inf], labels=labels, right=True).astype(str)


def prepare(freq: pd.DataFrame, sev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    f = freq.copy()
    facts = {
        "policies": len(f),
        "claims_in_freq": int(f.ClaimNb.sum()),
        "claims_in_sev": len(sev),
        "sev_rows_without_policy": int((~sev.IDpol.isin(f.IDpol)).sum()),
        "policies_with_claims_but_no_amounts": int(((f.ClaimNb > 0) & ~f.IDpol.isin(sev.IDpol)).sum()),
        "exposure_over_1": int((f.Exposure > 1).sum()),
    }
    f["Exposure"] = f.Exposure.clip(upper=1.0)
    f["ClaimNb"] = f.ClaimNb.clip(upper=4)
    f["VehPowerB"] = band(f.VehPower, [4, 5, 6, 7, 8], ["04", "05", "06", "07", "08", "09+"])
    f["VehAgeB"] = band(f.VehAge, [0, 2, 5, 10], ["0", "01-02", "03-05", "06-10", "11+"])
    f["DrivAgeB"] = band(f.DrivAge, [20, 25, 30, 40, 50, 70], ["18-20", "21-25", "26-30", "31-40", "41-50",
                                                              "51-70", "71+"])
    f["BonusMalusB"] = band(f.BonusMalus, [50, 60, 80, 100], ["050", "051-060", "061-080", "081-100", "101+"])
    c = sev.merge(f[["IDpol", *VARIABLES]], on="IDpol", how="inner")
    return f, c, facts


def levels_of(df: pd.DataFrame) -> dict[str, list[str]]:
    return {v: sorted(df[v].unique()) for v in VARIABLES}


def dummies(df: pd.DataFrame, levels: dict[str, list[str]], reference: dict[str, str]) -> tuple[np.ndarray, list]:
    cols, names = [np.ones(len(df))], [("const", None)]
    for v in VARIABLES:
        for lv in levels[v]:
            if lv != reference[v]:
                cols.append((df[v].to_numpy() == lv).astype(float))
                names.append((v, lv))
    return np.column_stack(cols), names


@dataclass
class Model:
    intercept: float
    coefficients: dict[str, dict[str, float]]
    tables: dict[str, FactorTable]
    base: float
    fit: object = field(repr=False)
    names: list = field(repr=False)


def import_model(fit, names, levels, reference, weights: dict[str, list[float]]) -> Model:
    params = np.asarray(fit.params)
    coef = {v: {} for v in VARIABLES}
    for (v, lv), b in zip(names[1:], params[1:]):
        coef[v][lv] = float(b)
    tables = {}
    for v in VARIABLES:
        t = relativities_from_coefficients(v, coef[v], reference[v])
        order = [t.levels.index(lv) for lv in levels[v]]
        t = FactorTable(v, tuple(levels[v]), tuple(t.relativities[i] for i in order), t.base_level, t.intercept_shift)
        tables[v] = rebase_to_largest(t, weights[v])
    intercept = float(params[0])
    return Model(intercept, coef, tables, base_loss_cost(intercept, list(tables.values())), fit, names)


def model_prediction(model: Model, df: pd.DataFrame) -> np.ndarray:
    out = np.full(len(df), model.base)
    for v in VARIABLES:
        out = out * df[v].map(model.tables[v].as_dict()).to_numpy()
    return out


def cells_for_minimum_bias(df: pd.DataFrame, levels, weight: str, observed: str):
    g = df.groupby(list(VARIABLES), observed=True).agg(w=(weight, "sum"), y=(observed, "sum")).reset_index()
    g = g[g.w > 0]
    idx = [g[v].map({lv: i for i, lv in enumerate(levels[v])}).to_numpy() for v in VARIABLES]
    return [(tuple(int(a[i]) for a in idx), float(g.w.iat[i]), float(g.y.iat[i] / g.w.iat[i]))
            for i in range(len(g))]


def max_rel_diff(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a / b - 1)))


def run(freq_path: str, sev_path: str, sample_for_solve: int = 20_000, seed: int = 41214) -> dict:
    import glum
    import statsmodels.api as sm

    f, c, facts = prepare(read_arff(freq_path), read_arff(sev_path))
    levels = levels_of(f)
    res: dict = {"data": facts}
    expo_by = {v: [float(f.Exposure[f[v] == lv].sum()) for lv in levels[v]] for v in VARIABLES}
    reference = {v: levels[v][int(np.argmax(expo_by[v]))] for v in VARIABLES}

    # 1. one-way frequency (claims per exposure year) by Area.
    g = f.groupby("Area").agg(e=("Exposure", "sum"), n=("ClaimNb", "sum"))
    ow = one_way_pure_premium(list(g.index), list(g.e), list(g.n), reference["Area"])
    direct = (g.n / g.e) / (g.n.sum() / g.e.sum())
    res["one_way_area"] = {"max_diff_vs_groupby": max_rel_diff(ow.to_total, direct.to_numpy()),
                           "at_base": dict(zip(ow.levels, [round(x, 4) for x in ow.at_base]))}

    # 2. frequency: Poisson GLM, aggregated cells (same MLE as policy level for categorical data).
    agg = f.groupby(list(VARIABLES), observed=True).agg(e=("Exposure", "sum"), n=("ClaimNb", "sum")).reset_index()
    X, names = dummies(agg, levels, reference)
    sm_f = sm.GLM(agg.n.to_numpy(), X, family=sm.families.Poisson(), offset=np.log(agg.e.to_numpy())).fit(tol=1e-12)
    gl_f = glum.GeneralizedLinearRegressor(family="poisson", alpha=0, fit_intercept=False, gradient_tol=1e-10)
    gl_f.fit(X, agg.n.to_numpy() / agg.e.to_numpy(), sample_weight=agg.e.to_numpy())
    freq_model = import_model(sm_f, names, levels, reference, expo_by)
    mb_f = minimum_bias(cells_for_minimum_bias(f, levels, "Exposure", "ClaimNb"), [len(levels[v]) for v in VARIABLES],
                        [levels[v].index(freq_model.tables[v].base_level) for v in VARIABLES], tolerance=1e-12,
                        max_iter=5000)
    res["frequency"] = {
        "cells": len(agg),
        "statsmodels_vs_glum_max_abs_coef": float(np.max(np.abs(np.asarray(sm_f.params) - gl_f.coef_))),
        "minimum_bias_vs_glm_max_rel": max(max_rel_diff(mb_f.relativities[i], freq_model.tables[v].relativities)
                                           for i, v in enumerate(VARIABLES)),
        "minimum_bias_base_vs_glm_rel": abs(mb_f.base_value / freq_model.base - 1),
        "minimum_bias_iterations": mb_f.iterations,
    }

    # 3. severity: Gamma GLM, log link, one row per claim.
    Xc, names_c = dummies(c, levels, reference)
    y = c.ClaimAmount.to_numpy()
    sm_s = sm.GLM(y, Xc, family=sm.families.Gamma(sm.families.links.Log())).fit(tol=1e-12, maxiter=200)
    gl_s = glum.GeneralizedLinearRegressor(family="gamma", link="log", alpha=0, fit_intercept=False,
                                           gradient_tol=1e-10)
    gl_s.fit(Xc, y)
    sev_model = import_model(sm_s, names_c, levels, reference, expo_by)
    c["one"] = 1.0
    mb_s = minimum_bias(cells_for_minimum_bias(c, levels, "one", "ClaimAmount"), [len(levels[v]) for v in VARIABLES],
                        [levels[v].index(sev_model.tables[v].base_level) for v in VARIABLES], tolerance=1e-12,
                        max_iter=5000, method="average")
    res["severity"] = {
        "claims": len(c),
        "statsmodels_vs_glum_max_abs_coef": float(np.max(np.abs(np.asarray(sm_s.params) - gl_s.coef_))),
        "minimum_bias_vs_glm_max_rel": max(max_rel_diff(mb_s.relativities[i], sev_model.tables[v].relativities)
                                           for i, v in enumerate(VARIABLES)),
        "minimum_bias_base_vs_glm_rel": abs(mb_s.base_value / sev_model.base - 1),
        "minimum_bias_iterations": mb_s.iterations,
    }

    # 4. import: per-policy predictions, standard errors, freq x sev.
    Xp, _ = dummies(f, levels, reference)
    sm_freq_pred = sm_f.predict(Xp, offset=np.log(f.Exposure.to_numpy()))
    ours_freq = model_prediction(freq_model, f) * f.Exposure.to_numpy()
    sm_sev_pred = sm_s.predict(Xp)
    ours_sev = model_prediction(sev_model, f)
    cov = np.asarray(sm_f.cov_params())
    pos = {n: i for i, n in enumerate(names)}
    se_diffs = []
    for v in VARIABLES:
        b = freq_model.tables[v].base_level
        for lv in levels[v]:
            if lv in (b,):
                continue
            ii, jj = pos.get((v, lv)), pos.get((v, b))
            contrast = np.zeros(len(names))
            if ii is not None:
                contrast[ii] += 1
            if jj is not None:
                contrast[jj] -= 1
            sm_se = float(np.sqrt(contrast @ cov @ contrast))
            vi = cov[ii, ii] if ii is not None else 0.0
            vb = cov[jj, jj] if jj is not None else 0.0
            cv = cov[ii, jj] if ii is not None and jj is not None else 0.0
            se_diffs.append(abs(rebased_standard_error(vi, vb, cv) - sm_se))
    pp_tables = {v: combine(freq_model.tables[v], sev_model.tables[v]) for v in VARIABLES}
    pp_base = freq_model.base * sev_model.base
    pp = np.full(len(f), pp_base)
    for v in VARIABLES:
        pp = pp * f[v].map(pp_tables[v].as_dict()).to_numpy()
    model_premium = pp * f.Exposure.to_numpy()
    res["import"] = {
        "frequency_max_rel_vs_statsmodels": max_rel_diff(ours_freq, sm_freq_pred),
        "severity_max_rel_vs_statsmodels": max_rel_diff(ours_sev, sm_sev_pred),
        "rebased_se_max_abs_diff": max(se_diffs),
        "combined_pp_max_rel_vs_product": max_rel_diff(model_premium, sm_freq_pred * sm_sev_pred),
        "base_levels": {v: freq_model.tables[v].base_level for v in VARIABLES},
        "base_frequency": freq_model.base,
        "base_severity": sev_model.base,
        "pure_premium_relativities": {v: dict(zip(pp_tables[v].levels, [round(x, 3) for x in pp_tables[v].relativities]))
                                      for v in VARIABLES},
    }

    # 5. rater: manual relativities rounded to 3 decimals, base rate to cents, premium to cents.
    steps = [Base(Constant("base pure premium", round(pp_base, 2)))]
    steps += [Multiply(Lookup(v, (v,), {lv: round(r, 3) for lv, r in pp_tables[v].as_dict().items()}))
              for v in VARIABLES]
    steps += [Multiply(Attribute("exposure", "Exposure"))]
    plan = RatingPlan("freMTPL pure premium", tuple(steps), step_decimals=None, final_decimals=2)
    policies = f[[*VARIABLES, "Exposure"]].to_dict("records")
    rated = rate_book(plan, policies)
    t = tie_out(rated, list(model_premium))
    res["rater"] = {"policies": t.policies, "share_within_1": t.share_within, "total_difference": t.total_difference,
                    "passed": t.passed, "worst": [round(d, 2) for _i, d in t.worst[:3]]}

    # 6. base rate solve on a sample: rounded plan back to the model total.
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(policies), sample_for_solve, replace=False)
    sample = [policies[i] for i in idx]
    target = float(model_premium[idx].sum())
    k, solved, it = solve_base_rate(plan, sample, target, base_decimals=2)
    res["base_rate_solve"] = {"factor": k, "iterations": it,
                              "total_difference": sum(rate_book(solved, sample)) - target}

    # Context, not a check: how far the one-way is from the GLM for Area.
    res["one_way_vs_glm_area_frequency"] = {
        lv: (round(res["one_way_area"]["at_base"][lv], 3), round(freq_model.tables["Area"].as_dict()[lv], 3))
        for lv in levels["Area"]
    }
    return res


if __name__ == "__main__":
    import json

    fp = sys.argv[1] if len(sys.argv) > 1 else os.environ["FREMTPL_FREQ"]
    sp = sys.argv[2] if len(sys.argv) > 2 else os.environ["FREMTPL_SEV"]
    print(json.dumps(run(fp, sp), indent=2, default=float))
