"""Does the model find what we planted in the synthetic carrier?

The carrier's true risk differs from its current rates in four known places
(``true_gaps`` in true_risk.json). This fits claim frequency on its raw policy
transactions and claims, holding current rates fixed, and prints what the model
finds next to the truth.

    python scripts/fit_synthetic_carrier.py /path/to/ca_auto_example
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ferguson_ratemaking.modeling.fit import ModelSpec, fit
from ferguson_ratemaking.modeling.terms import Factor, Fixed
from ferguson_ratemaking.modeling.validate import holdout, validate
from ferguson_ratemaking.synth.manual import Manual
from ferguson_ratemaking.synth.risk import NOT_RISK, exposure_pieces, _relativity


def modelling_data(folder: Path) -> tuple[pd.DataFrame, dict]:
    truth = json.loads((folder / "true_risk.json").read_text())
    manuals = json.loads((folder / "manual_versions.json").read_text())
    manual = Manual.from_dict((manuals["versions"] if isinstance(manuals, dict) else manuals)[-1])
    tx = pd.read_csv(folder / "policy_transactions.csv.gz", low_memory=False)
    claims = pd.read_csv(folder / "claims_ultimate.csv", low_memory=False)
    end = date(int(claims.accident_year.max()), 12, 31)
    pieces = exposure_pieces(SimpleNamespace(transactions=tx), end)
    names = [n for n in manual.rating_order if n in manual.tables and n not in NOT_RISK and n != "severity_band"]
    claims = claims[claims.cat_event.isna()]
    counts = claims.groupby(["txn_id", "vehicle_id", "accident_year", "coverage"]).size()
    parts = []
    for cov in manual.coverages:
        p = pieces[pieces[f"has_{cov}"].astype(bool)]
        parts.append(pd.DataFrame({
            "policy_id": p.policy_id, "coverage": cov, "year": p.accident_year, "car_years": p.car_years,
            "current": _relativity(p, manual.tables, cov, names),
            "deductible": np.where(cov in ("Comp", "Coll"), p.physical_damage_deductible.astype(str), "none"),
            "new_driver": p.years_licensed.astype(str).isin(["0", "1", "2", "3"]) & (cov in ("BI", "PD", "Coll")),
            "low_mileage": p.annual_mileage.isin(["0-999", "1000-1999", "2000-2999"]),
            "territory": np.select([p.frequency_band.astype(str).isin(["1", "2"]), p.frequency_band.astype(str).isin(["17", "18"])],
                                   ["worst two", "best two"], "other"),
            "claims": counts.reindex(pd.MultiIndex.from_arrays([p.txn_id, p.vehicle_id, p.accident_year, [cov] * len(p)])).fillna(0).to_numpy(),
        }))
    return pd.concat(parts, ignore_index=True), truth


def main(argv: list[str]) -> None:
    data, truth = modelling_data(Path(argv[1]))
    assert data.claims.sum() > 0
    spec = ModelSpec.frequency(
        [Factor("coverage"), Factor("year"), Factor("deductible"), Factor("new_driver", base=False),
         Factor("low_mileage", base=False), Factor("territory", base="other")],
        claims="claims", exposure="car_years", fixed=(Fixed("current"),))
    found = fit(spec, data)
    g = truth["true_gaps"]
    print(f"{int(data.claims.sum()):,} claims, {data.car_years.sum():,.0f} coverage car-years")
    print(f"{'planted gap':<28}{'true':>7}{'found':>8}   95% interval")
    for term, level, gap in (("new_driver", True, g[0]), ("low_mileage", True, g[1]), ("territory", "worst two", g[2]), ("territory", "best two", g[3])):
        r = next(x for x in found.model.relativities(term) if x.level == level)
        print(f"{term + ' ' + str(level):<28}{gap['factor']:>7.2f}{r.relativity:>8.3f}   {r.low:.3f} to {r.high:.3f}")
    data["at_current"] = data.current * data.car_years * data.coverage.map(
        data.claims.groupby(data.coverage).sum() / (data.current * data.car_years).groupby(data.coverage).sum())
    v = validate(spec, data, holdout(data, key="policy_id"), current="at_current")
    d = v.double_lift
    print(f"held-out policies: average error {d.model_error:.1%} with the model, {d.current_error:.1%} with current rates")
    for w in found.model.warnings:
        print("warning:", w)


if __name__ == "__main__":
    main(sys.argv)
