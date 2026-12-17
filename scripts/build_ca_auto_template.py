"""Build the California personal auto line template for the synthetic carrier generator.

The template is what is true of the line, not of one company: the rated
units, coverages, rating variables with their levels, the target mix of each
variable, and how strongly the variables move together. Generator step 1
reads it; step 2 draws a book that matches it.

Sources, both already used by the engine's tests:

* Target mix by level: AIG's California private passenger auto class plan,
  SERFF APCG-131307583 (CDI 18-150), Exhibit 4 (exposure by level for every
  rating factor), extracted to tests/data/ca_classplan_aig_2019.json.
* How variables move together and the vehicle age mix: freMTPL2 (678,013
  French motor policies, OpenML 41214). Rank correlations are turned into
  Gaussian copula loadings. Only summary statistics go in the template; the
  data itself stays out of the repo (licence).

Where neither source says anything (limits, deductibles, how marital status
relates to experience), the value is our assumption and is marked
"assumed" in the template so a reviewer can see and change it.

    python scripts/build_ca_auto_template.py tests/data/ca_classplan_aig_2019.json \
        [path/to/freMTPL2freq.arff] src/ferguson_ratemaking/synth/templates/ca_personal_auto.json

Without the ARFF the freMTPL2 statistics recorded below (measured Dec 17,
2026) are used, so the template rebuilds byte for byte either way.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

AIG = "SERFF APCG-131307583 (AIG CA PPA class plan, CDI 18-150), Exhibit 4 BI exposure by level"
FRE = "freMTPL2 (OpenML 41214), Spearman rank correlation converted to a Gaussian copula loading"

# freMTPL2 statistics, measured Dec 17, 2026 (Gaussian copula correlation = 2 sin(pi rho_s / 6)).
FREMTPL_RECORDED = {
    # BonusMalus vs DrivAge among drivers aged 30+, to strip the French entry
    # level of 100 that inflates the correlation for young drivers (-0.59 overall).
    "safety_record~experience": -0.42,
    "safety_record~density": 0.146,
    "vehicle_age~experience": -0.082,
    "vehicle_age~density": -0.107,
    "symbol~experience": 0.042,
    "vehicle_age_mix": {0: 0.0852, 1: 0.1051, 2: 0.0872, 3: 0.0741, 4: 0.0641, 5: 0.0571, 6: 0.0527,
                        7: 0.0485, 8: 0.0482, 9: 0.0471, 10: 0.0566, 11: 0.0434, 12: 0.0429, 13: 0.0403,
                        14: 0.0363, 15: 0.0348, 16: 0.0225, 17: 0.0165, 18: 0.0121, 19: 0.008, 20: 0.0172},
}


def fremtpl_stats(arff: str) -> dict:
    import math

    import numpy as np

    sys.path.insert(0, str(Path(__file__).parent))
    from crosscheck_fremtpl import read_arff

    f = read_arff(arff)
    f["logDensity"] = np.log(f.Density)

    def cop(a, b, frame=f):
        rho = frame[[a, b]].corr(method="spearman").iloc[0, 1]
        return round(2 * math.sin(math.pi * rho / 6), 3)

    mix = f.VehAge.clip(upper=20).value_counts(normalize=True).sort_index().round(4)
    return {
        "safety_record~experience": cop("BonusMalus", "DrivAge", f[f.DrivAge >= 30]),
        "safety_record~density": cop("BonusMalus", "logDensity"),
        "vehicle_age~experience": cop("VehAge", "DrivAge"),
        "vehicle_age~density": cop("VehAge", "logDensity"),
        "symbol~experience": cop("VehPower", "DrivAge"),
        "vehicle_age_mix": {int(k): float(v) for k, v in mix.items()},
    }


def sheet(plan: dict, name: str, coverage: str = "BI") -> dict:
    return plan["coverages"][coverage]["sheets"][name]


def mix(s: dict, drop: tuple[str, ...] = ()) -> tuple[list[str], list[float]]:
    pairs = [(lv, p) for lv, p in zip(s["levels"], s["distribution"]) if lv not in drop and p > 0]
    total = sum(p for _, p in pairs)
    return [lv for lv, _ in pairs], [round(p / total, 6) for _, p in pairs]


def by_relativity(s: dict, levels: list[str]) -> list[str]:
    """Levels ordered from lowest to highest current relativity (ties keep exhibit order)."""
    rel = dict(zip(s["levels"], s["current"]))
    return sorted(levels, key=lambda lv: rel[lv])


def variable(name, unit, levels, target, source, *, order=None, loadings=None, note=None, eligible=None):
    v = {"name": name, "unit": unit, "levels": levels, "target": target, "source": source,
         "order": order or levels, "loadings": loadings or {}}
    if note:
        v["note"] = note
    if eligible:
        v["eligible"] = eligible
    return v


def build(plan: dict, fre: dict) -> dict:
    variables = []

    # --- policy level: garaging location bands, persistency, multi-policy ---
    for name, sheet_name, load in (("frequency_band", "Frequency", 0.9), ("severity_band", "Severity", 0.5)):
        s = sheet(plan, sheet_name)
        levels, target = mix(s)
        variables.append(variable(
            name, "policy", levels, target, AIG, order=by_relativity(s, levels),
            loadings={"location": load},
            note="CA territory is rated by ZIP frequency and severity bands. Denser locations sit in "
                 "higher-relativity bands; loading on location is assumed."))
    s = sheet(plan, "Persistency")
    levels, target = mix(s)
    variables.append(variable("persistency", "policy", levels, target, AIG,
                              order=["Less than 3 years", "3 to 5 years", "6 or more years"],
                              loadings={"household_age": 0.5}, note="Loading assumed: older households stay longer."))
    s = sheet(plan, "Has HomePCPE")
    levels, target = mix(s)
    variables.append(variable("multi_policy", "policy", levels, target, AIG,
                              order=sorted(levels, key=lambda lv: lv.count("Y")),
                              loadings={"household_age": 0.4},
                              note="Other policies held (home_condo_umbrella). Loading assumed."))

    # --- driver level ---
    s = sheet(plan, "Years Licensed")
    levels, target = mix(s)
    variables.append(variable("years_licensed", "driver", levels, target, AIG,
                              order=sorted(levels, key=lambda lv: int(lv.rstrip("+"))),
                              loadings={"experience": 1.0}))
    s = sheet(plan, "Driver Safety Record")
    levels, target = mix(s)
    variables.append(variable("safety_record", "driver", levels, target, AIG, order=by_relativity(s, levels),
                              loadings={"experience": fre["safety_record~experience"],
                                        "location": fre["safety_record~density"]},
                              note="Level = points_years since last incident. Loadings from freMTPL2 bonus-malus."))
    s = sheet(plan, "Marital")
    levels, target = mix(s, drop=("Excess",))
    variables.append(variable("marital", "driver", levels, target, AIG + " (Excess vehicles dropped)",
                              order=["S", "M"], loadings={"experience": 0.5},
                              note="Loading assumed: experienced drivers are more often married."))
    for name, sheet_name in (("good_student", "Good student"), ("student_away", "Student Away")):
        s = sheet(plan, sheet_name)
        levels, target = mix(s)
        variables.append(variable(name, "driver", levels, target, AIG, order=["N", "Y"], loadings={},
                                  eligible={"years_licensed_max": 8},
                                  note="Only drivers licensed 8 years or less can be Y (assumed eligibility)."))

    # --- vehicle level ---
    s = sheet(plan, "Mileage")
    levels, target = mix(s)
    variables.append(variable("annual_mileage", "vehicle", levels, target, AIG,
                              order=sorted(levels, key=lambda lv: int(lv.split("-")[0].rstrip("+"))),
                              loadings={"experience": -0.15, "location": -0.1},
                              note="Loadings assumed: city and older drivers drive less."))
    vmix = fre["vehicle_age_mix"]
    levels = [str(k) if k < 20 else "20+" for k in sorted(vmix)]
    target = [round(vmix[k] / sum(vmix.values()), 6) for k in sorted(vmix)]
    variables.append(variable("vehicle_age", "vehicle", levels, target, "freMTPL2 (OpenML 41214) VehAge, capped at 20",
                              loadings={"experience": fre["vehicle_age~experience"],
                                        "location": fre["vehicle_age~density"]}))
    s = sheet(plan, "Symbol")
    levels, target = mix(s, drop=("Missing",))
    variables.append(variable("symbol", "vehicle", levels, target, AIG + " (Missing dropped: AIG lacks a symbol for 85%)",
                              order=sorted(levels, key=int),
                              loadings={"experience": fre["symbol~experience"], "vehicle_age": -0.3},
                              note="Vehicle price symbol. Loading on vehicle age assumed: newer cars carry higher symbols."))
    for name, sheet_name, order in (("business_use", "Business", ["No", "Yes"]), ("hybrid", "Hybrid", ["No", "Yes"]),
                                    ("abs", "ABS", ["No", "Yes"])):
        s = sheet(plan, sheet_name)
        levels, target = mix(s)
        variables.append(variable(name, "vehicle", levels, target, AIG, order=order,
                                  loadings={"location": 0.2} if name == "hybrid" else {}))
    s = sheet(plan, "Safety Feature")
    levels, target = mix(s)
    variables.append(variable("safety_feature", "vehicle", levels, target, AIG))

    # --- coverage choices (vehicle level). Take-up from AIG exposure by coverage; limits assumed ---
    bi = plan["coverages"]["BI"]["sheets"]["Marital"]["total"]["exposure"]
    take = {c: round(plan["coverages"][c]["sheets"]["Marital"]["total"]["exposure"] / bi, 4) for c in plan["coverages"]}
    coverages = [
        {"code": "BI", "name": "Bodily injury liability", "kind": "liability", "take_up": take["BI"]},
        {"code": "PD", "name": "Property damage liability", "kind": "liability", "take_up": take["PD"]},
        {"code": "MP", "name": "Medical payments", "kind": "first_party", "take_up": take["MP"]},
        {"code": "UM", "name": "Uninsured motorist", "kind": "liability", "take_up": take["UM"]},
        {"code": "Comp", "name": "Comprehensive", "kind": "physical_damage", "take_up": take["Comp"]},
        {"code": "Coll", "name": "Collision", "kind": "physical_damage", "take_up": take["Coll"]},
    ]
    variables.append(variable("bi_limit", "vehicle", ["15/30", "30/60", "50/100", "100/300", "250/500"],
                              [0.12, 0.18, 0.15, 0.40, 0.15], "assumed (CA minimum 15/30 before 2025; shares assumed)",
                              loadings={"household_age": 0.3}))
    variables.append(variable("physical_damage_deductible", "vehicle", ["250", "500", "1000"],
                              [0.20, 0.55, 0.25], "assumed", loadings={"vehicle_age": 0.3},
                              note="Comp and collision deductible. Older cars carry higher deductibles."))

    # Household: AIG levels read as drivers_vehicles. That reading gives 19.4% of
    # vehicles with no driver of their own against AIG's 22.3% "Excess"; the
    # other reading gives 5.4%. Shares are per vehicle.
    s = sheet(plan, "Household")
    hh = []
    for lv, p in zip(s["levels"], s["distribution"]):
        d, v = (int(x) for x in lv.split("_"))
        if p > 0:
            hh.append({"drivers": d, "vehicles": v, "vehicle_share": round(p, 6)})

    return {
        "line": "personal_auto",
        "state": "CA",
        "annual_statement_lines": ["19.2 Other private passenger auto liability", "21.1 Private passenger auto physical damage"],
        "exposure_unit": "car-year",
        "units": ["policy", "driver", "vehicle"],
        "policy_terms_months": [6, 12],
        "coverages": coverages,
        "household": {"source": AIG + "; levels read as drivers_vehicles", "levels": hh},
        "reference_shares": {
            "source": AIG + "; reported next to the book, not forced",
            "excess_vehicle": round(sheet(plan, "Marital")["distribution"][0], 4),
            "good_driver": round(sheet(plan, "GDD")["distribution"][1], 4),
        },
        "latent_factors": {
            "household_age": "policy: how established the household is",
            "location": "policy: how dense the garaging location is",
            "experience": "driver: 0.8 x household_age + noise",
            "vehicle_age": "vehicle: the vehicle_age variable's own latent",
        },
        "derived": {
            "good_driver": "Y when safety record points <= 1 and years licensed >= 3 (10 CCR 2632.13, simplified)",
            "driver_type": "P_k or O_k, k = years licensed capped at 9; vehicles beyond the driver count are Excess",
            "mature_driver": "N for everyone (AIG exposure ~0)",
        },
        "targets_checked": ["frequency_band", "severity_band", "persistency", "multi_policy", "years_licensed",
                            "safety_record", "marital", "annual_mileage", "symbol", "vehicle_age"],
        "variables": variables,
    }


def main(argv: list[str]) -> None:
    if len(argv) not in (3, 4):
        raise SystemExit(__doc__)
    plan = json.loads(Path(argv[1]).read_text())
    fre = fremtpl_stats(argv[2]) if len(argv) == 4 else FREMTPL_RECORDED
    out = Path(argv[-1])
    out.write_text(json.dumps(build(plan, fre), indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv)
