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


# California Casualty Indemnity Exchange, CA PPA class plan 2025, SERFF
# CALC-134242288 (CDI CA-24-A-CP-108), a mass-market book (456,023 BI car-years).
PGAC_DED = ("SERFF PGAC-133597737 (Permanent General CA PPA class plan 2023), Supporting Exhibits "
            "COMP DED / COLL DED, blended with an assumed standard-market mix")
CALCAS = "SERFF CALC-134242288 (California Casualty CA PPA class plan 2025)"
# Exhibit 6A sheet NDNV, BI exposure by drivers_vehicles (labelled; "4" = 4 or more).
CALCAS_HOUSEHOLD = {"1_1": 0.164471, "1_2": 0.060119, "1_3": 0.013442, "1_4": 0.021307, "2_1": 0.034836,
                    "2_2": 0.258129, "2_3": 0.117177, "2_4": 0.050696, "3_1": 0.002639, "3_2": 0.023348,
                    "3_3": 0.089935, "3_4": 0.070584, "4_1": 0.001242, "4_2": 0.005494, "4_3": 0.024333,
                    "4_4": 0.062248}
# Exhibit 6B sheet BI_Grp, earned premium / current factor by BI limit (exposure-equivalent
# shares). California Casualty does not write 15/30; "250/500 - 1000/1000" is grouped.
CALCAS_BI_LIMITS = {"30/60": 0.0724, "50/100": 0.2784, "100/300": 0.4411, "250/500": 0.2081}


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


# Step 3 inputs. Factor tables: AIG's current relativities (Exhibit 4 "Current
# factor"), applied to the coverages AIG applies them to, in AIG's rating order
# (manual Ed. 07-18, Rule 7). Limit and deductible factors: AIG manual Ed. 07-18,
# Rule 8 (deductibles from the $20,000-29,999 agreed value row, no full glass).
MANUAL_SOURCE = "AIG CA personal auto manual Ed. 07-18 (SERFF APCG-131307760), Rules 7 and 8"
RATING_ORDER = [  # (book column, AIG Exhibit 4 sheet)
    ("frequency_band", "Frequency"), ("severity_band", "Severity"), ("symbol", "Symbol"),
    ("safety_record", "Driver Safety Record"), ("years_licensed", "Years Licensed"),
    ("annual_mileage", "Mileage"), ("driver_type", "Driver Type"), ("household", "Household"),
    ("marital", "Marital"), ("persistency", "Persistency"), ("mature_driver", "Mature driver"),
    ("safety_feature", "Safety Feature"), ("student_away", "Student Away"), ("good_student", "Good student"),
    ("hybrid", "Hybrid"), ("abs", "ABS"), ("multi_policy", "Has HomePCPE"), ("business_use", "Business"),
]


def manual_template(plan: dict) -> dict:
    tables = {}
    for column, sheet_name in RATING_ORDER + [("good_driver", "GDD")]:
        per_cov = {}
        for cov, c in plan["coverages"].items():
            s = c["sheets"].get(sheet_name) or (plan["coverages"]["BI"]["sheets"][sheet_name] if sheet_name == "GDD" else None)
            if s is None:
                continue
            levels = s["levels"]
            if sheet_name == "GDD":
                levels = ["N" if lv.startswith("No") else "Y" for lv in levels]
            per_cov[cov] = {lv: round(f, 4) for lv, f in zip(levels, s["current"]) if f and f > 0}
        # A level the book can hold but a coverage's table leaves at 0 (e.g. PD
        # frequency band 18) takes the factor of the level before it, as a
        # manual's "use the highest band shown" note would.
        all_levels = list(dict.fromkeys(lv for tab in per_cov.values() for lv in tab))
        for tab in per_cov.values():
            last = None
            for lv in all_levels:
                if lv in tab:
                    last = tab[lv]
                elif last is not None:
                    tab[lv] = last
            for lv in all_levels:  # leading gaps take the first factor shown
                tab.setdefault(lv, next(iter(tab.values())))
        tables[column] = per_cov
    return {
        "source": MANUAL_SOURCE + "; relativities from " + AIG.replace(" BI exposure by level", " current factors"),
        "coverages": list(plan["coverages"]),
        "base_rates_aig": {cov: c["sheets"]["Marital"]["base_rate_current"] for cov, c in plan["coverages"].items()},
        "rating_order": [c for c, _ in RATING_ORDER] + ["limit_or_deductible", "good_driver"],
        "tables": tables,
        "limit_factors": {
            "BI": {"15/30": 1.00, "30/60": 1.26, "50/100": 1.50, "100/300": 1.85, "250/500": 2.33},
            "UM": {"15/30": 1.00, "30/60": 1.32, "50/100": 1.55, "100/300": 2.10, "250/500": 2.55},
            "PD": {"15/30": 1.00, "30/60": 1.26, "50/100": 1.34, "100/300": 1.42, "250/500": 1.49},
            "MP": {"15/30": 1.00, "30/60": 1.00, "50/100": 1.00, "100/300": 1.00, "250/500": 1.00},
        },
        "limit_note": "PD limit assumed to follow the BI tier (5k, 15k, 25k, 50k, 100k); MP at the $5,000 base limit.",
        "deductible_factors": {
            "Comp": {"250": 0.97, "500": 0.88, "1000": 0.75},
            "Coll": {"250": 0.99, "500": 0.94, "1000": 0.85},
        },
        "step_decimals": 2,
        "final_decimals": 0,
        "average_premium_targets": {
            "values": {"BI": 380, "PD": 335, "MP": 40, "UM": 95, "Comp": 280, "Coll": 700},
            "source": "placeholder (annual, per vehicle carrying the coverage, current manual): set so that, at "
                      "the step 5 loss ratio targets, claim frequency and paid severity land on California's "
                      "ISO Fast Track levels (CSAA's own for MP and UM); replace with NAIC Auto Insurance "
                      "Database California averages when available",
        },
    }


ISO = "ISO Fast Track CA (in CSAA SERFF WSUN-134134042, CDI standard exhibit 8), see synth/data/iso_fast_track_ca.csv"


def risk_template() -> dict:
    """Settings for step 5, the hidden true risk. Levels and trends follow California
    industry data; everything marked assumed is a starting value to revisit."""
    return {
        "base_date": "2025-07-01",
        "trend_source": {"BI": "BI", "PD": "PD", "MP": "BI", "UM": "BI", "Comp": "Comp", "Coll": "Coll",
                         "source": ISO},
        "severity_cpi": {"BI": "CPIMEDSL", "MP": "CPIMEDSL", "UM": "CPIMEDSL", "PD": "CUSR0000SETD",
                         "Coll": "CUSR0000SETD", "Comp": "CUSR0000SETD",
                         "note": "extends the Fast Track severity past 2023 with the CPI component plus the "
                                 "series' own excess over CPI since 2019 (capped at 5% a year)"},
        "paid_severity_2023q4": {"MP": 3059.12, "UM": 21674.53,
                                 "source": "CSAA own data, rolling four quarters to 2023 Q4 (same exhibit)"},
        "severity_cv": {"values": {"BI": 2.0, "UM": 2.0, "MP": 1.5, "PD": 1.2, "Comp": 1.5, "Coll": 1.0},
                        "source": "assumed (lognormal ground-up severity)"},
        "loss_and_dcc_ratio_targets": {
            "values": {"BI": 0.74, "PD": 0.70, "MP": 0.72, "UM": 0.65, "Comp": 0.62, "Coll": 0.72},
            "source": "assumed: expected non-catastrophe loss and DCC over premium at current rates, latest "
                      "accident year; sets the base frequency"},
        "dcc_ratio": {"values": {"BI": 0.10, "UM": 0.08, "MP": 0.04, "PD": 0.03, "Comp": 0.01, "Coll": 0.015},
                      "source": "assumed (DCC as a share of loss)"},
        "limits": {
            "BI": {"15/30": 15000, "30/60": 30000, "50/100": 50000, "100/300": 100000, "250/500": 250000},
            "UM": {"15/30": 15000, "30/60": 30000, "50/100": 50000, "100/300": 100000, "250/500": 250000},
            "PD": {"15/30": 5000, "30/60": 25000, "50/100": 50000, "100/300": 100000, "250/500": 250000},
            "MP": 5000,
            "note": "per claim: BI and UM at the per-person limit; PD limit follows the BI tier (assumed); "
                    "MP limit assumed $5,000; no limit on Comp and Coll",
        },
        "frailty_shape": {"value": 3.0, "source": "assumed: gamma policy effect with mean 1 (claims cluster "
                                                  "by household)"},
        "true_gaps": [
            {"table": "years_licensed", "levels": ["0", "1", "2", "3"], "coverages": ["BI", "PD", "Coll"],
             "factor": 1.12, "note": "newly licensed drivers are worse than the manual charges"},
            {"table": "annual_mileage", "levels": ["0-999", "1000-1999", "2000-2999"],
             "coverages": ["BI", "PD", "MP", "UM", "Comp", "Coll"], "factor": 1.15,
             "note": "the low-mileage discount is too generous"},
            {"table": "frequency_band", "levels": ["1", "2"], "coverages": ["BI", "PD", "MP", "UM", "Comp", "Coll"],
             "factor": 1.08, "note": "the two worst territory bands are underpriced"},
            {"table": "frequency_band", "levels": ["17", "18"],
             "coverages": ["BI", "PD", "MP", "UM", "Comp", "Coll"], "factor": 0.93,
             "note": "the two best territory bands are overpriced"},
        ],
        "cat_events": [
            {"name": "Wildfire (synthetic, Nov 2018)", "date": "2018-11-08", "frequency_band": ["16", "17", "18"],
             "hit_rate": 0.004, "severity": 22000, "cv": 0.6},
            {"name": "Wildfire (synthetic, Sep 2020)", "date": "2020-09-08", "frequency_band": ["15", "16"],
             "hit_rate": 0.002, "severity": 20000, "cv": 0.6},
            {"name": "Winter storm flooding (synthetic, Jan 2023)", "date": "2023-01-09",
             "frequency_band": ["7", "8", "9", "10"], "hit_rate": 0.0015, "severity": 9000, "cv": 0.8},
            {"name": "Wildfire (synthetic, Jan 2025)", "date": "2025-01-07", "frequency_band": ["1", "2"],
             "hit_rate": 0.003, "severity": 30000, "cv": 0.6},
        ],
        "cat_note": "assumed comprehensive catastrophe events on in-force vehicles in the named bands; dates "
                    "echo real California events, sizes are invented",
    }


def development_template() -> dict:
    """Settings for step 6, how each claim develops. Calibrated by hand so the triangles' link ratios sit near
    CSAA's California selections (BI, PD) and Schedule P peers (liability combined); the rest is assumed."""
    return {
        "report_delay_days": {
            "values": {"BI": [30, 0.10, 240], "PD": [6, 0.08, 150], "MP": [25, 0.05, 180], "UM": [45, 0.15, 300],
                       "Comp": [4, 0.02, 60], "Coll": [3, 0.02, 60]},
            "note": "exponential mean days, share reported late, late mean days (assumed)"},
        "closed_without_payment_share": {
            "values": {"BI": 0.30, "PD": 0.12, "MP": 0.20, "UM": 0.35, "Comp": 0.10, "Coll": 0.06},
            "note": "extra reported claims that close with no payment, as a share of paying claims (assumed)"},
        "settlement_days": {
            "values": {"BI": [480, 0.9, 0.3], "PD": [70, 1.0, 0.2], "MP": [150, 0.8, 0.2],
                       "UM": [500, 0.8, 0.25], "Comp": [15, 0.8, 0.1], "Coll": [20, 0.8, 0.1]},
            "note": "lognormal median days from report to final payment for a median-sized claim, sigma, and "
                    "how strongly bigger claims take longer (power of size over median)"},
        "zero_close_days": {"values": {"BI": 150, "PD": 40, "MP": 60, "UM": 200, "Comp": 30, "Coll": 30},
                            "note": "median days from report to closing without payment (lognormal sigma 0.8)"},
        "extra_payments": {"values": {"BI": 0.6, "PD": 0.3, "MP": 1.5, "UM": 1.2, "Comp": 0.1, "Coll": 0.2},
                           "note": "Poisson mean number of partial payments before the final one"},
        "case_reserve": {
            "values": {"BI": [0.78, 0.8], "PD": [0.85, 0.5], "MP": [0.9, 0.6], "UM": [0.85, 0.8],
                         "Comp": [1.0, 0.4], "Coll": [1.0, 0.4]},
            "note": "first case estimate = true remaining x lognormal(mean, sd); each later estimate moves the "
                    "mean toward 1 and shrinks the sd as payments are made (assumed)"},
        "benchmarks": {
            "csaa_paid_ldf": {"BI": [4.673, 1.491, 1.123, 1.056, 1.017, 1.001], "PD": [1.443, 1.021, 1.009, 1.0]},
            "csaa_incurred_ldf": {"BI": [1.203, 1.065, 1.025, 1.015, 0.994, 0.997], "PD": [1.198, 1.012, 1.002, 1.0]},
            "source": "CSAA SERFF WSUN-134134042, CDI standard exhibit 7, selected 3-year weighted loss & DCC "
                      "factors 12-24 onward"},
    }


CSAA_PA = "CSAA SERFF WSUN-134134042, CDI prior approval rate template (PriorAppRateTl, No Variance, Oct 2024)"


def expenses_template() -> dict:
    """Settings for step 7. The carrier's own expenses are assumed (typical for an independent-agency auto
    writer, total near the CDI efficiency standard); the regulator's parameters are copied from a filed template."""
    return {
        "fixed_in_2025_dollars": {
            "other_acquisition_per_new_policy": 120.0, "general_per_car_year": 75.0, "ulae_per_reported_claim": 320.0,
            "installment_fee_per_term": 12.0,
            "note": "assumed; general is per BI car-year (one per insured vehicle); inflated with CPI all items (CPIAUCSL), 2025 average = 1"},
        "variable": {
            "commission_rate": 0.14, "contingent_commission_rate": 0.01, "contingent_if_loss_ratio_below": 0.65,
            "other_acquisition_pct_written": 0.02, "general_pct_earned": 0.015, "premium_tax_rate": 0.0235,
            "licenses_fees_pct_written": 0.004, "ulae_pct_paid_loss": 0.02, "excluded_pct_written": 0.005,
            "note": "assumed except the premium tax rate (CDI template); excluded = CCR 2644.10 items "
                    "(institutional advertising, lobbying, fines)"},
        "noise_sd": 0.03,
        "investment": {
            "yield_formula": "0.6 x average 5-year Treasury over the prior three years + 0.4 x 3-month bill in the "
                             "year + 0.5% spread, less 0.25% investment expense",
            "federal_income_tax_on_investment": 0.1918, "source_fit": CSAA_PA},
        "cdi_parameters": {
            "efficiency_standard": {"liability": {"captive": 0.3053, "direct": 0.2263, "independent": 0.3493},
                                    "physical_damage": {"captive": 0.3221, "direct": 0.2484, "independent": 0.3537}},
            "leverage_factor": {"liability": 0.7705, "physical_damage": 1.2809},
            "reserves_ratio": {"liability": {"unearned_premium": 0.32, "loss": 1.16},
                               "physical_damage": {"unearned_premium": 0.32, "loss": 0.10}},
            "risk_free_rate": 0.0485, "premium_tax_rate": 0.0235, "last_year_of_data": 2022,
            "source": CSAA_PA + ", pages 5 and Efficiency Standard (3-year industry averages)"},
        "marketing_system": "independent",
    }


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
    variables.append(variable("bi_limit", "vehicle", list(CALCAS_BI_LIMITS), list(CALCAS_BI_LIMITS.values()),
                              CALCAS + ", Exhibit 6B BI_Grp (premium / current factor); 250/500 stands for 250/500 and up",
                              loadings={"household_age": 0.3}, note="Loading assumed: established households buy higher limits."))
    variables.append(variable("physical_damage_deductible", "vehicle", ["250", "500", "1000"],
                              [0.10, 0.50, 0.40], PGAC_DED, loadings={"vehicle_age": 0.3},
                              note="Comp and collision deductible. Permanent General's non-standard book (exposure = "
                                   "on-level premium / current factor) is about 2% $250, 28% $500, 3% $750, 62% $1,000, "
                                   "5% $2,000 for both coverages; blended half and half with a standard-market guess "
                                   "(20/55/25) and folded onto the manual's three deductibles. Older cars carry higher "
                                   "deductibles (loading assumed)."))

    # Household: California Casualty's labelled drivers_vehicles mix (mass market).
    # AIG's own household factors are keyed vehicles_drivers: they fall as the
    # first number rises (1_1 = 1.12 ... 6_1 = 0.741), the same "more vehicles per
    # driver, lower factor" pattern California Casualty files with labels.
    hh = []
    for lv, p in CALCAS_HOUSEHOLD.items():
        d, v = (int(x) for x in lv.split("_"))
        hh.append({"drivers": d, "vehicles": v, "vehicle_share": p})

    return {
        "line": "personal_auto",
        "state": "CA",
        "annual_statement_lines": ["19.2 Other private passenger auto liability", "21.1 Private passenger auto physical damage"],
        "exposure_unit": "car-year",
        "units": ["policy", "driver", "vehicle"],
        "policy_terms_months": [6, 12],
        "coverages": coverages,
        "household": {"source": CALCAS + ", Exhibit 6A NDNV, BI exposure by drivers_vehicles", "levels": hh},
        "reference_shares": {
            "source": AIG + " (excess_vehicle: " + CALCAS + "); reported next to the book, not forced",
            "excess_vehicle": round(sum(p * max(0, int(lv[2]) - int(lv[0])) / int(lv[2])
                                        for lv, p in CALCAS_HOUSEHOLD.items()), 4),
            "excess_vehicle_aig": round(sheet(plan, "Marital")["distribution"][0], 4),
            "good_driver": round(sheet(plan, "GDD")["distribution"][1], 4),
            # occasional drivers' share of vehicles that have a driver of their own
            "occasional_driver": round(
                sum(p for lv, p in zip(sheet(plan, "Driver Type")["levels"], sheet(plan, "Driver Type")["distribution"])
                    if lv.startswith("O_")) / (1 - sheet(plan, "Driver Type")["distribution"][0]), 4),
        },
        "manual": manual_template(plan),
        "risk": risk_template(),
        "development": development_template(),
        "expenses": expenses_template(),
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
