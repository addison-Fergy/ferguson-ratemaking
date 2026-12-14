"""AIG Property Casualty, Private Client Group personal auto, California.
SERFF APCG-131964444 (CDI 19-2314), filed 2019 for 12/1/2019: indicated +29.8%,
filed +6.9%. From the filing zip saved in the Ferguson Drive folder.

* The CDI Prior Approval Rate Template (pages 7.1-7.7, seven coverages):
  every computed line of the CDI's own spreadsheet, rebuilt with
  ``california`` from the template's inputs (tests/data/ca_template_aig_2019.json,
  extracted by scripts/extract_ca_template.py from the filed .xlsm).
* Exhibits 14, 18, 19, 20 and the 2020 base rate correction exhibit.

The template test also runs on AIG's 2025 filing, SERFF APCG-134432425
(effective 4/1/2026, filed +28.8%, collector vehicles +43.5%), which uses
the newest template edition (12-19-2024); the collector template's prior
effective date (6/1/2003) exercises the four-year cap on the complement trend.
"""
import json
from datetime import date
from pathlib import Path

import pytest

from ferguson_ratemaking import california as ca
from ferguson_ratemaking.exhibit_checks import check_total
from ferguson_ratemaking.rounding import round_half_up

DATA = Path(__file__).parents[1] / "data"
TEMPLATES = {name: json.loads((DATA / f"ca_template_{name}.json").read_text())
             for name in ("aig_2019", "aig_2025", "aig_2025_collector")}
T = TEMPLATES["aig_2019"]
PAGES = [(name, cov) for name, t in TEMPLATES.items() for cov in t["coverages"]]


def years_between(a: str, b: str) -> float:
    return ca.complement_trend_years(date.fromisoformat(a), date.fromisoformat(b))


@pytest.mark.parametrize("name, cov", PAGES)
def test_cdi_template_rate_change_page(name, cov):
    c = TEMPLATES[name]["coverages"][cov]
    approx = lambda x: pytest.approx(x, rel=1e-9, abs=1e-12)
    # Adjusted premium and losses by year (rows 48-49).
    for i in range(3):
        if not isinstance(c["Prem_Earned"][i], (int, float)):
            continue
        assert c["Prem_Earned"][i] * c["Prem_Adj"][i] * c["Prem_Trend"][i] == approx(c["Prem_Adjusted"][i])
        assert (c["Losses"][i] * c["Loss_Devt"][i] * c["Loss_Trend"][i] * c["CAT_Adj"][i]
                == approx(c["Losses_Adjusted"][i]))
    # CDI parameters (rows 57-65).
    rng0 = ca.permitted_range(
        1.0, 0.0, efficiency_standard=c["EffStd_Final"], yield_=c["Yield"], investment_tax_rate=c["FIT_Inv"],
        underwriting_tax_rate=c["FIT_UW"], loss_reserves_ratio=c["ResRatio_Loss"],
        uep_reserves_ratio=c["ResRatio_UPR"], surplus_ratio=c["SurplusRatio"], leverage_factor=c["LevFact_Final"],
        max_rate_of_return=c["ROR_Max"], min_rate_of_return=c["ROR_Min"])
    assert rng0.fixed_investment_income == approx(c["InvInc_Fixed"])
    assert rng0.variable_investment_income == approx(c["InvInc_Variable"])
    assert (rng0.max_profit, rng0.min_profit) == (approx(c["Max_Profit"]), approx(c["Min_Profit"]))
    assert (rng0.max_denom, rng0.min_denom) == (approx(c["Max_Denom"]), approx(c["Min_Denom"]))
    # Trends: net annual trend, complement trend over prior -> proposed effective date.
    net = ca.net_annual_trend(c["Loss_Trend"][3], c["Prem_Trend"][3])
    assert net == approx(c["Net_AnnualTrend"])
    comp_trend = ca.complement_trend(net, years_between(c["prior_effective"], c["proposed_effective"]))
    assert comp_trend == approx(c["Comp_Trend"])
    # Per-exposure losses, complement, credibility weighting (rows 52-55), by year and total.
    for i in range(4):
        e = c["Exposures_Earned"][i]
        if not isinstance(e, (int, float)) or not e:
            continue
        tcrlp, actual = c["Prem_Adjusted"][i] / e, c["Losses_Adjusted"][i] / e
        comp = ca.complement_loss_and_dcce(tcrlp, comp_trend, rng0.max_denom, 0.0, rng0.fixed_investment_income)
        assert (tcrlp, actual, comp) == (approx(c["TCRLP_perExp"][i]), approx(c["LossDCCE_perExp"][i]),
                                         approx(c["CompLossDCCE_perExp"][i]))
        z = c["Credibility"]
        assert z * actual + (1 - z) * comp == approx(c["CredLoss_perExp"][i])
    # The §2644 band (rows 66-69): from the all-years credibility-weighted losses,
    # compared with the all-years adjusted premium per exposure (column H).
    rng = ca.permitted_range(
        c["CredLoss_perExp"][3], 0.0, efficiency_standard=c["EffStd_Final"], yield_=c["Yield"],
        investment_tax_rate=c["FIT_Inv"], underwriting_tax_rate=c["FIT_UW"], loss_reserves_ratio=c["ResRatio_Loss"],
        uep_reserves_ratio=c["ResRatio_UPR"], surplus_ratio=c["SurplusRatio"], leverage_factor=c["LevFact_Final"],
        max_rate_of_return=c["ROR_Max"], min_rate_of_return=c["ROR_Min"])
    assert (rng.minimum, rng.maximum) == (approx(c["Min_Premium"]), approx(c["Max_Premium"]))
    lo, hi = rng.change_at(c["TCRLP_perExp"][3])
    assert (lo, hi) == (approx(c["CHANGE_AT_MIN"]), approx(c["CHANGE_AT_MAX"]))


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_template_summary_ties_to_pages(name):
    t = TEMPLATES[name]
    s = t["summary"]
    covs = [k for k in s if k != "Combined"]
    prem = [s[k]["premium"] for k in covs]
    for k in covs:
        assert s[k]["min"] == pytest.approx(s[k]["premium"] * (1 + t["coverages"][k]["CHANGE_AT_MIN"]), rel=1e-12)
        assert s[k]["max"] == pytest.approx(s[k]["premium"] * (1 + t["coverages"][k]["CHANGE_AT_MAX"]), rel=1e-12)
    overall = sum(p * (1 + s[k]["proposed"]) for p, k in zip(prem, covs)) / sum(prem) - 1
    assert overall == pytest.approx(s["Combined"]["proposed"], rel=1e-12)
    assert sum(s[k]["max"] for k in covs) / sum(prem) - 1 == pytest.approx(s["Combined"]["change_max"], rel=1e-12)


def test_2025_filing_headline_numbers():
    main, coll = TEMPLATES["aig_2025"]["summary"]["Combined"], TEMPLATES["aig_2025_collector"]["summary"]["Combined"]
    # Memo: indication +58.8%, proposed +28.8%; collector indication +53.6%, proposed +43.5%.
    assert (round_half_up(main["change_max"], 3), round_half_up(main["proposed"], 3)) == (0.588, 0.288)
    assert (round_half_up(coll["change_max"], 3), round_half_up(coll["proposed"], 3)) == (0.536, 0.435)
    c = TEMPLATES["aig_2025_collector"]["coverages"]["COLL"]
    assert c["Comp_Trend"] == pytest.approx((1 + c["Net_AnnualTrend"]) ** 4 - 1)  # 22 years, capped at 4


def test_2025_exhibits_18_and_20():
    cur = [2_149_111, 1_359_120, 3_537_451, 248_631, 734_739, 3_134_679, 13_829_587]
    prop = [2_149_111, 1_359_120, 3_537_451, 248_631, 734_739, 3_359_698, 14_030_148]
    assert check_total("Exhibit 18 proposed", prop, 25_418_898) == []
    f = check_total("Exhibit 18 current", cur, 24_998_109)              # the printed total is $4,791 high
    assert len(f) == 1 and f[0].expected == 24_993_318
    # Exhibit 14's +1.70% for the category change divides by that printed total.
    assert round_half_up((sum(prop) - sum(cur)) / 24_998_109, 5) == 0.01702
    counts = [12, 1, 12, 26, 91, 691, 1779, 366, 58, 54, 13, 11, 2, 5, 9, 3, 3, 11, 11, 5, 28, 4, 3, 1, 0, 4,
              2, 2, 1, 32]
    assert sum(counts) == 3_240                                          # policyholders in the memo


def test_template_summary_and_exhibit_14_overall():
    s = T["summary"]
    covs = [k for k in s if k != "Combined"]
    prem = [s[k]["premium"] for k in covs]
    for k in covs:
        # Summary dollars = latest-year adjusted premium x (1 + change at min / max).
        assert s[k]["min"] == pytest.approx(s[k]["premium"] * (1 + T["coverages"][k]["CHANGE_AT_MIN"]), rel=1e-12)
        assert s[k]["max"] == pytest.approx(s[k]["premium"] * (1 + T["coverages"][k]["CHANGE_AT_MAX"]), rel=1e-12)
    assert sum(prem) == pytest.approx(s["Combined"]["premium"], rel=1e-12)
    assert sum(s[k]["min"] for k in covs) / sum(prem) - 1 == pytest.approx(s["Combined"]["change_min"], rel=1e-12)
    overall = sum(p * (1 + s[k]["proposed"]) for p, k in zip(prem, covs)) / sum(prem) - 1
    assert overall == pytest.approx(s["Combined"]["proposed"], rel=1e-12)
    assert round_half_up(overall, 3) == 0.069                        # the filed +6.9%
    # The memo's "+29.8% indication" is the change at maximum from the first two
    # template versions (29.77%, 29.76%); this third version, filed after the
    # objections, shows +30.3%. The memo was not updated.
    assert round_half_up(s["Combined"]["change_max"], 3) == 0.303
    # Every coverage's proposal sits inside its band except CSL (+20.0% vs minimum +16.2%: inside)
    # and MED (-15.0%, inside -34.4% .. -10.5%): all inside.
    assert all(s[k]["change_min"] <= s[k]["proposed"] <= s[k]["change_max"] for k in covs)


# ---- Exhibit 14: rate impact by component ----------------------------------------------
EX14_RERATED = [6_196_834.19, 4_513_695.54, 7_771_230.97, 1_658_936.36, 866_876.94, 4_337_240.42, 19_541_285.20]
EX14_TOTAL = [0.08, 0.09, 0.20, -0.15, 0.0, 0.02, 0.055]
EX14_MILEAGE = 0.0240514
EX14_BASE = [0.0546346, 0.0643997, 0.1718162, -0.1699635, -0.0234865, -0.0039562, 0.0302217]


def test_exhibit_14_components_multiply():
    for base, total in zip(EX14_BASE, EX14_TOTAL):
        assert (1 + EX14_MILEAGE) * (1 + base) - 1 == pytest.approx(total, abs=1e-6)
    # The total column (+6.90%) is weighted by the CDI template's latest-year adjusted
    # premium, not by the "re-rated current premium" row printed on the same exhibit:
    rerated = sum(w * t for w, t in zip(EX14_RERATED, EX14_TOTAL)) / sum(EX14_RERATED)
    assert round_half_up(rerated, 4) == 0.0751                       # +7.5% with the exhibit's own row


# ---- Exhibit 18: impact of the rule changes ---------------------------------------------
def test_exhibit_18_rule_impacts():
    regular, nonregular = (25_524, 51_041_030, 52_341_800), (6_345, 3_043_923, 3_043_923)
    impact = (regular[2] + nonregular[2]) / (regular[1] + nonregular[1]) - 1
    assert impact == pytest.approx(0.0240514, abs=2e-6)               # the +2.4% mileage impact
    assert regular[0] + nonregular[0] == 31_869                        # vehicles in the memo
    assert round_half_up(104_050 / 83_240 - 1, 2) == 0.25              # good driver rule, 49 vehicles
    # The two tables start from different current premium totals (by $24,585).
    f = check_total("Exhibit 18b current premium", [83_240, 53_977_128], 54_084_953)
    assert len(f) == 1 and f[0].expected == 54_060_368


# ---- Exhibit 19, the base rate correction, Exhibit 20 -------------------------------------
EX19 = {"BI": (189, 0.0546346, 199), "PD": (185, 0.0643997, 197), "CSL": (359, 0.1718162, 421),
        "MED": (50, -0.1699635, 42), "UMBI": (32, -0.0234865, 31), "UMCSL": (39, -0.0234865, 38),
        "UMPD": (18, -0.0234865, 18), "COMP": (237, -0.0039562, 236), "COLL": (1435, 0.0302217, 1478)}


def test_exhibit_19_proposed_base_rates_round_from_the_change():
    for cov, (cur, change, proposed) in EX19.items():
        assert round_half_up(cur * (1 + change), 0) == proposed, cov
    # The PDF version shows CSL 349 -> 409; the amended spreadsheet 359 -> 421 (the CSL base
    # rate correction of filings 18-148/18-150). Both round from the same +17.2%.
    assert round_half_up(349 * (1 + 0.1718162), 0) == 409


def test_base_rate_overstatement_correction():
    before = {"COMP": 237, "COLL": 1435}
    overstatement = {"COMP": 0.4630, "COLL": 0.2963}
    assert {k: round_half_up(v / (1 + overstatement[k]), 0) for k, v in before.items()} == {"COMP": 162, "COLL": 1107}
    assert round_half_up(236 / 1.4630, 0) == 161 and round_half_up(1478 / 1.2963, 0) == 1140
    # Column (8) = [1 + (6)] x [1 + (7)] - 1 gives back the filed change; the total row's
    # weights are the on-leveled trended earned premium (column 2).
    tp = [5_905_159, 4_064_350, 7_883_901, 1_800_298, 935_586, 782_734, 12_424, 6_156_832, 20_466_457]
    filed = [0.005, -0.10, -0.135, -0.35, 0.09, 0.09, 0.09, -0.18, 0.31]
    over = [0, 0, 0, 0, 0, 0, 0, 0.463, 0.2963]
    actual = [(1 + f) * (1 + o) - 1 for f, o in zip(filed, over)]
    corrected = [(1 + a) * (1 / (1 + o)) - 1 for a, o in zip(actual, over)]
    assert corrected == pytest.approx(filed)
    w = lambda xs: sum(a * b for a, b in zip(tp, xs)) / sum(tp)
    assert (round_half_up(w(over), 3), round_half_up(w(actual), 3)) == (0.186, 0.283)
    assert round_half_up(w(filed), 3) == 0.069


def test_exhibit_20_dislocation_counts_every_policyholder():
    counts = [0, 37, 992, 6852, 2503, 59, 2, 0]
    assert sum(counts) == 10_445                                      # policyholders in the memo
    assert sum(counts[3:5]) / sum(counts) > 0.89                       # 89% get +5% to +15%
