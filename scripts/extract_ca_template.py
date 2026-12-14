"""Pull the inputs and the CDI's computed values out of a filled California
Prior Approval Rate Template (.xlsm), for tests/golden/test_serff_ca_aig_auto.py.

Reads cached cell values only (openpyxl, data_only); macros are not run.

    python scripts/extract_ca_template.py PriorAppRateTl_....xlsm > tests/data/ca_template_aig_2019.json
"""
import json
import sys

import openpyxl

YEARLY = {"Prem_Earned", "Prem_Adj", "Prem_Trend", "Exposures_Earned", "Losses", "DCCE", "Loss_Devt", "DCCE_Devt",
          "Loss_Trend", "DCCE_Trend", "CAT_Adj", "Anc_Income", "Prem_Adjusted", "Losses_Adjusted", "TCRLP_perExp",
          "LossDCCE_perExp", "CompLossDCCE_perExp", "CredLoss_perExp"}
ROWS = ["Prem_Earned", "Prem_Adj", "Prem_Trend", "Exposures_Earned", "Losses", "DCCE", "Loss_Devt", "DCCE_Devt",
        "Loss_Trend", "DCCE_Trend", "CAT_Adj", "Anc_Income", "Credibility", "ExpRatio_Excluded", "FIT_Inv", "Yield",
        "FIT_UW", "EffStd_Final", "LevFact_Final", "PremTaxRate", "SurplusRatio", "ResRatio_UPR", "ResRatio_Loss",
        "ROR_RiskFree", "ROR_Min", "ROR_Max", "Prem_Adjusted", "Losses_Adjusted", "TCRLP_perExp", "LossDCCE_perExp",
        "CompLossDCCE_perExp", "CredLoss_perExp", "InvInc_Fixed", "InvInc_Variable", "Net_AnnualTrend", "Comp_Trend",
        "Max_Profit", "Min_Profit", "Min_Denom", "Max_Denom", "Min_Premium", "Max_Premium", "CHANGE_AT_MIN",
        "CHANGE_AT_MAX"]


def main(path):
    wb = openpyxl.load_workbook(path, data_only=True)
    out = {"coverages": {}, "summary": {}}
    for ws in wb:
        if not ws.title.endswith("Rate Change Calculation") or not ws["H12"].value:
            continue
        cov = {"prior_effective": str(ws["H9"].value)[:10], "proposed_effective": str(ws["H10"].value)[:10]}
        for row in ws.iter_rows(min_row=15, max_row=70):
            label = row[0].value
            if label in ROWS:
                vals = [c.value for c in row[4:8]]  # columns E-H: three years and projected/total
                cov[label] = vals if label in YEARLY else vals[3]
        out["coverages"][ws["H12"].value] = cov
    s = wb["2.Summary"]
    for r in range(9, 20):
        name = s[f"A{r}"].value
        if name:
            out["summary"][name] = {k: s[f"{c}{r}"].value for k, c in
                                    zip(("premium", "min", "max", "change_min", "change_max", "proposed", "proposed_premium"),
                                        "BCDEFGH")}
    json.dump(out, sys.stdout, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1])
