"""Do the data checks find the defects planted in the messy synthetic carrier?

Reads its raw files through column mappings, runs the standard checks, and
prints each planted defect from the answer key next to what was found.

    python scripts/check_messy_carrier.py /path/to/ca_auto_messy
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ferguson_ratemaking.data.checks import Report, run_checks
from ferguson_ratemaking.data.schema import ColumnMapping, Loaded, load, melt_coverages

COVERAGES = ("BI", "PDL", "MED", "UMBI", "OTC", "COLL")
YMD = "%Y%m%d"


def policy_transactions(folder: Path) -> Loaded:
    raw = pd.read_csv(folder / "P1_full_detail/policy_transactions.csv.gz", low_memory=False)
    days = (pd.to_datetime(raw.TXN_EXP_DT.astype(str), format=YMD) - pd.to_datetime(raw.TXN_EFF_DT.astype(str), format=YMD)).dt.days
    gone, came = (raw[c].fillna(False).astype(bool) for c in ("REMOVED", "ADDED"))
    kind = raw.TXN_TYPE_CD
    on = np.select([kind.isin(["NB", "RN", "RI"]), kind == "CN", (kind == "EN") & gone, (kind == "EN") & came], [1, -1, -1, 1], 0)
    for c in COVERAGES:
        raw[f"CAR_YEARS_{c}"] = days / 365 * on * (raw[f"{c}_IND"] == "Y")
    long = melt_coverages(raw, COVERAGES, {"premium": "WRTN_PREM_{coverage}", "car_years": "CAR_YEARS_{coverage}"})
    return load(long, ColumnMapping(
        "policy_transactions",
        dict(transaction_id="TXN_ID", policy_id="POL_NBR", risk_id="VEH_ID", coverage="coverage", transaction_type="TXN_TYPE_CD",
             booked_date="ACCT_DT", effective_date="TXN_EFF_DT", expiration_date="TXN_EXP_DT", term_effective_date="TERM_EFF_DT",
             written_premium="premium", written_exposure="car_years", territory="TERR_CD"),
        codes={"transaction_type": {"NB": "new", "RN": "renewal", "RI": "reinstatement", "CN": "cancellation", "EN": "endorsement"}},
        date_format=YMD))


def claims(folder: Path) -> tuple[Loaded, Loaded]:
    c = load(pd.read_csv(folder / "P1_full_detail/claims.csv"), ColumnMapping(
        "claims", dict(claim_id="CLM_NBR", policy_id="POL_NBR", risk_id="VEH_ID", coverage="COV_CD", loss_date="LOSS_DT",
                       report_date="RPT_DT", close_date="CLS_DT", cat_code="CAT_CD", status="CLM_STAT_CD"),
        codes={"status": {"C": "closed", "O": "open"}}, date_format=YMD))
    t = load(pd.read_csv(folder / "P1_full_detail/claim_transactions.csv.gz"), ColumnMapping(
        "claim_transactions", dict(claim_id="CLM_NBR", transaction_date="TRANS_DT", paid_loss="PD_LOSS_AMT", paid_alae="PD_ALAE_AMT",
                                   case_loss="OS_LOSS_AMT", case_alae="OS_ALAE_AMT"), date_format=YMD))
    return c, t


def premium_request(folder: Path) -> tuple[Loaded, Loaded]:
    book = folder / "P3_aggregates/Actuarial_Data_Request.xlsx"
    raw = pd.read_excel(book, sheet_name="Premium", header=2)
    raw = raw[pd.to_numeric(raw["Calendar Year"], errors="coerce").notna()]
    raw["start"] = raw["Calendar Year"].astype(int).astype(str) + "-01-01"
    p = load(raw, ColumnMapping("premium_summary", dict(
        period_start="start", coverage="Coverage", written_premium="Direct Written Premium", earned_premium="Direct Earned Premium",
        written_exposure="Written Car Years", earned_exposure="Earned Car Years")))
    rates = pd.read_excel(book, sheet_name="Rate History")
    rates = rates.melt(id_vars=["Eff Date"], value_vars=[c for c in rates if c.endswith(" %") and c != "Overall %"], var_name="cov")
    rates["cov"] = rates["cov"].str.replace(" %", "")
    r = load(rates, ColumnMapping("rate_changes", dict(effective_date="Eff Date", coverage="cov", change="value"), date_format="%m/%d/%Y"))
    return p, r


def loss_runs(folder: Path) -> tuple[pd.DataFrame, Loaded]:
    parts = []
    for path in sorted((folder / "P4_bordereau_loss_runs").glob("loss_run_*.csv")):
        parts.append(pd.read_csv(path).assign(evaluated=path.stem.removeprefix("loss_run_")))
    runs = pd.concat(parts, ignore_index=True)
    lost = pd.to_datetime(runs["Date of Loss"], format="%m/%d/%Y")
    summary = pd.DataFrame({
        "coverage": runs.Coverage, "origin_start": pd.to_datetime(lost.dt.year.astype(str) + "-01-01"),
        "evaluation_date": pd.to_datetime(runs.evaluated), "reported": 1}).groupby(["coverage", "origin_start", "evaluation_date"], as_index=False).sum()
    last = runs[runs.evaluated == runs.evaluated.max()]
    listing = load(last, ColumnMapping("claims", {
        "claim_id": "Claim Number", "policy_id": "Policy Number", "coverage": "Coverage", "loss_date": "Date of Loss",
        "report_date": "Date Reported", "close_date": "Date Closed", "cat_code": "CAT Code"}, date_format="%m/%d/%Y"))
    return summary, listing


def reports(folder: Path) -> dict[str, Report]:
    c, t = claims(folder)
    p3, rates = premium_request(folder)
    summary, listing = loss_runs(folder)
    return {
        "P1": run_checks({"policy_transactions": policy_transactions(folder), "claims": c, "claim_transactions": t}, as_of="2025-12-31"),
        "P3": run_checks({"premium_summary": p3, "rate_changes": rates}),
        "P4": run_checks({"loss_summary": summary, "claims": listing}, as_of="2025-12-31"),
    }


def main(argv: list[str]) -> None:
    folder = Path(argv[1])
    for package, report in reports(folder).items():
        print(f"\n{package}")
        for r in report.rows():
            print(f"  {r['severity']:<8}{r['check']}: {r['finding']}" + (f" (${r['amount']:,.0f})" if r["amount"] else ""))
    key = pd.read_csv(folder / "_answer_key/defect_log.csv")
    print("\nAnswer key")
    for d in key.itertuples():
        print(f"  {d.defect_id} {d.package} {d.file}: {d.defect_type}, {d.rows_affected:,} rows, {d.measure} off by {d.difference:,.0f}")


if __name__ == "__main__":
    main(sys.argv)
