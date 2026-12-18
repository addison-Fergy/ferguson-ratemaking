"""Generator step 9: messy copies with planted defects.

Takes the clean packages from step 8 and writes a second copy that looks like
real carrier extracts, so Ferguson's mapping and data quality checks can be
tested. The clean copies are never touched.

Three kinds of change, every one written to a log that becomes part of the
answer key (step 10):

* **Labels** (``column_map.csv``): each package gets its own house style, using
  the alternative labels of the data model doc's measure dictionary (3.4):
  system column names in P1 (``CLM_NBR``, ``PD_LOSS_AMT``), a TPA's loss-run
  headings in P4 (``Indemnity Paid``), ``Prem Earned`` in P2, and so on. Code
  values change too (``OTC`` for comprehensive, ``CN`` for a cancellation),
  logged in ``code_map.csv``.
* **Layout**: dates as ``20250131`` or ``01/31/2025``, title rows above headers,
  wide triangles one tab per coverage with merged titles, subtotal rows,
  amounts in thousands, percentages as text.
* **Defects** (``defect_log.csv``, with the affected keys in
  ``defect_rows.csv``), one of each type in the doc's catalogue, planted at the
  rates in ``DEFAULT_SETTINGS``:

  ====================== =========================== ==========================================
  defect                 where                       what Ferguson should do
  ====================== =========================== ==========================================
  duplicate claims       P1 claims, P4 latest run    flag and remove the copy
  missing cat codes      P1 claims, P4 loss runs     spot the date cluster and ask
  cancellation signs     P1 policy transactions      flag; premium will not tie to counts
  purged closed claims   P4 loss runs after a purge  spot the drop in counts for older years
  net labelled direct    P3 premium                  detect the basis from ratios and ask
  coding change          P1, P4 territory codes      spot the break and map old codes to new
  stale manual page      manual workbook and PDF     re-rating fails for that page's factors
  ====================== =========================== ==========================================

Every defect is drawn with ``np.random.default_rng([seed, 9])``, so a carrier
file and seed always give the same messy copy.

Run: ``python -m ferguson_ratemaking.synth.messy <clean packages> <truth folder> <messy folder>``
"""
from __future__ import annotations

import json
import shutil
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .manual import Manual, rate_vehicles
from .render import LABEL, _pdf, manual_sheets

STEP = 9
COVERAGES = ["BI", "PD", "MP", "UM", "Comp", "Coll"]

DEFAULT_SETTINGS = {
    # share of reported claims copied; of the copies, the share given a new claim number
    "duplicate_claims": {"share": 0.004, "renumbered_share": 0.5},
    # how many catastrophe events lose their cat code
    "missing_cat_codes": {"events": 1},
    # share of cancellation transactions whose return premium is booked positive
    "cancellation_sign": {"share": 0.05},
    # a system purge in this year removes claims closed before the cutoff from every later loss run
    "purged_closed_claims": {"purge_year": 2023, "closed_before": "2019-07-01"},
    # a quota share starting this year; P3 shows premium net of it under a "direct" heading
    "net_as_direct": {"from_year": 2023, "ceded_share": 0.25},
    # the territory (frequency band) codes are renumbered for transactions from this date
    "coding_change": {"column": "frequency_band", "from": "2022-07-01"},
    # one manual page comes from the version before its last change
    "stale_manual_page": {},
}

EXPECTED_ACTION = {
    "duplicate_claims": "Flag and remove the copy",
    "missing_cat_codes": "Spot the date and territory cluster and ask whether it is a catastrophe",
    "cancellation_sign": "Flag; written premium will not tie to the policy count",
    "purged_closed_claims": "Spot the drop in counts for older accident years between loss runs",
    "net_as_direct": "Detect the net basis from premium per car-year against the rate history and ask",
    "coding_change": "Spot the break and map old codes to new",
    "stale_manual_page": "Spot that re-rating fails for that page's factors",
}

COVERAGE_CODES = {  # P1 system codes and P4 TPA names
    "system": {"BI": "BI", "PD": "PDL", "MP": "MED", "UM": "UMBI", "Comp": "OTC", "Coll": "COLL"},
    "tpa": {"BI": "Bodily Injury", "PD": "Property Damage", "MP": "Medical Payments", "UM": "Uninsured Motorist",
            "Comp": "Comprehensive", "Coll": "Collision"},
}
TXN_CODES = {"new": "NB", "renewal": "RN", "endorsement": "EN", "cancellation": "CN", "reinstatement": "RI"}
EVENT_CODES = {"report": "FNOL", "payment": "PMT", "close": "CLS"}


# --------------------------------------------------------------------------- log

@dataclass
class Messy:
    defects: pd.DataFrame
    defect_rows: pd.DataFrame
    columns: pd.DataFrame
    codes: pd.DataFrame
    checks: dict = field(default_factory=dict)


class _Log:
    def __init__(self):
        self.defects, self.rows, self.columns, self.codes = [], [], [], []

    def defect(self, kind: str, package: str, file: str, keys, measure: str, clean: float, messy: float,
               sheet: str = "", note: str = "") -> None:
        did = f"D{len(self.defects) + 1:02d}"
        keys = [str(k) for k in keys]
        self.defects.append({"defect_id": did, "defect_type": kind, "package": package, "file": file,
                             "sheet": sheet, "rows_affected": len(keys), "measure": measure,
                             "clean_value": round(float(clean), 2), "messy_value": round(float(messy), 2),
                             "difference": round(float(messy) - float(clean), 2),
                             "difference_pct": round((float(messy) / float(clean) - 1) if clean else 0.0, 4),
                             "expected_action": EXPECTED_ACTION[kind], "note": note})
        self.rows += [{"defect_id": did, "key": k} for k in keys]

    def rename(self, df: pd.DataFrame, mapping: dict[str, str], package: str, file: str, sheet: str = "",
               units: dict[str, str] | None = None) -> pd.DataFrame:
        units = units or {}
        for clean, label in mapping.items():
            if clean in df.columns:
                self.columns.append({"package": package, "file": file, "sheet": sheet, "label_in_file": label,
                                     "canonical_field": clean, "unit": units.get(clean, "")})
        return df.rename(columns=mapping)

    def block(self, package: str, file: str, sheet: str, title: str, canonical: str, unit: str = "") -> None:
        """A measure laid out as a titled block (wide triangle) instead of a column."""
        self.columns.append({"package": package, "file": file, "sheet": sheet, "label_in_file": title,
                             "canonical_field": canonical, "unit": unit})

    def code(self, field_name: str, clean: str, messy: str, where: str, note: str = "") -> None:
        self.codes.append({"field": field_name, "clean_value": clean, "value_in_file": messy, "where": where,
                           "note": note})


# --------------------------------------------------------------------------- helpers

def _ymd(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, errors="coerce")
    return d.dt.strftime("%Y%m%d").where(d.notna(), "")


def _mdy(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, errors="coerce")
    return d.dt.strftime("%m/%d/%Y").where(d.notna(), "")


def _incurred_at(tx: pd.DataFrame, when: str | None = None) -> pd.DataFrame:
    """Claim-level paid (sum), case (last) and incurred from claim transactions."""
    t = tx if when is None else tx[tx.event_date <= when]
    paid = t.groupby("claim_id")[["paid_loss", "paid_dcc"]].sum()
    case = t.groupby("claim_id")[["case_loss", "case_dcc"]].last()
    out = paid.join(case)
    out["incurred"] = out.paid_loss + out.paid_dcc + out.case_loss + out.case_dcc
    return out


def _written_cols(df: pd.DataFrame) -> list[str]:
    return [f"written_{c}" for c in COVERAGES if f"written_{c}" in df.columns]


def _title_sheet(ws, lines: list[str], width: int, merge: bool = True) -> None:
    for i, text in enumerate(lines, start=1):
        ws.cell(row=i, column=1, value=text)
        if merge and width > 1:
            ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=width)


# --------------------------------------------------------------------------- defect choices

def _choose(rng, n_total: int, share: float, minimum: int = 1) -> int:
    return int(min(n_total, max(minimum, round(share * n_total))))


def _pick_duplicates(rng, claims: pd.DataFrame, s: dict) -> tuple[pd.Series, set]:
    """Claim ids to copy, and the subset that gets a new number. Only closed claims that paid."""
    pool = claims[(claims.status == "closed") & (claims.with_payment.astype(str) == "True")].claim_id.to_numpy()
    n = _choose(rng, len(claims), s["share"])
    ids = pd.Series(np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False)))
    renum = set(rng.choice(ids.to_numpy(), size=int(round(len(ids) * s["renumbered_share"])), replace=False))
    return ids, renum


def _new_numbers(ids: pd.Series, renum: set) -> dict[str, str]:
    return {cid: f"C9{i:07d}" for i, cid in enumerate(sorted(renum), start=1)}


def _pick_cat_events(rng, claims: pd.DataFrame, s: dict) -> list[str]:
    events = sorted(e for e in claims.cat_event.dropna().unique() if str(e))
    k = min(s["events"], len(events))
    return sorted(rng.choice(events, size=k, replace=False).tolist()) if k else []


def _territory_scheme(rng, levels: list[str]) -> dict[str, str]:
    """Old band -> new code: a shuffled three-digit scheme, as after a territory redefinition."""
    new = rng.permutation(len(levels))
    return {lv: f"T{100 + int(k) + 1}" for lv, k in zip(levels, new)}


# --------------------------------------------------------------------------- P1

P1_CLAIM_COLS = {"claim_id": "CLM_NBR", "policy_id": "POL_NBR", "vehicle_id": "VEH_ID", "txn_id": "POL_TXN_ID",
                 "coverage": "COV_CD", "accident_year": "ACC_YR", "accident_date": "LOSS_DT",
                 "report_date": "RPT_DT", "close_date": "CLS_DT", "with_payment": "PAID_IND", "cat_event": "CAT_CD",
                 "deductible": "DED_AMT", "limit": "LMT_AMT", "status": "CLM_STAT_CD"}
P1_EVENT_COLS = {"claim_id": "CLM_NBR", "event_date": "TRANS_DT", "event": "TRANS_TYPE_CD",
                 "paid_loss": "PD_LOSS_AMT", "paid_dcc": "PD_ALAE_AMT", "case_loss": "OS_LOSS_AMT",
                 "case_dcc": "OS_ALAE_AMT"}
DATE_COLS = {"accident_date", "report_date", "close_date", "event_date", "txn_date", "eff_date", "exp_date",
             "term_start", "term_end", "cancel_date"}


def _policy_cols(columns) -> dict[str, str]:
    special = {"txn_id": "TXN_ID", "policy_id": "POL_NBR", "vehicle_id": "VEH_ID", "rated_driver_id": "DRVR_ID",
               "txn_type": "TXN_TYPE_CD", "txn_date": "ACCT_DT", "eff_date": "TXN_EFF_DT", "exp_date": "TXN_EXP_DT",
               "term_no": "TERM_SEQ", "term_start": "TERM_EFF_DT", "term_months": "TERM_MOS",
               "manual_version": "RATE_EDTN", "frequency_band": "TERR_CD", "severity_band": "SEV_TERR_CD",
               "bi_limit": "BI_LMT", "physical_damage_deductible": "PHYS_DMG_DED", "symbol": "VEH_SYM"}
    out = {}
    for c in columns:
        if c in special:
            out[c] = special[c]
        elif c.startswith("written_") and c[8:] in COVERAGES:
            out[c] = f"WRTN_PREM_{COVERAGE_CODES['system'][c[8:]]}"
        elif c.startswith("annual_") and c[7:] in COVERAGES:
            out[c] = f"ANNL_PREM_{COVERAGE_CODES['system'][c[7:]]}"
        elif c.startswith("has_") and c[4:] in COVERAGES:
            out[c] = f"{COVERAGE_CODES['system'][c[4:]]}_IND"
        else:
            out[c] = c.upper()
    return out


def _system_style(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if c in DATE_COLS:
            df[c] = _ymd(df[c])
        elif df[c].dtype == bool or c.startswith("has_") or c in ("with_payment", "excess"):
            df[c] = df[c].map({True: "Y", False: "N", "True": "Y", "False": "N"}).fillna("")
    if "coverage" in df:
        df["coverage"] = df.coverage.map(COVERAGE_CODES["system"])
    return df


def p1(src: Path, dst: Path, rng, s: dict, log: _Log, scheme: dict[str, str]) -> dict:
    dst.mkdir(parents=True, exist_ok=True)
    pkg = "P1"
    claims = pd.read_csv(src / "claims.csv", dtype={"cat_event": str})
    tx = pd.read_csv(src / "claim_transactions.csv.gz")
    inc = _incurred_at(tx)

    # duplicate claims, with their transactions
    ids, renum = _pick_duplicates(rng, claims, s["duplicate_claims"])
    newno = _new_numbers(ids, renum)
    dup = claims[claims.claim_id.isin(ids)].copy()
    dup_tx = tx[tx.claim_id.isin(ids)].copy()
    dup["claim_id"] = dup.claim_id.map(lambda c: newno.get(c, c))
    dup_tx["claim_id"] = dup_tx.claim_id.map(lambda c: newno.get(c, c))
    before = float(inc.incurred.sum())
    claims_m = pd.concat([claims, dup]).sort_values(["accident_date", "claim_id"], kind="stable")
    tx_m = pd.concat([tx, dup_tx]).sort_values(["event_date", "claim_id"], kind="stable")
    log.defect("duplicate_claims", pkg, "claims.csv; claim_transactions.csv.gz", ids, "incurred loss and DCC",
               before, before + float(inc.loc[ids].incurred.sum()),
               note=f"{len(renum)} of {len(ids)} copies carry a new claim number (C9...); the rest repeat the number")
    for old, new in newno.items():
        log.code("claim_id", old, new, "P1 claims (duplicate)", "renumbered copy of the same claim")

    # missing cat codes
    events = _pick_cat_events(rng, claims, s["missing_cat_codes"])
    hit = claims_m.cat_event.isin(events)
    cat_ids = claims_m[hit].claim_id
    cat_before = float(inc.loc[inc.index.isin(claims[claims.cat_event.fillna("") != ""].claim_id)].incurred.sum())
    claims_m.loc[hit, "cat_event"] = ""
    log.defect("missing_cat_codes", pkg, "claims.csv", cat_ids, "catastrophe incurred loss and DCC", cat_before,
               cat_before - float(inc.loc[inc.index.isin(cat_ids)].incurred.sum()),
               note=f"event(s) left uncoded: {'; '.join(events)}")

    # cat codes as short system codes
    cat_codes = {e: f"CAT{i:02d}" for i, e in enumerate(sorted(claims.cat_event.dropna().unique()), start=1) if e}
    for e, code in cat_codes.items():
        log.code("cat_event", e, code, "P1 claims")
    claims_m["cat_event"] = claims_m.cat_event.map(lambda e: cat_codes.get(e, "") if isinstance(e, str) else "")

    out = _system_style(claims_m)
    out["status"] = out.status.map({"open": "O", "closed": "C"})
    log.code("status", "open", "O", "P1 claims")
    log.code("status", "closed", "C", "P1 claims")
    log.rename(out, P1_CLAIM_COLS, pkg, "claims.csv").to_csv(dst / "claims.csv", index=False)
    txo = _system_style(tx_m)
    txo["event"] = txo.event.map(EVENT_CODES)
    for k, v in EVENT_CODES.items():
        log.code("event", k, v, "P1 claim transactions")
    log.rename(txo, P1_EVENT_COLS, pkg, "claim_transactions.csv.gz",
               units={"paid_loss": "incremental", "paid_dcc": "incremental", "case_loss": "balance after event",
                      "case_dcc": "balance after event"}).to_csv(dst / "claim_transactions.csv.gz", index=False)
    for k, v in COVERAGE_CODES["system"].items():
        log.code("coverage", k, v, "P1, all files")

    # policy transactions: cancellation signs and the territory recode
    pt = pd.read_csv(src / "policy_transactions.csv.gz", dtype={"frequency_band": str, "severity_band": str},
                     low_memory=False)
    wc = _written_cols(pt)
    canc = pt[pt.txn_type == "cancellation"]
    k = _choose(rng, len(canc), s["cancellation_sign"]["share"])
    flip = np.sort(rng.choice(canc.index.to_numpy(), size=k, replace=False))
    before = float(pt[wc].to_numpy().sum())
    pt.loc[flip, wc] = pt.loc[flip, wc].abs()
    log.defect("cancellation_sign", pkg, "policy_transactions.csv.gz", pt.loc[flip, "txn_id"], "written premium",
               before, float(pt[wc].to_numpy().sum()),
               note="return premium on these cancellations is booked positive")

    col, switch = s["coding_change"]["column"], s["coding_change"]["from"]
    moved = pt.txn_date >= switch
    pt.loc[moved, col] = pt.loc[moved, col].map(scheme)
    log.defect("coding_change", pkg, "policy_transactions.csv.gz", pt.loc[moved, "txn_id"],
               "transactions with the new territory codes", 0, int(moved.sum()),
               note=f"{col} renumbered for transactions booked on or after {switch}; see code_map.csv")
    pt["txn_type"] = pt.txn_type.map(TXN_CODES)
    for k2, v in TXN_CODES.items():
        log.code("txn_type", k2, v, "P1 policy transactions")
    pto = _system_style(pt)
    log.rename(pto, _policy_cols(pt.columns), pkg, "policy_transactions.csv.gz").to_csv(
        dst / "policy_transactions.csv.gz", index=False)

    inf = pd.read_csv(src / "in_force_listing.csv", dtype={"frequency_band": str, "severity_band": str})
    inf[col] = inf[col].map(scheme)
    infm = _system_style(inf)
    log.rename(infm, _policy_cols(inf.columns), pkg, "in_force_listing.csv").to_csv(
        dst / "in_force_listing.csv", index=False)
    return {"duplicate_ids": ids, "claims": len(claims_m), "duplicates": len(ids), "cat_events_uncoded": events,
            "cancellations_flipped": int(k), "recoded_transactions": int(moved.sum())}


# --------------------------------------------------------------------------- P2

P2_PREMIUM_COLS = {"period_start": "Period Begin", "coverage": "Cov", "written_premium": "Prem Wrtn",
                   "earned_premium": "Prem Earned", "written_exposure": "WCY", "earned_exposure": "ECY",
                   "unearned_premium_at_end": "UPR"}


def p2(src: Path, dst: Path, log: _Log, valuation: str) -> dict:
    dst.mkdir(parents=True, exist_ok=True)
    pkg, file = "P2", "data_mart_summaries.xlsx"
    sheets = pd.read_excel(src / file, sheet_name=None)
    subtotals = 0
    with pd.ExcelWriter(dst / file, engine="openpyxl") as x:
        for name, df in sheets.items():
            if name == "README":
                df.to_excel(x, sheet_name=name, index=False)
                continue
            if name.startswith("Premium_Exposure"):
                df = log.rename(df, P2_PREMIUM_COLS, pkg, file, name,
                                units={"written_exposure": "car-years", "earned_exposure": "car-years"})
                if name.endswith("Year"):
                    parts = []
                    for cov, g in df.groupby("Cov", sort=False):
                        tot = g.select_dtypes("number").sum().to_frame().T
                        tot.insert(0, "Cov", f"{cov} Total")
                        tot.insert(0, "Period Begin", "")
                        tot["UPR"] = np.nan  # a balance: the data mart leaves it blank on total rows
                        parts += [g, tot]
                        subtotals += 1
                    df = pd.concat(parts, ignore_index=True)
            elif name.split("_")[0] in ("Paid", "Incurred", "Reported", "Closed"):
                ages = [c for c in df.columns if c != "accident_year"]
                df = df.rename(columns={a: f"{a} mos" for a in ages} | {"accident_year": "Acc Yr"})
                measure = {"Paid": "paid_loss + paid_dcc", "Incurred": "reported (incurred) loss + dcc",
                           "Reported": "reported_count", "Closed": "closed_with_payment_count"}[name.split("_")[0]]
                log.block(pkg, file, name, name, measure, "cumulative, non-catastrophe")
            df.to_excel(x, sheet_name=name, index=False, startrow=3)
            _title_sheet(x.sheets[name], ["Example Auto Co. (synthetic) - Actuarial Data Mart",
                                          f"Extract run {valuation}; {name.replace('_', ' ')}"],
                         width=max(2, len(df.columns)), merge=False)
    return {"sheets": len(sheets), "subtotal_rows": subtotals}


# --------------------------------------------------------------------------- P3

def p3(src: Path, dst: Path, s: dict, log: _Log) -> dict:
    dst.mkdir(parents=True, exist_ok=True)
    pkg, file = "P3", "Actuarial_Data_Request.xlsx"
    pe = pd.read_csv(src / "premium_exposure_by_year.csv")
    tri = pd.read_csv(src / "triangles_annual_long.csv")
    rh = pd.read_csv(src / "rate_history.csv")

    # net premium under a direct heading
    nd = s["net_as_direct"]
    year = pd.to_datetime(pe.period_start).dt.year
    hit = year >= nd["from_year"]
    money = ["written_premium", "earned_premium", "unearned_premium_at_end"]
    before = float(pe.earned_premium.sum())
    pe.loc[hit, money] = (pe.loc[hit, money] * (1 - nd["ceded_share"])).round(2)
    log.defect("net_as_direct", pkg, file, [f"{y}-{c}" for y, c in zip(year[hit], pe.coverage[hit])],
               "earned premium", before, float(pe.earned_premium.sum()), sheet="Premium",
               note=f"calendar years {nd['from_year']}+ net of a {nd['ceded_share']:.0%} quota share, headed 'Direct'")

    with pd.ExcelWriter(dst / file, engine="openpyxl") as x:
        prem = pe.assign(period_start=year).copy()
        prem = log.rename(prem, {"period_start": "Calendar Year", "coverage": "Coverage",
                                 "written_premium": "Direct Written Premium",
                                 "earned_premium": "Direct Earned Premium", "written_exposure": "Written Car Years",
                                 "earned_exposure": "Earned Car Years",
                                 "unearned_premium_at_end": "Unearned Premium Reserve"}, pkg, file, "Premium")
        prem.to_excel(x, sheet_name="Premium", index=False, startrow=2)
        _title_sheet(x.sheets["Premium"], ["Example Auto Co. (synthetic): California Private Passenger Auto",
                                           "Direct premium and exposure by calendar year"], len(prem.columns))

        blocks = [("Paid Loss & ALAE ($000s)", lambda t: (t.paid_loss + t.paid_dcc) / 1000, "paid_loss + paid_dcc",
                   "$000s"),
                  ("Reported Loss & ALAE ($000s)", lambda t: (t.incurred_loss + t.incurred_dcc) / 1000,
                   "reported (incurred) loss + dcc", "$000s"),
                  ("Reported Claim Counts", lambda t: t.reported, "reported_count", ""),
                  ("Claims Closed With Payment", lambda t: t.closed_with_payment, "closed_with_payment_count", "")]
        nc = tri[~tri.cat.astype(bool)]
        for cov in COVERAGES:
            t = nc[nc.coverage == cov]
            if t.empty:
                continue
            ws_name = f"{cov} Triangles"
            row = 2
            for title, fn, canonical, unit in blocks:
                w = t.assign(v=fn(t)).pivot_table(index="accident_year", columns="age_months", values="v",
                                                  aggfunc="sum")
                w = w.round(1 if unit else 0)
                w.columns = [str(int(c)) for c in w.columns]
                w = w.rename_axis("Accident Year").reset_index()
                w.to_excel(x, sheet_name=ws_name, index=False, startrow=row + 1)
                ws = x.sheets[ws_name]
                ws.cell(row=row + 1, column=1, value=title)
                ws.merge_cells(start_row=row + 1, start_column=1, end_row=row + 1, end_column=len(w.columns))
                log.block(pkg, file, ws_name, title, canonical, ("cumulative, non-catastrophe, " + unit).strip(", "))
                row += len(w) + 4
            _title_sheet(x.sheets[ws_name], [f"{COVERAGE_CODES['tpa'][cov]}: evaluated at 12-month intervals"],
                         width=9)
        cat = tri[tri.cat.astype(bool)].drop(columns=["cat"])
        cat = log.rename(cat, {"coverage": "Cov", "accident_year": "AY", "age_months": "Lag",
                               "evaluation_date": "Eval Date", "paid_loss": "Paid Loss", "paid_dcc": "Paid ALAE",
                               "case_loss": "Case", "case_dcc": "Case ALAE", "reported": "Claims Rptd",
                               "closed_with_payment": "CWP", "closed_without_payment": "CNP",
                               "incurred_loss": "Inc Loss", "incurred_dcc": "Inc ALAE"}, pkg, file, "Catastrophe")
        cat.to_excel(x, sheet_name="Catastrophe", index=False)

        r = rh.copy()
        r["effective_date"] = _mdy(r.effective_date)
        pct = [c for c in r.columns if c.startswith("change_") or c == "overall_change"]
        for c in pct:
            r[c] = r[c].map(lambda v: f"{v:.1%}")
        r = log.rename(r, {"effective_date": "Eff Date", "manual_version": "Edition", "kind": "Type",
                           "tables_changed": "Tables Revised", "overall_change": "Overall %"}
                       | {f"change_{c}": f"{c} %" for c in COVERAGES}, pkg, file, "Rate History",
                       units={c: "percent as text" for c in pct})
        r.to_excel(x, sheet_name="Rate History", index=False)
    return {"premium_rows_net": int(hit.sum())}


# --------------------------------------------------------------------------- P4

P4_RUN_COLS = {"claim_id": "Claim Number", "policy_id": "Policy Number", "coverage": "Coverage",
               "accident_date": "Date of Loss", "report_date": "Date Reported", "status": "Status",
               "close_date": "Date Closed", "cat_event": "CAT Code", "paid_loss": "Indemnity Paid",
               "paid_dcc": "Expense Paid", "case_loss": "Indemnity Reserve", "case_dcc": "Expense Reserve",
               "incurred_loss": "Total Incurred Indemnity", "incurred_dcc": "Total Incurred Expense"}
P4_BDX_COLS = {"policy_id": "Policy Number", "term_no": "Term", "term_start": "Effective", "term_end": "Expiration",
               "term_months": "Term (Mos)", "kind": "Transaction", "manual_version": "Rate Edition",
               "vehicles": "Vehicles", "cancel_date": "Cancel Date", "garaging_frequency_band": "Territory",
               "garaging_severity_band": "Sev Territory"} | {f"written_{c}": f"{c} Prem" for c in COVERAGES}


def p4(src: Path, dst: Path, rng, s: dict, log: _Log, scheme: dict[str, str], dup_ids: pd.Series,
       cat_events: list[str]) -> dict:
    dst.mkdir(parents=True, exist_ok=True)
    pkg = "P4"
    runs = sorted(src.glob("loss_run_*.csv"))
    pg = s["purged_closed_claims"]
    out = {}
    for i, f in enumerate(runs):
        lr = pd.read_csv(f, dtype={"cat_event": str})
        run_year = int(f.stem[-10:-6])
        before = float((lr.incurred_loss + lr.incurred_dcc).sum())
        # the missing cat codes reach every loss run
        hit = lr.cat_event.isin(cat_events)
        if hit.any():
            cat_before = float((lr[lr.cat_event.fillna("") != ""].incurred_loss
                                + lr[lr.cat_event.fillna("") != ""].incurred_dcc).sum())
            log.defect("missing_cat_codes", pkg, f.name, lr[hit].claim_id, "catastrophe incurred loss and DCC",
                       cat_before, cat_before - float((lr[hit].incurred_loss + lr[hit].incurred_dcc).sum()),
                       note=f"event(s) left uncoded: {'; '.join(cat_events)}")
            lr.loc[hit, "cat_event"] = ""
        # purge of old closed claims from runs after the purge
        if run_year >= pg["purge_year"]:
            gone = (lr.status == "closed") & (lr.close_date < pg["closed_before"])
            log.defect("purged_closed_claims", pkg, f.name, lr[gone].claim_id, "incurred loss and DCC", before,
                       before - float((lr[gone].incurred_loss + lr[gone].incurred_dcc).sum()),
                       note=f"claims closed before {pg['closed_before']} deleted by a {pg['purge_year']} system purge")
            lr = lr[~gone]
        # duplicates in the latest run
        if i == len(runs) - 1:
            d = lr[lr.claim_id.isin(dup_ids)]
            log.defect("duplicate_claims", pkg, f.name, d.claim_id, "incurred loss and DCC",
                       float((lr.incurred_loss + lr.incurred_dcc).sum()),
                       float((lr.incurred_loss + lr.incurred_dcc).sum() + (d.incurred_loss + d.incurred_dcc).sum()),
                       note="the same claim number appears twice")
            lr = pd.concat([lr, d]).sort_values(["accident_date", "claim_id"], kind="stable")
        lr = lr.copy()
        money = ["paid_loss", "paid_dcc", "case_loss", "case_dcc", "incurred_loss", "incurred_dcc"]
        lr[money] = lr[money].round(2)
        for c in ("accident_date", "report_date", "close_date"):
            lr[c] = _mdy(lr[c])
        lr["status"] = lr.status.map({"open": "O", "closed": "C"})
        lr["coverage"] = lr.coverage.map(COVERAGE_CODES["tpa"])
        lr = log.rename(lr, P4_RUN_COLS, pkg, f.name)
        lr.to_csv(dst / f.name, index=False)
        out[f.name] = len(lr)
    for k, v in COVERAGE_CODES["tpa"].items():
        log.code("coverage", k, v, "P4 loss runs")

    b = pd.read_csv(src / "policy_bordereau.csv", dtype={"garaging_frequency_band": str,
                                                          "garaging_severity_band": str})
    switch = s["coding_change"]["from"]
    moved = b.term_start >= switch
    b.loc[moved, "garaging_frequency_band"] = b.loc[moved, "garaging_frequency_band"].map(scheme)
    log.defect("coding_change", pkg, "policy_bordereau.csv", b.loc[moved, "policy_id"] + "-" +
               b.loc[moved, "term_no"].astype(str), "terms with the new territory codes", 0, int(moved.sum()),
               note=f"Territory renumbered for terms starting on or after {switch}; see code_map.csv")
    for c in ("term_start", "term_end", "cancel_date"):
        b[c] = _mdy(b[c])
    log.rename(b, P4_BDX_COLS, pkg, "policy_bordereau.csv").to_csv(dst / "policy_bordereau.csv", index=False)
    return {"loss_run_rows": out}


# --------------------------------------------------------------------------- P5 to P7

def p5(src: Path, dst: Path, log: _Log) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    pkg = "P5"
    u = pd.read_csv(src / "selected_ultimates.csv")
    for c in ("incurred_loss_dcc", "selected_ultimate_loss_dcc"):
        u[c] = (u[c] / 1000).round(1)
    u["age_months"] = u.age_months.map(lambda a: f"{a} mos")
    log.rename(u, {"coverage": "Line", "accident_year": "AY", "age_months": "Age",
                   "incurred_loss_dcc": "Rptd Loss & ALAE ($000)", "incurred_cdf": "LDF",
                   "selected_ultimate_loss_dcc": "Ult Loss & ALAE ($000)", "selected_ultimate_counts": "Ult Cnt",
                   "method": "Method"}, pkg, "reserving_selections.csv",
               units={"incurred_loss_dcc": "$000s", "selected_ultimate_loss_dcc": "$000s",
                      "incurred_cdf": "age-to-ultimate"}).to_csv(dst / "reserving_selections.csv", index=False)
    pe = pd.read_csv(src / "premium_history.csv")
    log.rename(pe, {"period_start": "Yr Begin", "coverage": "Line", "written_premium": "WP",
                    "earned_premium": "EP", "written_exposure": "Written Exposure", "earned_exposure": "Exposure",
                    "unearned_premium_at_end": "UEP"}, pkg, "premium_history.csv",
               units={"earned_exposure": "earned car-years"}).to_csv(dst / "premium_history.csv", index=False)


def p6(src: Path, dst: Path, log: _Log) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    pkg = "P6"
    for f in src.glob("prior_filing_exhibits_*"):
        shutil.copy2(f, dst / f.name)
    for f in src.glob("new_diagonal_*.csv"):
        d = pd.read_csv(f)
        log.rename(d, {"coverage": "Coverage", "cat": "CAT", "accident_year": "Accident Period",
                       "age_months": "Development Lag", "evaluation_date": "Valuation", "paid_loss": "CumPaidLoss",
                       "paid_dcc": "CumPaidDCC", "case_loss": "CaseRsv", "case_dcc": "CaseDCC",
                       "reported": "ClaimsRptd", "closed_with_payment": "ClosedWithPay",
                       "closed_without_payment": "ClosedNoPay", "incurred_loss": "IncurLoss",
                       "incurred_dcc": "IncurDCC"}, pkg, f.name).to_csv(dst / f.name, index=False)
    for f in src.glob("new_year_premium_*.csv"):
        d = pd.read_csv(f)
        log.rename(d, {"period_start": "Year", "coverage": "Coverage", "written_premium": "DWP",
                       "earned_premium": "DEP", "written_exposure": "WE", "earned_exposure": "EE",
                       "unearned_premium_at_end": "UPR"}, pkg, f.name).to_csv(dst / f.name, index=False)


def p7(src: Path, dst: Path, log: _Log) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    pkg = "P7"
    shutil.copy2(src / "bureau_loss_costs.csv", dst / "bureau_loss_costs.csv")
    shutil.copy2(src / "carrier_expenses_by_year.csv", dst / "carrier_expenses_by_year.csv")
    e = pd.read_csv(src / "carrier_experience.csv")
    log.rename(e, {"accident_year": "Accident Year", "coverage": "Coverage",
                   "incurred_loss_dcc": "Incurred Losses incl ALAE", "reported_claims": "Claim Count"}, pkg,
               "carrier_experience.csv").to_csv(dst / "carrier_experience.csv", index=False)
    p = pd.read_csv(src / "carrier_premium_exposure.csv")
    log.rename(p, {"period_start": "Year", "coverage": "Coverage", "written_premium": "Written Premium",
                   "earned_premium": "Earned Premium", "written_exposure": "Written Exposures",
                   "earned_exposure": "Earned Exposures", "unearned_premium_at_end": "Unearned Premium"}, pkg,
               "carrier_premium_exposure.csv").to_csv(dst / "carrier_premium_exposure.csv", index=False)


# --------------------------------------------------------------------------- manual

def stale_manual(manuals: list[Manual]) -> tuple[Manual, str, int] | None:
    """The current manual with one factor page taken from the last version where that page differed.

    Returns None when no factor page ever changed (base-rate-only history), so no page can be stale.
    """
    current = manuals[-1]
    for old in reversed(manuals[:-1]):
        for table in current.rating_order:
            if table in current.tables and old.tables.get(table) != current.tables[table]:
                d = current.to_dict()
                d["tables"] = dict(d["tables"]) | {table: old.tables[table]}
                return Manual.from_dict(d), table, old.version
    return None


def manual(src_truth: Path, src_pkg: Path, dst: Path, log: _Log) -> dict:
    dst.mkdir(parents=True, exist_ok=True)
    manuals = [Manual.from_dict(m) for m in json.loads((src_truth / "manual_versions.json").read_text())]
    cur = manuals[-1]
    stale = stale_manual(manuals)
    m, table, old_version = stale if stale else (cur, "", cur.version)
    sheets = manual_sheets(m)
    name = f"rating_manual_v{cur.version}"
    with pd.ExcelWriter(dst / f"{name}.xlsx", engine="openpyxl") as x:
        for k, df in sheets.items():
            df.to_excel(x, sheet_name=k[:31], index=False)
    _pdf(dst / f"{name}.pdf", f"Example Auto Co. (synthetic) California private passenger auto rating manual, "
                              f"version {cur.version}, effective {cur.effective_date}", sheets)
    # effect: re-rate the in-force book with the stale page
    inf = pd.read_csv(src_pkg / "P1_full_detail" / "in_force_listing.csv", dtype=str)
    for c in COVERAGES:
        inf[f"has_{c}"] = inf[f"has_{c}"] == "True"
    booked = inf[[f"annual_{c}" for c in COVERAGES]].astype(float).to_numpy()
    rerated = rate_vehicles(m, inf)[COVERAGES].to_numpy()
    off = np.abs(rerated - booked).sum(axis=1) > 0.5
    if not stale:
        return {"stale_table": None, "vehicles_off": int(off.sum())}
    log.defect("stale_manual_page", "manual", f"{name}.xlsx; {name}.pdf", inf.loc[off, "vehicle_id"],
               "in-force annual premium re-rated with the file's manual", float(booked.sum()),
               float(rerated.sum()), sheet=table,
               note=f"page '{table}' is from version {old_version}, before its last change")
    return {"stale_table": table, "from_version": old_version, "vehicles_off": int(off.sum())}


# --------------------------------------------------------------------------- driver

def make_messy(clean: str | Path, truth: str | Path, folder: str | Path, seed: int | None = None,
               settings: dict | None = None) -> Messy:
    clean, truth, root = Path(clean), Path(truth), Path(folder)
    if root.resolve() == clean.resolve():
        raise ValueError("the messy copy must go to its own folder; the clean packages are never changed")
    s = {k: dict(v) for k, v in DEFAULT_SETTINGS.items()}
    for k, v in (settings or {}).items():
        s[k] = s.get(k, {}) | v
    carrier = json.loads((truth / "carrier.json").read_text())
    seed = carrier["seed"] if seed is None else seed
    rng = np.random.default_rng([seed, STEP])
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    log = _Log()
    valuation = (clean / "README.txt").read_text().split("Valuation date:")[1].split()[0]

    # one territory scheme for every package
    levels = list(json.loads((truth / "manual_versions.json").read_text())[-1]["tables"]
                  [s["coding_change"]["column"]]["BI"])
    scheme = _territory_scheme(rng, levels)
    for old, new in scheme.items():
        log.code(s["coding_change"]["column"], old, new, "P1 transactions and in-force, P4 bordereau",
                 f"new code from {s['coding_change']['from']}")

    claims = pd.read_csv(clean / "P1_full_detail" / "claims.csv", dtype={"cat_event": str})
    r1 = p1(clean / "P1_full_detail", root / "P1_full_detail", rng, s, log, scheme)
    dup_ids = r1.pop("duplicate_ids")
    r2 = p2(clean / "P2_data_mart", root / "P2_data_mart", log, valuation)
    r3 = p3(clean / "P3_aggregates", root / "P3_aggregates", s, log)
    r4 = p4(clean / "P4_bordereau_loss_runs", root / "P4_bordereau_loss_runs", rng, s, log, scheme, dup_ids,
            r1["cat_events_uncoded"])
    p5(clean / "P5_reserving", root / "P5_reserving", log)
    p6(clean / "P6_rollforward", root / "P6_rollforward", log)
    p7(clean / "P7_bureau", root / "P7_bureau", log)
    rm = manual(truth, clean, root / "manual", log)

    res = Messy(pd.DataFrame(log.defects), pd.DataFrame(log.rows), pd.DataFrame(log.columns),
                pd.DataFrame(log.codes))
    res.checks = {"seed": seed, "settings": s, "claims_in_clean_p1": len(claims), "p1": r1, "p2": r2, "p3": r3,
                  "p4": r4, "manual": rm,
                  "defects_by_type": res.defects.groupby("defect_type").size().to_dict(),
                  "every_type_planted": sorted(res.defects.defect_type.unique()) == sorted(EXPECTED_ACTION),
                  "labels_logged": len(res.columns)}
    key = root / "_answer_key"
    key.mkdir()
    res.defects.to_csv(key / "defect_log.csv", index=False)
    res.defect_rows.to_csv(key / "defect_rows.csv", index=False)
    res.columns.to_csv(key / "column_map.csv", index=False)
    res.codes.to_csv(key / "code_map.csv", index=False)
    (key / "messy_checks.json").write_text(json.dumps(res.checks, indent=1, default=str))
    (root / "README.txt").write_text(
        f"{LABEL}\nCarrier: {carrier['name']}\nSeed: {seed}\nValuation date: {valuation}\n\n"
        "Messy copy of the clean packages: relabelled columns, varied layouts and planted data defects.\n"
        "The _answer_key folder lists every defect, every column label and every recoded value. Hide it\n"
        "before a test run.\n")
    return res


def main(argv: list[str]) -> None:
    if len(argv) not in (4, 5):
        raise SystemExit("python -m ferguson_ratemaking.synth.messy <clean packages> <truth folder> "
                         "<messy folder> [seed]")
    res = make_messy(argv[1], argv[2], argv[3], int(argv[4]) if len(argv) == 5 else None)
    print(res.defects.drop(columns=["expected_action", "note"]).to_string())


if __name__ == "__main__":
    main(sys.argv)
