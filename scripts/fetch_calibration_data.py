"""Fetch the public data the generator calibrates to and save small summaries in the package.

Two sources, both free and public:

* **CPI** (BLS, via FRED's CSV download): the severity trend drivers for auto
  (generator step 5). Saved whole as ``synth/data/cpi_monthly.csv`` (US
  government data, public domain).
  - CPIMEDSL: medical care (bodily injury, medical payments, UM)
  - CUSR0000SETD: motor vehicle maintenance and repair (collision, PD)
  - CUSR0000SETA02: used cars and trucks (comprehensive, total losses)
  - CPIAUCSL: all items (general inflation, expenses)
* **Schedule P** (CAS loss reserving database, private passenger auto
  liability/medical, net of reinsurance): the development benchmarks for
  step 6 and the loss ratio range for step 5. Two vintages: accident years
  1988-1997 (casact.org) and 1998-2007 (the 2025 refresh bundled with the
  ``chainladder`` package on PyPI). Only percentile summaries are saved, in
  ``synth/data/schedule_p_ppauto_benchmarks.json``.

    python scripts/fetch_calibration_data.py

Needs network access to fred.stlouisfed.org, www.casact.org and pypi.org.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "src/ferguson_ratemaking/synth/data"
CPI = {
    "CPIMEDSL": "Medical care",
    "CUSR0000SETD": "Motor vehicle maintenance and repair",
    "CUSR0000SETA02": "Used cars and trucks",
    "CPIAUCSL": "All items",
}
CAS_1988 = "https://www.casact.org/sites/default/files/2021-04/ppauto_pos.csv"
CHAINLADDER = "chainladder==0.10.1"
SIZE_BUCKETS = [(0, 10_000, "under $10M"), (10_000, 100_000, "$10M to $100M"), (100_000, np.inf, "over $100M")]


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def fetch_cpi() -> pd.DataFrame:
    frames = []
    for sid in CPI:
        d = pd.read_csv(io.BytesIO(get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")))
        d.columns = ["month", sid]
        frames.append(d.set_index("month"))
    cpi = pd.concat(frames, axis=1).sort_index()
    return cpi[cpi.index >= "1985-01-01"]


RATES = {"GS5": "5-year Treasury constant maturity, %", "TB3MS": "3-month Treasury bill, %"}


def fetch_rates() -> pd.DataFrame:
    """Treasury yields (Federal Reserve H.15 via FRED): drive the synthetic carrier's portfolio yield (step 7)."""
    frames = []
    for sid in RATES:
        d = pd.read_csv(io.BytesIO(get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")))
        d.columns = ["month", sid]
        frames.append(d.set_index("month"))
    r = pd.concat(frames, axis=1).sort_index()
    return r[r.index >= "2000-01-01"]


def write_rates() -> None:
    r = fetch_rates()
    (OUT / "treasury_monthly.csv").write_text(
        "# Federal Reserve H.15 via FRED (fred.stlouisfed.org), monthly averages. " +
        "; ".join(f"{k} = {v}" for k, v in RATES.items()) + "\n" + r.to_csv())
    print(f"Treasury: {len(r)} months, through {r.index[-1]}")


def schedule_p() -> pd.DataFrame:
    old = pd.read_csv(io.BytesIO(get(CAS_1988)))
    old = old.rename(columns={"IncurLoss_B": "inc", "CumPaidLoss_B": "paid", "BulkLoss_B": "bulk",
                              "EarnedPremNet_B": "ep"})
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "pip", "download", CHAINLADDER, "--no-deps", "-q", "-d", tmp], check=True)
        wheel = next(Path(tmp).glob("chainladder-*.whl"))
        with zipfile.ZipFile(wheel) as z:
            new = pd.read_csv(z.open("chainladder/utils/data/clrd2025.csv"))
    new = new[new.LOB == "ppauto"].rename(columns={"IncurredLosses": "inc", "CumPaidLoss": "paid",
                                                   "BulkLoss": "bulk", "EarnedPremNet": "ep"})
    cols = ["GRCODE", "AccidentYear", "DevelopmentLag", "inc", "paid", "bulk", "ep"]
    old["vintage"], new["vintage"] = "1988-1997", "1998-2007"
    return pd.concat([old[cols + ["vintage"]], new[cols + ["vintage"]]], ignore_index=True)


def benchmarks(sp: pd.DataFrame) -> dict:
    sp = sp.copy()
    sp["case_incurred"] = sp.inc - sp.bulk
    # keep companies with positive premium in every accident year and losses at every lag
    good = sp.groupby(["vintage", "GRCODE"]).filter(
        lambda g: (g.ep > 0).all() and (g.paid > 0).all() and (g.case_incurred > 0).all() and len(g) == 100)
    size = good.groupby(["vintage", "GRCODE"]).ep.mean()
    out = {"source": "CAS loss reserving database (NAIC Schedule P), private passenger auto liability/medical, "
                     "net; AY 1988-1997 (casact.org) and 1998-2007 (chainladder 0.10.1 clrd2025)",
           "built": date.today().isoformat(),
           "companies": int(len(size)),
           "size_buckets": {}}
    for lo, hi, label in SIZE_BUCKETS:
        keys = size[(size >= lo) & (size < hi)].index
        g = good.set_index(["vintage", "GRCODE"]).loc[keys].reset_index()
        b = {"companies": int(len(keys)), "link_ratios": {}}
        for measure in ("paid", "case_incurred"):
            wide = g.pivot_table(index=["vintage", "GRCODE", "AccidentYear"], columns="DevelopmentLag", values=measure)
            per = {}
            for lag in range(1, 10):
                # volume-weighted age-to-age factor per company, all accident years available
                num = wide[lag + 1].groupby(level=[0, 1]).sum()
                den = wide[lag].groupby(level=[0, 1]).sum()
                f = (num / den).replace([np.inf, -np.inf], np.nan).dropna()
                per[f"{lag * 12}-{(lag + 1) * 12}"] = {q: round(float(f.quantile(p)), 4)
                                                      for q, p in (("p10", .1), ("p50", .5), ("p90", .9))}
            b["link_ratios"][measure] = per
        ult = g[g.DevelopmentLag == 10]
        lr = (ult.groupby(["vintage", "GRCODE"]).inc.sum() / ult.groupby(["vintage", "GRCODE"]).ep.sum())
        b["loss_ratio_at_120_months"] = {q: round(float(lr.quantile(p)), 4)
                                         for q, p in (("p10", .1), ("p50", .5), ("p90", .9))}
        out["size_buckets"][label] = b
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cpi = fetch_cpi()
    (OUT / "cpi_monthly.csv").write_text(
        "# BLS CPI-U via FRED (fred.stlouisfed.org), seasonally adjusted. " +
        "; ".join(f"{k} = {v}" for k, v in CPI.items()) + "\n" + cpi.to_csv())
    print(f"CPI: {len(cpi)} months, through {cpi.index[-1]}")
    write_rates()
    b = benchmarks(schedule_p())
    (OUT / "schedule_p_ppauto_benchmarks.json").write_text(json.dumps(b, indent=1) + "\n")
    print(f"Schedule P: {b['companies']} companies")


if __name__ == "__main__":
    main()
