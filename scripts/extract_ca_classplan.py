"""Extract a CDI class plan sequential analysis (Exhibit 4) and proxy weights (Exhibit 7).

Built for AIG's 2017-2019 California private passenger auto class plan,
SERFF APCG-131307583 (CDI 18-150). Each Exhibit 4 workbook holds one
coverage, one sheet per rating factor, with these columns:

    Exposure | Distribution | Total Loss | Average Pure Premium Based On Prior
    Factors | Unadjusted Average Loss | Loss Residual | Adjusted Indicated
    Relativity | Credibility | Current factor | Complement: Balanced Current
    factor | Cred Wtd Indicated Relativity | Proposed factor | Balanced
    Proposed Factor | Proposed Weights | Current Weights

Exhibit 7 (the CDI "Proxy Weighting Factors" form, one .xls per coverage) is
read from page 1 of its PDF print, because the .xls needs a converter.

    python scripts/extract_ca_classplan.py <folder with the filing's
        Supporting Document Attachments> tests/data/ca_classplan_aig_2019.json

Values are read with openpyxl data_only (the cached results the filer
saved); no formulas or macros are evaluated. Sheets whose cells are #REF!
(dead tabs the filer left in) are skipped.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import openpyxl

COVERAGES = ["BI", "PD", "MP", "UM", "Comp", "Coll"]
COLUMNS = {
    "Exposure": "exposure",
    "Distribution": "distribution",
    "Total Loss": "total_loss",
    "Average Pure Premium Based On Prior Factors": "prior_pure_premium",
    "Unadjusted Average Loss": "average_loss",
    "Loss Residual": "residual",
    "Adjusted Indicated Relativity": "indicated",
    "Credibility": "credibility",
    "Current factor": "current",
    "Current factor*": "current",
    "Complement: Balanced Current factor": "balanced_current",
    "Cred Wtd Indicated Relativity": "credibility_weighted",
    "Proposed factor": "proposed",
    "Balanced Proposed Factor": "balanced_proposed",
    "Proposed Weights": "proposed_weight",
    "Current Weights": "current_weight",
}


def num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def read_sheet(ws) -> dict | None:
    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    if any(isinstance(v, str) and v.startswith("#REF") for r in rows for v in r):
        return None
    hdr = next(i for i, r in enumerate(rows) if any(isinstance(v, str) and v.strip() == "Exposure" for v in r))
    cols: dict[str, int] = {}
    for j, v in enumerate(rows[hdr]):
        key = COLUMNS.get(v.strip()) if isinstance(v, str) else None
        if key and key not in cols:  # first occurrence (frequency/severity sheets repeat some headers)
            cols[key] = j
    out: dict = {"factor": None, "base_rate_current": None, "base_rate_proposed": None, "full_credibility": None}
    for r in rows:
        for j, v in enumerate(r):
            if not isinstance(v, str):
                continue
            nxt = next((num(x) for x in r[j + 1:] if num(x) is not None), None)
            if v.strip() == "Current Base Rate":
                out["base_rate_current"] = nxt
            elif v.strip() == "Proposed Base Rate":
                out["base_rate_proposed"] = nxt
            elif "Full Credibility" in v:
                out["full_credibility"] = nxt
            elif v.strip() == "Category:" and out["factor"] is None:
                out["factor"] = next(x for x in r[j + 1:] if x)
    levels, data = [], {k: [] for k in cols}
    total = None
    for r in rows[hdr + 1:]:
        label = next((str(x).strip() for x in r[:2] if x not in (None, "")), "")
        exposure = num(r[cols["exposure"]])
        if label.lower() == "total" or (not label and exposure is not None):
            total = {k: num(r[j]) for k, j in cols.items()}
            break
        if exposure is None:
            continue
        levels.append(label)
        for k, j in cols.items():
            data[k].append(num(r[j]))
    out.update(levels=levels, **data, total=total)
    return out


def exhibit7_weights(pdf: Path) -> dict[str, float]:
    """Page 1 of the CDI proxy weighting form: factor name -> weight."""
    text = subprocess.run(["pdftotext", "-layout", "-f", "1", "-l", "1", str(pdf), "-"],
                          capture_output=True, text=True, check=True).stdout
    weights = {}
    for line in text.splitlines():
        # Two columns per line: "n Name  weight   n Name  weight".
        for m in re.finditer(r"(?:^\s*|\s{2,})(\d{1,2})\s+(.+?)\s{2,}(\d+\.\d{2})(?=\s|$)", line):
            weights[m.group(2).strip()] = float(m.group(3))
    return weights


def main(folder: str, out: str) -> None:
    root = Path(folder)
    result: dict = {"source": "SERFF APCG-131307583 (CDI 18-150), AIG Property Casualty, CA PPA class plan, "
                              "Exhibit 4 updated 3-4-19 and Exhibit 7 revised 2-21-19",
                    "coverages": {}}
    for cov in COVERAGES:
        wb = openpyxl.load_workbook(root / f"Exhibit4- {cov} - updated 3-4-19.xlsx", data_only=True, read_only=True)
        index = wb["Index"]
        idx = {}
        for r in index.iter_rows(values_only=True):
            if len(r) > 3 and isinstance(r[2], str) and num(r[3]) is not None:
                idx[r[2].strip()] = num(r[3])
        sheets = {}
        for ws in wb.worksheets[2:]:
            s = read_sheet(ws)
            if s is not None:
                sheets[ws.title] = s
        result["coverages"][cov] = {
            "index_weights": idx,
            "sheets": sheets,
            "exhibit7": exhibit7_weights(root / f"Exhibit 7_{cov} - Revised 2-21-19.pdf"),
        }
    Path(out).write_text(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main(*sys.argv[1:])
