"""Extract California Casualty's rate pages and worked examples (SERFF CALC-134242288).

    pdftotext -layout "CA Auto Rating Manual - complete_updated.pdf" manual.txt
    python scripts/extract_calcas_rating.py manual.txt "Exhibit_10_Rating Logic ....xlsx" tests/data/ca_calcas_rating_2025.json

Writes the manual's per-coverage tables (8, 10-17, 19) as printed, and the
five Exhibit 10 worksheets (factor by coverage, printed premium).
"""
import json
import re
import sys

import openpyxl

COVERAGES = ["BI", "PD", "MED", "UM", "UMPD", "CMP", "COL"]
SHEETS = {"Example 1": 36, "Example 2": 34, "Example 3 vehicle 1": 53, "Example 3 vehicle 2": 53, "Example 4": 30}


def manual_tables(text: str) -> dict:
    out: dict = {}
    table = section = None
    for line in text.splitlines():
        m = re.match(r"\s*TABLE (\d+[AB]?):", line)
        if m:
            table, section = m[1], ""
            continue
        if table not in ("8", "10", "11", "12", "13", "14A", "14B", "15", "16", "17", "19"):
            continue
        s = line.strip()
        if s in ("SINGLE", "MARRIED", "SINGLE DRIVER GSD", "ALL OTHER", "DTD", "Non-DTD", "OCCASIONAL", "PRINCIPAL"):
            section = s
            continue
        m = re.match(r"(.*?)\s+((?:\d+\.\d{3}\s*){7})$", s)
        if m:
            key = m[1].strip().rstrip(":").replace(",", "").replace(" - ", "-")
            out.setdefault(table, {}).setdefault(section, {})[key] = [float(x) for x in m[2].split()]
    # Table 13 prints the label of the principal "1" row on its own line
    out["13"]["PRINCIPAL"]["1"] = out["13"]["PRINCIPAL"]["<1"]
    return out


def worksheets(path: str) -> dict:
    wb = openpyxl.load_workbook(path, data_only=True)
    out = {}
    for name, head in SHEETS.items():
        ws = wb[name]
        rows, premium, total = {}, None, None
        for r in range(head + 1, ws.max_row + 1):
            label = ws.cell(r, 3).value
            vals = [ws.cell(r, c).value for c in range(5, 12)]
            if label == "Total Vehicle Premium":
                premium = vals
            elif label and label != "Driver Class Factor" and any(isinstance(v, (int, float)) for v in vals):
                rows[label.strip()] = [v if isinstance(v, (int, float)) else None for v in vals]
            if str(ws.cell(r, 8).value).startswith(("TOTAL PREMIUM", "VEHICLE PREMIUM")):
                total = ws.cell(r, 11).value
        out[name] = {"factors": rows, "premium": premium, "total": total}
    return out


if __name__ == "__main__":
    manual, xlsx, dest = sys.argv[1:]
    data = {"source": "SERFF CALC-134242288, California Casualty, CA private passenger auto, 2025: Rating Manual "
                      "Rev. 33 (04/01/25) and Exhibit 10 (2025-06-25)",
            "coverages": COVERAGES, "manual": manual_tables(open(manual).read()), "worksheets": worksheets(xlsx)}
    with open(dest, "w") as f:
        f.write(json.dumps(data, separators=(",", ":")) + "\n")
