"""Pull the testable exhibits out of CSAA's California class plans, for tests/golden/test_serff_ca_csaa_class_plans.py.

    python scripts/extract_ca_class_plans.py FOLDER > tests/data/ca_csaa_class_plans.json

FOLDER holds one folder per filing, named by its SERFF number, as SERFF zips it.
Reads cached cell values only (openpyxl, data_only); macros are not run.
"""

import json
import math
import sys
from pathlib import Path

import openpyxl

CLASS_PLANS = ("WSUN-131996504", "WSUN-131996506", "WSUN-132188015", "WSUN-132386744")
MEMBER = "(4) Proposed Base Rates, Member"


def number(x):
    return x if isinstance(x, (int, float)) else None


def book(folder, filing, name):
    path = folder / filing / "Supporting Document Attachments" / name
    return openpyxl.load_workbook(path, data_only=True)


def worksheet(ws):
    """Exhibit 10: a line per rating step, a factor and a subtotal column per coverage."""
    columns = {str(ws.cell(8, c).value): c for c in range(2, 16, 2)}
    lines = []
    for r in range(9, 40):
        label = str(ws.cell(r, 1).value or "").strip()
        if label.startswith("Vehicle Total"):
            return {"coverages": list(columns), "lines": lines, "total": ws.cell(r, 15).value}
        if label == "Good Driver Discount?":
            lines.append([label, ws.cell(r, 2).value, None])
        elif label:
            factors, subtotals = ([number(ws.cell(r, c + i).value) for c in columns.values()] for i in (0, 1))
            lines.append([label, factors, subtotals])
    raise ValueError(f"{ws.title}: no vehicle total")


def rating_example(ws):
    """The Exchange rate filing's worked example: the same steps, written down the page."""
    names, lines = [ws.cell(r, 6).value for r in range(3, 11)], []
    for r in range(3, 213):
        label = ws.cell(r, 5).value
        if label and ws.cell(r, 6).value == names[0]:
            block = range(r, r + len(names))
            lines.append([label, [ws.cell(q, 7).value for q in block], [ws.cell(q, 8).value for q in block]])
    return {"coverages": names, "lines": lines, "total": sum(lines[-1][2])}


def revenue_neutral(ws):
    """Exhibit 8: premium before and after, and the base rates that offset the change."""
    rows = {str(ws.cell(r, 1).value).strip(): r for r in range(6, 26) if ws.cell(r, 1).value}
    columns = [c for c in range(2, 10) if ws.cell(6, c).value]
    before, after = (next(r for k, r in rows.items() if k.startswith(n)) for n in ("(1)", "(2)"))
    return {
        ws.cell(6, c).value: [ws.cell(r, c).value for r in (before, after, rows["(3) Current Base Rates, Member"], rows[MEMBER])]
        for c in columns
    }


def model_years(ws):
    """Exhibit 9B: year, exposure, premium, losses, claims, current factor, then the printed answers."""
    keep = (1, 2, 3, 4, 5, 9, 7, 10, 12)  # credibility, indicated and proposed factor
    rows = [r for r in range(14, 80) if number(ws.cell(r, 1).value)]
    return {"rows": [[ws.cell(r, c).value for c in keep] for r in rows], "change": ws.cell(rows[-1] + 1, 14).value}


def coefficients(ws):
    """Exhibit 05: the symbol model's categorical terms, with '-' marking each base level."""
    out = []
    for r in range(3, ws.max_row + 1):
        name = str(ws.cell(r, 2).value or "")
        if name.startswith(("Body Style", "Engine Fuel", "ABS 2", "No Security")):
            variable, _, level = name.partition(" (")
            out.append([variable.strip(), level.rstrip(") "), number(ws.cell(r, 3).value), number(ws.cell(r, 4).value)])
    return out


def selected_factors(ws):
    """Objection 11 exhibit: the factor for each code, by variable."""
    out, variable = {}, None
    for r in range(1, ws.max_row + 1):
        label, value = ws.cell(r, 2).value, ws.cell(r, 5).value
        if value == "Indicated Factor":
            variable = str(label).strip()
            out[variable] = {}
        elif variable and label is not None and number(value) is not None and variable.endswith("_CD"):
            out[variable][str(label)] = value
    return {k: v for k, v in out.items() if v}


def compact(x):
    if isinstance(x, float):
        return int(x) if math.isfinite(x) and x == int(x) and abs(x) < 1e15 else x
    if isinstance(x, dict):
        return {k: compact(v) for k, v in x.items()}
    return [compact(v) for v in x] if isinstance(x, list) else x


def main(folder):
    folder = Path(folder)
    sheets = {}
    for filing in CLASS_PLANS:
        for ws in book(folder, filing, "Exhibit 10 Rating Logic.xlsx"):
            sheets[f"{filing} {ws.title.removeprefix('Exh 10 ')}"] = worksheet(ws)
    sheets["WSUN-134058272 example"] = rating_example(book(folder, "WSUN-134058272", "CSAA IE Rating Example.xlsx")["Example"])
    answers = book(folder, "WSUN-132188015", "6.23.2020 Objection 11 Exhibit.xlsx")
    model = book(folder, "WSUN-132188015", "Exhibit 05.xlsx")
    years = book(folder, "WSUN-132386744", "Exhibit 09B Proposed Model Year Factors.xlsx")
    out = {
        "worksheets": sheets,
        "revenue_neutral": {
            f: revenue_neutral(book(folder, f, "Exhibit 08 Revenue Neutral.xlsm").worksheets[0])
            for f in ("WSUN-131996506", "WSUN-132188015")
        },
        "model_years": {ws.title.removeprefix("Exh 9B - "): model_years(ws) for ws in years},
        "coefficients": {"COMP": coefficients(model["d1. Comp Symbol Modeling"]), "COLL": coefficients(model["d2. Coll Symbol Modeling"])},
        "factors": {k: selected_factors(answers[f"{k} GLM Factor"]) for k in ("COMP", "COLL")},
    }
    json.dump(compact(out), sys.stdout, separators=(",", ":"))


if __name__ == "__main__":
    main(*sys.argv[1:])
