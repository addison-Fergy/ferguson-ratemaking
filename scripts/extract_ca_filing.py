"""Pull a whole California rate filing out of its two CDI workbooks, for tests/golden/test_serff_ca_rate_filings.py.

The Standard Exhibits Template holds the experience (quarterly premium and
losses, triangles, fitted trends). The Prior Approval Rate Template holds what
the carrier selected and the permitted range the Department's formula gave.
Reads cached cell values only (openpyxl, data_only); macros are not run.

    python scripts/extract_ca_filing.py StdExhTl.xlsm PriorAppRateTl.xlsm > tests/data/ca_filing_csaa.json
"""

import difflib
import json
import sys

import openpyxl

TRIANGLES = (
    "Incurred Loss & DCCE",
    "Paid Loss & DCCE",
    "Reported Claim Count",
    "Closed With Payment Claim Count",
    "Closed Without Payment Claim Count",
)
YEARLY = {
    "earned_premium": "California Direct Earned Premium",
    "on_level_factor": "Premium Adjustment Factor",
    "premium_trend_factor": "Premium Trend Factor1",
    "fees": "Miscellaneous Fees and Flat Charges",
    "losses": "Historic Losses",
    "development_factor": "Loss Development Factor",
    "loss_trend_factor": "Loss Trend Factor1",
    "cat_factor": "Catastrophe Adjustment Factor",
    "ancillary_income": "Ancillary Income",
}
DEPARTMENT = {
    "efficiency_standard": "EffStd_Final",
    "yield_": "Yield",
    "investment_tax_rate": "FIT_Inv",
    "underwriting_tax_rate": "FIT_UW",
    "loss_reserves_ratio": "ResRatio_Loss",
    "uep_reserves_ratio": "ResRatio_UPR",
    "surplus_ratio": "SurplusRatio",
    "leverage_factor": "LevFact_Final",
    "max_rate_of_return": "ROR_Max",
    "min_rate_of_return": "ROR_Min",
}
FIRST, LAST = 11, 37  # rows of the 27 quarters in Exhibits 5 and 8


def number(x):
    return x if isinstance(x, (int, float)) else None


def headings(ws, row):
    """Coverage name -> its first column."""
    cells = ((ws.cell(row, c).value, c) for c in range(1, ws.max_column + 1))
    return {v: c for v, c in cells if isinstance(v, str) and v.strip()}


def column_of(name, found):
    """The coverage's column, allowing for a typing slip between the two workbooks ("Underininsured")."""
    close = difflib.get_close_matches(name, list(found), n=1, cutoff=0.95)
    if not close:
        raise KeyError(f"{name!r} is not a coverage in the Standard Exhibits Template")
    return found[close[0]]


def fits(ws, rows, start, stop, count):
    """{points: fitted yearly changes} from the 8 pt ... 24 pt table beside the selections."""
    out = {}
    for r in rows:
        row = [ws.cell(r, c).value for c in range(start, stop)]
        at = [i for i, v in enumerate(row) if isinstance(v, str) and v.endswith(" pt")]
        values = [v for v in row[at[-1] + 1 :] if v is not None] if at else []
        if len(values) == count:
            out[row[at[-1]][:-3]] = [number(v) for v in values]
    return out


def triangles(ws, column):
    out, selected = {}, None
    for r in range(1, ws.max_row + 1):
        title = str(ws.cell(r, 1).value).strip()
        name = next((t for t in TRIANGLES if title == f"Non-Catastrophe {t} Development - Annual Triangles"), None)
        if name is None:
            continue
        out[name] = {}
        for q in range(r + 5, r + 15):
            year = number(ws.cell(q, column).value) or ws.cell(q, 1).value
            row = [number(ws.cell(q, column + 2 + j).value) for j in range(10)]
            out[name][str(year // 10)] = [v for v in row if v is not None]
        if name == TRIANGLES[0]:
            at = next(q for q in range(r + 16, r + 36) if str(ws.cell(q, 1).value).strip() == "Selected")
            selected = [ws.cell(at, column + 2 + j).value for j in range(10)]
    return out, selected


def main(standard, prior):
    std, rate = (openpyxl.load_workbook(p, data_only=True) for p in (standard, prior))
    prem, tri, loss = std["2.Exhibit 5"], std["3.Exhibit 7 - Annual"], std["4.Exhibit 8"]
    prem_at, tri_at, loss_at = headings(prem, 6), headings(tri, 5), headings(loss, 5)
    out = {}
    for k in range(1, 11):
        data, calc = rate[f"6.{k}Ratemaking Data"], rate[f"7.{k}Rate Change Calculation"]
        name = data["G11"].value
        if not name:
            continue
        lines = {str(data.cell(r, 2).value).strip(): r for r in range(14, 41)}
        results = {str(calc.cell(r, 1).value).strip(): r for r in range(15, 81)}

        def entered(label, column):
            return number(data.cell(lines[label], column).value)

        def result(label, back=1):
            row = [v for v in (number(calc.cell(results[label], c).value) for c in range(2, 9)) if v is not None]
            return row[-back]

        p, q = column_of(name, prem_at), column_of(name, loss_at)
        shapes, selected = triangles(tri, column_of(name, tri_at))
        out[name] = {
            "rate": {key: [entered(label, c) for c in range(4, 10)] for key, label in YEARLY.items()},
            "loss_trend": entered("Loss Trend Factor1", 10),
            "premium_trend": entered("Premium Trend Factor1", 10),
            "credibility": entered("Experience Credibility", 10),
            "department": {key: result(label) for key, label in DEPARTMENT.items()},
            "change_at_min": result("CHANGE_AT_MIN"),
            "change_at_max": result("CHANGE_AT_MAX"),
            "adjusted_premium": result("Prem_Adjusted", back=2),  # latest year; the last column is the total
            "triangles": shapes,
            "selected_development": selected,
            # quarter, earned exposures, earned premium, earned premium at current rates
            "premium_quarters": [[prem.cell(r, p + j).value for j in (0, 2, 3, 4)] for r in range(FIRST, LAST + 1)],
            "premium_fits": fits(prem, range(39, 46), p, p + 11, 1),
            # quarter, earned exposures, closed claims, reported claims, paid losses, paid losses on closed claims
            "loss_quarters": [[loss.cell(r, q + j).value for j in (0, 2, 3, 4, 5, 6)] for r in range(FIRST, LAST + 1)],
            "loss_fits": fits(loss, range(39, 47), q, q + 18, 4),  # closed, reported, paid severity, total paid severity
        }
    json.dump(out, sys.stdout, separators=(",", ":"))


if __name__ == "__main__":
    main(*sys.argv[1:])
