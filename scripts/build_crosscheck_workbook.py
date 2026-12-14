"""Build an Excel workbook that recomputes rater and base rate examples with
spreadsheet formulas, independent of the Python engine.

    pip install openpyxl
    python scripts/build_crosscheck_workbook.py docs/factor_crosscheck.xlsx

Sheets (every number below the inputs is an Excel formula):
  HO_2_13     W&M Table 2.13 homeowners premium, ROUND to the penny each step
  MedMal_2_22 W&M Table 2.22 nurse premium with the 25% schedule cap and minimum
  WC_2_27     W&M Tables 2.27-2.29 workers comp premium
  EoE_14_4    W&M Table 14.4 extension of exposures and Table 14.5 base rate
  Cap_14_11   W&M Tables 14.10-14.11 capping a non-base level at +20%

tests/test_spreadsheet_crosscheck.py recalculates the workbook in LibreOffice
and compares every result cell with the engine.
"""
import sys

from openpyxl import Workbook

sys.path[:0] = ["tests", "tests/golden", "src"]
from test_wm_ch14_base_rate_capping import TABLE_14_4  # noqa: E402


def ho(ws):
    rows = [("Base rate", 500), ("AOI relativity ($215K)", 1.04), ("Territory 4", 1.10),
            ("PC 7 frame", 1.15), ("Tier C", 1.00), ("$1,000 deductible", 0.85),
            ("New home discount", 0.20), ("Claims-free discount", 0.10), ("Multi-policy discount", 0.0),
            ("Jewelry $5K", 35), ("Liability 300K/1K", 25), ("Policy fee", 50)]
    for i, (k, v) in enumerate(rows, 1):
        ws.cell(i, 1, k), ws.cell(i, 2, v)
    ws["D1"], ws["E1"] = "Running premium", "=B1"
    for r, src in zip(range(2, 7), range(2, 7)):
        ws.cell(r, 4, f"x {ws.cell(src, 1).value}")
        ws.cell(r, 5, f"=ROUND(E{r - 1}*B{src},2)")
    ws["D7"], ws["E7"] = "x (1 - new home - claims-free)", "=ROUND(E6*(1-B7-B8),2)"
    ws["D8"], ws["E8"] = "x (1 - multi-policy)", "=ROUND(E7*(1-B9),2)"
    ws["D9"], ws["E9"] = "+ additive charges and fee", "=ROUND(E8+B10+B11+B12,2)"
    ws["D10"], ws["E10"] = "Total premium", "=ROUND(E9,0)"


def medmal(ws):
    rows = [("Employed base rate", 2500), ("Psychiatric", 0.80), ("Part-time", 0.50), ("Territory 3", 1.25),
            ("Claims-free discount", 0.0), ("Schedule mod 1", 0.0), ("Schedule mod 2", 0.25),
            ("Schedule mod 3", 0.25), ("Schedule cap", 0.25), ("Limit 1M/3M", 1.00), ("Deductible credit", 0.05),
            ("Claims-made year 1", 0.20), ("Group credit", 0.05), ("Minimum premium", 100)]
    for i, (k, v) in enumerate(rows, 1):
        ws.cell(i, 1, k), ws.cell(i, 2, v)
    f = ["=B1", "=ROUND(E1*B2,2)", "=ROUND(E2*B3,2)", "=ROUND(E3*B4,2)", "=ROUND(E4*(1-B5),2)",
         "=ROUND(E5*(1+MAX(-B9,MIN(B9,B6+B7+B8))),2)", "=ROUND(E6*B10,2)", "=ROUND(E7*(1-B11),2)",
         "=ROUND(E8*B12,2)", "=ROUND(E9*(1-B13),2)", "=ROUND(MAX(E10,B14),2)", "=ROUND(E11,0)"]
    for r, x in enumerate(f, 1):
        ws.cell(r, 5, x)
    ws["D12"] = "Total premium"


def wc(ws):
    classes = [("8810", 35000, 0.49), ("8825", 75000, 2.77), ("8824", 100000, 3.99), ("8826", 25000, 3.79)]
    ws.append(["Class", "Payroll", "Rate per $100", "Manual premium"])
    for i, (c, p, r) in enumerate(classes, 2):
        ws.append([c, p, r, f"=ROUND(B{i}/100*C{i},2)"])
    ws["A7"], ws["D7"] = "Manual premium", "=SUM(D2:D5)"
    mods = [-0.10, 0, 0, -0.025, -0.05, 0]
    for j, m in enumerate(mods):
        ws.cell(9, 1 + j, m)
    ws["A10"], ws["D10"] = "Schedule factor", "=1+MAX(-0.25,MIN(0.25,SUM(A9:F9)))"
    ws["A11"], ws["D11"] = "After schedule", "=ROUND(D7*D10,2)"
    ws["A12"], ws["D12"] = "After drug screening 5%", "=ROUND(D11*(1-0.05),2)"
    ws["A13"], ws["D13"] = "Plus expense constant", "=ROUND(D12+150,2)"
    ws["A14"], ws["D14"] = "Total premium", "=ROUND(MAX(D13,1500),0)"


def eoe(ws):
    ws.append(["Exposures", "R1", "R2", "D1", "D2", "Premium at seed $215"])
    r1 = {1: 0.90, 2: 1.00, 3: 1.25}
    r2 = {"A": 1.00, "B": 0.95, "C": 1.30}
    for i, (x, a, b, c, d) in enumerate(TABLE_14_4, 2):
        ws.append([x, r1[a], r2[b], 0.05 if c == "Y" else 0, 0.05 if d == "Y" else 0,
                   f"=A{i}*($I$1*B{i}*C{i}*(1-D{i}-E{i})+$I$2)"])
    n = len(TABLE_14_4) + 1
    ws["H1"], ws["I1"] = "Seed base", 215
    ws["H2"], ws["I2"] = "Fee", 25
    ws["H4"], ws["I4"] = "Total exposures", f"=SUM(A2:A{n})"
    ws["H5"], ws["I5"] = "Total premium", f"=SUM(F2:F{n})"
    ws["H6"], ws["I6"] = "Average premium at seed", "=I5/I4"
    ws["H7"], ws["I7"] = "Target average premium", 250
    ws["H8"], ws["I8"] = "Proposed base rate", "=I1*(I7-I2)/(I6-I2)"


def cap(ws):
    ws.append(["Level", "Premium", "Current", "Selected", "Rel change", "Total change", "Proposed premium"])
    for i, (p, c, s) in enumerate([(138000, 0.80, 0.90), (659000, 1.00, 1.00), (203000, 1.20, 1.25)], 2):
        ws.append([i - 1, p, c, s, f"=ROUND(D{i}/C{i}-1,4)", f"=ROUND((1+E{i})*$J$2*(1+$J$1)-1,4)",
                   f"=B{i}*(1+F{i})"])
    ws["I1"], ws["J1"] = "Overall change", 0.15
    ws["I2"], ws["J2"] = "Off-balance", "=ROUND(1/(1+ROUND(SUMPRODUCT(B2:B4,E2:E4)/SUM(B2:B4),4)),4)"
    ws["I3"], ws["J3"] = "Cap", 0.20
    ws["I4"], ws["J4"] = "Shortfall (level 1)", "=MAX(B2*(1+F2)-B2*(1+J3),0)"
    ws["I5"], ws["J5"] = "Base adjustment", "=1+J4/(G3+G4)"
    ws["I6"], ws["J6"] = "Level 1 relativity at cap", "=(1+J3)/(J2*(1+J1))*C2"
    ws["I7"], ws["J7"] = "Level 1 final relativity", "=J6/J5"


def build(path):
    wb = Workbook()
    for name, fn in (("HO_2_13", ho), ("MedMal_2_22", medmal), ("WC_2_27", wc), ("EoE_14_4", eoe),
                     ("Cap_14_11", cap)):
        ws = wb.create_sheet(name)
        fn(ws)
    del wb["Sheet"]
    wb.save(path)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "docs/factor_crosscheck.xlsx")
