"""The Department's published figures, worked out for a company without its workbook."""
from datetime import date
from pathlib import Path

import openpyxl
import pytest

from ferguson_ratemaking.forms import ca_rate_template
from ferguson_ratemaking.forms.workbook import as_of, calculator
from ferguson_ratemaking.run.department import ASSETS, DAMAGE, LIABILITY, NEEDS, Company, line_of, published
from ferguson_ratemaking.run.filing import Settings

RATE = Path(__file__).parents[1] / "data" / "forms" / "ca_rate_template_2026-09-15.xlsm"
ANSWERS = {  # an invented company, with something in every cell
    "marketing system": [0.2, 0.5, 0.3],
    "bonds": [[(1 + r) * 1e6 + c * 3e5 for c in range(5)] for r in range(8)],
    "bond funds": 2.5e6,
    "other investments": [9e6, 1e6, 2e6, 3e6, 4e6, 5e6],
    "investment expense": 7e5,
    "reserves and surplus": [6e7, 1.2e7, 3e7, 5e7],
    "premium under Proposition 103": [[1.1e8, 1.2e8, 1.3e8], [2e7, 1e7, 5e6]],
    "executive pay": [[4e5 - 5e4 * r, 1e5, 4.1e5 - 5e4 * r, 1e5, 4.2e5 - 5e4 * r, 9e4] for r in range(5)],
    "advertising": [3e5, 1e6, 2e5, 1e6, 1e5, 1e6],
    "political spending": [1e4, 2e4, 3e4],
    "bad faith": [0.0, 5e4, 0.0],
    "discrimination defense": [0.0, 0.0, 1e4],
    "fines": [5e3, 0.0, 0.0],
    "affiliate payments": [0.0, 0.0, 2e4],
}
WHO = {"company": "x", "prepared by": "x", "date completed": date(2026, 9, 20), "filing date": date(2026, 9, 21), "latest calendar year": 2025}
PRIOR = date(2025, 1, 1)


def test_the_bundled_figures_are_the_blank_templates_with_newer_yields():
    blank, ours = ca_rate_template.published(RATE), published()
    assert (ours.lines, ours.tax, ours.dates, ours.underwriting_tax) == (blank.lines, blank.tax, blank.dates, blank.underwriting_tax)
    assert blank.yield_month == "2026-07" and ours.yield_month == "2026-11"
    assert ours.risk_free + 0.06 == pytest.approx(0.10768888888888889)  # the highest return as the Department prints it
    assert ours.yields["tax-exempt bonds, short"] == pytest.approx(0.03225833333333333)


def test_the_company_is_asked_what_the_template_asks():
    asked = {q.id: q for q in ca_rate_template.QUESTIONS}
    for k, (rows, columns, _) in NEEDS.items():
        assert (len(asked[k].cells), len(asked[k].cells[0])) in ((rows, columns), (columns, rows)), k


@pytest.mark.skipif(calculator() is None, reason="needs LibreOffice")
def test_the_figures_are_the_ones_the_departments_workbook_works_out():
    given = {**ANSWERS, **WHO, **published().form_answers()}
    with as_of(date(2026, 9, 21)):
        theirs = ca_rate_template.department_figures(RATE, ("BI", "Comp"), given, PRIOR, {"BI": 0.002, "Comp": 0.0})
    ours = Company(PRIOR, ANSWERS, {"BI": 0.002, "Comp": 0.0}).figures(("BI", "Comp"))
    for c in ours:
        for k in ("efficiency_standard", "yield_", "investment_tax_rate", "underwriting_tax_rate", "loss_reserves_ratio", "uep_reserves_ratio", "surplus_ratio", "leverage_factor",
                  "max_rate_of_return", "min_rate_of_return", "ancillary_income"):
            assert getattr(ours[c], k) == pytest.approx(getattr(theirs[c], k), rel=1e-9), (c, k)
    assert ours["BI"].yield_month == "2026-11" and "revised 2026-04-17" in ours["BI"].source


def test_settings_take_the_company_and_hold_the_figures():
    s = Settings(("BI", "Coll"), date(2025, 12, 31), date(2026, 10, 1), method="california", california=Company(PRIOR, ANSWERS))
    assert s.california == Company(PRIOR, ANSWERS).figures(("BI", "Coll"))
    assert s.california["BI"].leverage_factor == 0.9103 and s.california["Coll"].leverage_factor == 1.5011


def test_what_is_missing_or_unclear_is_asked_for():
    with pytest.raises(ValueError, match="2 more figures from the company: bond funds .*fines"):
        Company(PRIOR, {k: v for k, v in ANSWERS.items() if k not in ("bond funds", "fines")}).figures(("BI",))
    with pytest.raises(ValueError, match="whether MPD is"):
        Company(PRIOR, ANSWERS).figures(("BI", "MPD"))
    assert Company(PRIOR, ANSWERS, lines={"MPD": DAMAGE}).figures(("MPD",))["MPD"].leverage_factor == 1.5011
    with pytest.raises(ValueError, match="add to 1"):
        Company(PRIOR, {**ANSWERS, "marketing system": [0.5, 0.5, 0.5]}).figures(("BI",))
    with pytest.raises(ValueError, match="8 rows of 5"):
        Company(PRIOR, {**ANSWERS, "bonds": [1.0, 2.0]}).figures(("BI",))


@pytest.mark.parametrize("name, line", [("BI", LIABILITY), ("Property Damage", LIABILITY), ("Uninsured Motorist Property Damage", LIABILITY), ("Medical Payments", LIABILITY),
                                        ("CP", DAMAGE), ("Collision", DAMAGE), ("Rental Reimbursement", DAMAGE), ("Emergency Road Service", DAMAGE), ("Auto Physical Damage", DAMAGE),
                                        ("Uninsured Motorist Collision", None), ("Waiver of Collision Deductible", None), ("Miscellaneous", None)])
def test_the_line_of_a_coverage(name, line):
    assert line_of(name) == line


def test_newer_yields_are_read_from_the_departments_file(tmp_path):
    book = openpyxl.Workbook()
    s = book.active
    s.title, s["A1"], s["E6"] = "Latest", "December 2026", 0.05
    for n, (_, row) in enumerate(ASSETS):
        if row is not None:
            s[f"E{row}"] = 0.03 + n / 1000
    book.save(tmp_path / "bondYields.xlsx")
    new = published().with_yields(tmp_path / "bondYields.xlsx")
    assert new.yield_month == "2026-12" and new.risk_free == 0.05 and new.lines == published().lines
    assert new.yields["tax-exempt bonds, short"] == pytest.approx(new.yields["other taxable bonds, short"] * 0.79)
    q = Company(PRIOR, ANSWERS, published=new).figures(("BI",))["BI"]
    assert q.max_rate_of_return == pytest.approx(0.11) and q.yield_month == "2026-12"
    s["E20"] = None
    book.save(tmp_path / "bondYields.xlsx")
    with pytest.raises(ValueError, match="no usable yield for tax-exempt bonds, long"):
        published().with_yields(tmp_path / "bondYields.xlsx")


@pytest.mark.skipif(calculator() is None, reason="needs LibreOffice")
def test_the_template_is_filled_with_the_yields_the_run_used(carrier):
    from ferguson_ratemaking.run.filing import FilingRun

    s = Settings(("BI", "Coll"), date(2025, 12, 31), date(2026, 10, 1), method="california", california=Company(PRIOR, ANSWERS))
    tables = {k: getattr(v, "frame", v) for k, v in carrier["tables"].items()}
    tables = {k: v[v.coverage.isin(s.coverages)] if "coverage" in v else v for k, v in tables.items()}
    tables["claim_transactions"] = tables["claim_transactions"][tables["claim_transactions"].claim_id.isin(tables["claims"].claim_id)]
    run = FilingRun(s, tables)
    with as_of(date(2026, 3, 16)):
        f = ca_rate_template.fill(RATE, run, {**ANSWERS, **WHO, "date completed": date(2026, 3, 15), "filing date": date(2026, 3, 16)})
        got = ca_rate_template.compare(f, run)
    assert len(got) == 18 and [a for a in got if not a.agrees] == [], f.complaints()
