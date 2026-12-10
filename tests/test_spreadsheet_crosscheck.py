"""Recompute rater and base rate examples with spreadsheet formulas and compare.

``scripts/build_crosscheck_workbook.py`` writes the examples as Excel formulas
(ROUND per step, SUMPRODUCT, MAX/MIN caps), independent of the engine's code.
This test recalculates the workbook in LibreOffice and checks every result
against the engine. Skipped where LibreOffice or openpyxl is missing (CI);
docs/factor_crosscheck.xlsx is the same workbook to open in Excel.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

openpyxl = pytest.importorskip("openpyxl")
SOFFICE = shutil.which("soffice") or shutil.which("libreoffice")
pytestmark = pytest.mark.skipif(SOFFICE is None, reason="LibreOffice not installed")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "golden"))

from ferguson_ratemaking.base_rate import base_rate_from_seed  # noqa: E402
from ferguson_ratemaking.capping import cap_level_change  # noqa: E402
from ferguson_ratemaking.rating_plan import rate_book  # noqa: E402


@pytest.fixture(scope="module")
def wb(tmp_path_factory):
    from build_crosscheck_workbook import build

    d = tmp_path_factory.mktemp("xl")
    src = d / "in.xlsx"
    build(str(src))
    out = d / "out"
    subprocess.run([SOFFICE, "--headless", "--convert-to", "xlsx", "--outdir", str(out), str(src)],
                   check=True, capture_output=True, timeout=180)
    return openpyxl.load_workbook(out / "in.xlsx", data_only=True)


def test_rating_manual_premiums(wb):
    from test_wm_ch2_rating_manuals import HO_QUOTE, HOMEOWNERS, MEDMAL, WORKERS_COMP

    ho = HOMEOWNERS.rate(HO_QUOTE)
    assert [wb["HO_2_13"][f"E{r}"].value for r in range(1, 10)] == pytest.approx(
        [ho.lines[i].premium for i in (0, 1, 2, 3, 4, 5, 6, 7)] + [ho.lines[-1].premium])
    assert wb["HO_2_13"]["E10"].value == ho.premium
    nurse = dict(employment="employed", specialty="psychiatric", part_time=True, territory=3, claims_free=False,
                 schedule_mods=[0.0, 0.25, 0.25], limit="1M/3M", deductible=1_000, cm_year=1, group_size=6)
    mm = MEDMAL.rate(nurse)
    assert [wb["MedMal_2_22"][f"E{r}"].value for r in range(1, 12)] == pytest.approx([l.premium for l in mm.lines])
    assert wb["MedMal_2_22"]["E12"].value == mm.premium
    center = dict(payroll={"8810": 35_000, "8825": 75_000, "8824": 100_000, "8826": 25_000},
                  schedule_mods=[-0.10, 0.0, 0.0, -0.025, -0.05, 0.0], drug_screening=True, eap=False, rtw=False)
    w = WORKERS_COMP.rate(center)
    assert wb["WC_2_27"]["D7"].value == pytest.approx(w.lines[0].premium)
    assert wb["WC_2_27"]["D14"].value == w.premium


def test_extension_of_exposures_and_base_rate(wb):
    from test_wm_ch14_base_rate_capping import BOOK, PROPOSED, plan

    rows = rate_book(plan(215.0, **PROPOSED), BOOK)
    ws = wb["EoE_14_4"]
    assert [ws.cell(r, 6).value for r in range(2, len(rows) + 2)] == pytest.approx(rows, rel=1e-12)
    avg = sum(rows) / sum(b["exposures"] for b in BOOK)
    assert ws["I6"].value == pytest.approx(avg, rel=1e-12)
    assert ws["I8"].value == pytest.approx(base_rate_from_seed(215.0, avg, 250.0, 25.0), rel=1e-12)


def test_capping(wb):
    c = cap_level_change([138_000, 659_000, 203_000], [0.80, 1.00, 1.20], [0.90, 1.00, 1.25], 0.15, 0.20,
                         base_index=1, decimals=4)
    ws = wb["Cap_14_11"]
    assert ws["J2"].value == pytest.approx(c.uncapped.offbalance)
    assert ws["J4"].value == pytest.approx(c.shortfall)
    assert ws["J5"].value == pytest.approx(c.base_adjustment)
    assert ws["J7"].value == pytest.approx(c.final_relativities[0])
