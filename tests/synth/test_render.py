"""Generator step 8: the seven data packages."""
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from ferguson_ratemaking.synth import load_carrier
from ferguson_ratemaking.synth.render import build_truth, render


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    carrier, template = load_carrier("ca_auto_example")
    carrier = replace(carrier.resized(800), years_history=5, rate_changes=3, history_start=date(2021, 1, 1))
    tr = build_truth(carrier, template)
    out = tmp_path_factory.mktemp("packages")
    return tr, out, render(tr, out)


def test_packages_reconcile_with_full_detail(run):
    *_, ch = run
    assert abs(ch["p1_written_vs_p3_written"]) < 1
    assert abs(ch["p4_bordereau_written_vs_p1"]) < 1
    assert abs(ch["p4_loss_run_at_valuation_vs_triangle_diagonal"]) < 1
    assert abs(ch["p2_by_level_earned_premium_same_for_every_variable"]) < 5
    assert abs(ch["p2_by_level_losses_vs_noncat_incurred"]) < 1
    assert abs(ch["p5_reported_vs_triangle_diagonal_noncat"]) < 1
    assert abs(ch["p5_selected_ultimate_vs_true_ultimate_noncat"]) < 0.25


def test_every_package_is_written(run):
    _, out, ch = run
    for folder in ("P1_full_detail", "P2_data_mart", "P3_aggregates", "P4_bordereau_loss_runs", "P5_reserving",
                   "P6_rollforward", "P7_bureau", "manual"):
        assert any(f.startswith(folder + "/") for f in ch["files"]), folder
    for pdf in list(out.rglob("*.pdf")):
        assert pdf.read_bytes()[:4] == b"%PDF"
    tabs = pd.ExcelFile(out / "P2_data_mart" / "data_mart_summaries.xlsx").sheet_names
    for tab in ("Premium_Exposure_Year", "Paid_BI", "Incurred_Coll", "Reported_Counts_PD", "Rate_History",
                "By_Level_Summary"):
        assert tab in tabs
    assert "SYNTHETIC" in (out / "README.txt").read_text()


def test_loss_runs_only_hold_claims_reported_by_their_date(run):
    tr, out, _ = run
    for f in (out / "P4_bordereau_loss_runs").glob("loss_run_*.csv"):
        when = f.stem.removeprefix("loss_run_")
        lr = pd.read_csv(f)
        assert (lr.report_date <= when).all()
        assert ((lr.status == "closed") == lr.close_date.notna()).all()


def test_prior_filing_is_valued_a_year_earlier(run):
    tr, out, _ = run
    prior = pd.read_excel(out / "P6_rollforward" / "prior_filing_exhibits_2024-12-31.xlsx",
                          sheet_name="Exhibit 3 Incurred BI")
    assert prior.accident_year.max() == 2024
    new = pd.read_csv(out / "P6_rollforward" / "new_diagonal_2025.csv")
    assert set(new.evaluation_date) == {"2025-12-31"}


def test_reproducible(run, tmp_path):
    tr, out, _ = run
    render(tr, tmp_path)
    for name in ("P3_aggregates/triangles_annual_long.csv", "P7_bureau/bureau_loss_costs.csv",
                 "P4_bordereau_loss_runs/policy_bordereau.csv"):
        assert (out / name).read_bytes() == (tmp_path / name).read_bytes()


def test_full_detail_claims_hold_only_what_the_carrier_knows(run):
    tr, out, _ = run
    c = pd.read_csv(out / "P1_full_detail" / "claims.csv")
    end = str(tr.dev.valuation)
    assert not {"ultimate_loss", "ultimate_dcc", "ground_up"} & set(c.columns)
    assert (c.report_date <= end).all()
    assert (c.close_date.dropna() <= end).all()
    assert ((c.status == "open") == c.close_date.isna()).all()
