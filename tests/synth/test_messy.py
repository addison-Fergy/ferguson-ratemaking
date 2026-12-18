"""Generator step 9: messy copies and planted defects."""
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from ferguson_ratemaking.synth import load_carrier
from ferguson_ratemaking.synth.manual import write as write_manuals
from ferguson_ratemaking.synth.messy import EXPECTED_ACTION, make_messy
from ferguson_ratemaking.synth.render import build_truth, render

SETTINGS = {"purged_closed_claims": {"purge_year": 2024, "closed_before": "2022-07-01"},
            "duplicate_claims": {"share": 0.01}}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    carrier, template = load_carrier("ca_auto_example")
    carrier = replace(carrier.resized(800), years_history=5, rate_changes=3, history_start=date(2021, 1, 1))
    tr = build_truth(carrier, template)
    truth = tmp_path_factory.mktemp("truth")
    (truth / "carrier.json").write_text(carrier.to_json())
    write_manuals(truth, tr.manuals, tr.changes)
    clean = tmp_path_factory.mktemp("clean")
    render(tr, clean)
    snapshot = {p: p.read_bytes() for p in clean.rglob("*") if p.is_file()}
    messy = tmp_path_factory.mktemp("messy")
    return tr, truth, clean, messy, snapshot, make_messy(clean, truth, messy, settings=SETTINGS)


def test_clean_copy_is_untouched(run):
    _, _, clean, _, snapshot, _ = run
    assert {p: p.read_bytes() for p in clean.rglob("*") if p.is_file()} == snapshot


def test_every_defect_type_is_planted_and_logged(run):
    *_, res = run
    planted = res.defects[res.defects.rows_affected > 0]
    assert set(EXPECTED_ACTION) - {"missing_cat_codes", "stale_manual_page"} <= set(planted.defect_type)
    assert set(res.defect_rows.defect_id) <= set(res.defects.defect_id)
    assert (res.defects.groupby("defect_id").rows_affected.sum()
            == res.defect_rows.groupby("defect_id").size().reindex(res.defects.defect_id).fillna(0)).all()


def test_duplicates_raise_the_claim_count_by_the_logged_rows(run):
    _, _, clean, messy, _, res = run
    c = pd.read_csv(clean / "P1_full_detail" / "claims.csv")
    m = pd.read_csv(messy / "P1_full_detail" / "claims.csv")
    d = res.defects[(res.defects.defect_type == "duplicate_claims") & (res.defects.package == "P1")].iloc[0]
    assert len(m) == len(c) + d.rows_affected
    assert m.CLM_NBR.str.startswith("C9").sum() == round(d.rows_affected * 0.5)


def test_cancellation_flip_moves_written_premium_by_the_logged_amount(run):
    _, _, clean, messy, _, res = run
    c = pd.read_csv(clean / "P1_full_detail" / "policy_transactions.csv.gz", low_memory=False)
    m = pd.read_csv(messy / "P1_full_detail" / "policy_transactions.csv.gz", low_memory=False)
    wc = [x for x in c.columns if x.startswith("written_")]
    mc = [x for x in m.columns if x.startswith("WRTN_PREM_")]
    d = res.defects[res.defects.defect_type == "cancellation_sign"].iloc[0]
    assert abs((m[mc].to_numpy().sum() - c[wc].to_numpy().sum()) - d.difference) < 1
    assert d.difference > 0


def test_territory_codes_change_at_the_switch_date(run):
    _, _, clean, messy, _, res = run
    m = pd.read_csv(messy / "P1_full_detail" / "policy_transactions.csv.gz", dtype={"TERR_CD": str},
                    low_memory=False)
    new = m.TERR_CD.str.startswith("T")
    assert (m.ACCT_DT[new].astype(int) >= 20220701).all()
    assert (m.ACCT_DT[~new].astype(int) < 20220701).all()
    codes = res.codes[res.codes.field == "frequency_band"]
    assert codes.value_in_file.is_unique and len(codes) == 18


def test_purge_drops_old_closed_claims_only_after_the_purge(run):
    _, _, _, messy, _, res = run
    pur = res.defects[res.defects.defect_type == "purged_closed_claims"]
    assert set(pur.file) == {"loss_run_2024-12-31.csv", "loss_run_2025-12-31.csv"}
    lr = pd.read_csv(messy / "P4_bordereau_loss_runs" / "loss_run_2025-12-31.csv")
    closed = pd.to_datetime(lr["Date Closed"], format="%m/%d/%Y")
    assert not ((lr.Status == "C") & (closed < "2022-07-01")).any()


def test_net_premium_under_a_direct_heading(run):
    _, _, clean, messy, _, _ = run
    c = pd.read_csv(clean / "P3_aggregates" / "premium_exposure_by_year.csv")
    m = pd.read_excel(messy / "P3_aggregates" / "Actuarial_Data_Request.xlsx", sheet_name="Premium", skiprows=2)
    late = m["Calendar Year"] >= 2023
    ratio = m.loc[late, "Direct Earned Premium"].sum() / c[pd.to_datetime(c.period_start).dt.year >= 2023] \
        .earned_premium.sum()
    assert ratio == pytest.approx(0.75, abs=0.001)


def test_labels_and_codes_are_mapped(run):
    *_, res = run
    cm = res.columns
    assert {"P1", "P2", "P3", "P4", "P5", "P6", "P7"} <= set(cm.package)
    p1 = cm[(cm.package == "P1") & (cm.file == "claim_transactions.csv.gz")]
    assert dict(zip(p1.canonical_field, p1.label_in_file))["paid_loss"] == "PD_LOSS_AMT"
    assert "OTC" in set(res.codes.value_in_file)


def test_reproducible(run, tmp_path):
    tr, truth, clean, messy, _, res = run
    again = make_messy(clean, truth, tmp_path, settings=SETTINGS)
    pd.testing.assert_frame_equal(res.defects, again.defects)
    for name in ("P1_full_detail/claims.csv", "P4_bordereau_loss_runs/policy_bordereau.csv"):
        assert (messy / name).read_bytes() == (tmp_path / name).read_bytes()
