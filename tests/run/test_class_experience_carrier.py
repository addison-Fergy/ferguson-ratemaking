"""The class plan table of a made-up carrier against what the generator knows, and through the whole class plan."""

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("lxml")

RATED = ["safety_record", "annual_mileage", "years_licensed", "persistency"]


@pytest.fixture(scope="module")
def experience(carrier):
    from ferguson_ratemaking.data.class_experience import CALIFORNIA_MINIMUM, Adjustments, build_experience
    from ferguson_ratemaking.synth.standard import policy_transactions

    life, t = carrier["life"], carrier["tables"]
    policies = policy_transactions(life.transactions, life.coverages, [*RATED, "physical_damage_deductible"]).frame
    a = Adjustments(limits=CALIFORNIA_MINIMUM, divide_by={"Coll": ["Coll deductible"], "Comp": ["Comp deductible"]})
    return policies, build_experience(policies, t["claims"].frame, t["claim_transactions"].frame, RATED, "2025-12-31", adjustments=a, plan=carrier["plan"])


def test_exposure_by_category_is_what_the_generator_made(carrier, experience):
    from ferguson_ratemaking.synth.risk import exposure_pieces

    _, e = experience
    assert e.ok and not e.open and len(e.lost) == 0
    x = exposure_pieces(carrier["life"], pd.Timestamp("2025-12-31").date())
    x = x[x.accident_year >= 2023]
    for c in e.coverages:
        want = x[x[f"has_{c}"].astype(bool)].groupby("safety_record").car_years.sum()
        have = e.table[e.table.coverage == c].groupby("safety_record").exposure.sum()
        assert have.to_dict() == pytest.approx(want[want > 0].to_dict())


def test_every_claim_lands_in_the_category_of_its_day(carrier, experience):
    policies, e = experience
    c = carrier["tables"]["claims"].frame
    c = c[(c.loss_date >= "2023-01-01") & (c.loss_date <= "2025-12-31") & (c.report_date <= "2025-12-31") & c.cat_code.isna()]
    of, want = {k: v for k, v in policies.groupby(["policy_id", "risk_id", "coverage"])}, {}
    for r in c.itertuples():  # one claim at a time, straight from the policy file
        p = of[r.policy_id, r.risk_id, r.coverage]
        p = p[(p.effective_date <= r.loss_date) & (p.expiration_date > r.loss_date) & (p.transaction_type != "cancellation")].sort_values(["effective_date", "booked_date"], kind="stable").iloc[-1]
        k = (r.coverage, *(p[x] for x in RATED))
        want[k] = want.get(k, 0) + 1
    have = e.table.set_index(["coverage", *RATED]).claims
    assert have[have > 0].to_dict() == want and sum(want.values()) > 1000


def test_raw_files_become_a_whole_class_plan(carrier, experience, tmp_path):
    pytest.importorskip("docx")
    from ferguson_ratemaking.classplan import analyze, factors_from_plan
    from ferguson_ratemaking.documents.ca_classplan import prepare_class_plan
    from ferguson_ratemaking.forms.ca_class_plan import FACTOR_ROWS

    plan, (_, e) = carrier["plan"], experience
    kinds = dict(zip(RATED, [*list(FACTOR_ROWS)[:3], "persistency"]))
    p = analyze(factors_from_plan(plan, kinds), e.table, {c: 500.0 for c in plan.coverages}, good_driver_share=0.7, combine=[("BI", "PD")])
    blank = Path(__file__).parents[1] / "data" / "forms" / "ca_class_plan_application_2019-02-01.xls"
    f = prepare_class_plan(p, experience=e, current=plan, book=carrier["book"], blank=blank, term_months=6)
    assert f.check().clean and f.check().checked > 700
    assert "experience" not in {m.id for m in f.missing} and "loss adjustments" not in {m.id for m in f.missing}
    assert "capped at $30,000 a claim" in f.memorandum.plain()
    assert any("household" in n and "marital" in n for n in f.notes)  # rating factors nobody put in the analysis
    assert f.development.balance.change == pytest.approx({c: 0.0 for c in plan.coverages}, abs=0.005)
    assert len(f.write(tmp_path)) == 10  # no bands, so no Exhibit 5
