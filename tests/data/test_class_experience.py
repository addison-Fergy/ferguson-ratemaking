"""The class plan table from raw records, against totals worked out by hand and against a made-up carrier's truth."""

from datetime import date

import pandas as pd
import pytest

from ferguson_ratemaking.data.class_experience import CALIFORNIA_MINIMUM, Adjustments, Bands, Limit, bands_from_plan, build_experience
from ferguson_ratemaking.plan.model import Calculation, Plan, start, times
from ferguson_ratemaking.plan.tables import Band, Key, Table

D = pd.Timestamp
NONE = {("BI", y): 1.0 for y in range(2023, 2026)} | {("Coll", y): 1.0 for y in range(2023, 2026)}
FLAT = Adjustments(development=NONE)


def policy(*rows):
    """(policy, vehicle, coverage, type, effective, expiration, exposure, miles, record)"""
    cols = ["policy_id", "risk_id", "coverage", "transaction_type", "effective_date", "expiration_date", "written_exposure", "miles", "record"]
    t = pd.DataFrame(rows, columns=cols)
    t["effective_date"], t["expiration_date"] = pd.to_datetime(t.effective_date), pd.to_datetime(t.expiration_date)
    return t.assign(booked_date=t.effective_date, written_premium=0.0)


def losses(*rows):
    """(claim, policy, vehicle, coverage, date of loss, paid, case, defense, accident)"""
    c = pd.DataFrame(rows, columns=["claim_id", "policy_id", "risk_id", "coverage", "loss_date", "paid", "case", "defense", "occurrence_id"])
    c["loss_date"] = pd.to_datetime(c.loss_date)
    c["report_date"], c["close_date"], c["cat_code"] = c.loss_date, pd.NaT, None
    moves = pd.DataFrame({"claim_id": c.claim_id, "transaction_date": c.loss_date, "paid_loss": c.paid, "paid_alae": c.defense, "case_loss": c.case, "case_alae": 0.0}).astype({k: float for k in ("paid_loss", "paid_alae", "case_loss", "case_alae")})
    return c.drop(columns=["paid", "case", "defense"]), moves


YEAR = ("P1", "V1", "BI", "new", "2025-01-01", "2026-01-01", 1.0, 5000, "clean")


def build(rows, claims, adjustments=FLAT, columns=("record",), **kw):
    return build_experience(policy(*rows), *losses(*claims), columns, "2025-12-31", years=1, adjustments=adjustments, **kw)


def cells(e, column="record"):
    return {(r.coverage, getattr(r, column)): (round(r.exposure, 6), r.claims, round(r.loss, 6)) for r in e.table.itertuples()}


JULY = 181 / 365  # share of 2025 before July 1


@pytest.mark.parametrize("style", ["difference", "off and on"])
def test_a_change_in_the_term_splits_exposure_and_claims(style):
    if style == "difference":
        change = [("P1", "V1", "BI", "endorsement", "2025-07-01", "2026-01-01", 0.0, 5000, "one")]
    else:
        change = [("P1", "V1", "BI", "endorsement", "2025-07-01", "2026-01-01", -(1 - JULY), 5000, "clean"), ("P1", "V1", "BI", "endorsement", "2025-07-01", "2026-01-01", 1 - JULY, 5000, "one")]
    e = build([YEAR, *change], [("C1", "P1", "V1", "BI", "2025-06-30", 100, 0, 10, "A"), ("C2", "P1", "V1", "BI", "2025-07-01", 0, 200, 0, "B")])
    assert cells(e) == {("BI", "clean"): (pytest.approx(JULY, abs=1e-6), 1, 110), ("BI", "one"): (pytest.approx(1 - JULY, abs=1e-6), 1, 200)}
    assert e.ok and not e.findings


def test_a_cancelled_policy_earns_only_until_it_ends_and_a_later_claim_has_no_cover():
    off = ("P1", "V1", "BI", "cancellation", "2025-07-01", "2026-01-01", -(1 - JULY), 5000, "clean")
    e = build([YEAR, off], [("C1", "P1", "V1", "BI", "2025-08-01", 100, 0, 0, "A")])
    assert cells(e) == {("BI", "clean"): (pytest.approx(JULY, abs=1e-6), 0, 0)}
    assert list(e.lost.claim_id) == ["C1"]
    assert not e.ok and [f.check for f in e.findings] == ["claim without cover"]


def test_a_claim_without_its_vehicle_is_matched_only_when_there_is_one_choice():
    one, two = ("C1", "P1", None, "BI", "2025-03-01", 100, 0, 0, "A"), ("P1", "V2", *YEAR[2:8], "one")
    assert cells(build([YEAR], [one]))["BI", "clean"] == (1.0, 1, 100)
    assert list(build([YEAR, two], [one]).lost.claim_id) == ["C1"]


def test_every_adjustment_in_its_order():
    """Worked by hand: growth in size, the cap on the claim and on the accident, defense outside the cap, growth in frequency, development."""
    other = ("P1", "V2", *YEAR[2:8], "one")
    claims = [("C1", "P1", "V1", "BI", "2025-01-01", 40_000, 0, 1_000, "A"), ("C2", "P1", "V2", "BI", "2025-01-01", 0, 90_000, 0, "A"), ("C3", "P1", "V2", "BI", "2025-01-01", 0, 10_000, 0, "A")]
    a = Adjustments(limits=CALIFORNIA_MINIMUM, trend={"BI": (0.02, 0.10)}, trend_to="2026-01-01", development={("BI", 2025): 1.5})
    e = build([YEAR, other], claims, a)
    t = 365 / 365.25
    size, often = 1.10**t, 1.02**t
    whole = 30_000 + 30_000 + 10_000 * size
    share = 60_000 / whole
    assert cells(e)["BI", "clean"][2] == pytest.approx((30_000 * share + 1_000 * size) * often * 1.5, rel=1e-6)
    assert cells(e)["BI", "one"][2] == pytest.approx((30_000 + 10_000 * size) * share * often * 1.5, rel=1e-6)
    s = e.steps.loc["BI"]
    assert (s.claims, s.reported) == (3, 141_000)
    assert s.trended == pytest.approx(141_000 * size * often)
    assert s.adjusted == pytest.approx(e.table.loss.sum())


def test_factors_that_are_not_rating_factors_come_out_of_the_losses():
    plan = Plan("p", (Table.of("Coll base", "coverage", {"Coll": 500.0}), Table.of("Coll deductible", "miles", {5000: 0.8, 6000: 1.0})), (Calculation("premium", (start("Coll base"), times("Coll deductible"))),), "premium", coverages=("Coll",))
    rows = [("P1", "V1", "Coll", *YEAR[3:])]
    claim = [("C1", "P1", "V1", "Coll", "2025-03-01", 100, 0, 0, "A")]
    e = build(rows, claim, Adjustments(development=NONE, divide_by={"Coll": ["Coll deductible"]}), plan=plan)
    assert e.table.loss.sum() == pytest.approx(125)
    assert not e.open and "divided by the current factors for deductible" in e.answers()["loss adjustments"]
    left = build(rows, claim)
    assert left.open == {"common": ("Coll",)} and "loss adjustments" not in left.answers()
    with pytest.raises(ValueError, match="no factor for 5001"):
        build([(*rows[0][:7], 5001, "clean")], claim, Adjustments(development=NONE, divide_by={"Coll": ["Coll deductible"]}), plan=plan)


def test_numbers_become_the_plans_ranges_and_what_falls_outside_is_found():
    miles = Table.of("BI annual mileage", Key("miles", "range"), {(Band(0, 4999),): 0.9, (Band(5000, 9999),): 1.0})
    plan = Plan("p", (Table.of("BI base", "coverage", {"BI": 1.0}), miles), (Calculation("premium", (start("BI base"),)),), "premium", coverages=("BI",))
    bands = bands_from_plan(plan, ["annual mileage"])
    assert bands == {"miles": Bands((Band(0, 4999), Band(5000, 9999)))}
    assert cells(build([YEAR], [], bands=bands, columns=("miles",)), "miles") == {("BI", "5000-9999"): (1.0, 0, 0)}
    e = build([YEAR, ("P2", "V1", *YEAR[2:7], 20_000, "clean")], [], bands=bands, columns=("miles",))
    assert [f.check for f in e.findings if f.severity == "error"] == ["blank category"]


def test_without_accident_numbers_only_the_claims_own_limit_applies():
    c, m = losses(("C1", "P1", "V1", "BI", "2025-03-01", 50_000, 0, 0, "A"), ("C2", "P1", "V1", "BI", "2025-03-01", 50_000, 0, 0, "A"), ("C3", "P1", "V1", "BI", "2025-03-01", 50_000, 0, 0, "A"))
    a = Adjustments(limits=CALIFORNIA_MINIMUM, development=NONE, trend_to="2025-07-01")
    e = build_experience(policy(YEAR), c.drop(columns="occurrence_id"), m, ("record",), "2025-12-31", years=1, adjustments=a)
    assert e.table.loss.sum() == 90_000
    assert e.adjustments.limits["BI"] == Limit(30_000)  # and Exhibit 1 does not claim more
    assert "an accident" not in e.answers()["loss adjustments"]
    assert build_experience(policy(YEAR), c, m, ("record",), "2025-12-31", years=1, adjustments=a).table.loss.sum() == pytest.approx(60_000)


def test_wrong_requests_say_why():
    with pytest.raises(ValueError, match="no column shoe size"):
        build([YEAR], [], columns=("shoe size",))
    with pytest.raises(ValueError, match="month ends"):
        build([YEAR], [], end=date(2025, 6, 15))
    with pytest.raises(ValueError, match="needs the current rating plan"):
        build([YEAR], [], Adjustments(divide_by={"BI": ["x"]}))
    with pytest.raises(ValueError, match="no development factor for BI, 2025"):
        build([YEAR], [("C1", "P1", "V1", "BI", "2025-03-01", 100, 0, 0, "A")], Adjustments(development={("BI", 2024): 1.0}))
