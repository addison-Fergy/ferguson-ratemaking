"""Data that is tidy and wrong: each planted error raises its question, and the clean carrier raises none."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ferguson_ratemaking.data.checks import run_checks, standard_checks
from ferguson_ratemaking.data.plausibility import series_for
from ferguson_ratemaking.data.summary import summarize
from ferguson_ratemaking.run.filing import FilingRun, Settings
from ferguson_ratemaking.run.industry import benchmark, plausibility_checks

C, T, LS, Q = "claims", "claim_transactions", "loss_summary", "quarterly_losses"
END = date(2025, 12, 31)
CHECKS = standard_checks(END, **plausibility_checks("personal auto"))
CATS, NET, UNPAID, NAMES = ("catastrophes are marked", "losses are before reinsurance", "claims closed without payment are here", "coverages under their own names")


@pytest.fixture(scope="module")
def frames(carrier):
    t = {k: getattr(v, "frame", v) for k, v in carrier["tables"].items()}
    end = pd.Timestamp(END)
    c = t[C][t[C].report_date <= end]
    c = c.assign(close_date=c.close_date.where(c.close_date <= end))
    return t | {C: c, T: t[T][(t[T].transaction_date <= end) & t[T].claim_id.isin(c.claim_id)]}


@pytest.fixture(scope="module")
def totals(frames):
    return summarize(frames, END, cap=100_000.0)


def asked(tables, **changed):
    return {e.check: e.message for e in run_checks({**tables, **changed}, CHECKS).exceptions if e.check in (CATS, NET, UNPAID, NAMES)}


def test_the_clean_carrier_is_asked_nothing(frames, totals):
    assert asked(frames) == {} and asked(totals) == {}


def test_catastrophe_codes_left_out(frames, totals):
    message = asked(frames, claims=frames[C].assign(cat_code=None))[CATS]
    assert "is marked as a catastrophe" in message and "January 2025 Los Angeles fires" in message
    assert "no catastrophe row" in asked(totals, loss_summary=totals[LS].assign(cat=False))[CATS]
    # a triangle is often sent without them on purpose, so there it is a note
    assert {e.severity for e in run_checks({**totals, LS: totals[LS].assign(cat=False)}, CHECKS).of(CATS)} == {"note"}


def test_claims_closed_without_payment_left_out(frames, totals):
    paid = frames[T].groupby("claim_id").paid_loss.sum()
    keep = frames[C][~(frames[C].close_date.notna() & (frames[C].claim_id.map(paid).fillna(0) == 0))]
    assert "were they left out" in asked(frames, claims=keep)[UNPAID]
    assert UNPAID in asked(totals, loss_summary=totals[LS].assign(closed=totals[LS].closed_with_pay))
    # one coverage only
    some = frames[C][frames[C].claim_id.isin(keep.claim_id) | (frames[C].coverage != "Coll")]
    assert "for Coll were closed without payment" in asked(frames, claims=some)[UNPAID]


def test_coverages_swapped(frames, totals):
    swap = lambda x: x.assign(coverage=x.coverage.replace({"Coll": "Comp", "Comp": "Coll"}))
    assert "under each other's names" in asked(frames, claims=swap(frames[C]))[NAMES]
    assert NAMES in asked(totals, loss_summary=swap(totals[LS]))


def series(share, start="2024-01-01", claims=600):
    """Quarterly totals that follow the industry with chance variation, and turn net at ``start``."""
    rng, out = np.random.default_rng(3), []
    for name, rows in benchmark().items():
        for q, size in rows[-28:]:
            loss = claims * size * np.exp(rng.normal(0, 1.2 / np.sqrt(claims)))
            out.append({"coverage": name, "period_start": pd.Timestamp(q), "claims": claims, "loss": loss * (share if q >= start else 1.0)})
    return pd.DataFrame(out)


def test_losses_that_turn_net_of_reinsurance():
    start = benchmark()["PD"][-10][0]
    checks = [c for c in CHECKS if c.name == NET]
    assert run_checks({Q: series(1.0, start)}, checks).exceptions == ()
    (e,) = run_checks({Q: series(0.75, start)}, checks).exceptions
    assert e.severity == "warning" and "net of reinsurance" in e.message and start in e.message
    # one coverage alone is a trend, not a quota share
    one = series(1.0, start)
    one.loc[(one.coverage == "PD") & (one.period_start >= start), "loss"] *= 0.75
    assert run_checks({Q: one}, checks).exceptions == ()


def test_a_loss_total_finds_the_quota_share_a_small_book_cannot_show(carrier, frames):
    s = Settings(("BI", "PD", "MP", "UM", "Comp", "Coll"), END, date(2026, 7, 1), years=3, loss_cap=100_000.0)
    late = frames[C].claim_id[frames[C].loss_date >= "2024-01-01"]
    net = frames[T].copy()
    money = ["paid_loss", "paid_alae", "case_loss", "case_alae"]
    net.loc[net.claim_id.isin(late), money] *= 0.75
    tables = {**carrier["tables"], C: frames[C], T: net}
    without = FilingRun(s, tables)
    assert "loss total check" in without.not_approved  # someone has to answer for it
    d = summarize(frames, END)[LS]
    d = d[d.evaluation_date == d.evaluation_date.max()]
    report = d.assign(incurred_loss=d.paid_loss + d.case_loss, incurred_alae=d.paid_alae + d.case_alae)[["origin_start", "evaluation_date", "coverage", "cat", "paid_loss", "paid_alae", "incurred_loss", "incurred_alae"]]
    given = {"loss_report@annual statement": report}
    clean = FilingRun(s, {**carrier["tables"], C: frames[C], T: frames[T], **given})
    assert "loss total check" not in {r.item for r in clean.review()} and not [e for e in clean["report comparison"] if e.severity == "error"]
    found = FilingRun(s, {**tables, **given})["report comparison"]
    assert [e for e in found if e.severity == "error" and "incurred losses" in e.message]


@pytest.mark.parametrize("name, series", [("Comp", "Comp"), ("CP", "Comp"), ("Collision", "Coll"), ("Property Damage", "PD"), ("BI", "BI"),
                                          ("Uninsured Motorist Property Damage", None), ("UMPD", None), ("Waiver of Collision Deductible", None), ("Rental", None)])
def test_which_industry_series_a_name_points_to(name, series):
    assert series_for(name) == series
