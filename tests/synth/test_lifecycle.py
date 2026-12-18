"""Generator step 4: policy lifecycle."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ferguson_ratemaking.synth import load_carrier
from ferguson_ratemaking.synth.book import draw_book
from ferguson_ratemaking.synth.lifecycle import _version_on, simulate, summarise, tie_out
from ferguson_ratemaking.synth.manual import build_history


@pytest.fixture(scope="module")
def run():
    carrier, template = load_carrier("ca_auto_example")
    carrier = replace(carrier.resized(800), years_history=5, rate_changes=3)
    book = draw_book(carrier, template)
    manuals, _ = build_history(carrier, template, book)
    return carrier, template, book, manuals, simulate(carrier, template, book, manuals)


def test_every_booked_premium_re_rates_to_the_cent(run):
    *_, manuals, life = run
    assert life.checks["tie_out"]["cells_differing"] == 0
    assert tie_out(life, manuals, sample=10_000, seed=3)["cells_differing"] == 0


def test_premium_totals_reconcile(run):
    *_, life = run
    t = life.transactions
    total = sum(t[f"written_{c}"].sum() for c in life.coverages)
    by_year = summarise(life, "Y")
    written = by_year.filter(like="written_premium_").to_numpy().sum()
    earned = by_year.filter(like="earned_premium_").to_numpy().sum()
    assert written == pytest.approx(total, abs=1)
    assert earned == pytest.approx(total, abs=1)          # everything written is earned by the last term's end
    quarters = summarise(life, "Q").filter(like="written_premium_").to_numpy().sum()
    assert quarters == pytest.approx(total, abs=1)


def test_terms_follow_on_and_use_the_manual_in_effect(run):
    *_, manuals, life = run
    terms = life.terms.sort_values(["policy_id", "term_no"])
    nxt = terms.groupby("policy_id").shift(-1)
    follow = nxt.term_start.notna()
    assert (terms.term_end[follow] == nxt.term_start[follow]).all()
    assert (terms.kind[terms.term_no > 0] == "renewal").all()
    assert all(v == _version_on(manuals, d) for v, d in zip(terms.manual_version, terms.term_start))


def test_transaction_signs(run):
    *_, life = run
    t = life.transactions
    prem = t.filter(like="written_").sum(axis=1)
    assert (prem[t.txn_type == "cancellation"] <= 0).all()
    assert (prem[t.txn_type.isin(["new", "renewal", "reinstatement"])] >= 0).all()
    re = t[t.txn_type == "reinstatement"][["policy_id", "term_no"]].drop_duplicates()
    np_cancel = t[(t.txn_type == "cancellation") & (t.cancel_reason == "non-payment")][["policy_id", "term_no"]]
    assert len(re.merge(np_cancel.drop_duplicates())) == len(re)


def test_growth_and_retention(run):
    carrier, _, book, _, life = run
    active = (life.policies.status == "active").sum()
    target = len(book.policies) * (1 + carrier.annual_growth) ** carrier.years_history
    assert active == pytest.approx(target, rel=0.1)
    assert 0.75 < life.checks["renewal_rate"] < 0.97
    kinds = set(life.transactions.txn_type)
    assert {"new", "renewal", "endorsement", "cancellation"} <= kinds


def test_drivers_and_vehicles_age_at_each_anniversary(run):
    *_, life = run
    t = life.transactions
    t = t[t.txn_type.isin(["new", "renewal"]) & (t.term_months == 12)]
    a = t[t.term_no == 0][["vehicle_id", "years_licensed", "vehicle_age"]]
    b = t[t.term_no == 2][["vehicle_id", "years_licensed", "vehicle_age"]]
    m = a.merge(b, on="vehicle_id", suffixes=("_0", "_2"))
    m = m[m.years_licensed_0.str.isdigit() & (m.years_licensed_0.astype(int) < 50)]
    assert len(m) > 20
    grew = m.years_licensed_2.astype(int) - m.years_licensed_0.astype(int)
    assert (grew == 2).mean() > 0.95


def test_same_seed_same_history(run):
    carrier, template, book, manuals, life = run
    again = simulate(carrier, template, book, manuals)
    pd.testing.assert_frame_equal(again.transactions, life.transactions)
