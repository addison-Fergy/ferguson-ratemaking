"""Generator step 6: claim development and triangles."""
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ferguson_ratemaking.synth import load_carrier
from ferguson_ratemaking.synth.develop import develop, link_ratios
from ferguson_ratemaking.synth.risk import generate


@pytest.fixture(scope="module")
def run():
    carrier, template = load_carrier("ca_auto_example")
    carrier = replace(carrier.resized(1500), years_history=5, rate_changes=3, history_start=date(2021, 1, 1))
    _, cl = generate(carrier, template)
    return carrier, template, cl, develop(carrier, template, cl)


def test_every_claim_pays_its_ultimate_exactly(run):
    *_, d = run
    paid = d.events.groupby("claim_id")[["paid_loss", "paid_dcc"]].sum()
    reg = d.register.set_index("claim_id").loc[paid.index]
    assert np.allclose(paid.paid_loss, reg.ultimate_loss, atol=0.01)
    assert np.allclose(paid.paid_dcc, reg.ultimate_dcc, atol=0.01)
    assert d.checks["paid_equals_ultimate_at_runoff"]


def test_paying_claims_come_from_step_5(run):
    *_, cl, d = run
    reg = d.register[d.register.with_payment]
    assert len(reg) == len(cl.claims)
    assert reg.ultimate_loss.sum() == pytest.approx(cl.claims.ultimate_loss.sum(), abs=0.5)


def test_events_are_in_order_and_close_at_zero(run):
    *_, d = run
    ev = d.events.merge(d.register[["claim_id", "accident_date", "report_date", "close_date"]], on="claim_id")
    assert (ev.event_date >= ev.report_date).all() and (ev.event_date <= ev.close_date).all()
    assert (d.register.report_date >= d.register.accident_date).all()
    last = d.events.groupby("claim_id").tail(1)
    assert (last.event == "close").all() and (last.case_loss == 0).all() and (last.case_dcc == 0).all()
    first = d.events.groupby("claim_id").head(1)
    assert (first.event == "report").all()
    assert (d.events.case_loss >= 0).all()


def test_closed_without_payment(run):
    *_, d = run
    z = d.register[~d.register.with_payment]
    assert len(z) > 0 and (z.ultimate_loss == 0).all()
    assert d.events[d.events.claim_id.isin(z.claim_id)].paid_loss.sum() == 0


def test_triangle_diagonal_matches_events(run):
    *_, d = run
    v = d.valuation
    diag = d.triangles[d.triangles.evaluation_date == v]
    ev = d.events[d.events.event_date <= v]
    assert diag.paid_loss.sum() == pytest.approx(ev.paid_loss.sum(), abs=1)
    case = ev.groupby("claim_id").tail(1).case_loss.sum()
    assert diag.case_loss.sum() == pytest.approx(case, abs=1)
    assert np.allclose(d.triangles.incurred_loss, d.triangles.paid_loss + d.triangles.case_loss, atol=0.02)
    reported = (d.register.report_date <= v).sum()
    assert diag.reported.sum() == reported
    assert (d.triangles.reported >= d.triangles.closed_with_payment + d.triangles.closed_without_payment).all()
    # cumulative: paid never falls as an accident year ages
    paid = d.triangles.groupby(["coverage", "cat", "accident_year", "age_months"]).paid_loss.sum().unstack()
    assert (paid.diff(axis=1).fillna(0) >= -0.01).all().all()


def test_link_ratios_look_like_auto(run):
    *_, d = run
    tri = d.triangles.assign(paid=d.triangles.paid_loss + d.triangles.paid_dcc)
    liab = link_ratios(tri, "paid", ["BI", "PD", "MP", "UM"])
    assert 1.3 < liab["12-24"] < 3.0
    assert 1.0 < liab["24-36"] < 1.5
    phys = link_ratios(tri, "paid", ["Comp", "Coll"])
    assert 1.0 <= phys["12-24"] < 1.25


def test_reproducible(run):
    carrier, t, cl, d = run
    again = develop(carrier, t, cl)
    pd.testing.assert_frame_equal(d.events, again.events)
    pd.testing.assert_frame_equal(d.triangles, again.triangles)
