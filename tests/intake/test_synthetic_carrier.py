"""From the synthetic carrier's raw transactions to its own summaries, to the cent; and planted defects found."""
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ferguson_ratemaking.data.aggregate import Cap, in_force, loss_summary, premium_by_period, trend_data, triangle
from ferguson_ratemaking.data.checks import run_checks
from ferguson_ratemaking.synth import load_carrier
from ferguson_ratemaking.synth.develop import develop
from ferguson_ratemaking.synth.lifecycle import summarise
from ferguson_ratemaking.synth.risk import generate
from ferguson_ratemaking.synth.standard import claim_transactions, claims, policy_transactions

END = "2025-12-31"


@pytest.fixture(scope="module")
def run():
    carrier, template = load_carrier("ca_auto_example")
    carrier = replace(carrier.resized(1200), years_history=5, rate_changes=3, history_start=date(2021, 1, 1))
    life, cl = generate(carrier, template)
    dev = develop(carrier, template, cl)
    std = {"policy_transactions": policy_transactions(life.transactions, life.coverages),
           "claims": claims(dev.register), "claim_transactions": claim_transactions(dev.events)}
    return life, dev, std


def frames(std):
    return [std[k].frame for k in ("policy_transactions", "claims", "claim_transactions")]


def test_premium_and_exposure_match_the_generators_summary(run):
    life, _, std = run
    mine = premium_by_period(std["policy_transactions"].frame, "2026-12-31")
    theirs = summarise(life)
    for name in ("written_premium", "earned_premium", "written_exposure", "earned_exposure"):
        wide = mine.pivot(index="period_start", columns="coverage", values=name).fillna(0)
        for cov in life.coverages:
            want = theirs.set_index(pd.to_datetime(theirs.period_start))[f"{name}_{cov}"].reindex(wide.index)
            np.testing.assert_allclose(wide[cov], want, atol=0.0051, err_msg=f"{name} {cov}")


def test_quarters_add_to_years_and_policy_years_to_the_whole(run):
    p = frames(run[2])[0]
    year, quarter = (premium_by_period(p, END, period=x)[["written_premium", "earned_premium", "earned_exposure"]].sum() for x in "YQ")
    pd.testing.assert_series_equal(year, quarter)
    policy = premium_by_period(p, END, basis="policy")[["written_premium", "earned_premium", "earned_exposure"]].sum()
    pd.testing.assert_series_equal(year, policy)


def test_triangles_match_the_generators(run):
    _, dev, std = run
    _, c, t = frames(std)
    mine = loss_summary(c, t, END).assign(accident_year=lambda d: d.origin_start.dt.year)
    j = mine.merge(dev.triangles, left_on=["coverage", "cat", "accident_year", "age"],
                   right_on=["coverage", "cat", "accident_year", "age_months"], how="outer", suffixes=("", "_t"), indicator=True)
    assert (j._merge == "both").all()
    for a, b in (("paid_loss", "paid_loss_t"), ("paid_alae", "paid_dcc"), ("incurred_loss", "incurred_loss_t"), ("reported", "reported_t"),
                 ("closed_with_pay", "closed_with_payment"), ("closed_no_pay", "closed_without_payment")):
        assert (j[a] - j[b]).abs().max() == 0, a


def test_capped_plus_excess_is_uncapped(run):
    _, c, t = frames(run[2])
    whole, capped = loss_summary(c, t, END), loss_summary(c, t, END, cap=Cap(20_000))
    np.testing.assert_allclose(capped.incurred_loss + capped.incurred_excess, whole.incurred_loss, atol=0.02)
    np.testing.assert_allclose(capped.paid_loss + capped.paid_excess, whole.paid_loss, atol=0.02)
    assert capped.incurred_excess.sum() > 0


def test_quarterly_triangle_ends_where_the_annual_one_does(run):
    _, c, t = frames(run[2])
    year = triangle(loss_summary(c, t, END), "incurred_loss", coverage="PD")
    steps = triangle(loss_summary(c, t, END, step_months=3), "incurred_loss", coverage="PD")
    for o in year.origins:
        assert steps.rows[o][3::4] if steps.ages[0] == 3 else True
        assert steps.latest(o) == year.latest(o)


def test_trend_data_adds_up(run):
    p, c, t = frames(run[2])
    q = trend_data(p, c, t, END, coverage="Coll", window=1, include_cat=True)
    coll = set(c.claim_id[c.coverage == "Coll"])
    paid = t[t.claim_id.isin(coll) & (t.transaction_date <= END)]
    assert q.loss.sum() == pytest.approx((paid.paid_loss + paid.paid_alae).sum(), rel=1e-9)
    np.testing.assert_allclose((q.frequency * q.severity).fillna(0), q.pure_premium)
    assert len(trend_data(p, c, t, "2025-11-30", coverage="Coll", window=1)) == len(q) - 1  # no unfinished quarter


def test_in_force_exposure_counts_vehicles(run):
    life, _, std = run
    f = in_force(std["policy_transactions"].frame, END).set_index("coverage")
    assert (f.exposure - f.exposure.round()).abs().max() < 1e-6 and (f.annual_premium > 0).all()


def test_clean_data_has_no_errors(run):
    assert run_checks(run[2], as_of=END).ok


def test_planted_defects_are_each_found(run):
    _, _, std = run
    p, c, t = (f.copy() for f in frames(std))
    cancels = p.index[(p.transaction_type == "cancellation") & (p.written_premium < 0)][:40]
    booked = float(p.loc[cancels, "written_premium"].abs().sum())
    p.loc[cancels, "written_premium"] *= -1
    late = p.booked_date >= "2023-07-01"
    p.loc[late, "territory"] = "T" + p.loc[late, "territory"].astype(str)
    copy = c.iloc[:5]
    renumbered = c.iloc[5:9].assign(claim_id=lambda d: "X" + d.claim_id)
    moved = t[t.claim_id.isin(c.claim_id.iloc[5:9])].assign(claim_id=lambda d: "X" + d.claim_id)
    storm = c[c.coverage == "Comp"].iloc[:30].assign(
        claim_id=lambda d: "S" + d.claim_id, loss_date=pd.Timestamp("2023-02-03"), report_date=pd.Timestamp("2023-02-05"), cat_code=None)
    c = pd.concat([c, copy, renumbered, storm], ignore_index=True)
    r = run_checks({"policy_transactions": p, "claims": c, "claim_transactions": pd.concat([t, moved], ignore_index=True)}, as_of=END)
    assert not r.ok
    (signs,) = r.of("return premium is negative")
    assert (signs.count, signs.amount) == (40, pytest.approx(2 * booked, abs=0.01))
    assert "around 2023-07-01" in r.of("territory codes hold still")[0].message
    assert r.of("repeated claim number")[0].count == 5
    assert set(r.of("claim under two numbers")[0].examples) == set(renumbered.claim_id)
    assert any("2023-02-0" in e.message and "Comp" in e.message for e in r.of("uncoded catastrophe"))
