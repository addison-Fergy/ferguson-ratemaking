"""Generator step 5: true risk and claims."""
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ferguson_ratemaking.synth import load_carrier
from ferguson_ratemaking.synth.book import draw_book
from ferguson_ratemaking.synth.lifecycle import simulate
from ferguson_ratemaking.synth.manual import build_history
from ferguson_ratemaking.synth.risk import (_layer, _lognormal, draw_claims, exposure_pieces, trend_indices,
                                            true_tables)


@pytest.fixture(scope="module")
def run():
    carrier, template = load_carrier("ca_auto_example")
    carrier = replace(carrier.resized(800), years_history=5, rate_changes=3, history_start=date(2021, 1, 1))
    book = draw_book(carrier, template)
    manuals, _ = build_history(carrier, template, book)
    life = simulate(carrier, template, book, manuals)
    return carrier, template, manuals, life, draw_claims(carrier, template, life, manuals)


def test_cover_pieces_add_back_to_earned_car_years(run):
    *_, cl = run
    for cov, gap in cl.checks["exposure_vs_step4_earned"].items():
        assert abs(gap) < 1e-3, cov


def test_latest_year_hits_loss_ratio_targets_at_current_rates(run):
    _, t, *_, cl = run
    targets = t.raw["risk"]["loss_and_dcc_ratio_targets"]["values"]
    for cov, row in cl.checks["by_coverage_latest_year"].items():
        assert row["expected_loss_and_dcc_ratio_at_current_rates"] == pytest.approx(targets[cov], abs=1e-3)


def test_trend_follows_california(run):
    _, t, *_ = run
    ix = trend_indices(t.raw["risk"], date(2018, 1, 1), date(2025, 12, 31))
    at = lambda col, d: float(ix.loc[pd.Timestamp(d) + pd.Timedelta(days=14), col])  # noqa: E731
    assert at("frequency_PD", "2021-01-01") < 0.7 * at("frequency_PD", "2019-07-01")   # 2020-21 drop
    assert at("severity_Coll", "2023-07-01") > 1.3 * at("severity_Coll", "2020-07-01")  # 2021-23 repair costs
    # past the data (Comp and Coll end in 2023): frequency within +-3% a year
    for cov in ("Comp", "Coll"):
        g = at(f"frequency_{cov}", "2025-07-01") / at(f"frequency_{cov}", "2024-07-01")
        assert 0.97 - 1e-9 <= g <= 1.03 + 1e-9
    # BI and PD follow Wawanesa's Fast Track quarters through 2025 Q1
    assert 28_000 < at("severity_BI", "2024-08-01") < 33_000
    assert at("frequency_BI", "2024-08-01") > at("frequency_BI", "2022-08-01")
    assert not ix.isna().any().any()


def test_planted_gaps_are_the_only_differences_from_the_manual(run):
    _, t, manuals, *_ = run
    rsk = t.raw["risk"]
    tabs = true_tables(manuals[-1], rsk)
    gapped = {(g["table"], c, lv): g["factor"] for g in rsk["true_gaps"] for c in g["coverages"] for lv in g["levels"]}
    for name, per in tabs.items():
        for cov, levels in per.items():
            for lv, true in levels.items():
                filed = manuals[-1].tables[name][cov][lv]
                assert true == pytest.approx(filed * gapped.get((name, cov, lv), 1.0), abs=1e-6)


def test_claims_respect_cover_deductibles_and_limits(run):
    carrier, _, _, life, cl = run
    c = cl.claims
    assert (c.ultimate_loss > 0).all()
    lim = c.limit.notna()
    assert (c.ultimate_loss[lim] <= c.limit[lim] + 0.01).all()
    phys = c.coverage.isin(["Comp", "Coll"])
    assert np.allclose(c.ultimate_loss[phys], c.ground_up[phys] - c.deductible[phys], atol=0.02)
    assert (c.ground_up[phys] > c.deductible[phys]).all()
    # every accident falls inside a piece of cover for that vehicle and coverage
    end = date(carrier.history_start.year + carrier.years_history - 1, 12, 31)
    p = exposure_pieces(life, end)
    m = c.merge(p[["txn_id", "vehicle_id", "start", "stop", "has_BI", "has_PD", "has_MP", "has_UM", "has_Comp",
                   "has_Coll"]], on=["txn_id", "vehicle_id"])
    acc = pd.to_datetime(m.accident_date)
    inside = (acc >= m.start) & (acc < m.stop)
    covered = np.array([bool(r[f"has_{cov}"]) for cov, (_, r) in zip(m.coverage, m.iterrows())])
    ok = (inside & covered).groupby(m.claim_id).any()
    assert ok.all() and len(ok) == len(c)


def test_simulated_counts_match_expected(run):
    *_, cl = run
    e = cl.expected
    sim = e.simulated_claims.sum() - (cl.claims.cat_event != "").sum()
    exp_ = e.expected_claims.sum()
    assert abs(sim / exp_ - 1) < 4 / np.sqrt(exp_) * 2  # Poisson with a household effect: wider than plain


def test_layer_formula_matches_simulation():
    rng = np.random.default_rng(1)
    mu, s = _lognormal(5000.0, 1.2)
    x = np.exp(mu + s * rng.standard_normal(2_000_000))
    for d, u in ((0.0, 10_000.0), (500.0, np.inf), (1000.0, 20_000.0)):
        paid, pays = _layer(np.array([d]), np.array([u]), mu, s)
        mc = np.clip(x - d, 0, u)
        assert paid[0] == pytest.approx(mc.mean(), rel=0.01)
        assert pays[0] == pytest.approx((x > d).mean(), rel=0.01)


def test_reproducible(run):
    carrier, t, manuals, life, cl = run
    again = draw_claims(carrier, t, life, manuals)
    pd.testing.assert_frame_equal(cl.claims, again.claims)
