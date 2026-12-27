"""The default loss trend, when it is called weak, and who then has to choose."""
import math
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ferguson_ratemaking.data.aggregate import first_full_quarter, roll
from ferguson_ratemaking.data.summary import first_full_period, leaves_out_older, losses, quarter_totals, summarize
from ferguson_ratemaking.exhibits.filing import trend_exhibit
from ferguson_ratemaking.exhibits.final import blockers
from ferguson_ratemaking.run.choices import Choice, Pick
from ferguson_ratemaking.run.filing import FilingRun, Settings
from ferguson_ratemaking.run.graph import StepFailed
from ferguson_ratemaking.run.results import TrendSeries
from ferguson_ratemaking.run.steps_experience import APART, _fit_trend, _own, _separate, _with_the_book, _with_the_industry
from ferguson_ratemaking.trend_tests import trend_regression

COVERAGES = ("BI", "PD", "MP", "UM", "Comp", "Coll")
SETTINGS = Settings(COVERAGES, date(2025, 12, 31), date(2026, 7, 1), years=3, loss_cap=100_000.0, plan_changes=False)


def book(n=28, frequency=-0.02, severity=0.06, claims=2000.0, noise=0.0, seed=1, season=0.1):
    """Quarters with a known trend."""
    rng, t = np.random.default_rng(seed), np.arange(n) / 4
    count = claims * np.exp(frequency * t) * (1 + season * np.sin(2 * np.pi * t)) * np.exp(noise * rng.standard_normal(n))
    size = 5000 * np.exp(severity * t + noise * rng.standard_normal(n))
    return pd.DataFrame({"earned_exposure": 1e5, "earned_premium": 1e7, "claims": count, "loss": count * size}, index=pd.date_range("2019-01-01", periods=n, freq="QS"))


def series(points):
    return TrendSeries(points, 4, *_separate(points, 4, None))


def test_a_steady_trend_is_found_whatever_the_season_and_is_not_weak():
    s = series(book())
    assert s.concerns == ()
    assert _own(s.fits, 4) == pytest.approx((0.25 * -0.02 + 0.06, 0.0), abs=1e-9)
    assert _own(s.fits, 4, keep=1.0)[0] == pytest.approx(0.04)


def test_a_noisy_trend_and_a_short_one_are_weak():
    noisy = series(book(noise=0.25))
    assert len(noisy.concerns) == 1 and "anywhere from" in noisy.concerns[0] and "28 quarters" in noisy.concerns[0]
    short = series(book(n=8))
    assert not short.fits and "only 8 quarters" in short.concerns[0]


def test_a_shock_moves_it_less_than_the_latest_three_years():
    b = book(n=28)
    b.iloc[5:10, 2:] *= 0.6  # claims fall for five quarters, then come back
    mine = math.expm1(_own(series(b).fits, 4)[0])
    from ferguson_ratemaking.trend import exponential_fit
    r = roll(b.iloc[:20])  # valued two and a half years after the shock
    old = (1 + exponential_fit(r.frequency.tolist(), last_n=12).annual_change) * (1 + exponential_fit(r.severity.tolist(), last_n=12).annual_change) - 1
    mine_then = math.expm1(_own(series(b.iloc[:20]).fits, 4)[0])
    assert abs(mine - 0.05) < 0.05 and abs(mine_then - 0.05) < 0.5 * abs(old - 0.05)


def test_a_thin_coverage_leans_on_the_book_and_a_large_one_does_not():
    big, thin = series(book(severity=0.05)), series(book(severity=0.30, claims=20, noise=0.8))
    run = {"PD": big, "UM": thin}
    own, error = _own(thin.fits, 4)
    assert error > 2 * APART
    leaned = math.log1p(_with_the_book("UM", run))
    assert abs(leaned - 0.045) < 0.35 * abs(own - 0.045)
    assert _with_the_book("PD", run) == pytest.approx(math.expm1(0.045), abs=1e-6)
    # nothing of its own: the book's trend; and nobody has any: no trend at all
    assert _with_the_book("XX", run | {"XX": series(book(n=6))}) is not None
    assert _with_the_book("XX", {"XX": series(book(n=6))}) is None


def test_weights():
    y = [100, 104, 109, 111, 118, 130]
    plain = trend_regression(y, periods_per_year=1)
    assert trend_regression(y, periods_per_year=1, weights=[7] * 6).terms[1].estimate == pytest.approx(plain.terms[1].estimate)
    # a point counted twice is a point with twice the weight
    w = trend_regression(y, periods_per_year=1, weights=[1, 1, 1, 1, 1, 2]).terms[1].estimate
    x, ly = np.array([0, 1, 2, 3, 4, 5, 5]), np.log([*y, y[-1]])
    assert w == pytest.approx(np.polyfit(x, ly, 1)[0])
    with pytest.raises(ValueError, match="positive weight"):
        trend_regression(y, weights=[0, 1, 1, 1, 1, 1])


def test_quarters_that_miss_older_claims_are_left_out(carrier):
    t = {k: getattr(v, "frame", v) for k, v in carrier["tables"].items()}
    start = t["policy_transactions"].effective_date.min()
    first = {c: first_full_quarter(t["claims"], t["claim_transactions"], "2025-12-31", coverage=c, first_exposure=start) for c in ("Coll", "BI")}
    assert first["Coll"] <= pd.Timestamp("2021-07-01") < pd.Timestamp("2022-04-01") <= first["BI"]
    # a file that also holds older losses misses nothing
    old = t["claims"].iloc[:1].assign(coverage="BI", loss_date=pd.Timestamp("2015-01-01"))
    assert first_full_quarter(pd.concat([t["claims"], old]), t["claim_transactions"], "2025-12-31", coverage="BI", first_exposure=start) is None
    # triangles say about the same
    s = summarize(t, "2025-12-31", cap=100_000.0)
    pick = lambda k: s[k][s[k].coverage == "BI"]
    tri = losses(pick("loss_summary"), "2025-12-31", 100_000.0)
    q = quarter_totals(pick("quarterly_losses"), pick("premium_summary"), "2025-12-31")
    assert leaves_out_older(q, tri) and not leaves_out_older(q.assign(claims=q.claims * 1.5), tri)
    assert abs((first_full_period(tri) - first["BI"]).days) <= 190


def test_a_weak_default_cannot_be_approved_until_someone_chooses_with_a_reason(carrier):
    run = FilingRun(SETTINGS, carrier["tables"])
    assert math.isfinite(run["overall change"]["indicated"])  # a draft never waits
    name = "loss trend/BI"
    assert name in run.needs_choice and any("someone has to, with a reason" in b for b in blockers(run) if b.startswith(name))
    with pytest.raises(ValueError, match="too weak to approve the engine's own trend"):
        run.approve(name, "Dana")
    assert run.approve("tail/BI", "Dana").approvals
    options = run.trend_options("BI")
    label = run.choices[name].value.label
    assert options[label] == (run["trend/BI"].annual, run["indication/BI"].indicated_change)
    assert options["none"][0] == 0.0 and options["none"][1] < options[label][1]
    # a choice without a reason is not enough; keeping the engine's trend knowingly is
    assert name in run.choose(name, 0.06, "actuary").needs_choice
    for value in (0.06, Pick(label)):
        chosen = run.choose(name, value, "actuary", "industry data")
        assert name not in chosen.needs_choice and chosen.approve(name, "Dana").approvals
        assert any(c.item == name for c in chosen.concerns)  # the data is as weak as before
    assert any("weak trend:" in n for n in trend_exhibit(run, "BI").footnotes)


def test_reported_claims_set_the_frequency_when_they_are_known():
    b = book()
    faster = b.claims * np.exp(0.10 * np.arange(len(b)) / 4)  # more claims arrive than are closed
    s = series(b.assign(reported=faster))
    assert _own(s.fits, 4)[0] == pytest.approx(0.25 * 0.08 + 0.06)
    assert _own(series(b.assign(reported=0.0)).fits, 4)[0] == pytest.approx(0.25 * -0.02 + 0.06)  # not usable: closed claims


def trended(points, choice=0.0, industry=None):
    s = TrendSeries(roll(points), 4, *_separate(points, 4, None))
    return _fit_trend(s, choice, math.expm1(_own(s.fits, 4)[0]), industry)


def test_a_precise_trend_that_recent_years_contradict_is_not_settled():
    assert trended(book()).concerns == ()
    b = book()
    late = np.clip(np.arange(len(b)) - 13, 0, None) / 4
    b["loss"] *= np.exp(0.15 * late)  # severity picks up for the last three and a half years
    t = trended(b)
    assert (t.range[1] - t.range[0]) / 2 < 0.03
    assert len(t.concerns) == 1 and "it may be too low" in t.concerns[0]
    b = book()
    b["loss"] *= np.exp(-0.15 * late)
    assert "it may be too high" in trended(b).concerns[0]


def test_industry_data_steadies_a_thin_coverage_and_questions_a_large_one():
    industry, thin, big = series(book(claims=1e5)), series(book(severity=0.30, claims=20, noise=0.8)), series(book(severity=0.20))
    outside = math.expm1(0.055)
    assert abs(_with_the_industry(thin, industry) - outside) < 0.35 * abs(math.expm1(_own(thin.fits, 4)[0]) - outside)
    assert _with_the_industry(big, industry) == pytest.approx(math.expm1(0.195), abs=1e-6)
    assert _with_the_industry(series(book(n=6)), industry) == pytest.approx(outside)
    t = trended(book(severity=0.20), industry=industry)
    assert t.options["industry alone"] == pytest.approx(outside)
    assert any("industry data gives +5.7%" in x for x in t.concerns)


def test_industry_losses_in_a_run(carrier):
    b = book(n=36, claims=1e5, severity=0.05).drop(columns="earned_premium")
    table = b.rename_axis("period_start").reset_index().assign(coverage="UM")  # 2019 to 2027, past the valuation
    tables = {**carrier["tables"], "industry_losses": table}
    run = FilingRun(SETTINGS, tables)
    assert run.choices["loss trend/UM"].value == Pick("weighted with the industry, separate quarters")
    assert run.choices["loss trend/PD"].value == Pick("weighted with the book, separate quarters")
    t = run["trend/UM"]
    assert t.label == "weighted with the industry, separate quarters" and t.options["industry alone"] == pytest.approx(math.expm1(0.045))
    late = table.period_start >= "2026-01-01"
    assert FilingRun(SETTINGS, tables | {"industry_losses": table.assign(loss=table.loss.where(~late, 1.0))})["trend/UM"].annual == t.annual
    with pytest.raises(StepFailed, match="no quarter starting 2022-01-01 for UM"):
        FilingRun(SETTINGS, tables | {"industry_losses": table[table.period_start != "2022-01-01"]})["trend/UM"]
    with pytest.raises(StepFailed, match="have only 8 quarters"):
        FilingRun(SETTINGS, tables | {"industry_losses": table[table.period_start.between("2024-01-01", "2025-12-31")]})["trend/UM"]
    with pytest.raises(ValueError, match="has to name the run's coverage"):
        FilingRun(SETTINGS, tables | {"industry_losses": table.drop(columns="coverage")})
    odd = FilingRun(SETTINGS, tables | {"industry_losses": table.assign(coverage="UMBI")})
    assert any(e.check == "industry coverages are used" for e in odd["data checks"].exceptions)
