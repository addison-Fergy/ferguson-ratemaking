"""Choosing growth on a real California filing: the band of past misses, the view for each coverage, context, industry data and the record of who chose."""
import json
import math
from dataclasses import replace

import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

from ferguson_ratemaking.exhibits.coverage import growth_worksheet
from ferguson_ratemaking.exhibits.filing import package, trend_exhibit
from ferguson_ratemaking.exhibits.final import approval_exhibit, blockers
from ferguson_ratemaking.run import misses
from ferguson_ratemaking.run.coverage import coverage_view, overall_band
from ferguson_ratemaking.run.filing import FilingRun
from ferguson_ratemaking.run.industry import industry_losses, quarters_behind
from ferguson_ratemaking.run.store import load_run, replay, save_run

from .test_serff_ca_native_runs import settings, tables

C = "Collision"


@pytest.fixture(scope="module")
def run():
    ticks = iter(range(10_000))
    return FilingRun(settings("csaa"), tables("csaa"), clock=lambda: f"t{next(ticks)}")


# ---- the band ------------------------------------------------------------------


def test_the_evidence_is_whole_and_leans_neither_way():
    d = misses.evidence()
    for h, x in d["horizons"].items():
        assert len(x["coverages"]) == 165 and len(x["books"]) == 20 and len({r[0] for r in x["books"]}) == 10
        assert abs(np.median([r[3] for r in x["coverages"]])) < 0.02
    near, far = (misses.band("growth", 0.0, y) for y in (0.5, 1.5))
    assert far.low < near.low < 0 < near.high < far.high
    assert misses.horizon(1.0) == "1.5" and misses.horizon(3.0) == "1.5" and misses.horizon(0.6) == "0.5"


@pytest.mark.parametrize("h", ("0.5", "1.5"))
@pytest.mark.parametrize("column", (3, 4))
def test_the_band_holds_eight_in_ten_for_carriers_it_was_not_built_on(h, column):
    rows = misses.evidence()["horizons"][h]["coverages"]
    inside = []
    for carrier in {r[0] for r in rows}:
        low, high = np.quantile([r[column] for r in rows if r[0] != carrier], [0.1, 0.9])
        inside += [low <= r[column] <= high for r in rows if r[0] == carrier]
    assert 0.74 <= np.mean(inside) <= 0.84


def test_a_coverage_that_can_move_the_filing_needs_someone_to_choose(run):
    net, change = run.growth_band(C)
    view = run[f"growth/{C}"]
    best = next(o for o in view.options if o.label == view.recommended)
    assert net.centre == best.net and net.low < best.net < net.high and change.centre == run[f"indication/{C}"].permitted.maximum
    asked = {x.item: x for x in run.concerns if x.item.startswith("loss trend/")}
    assert set(run.needs_choice) == set(asked) | {f"filed change/{c}" for c in run.settings.coverages} and all(x.points >= 0.02 and "eight times in ten" in x.message for x in asked.values())
    assert {x.item for x in run.small_concerns} & {f"loss trend/{c}" for c in run.settings.coverages}
    # the band belongs to the recommendation, so choosing something else does not move it
    other = next(o for o in view.options if o.label != view.recommended)
    after = run.choose_growth(C, other.label, "actuary", "the shop network changed in 2024")
    assert after.growth_band(C) == run.growth_band(C) and f"loss trend/{C}" not in after.needs_choice
    assert not any("weak trend" in n for n in trend_exhibit(run, C).footnotes)


def test_no_band_where_no_misses_were_measured(run):
    home = FilingRun(replace(run.settings, line="homeowners"), run.tables, cache=run.cache)
    assert home.growth_band(C) is None and overall_band(home) is None
    assert not any("eight times in ten" in x.message for x in home.concerns)
    book = overall_band(run)
    assert book.thin and book.low < book.centre < book.high
    assert book.high - book.low < min(b.high - b.low for c in ("Property Damage", C) for b in [run.growth_band(c)[1]])


# ---- the view -------------------------------------------------------------------


def test_the_view_holds_every_option_and_what_it_does_to_the_filing(run):
    v = coverage_view(run, C)
    assert [o.trend for o in v.options] == [r["trend"] for r in run.growth_options(C)] and v.limited and v.needs_choice
    assert v.recommended == v.chosen and v.recommended.overall == pytest.approx(v.overall)
    assert v.overall == pytest.approx(run["overall change"]["credibility weighted"], abs=0.02)
    pick = max(v.options, key=lambda o: o.net)
    after = coverage_view(run.choose_growth(C, pick.trend, "actuary", "repair costs"), C)
    assert after.overall == pytest.approx(pick.overall) and after.change == pytest.approx(pick.change) and after.chosen.trend == pick.trend
    assert sum(run.shares.values()) == pytest.approx(1.0)
    hand = coverage_view(run.choose(f"loss trend/{C}", 0.031, "actuary", "test"), C)
    assert hand.chosen is None and hand.loss == 0.031
    with pytest.raises(KeyError):
        coverage_view(run, "Flood")


def test_the_view_is_plain_data_and_stays_out_of_the_filing(run):
    d = json.loads(json.dumps(coverage_view(run, C).to_dict(), allow_nan=False))
    assert d["growth_band"]["cases"] == 165 and "20 California filings from 10 carrier groups" in d["change_band"]["basis"]
    assert len(d["history"]) == len(run[f"trend/{C}"].data) and d["history"][-1]["loss_to_premium"] > 0
    sheet = growth_worksheet(run, C)
    assert "eight times in ten" in sheet.text() and "someone still has to choose" in sheet.text()
    assert sheet.id not in {x.id for x in package(run).documents}


# ---- industry data and context ----------------------------------------------------


def test_bundled_industry_losses(run):
    f = industry_losses({"A": "BI", "B": "PD", "Both": "BIPD"}, valuation="2024-12-31")
    a, b, both = (f[f.coverage == c].reset_index(drop=True) for c in ("A", "B", "Both"))
    assert len(a) == 33 and (both.loss == a.loss + b.loss).all() and (both.earned_exposure == a.earned_exposure).all()
    assert (a.period_start.diff().dropna().dt.days > 88).all() and f.period_start.max() == pd.Timestamp("2024-10-01")
    with pytest.raises(ValueError, match="no industry series called MP"):
        industry_losses({"MP": "MP"})
    assert quarters_behind("2023-12-31", "2025-06-30") == 6 and quarters_behind("2025-12-31", "2025-09-30") == 0
    old = industry_losses({C: "Coll"}, valuation=pd.Timestamp(run.settings.valuation) - pd.DateOffset(months=9))
    seen = coverage_view(run.with_tables(industry_losses=old), C).industry
    assert seen.given and seen.quarters_behind == 3 and "3 quarters before the carrier's own" in seen.note and "12 points" in seen.growth
    bare = {k: t for k, t in run.tables.items() if k != "industry_losses"}
    assert not coverage_view(FilingRun(run.settings, bare), C).industry.given


def test_context_moves_no_number_but_reopens_the_trend(run, tmp_path):
    item = f"loss trend/{C}"
    done = run.choose_growth(C, run[f"growth/{C}"].recommended, "Kim", "closest to eight years of history").approve([item, "tail/Comprehensive"], "Dana", "agreed")
    state = lambda r, n=item: next(x.status for x in r.review() if x.item == n)
    assert state(done) == "approved"
    told = done.add_context("A new repair network cut average repair cost from March", C, "VP Claims", leaning="lower", source="claims memo, May 2")
    assert told["overall change"] == done["overall change"] and told.id != done.id
    assert state(told) == "evidence changed" and state(told, "tail/Comprehensive") == "approved"
    assert [x.text for x in coverage_view(told, C).context] and not coverage_view(told, "Comprehensive").context
    assert "VP Claims says: A new repair network" in growth_worksheet(told, C).text()
    assert load_run(save_run(told, tmp_path)).id == told.id and replay(tmp_path / told.id).same and load_run(tmp_path / told.id).context == told.context
    assert load_run(tmp_path / told.id).log == told.log
    assert state(told.withdraw_context(told.context[0].id, "VP Claims", "the network was dropped")) == "approved"
    for bad in (lambda: done.add_context(" ", C, "x"), lambda: done.add_context("x", "Flood", "x"), lambda: done.add_context("x", C, "x", leaning="up"), lambda: told.add_context("A new repair network cut average repair cost from March", C, "VP Claims", leaning="lower", source="claims memo, May 2")):
        with pytest.raises(ValueError):
            bad()
    with pytest.raises(KeyError):
        done.withdraw_context("nope", "x")


# ---- who and why ------------------------------------------------------------------


def test_the_record_keeps_who_chose_what_and_why(run):
    item, best = f"loss trend/{C}", run[f"growth/{C}"].recommended
    first = run.choose_growth(C, best, "Kim", "closest to eight years of history").approve(item, "Dana", "agreed in review")
    d = next(x for x in first.decisions() if x.item == item)
    assert (d.chosen_by, d.reason, d.approved_by, d.note, d.status) == ("Kim", "closest to eight years of history", "Dana", "agreed in review", "approved")
    assert d.suggested == "recommended" and best in d.value and d.explained
    a = next(x for x in first.approvals if x.item == item)
    assert (a.chosen_by, a.reason) == ("Kim", "closest to eight years of history") and best in a.shown
    other = next(o.label for o in run[f"growth/{C}"].options if o.label != best)
    last = first.withdraw_approval(item, "Dana", "new repair data").choose_growth(C, other, "Lee", "the last two years are the new normal")
    steps = [(e.action, e.by, e.why) for e in last.history(item)]
    assert steps == [("chosen", "Kim", "closest to eight years of history"), ("approved", "Dana", "agreed in review"), ("approval withdrawn", "Dana", "new repair data"), ("chosen", "Lee", "the last two years are the new normal")]
    assert last.history(item)[-1].was[0] == best and last.history(item)[1].now == (a.shown,)
    row = next(r for r in approval_exhibit(first).rows if r["item"] == item)
    assert (row["chosen"], row["reason"], row["by"]) == ("Kim", "closest to eight years of history", "Dana")


def test_a_choice_nobody_explained_stops_the_final_package(run):
    item = "tail/Comprehensive"
    said = lambda r: [b for b in blockers(r) if b.startswith(item)]
    silent = run.choose(item, 1.01, "Kim").approve(item, "Dana")
    assert said(silent) == [f"{item} was set to 1.01 by Kim and approved with no reason recorded"]
    assert said(run.choose(item, 1.01, "Kim", "late claims").approve(item, "Dana")) == [] == said(run.choose(item, 1.01, "Kim").approve(item, "Dana", "late claims"))
    assert said(run.approve(item, "Dana")) == []  # the engine's own starting point, approved as it is
    assert math.isfinite(run["overall change"]["indicated"])
