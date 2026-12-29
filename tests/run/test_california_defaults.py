"""What a California run starts from: the state's rule for years, and a filed change that waits for a person."""
from dataclasses import replace
from datetime import date

import pytest

from ferguson_ratemaking.california import years_needed
from ferguson_ratemaking.exhibits.filing import change_exhibit, summary_exhibit
from ferguson_ratemaking.exhibits.final import blockers
from ferguson_ratemaking.run.choices import UNDECIDED, Pick
from ferguson_ratemaking.run.filing import FilingRun, Settings
from ferguson_ratemaking.run.methods import California
from ferguson_ratemaking.run.store import load_run, replay, save_run

COVERAGES = ("BI", "PD", "MP", "UM", "Comp", "Coll")
Q = California(date(2025, 1, 1), 0.36, 0.036, 0.193, 0.21, 1.07, 0.33, 1.15, 0.86, 0.082, -0.06)


def started(carrier, q=Q, clock=lambda: "2026-01-15T00:00:00+00:00", **settings):
    s = Settings(COVERAGES, date(2025, 12, 31), date(2026, 7, 1), loss_cap=100_000.0, method="california", california={c: q for c in COVERAGES}, **settings)
    return FilingRun(s, carrier["tables"], clock=clock)


@pytest.fixture(scope="module")
def run(carrier):
    return started(carrier)


def test_the_years_follow_the_states_rule(run):
    for c in COVERAGES:
        claims = [u.claims for u in run[f"ultimates/{c}"]]
        assert run.years_for(c) == years_needed(claims, 3000.0) == len(run[f"indication/{c}"].exhibit.years)
    assert len({run.years_for(c) for c in COVERAGES}) > 1  # a thin coverage needs more
    # fewer claims for full credibility, fewer years
    assert run.choose("full credibility claims", 200, "actuary", "a test").years_for("UM") < run.years_for("UM")


def test_years_that_were_set_stay_and_other_methods_keep_five(run):
    assert run.with_settings(years=2).years_for("BI") == 2
    assert run.with_settings(years={c: 4 for c in COVERAGES}).years_for("UM") == 4
    assert run.with_settings(method="loss ratio", california=None).years_for("BI") == 5


def test_the_filed_change_waits_for_a_person(run):
    name = "filed change/BI"
    assert run.undecided == COVERAGES and name in run.needs_choice
    # the draft still has a number, and says what it is
    assert run["filed/BI"].value == run["indication/BI"].permitted.maximum and run["filed/BI"].label == UNDECIDED.label
    assert any("NOT DECIDED" in n for n in summary_exhibit(run).footnotes) and any("NOT DECIDED" in n for n in change_exhibit(run, "BI").footnotes)
    assert any(b.startswith(f"{name} is the company's decision") for b in blockers(run))
    with pytest.raises(ValueError, match="which to file is the company's decision"):
        run.approve(name, "Dana")
    done = run.choose(name, Pick("highest permitted"), "Dana", "the board wants adequate rates by 2027")
    assert name not in done.needs_choice and done.undecided == COVERAGES[1:] and done.approve(name, "Dana").approvals
    assert done["filed/BI"].value == run["filed/BI"].value and not any("NOT DECIDED" in n for n in change_exhibit(done, "BI").footnotes)
    assert name in run.choose(name, 0.05, "Dana").needs_choice  # a reason is part of it
    assert run.with_settings(method="loss ratio", california=None).undecided == ()


def test_a_saved_run_comes_back_the_same(run, tmp_path):
    folder = save_run(run, tmp_path)
    assert replay(folder).same and load_run(folder).undecided == COVERAGES


def test_old_yields_are_pointed_out(carrier):
    q = replace(Q, source="x", yield_month="2026-07")
    late = lambda day: [x.message for x in started(carrier, q, clock=lambda: day).concerns if x.item == "settings"]
    assert late("2026-09-30T00:00:00+00:00") == [] and "July 2026, 5 months ago" in late("2026-12-29T00:00:00+00:00")[0]
