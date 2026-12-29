"""The same carrier from its totals: same answer where totals hold the same information, and a plain refusal where they do not."""
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ferguson_ratemaking.data.schema import ColumnMapping, Definitions, load
from ferguson_ratemaking.data.summary import losses, summarize
from ferguson_ratemaking.exhibits.filing import package
from ferguson_ratemaking.run.choices import Choice, Pick
from ferguson_ratemaking.run.filing import ExpenseRule, FilingRun, Settings
from ferguson_ratemaking.run.graph import StepFailed
from ferguson_ratemaking.run.readiness import ABILITIES, INPUTS, readiness
from ferguson_ratemaking.run.store import replay, save_run

COVERAGES = ("BI", "PD", "MP", "UM", "Comp", "Coll")
RULES = {"commission": ExpenseRule(), "other_acquisition": ExpenseRule(fixed=0.5), "general": ExpenseRule("earned", 0.75), "premium_tax": ExpenseRule(),
         "licenses_fees": ExpenseRule(), "excluded_expense": ExpenseRule(include=False), "installment_fee_income": ExpenseRule(include=False)}
END = date(2025, 12, 31)
SETTINGS = Settings(COVERAGES, END, date(2026, 7, 1), years=3, loss_cap=100_000.0, expense_rules=RULES)
ROLLING = Pick("frequency and severity, 12 points")  # the same from totals as from detail, to the last digit
CHOICES = [Choice("loss trend/UM", 0.08, "actuary", "same as BI")] + [Choice(f"loss trend/{c}", ROLLING, "actuary", "test") for c in COVERAGES if c != "UM"] + [Choice(f"on-level method/{c}", "parallelogram", "actuary", "to match yearly data") for c in COVERAGES]
NO_TRENDS = [c for c in CHOICES if c.value != ROLLING]


@pytest.fixture(scope="module")
def frames(carrier):
    return {k: getattr(t, "frame", t) for k, t in carrier["tables"].items()}


@pytest.fixture(scope="module")
def summed(frames):
    out = summarize(frames, END, cap=100_000.0) | {k: frames[k] for k in ("rate_changes", "expenses")}
    for name in ("premium_summary", "loss_summary", "quarterly_losses"):
        out[name] = load(out[name], ColumnMapping(name, {c: c for c in out[name]}))
        assert out[name].ok
    return out


@pytest.fixture(scope="module")
def mix(frames):
    t = frames["policy_transactions"]
    out = {}
    for c in COVERAGES:
        w = t[(t.coverage == c) & t.transaction_type.isin(["new", "renewal"])]
        months = ((w.expiration_date - w.effective_date).dt.days / 30.4375).round().astype(int)
        out[c] = (w.written_premium.groupby(months).sum() / w.written_premium.sum()).to_dict()
    return out


@pytest.fixture(scope="module")
def detail(carrier):
    return FilingRun(SETTINGS, carrier["tables"], CHOICES, current_plan=carrier["plan"], book=carrier["book"], clock=lambda: "t").complete()


@pytest.fixture(scope="module")
def short(summed, carrier, mix):
    return FilingRun(replace(SETTINGS, past_terms=mix["PD"]), summed, CHOICES, current_plan=carrier["plan"], book=carrier["book"], clock=lambda: "t").complete()


def test_totals_give_the_same_indication(detail, short, summed, mix):
    for c in COVERAGES:
        one = FilingRun(replace(SETTINGS, coverages=(c,), past_terms=mix[c], plan_changes=False), summed, [k for k in CHOICES if k.name.endswith("/" + c)])
        a, b = detail[f"indication/{c}"], one[f"indication/{c}"]
        assert b.indicated_change == pytest.approx(a.indicated_change, abs=1e-6), c
        assert b.credibility == a.credibility and b.excess_load == pytest.approx(a.excess_load, abs=1e-7) and b.cat_ratio == pytest.approx(a.cat_ratio, abs=1e-7)
        assert one[f"trend/{c}"].annual == pytest.approx(detail[f"trend/{c}"].annual, abs=1e-9)
        x, y = detail[f"expenses/{c}"], one[f"expenses/{c}"]
        assert (y.fixed, y.variable, y.ulae) == pytest.approx((x.fixed, x.variable, x.ulae), abs=1e-7)
    assert short["overall change"]["indicated"] == pytest.approx(detail["overall change"]["indicated"], abs=1e-3)


def test_totals_reach_a_plan_a_package_and_a_saved_run(short, tmp_path):
    p = package(short)
    assert p.check().clean and p.manual.changed
    assert replay(save_run(short, tmp_path)).same


def test_yearly_tables_alone_are_enough(summed, detail):
    p = summed["premium_summary"].frame
    yearly = p.groupby(["coverage", p.period_start.dt.year]).sum(numeric_only=True).reset_index()
    yearly["period_start"] = pd.to_datetime(yearly.period_start.astype(str) + "-01-01")
    tables = {k: v for k, v in summed.items() if k != "quarterly_losses"} | {"premium_summary": yearly}
    run = FilingRun(SETTINGS, tables, NO_TRENDS).complete()
    t = run["trend/PD"]
    assert t.label == "weighted with the book, separate years" and "all years" in t.frequency and len(t.data) == 5
    # the last point is calendar 2025 both ways
    last = detail["trend/PD"].data.iloc[-1]
    assert t.data.iloc[-1][["frequency", "severity"]].tolist() == pytest.approx(last[["frequency", "severity"]].tolist(), rel=1e-6)
    assert np.isfinite(run["overall change"]["indicated"])
    assert package(run.with_settings(plan_changes=False)).check().clean


def test_mixed_detail_and_totals(summed, frames, detail):
    rest = {k: frames[k] for k in ("rate_changes", "expenses")}
    a = FilingRun(SETTINGS, rest | {k: frames[k] for k in ("claims", "claim_transactions")} | {"premium_summary": summed["premium_summary"]}, CHOICES)
    b = FilingRun(SETTINGS, rest | {"policy_transactions": frames["policy_transactions"], "loss_summary": summed["loss_summary"], "quarterly_losses": summed["quarterly_losses"]}, CHOICES)
    for r in (a, b):
        assert r["trend/BI"].annual == pytest.approx(detail["trend/BI"].annual, abs=1e-9)
        assert r["ultimates/BI"][-1].reported == pytest.approx(detail["ultimates/BI"][-1].reported, abs=0.05)
    assert b["indication/BI"].indicated_change == pytest.approx(detail["indication/BI"].indicated_change, abs=1e-6)
    # detail arriving later starts from detail's own defaults, and keeps what a person chose
    a = FilingRun(SETTINGS, a.tables, NO_TRENDS)
    grown = a.with_tables(policy_transactions=frames["policy_transactions"])
    assert grown.choices["loss trend/BI"].value == Pick("weighted with the book, separate quarters") and grown.choices["loss trend/UM"].value == 0.08


def test_what_totals_cannot_say_is_refused(summed):
    s = summed["loss_summary"].frame
    run = lambda **t: FilingRun(SETTINGS, summed | t, CHOICES)
    with pytest.raises(StepFailed, match="no valuation at 2023-12-31"):
        run(loss_summary=s[s.evaluation_date != "2023-12-31"])["losses/BI"]
    with pytest.raises(StepFailed, match="cannot be capped at 100,000"):
        run(loss_summary=s.drop(columns=["paid_excess", "incurred_excess"]))["losses/BI"]
    with pytest.raises(StepFailed, match="reported claim counts"):
        run(loss_summary=s.drop(columns="reported"))["losses/BI"]
    with pytest.raises(StepFailed, match="stops at 2024-12-31"):
        run(loss_summary=s[s.evaluation_date < "2025-01-01"])["losses/BI"]
    p = summed["premium_summary"].frame
    with pytest.raises(StepFailed, match="has no 2023"):
        run(premium_summary=p[p.period_start.dt.year != 2023])["premium/BI"]
    with pytest.raises(StepFailed, match="only part of 2023"):
        run(premium_summary=p[p.period_start != "2023-04-01"])["premium/BI"]
    with pytest.raises(StepFailed, match="measured against written premium"):
        run(premium_summary=p.drop(columns="written_premium"))["expenses/BI"]
    with pytest.raises(StepFailed, match="needs policy transactions"):
        run().choose("on-level method/BI", "by policy", "actuary")["on-level/BI"]
    with pytest.raises(StepFailed, match="must add to 1"):
        run().with_settings(past_terms={6: 0.5})["on-level/BI"]
    with pytest.raises(StepFailed, match="no quarter starting"):
        q = summed["quarterly_losses"].frame
        run(quarterly_losses=q[q.period_start != "2023-04-01"])["trend/BI"]


def test_files_that_measure_differently_stop_the_run(summed):
    net = replace(summed["premium_summary"], definitions=Definitions(premium="net of reinsurance"))
    with pytest.raises(StepFailed, match="premium is net of reinsurance but losses are direct"):
        FilingRun(SETTINGS, summed | {"premium_summary": net}, CHOICES)["premium/BI"]
    capped = replace(summed["loss_summary"], definitions=Definitions(large_loss_cap=50_000.0))
    with pytest.raises(StepFailed, match="capped losses at 50,000, but the run caps at 100,000"):
        FilingRun(SETTINGS, summed | {"loss_summary": capped}, CHOICES)["premium/BI"]


def test_a_cap_can_be_taken_off_again(frames, summed):
    whole = summarize(frames, END)["loss_summary"]
    a = losses(summed["loss_summary"].frame, END)
    b = losses(whole, END)
    assert a.incurred_loss.sum() == pytest.approx(b.incurred_loss.sum()) and a.paid_loss.sum() == pytest.approx(b.paid_loss.sum())


# ---- what can run, and what would unlock more ------------------------------------

def test_readiness_agrees_with_the_run(summed, frames):
    """Leave out every combination of files: the run works exactly when readiness says it will."""
    from itertools import combinations
    every = summed | frames
    s = replace(SETTINGS, coverages=("PD",), plan_changes=False)
    seen = {True: 0, False: 0}
    names = sorted(every)
    for k in range(len(names) + 1):
        for gone in combinations(names, k):
            t = {n: every[n] for n in names if n not in gone}
            ready = readiness(t, valuation=END)["overall indication"].ready
            seen[ready] += 1
            try:
                run = FilingRun(s, t)
            except ValueError:
                assert not ready, gone
                continue
            assert ready, gone
            assert np.isfinite(readable(run)), gone
    assert min(seen.values()) > 5


def readable(run):
    run = run.choose("loss trend/PD", 0.03, "actuary")
    return run["indication/PD"].indicated_change


def test_readiness_says_what_each_file_adds(summed, frames):
    r = readiness({"premium_summary": summed["premium_summary"], "rate_changes": frames["rate_changes"]}, valuation=END)
    assert r.ready == ("premium at current rates",)
    assert r["overall indication"].missing[0] == ("expenses", "loss_summary", "loss_summary.reported", "loss_summary:valuations")
    by = {u.input: u for u in r.unlocks}
    assert by["expenses"].enables == ("expense provisions",) and "overall indication" in by["expenses"].helps
    assert by["loss_summary"].enables == ("ultimate losses",)
    assert by["policy_transactions"].improves == ("premium at current rates",)
    more = readiness({k: summed[k] for k in ("premium_summary", "loss_summary", "rate_changes", "expenses")}, valuation=END)
    assert more["overall indication"].ready and not more["customer impact"].ready
    assert {n for w in more["customer impact"].missing for n in w} == {"rating plan", "book"}
    assert "one point a year" in more["loss trend"].how or "quarter" in more["loss trend"].how
    done = readiness(frames, valuation=END, also=["rating plan", "book", "charged_premium", "loss_report", "model table", "model predictions", "modeling data"])
    assert not done.blocked and not any(s.better for s in done.statuses)
    named = readiness({**frames, "loss_report@annual statement": summed["loss_summary"]}, valuation=END)
    assert named["losses proved against the financial statements"].ready
    assert all(row["ready"] for row in done.rows())


def test_a_single_loss_run_is_not_a_triangle(summed, frames):
    s = summed["loss_summary"].frame
    r = readiness({"premium_summary": summed["premium_summary"], "loss_summary": s[s.evaluation_date == s.evaluation_date.max()], "rate_changes": frames["rate_changes"],
                   "expenses": frames["expenses"]}, valuation=END)
    assert not r["overall indication"].ready and r["overall indication"].missing[0] in (("loss_summary:valuations",), ("claim_transactions", "claims"))
    assert r.next_file.input == "loss_summary:valuations" and "overall indication" in r.next_file.enables


def test_every_input_can_be_asked_for():
    assert {n for a in ABILITIES for r in a.routes for n in r.needs} <= set(INPUTS)
    with pytest.raises(KeyError, match="no input is called spreadsheet"):
        readiness({}, also=["spreadsheet"])
