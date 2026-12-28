"""The synthetic carrier from raw transactions to a balanced rating plan, with nothing done by hand."""
import json
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ferguson_ratemaking.indication import loss_ratio_indicated_change
from ferguson_ratemaking.plan.book import rate_book
from ferguson_ratemaking.run.choices import Choice, Pick
from ferguson_ratemaking.data.summary import summarize
from ferguson_ratemaking.run.filing import ExpenseRule, FilingRun, Settings, compare, sensitivity
from ferguson_ratemaking.run.graph import Step, StepFailed
from ferguson_ratemaking.run.store import load_run, replay, save_run

COVERAGES = ("BI", "PD", "MP", "UM", "Comp", "Coll")
RULES = {"commission": ExpenseRule(), "other_acquisition": ExpenseRule(fixed=0.5), "general": ExpenseRule("earned", 0.75), "premium_tax": ExpenseRule(),
         "licenses_fees": ExpenseRule(), "excluded_expense": ExpenseRule(include=False), "installment_fee_income": ExpenseRule(include=False)}
SETTINGS = Settings(COVERAGES, date(2025, 12, 31), date(2026, 7, 1), years=3, loss_cap=100_000.0, expense_rules=RULES)


@pytest.fixture(scope="module")
def run(carrier):
    ticks = iter(range(1000))
    mileage = carrier["plan"].table("PD annual_mileage")
    low = {"0-999", "1000-1999", "2000-2999"}
    newer = mileage.map_values(lambda cells, v: round(v * 1.15, 4) if low & set(map(str, cells)) else v)
    return FilingRun(SETTINGS, carrier["tables"], [Choice(f"filed change/{c}", 0.06, "actuary", "market") for c in COVERAGES]
                     + [Choice("loss trend/UM", 0.08, "actuary", "same as BI; too few claims of its own")],
                     current_plan=carrier["plan"], book=carrier["book"], new_factors=[newer], clock=lambda: f"t{next(ticks)}").complete()


def test_raw_data_to_proposed_plan(run, carrier):
    plan, impact = run["proposed plan"]
    now, new = rate_book(carrier["plan"], carrier["book"]).coverage_totals(), rate_book(plan, carrier["book"]).coverage_totals()
    for c in COVERAGES:
        assert new[c] / now[c] - 1 == pytest.approx(0.06, abs=0.004)
    assert impact.overall_change == pytest.approx(0.06, abs=0.003) and impact.policies == len(carrier["book"])
    assert impact.bands.minimum_change < impact.overall_change < impact.bands.maximum_change


def test_ultimates_land_near_the_true_ones(run, carrier):
    """Chain ladder with no judgment, summed over years, against what the generator knows will be paid."""
    true = carrier["claims"].claims
    true = true[true.cat_event.isna() | (true.cat_event == "")]
    for c in ("PD", "Comp", "Coll"):
        t = true[true.coverage == c]
        mine = run[f"ultimates/{c}"]
        assert sum(u.selected for u in mine) == pytest.approx((t.ultimate_loss + t.ultimate_dcc).sum(), rel=0.03)


def test_the_indication_can_be_redone_by_hand(run):
    c = "PD"
    i, prem, exp = run[f"indication/{c}"], run[f"premium/{c}"], run[f"expenses/{c}"]
    level, trend = run[f"on-level/{c}"].value, run[f"trend/{c}"].annual
    loss = premium = 0.0
    for u in run[f"ultimates/{c}"][-3:]:
        # rates start July 1, 2026 for a year of 12-month policies: average loss date is July 1, 2027
        loss += u.selected * (1 + trend) ** (2027 + 181 / 365 - (u.year + 0.5)) * (1 + exp.ulae)
        # those policies are written on January 1, 2027 on average, and a year's earned premium at its start
        premium += prem.earned_premium[u.year] * level[u.year] * (1 + run[f"premium trend/{c}"].annual) ** (2026.5 + 181 / 365 - u.year)
    ratio = loss / premium * (1 + i.excess_load) + i.cat_ratio
    assert i.loss_ratio == pytest.approx(ratio, rel=1e-9)
    assert i.indicated_change == pytest.approx((ratio + exp.fixed) / (1 - exp.variable - 0.05) - 1)
    assert i.indicated_change == pytest.approx(loss_ratio_indicated_change(i.loss_ratio, exp.fixed, exp.variable, 0.05))
    assert i.credibility_weighted_change == pytest.approx(i.credibility * i.indicated_change)


def test_on_level_methods_agree(run):
    for c in COVERAGES:
        d = run[f"on-level/{c}"]
        for y, f in d.alternatives["by policy"].items():
            assert d.alternatives["parallelogram"][y] == pytest.approx(f, abs=0.02)


def test_one_judgment_recomputes_only_what_follows_from_it(run):
    other = run.choose("loss trend/BI", 0.05, "actuary", "recent quarters look high").complete()
    assert [e.step for e in other.events if e.action == "computed"] == [
        "trend/BI", "ultimates/BI", "indication/BI", "filed/BI", "filed rate/BI", "overall change"]
    # the filed change was entered by hand, so it and the plan stand
    assert compare(run, other).steps == ("trend/BI", "ultimates/BI", "indication/BI", "filed/BI", "overall change")
    assert other["trend/BI"].label == "entered" and run["trend/BI"].label != "entered"
    assert other.log[-1].what == "loss trend/BI: weighted with the book, separate quarters to 0.05 by actuary (recent quarters look high)"
    assert "loss trend/BI" not in other.unreviewed and "loss trend/PD" in other.unreviewed


def test_a_reason_changes_the_record_not_the_numbers(run):
    noted = run.choose("profit provision", 0.05, "actuary", "same as last filing").complete()
    assert not [e for e in noted.events if e.action == "computed"]
    assert noted.id != run.id and noted.output_hashes() == run.output_hashes()


def test_scenarios_and_sensitivity(run):
    s = sensitivity(run, "tail/BI", {"none": 1.0, "2%": 1.02, "5%": 1.05})
    assert s["none"]["indicated"] < s["2%"]["indicated"] < s["5%"]["indicated"]
    sooner = run.with_settings(effective=date(2026, 1, 1))
    d = compare(run, sooner)
    assert d.settings == {"effective": (date(2026, 7, 1), date(2026, 1, 1))} and not d.data and "losses/BI" not in d.steps
    a, b = d.changes["indicated, PD"]
    assert (b < a) == (run["trend/PD"].annual > 0)


def test_other_methods(run):
    with pytest.raises(StepFailed, match="Loss trend, UM: there is no alternative"):  # too little data is said, not papered over
        run.choose("loss trend/UM", Pick("frequency and severity, 20 points"), "actuary")["trend/UM"]
    bf = run.choose("ultimate method/BI", "bornhuetter-ferguson", "actuary").choose("expected loss ratio/BI", 0.7, "actuary")
    for u in bf["ultimates/BI"]:
        assert u.selected == pytest.approx(u.reported + u.expected * (1 - 1 / u.factor))
    paid = run.choose("loss basis/BI", "paid", "actuary")
    assert paid["development/BI"].triangle.rows != run["development/BI"].triangle.rows
    typed = run.choose("development/BI", (1.9, 1.3, 1.1, 1.02), "actuary")
    assert typed["development/BI"].to_ultimate[0] == pytest.approx(1.9 * 1.3 * 1.1 * 1.02)
    with pytest.raises(StepFailed, match="Loss development, BI: 2 development factors for 4 ages"):
        run.choose("development/BI", (1.9, 1.3), "actuary")["development/BI"]
    with pytest.raises(KeyError, match="no choice named"):
        run.choose("development/XX", 1, "actuary")


def test_methods_for_thin_years(run):
    base = run["ultimates/BI"]
    cc, gb = (run.choose("ultimate method/BI", m, "actuary")["ultimates/BI"] for m in ("cape cod", "benktander"))
    for u in base:  # every method is laid out beside the chosen one
        assert u.selected == u.chain_ladder and None not in (u.cape_cod, u.benktander, u.bornhuetter_ferguson)
        assert min(u.bornhuetter_ferguson, u.chain_ladder) - 1e-6 <= u.benktander <= max(u.bornhuetter_ferguson, u.chain_ladder) + 1e-6
    assert [u.selected for u in cc] == [u.cape_cod for u in base] and [u.selected for u in gb] == [u.benktander for u in base]
    for u in cc:
        assert u.selected == pytest.approx(u.chain_ladder, rel=0.35)
    fitted = run.choose("development/BI", (1.9, 1.3, 1.1, 1.03), "actuary").choose("tail/BI", Pick("exponential decay"), "actuary")["development/BI"]
    assert 1.0 < fitted.tail < 1.03 and fitted.to_ultimate[-1] == fitted.tail
    with pytest.raises(StepFailed, match="unknown ultimate method"):
        run.choose("ultimate method/BI", "guess", "actuary")["ultimates/BI"]


def test_bad_data_stops_the_run_until_someone_accepts_it(run, carrier):
    c = carrier["tables"]["claims"]
    twice = replace(c, frame=pd.concat([c.frame, c.frame.iloc[[0]]], ignore_index=True))
    bad = run.with_tables(claims=twice)
    with pytest.raises(StepFailed, match="Data checks: 1 data errors are open: repeated claim number"):
        bad["indication/BI"]
    # a duplicate still cannot be added up, accepted or not
    with pytest.raises(StepFailed, match="appear twice"):
        bad.with_settings(accepted={"repeated claim number": "known"}).complete()
    fixed = bad.without_repeated_claims("analyst", "copied in the export")
    assert fixed["overall change"] == run["overall change"] and "1 claim listed more than once was reduced to one row" in fixed.log[-1].what
    with pytest.raises(ValueError, match="no claim is listed twice"):
        fixed.without_repeated_claims("analyst")
    # the carrier's own summary beside the detail is compared, and a gap stops the run until someone explains it
    own = summarize({k: carrier["tables"][k].frame for k in ("policy_transactions", "claims", "claim_transactions")}, "2025-12-31")["loss_summary"]
    assert run.with_tables(**{"loss_report@reserving": own})["overall change"] == run["overall change"]
    short = run.with_tables(**{"loss_report@reserving": own.assign(paid_loss=own.paid_loss * 0.8, paid_alae=own.paid_alae * 0.8)})
    with pytest.raises(StepFailed, match="report agrees with the detail: reserving"):
        short["indication/BI"]
    short.with_settings(accepted={"report agrees with the detail: reserving": "net of the quota share"})["indication/BI"]
    p = carrier["tables"]["policy_transactions"]
    odd = p.frame.copy()
    odd.loc[odd.index[odd.transaction_type == "cancellation"][0], "written_premium"] = 1.0
    flagged = run.with_tables(policy_transactions=replace(p, frame=odd))
    with pytest.raises(StepFailed):
        flagged["premium/BI"]
    accepted = flagged.with_settings(accepted={"return premium is negative": "one flat fee, immaterial"})
    assert accepted["data accepted"] == ("return premium is negative: one flat fee, immaterial",)
    assert np.isfinite(accepted["overall change"]["indicated"])


def test_a_state_can_replace_a_step(run):
    formula = Step("filed/BI", lambda g: replace(run["filed/BI"], value=min(g["indication/BI"].indicated_change, 0.069)), ("indication/BI",), "State cap")
    capped = run._with("state formula", replace_steps=[formula])
    assert capped["filed/BI"].value <= 0.069


def test_saved_runs_replay_to_the_same_numbers(run, tmp_path):
    folder = save_run(run, tmp_path)
    assert folder.name == run.id and save_run(run, tmp_path) == folder
    r = replay(folder)
    assert r.same and r.engine_then == r.engine_now
    back = load_run(folder)
    assert back.id == run.id and back.log == run.log
    assert back.choose("loss trend/BI", 0.02, "actuary").id != run.id
    # an edited saved table is caught
    record = json.loads((folder / "run.json").read_text())
    for c in record["choices"]:
        if c["name"] == "profit provision":
            c["value"] = 0.09
    (folder / "run.json").write_text(json.dumps(record))
    r = replay(folder)
    assert not r.same and "indication/BI" in r.differs and "losses/BI" not in r.differs
