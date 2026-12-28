"""The rate manual against the premiums customers are charged."""
from dataclasses import replace
from datetime import date

import pytest

np = pytest.importorskip("numpy")
import pandas as pd

from ferguson_ratemaking.exhibits.final import blockers
from ferguson_ratemaking.plan.book import rate_book
from ferguson_ratemaking.plan.charged import NAME, check_charged
from ferguson_ratemaking.plan.tables import Table, places_to_scale, printed_places
from ferguson_ratemaking.run.choices import Choice
from ferguson_ratemaking.run.filing import FilingRun, Settings
from ferguson_ratemaking.run.graph import StepFailed
from ferguson_ratemaking.run.store import load_run, replay, save_run

COVERAGES = ("BI", "PD", "MP", "UM", "Comp", "Coll")


@pytest.fixture(scope="module")
def charged(carrier):
    """What every vehicle pays on the true manual."""
    plan, book = carrier["plan"], carrier["book"]
    rated, v = rate_book(plan, book), book.records["vehicle"]
    policy, vehicle = np.array(book.ids)[book.up("vehicle", "policy")], v.columns["vehicle_id"].values()
    return pd.DataFrame([(p, k, c, float(x)) for c in COVERAGES for p, k, x in zip(policy, vehicle, rated.result(plan.coverage_premium, c)) if x],
                        columns=["policy_id", "risk_id", "coverage", "premium"])


def _old_page(plan, names, seed=1):
    rng = np.random.default_rng(seed)
    for n in names:
        plan = plan.with_table(plan.table(n).map_values(lambda c, x: round(x * float(rng.uniform(0.85, 1.15)), 3)))
    return plan


def test_the_true_manual_agrees_by_vehicle_and_by_policy(carrier, charged):
    k = check_charged(carrier["plan"], carrier["book"], charged)
    assert k.status == "agrees" and k.matching == k.compared == len(charged) and not k.rows
    whole = check_charged(carrier["plan"], carrier["book"], charged.groupby(["policy_id", "coverage"], as_index=False).premium.sum())
    assert whole.status == "agrees" and any("by policy" in n for n in whole.notes)


def test_an_old_page_is_found_with_its_right_values(carrier, charged):
    names = {f"{c} severity_band" for c in COVERAGES}
    k = check_charged(_old_page(carrier["plan"], sorted(names)), carrier["book"], charged)
    assert k.status == "differs" and k.share < 0.2 and set(k.tables) == names and k.after > 0.95
    truth = {t: dict(carrier["plan"].table(t).rows) for t in names}
    well_used = [r for r in k.rows if r.premiums >= 20]
    assert len(well_used) > 30 and all(r.implied == pytest.approx(truth[r.table][r.cells], rel=0.012) for r in well_used)
    assert "explain most of the difference" in k.message


def test_two_wrong_pages_on_one_coverage_are_both_named(carrier, charged):
    k = check_charged(_old_page(carrier["plan"], ["Coll severity_band", "Coll years_licensed"]), carrier["book"], charged)
    assert set(k.tables) == {"Coll severity_band", "Coll years_licensed"} and any("multiplied together" in n for n in k.notes)


def test_differences_without_a_pattern_blame_no_page(carrier, charged):
    rng = np.random.default_rng(3)
    k = check_charged(carrier["plan"], carrier["book"], charged.assign(premium=(charged.premium * rng.uniform(0.9, 1.1, len(charged))).round()))
    assert k.status == "differs" and not k.rows and any("no page" in n for n in k.notes)


def test_only_premiums_on_the_current_rates_count(carrier, charged):
    old = charged.assign(rated_on=pd.Timestamp("2025-12-01"))
    late = np.arange(len(old)) % 2 == 0
    old.loc[late, "rated_on"], old.loc[late, "premium"] = pd.Timestamp("2025-01-01"), 1.0
    k = check_charged(carrier["plan"], carrier["book"], old, since="2025-09-01")
    assert k.status == "agrees" and k.left_out == {"rated before the current rates took effect": int(late.sum())}
    flagged = check_charged(carrier["plan"], carrier["book"], charged.assign(premium=np.where(late, 1.0, charged.premium), current_rates=~late))
    assert flagged.status == "agrees" and flagged.compared == int((~late).sum())
    few = check_charged(carrier["plan"], carrier["book"], charged.head(10))
    assert few.status == "too few" and "too few to prove" in few.message


@pytest.fixture(scope="module")
def run(carrier):
    return FilingRun(Settings(COVERAGES, date(2025, 12, 31), date(2026, 7, 1), years=3, loss_cap=100_000.0), carrier["tables"],
                     [Choice(f"filed change/{c}", 0.05, "actuary", "market") for c in COVERAGES], current_plan=carrier["plan"], book=carrier["book"])


def test_new_rates_wait_for_the_manual_but_the_indication_does_not(run, carrier, charged, tmp_path):
    assert any(r.item == "rate manual check" and "not checked" in r.shown for r in run.review())
    good = run.with_tables(charged_premium=charged)
    assert good["rate manual check"].status == "agrees" and "rate manual check" not in {r.item for r in good.review()}
    assert good["proposed plan"][1].overall_change == run["proposed plan"][1].overall_change
    wrong = FilingRun(run.settings, good.tables, list(run.choices.values()), current_plan=_old_page(carrier["plan"], ["BI severity_band"]), book=carrier["book"], cache=run.cache)
    assert wrong["indication/BI"].indicated_change == run["indication/BI"].indicated_change
    with pytest.raises(StepFailed, match="does not give the premiums customers are charged.*BI severity_band"):
        wrong["proposed plan"]
    accepted = wrong.with_settings(accepted={NAME: "the carrier confirmed the page and corrects its system in May"})
    accepted["proposed plan"]
    assert f"accepted data error/{NAME}" in {r.item for r in accepted.review()}
    assert load_run(save_run(good, tmp_path)).id == good.id and replay(tmp_path / good.id).same


def test_base_rates_come_out_as_the_manual_prints_them(run):
    plan, impact = run["proposed plan"]
    for name in plan.base_tables:
        for (cells, value) in plan.table(name).rows:
            assert value == round(value, 1)
    assert all(x == pytest.approx(0.05, abs=0.006) for x in impact.change_by_coverage.values())


def test_places_are_read_from_the_values():
    of = lambda *v, **k: printed_places(Table.of("t", "k", dict(enumerate(v)), **k))
    assert of(230.0, 412.0) == 0 and of(1.05, 0.9) == 2 and of(1.055, 0.9) == 3
    small = Table.of("t", "k", {1: 5.0, 2: 400.0})
    assert printed_places(small) == 0 and places_to_scale(small) == 2  # whole dollars would move the smallest by a tenth
    assert of(230.0, decimals=2) == 2 and of(1 / 3, 2 / 3) >= 3 and of() == 0


def test_a_filed_change_inside_the_range_can_round_out_of_it(run, monkeypatch):
    from ferguson_ratemaking.run.results import CoverageIndication

    class Tight:
        allows = staticmethod(lambda x, tolerance=0.0: x <= 0.05 + min(tolerance, 1e-9))

    real = {c: run[f"indication/{c}"] for c in COVERAGES}
    changes = run["proposed plan"][1].change_by_coverage
    over = [c for c in COVERAGES if changes[c] > 0.05 + 1e-9]
    assert over and isinstance(real["BI"], CoverageIndication)
    monkeypatch.setattr(run, "_values", run._values | {f"indication/{c}": replace(i, permitted=Tight()) for c, i in real.items()})
    said = [b for b in blockers(run) if "rounded as the manual prints them" in b]
    assert len(said) == len(over)
