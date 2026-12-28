"""The other indication methods and loads inside the run, against a textbook, real filings and themselves."""
import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from ferguson_ratemaking.catastrophe import Layer, net_cost_of_reinsurance
from ferguson_ratemaking.exhibits.filing import package
from ferguson_ratemaking.run.choices import Choice, Decided, Pick
from ferguson_ratemaking.run.filing import Expenses, FilingRun, Settings, TrendChoice, UltimateYear
from ferguson_ratemaking.run.results import PremiumSeries
from ferguson_ratemaking.run.graph import Step, StepFailed
from ferguson_ratemaking.run.methods import California, ModeledCat, Reinsurance, TargetReturn
from ferguson_ratemaking.run.store import load_run, replay, save_run
from ferguson_ratemaking.trend import average_accident_date_future, average_written_date_future, trend_factor
from ferguson_ratemaking.timeutil import year_fraction

DATA = Path(__file__).parents[1] / "data"
EMPTY = {k: pd.DataFrame() for k in ("premium_summary", "loss_summary", "rate_changes", "expenses")}


def from_exhibit(settings, coverage, *, premium, exposures, losses, trend=0.0, claims, expenses=None, choices=()):
    """A run whose steps up to the indication hold a published exhibit's projected premium and losses."""
    c, years = coverage, sorted(premium)
    start = year_fraction(settings.effective)
    to = average_accident_date_future(start, settings.term_months / 12, settings.in_effect_months / 12)
    fixed = {
        f"premium/{c}": pd.DataFrame({"earned_premium": pd.Series(premium), "earned_exposure": pd.Series(exposures)}),
        f"on-level/{c}": Decided({y: 1.0 for y in years}, "given"),
        f"premium series/{c}": PremiumSeries(pd.DataFrame(), 4, {"fitted": 0.0}, None, ()),
        f"trend/{c}": TrendChoice(trend, "given", {}, {}, {}, {}, pd.DataFrame()),
        f"ultimates/{c}": tuple(UltimateYear(y, 12, losses[y] / trend_factor(trend, to - y - 0.5), 1.0, 0.0, None, None, losses[y] / trend_factor(trend, to - y - 0.5), claims / len(years)) for y in years),
        f"loads/{c}": {"excess": Decided(0.0, "none"), "catastrophe": Decided(0.0, "none")},
        f"expenses/{c}": expenses or Expenses(0.0, 0.0, {}, 0.0),
    }
    return FilingRun(settings, EMPTY, choices, replace_steps=[Step(k, lambda g, v=v: v, ()) for k, v in fixed.items()])


@pytest.mark.parametrize("name, coverage", [(p.stem, c) for p in sorted(DATA.glob("ca_template_*.json")) for c in json.loads(p.read_text())["coverages"]])
def test_the_california_run_gives_the_departments_own_answers(name, coverage):
    """Three filed CDI templates, every coverage: the band from the run is the band the spreadsheet printed."""
    t = json.loads((DATA / f"{name}.json").read_text())["coverages"][coverage]
    use = [i for i in range(3) if isinstance(t["Exposures_Earned"][i], (int, float)) and t["Exposures_Earned"][i]]
    if sum(t["Prem_Adjusted"][i] for i in use) != pytest.approx(t["Prem_Adjusted"][3]):
        use = [3]  # the filing used more years than the three saved here; its total column holds them all
    q = California(date.fromisoformat(t["prior_effective"]), t["EffStd_Final"], t["Yield"], t["FIT_Inv"], t["FIT_UW"], t["ResRatio_Loss"], t["ResRatio_UPR"], t["SurplusRatio"],
                   t["LevFact_Final"], t["ROR_Max"], t["ROR_Min"])
    effective = date.fromisoformat(t["proposed_effective"])
    s = Settings((coverage,), date(effective.year - 1, 12, 31), effective, years=3, method="california", california={coverage: q},
                 trend_period=year_fraction(effective) - (effective.year - 1) + 0.5)  # as from_exhibit counts it
    years = [effective.year - 4 + i for i in use]
    # the run applies its own premium trend, so take it out of the template's trended premium first
    ptrend = t["Prem_Trend"][3]
    to = average_written_date_future(year_fraction(effective), 1.0)
    premium = {y: t["Prem_Adjusted"][i] / trend_factor(ptrend, max(to - y, 0.0)) for y, i in zip(years, use)}
    run = from_exhibit(s, coverage, premium=premium, exposures={y: t["Exposures_Earned"][i] for y, i in zip(years, use)}, losses={y: t["Losses_Adjusted"][i] for y, i in zip(years, use)},
                       trend=t["Loss_Trend"][3], claims=t["Credibility"] ** 2 * 1082, choices=[Choice(f"premium trend/{coverage}", ptrend), Choice("full credibility claims", 1082)])
    i = run[f"indication/{coverage}"]
    assert i.credibility == pytest.approx(t["Credibility"])
    assert i.complement == pytest.approx(t["Comp_Trend"], rel=1e-9)
    assert (i.permitted.minimum, i.permitted.maximum) == (pytest.approx(t["CHANGE_AT_MIN"], abs=1e-9), pytest.approx(t["CHANGE_AT_MAX"], abs=1e-9))
    assert i.credibility_weighted_change == pytest.approx(i.permitted.maximum, abs=1e-12)  # credibility on losses or on changes is one answer
    assert run[f"filed/{coverage}"].value == pytest.approx(t["CHANGE_AT_MAX"], abs=1e-9)


def test_the_textbooks_homeowners_rate(tmp_path):
    """W&M Appendix B: pure premium method with modeled cat, reinsurance and an outside pure premium. Printed: $850.76."""
    exposures = {2011: 12_760, 2012: 12_766, 2013: 12_805, 2014: 12_834, 2015: 13_411}
    losses = {2011: 6_236_412, 2012: 5_717_511, 2013: 4_802_025, 2014: 5_859_265, 2015: 7_727_993}
    premium = {y: 850.0 * x for y, x in exposures.items()}
    fixed = {2015: 77.83 / 1.034 ** 2, 2014: 69.23, 2013: 67.65}
    s = Settings(("HO",), date(2016, 3, 31), date(2017, 1, 1), method="pure premium",
                 modeled_cat={"HO": ModeledCat({"all": {"wind": 74.57 * 1000}}, {"all": 1000})},
                 reinsurance={"HO": Reinsurance((Layer("cat", 1e6, 1e7, 673_248.0),), ((0.0458673, 1.1e7),), 13_681.0)})
    run = from_exhibit(s, "HO", premium=premium, exposures=exposures, losses=losses, claims=0.795 ** 2 * 1082, expenses=Expenses(0.0, 0.138, {}, 0.0, fixed),
                       choices=[Choice("full credibility claims", 1082), Choice("fixed expense trend/HO", 0.034), Choice("outside pure premium/HO", 585.75), Choice("complement/HO", Pick("outside pure premium"))])
    before = run["indication/HO"]
    p = before.pure_premium
    assert (round(p.loss, 2), round(p.modeled, 2), round(p.reinsurance, 2), round(p.fixed_expense, 2)) == (469.88, 74.57, 15.68, 77.83)
    assert before.credibility == pytest.approx(0.795)  # 683 claims against 1,082, rounded as the exhibit does
    # the non-modeled catastrophe load of $29.11 comes from a twenty year history the run does not hold
    loads = Step("loads/HO", lambda g: {"excess": Decided(0.0, "none"), "catastrophe": Decided(29.11 / p.current_rate, "entered")}, ())
    done = FilingRun(run.settings, EMPTY, run.choices.values(), replace_steps=[*(x for x in run.replace_steps if x.name != "loads/HO"), loads])["indication/HO"]
    rate = (1 + done.credibility_weighted_change) * done.pure_premium.current_rate
    assert rate == pytest.approx(850.76, abs=0.03)  # the exhibit rounds each dollar amount


# ---- on the synthetic carrier ----------------------------------------------------------

COVERAGES = ("BI", "PD", "MP", "UM", "Comp", "Coll")
Q = California(date(2025, 1, 1), 0.36, 0.036, 0.193, 0.21, 1.07, 0.33, 1.15, 0.86, 0.082, -0.06)


@pytest.fixture(scope="module")
def run(carrier):
    return FilingRun(Settings(COVERAGES, date(2025, 12, 31), date(2026, 7, 1), years=3, loss_cap=100_000.0), carrier["tables"], [Choice("loss trend/UM", 0.08, "actuary", "same as BI")], clock=lambda: "t")


def test_pure_premium_and_loss_ratio_agree_when_they_hold_the_same_expense(run):
    per = run.with_settings(method="pure premium")
    for c in COVERAGES:
        a, b = run[f"indication/{c}"], per[f"indication/{c}"]
        p = b.pure_premium
        assert p.total / p.current_rate == pytest.approx(a.loss_ratio)
        same = run[f"expenses/{c}"].fixed * p.current_rate
        assert per.choose(f"fixed expense/{c}", same, "test")[f"indication/{c}"].indicated_change == pytest.approx(a.indicated_change)
        dollars = run[f"expenses/{c}"].fixed_per_exposure
        assert p.fixed_expense == pytest.approx(dollars[max(dollars)])
        average = per.choose(f"fixed expense/{c}", Pick("average of the years"), "test")[f"indication/{c}"].pure_premium.fixed_expense
        assert min(dollars.values()) <= average <= max(dollars.values())


def test_each_load_moves_the_indication_by_its_own_size(run):
    c = "Comp"
    plain = run[f"indication/{c}"]
    cat = ModeledCat({"1": {"fire": 60_000.0}, "2": {"fire": 20_000.0}}, {"1": 1_000, "2": 3_000}, lae_ratio=0.1)
    layers, events = (Layer("first", 1e6, 4e6, 500_000.0, reinstatement=1.0),), ((0.05, 3e6), (0.01, 9e6))
    program = Reinsurance(layers, events, 40_000)
    new = run.with_settings(modeled_cat={c: cat}, reinsurance={c: program})
    assert new.choices[f"catastrophe ratio/{c}"].value == Pick("none") and new.choices["catastrophe ratio/BI"].value == Pick("all years")
    i = new[f"indication/{c}"]
    prem, per = run[f"premium/{c}"], new.with_settings(method="pure premium")[f"indication/{c}"].pure_premium
    assert i.modeled_ratio * per.current_rate == pytest.approx(80_000 * 1.1 / 4_000)
    assert i.reinsurance_ratio * per.current_rate == pytest.approx(net_cost_of_reinsurance(layers, events).net_cost / 40_000)
    assert i.loss_ratio == pytest.approx(plain.loss_ratio - plain.cat_ratio + i.modeled_ratio + i.reinsurance_ratio)
    assert new["indication/BI"].indicated_change == run["indication/BI"].indicated_change and "earned_exposure" in prem
    # a target return becomes the profit provision, and a hand-entered one still wins
    t = TargetReturn(0.10, 0.5, 0.8, 0.04, 0.21, 0.21)
    earned = run.with_settings(target_return=t)
    assert earned["profit provision"].label == "target return"
    assert earned["profit provision"].value == pytest.approx((0.10 * 0.5 - 0.79 * 0.04 * 1.3) / 0.79)
    assert run.choose("profit provision", 0.03, "actuary").with_settings(target_return=t)["profit provision"].value == 0.03
    with pytest.raises(StepFailed, match="no alternative"):
        run.choose("profit provision", Pick("target return"), "actuary")["profit provision"]


def test_california_in_the_run(run, tmp_path):
    # the same trend period as the other method, so only the formula differs
    new = run.with_settings(method="california", california={c: Q for c in COVERAGES}, trend_period=year_fraction(run.settings.effective) - 2025 + 0.5)
    i = new["indication/PD"]
    assert i.permitted.minimum < i.permitted.maximum == pytest.approx(i.credibility_weighted_change)
    # unallocated expense is inside the efficiency standard, so losses leave it out
    same = {"development/PD": Pick("volume weighted, all years"), "loss trend/PD": run["trend/PD"].annual, "premium trend/PD": run["premium trend/PD"].annual}
    alike = new
    for k, v in same.items():
        alike = alike.choose(k, v, "test")
    assert alike["indication/PD"].exhibit.selected_loss_ratio * (1 + new["expenses/PD"].ulae) == pytest.approx(run["indication/PD"].exhibit.selected_loss_ratio)
    assert new.not_permitted == ()
    high = new.choose("filed change/PD", i.permitted.maximum + 0.01, "actuary")
    assert high.not_permitted == ("PD",)
    assert "OUTSIDE" in package(high).exhibit("Change, PD").footnotes[-1]
    assert new.choose("filed change/PD", Pick("lowest permitted"), "actuary").not_permitted == ()
    with pytest.raises(StepFailed, match="cannot be entered"):
        new.choose("complement/PD", 0.0, "actuary")["indication/PD"]
    with pytest.raises(ValueError, match="figures for BI"):
        run.with_settings(method="california")
    back = load_run(save_run(new, tmp_path))
    assert back.settings == new.settings and back.id == new.id


@pytest.mark.parametrize("changes", [dict(method="pure premium", modeled_cat={"Comp": ModeledCat({"1": {"fire": 9.0}}, {"1": 1.0})}, reinsurance={"Comp": Reinsurance((Layer("a", 1e6, 1e6, 9e4),), ((0.01, 2e6),), 5e4)},
                                          target_return=TargetReturn(0.1, 0.5, 0.8, 0.04)), dict(method="california", california={c: Q for c in COVERAGES})])
def test_exhibits_follow_the_method_and_their_formulas_hold(run, changes, tmp_path):
    new = run.with_settings(**changes)
    p = package(new)
    assert p.check().clean
    for c in COVERAGES:
        e = p.exhibit(f"Change, {c}")
        value = {r["n"]: next(r[k] for k in ("value", "dollars", "factor") if r.get(k) is not None) for r in e.rows}
        for r in e.rows:
            if r["how"]:
                words = r["how"]
                for n in sorted(value, key=len, reverse=True):
                    words = words.replace(n, f"[{value[n]!r}]")
                assert eval(words.replace("[", "(").replace("]", ")").replace(" x ", " * ")) == pytest.approx(value[r["n"]], abs=1e-9), (c, r["line"])
    folder = save_run(new, tmp_path)
    assert load_run(folder).settings == new.settings and replay(folder).same


def test_switching_method_gives_what_starting_with_it_gives(run):
    run["trend/PD"], run["ultimates/PD"]  # worked out under the first method, and kept
    switched = run.with_settings(method="california", california={c: Q for c in COVERAGES})
    fresh = FilingRun(switched.settings, run.tables, list(switched.choices.values()), current_plan=run.current_plan, book=run.book)
    for step in ("growth/PD", "trend/PD", "premium trend/PD", "ultimates/PD", "indication/PD"):
        assert switched.output_hashes()[step] == fresh.output_hashes()[step], step


def test_trends_are_tested_on_years_that_do_not_overlap(run):
    tests = run.trend_tests("PD")
    fitted = run["trend/PD"]
    for t in tests:
        by = {"frequency": fitted.frequency, "severity": fitted.severity, "pure premium": fitted.pure_premium}[t.measure]
        assert t.annual == pytest.approx(by[t.points])
        assert (t.p_value is None) == (t.years < 3)
        if t.p_value is not None:
            assert t.low < t.high and 0 <= t.p_value <= 1 and t.significant == (t.p_value < 0.05)
    assert any(t.years >= 3 for t in tests) and any(t.durbin_watson < 1.5 for t in tests)  # rolling points move together
    e = package(run).exhibit("Trend tests, PD")
    assert len(e.rows) == len(tests)


def test_inputs_that_do_not_belong_are_refused(run):
    for bad, words in ((dict(method="burning cost"), "unknown indication method"), (dict(modeled_cat={"Fire": ModeledCat({}, {})}), "not in this run")):
        with pytest.raises(ValueError, match=words):
            run.with_settings(**bad)
