"""A plan rebuilt with the tools, and a new structure taken through the filing run."""
from datetime import date

import numpy as np
import pytest

from ferguson_ratemaking.exhibits.filing import package
from ferguson_ratemaking.plan import Draft, Table, add_factor
from ferguson_ratemaking.plan.book import rate_book
from ferguson_ratemaking.run.choices import Choice, Pick
from ferguson_ratemaking.run.factors import FactorStudy
from ferguson_ratemaking.run.filing import FilingRun, Settings
from ferguson_ratemaking.run.store import load_run, save_run

COVERAGES = ("BI", "PD", "MP", "UM", "Comp", "Coll")


def test_the_synthetic_carriers_manual_rebuilt_by_hand_prices_its_book_the_same(carrier):
    theirs = carrier["plan"]
    d = Draft("rebuilt", "CA", carried="has_{coverage}", round_each=2, round_premium=0).with_unit("vehicle", "vehicles")
    for c in COVERAGES:
        d = d.with_coverage(c, theirs.table(f"{c} base rate").rows[0][1])
    for step in (s for s in theirs.calculations[0].steps if s.op == "multiply" or s.label == "base rate"):
        t = theirs.table(step.value.table)
        if t.name.endswith("base rate"):
            continue
        k = t.keys[0].name
        seen = next((v.values for v in d.variables if v.name == k), ())
        d = d.with_variable(k, [*seen, *(c[0] for c, _ in t.rows if c[0] not in seen)])
    for step in (s for s in theirs.calculations[0].steps if s.op == "multiply" or s.label == "base rate"):
        t = theirs.table(step.value.table)
        if not t.name.endswith("base rate"):
            d = d.with_factor(t.keys[0].name, {**{v: 1.0 for v in d.variable(t.keys[0].name).values}, **{c[0]: v for c, v in t.rows}}, name=t.name, coverages=step.coverages)
    ours, now = rate_book(d.build(), carrier["book"]), rate_book(theirs, carrier["book"])
    assert ours.ok.all() and len(carrier["book"]) > 1000
    np.testing.assert_allclose(ours.premium, now.premium, atol=0.005)
    for c in COVERAGES:
        np.testing.assert_allclose(ours.coverage_premium[c], now.coverage_premium[c], atol=0.005)


def test_a_new_variable_goes_through_the_whole_filing(carrier, tmp_path):
    current = carrier["plan"]
    # business use has no effect on any premium today; Comp gets a factor for it in a table of its own
    extra = Table.of("Comp business", "business_use", {"No": 1.0, "Yes": 1.25}, decimals=3)
    new = add_factor(current, extra, after="Comp business_use", coverages=["Comp"])
    run = FilingRun(Settings(COVERAGES, date(2025, 12, 31), date(2026, 7, 1), years=3, loss_cap=100_000.0), carrier["tables"],
                    [Choice(f"filed change/{c}", 0.05, "actuary") for c in COVERAGES] + [Choice("loss trend/UM", 0.08, "actuary")], current_plan=current, book=carrier["book"], new_plan=new, clock=lambda: "t")
    plan, impact = run["proposed plan"]
    assert plan.table("Comp business") == extra and impact.change_by_coverage["Comp"] == pytest.approx(0.05, abs=0.004)
    p = package(run)
    assert p.check().clean and any("Comp business" in r for r in p.manual.rule_changes)
    assert set(p.manual.page("Comp business").page.rows[1].items()) >= {("mark", "(N)")}
    assert "rating rules" in p.impact.effects
    back = load_run(save_run(run, tmp_path))
    assert back.id == run.id and back.new_plan == new
    # the new table can be studied and selected like any other
    studied = run.with_studies([FactorStudy("Comp business", model="m")], {"m": _model()})
    assert studied["proposed plan"][0].table("Comp business").value("Yes") == pytest.approx(1.4)
    assert package(studied).check().clean
    assert run.with_new_plan(None)["proposed plan"][0].tables[0].name == current.tables[0].name
    with pytest.raises(ValueError, match="same coverages"):
        run.with_new_plan(Draft("x").with_coverage("BI", 1).build())


def _model():
    import math
    from ferguson_ratemaking.modeling.model import RatingModel
    from ferguson_ratemaking.modeling.terms import Factor
    return RatingModel("m", "poisson", 0.0, (Factor("business_use", ("No", "Yes"), "No"),), ((math.log(1.4),),))
