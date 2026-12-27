"""CSAA's California personal auto class plans, and the worked example in its Exchange rate filing.

* CSAA General: SERFF WSUN-131996504 (2019) and WSUN-132386744 (2020-21).
* CSAA Insurance Exchange: WSUN-131996506 (2019) and WSUN-132188015 (2020-21),
  plus the example filed with rate filing WSUN-134058272 (2024).

Exhibit 10 prices four sample vehicles at current and at proposed rates. The
two companies calculate differently. The General keeps full precision, adds
the driving record to the class factor and rounds once, after the good driver
discount. The Exchange rounds to the cent after every factor, to the dollar at
the discount, and then adds a flat expense. Each later filing's current
rates are the earlier filing's proposed rates, so 25 of the 33 sheets differ.

The factors are read from the worksheets. These tests cover the order of
calculation, the arithmetic and the rounding, not looking factors up in the
manual or choosing the rated driver.
"""

import json
from pathlib import Path

import pytest

from ferguson_ratemaking.classification import loss_ratio_relativities
from ferguson_ratemaking.implementation import weighted_average
from ferguson_ratemaking.modeling.importer import import_model
from ferguson_ratemaking.plan import (
    DOLLAR, PENNY, Agg, Calculation, Const, Entity, Plan, Ref, Table, plus, rate, start, times,
)
from ferguson_ratemaking.trend import exponential_fit

DATA = json.loads((Path(__file__).parents[1] / "data" / "ca_csaa_class_plans.json").read_text())
SHEETS = DATA["worksheets"]


def plan_for(sheet: dict) -> Plan:
    covs = tuple(sheet["coverages"])
    lines = {label: factors for label, factors, _ in sheet["lines"]}
    tables, steps, group = [], [], []

    def line(label, make, **kw):
        found = {c: f for c, f in zip(covs, lines[label]) if f is not None}
        tables.append(Table.of(label, ["coverage"], found))
        return make(label, coverages=tuple(found), **kw)

    names = list(lines)
    if "Good Driver Discount?" in lines:  # CSAA General
        base, driver, experience, points, _ = names[:5]
        group = [Calculation("class", (line(driver, start), line(experience, times), line(points, plus), plus(-1.0, "less one")),
                             level="vehicle", by_coverage=True)]
        steps = [line(base, start), times(Ref("class"), "class")]
        steps += [line(n, times) for n in names[5:names.index("Good Driver Discount?")]]
        steps.append(times(Const(0.75 if lines["Good Driver Discount?"] == "Y" else 1.0), "good driver", round=DOLLAR))
    else:  # CSAA Insurance Exchange
        stop = names.index("Good Driver")
        steps = [line(names[0], start)] + [line(n, times, round=PENNY) for n in names[1:stop]]
        steps += [line("Good Driver", times, round=DOLLAR)] + [line(n, plus) for n in names[stop + 1:]]
    return Plan(
        "CSAA worksheet", tuple(tables),
        (
            *group,
            Calculation("coverage premium", tuple(steps), level="vehicle", by_coverage=True),
            Calculation("premium", (start(Agg("sum", "vehicle", Agg("sum", "coverage", Ref("coverage premium"))), "total"),)),
        ),
        premium="premium", coverage_premium="coverage premium", entities=(Entity("vehicle", "vehicles"),), coverages=covs,
    )


@pytest.mark.parametrize("name", SHEETS)
def test_worked_examples_line_by_line(name):
    sheet = SHEETS[name]
    plan = plan_for(sheet)
    assert plan.problems() == []
    got = rate(plan, {"vehicles": [{}]})
    for i, c in enumerate(sheet["coverages"]):
        running = {l.step: l.running for l in got.worksheet("coverage premium", "vehicle[1]", c)}
        for label, _, subtotals in sheet["lines"]:
            if label in running and subtotals[i] is not None:
                assert running[label] == pytest.approx(subtotals[i], abs=1e-9), (c, label)
        assert got.coverage_premium[c] == sheet["lines"][-1][2][i], c
    assert got.premium == sheet["total"]


@pytest.mark.parametrize("filing", DATA["revenue_neutral"])
def test_base_rates_that_offset_the_class_plan(filing):
    for c, (before, after, current, proposed) in DATA["revenue_neutral"][filing].items():
        plan = Plan("base rates", (Table.of("base rate", ["coverage"], {c: current}, decimals=2),), (), premium="",
                    base_tables=("base rate",))
        assert plan.scale_base(before / after).table("base rate").value(c) == proposed


@pytest.mark.parametrize("coverage", DATA["model_years"])
def test_model_year_factors(coverage):
    """Loss ratios, credibility, a curve through the indications, and the average change."""
    exhibit = DATA["model_years"][coverage]
    year, cars, premium, losses, claims, current, z, indicated, proposed = zip(*exhibit["rows"])
    assert list(year) == list(range(year[0], year[-1] + 1))
    got = loss_ratio_relativities([str(y) for y in year], premium, losses, claims, current, 1082, str(year[0]))
    assert [r.credibility for r in got.rows] == pytest.approx(z, abs=1e-12)
    assert [r.credibility_weighted for r in got.rows] == pytest.approx(indicated, rel=1e-12)
    curve = exponential_fit([r.credibility_weighted for r in got.rows], 1)
    selected = [round(curve.fitted(t), 2) for t in range(len(year))]
    assert selected == list(proposed)
    change = weighted_average(selected, cars) / weighted_average(current, cars) - 1
    assert change == pytest.approx(exhibit["change"], abs=1e-12)


CODES = {
    "COMP": {
        "BODY_STYLE_CD": ("Body Style Original", {"CG": "Van Cargo", "CP": "Coupe", "CV": "CONVERTIBLE", "HB": "HATCHBACK", "MH": "Motor Home",
                          "PK": "Pickup", "PV": "Van Passenger", "UT": "Sport Utility Vehicle", "WG": "Wagon", "SD": "Sedan & Others"}),
        "ENG_FUEL_CD": ("Engine Fuel Type Original", {"D": "Diesel", "G": "All Other"}),
        "SECUR_TYP_CD": ("No Security", {"N": "Yes", "B": "No"}),
    },
    "COLL": {
        "BODY_STYLE_CD": ("Body Style Original", {"CG": "Cargo Van", "CP": "Coupe", "CV": "Convertible", "HB": "Hatchback", "PK": "Pickup",
                          "PV": "Passanger Van", "UT": "SUV", "WG": "Wagon", "SD": "Sedans & Other"}),
    },
}


@pytest.mark.parametrize("coverage", CODES)
def test_symbol_model_coefficients_give_the_filed_factors(coverage):
    # the filing does not print the intercept; it does not affect relativities
    rows = [["Variable", "Level", "Estimate", "Std Error"], ["Intercept", "", 0.0, 0.0]] + [
        [v, level, b or 0.0, se or 0.0] for v, level, b, se in DATA["coefficients"][coverage]
    ]
    bases = {v: level for v, level, b, _ in DATA["coefficients"][coverage] if b is None}
    model = import_model(rows, family="tweedie", power=1.5, bases=bases)
    for code_field, (variable, levels) in CODES[coverage].items():
        got = {r.level: r.relativity for r in model.relativities(variable)}
        for code, level in levels.items():
            # coefficients are printed to four decimals
            assert got[level] == pytest.approx(DATA["factors"][coverage][code_field][code], rel=1e-4), level
