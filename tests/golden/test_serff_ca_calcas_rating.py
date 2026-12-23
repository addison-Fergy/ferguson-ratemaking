"""Golden test: California Casualty's rating manual priced as whole policies.

SERFF CALC-134242288 (CA private passenger auto, 2025). The plan is built from
the filed manual (Rev. 33, Tables 8-19) in the version 2 format: a policy with
vehicles and drivers, the manual's Rule 1 driver assignment, a driver class
subtotal, one rounding to the cent part way and one to the dollar at the end.
Exhibit 10's worked examples are the expected answers.

Every premium that can be checked matches to the dollar (22). The filing
contradicts itself on the rest:

* Example 2 BI prints $810; its own factors multiply to $952.
* Example 3 vehicle 1 prints the PD, MED, UM, CMP and COL band factors as 0
  beside non-zero premiums.
* Every single driver is given the *married* Table 10 factor. Example 3 says
  the son is the rated driver on the Ford; that follows from the manual's
  single factor, but not from the factor the worksheet prints.
"""
import json
from dataclasses import replace
from pathlib import Path

import pytest

from ferguson_ratemaking.plan import (
    ANY, DOLLAR, PENNY, Agg, Assignment, Attr, Band, Calculation, Const, Entity, IsLinked, Key, Look, Plan, Ref, Step,
    Table, all_of, dumps, eq, loads, not_, rate, start, times,
)

DATA = json.loads((Path(__file__).parent.parent / "data" / "ca_calcas_rating_2025.json").read_text())
COV = tuple(DATA["coverages"])
SHEETS = DATA["worksheets"]


def years(label: str) -> Band:
    if label == "<1":
        return Band(0, 0)
    if label == ">8":
        return Band(9, None)
    if label.endswith("+"):
        return Band(int(label[:-1]), None)
    lo, _, hi = label.partition("-")
    return Band(int(lo), int(hi or lo))


def by_coverage(rows, cell=lambda k: (k,)):
    """[(label, 7 factors)] -> {(coverage, *cells): factor}"""
    return {(c, *cell(k)): f for k, fs in rows for c, f in zip(COV, fs)}


def driver_table(name, number, attr, sections):
    """Tables 10-13: a section per driver status, a row per years licensed."""
    vals = {}
    for status, section in sections.items():
        rows = [(k, v) for k, v in DATA["manual"][number][section].items() if k not in ("Excess", "All other")]
        vals |= by_coverage(rows, lambda k: (status, years(k)))
        if "All other" in DATA["manual"][number][section]:
            vals |= by_coverage([(None, DATA["manual"][number][section]["All other"])], lambda k: (status, Band()))
    return Table.of(name, ["coverage", attr, Key("years_licensed", "range")], vals)


def points_table(name, number, field):
    rows = dict(DATA["manual"][number][""])
    extra = rows.pop("Each Add’l Point")
    return Table.of(name, ["coverage", Key("points", "interpolate", source=Attr(field, 0))],
                    by_coverage(rows.items(), lambda k: (int(k),)),
                    beyond_by=tuple((c, (1.0, a)) for c, a in zip(COV, extra)))


def worksheet_table(name, line, attr, cells):
    """Factors the manual keys on symbols or ZIP bands, read off the worksheets instead."""
    vals = {}
    for sheet, cell in cells.items():
        for c, f in zip(COV, SHEETS[sheet]["factors"].get(line, [None] * 7)):
            if f:  # Example 3 vehicle 1's zeros are left out: there is no such factor
                assert vals.setdefault((c, cell), f) == f, "the same key must have one factor"
    return Table.of(name, ["coverage", attr], vals)


CAR = {"Example 1": "Escort", "Example 2": "Accord", "Example 3 vehicle 1": "Explorer",
       "Example 3 vehicle 2": "Prius", "Example 4": "Harley"}
ZIP = {"Example 1": 90036, "Example 2": 92612, "Example 3 vehicle 1": 94605, "Example 3 vehicle 2": 94605,
       "Example 4": 95826}
SIMPLE = {s: DATA["manual"][s][""] for s in ("15", "16", "17", "19")}

TABLES = (
    worksheet_table("base rate", "Base Rate", "program", {s: "teachers" for s in SHEETS}),
    worksheet_table("limit", "Increased Limit Factor", "limits", {**{s: "100/300" for s in SHEETS}, "Example 1": "30/60"}),
    worksheet_table("symbol / deductible", "Symbol / Deductible Factor", "model", {s: m for s, m in CAR.items() if m != "Harley"}),
    worksheet_table("motorcycle deductible", "Deductible Factor", "model", {"Example 4": "Harley"}),
    worksheet_table("model year", "Model Year Factor", "model_year",
                    {s: 2008 for s in ("Example 2", "Example 3 vehicle 1", "Example 3 vehicle 2")} | {"Example 4": 2004}),
    worksheet_table("vehicle type", "Vehicle Type Factor", "model", {"Example 4": "Harley"}),
    Table.of("years licensed", ["coverage", Key("years_licensed", "range")],
             by_coverage([(k, v) for k, v in DATA["manual"]["8"][""].items() if k != "Excess"], lambda k: (years(k),))),
    driver_table("marital status", "10", "marital", {"single": "SINGLE", "married": "MARRIED"}),
    driver_table("good student", "11", "good_student", {True: "SINGLE DRIVER GSD", False: "ALL OTHER"}),
    driver_table("driver training", "12", "driver_training", {True: "DTD", False: "Non-DTD", ANY: "ALL OTHER"}),
    driver_table("occasional", "13", "occasional", {True: "OCCASIONAL", False: "PRINCIPAL", ANY: "ALL OTHER"}),
    worksheet_table("gold star", "Gold Star Driver Factor", "gold_star", {s: "platinum" for s in SHEETS}),
    points_table("rated driver safety", "14A", "rated_driver.points"),
    points_table("secondary driver safety", "14B", "secondary_driver.points"),
    worksheet_table("safe driving", "Safe Driving Factor", "safe_driving_class",
                    {"Example 1": "B", "Example 3 vehicle 2": "B", "Example 2": "A", "Example 4": "A"}),
    Table.of("usage", ["coverage", "usage"], by_coverage(SIMPLE["15"].items())),
    Table.of("mileage", ["coverage", Key("annual_miles", "range", closed="left")],
             by_coverage(SIMPLE["16"].items(), lambda k: (Band(25000, None) if k.endswith("+") else Band(int(k), int(k) + 1000),))),
    worksheet_table("LPMP", "Liability and PIP/MED PAY Vehicle Rating Factor", "model", {s: m for s, m in CAR.items()}),
    Table.of("single / multi car", ["coverage", Key("multi_car", source=Attr("multi_car"))],
             by_coverage(SIMPLE["17"].items(), lambda k: (k == "Multi-Car",))),
    worksheet_table("drivers x vehicles", "Number of Drivers and Number of Vehicles Factor", "household",
                    {"Example 1": "1x1", "Example 2": "1x1", "Example 3 vehicle 1": "3x2"}),
    Table.of("persistency", ["coverage", "years_with_company"], by_coverage([("0", SIMPLE["19"]["0"])], lambda k: (0,))),
    worksheet_table("band", "Freq/Sev Band Factor", "zip", ZIP),
)
CAR_ONLY = eq(Attr("type"), "auto")
LIABILITY, DAMAGE = ("BI", "PD", "MED"), ("CMP", "COL")

PLAN = Plan(
    "California Casualty private passenger auto, 2025", TABLES,
    (
        Calculation("driver class", (
            start("years licensed", "years licensed"), times("marital status"), times("good student"),
            times("driver training"), times("occasional"),
        ), level="driver", by_coverage=True),
        # Rule 1: of the drivers assigned to the vehicle, rate the one with the highest BI factor
        Assignment("rated_driver", "vehicle", "driver",
                   Ref("driver class", "BI") * Look("rated driver safety", (Const("BI"), Attr("points"))),
                   eligible=eq(Attr("assigned_vehicle"), Attr("vehicle_id"))),
        Assignment("secondary_driver", "vehicle", "driver",
                   Ref("driver class", "BI") * Look("rated driver safety", (Const("BI"), Attr("points"))),
                   eligible=all_of(eq(Attr("assigned_vehicle"), Attr("vehicle_id")), not_(IsLinked("rated_driver")))),
        Calculation("coverage premium", (
            start("base rate"),
            times("limit", coverages=("BI", "PD", "MED", "UM")),
            times("symbol / deductible", when=CAR_ONLY, coverages=DAMAGE),
            times("motorcycle deductible", when=not_(CAR_ONLY), coverages=DAMAGE),
            times("model year", coverages=DAMAGE),
            times("vehicle type", when=not_(CAR_ONLY)),
            Step("round to the cent", "multiply", Const(1.0), round=PENNY),
            times(Ref("rated_driver.driver class"), "driver class"),
            times("gold star"),
            times("rated driver safety"),
            times("secondary driver safety"),
            times("safe driving", coverages=("BI", "PD", "COL")),
            times("usage"),
            times("mileage"),
            times("LPMP", when=CAR_ONLY, coverages=LIABILITY),
            times("single / multi car", when=CAR_ONLY),
            times("drivers x vehicles", when=CAR_ONLY),
            times("persistency", when=CAR_ONLY),
            times("band"),
            times(0.8, "good driver discount", when=Attr("rated_driver.good_driver")),
            Step("round to the dollar", "multiply", Const(1.0), round=DOLLAR),
        ), level="vehicle", by_coverage=True, when=Attr("has_{coverage}", False)),
        Calculation("vehicle premium", (start(Agg("sum", "coverage", Ref("coverage premium")), "sum of coverages"),),
                    level="vehicle"),
        Calculation("policy premium", (
            start(Agg("sum", "vehicle", Ref("vehicle premium")), "sum of vehicles"),
            Step("minimum policy premium (Rule 2)", "at_least", Const(75.0)),
        )),
    ),
    premium="policy premium", coverage_premium="coverage premium",
    entities=(Entity("vehicle", "vehicles"), Entity("driver", "drivers")), coverages=COV, base_tables=("base rate",),
    state="CA", line="personal auto",
)


def driver(car, lic, marital, points=0, occasional=False, good=True):
    return dict(assigned_vehicle=car, years_licensed=lic, marital=marital, points=points, occasional=occasional,
                good_driver=good, good_student=False, driver_training=False, gold_star="platinum")


def vehicle(sheet, usage, miles, coverages=("BI", "PD", "MED", "UM", "CMP", "COL"), kind="auto", year=2008, safe="B"):
    return dict(vehicle_id=CAR[sheet], model=CAR[sheet], type=kind, model_year=year, usage=usage, annual_miles=miles,
                safe_driving_class=safe, **{f"has_{c}": True for c in coverages})


def policy(sheet, vehicles, drivers, household="1x1", limits="100/300"):
    return dict(program="teachers", limits=limits, zip=ZIP[sheet], multi_car=len(vehicles) > 1, household=household,
                years_with_company=0, gold_star="platinum", vehicles=vehicles, drivers=drivers)


# "married" for every driver, as the worksheets print it (see the module docstring)
EXAMPLES = {
    "Example 1": policy("Example 1", [vehicle("Example 1", "Short Commute", 15_000, ("BI", "PD", "MED", "UM"), year=2001)],
                        [driver("Escort", 2, "married", points=5, good=False)], limits="30/60"),
    "Example 2": policy("Example 2", [vehicle("Example 2", "Long Commute", 16_000, safe="A")], [driver("Accord", 22, "married")]),
    "Example 4": policy("Example 4", [vehicle("Example 4", "Pleasure", 12_000, ("BI", "PD", "UM", "CMP", "COL"), "motorcycle",
                                              2004, "A")], [driver("Harley", 15, "married")]),
}


@pytest.mark.parametrize("sheet", EXAMPLES)
def test_worked_examples_to_the_dollar(sheet):
    rated = rate(PLAN, EXAMPLES[sheet])
    printed = dict(zip(COV, SHEETS[sheet]["premium"]))
    for c in COV:
        if EXAMPLES[sheet]["vehicles"][0].get(f"has_{c}") and (sheet, c) != ("Example 2", "BI"):
            assert rated.coverage_premium[c] == printed[c], c


def test_example_2_bi_contradicts_its_own_factors():
    assert rate(PLAN, EXAMPLES["Example 2"]).coverage_premium["BI"] == 952.0
    assert SHEETS["Example 2"]["premium"][0] == 810


FAMILY = [driver("Explorer", 26, "married", points=3), driver("Prius", 28, "married", points=3),
          driver("Explorer", 1, "single", occasional=True, good=False)]


def test_example_3_assigns_drivers_and_prices_the_prius():
    cars = [vehicle("Example 3 vehicle 1", "Pleasure", 12_000, ("BI",)), vehicle("Example 3 vehicle 2", "Short Commute", 20_000)]
    rated = rate(PLAN, policy("Example 3 vehicle 2", cars, FAMILY, household="3x2"))
    assert rated.links["vehicle[1]", "rated_driver"] == "driver[3]"  # the son, as the filing says
    assert rated.links["vehicle[1]", "secondary_driver"] == "driver[1]"
    assert rated.links["vehicle[2]", "rated_driver"] == "driver[2]"
    assert rated.links["vehicle[2]", "secondary_driver"] is None
    prius = [rated.results["vehicle[2]", "coverage premium", c] for c in COV]
    assert prius == [p or 0 for p in SHEETS["Example 3 vehicle 2"]["premium"]]
    assert sum(prius) == SHEETS["Example 3 vehicle 2"]["total"] == 4823


def test_example_3_explorer_uses_the_married_factor_for_a_single_son():
    """With the factor the worksheet prints, BI matches, but the mother would outrank the son."""
    cars = [vehicle("Example 3 vehicle 1", "Pleasure", 12_000, ("BI",))]
    son = driver("Explorer", 1, "married", occasional=True, good=False)
    book = policy("Example 3 vehicle 1", cars, [FAMILY[0], son], household="3x2") | {"multi_car": True}
    assert rate(PLAN, book).links["vehicle[1]", "rated_driver"] == "driver[1]"
    forced = replace(PLAN, calculations=tuple(
        replace(c, method="given", score=eq(Attr("occasional"), True)) if isinstance(c, Assignment)
        and c.link == "rated_driver" else c for c in PLAN.calculations))
    assert rate(forced, book).coverage_premium["BI"] == SHEETS["Example 3 vehicle 1"]["premium"][0] == 1863


def test_plan_is_sound_and_survives_save_and_load():
    assert PLAN.problems() == []
    again = loads(dumps(PLAN))
    assert again == PLAN
    assert rate(again, EXAMPLES["Example 1"]) == rate(PLAN, EXAMPLES["Example 1"])


def test_points_past_the_table_add_the_filed_amount_per_point():
    t = PLAN.table("rated driver safety")
    assert t.value("BI", 18) == 8.453 and t.value("BI", 20) == pytest.approx(8.453 + 2 * 0.421)
    assert t.value("CMP", 20) == pytest.approx(6.834 + 2 * 0.422)
