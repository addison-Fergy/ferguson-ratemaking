"""Golden test: the Safeway rating manual's sample worksheet (SERFF PERR-133597619, last page).

One plan rounds to the dollar, the penny and the dollar again, and adds groups
of factors before multiplying. Version 1 had one rounding rule per plan and
gave $970 a year for the vehicle; the filing shows $966 (336 + 64 + 566).

The comprehensive base prints as $2, but the printed raw premium only follows
from 1.85, i.e. the base rounded to the cent.
"""
import pytest

from ferguson_ratemaking.plan import (
    DOLLAR, PENNY, Agg, Attr, Calculation, Entity, Key, Look, Plan, Ref, Rounding, Step, Table, dumps, loads, plus,
    rate, start, times,
)

COV = ("BIPD", "CP", "CL")


def t(name, *vals, keys=("coverage",)):
    return Table.of(name, list(keys), dict(zip(COV, vals)))


PLAN = Plan(
    "Safeway CA personal auto (sample vehicle)",
    (
        t("base rate", 66.57, 1.420, 43.800), t("frequency band", .900, 1.415, .780), t("severity band", .920, .920, .970),
        t("multicar", .810, .865, .820), t("symbol", 1.0, 8.562, 3.261), t("model year", 1.350, 1.452, 1.452),
        t("deductible", 1.0, .920, .920), t("passive restraint", -.010, -.070, .010), t("anti lock", -.025, -.150, -.030),
        t("anti theft", 0.0, -.080, 0.0), t("car type", -.020, -.010, .020), t("driver experience", -.143, -.140, -.096),
        t("marital status", -.051, -.060, -.040), t("safety record", -.095, -.150, -.200),
        t("academic", -.010, -.010, -.015), t("mileage", 1.685, 2.100, 1.605), t("usage", 1.210, 1.031, 1.250),
        t("good driver", .954, .962, .960),
        Table.of("expense fee", Key("good_driver"), {True: 20.0, False: 25.0}),
    ),
    (
        Calculation("total base rate", (
            start("base rate"), times("frequency band"), times("severity band", round=DOLLAR, coverages=("BIPD", "CL")),
            times("severity band", round=PENNY, coverages=("CP",)),
        ), level="vehicle", by_coverage=True),
        Calculation("vehicle factor", (
            start(1.0, "constant"), plus("passive restraint"), plus("anti lock"), plus("anti theft"), plus("car type"),
        ), level="vehicle", by_coverage=True),
        Calculation("driver factor 1", (
            start(1.0, "constant"), plus("driver experience"), plus("marital status"), plus("safety record"), plus("academic"),
        ), level="vehicle", by_coverage=True),
        Calculation("driver factor 2", (start(1.0, "constant"), plus("mileage"), plus("usage")), level="vehicle", by_coverage=True),
        Calculation("coverage premium", (
            start(Ref("total base rate"), "total base rate"), times("multicar"), times("symbol"), times("model year"),
            times("deductible", round=PENNY, save_as="raw premium"),
            times(Ref("vehicle factor"), "vehicle factor", round=PENNY),
            times(Ref("driver factor 1") * Ref("driver factor 2"), "driver factors", round=PENNY),
            times("good driver", round=DOLLAR),
            plus("expense fee", coverages=("BIPD",), round=DOLLAR),
            times(Attr("terms_per_year"), "annual multiplier", round=DOLLAR),
        ), level="vehicle", by_coverage=True),
        Calculation("premium", (start(Agg("sum", "vehicle", Agg("sum", "coverage", Ref("coverage premium"))), "total"),)),
    ),
    premium="premium", coverage_premium="coverage premium", entities=(Entity("vehicle", "vehicles"),), coverages=COV,
    base_tables=("base rate",),
)
POLICY = {"terms_per_year": 2, "vehicles": [{"good_driver": True}]}


def test_worksheet_to_the_dollar():
    assert PLAN.problems() == []
    r = rate(PLAN, POLICY)
    running = {c: {l.step: l.running for l in r.worksheet("coverage premium", "vehicle[1]", c)} for c in COV}
    assert [running[c]["total base rate"] for c in COV] == [55, 1.85, 33]
    assert [running[c]["deductible"] for c in COV] == [60.14, 18.30, 117.88]
    assert [running[c]["vehicle factor"] for c in COV] == pytest.approx([56.83, 12.63, 117.88])
    assert [running[c]["driver factors"] for c in COV] == [155.17, 33.39, 294.92]
    assert [running[c]["good driver"] for c in COV] == [148, 32, 283]
    assert r.coverage_premium == {"BIPD": 336, "CP": 64, "CL": 566}
    assert r.premium == 966
    assert rate(loads(dumps(PLAN)), POLICY) == r
