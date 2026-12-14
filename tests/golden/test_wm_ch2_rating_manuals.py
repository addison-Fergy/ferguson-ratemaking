"""Golden tests: W&M Basic Ratemaking 5th ed., chapter 2 rating manual examples.

The three worked premiums (homeowners $501, medical malpractice $282, workers
compensation $5,782) rebuilt from the manual tables with the structured
rating plan and rater. Each manual rounds to the penny after every step and
to the dollar at the end.
"""
import pytest

from ferguson_ratemaking.rating_plan import (
    Add, Base, ClassRated, Constant, Interpolated, Lookup, Minimum, Multiply, OneMinus,
    RatingPlan, ScheduleMod, rate_book, tie_out,
)

AOI_TABLE = [(80, .56), (95, .63), (110, .69), (125, .75), (140, .81), (155, .86), (170, .91), (185, .96),
             (200, 1.00), (215, 1.04), (230, 1.08), (245, 1.12), (260, 1.16), (275, 1.20), (290, 1.24),
             (305, 1.28), (320, 1.32), (335, 1.36), (350, 1.39), (365, 1.42), (380, 1.45), (395, 1.48),
             (410, 1.51), (425, 1.54), (440, 1.57), (455, 1.60), (470, 1.63), (485, 1.66), (500, 1.69)]
PC_FRAME = {1: 1.00, 2: 1.00, 3: 1.00, 4: 1.00, 5: 1.05, 6: 1.10, 7: 1.15, 8: 1.25, 9: 2.10, 10: 2.30}
PC_MASONRY = {1: .90, 2: .90, 3: .90, 4: .90, 5: 1.00, 6: 1.05, 7: 1.10, 8: 1.15, 9: 1.75, 10: 1.90}

AOI = Interpolated("AOI", "aoi", tuple((x * 1000.0, y) for x, y in AOI_TABLE), beyond=(15_000.0, 0.03), decimals=2)

HOMEOWNERS = RatingPlan("WGIC homeowners (W&M Tables 2.3-2.12)", (
    Base(Constant("base rate", 500.0)),
    Multiply(AOI),
    Multiply(Lookup("territory", ("territory",), {1: .80, 2: .90, 3: 1.00, 4: 1.10, 5: 1.15})),
    Multiply(Lookup("protection class / construction", ("protection_class", "construction"),
                    {**{(k, "frame"): v for k, v in PC_FRAME.items()},
                     **{(k, "masonry"): v for k, v in PC_MASONRY.items()}})),
    Multiply(Lookup("underwriting tier", ("tier",), {"A": .80, "B": .95, "C": 1.00, "D": 1.45})),
    Multiply(Lookup("deductible", ("deductible",), {250: 1.00, 500: .95, 1000: .85, 5000: .70})),
    OneMinus((Lookup("new home", ("new_home",), {True: .20, False: 0.0}),
              Lookup("claims-free", ("claims_free",), {True: .10, False: 0.0})), name="new home / claims-free"),
    OneMinus((Lookup("multi-policy", ("multi_policy",), {True: .07, False: 0.0}),), name="multi-policy"),
    Add(Lookup("increased jewelry", ("jewelry_limit",), {2_500: 0.0, 5_000: 35.0, 10_000: 60.0})),
    Add(Lookup("increased liability/medical", ("liability_limit",), {"100K/500": 0.0, "300K/1K": 25.0, "500K/2.5K": 45.0})),
    Add(Constant("policy fee", 50.0)),
))

HO_QUOTE = dict(aoi=215_000, territory=4, protection_class=7, construction="frame", tier="C", deductible=1000,
                new_home=True, claims_free=True, multi_policy=False, jewelry_limit=5_000, liability_limit="300K/1K")


def test_table_2_13_homeowners_premium():
    rated = HOMEOWNERS.rate(HO_QUOTE)
    assert [l.value for l in rated.lines[1:6]] == [1.04, 1.10, 1.15, 1.00, 0.85]
    assert rated.lines[6].value == pytest.approx(0.70)
    assert rated.lines[6].premium == 391.39  # $559.13 x 0.70 = 391.391, rounded to the penny
    assert rated.premium == 501.0
    assert rated.variable_premium == 391.39


def test_table_2_4_interpolation_and_extension():
    assert AOI({"aoi": 432_500}) == 1.56  # halfway between $425K (1.54) and $440K (1.57), rounded
    assert AOI({"aoi": 530_000}) == 1.75  # $500K 1.69 + two additional $15K x 0.03
    with pytest.raises(ValueError):
        AOI({"aoi": 50_000})


MEDMAL = RatingPlan("WGIC nurses professional liability (W&M Tables 2.14-2.21)", (
    Base(Lookup("base rate", ("employment",), {"employed": 2_500.0, "self-employed": 3_000.0})),
    Multiply(Lookup("specialty", ("specialty",), {"psychiatric": .80, "family practice": 1.00, "pediatrics": 1.10,
                                                  "obstetrics": 1.30, "other": 1.05})),
    Multiply(Lookup("part-time", ("part_time",), {False: 1.00, True: 0.50})),
    Multiply(Lookup("territory", ("territory",), {1: .80, 2: 1.00, 3: 1.25, 4: 1.50})),
    OneMinus((Lookup("claims-free", ("claims_free",), {True: .15, False: 0.0}),), name="claims-free"),
    ScheduleMod("schedule_mods", 0.25),
    Multiply(Lookup("limit", ("limit",), {"100K/300K": .60, "500K/1M": .80, "1M/3M": 1.00, "2M/4M": 1.15})),
    OneMinus((Lookup("deductible credit", ("deductible",), {0: 0.0, 1_000: .05, 5_000: .08}),), name="deductible"),
    Multiply(Lookup("claims-made", ("cm_year",), {1: .200, 2: .400, 3: .800, 4: .900, 5: .950, 6: .975, 7: 1.0})),
    OneMinus((Lookup("group credit", ("group_size",), {1: 0.0, **{n: .05 for n in range(2, 15)}}, default=.10),),
             name="group credit"),
    Minimum(Constant("minimum premium", 100.0)),
))


def test_table_2_22_medical_malpractice_premium():
    nurse = dict(employment="employed", specialty="psychiatric", part_time=True, territory=3, claims_free=False,
                 schedule_mods=[0.0, 0.25, 0.25], limit="1M/3M", deductible=1_000, cm_year=1, group_size=6)
    rated = MEDMAL.rate(nurse)
    assert rated.lines[5].value == 1.25  # 0% + 25% + 25% debits, capped at 25%
    assert rated.premium == 282.0
    assert 6_500 + rated.premium == 6_782  # added to the existing five-nurse policy


def test_medical_malpractice_minimum_premium_binds():
    tiny = dict(employment="employed", specialty="psychiatric", part_time=True, territory=1, claims_free=True,
                schedule_mods=[-0.25], limit="100K/300K", deductible=5_000, cm_year=1, group_size=20)
    assert MEDMAL.premium(tiny) == 100.0


WORKERS_COMP = RatingPlan("WGIC workers compensation (W&M Tables 2.23-2.29)", (
    ClassRated({"8810": 0.49, "8825": 2.77, "8824": 3.99, "8826": 3.79}),
    ScheduleMod("schedule_mods", 0.25),
    OneMinus((Lookup("drug screening", ("drug_screening",), {True: .05, False: 0.0}),), name="drug screening"),
    OneMinus((Lookup("employee assistance", ("eap",), {True: .10, False: 0.0}),), name="EAP"),
    OneMinus((Lookup("return to work", ("rtw",), {True: .05, False: 0.0}),), name="return to work"),
    Add(Constant("expense constant", 150.0)),
    Minimum(Constant("minimum premium", 1_500.0)),
))


def test_tables_2_27_to_2_29_workers_comp_premium():
    center = dict(payroll={"8810": 35_000, "8825": 75_000, "8824": 100_000, "8826": 25_000},
                  schedule_mods=[-0.10, 0.0, 0.0, -0.025, -0.05, 0.0], drug_screening=True, eap=False, rtw=False)
    rated = WORKERS_COMP.rate(center)
    assert rated.lines[0].premium == 7_186.50
    assert rated.lines[1].value == pytest.approx(0.825)
    assert rated.premium == 5_782.0


def test_tie_out_on_a_listing():
    quotes = [HO_QUOTE, {**HO_QUOTE, "territory": 2, "deductible": 500}, {**HO_QUOTE, "aoi": 300_000}]
    rated = rate_book(HOMEOWNERS, quotes)
    assert tie_out(rated, rated).passed
    off_by_two = [rated[0] + 2.0, *rated[1:]]
    t = tie_out(rated, off_by_two)
    assert not t.passed and t.share_within == pytest.approx(2 / 3)
    assert t.worst[0] == (0, -2.0)
    # 99% of 100 policies within $1 and total within 0.1%: one $1.50 miss passes.
    book = [500.0] * 100
    assert tie_out(book, [501.5, *book[1:]]).passed
