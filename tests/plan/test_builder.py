"""Plans built from scratch: the gaps they name, and the premiums they give."""
import random
from decimal import ROUND_HALF_UP, Decimal

import pytest

from ferguson_ratemaking.plan import (
    TEMPLATES, Attr, Band, Draft, DraftError, Key, Table, add_factor, drop_factor, eq, gt, loads, dumps, rate,
)
from ferguson_ratemaking.plan.builder import band

YEARS = {"0-2": 1.8, "3-9": 1.2, "10+": 1.0}
BI = {"clean": 1.0, "accident": 1.45}
PD = {"clean": 1.0, "accident": 1.25}


def auto():
    return (Draft("Auto", "CA", "personal auto", carried="has_{coverage}").with_unit("vehicle", "vehicles")
            .with_coverage("BI", 310.5).with_coverage("PD", 240)
            .with_rated_person("driver", "drivers", link="rated_driver", by="years")
            .with_variable("years", low=0, high=70, whole=True, on="driver", field="years_licensed")
            .with_variable("record", ["clean", "accident"], on="driver")
            .with_variable("miles", low=0, high=50_000)
            .with_variable("zone", ["A", "B"], on="policy")
            .with_variable("symbol", [1, 2])
            .with_factor("years", YEARS)
            .with_factor("record", {"BI": BI, "PD": PD}, by_coverage=True)
            .with_factor("miles", {0: 0.8, 10_000: 1.0, 50_000: 1.6}, curve=True)
            .with_factor(["zone", "symbol"], {("A", 1): 1.0, ("A", 2): 1.1, ("B", 1): 1.3, ("B", 2): 1.5}, name="where and what", coverages=["PD"])
            .with_charge("young fleet", percent=0.05, when=gt(Attr("miles"), 20_000), coverages=["BI"])
            .with_charge("glass", amount=12.5, coverages=["PD"])
            .with_minimum(100, name="coverage minimum", per="coverage")
            .with_charge("policy fee", amount=25, per="policy")
            .with_charge("paperless", percent=-0.03, when=eq(Attr("paperless"), True), per="policy")
            .with_minimum(500))


def cents(x):
    return float(Decimal(repr(round(x, 9))).quantize(Decimal("0.01"), ROUND_HALF_UP))


def by_hand(p):
    """The same algorithm written out in plain Python."""
    years = lambda y: 1.8 if y <= 2 else 1.2 if y <= 9 else 1.0
    total = 0.0
    for v in p["vehicles"]:
        d = max(p["drivers"], key=lambda d: years(d["years_licensed"]))
        m = v["miles"]
        curve = 0.8 + 0.2 * m / 10_000 if m <= 10_000 else 1.0 + 0.6 * (m - 10_000) / 40_000
        if v["has_BI"]:
            x = 310.5 * years(d["years_licensed"]) * BI[d["record"]] * curve * (1.05 if m > 20_000 else 1)
            total += cents(max(x, 100))
        if v["has_PD"]:
            x = 240 * years(d["years_licensed"]) * PD[d["record"]] * curve
            x *= {("A", 1): 1.0, ("A", 2): 1.1, ("B", 1): 1.3, ("B", 2): 1.5}[p["zone"], v["symbol"]]
            total += cents(max(x + 12.5, 100))
    total = cents(total + 25)
    if p["paperless"]:
        total = cents(total * 0.97)
    return max(total, 500)


def policies(n):
    r = random.Random(5)
    return [{"policy_id": i, "zone": r.choice("AB"), "paperless": r.random() < 0.4,
             "vehicles": [{"miles": r.randrange(0, 50_001), "symbol": r.choice([1, 2]), "has_BI": r.random() < 0.9, "has_PD": r.random() < 0.8} for _ in range(r.randint(1, 3))],
             "drivers": [{"years_licensed": r.randrange(0, 71), "record": r.choice(["clean", "accident"])} for _ in range(r.randint(1, 3))]} for i in range(n)]


def test_a_plan_built_from_scratch_prices_a_book_correctly():
    pytest.importorskip("numpy")
    from ferguson_ratemaking.plan.book import rate_book
    d = auto()
    assert d.problems() == []
    plan = d.build()
    book = policies(400)
    out = rate_book(plan, book)
    assert out.ok.all() and loads(dumps(plan)) == plan
    for p, x in zip(book, out.premium):
        assert x == pytest.approx(by_hand(p), abs=0.0101 if p["paperless"] else 0.005), p
    assert rate(plan, book[0]).premium == pytest.approx(out.premium[0])


def test_every_gap_is_named():
    d = (Draft("Home").with_variable("territory", []).with_variable("age", low=16, high=80, whole=True).with_variable("amount", low=0, high=500).with_variable("spare", ["x"])
         .with_coverage("fire"))
    text = lambda d: [str(p) for p in d.problems() if p.blocking]
    assert text(d) == ["fire: has no base rate", "territory: has no values yet"]
    assert [str(p) for p in Draft("x").problems()] == ["coverages: there are none yet"]
    d = d.with_coverage("fire", 500).with_variable("territory", ["1", "2", "3"])
    d = d.with_factor("age", {"16-20": 1.5, "26-29": 1.2, "30-70": 1.0}).with_factor("territory", {"1": 1.0, "2": None}).with_factor("amount", {"0-100": 1.0, "150-500": 1.4})
    assert text(d) == ["age: there is no factor for age 21-25, 71-80", "territory: 1 of 2 factors are not filled in (2)", "territory: there is no factor for territory 3",
                       "amount: there is no factor for amount 100, amount 125, amount 500"]
    with pytest.raises(DraftError, match="not finished, 4 to do: age: there is no factor"):
        d.build()
    d = d.with_factor("age", {"16-25": 1.5, "25-80": 1.0})
    assert "bands 16-25 and 25-80 overlap" in text(d)[0]
    d = d.with_factor("age", {"16-24": 1.5, "25+": 1.0}).set_factor("territory", "2", 1.1).set_factor("territory", "3", 0.9).with_factor("amount", {"0-250": 0.9, "250+": 1.4})
    assert text(d) == [] and d.build()
    assert {p.where: p.message for p in d.problems()} == {"spare": "is not used by any factor table", "amount": "no row is at 1.00, so the base rate is not any risk's own rate"}
    # a value added later opens a gap again, and one taken away leaves a row behind
    assert text(d.with_variable("territory", ["1", "2", "3", "4"])) == ["territory: there is no factor for territory 4"]
    assert text(d.with_variable("territory", ["1", "2"])) == ["territory: has a row for 3, which is not one of the variable's values"]


def test_gaps_are_found_in_each_coverage_and_each_combination():
    d = Draft("p").with_coverage("BI", 1).with_coverage("PD", 1).with_variable("a", ["x", "y"]).with_variable("b", ["m", "n"])
    e = d.with_factor("a", {"BI": {"x": 1.0, "y": 1.2}, "PD": {"x": 1.0}}, by_coverage=True)
    assert [str(p) for p in e.problems() if p.blocking] == ["a: for PD, there is no factor for a y"]
    e = d.with_factor(["a", "b"], {("x", "m"): 1.0, ("*", "n"): 1.1})
    assert [str(p) for p in e.problems() if p.blocking] == ["a x b: there is no factor for a y and b m"]


def test_what_makes_no_sense_is_refused_at_once():
    d = Draft("p").with_coverage("BI", 100).with_variable("zone", ["A", "B"]).with_variable("age", low=0, high=99, whole=True).with_variable("value", low=0, high=9.5)
    for bad, words in [
        (lambda: d.with_factor("region", {"A": 1}), "no variable called 'region'; there is zone, age, value"),
        (lambda: d.with_factor("zone", {"C": 1}), "zone has no value 'C'; it has A, B"),
        (lambda: d.with_factor("zone", {"A": 0}), "factor for A must be a number above 0"),
        (lambda: d.with_factor("zone", {"A": "1.2"}), "must be a number"),
        (lambda: d.with_factor("age", {"young": 1}), "'young' is not a band"),
        (lambda: d.with_factor("age"), "list the bands"),
        (lambda: d.with_factor("value", {"up to 5": 1}), "write 'under 5'"),
        (lambda: d.with_factor("zone", {"A": 1}, coverages=["PD"]), "no coverage called 'PD'"),
        (lambda: d.with_factor(["zone", "age"], {"A": 1}), "the table is by zone and age"),
        (lambda: d.with_factor("zone", {"A": 1}, curve=True), "exactly one number"),
        (lambda: d.with_coverage("PD", 0), "more than 0"),
        (lambda: d.with_variable("zone", ["A", "A"]), "twice"),
        (lambda: d.with_variable("x", low=5, high=1), "lowest and a highest"),
        (lambda: d.with_variable("x", ["1"], on="vehicle"), "the policy has policy"),
        (lambda: d.with_charge("fee"), "an amount or a percentage"),
        (lambda: d.with_charge("fee", amount=5, coverages=["BI"], per="policy"), "has no coverages"),
        (lambda: d.with_factor("zone", {"A": 1}).without("zone").without("zone").without("zone"), "nothing called 'zone'"),
        (lambda: d.with_factor("zone", {"A": 1}, name="z").without("zone"), "used by z"),
    ]:
        with pytest.raises(DraftError, match=words.replace("(", r"\(")):
            bad()
    # a condition on something the plan does not have
    assert any("no table called" in str(p) for p in d.with_charge("odd", amount=1, when=eq(__import__("ferguson_ratemaking.plan", fromlist=["Look"]).Look("nowhere"), 1)).problems())


def test_bands_read_as_people_write_them():
    assert band("16-20", True) == Band(16, 20) and band("$1,000-2,500") == Band(1000, 2500) and band("65+") == Band(65, None)
    assert band("under 25", True) == Band(None, 24) and band("under 2.5") == Band(None, 2.5) and band("-5--1") == Band(-5, -1) and band("3", True) == Band(3, 3)
    for bad in ("", "a-b", "9-3", "nan+", "5-5"):
        with pytest.raises(DraftError):
            band(bad)


def test_order_and_removal():
    d = Draft("p").with_coverage("BI", 100).with_coverage("PD", 50).with_variable("z", ["A"]).with_factor("z", {"A": 1.5}).with_charge("fee", amount=10)
    assert rate(d.build(), {"z": "A"}).coverage_premium["BI"] == 160
    assert rate(d.moved("fee", before="z").build(), {"z": "A"}).coverage_premium["BI"] == 165
    one = d.with_factor("z", {"BI": {"A": 2.0}, "PD": {"A": 3.0}}, by_coverage=True).without("PD")
    assert rate(one.build(), {"z": "A"}).premium == 210 and one.item("z").coverages == ("BI",)


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_templates_only_lack_numbers_and_the_carriers_own_lists(name):
    d = TEMPLATES[name]("Mine", "CA")
    assert Draft.loads(d.dumps()) == d
    allowed = ("has no base rate", "are not filled in", "has no values yet", "has no rows", "there are none yet")
    assert all(p.message.endswith(allowed) or any(a in p.message for a in allowed) for p in d.problems() if p.blocking), [str(p) for p in d.problems()]
    if name == "blank":
        return
    for v in d.variables:  # what the carrier brings
        if v.kind == "category" and not v.values:
            d = d.with_variable(v.name, ["first", "second"], on=v.on)
            for x in d.items:
                if v.name in getattr(x, "variables", ()):
                    d = d.with_factor(x.variables, name=x.name, by_coverage=x.by_coverage, coverages=x.coverages)
    for c in d.coverages:
        d = d.with_coverage(c.name, 200.0)
    for x in d.items:
        for i, (cells, _) in enumerate(x.rows):
            d = d.set_factor(x.name, cells[1:] if x.by_coverage else cells, 1.0 + i / 100, cells[0] if x.by_coverage else None)
    plan = d.build()
    need = d.data_needed()

    def record(on):
        out = {}
        for f in need[on]:
            v = next((v for v in d.variables if v.source == f), None)
            out[f] = True if v is None else v.values[0] if v.kind == "category" else v.low
        return out
    policy = record("policy")
    if d.unit:
        policy |= {"vehicles": [record("vehicle")], "drivers": [record("driver")]}
    assert rate(plan, policy).premium > 0


def test_a_new_variable_joins_a_filed_plan_and_leaves_again():
    plan = Draft("p").with_coverage("BI", 100).with_coverage("PD", 50).with_variable("z", ["A", "B"]).with_factor("z", {"A": 1.0, "B": 1.2}).with_charge("fee", amount=10).build()
    paid = Table.of("pay plan", "pay_plan", {"monthly": 1.1, "full": 1.0})
    new = add_factor(plan, paid, after="z", coverages=["BI"])
    assert rate(new, {"z": "B", "pay_plan": "monthly"}).coverage_premium == pytest.approx({"BI": 142.0, "PD": 70.0})
    assert drop_factor(new, "pay plan") == plan
    for bad, words in [(lambda: add_factor(new, paid), "already has"), (lambda: add_factor(plan, paid, after="q"), "no step 'q'"),
                       (lambda: add_factor(plan, paid, coverages=["X"]), "unknown coverage"), (lambda: drop_factor(plan, "base rate"), "cannot be taken out")]:
        with pytest.raises(DraftError, match=words):
            bad()


def test_a_model_table_goes_straight_in():
    d = Draft("p").with_coverage("BI", 100).with_variable("age", low=16, high=90).with_variable("zone", ["A", "B"])
    t = Table.of("age", Key("age", "range", closed="left"), {Band(None, 25): 1.5, Band(25, None): 1.0}, decimals=3)
    plan = d.with_table(t).with_table(Table.of("zone", ["coverage", "zone"], {("BI", "A"): 1.0, ("BI", "B"): 1.3})).build()
    assert rate(plan, {"age": 24.9, "zone": "B"}).premium == 195
    with pytest.raises(DraftError, match="by value, but it is a number"):
        d.with_table(Table.of("age", "age", {16: 1.0}))
