"""Small cases worked by hand: loading, earning, triangles, checks and ties."""
import pytest

pytest.importorskip("pandas")

import numpy as np
import pandas as pd

from ferguson_ratemaking.data.aggregate import Cap, large_losses, loss_summary, premium_by_period, triangle
from ferguson_ratemaking.data.checks import Check, dumps_checks, loads_checks, run_checks, standard_checks
from ferguson_ratemaking.data.reconcile import link_ratio_outliers, reconcile, trend_outliers, triangle_diagnostics
from ferguson_ratemaking.data.schema import ColumnMapping, Definitions, fingerprint, load
from ferguson_ratemaking.development import Triangle

POLICY = pd.DataFrame({
    "id": [1, 2, 3], "pol": ["A", "A", "B"], "type": ["NB", "XL", "NB"], "booked": ["07/01/2023", "01/15/2024", "01/01/2024"],
    "from": ["07/01/2023", "01/01/2024", "01/01/2024"], "to": ["07/01/2024", "07/01/2024", "01/01/2025"],
    "prem": ["$1,200.00", "(596.72)", "366"], "exp": [1.0, -182 / 366, 1.0], "Insured Name": ["x", "x", "y"]})
MAP = ColumnMapping("policy_transactions", dict(
    transaction_id="id", policy_id="pol", transaction_type="type", booked_date="booked", effective_date="from", expiration_date="to",
    written_premium="prem", written_exposure="exp"), codes={"transaction_type": {"NB": "new", "XL": "cancellation"}},
    constants={"coverage": "HO"}, date_format="%m/%d/%Y")


def test_a_carrier_file_loads_and_names_are_dropped():
    got = load(POLICY, MAP)
    assert got.ok and not got.exceptions
    assert got.frame.written_premium.tolist() == [1200, -596.72, 366]
    assert got.frame.transaction_type.tolist() == ["new", "cancellation", "new"]
    assert got.dropped_columns == ("Insured Name",) and "Insured Name" not in got.frame
    assert ColumnMapping.loads(MAP.dumps()) == MAP
    assert got.source == load(POLICY, MAP).source != fingerprint(POLICY.replace("366", "367"), MAP)


def test_what_does_not_read_is_listed_not_guessed():
    d = POLICY.copy()
    d["prem"] = ["n/a", "5", "6"]
    d["type"] = ["NB", "??", "NB"]
    d["to"] = ["07/01/2024", "2024-07-01", None]
    got = load(d.drop(columns="exp"), MAP)
    found = {e.check: e for e in got.exceptions}
    assert not got.ok
    assert found["unreadable number"].examples == ("n/a",) and found["unreadable number"].rows == (0,)
    assert found["unmapped code"].examples == ("??",)
    assert found["unreadable date"].rows == (1,) and found["blank"].rows == (2,)
    assert "no column 'exp'" in found["missing column"].message


def test_premium_earned_with_a_cancellation():
    p = load(POLICY, MAP).frame
    y = premium_by_period(p, "2024-12-31").set_index("period_start")
    # policy A: 184 of 366 days fall in 2023; the cancellation gives back exactly the 182 days of 2024
    assert y.earned_premium.tolist() == pytest.approx([1200 * 184 / 366, 1200 * 182 / 366 - 596.72 + 366])
    assert y.earned_exposure.tolist() == pytest.approx([184 / 366, 1.0])
    assert y.written_premium.tolist() == pytest.approx([1200, 366 - 596.72])
    # before the cancellation was booked nobody knew of it
    assert premium_by_period(p, "2024-01-14").written_premium.tolist() == [1200, 366]
    assert premium_by_period(p, "2024-06-30").earned_premium.iloc[1] == pytest.approx(182 * 1200 / 366 - 596.72 * 182 / 182 + 182)


CLAIMS = pd.DataFrame({
    "claim_id": ["1", "2", "3"], "policy_id": "A", "coverage": "HO", "occurrence_id": ["E", "E", None], "cat_code": None,
    "loss_date": pd.to_datetime(["2022-03-01", "2022-03-01", "2023-05-01"]), "report_date": pd.to_datetime(["2022-03-05", "2023-02-01", "2023-05-02"]),
    "close_date": pd.to_datetime(["2023-06-01", None, "2023-12-31"])})
MOVES = pd.DataFrame({
    "claim_id": ["1", "1", "2", "3"], "transaction_date": pd.to_datetime(["2022-03-05", "2023-06-01", "2023-02-01", "2023-05-02"]),
    "paid_loss": [0.0, 80.0, 30.0, 0.0], "paid_alae": 0.0, "case_loss": [100.0, 0.0, 90.0, 0.0], "case_alae": 0.0, "recovered": [0.0, 10.0, 0.0, 0.0]})


def test_triangle_shows_what_was_known_then():
    s = loss_summary(CLAIMS, MOVES, "2023-12-31")
    assert triangle(s, "incurred_loss").rows == {2022: (100.0, 190.0), 2023: (0.0,)}
    assert triangle(s, "paid_loss").rows == {2022: (0.0, 100.0), 2023: (0.0,)}
    assert triangle(loss_summary(CLAIMS, MOVES, "2023-12-31", net_of_recoveries=False), "paid_loss").rows[2022] == (0.0, 110.0)
    assert triangle(s, "reported").rows == {2022: (1.0, 2.0), 2023: (1.0,)}
    assert triangle(s, "closed_no_pay").rows == {2022: (0.0, 0.0), 2023: (1.0,)}
    # the two claims of one occurrence share one cap
    c = loss_summary(CLAIMS, MOVES, "2023-12-31", cap=Cap(150))
    assert triangle(c, "incurred_loss").rows[2022] == (100.0, 150.0) and triangle(c, "incurred_excess").rows[2022] == (0.0, 40.0)
    big = large_losses(CLAIMS, MOVES, "2023-12-31", 100)
    assert big[["claim_id", "incurred", "excess"]].values.tolist() == [["2", 120.0, 20.0]]


def test_reserve_changes_become_balances():
    raw = MOVES.drop(columns="recovered").assign(case_loss=[100.0, -100.0, 90.0, 0.0])
    m = ColumnMapping("claim_transactions", {c: c for c in raw}, case_is="change")
    assert load(raw, m).frame.case_loss.tolist() == [100.0, 0.0, 90.0, 0.0]


def test_duplicate_or_orphan_claims_cannot_reach_a_triangle():
    with pytest.raises(ValueError, match="appear twice"):
        loss_summary(pd.concat([CLAIMS, CLAIMS[:1]]), MOVES, "2023-12-31")
    with pytest.raises(ValueError, match="no claim"):
        loss_summary(CLAIMS[1:], MOVES, "2023-12-31")


def test_a_carrier_can_add_its_own_check():
    mine = Check("large premium", "date_within", "policy_transactions", "note", {"column": "effective_date", "last": "2023-12-31"}, "pilot only")
    assert loads_checks(dumps_checks((*standard_checks("2024-12-31"), mine)))[-1] == mine
    r = run_checks({"policy_transactions": load(POLICY, MAP)}, [mine])
    assert r.ok and r.exceptions[0].count == 2 and r.rows()[0]["severity"] == "note"
    with pytest.raises(ValueError, match="unknown kind"):
        Check("x", "magic", "claims")


def years(values):
    return pd.to_datetime([f"{v}-01-01" for v in values])


def test_net_premium_under_a_direct_heading_stands_out():
    p = pd.DataFrame({"period_start": years(range(2019, 2025)), "coverage": "BI", "earned_exposure": 1000.0,
                      "earned_premium": [100e3, 103e3, 112e3, 115e3, 90e3, 95e3]})
    rates = pd.DataFrame({"effective_date": pd.to_datetime(["2021-01-01"]), "coverage": "BI", "change": 0.10})
    (e,) = run_checks({"premium_summary": p, "rate_changes": rates}).of("premium per exposure is steady")
    assert "from 2022-01-01 to 2023-01-01" in e.message
    # a real 25% increase is not a finding when the rate history shows it, and is when it does not
    up = p.assign(earned_premium=[100e3, 100e3, 125e3, 125e3, 125e3, 125e3])
    filed = rates.assign(change=0.25)
    assert not run_checks({"premium_summary": up, "rate_changes": filed}).exceptions
    assert run_checks({"premium_summary": up}).exceptions


def test_purged_claims_show_as_falling_counts():
    s = pd.DataFrame({"coverage": "BI", "origin_start": years([2019, 2019, 2020, 2020]),
                      "evaluation_date": pd.to_datetime(["2021-12-31", "2022-12-31"] * 2), "reported": [100, 60, 90, 95]})
    (e,) = run_checks({"loss_summary": s}).of("claims do not disappear")
    assert "by 40 in all" in e.message and e.examples == ("BI 2019",)


def test_reconcile_to_the_annual_statement():
    ours = pd.DataFrame({"year": [2022, 2023], "ep": [1000.0, 2000.0]})
    page14 = pd.DataFrame({"year": [2022, 2023], "ep": [1002.0, 2100.0]})
    how = dict(on=["year"], measures=["ep"], source="State Page 14")
    r = reconcile(ours, page14, **how)
    assert not r.ok and [(t.key, t.difference) for t in r.breaks] == [((2023,), -100.0)]
    assert reconcile(ours, page14[:1], **how).only_ours == ((2023,),)
    net = Definitions(premium="net of reinsurance")
    assert not reconcile(ours, ours, their_definitions=net, **how).ok
    assert reconcile(ours, ours, their_definitions=net, explained={"premium": "no reinsurance in these years"}, **how).ok


def steady(scale):
    return Triangle((12, 24, 36), {y: tuple(scale * v for v in (50.0, 80.0, 100.0)[: 2025 - y]) for y in range(2019, 2025)})


def test_a_claims_speed_up_is_signalled():
    paid, incurred = steady(0.7), Triangle((12, 24, 36), {o: tuple(100.0 for _ in r) for o, r in steady(1).rows.items()})
    reported = Triangle((12, 24, 36), {o: tuple(10.0 for _ in r) for o, r in steady(1).rows.items()})
    closed = steady(0.08)
    assert not triangle_diagnostics(paid, incurred, reported, closed, closed).signals
    faster = Triangle(closed.ages, {o: (*r[:-1], r[-1] * 1.2) if o > 2021 else r for o, r in closed.rows.items()})
    got = triangle_diagnostics(paid, incurred, reported, faster, faster).signals
    assert {(s.measure, s.age) for s in got if s.measure == "closure rate"} == {("closure rate", 24), ("closure rate", 36)}


def test_outliers():
    rows = {2016 + i: (100.0, 100.0 * f) for i, f in enumerate((1.50, 1.52, 1.49, 1.51, 2.40, 1.50))}
    (o,) = link_ratio_outliers(Triangle((12, 24), rows))
    assert o.where == "2020 12-24" and o.usual == pytest.approx(1.505, abs=0.01)
    points = [100 * 1.01 ** i * (1 + 0.002 * (-1) ** i) for i in range(12)]
    assert trend_outliers(points) == ()
    points[7] *= 1.15
    (t,) = trend_outliers(points, labels=[f"q{i}" for i in range(12)])
    assert t.where == "q7" and t.usual == pytest.approx(100 * 1.01 ** 7, rel=0.01)
