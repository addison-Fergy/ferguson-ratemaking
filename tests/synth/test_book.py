"""Generator step 2: draw the starting book."""
import numpy as np
import pytest
from scipy import sparse

from ferguson_ratemaking.synth import load_carrier
from ferguson_ratemaking.synth.book import check_mix, draw_book, ipu


@pytest.fixture(scope="module")
def setup():
    carrier, template = load_carrier("ca_auto_example")
    carrier = carrier.resized(5_000)
    return carrier, template, draw_book(carrier, template)


def test_mix_matches_the_filed_exhibit(setup):
    _, template, book = setup
    report = check_mix(book, template)
    assert report["pass"].all(), report[~report["pass"]]
    assert book.calibration["max_share_gap"] < 1e-4


@pytest.mark.parametrize("n", [500, 20_000])
def test_mix_holds_across_sizes(n):
    carrier, template = load_carrier("ca_auto_example")
    book = draw_book(carrier.resized(n), template)
    assert len(book.policies) == n
    assert check_mix(book, template)["pass"].all()


def test_same_seed_same_book_new_seed_new_book(setup):
    carrier, template, book = setup
    again = draw_book(carrier, template)
    for a, b in ((book.policies, again.policies), (book.drivers, again.drivers), (book.vehicles, again.vehicles)):
        assert a.equals(b)
    other = draw_book(carrier.resized(5_000, seed=carrier.seed + 1), template)
    assert not other.vehicles.equals(book.vehicles)


def test_households_hold_together(setup):
    _, _, book = setup
    p, d, v = book.policies, book.drivers, book.vehicles
    assert p.policy_id.is_unique and d.driver_id.is_unique and v.vehicle_id.is_unique
    assert (d.groupby("policy_id").size() == p.set_index("policy_id").drivers).all()
    assert (v.groupby("policy_id").size() == p.set_index("policy_id").vehicles).all()
    assert v.rated_driver_id.isin(d.driver_id).all()
    assert (v.rated_driver_id.str.split("-").str[0] == v.policy_id).all()
    excess = v.merge(p[["policy_id", "drivers", "vehicles"]], on="policy_id")
    assert (excess.excess == (excess.vehicle_id.str.split("-V").str[1].astype(int) > excess.drivers)).all()
    assert (v[v.excess].driver_type == "Excess").all() and (v[v.excess].marital == "Excess").all()


def test_rated_driver_fields_are_that_drivers(setup):
    _, _, book = setup
    m = book.vehicles.merge(book.drivers, left_on="rated_driver_id", right_on="driver_id", suffixes=("", "_d"))
    for col in ("years_licensed", "safety_record", "good_driver"):
        assert (m[col] == m[f"{col}_d"]).all()
    assert (m[~m.excess].marital == m[~m.excess].marital_d).all()


def test_business_rules(setup):
    _, _, book = setup
    d, v = book.drivers, book.vehicles
    yl = d.years_licensed.str.rstrip("+").astype(int)
    pts = d.safety_record.str.split("_").str[0].str.lstrip(">=").astype(int)
    assert not ((d.safety_record == "0_5+ yr") & (yl < 5)).any()
    assert ((d.good_driver == "Y") == ((pts <= 1) & (yl >= 3))).all()
    assert not ((d.good_student == "Y") & (yl > 8)).any()
    assert not (v.has_Coll & ~v.has_Comp).any()
    assert (v.physical_damage_deductible.isna() == ~v.has_Comp).all()
    assert v.has_BI.all() and v.has_PD.all()
    assert book.policies.term_months.isin([6, 12]).all()


def test_related_variables_move_together(setup):
    _, _, book = setup
    v = book.vehicles[~book.vehicles.excess]
    yl = v.years_licensed.str.rstrip("+").astype(int)
    pts = v.safety_record.str.split("_").str[0].str.lstrip(">=").astype(int)
    assert pts[yl <= 3].mean() > 2 * pts[yl > 20].mean()          # new drivers have more points
    assert (v.marital[yl > 20] == "M").mean() > (v.marital[yl <= 3] == "M").mean()
    age = v.vehicle_age.str.rstrip("+").astype(int)
    assert v.has_Comp[age > 8].mean() < v.has_Comp[age <= 3].mean()  # old cars drop comprehensive


def test_ipu_hits_share_targets_on_a_small_example():
    # 4 households; constraint A (2 levels) and B (2 levels); counts per household
    a = sparse.csc_matrix(np.array([[1, 0, 1, 0], [0, 1, 1, 1], [2, 0, 0, 2], [0, 1, 0, 1]], float))
    meta = [("A", "a1", 0.3), ("A", "a2", 0.7), ("B", "b1", 0.4), ("B", "b2", 0.6)]
    w, info = ipu(a, meta, np.ones(4), bounds=(0.01, 100))
    got = a.T @ w
    assert got[0] / got[:2].sum() == pytest.approx(0.3, abs=1e-4)
    assert got[2] / got[2:].sum() == pytest.approx(0.4, abs=1e-4)
