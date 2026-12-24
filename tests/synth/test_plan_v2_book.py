"""The synthetic California auto book on a version 2 plan: right, and fast enough for a whole carrier."""
import time
from dataclasses import replace

import numpy as np
import pytest

from ferguson_ratemaking.plan import Agg, Attr, Calculation, Entity, Ref, from_v1, start
from ferguson_ratemaking.plan.balance import rebalance
from ferguson_ratemaking.plan.book import Book, rate_book
from ferguson_ratemaking.synth import load_carrier
from ferguson_ratemaking.synth.book import draw_book
from ferguson_ratemaking.synth.manual import current_manual, rate_vehicles

COPIES = 7  # of a 4,000-policy book: about 55,000 vehicles


@pytest.fixture(scope="module")
def priced():
    carrier, template = load_carrier("ca_auto_example")
    drawn = draw_book(carrier.resized(4_000), template)
    manual = current_manual(carrier, template, drawn, np.random.default_rng(3))
    flat = from_v1(manual.plans())
    by_vehicle = replace(flat.calculations[0], level="vehicle", when=Attr("has_{coverage}"))
    total = Calculation("premium", (start(Agg("sum", "vehicle", Agg("sum", "coverage", Ref(by_vehicle.name)))),))
    plan = replace(flat, calculations=(by_vehicle, total), entities=(Entity("vehicle", "vehicles"),))
    veh = drawn.vehicles.astype({c: str for c in drawn.vehicles.columns if not c.startswith("has_")})
    return plan, manual, veh


def test_matches_the_generators_own_rater_on_every_vehicle(priced):
    plan, manual, veh = priced
    book = Book.from_tables(plan, {"policy": {"policy_id": veh.policy_id.unique()}, "vehicle": veh}, {"policy": "policy_id"})
    rated = rate_book(plan, book)
    assert not rated.exceptions
    want = rate_vehicles(manual, veh)
    for c in plan.coverages:
        np.testing.assert_array_equal(rated.result("coverage premium", c), want[c].to_numpy())


def test_a_carrier_sized_solve_finishes_in_under_a_minute(priced):
    plan, _, veh = priced
    import pandas as pd
    big = pd.concat([veh.assign(policy_id=veh.policy_id + f"-{i}") for i in range(COPIES)], ignore_index=True)
    assert len(big) > 50_000
    began = time.perf_counter()
    book = Book.from_tables(plan, {"policy": {"policy_id": big.policy_id.unique()}, "vehicle": big}, {"policy": "policy_id"})
    change = dict(zip(plan.coverages, (0.08, 0.05, -0.02, 0.10, 0.0, 0.12)))
    out = rebalance(plan, plan, book, change, decimals=None)
    assert time.perf_counter() - began < 60
    assert out.change == pytest.approx(change, abs=2e-4)
