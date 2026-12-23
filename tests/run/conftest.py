from dataclasses import replace
from datetime import date

import pytest

COVERAGES = ("BI", "PD", "MP", "UM", "Comp", "Coll")


@pytest.fixture(scope="session")
def carrier():
    """A small synthetic carrier: raw tables, its rating plan, its book, and what is really true."""
    np = pytest.importorskip("numpy")
    from ferguson_ratemaking.data.schema import ColumnMapping, load
    from ferguson_ratemaking.plan import Agg, Attr, Calculation, Entity, Ref, from_v1, start
    from ferguson_ratemaking.plan.book import Book
    from ferguson_ratemaking.synth import load_carrier
    from ferguson_ratemaking.synth.book import draw_book
    from ferguson_ratemaking.synth.develop import develop
    from ferguson_ratemaking.synth.finance import build_finance
    from ferguson_ratemaking.synth.lifecycle import simulate
    from ferguson_ratemaking.synth.manual import build_history
    from ferguson_ratemaking.synth.risk import draw_claims
    from ferguson_ratemaking.synth.standard import claim_transactions, claims, policy_transactions
    import pandas as pd

    config, template = load_carrier("ca_auto_example")
    config = replace(config.resized(1500), years_history=5, rate_changes=3, history_start=date(2021, 1, 1))
    drawn = draw_book(config, template)
    manuals, changes = build_history(config, template, drawn)
    life = simulate(config, template, drawn, manuals)
    cl = draw_claims(config, template, life, manuals)
    dev = develop(config, template, cl)
    money = build_finance(config, template, life, cl, dev)
    rates = pd.DataFrame([{"effective_date": c.effective_date, "coverage": k, "change": v} for c in changes for k, v in c.by_coverage.items()])
    tables = {
        "policy_transactions": policy_transactions(life.transactions, life.coverages), "claims": claims(dev.register),
        "claim_transactions": claim_transactions(dev.events),
        "rate_changes": load(rates, ColumnMapping("rate_changes", {c: c for c in rates})),
        "expenses": load(money.expenses, ColumnMapping("expenses", dict(calendar_year="calendar_year", coverage="coverage", category="item", amount="amount"))),
    }
    flat = from_v1(manuals[-1].plans())
    by_vehicle = replace(flat.calculations[0], level="vehicle", when=Attr("has_{coverage}"))
    total = Calculation("premium", (start(Agg("sum", "vehicle", Agg("sum", "coverage", Ref(by_vehicle.name)))),))
    plan = replace(flat, calculations=(by_vehicle, total), entities=(Entity("vehicle", "vehicles"),))
    veh = drawn.vehicles.astype({c: str for c in drawn.vehicles.columns if not c.startswith("has_")})
    book = Book.from_tables(plan, {"policy": {"policy_id": veh.policy_id.unique()}, "vehicle": veh}, {"policy": "policy_id"})
    return {"tables": tables, "plan": plan, "book": book, "claims": cl, "life": life}
