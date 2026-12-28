"""The state's own comparisons, repeated on two public filings and set against the cells its letters name.

Safeway (PERR-133597619, letter of 06/16/2023) and CSAA General (WSUN-134134042,
letter of 08/01/2024). The smallest difference the letters name, 0.05%, was read
off these two, so the paid and closed claim lists test the arithmetic and not
the threshold. The paid count list has no threshold in it.
"""
import json
from dataclasses import replace

import pandas as pd
import pytest

from ferguson_ratemaking.objections import StandardExhibits, likely_objections, state_checks
from ferguson_ratemaking.objections.evidence import years_needed
from ferguson_ratemaking.objections.workbook import CoverageExhibits
from ferguson_ratemaking.run.filing import FilingRun

from .test_serff_ca_native_runs import settings, tables
from .test_serff_ca_rate_filings import DATA, FILED, FILINGS, years_used

LETTERS = json.loads((DATA / "ca_objection_letters.json").read_text())
NAMES = {"Paid Loss & DCCE": "paid", "Incurred Loss & DCCE": "incurred", "Reported Claim Count": "reported count", "Closed With Payment Claim Count": "closed with payment",
         "Closed Without Payment Claim Count": "closed without payment"}


def exhibits(name: str, quarter: int, closed_with_zeros: bool) -> StandardExhibits:
    out = []
    for c, d in FILED[name].items():
        shapes = {NAMES[n]: {int(y) * 10 + quarter: tuple(r) for y, r in t.items()} for n, t in d["triangles"].items()}
        if name in LETTERS and "paid_claim_counts" in LETTERS[name]:
            shapes["paid count"] = {int(y) * 10 + quarter: tuple(r) for y, r in LETTERS[name]["paid_claim_counts"][c].items()}
        q = pd.DataFrame([r[1:] for r in d["loss_quarters"]], index=[r[0] for r in d["loss_quarters"]], columns=["exposure", "closed", "reported", "paid", "closed_paid"], dtype=float)
        out.append(CoverageExhibits(c, losses=q, triangles=shapes))
    return StandardExhibits(tuple(out), paid_counts_include_unpaid=False, closed_counts_include_unpaid=closed_with_zeros, losses_include_dcce=True)


def named(e: StandardExhibits, c: str, what: str) -> list:
    topic = "claim counts out of order" if what == "claim counts" else "exhibit 7 against exhibit 8"
    return [x for f in state_checks(e) if f.coverage == c and f.topic == topic and (what == "claim counts" or f.message.startswith(what)) for x in f.cells]


@pytest.mark.parametrize("c", FILED["safeway"])
def test_safeway_every_cell_the_letter_names(c):
    e, want = exhibits("safeway", 3, True), LETTERS["safeway"]["named"][c]
    assert named(e, c, "claim counts") == [tuple(x) for x in want["claim counts"]] != []
    for what in ("reported claims", "closed claims", "paid losses"):
        got = named(e, c, what)
        # the letter stops at the year before the latest one
        assert [y for y in got if y < 20223] == [y for y in want.get(what, []) if y < 20223]


@pytest.mark.parametrize("c", FILED["csaa"])
def test_csaa_claim_counts_the_letter_names(c):
    e, want = exhibits("csaa", 1, False), LETTERS["csaa"]["named"].get(c, {})
    for what in ("reported claims", "closed claims"):
        assert named(e, c, what) == want.get(what, [])


@pytest.mark.parametrize("name", FILINGS)
def test_years_of_data(name):
    run = FilingRun(settings(name), tables(name))
    for c, d in FILED[name].items():
        assert years_needed([u.claims for u in run[f"ultimates/{c}"]], 3000.0) == len(years_used(d)), c


def test_wrong_years_of_data_and_too_large_a_change_are_flagged():
    s = settings("csaa")
    run = FilingRun(replace(s, years={**s.years, "Bodily Injury": 2}), tables("csaa")).choose("filed change/Collision", 3.0, "actuary", "test")
    flags = {f.topic.id: f for f in likely_objections(run)}
    assert flags["years of data"].coverages == ("Bodily Injury",) and "gives 3" in flags["years of data"].message
    assert flags["outside permitted range"].kind == "fix" and flags["outside permitted range"].coverages == ("Collision",)
    assert "Property Damage" in flags["exhibit 7 against exhibit 8"].coverages
