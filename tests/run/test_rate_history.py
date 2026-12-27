"""The rate history against what the same risks paid at renewal."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ferguson_ratemaking.data.checks import Check, run_checks

CHECK = [Check("rate history matches renewals", "rates_match_renewals", "rate_changes", "warning")]


def policies(changes, *, months=12, n=600, drift=0.0, noise=0.03, risk=True, seed=3):
    """Policies written through 2020 and renewed to 2025, priced on ``changes`` = {coverage: {date: change}}."""
    rng, rows = np.random.default_rng(seed), []
    for i in range(n):
        start = pd.Timestamp(2020, 1, 1) + pd.Timedelta(days=int(rng.integers(0, 365)))
        size = rng.lognormal(0, 0.4)
        for k in range(100):
            a = start + pd.DateOffset(months=k * months)
            if a > pd.Timestamp(2025, 12, 31):
                break
            for c, listed in changes.items():
                level = np.prod([1 + x for d, x in listed.items() if a >= pd.Timestamp(d)])
                price = 800 * size * level * np.exp(drift * k * months / 12 + rng.normal(0, noise))
                rows.append((f"P{i}", f"P{i}-1", c, "renewal" if k else "new", a, a + pd.DateOffset(months=months), price * months / 12, months / 12))
    f = pd.DataFrame(rows, columns=["policy_id", "risk_id", "coverage", "transaction_type", "effective_date", "expiration_date", "written_premium", "written_exposure"])
    return f if risk else f.drop(columns="risk_id")


def history(changes):
    return pd.DataFrame([(pd.Timestamp(d), c, x) for c, l in changes.items() for d, x in l.items()], columns=["effective_date", "coverage", "change"])


def said(p, h):
    return [e.message for e in run_checks({"policy_transactions": p, "rate_changes": h}, CHECK).exceptions]


TRUE = {"PD": {"2021-07-10": 0.08, "2023-03-01": -0.05, "2024-09-15": 0.10}, "Coll": {"2021-07-10": 0.04, "2024-09-15": 0.06}}


@pytest.fixture(scope="module", params=[6, 12])
def book(request):
    return policies(TRUE, months=request.param, drift=-0.02)


def test_a_right_history_says_nothing(book):
    assert said(book, history(TRUE)) == []


def test_what_is_wrong_is_found_and_dated(book):
    h = history(TRUE)
    last = h.effective_date == "2024-09-15"
    missing, = said(book, h[~last])
    assert "does not list" in missing and ("2024-09" in missing or "2024-10" in missing) and "PD +" in missing and "Coll +" in missing
    sign, = said(book, h.assign(change=h.change.where(~last, -h.change)))
    assert "around 2024-09" in sign and "(listed -10.0%)" in sign and "(listed -6.0%)" in sign
    one = said(book, h[h.coverage != "Coll"])
    assert one and all("Coll" in m and "PD" not in m for m in one)
    assert len(said(book, h.iloc[:0])) >= 2
    # one change for every coverage where they differed
    same = pd.DataFrame({"effective_date": h.effective_date.drop_duplicates(), "change": [0.08, -0.05, 0.10]})
    assert any("Coll" in m for m in said(book, same))


def test_the_size_it_reads_is_right(book):
    h = history(TRUE)
    m, = said(book, h.assign(change=h.change.where(h.effective_date != "2021-07-10", 0.30)))
    seen = float(m.split("PD ")[1].split("%")[0]) / 100
    assert seen == pytest.approx(0.08, abs=0.015)


def test_a_file_without_risk_numbers_still_works():
    p = policies(TRUE, risk=False)
    assert said(p, history(TRUE)) == [] and said(p, history({"PD": {}, "Coll": TRUE["Coll"]}))


def test_too_few_renewals_prove_nothing():
    p = policies(TRUE, n=20)
    assert said(p, history({"PD": {}, "Coll": {}})) == []


def test_the_synthetic_carrier(carrier):
    t = {k: getattr(v, "frame", v) for k, v in carrier["tables"].items()}
    p, h = t["policy_transactions"], t["rate_changes"]
    p = p[p.booked_date <= pd.Timestamp(date(2025, 12, 31))]
    assert said(p, h) == []
    size = h.groupby("effective_date").change.apply(lambda x: x.abs().max())
    assert said(p, h[h.effective_date != size.idxmax()])
