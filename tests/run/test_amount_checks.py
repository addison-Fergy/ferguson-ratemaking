"""Wrong units, and amounts that are missing or repeated, are found; the clean carrier raises nothing."""
from datetime import date

import pandas as pd
import pytest

from ferguson_ratemaking.data.checks import run_checks, standard_checks
from ferguson_ratemaking.data.summary import summarize
from ferguson_ratemaking.run.filing import FilingRun, Settings
from ferguson_ratemaking.run.graph import StepFailed

P, C, T, E, PS, LS = "policy_transactions", "claims", "claim_transactions", "expenses", "premium_summary", "loss_summary"
END = date(2025, 12, 31)
CHECKS = standard_checks(END)


@pytest.fixture(scope="module")
def frames(carrier):
    """The carrier as known at the valuation date."""
    t = {k: getattr(v, "frame", v) for k, v in carrier["tables"].items()}
    end = pd.Timestamp(END)
    c = t[C][t[C].report_date <= end]
    c = c.assign(close_date=c.close_date.where(c.close_date <= end))
    pay = t[T][(t[T].transaction_date <= end) & t[T].claim_id.isin(c.claim_id)]
    return t | {P: t[P][t[P].booked_date <= end], C: c, T: pay}


@pytest.fixture(scope="module")
def totals(frames):
    return summarize(frames, END, cap=100_000.0) | {k: frames[k] for k in ("rate_changes", E)}


def found(tables, name, **changed):
    """The one severity the named check reports with, or None."""
    sev = {e.severity for e in run_checks({**tables, **changed}, CHECKS).of(name)}
    return sev.pop() if len(sev) == 1 else None if not sev else sev


def scaled(df, columns, by, where=None):
    df = df.copy()
    df[columns] = df[columns].astype(float)
    df.loc[slice(None) if where is None else where, columns] *= by
    return df


def test_the_clean_carrier_raises_nothing_new(frames, totals):
    new = CHECKS[[c.name for c in CHECKS].index("premium per exposure is steady"):]
    names = {c.name for c in new} - {"claim under two numbers"}
    for tables in (frames, totals):
        assert [e.message for e in run_checks(tables, CHECKS).exceptions if e.check in names] == []


def test_wrong_units(frames, totals):
    units = "losses and premium in the same units"
    p, money = frames[P], ["paid_loss", "paid_alae", "case_loss", "case_alae"]
    assert found(frames, units, policy_transactions=scaled(p, ["written_premium"], 0.001)) == "error"
    assert found(totals, units, loss_summary=scaled(totals[LS], money, 0.001)) == "error"
    assert found(frames, "expenses and premium in the same units", expenses=scaled(frames[E], ["amount"], 0.001)) == "error"
    cents = scaled(p, ["written_premium"], 100, p.booked_date.dt.year == 2024)
    assert found(frames, units, policy_transactions=cents) == "error"
    assert found(frames, "premium per exposure is steady", policy_transactions=cents) == "warning"
    year = frames[C].claim_id[frames[C].loss_date.dt.year == 2023]
    assert found(frames, "losses are steady against premium", claim_transactions=scaled(frames[T], money, 0.001, frames[T].claim_id.isin(year))) == "warning"


def test_premium_on_another_basis_for_one_year(frames):
    p = frames[P]
    assert found(frames, "premium per exposure is steady", policy_transactions=scaled(p, ["written_premium"], 0.7, p.booked_date.dt.year >= 2024)) == "warning"


def test_expenses(frames):
    e = frames[E]
    last = e[e.calendar_year == 2025]
    assert found(frames, "repeated expense row", expenses=pd.concat([e, last], ignore_index=True)) == "error"
    steady = "expenses are steady against premium"
    assert found(frames, steady, expenses=scaled(e, ["amount"], 0.5, e.calendar_year == 2025)) == "warning"
    assert found(frames, "expenses reach the valuation date", expenses=e[e.calendar_year != 2025]) == "warning"
    assert found(frames, "expenses reach the valuation date", expenses=e[e.calendar_year != 2023]) == "warning"
    for item in ("commission", "ulae"):
        assert found(frames, "usual expenses are here", expenses=e[e.category != item]) == "warning"


def test_expenses_stop_the_run_when_repeated(frames):
    e = frames[E]
    run = FilingRun(Settings(("PD",), END, date(2026, 7, 1), years=3, loss_cap=100_000.0, plan_changes=False),
                    frames | {E: pd.concat([e, e[e.calendar_year == 2025]], ignore_index=True)})
    with pytest.raises(StepFailed, match="repeated expense row"):
        run["indication/PD"]


def test_policies(frames):
    p = frames[P]
    assert found(frames, "cancellations are here", policy_transactions=p[p.transaction_type != "cancellation"]) == "warning"
    some = p[p.transaction_id.isin(p.transaction_id.drop_duplicates().iloc[::10])]
    again = pd.concat([p, some.assign(transaction_id="Z" + some.transaction_id)], ignore_index=True)
    assert found(frames, "transaction under two numbers", policy_transactions=again) == "warning"


@pytest.mark.parametrize("table, column, name", [(P, "booked_date", "policies"), (C, "report_date", "claims"), (T, "transaction_date", "payments")])
def test_a_file_that_stops_early(frames, table, column, name):
    t = frames[table]
    assert found(frames, f"{name} reach the valuation date", **{table: t[t[column] <= "2025-09-30"]}) == "warning"


def test_payments(frames):
    t = frames[T].sort_values(["claim_id", "transaction_date"], kind="stable")
    running = t.assign(paid_loss=t.groupby("claim_id").paid_loss.cumsum())
    assert found(frames, "payments are single payments", claim_transactions=running) == "error"
    pd_claims = frames[C].claim_id[frames[C].coverage == "PD"]
    top = t.paid_loss[t.claim_id.isin(pd_claims)].idxmax()
    assert found(frames, "one payment far above the rest", claim_transactions=scaled(t, ["paid_loss"], 100, top)) == "warning"
    assert found(frames, "open claims have reserves", claim_transactions=t.assign(case_loss=0.0, case_alae=0.0)) == "error"


def test_totals(totals):
    p, s = totals[PS], totals[LS]
    assert found(totals, "premium totals reach the valuation date", premium_summary=p[p.period_start < "2025-10-01"]) == "error"
    assert found(totals, "case reserves leave out paid", loss_summary=s.assign(case_loss=s.case_loss + s.paid_loss)) == "error"
    slip = s.index[(s.coverage == "PD") & (s.origin_start == "2023-01-01") & (s.evaluation_date == "2024-12-31") & ~s["cat"].astype(bool)][0]
    assert found(totals, "paid to date does not fall", loss_summary=scaled(s, ["paid_loss"], 10, slip)) == "warning"
