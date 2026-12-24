"""Records from two states stop the run instead of being added together."""
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from ferguson_ratemaking.data.checks import run_checks
from ferguson_ratemaking.run.filing import FilingRun, Settings
from ferguson_ratemaking.run.graph import StepFailed

SETTINGS = Settings(("PD",), date(2025, 12, 31), date(2026, 7, 1), years=3, loss_cap=100_000.0, plan_changes=False)


def labelled(carrier, policies, claims=None, expenses=None):
    """The carrier's tables with a state on every policy, claim and expense."""
    t = {k: getattr(v, "frame", v) for k, v in carrier["tables"].items()}
    p, c = t["policy_transactions"], t["claims"]
    by_policy = {k: policies[i % len(policies)] for i, k in enumerate(sorted(p.policy_id.unique()))}
    t["policy_transactions"] = p.assign(state=p.policy_id.map(by_policy))
    t["claims"] = c.assign(state=claims or c.policy_id.map(by_policy))
    if expenses:
        t["expenses"] = t["expenses"].assign(state=np.resize(expenses, len(t["expenses"])))
    return t


def test_two_states_stop_the_run_until_someone_accepts_them(carrier):
    run = FilingRun(SETTINGS, labelled(carrier, ["CA", "NV"]))
    with pytest.raises(StepFailed, match="state has 2 values .*keep one state"):
        run["indication/PD"]
    found = run["data checks"].of("one state")
    assert [e.table for e in found] == ["policy_transactions", "claims"] and all(e.severity == "error" and e.count for e in found)
    meant = FilingRun(replace(SETTINGS, accepted={"one state": "both states share one rate plan"}), labelled(carrier, ["CA", "NV"]))
    assert "both states share one rate plan" in meant["data accepted"][0]


def test_one_state_changes_no_number(carrier):
    plain = FilingRun(SETTINGS, carrier["tables"])["indication/PD"]
    for state in (["CA"], ["CA", " ca"], ["CA", ""]):  # spelling and blanks are not another state
        assert FilingRun(SETTINGS, labelled(carrier, state))["indication/PD"] == plain


def test_claims_and_expenses_from_elsewhere_are_found(carrier):
    (e,) = run_checks(labelled(carrier, ["CA"], claims="NV")).of("one state")
    assert e.table == "claims" and e.message == "state is NV here but CA in policy_transactions"
    (e,) = run_checks(labelled(carrier, ["CA"], expenses=["CA", "NV"])).of("one state")
    assert e.table == "expenses"
