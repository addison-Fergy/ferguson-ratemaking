"""A carrier's summary reports against its detailed records."""
import pytest

pd = pytest.importorskip("pandas")

from ferguson_ratemaking.data.repair import drop_repeated_claims
from ferguson_ratemaking.data.reports import compare_reports, is_report
from ferguson_ratemaking.data.schema import Definitions, Loaded
from ferguson_ratemaking.data.summary import summarize

END = "2025-12-31"


@pytest.fixture(scope="module")
def detail():
    """Five years, two coverages, forty claims a year with claim expenses, and one catastrophe."""
    claims, moves, policies = [], [], []
    for y in range(2021, 2026):
        for cov in ("BI", "Comp"):
            for i in range(40):
                n, day = f"{cov}{y}{i:02}", pd.Timestamp(y, 1 + i % 12, 3)
                claims.append({"claim_id": n, "policy_id": f"P{i}", "coverage": cov, "loss_date": day, "report_date": day, "close_date": day + pd.Timedelta(days=30) if i % 5 else pd.NaT,
                               "cat_code": "FIRE" if (cov, y) == ("Comp", 2023) and i < 10 else None})
                moves.append({"claim_id": n, "transaction_date": day + pd.Timedelta(days=20), "paid_loss": 1000.0 + 17 * i, "paid_alae": 90.0 + i, "case_loss": 0.0 if i % 5 else 500.0, "case_alae": 0.0})
            policies.append({"transaction_id": f"T{y}{cov}", "policy_id": "P1", "coverage": cov, "transaction_type": "new", "booked_date": pd.Timestamp(y, 1, 1), "effective_date": pd.Timestamp(y, 1, 1),
                             "expiration_date": pd.Timestamp(y + 1, 1, 1), "written_premium": 80_000.0, "written_exposure": 100.0})
    return {"policy_transactions": pd.DataFrame(policies), "claims": pd.DataFrame(claims), "claim_transactions": pd.DataFrame(moves)}


@pytest.fixture(scope="module")
def report(detail):
    s = summarize(detail, END)["loss_summary"]
    s = s.assign(paid=s.paid_loss + s.paid_alae, incurred=s.paid_loss + s.paid_alae + s.case_loss + s.case_alae)
    g = s.groupby(["origin_start", "evaluation_date", "coverage"], as_index=False)[["paid", "incurred", "reported"]].sum()
    return g.rename(columns={"paid": "paid_loss", "incurred": "incurred_loss"})


def _find(detail, **reports):
    return compare_reports(detail, {k.replace("__", "@"): v for k, v in reports.items()}, END)


def test_reports_that_agree_say_nothing(detail, report):
    own = summarize(detail, END)
    yearly = own["premium_summary"].assign(period_start=lambda d: pd.to_datetime(d.period_start.dt.year.astype(str) + "-01-01")).groupby(["period_start", "coverage"], as_index=False).sum(numeric_only=True)
    assert _find(detail, loss_report__reserving=report, loss_summary=own["loss_summary"], premium_summary=own["premium_summary"], premium_report__finance=yearly) == ()
    total = report.groupby(["origin_start", "evaluation_date"], as_index=False)[["paid_loss", "incurred_loss", "reported"]].sum()
    assert _find(detail, loss_report__total=total) == () and _find(detail, loss_report__late=report[report.origin_start >= "2023-01-01"]) == ()


@pytest.mark.parametrize("change, says", [
    (lambda r, d: r.assign(paid_loss=r.paid_loss * 0.75, incurred_loss=r.incurred_loss * 0.75), "75.0% of the detail in every year and coverage"),
    (lambda r, d: r.assign(paid_loss=r.paid_loss / 1000, incurred_loss=r.incurred_loss / 1000), "in thousands"),
    (lambda r, d: r.assign(**{k: r[k].where(r.origin_start < "2024-01-01", 0.75 * r[k]) for k in ("paid_loss", "incurred_loss")}), "agrees before 2024 and is 75.0%"),
    (lambda r, d: r.assign(**{k: r[k].where(r.origin_start >= "2022-01-01", 0.4 * r[k] + 5000 * (r.coverage == "BI")) for k in ("paid_loss", "incurred_loss")}), "leave out older claims already closed"),
    (lambda r, d: r.assign(incurred_loss=r.incurred_loss.where((r.coverage != "BI") | (r.origin_start != "2024-01-01"), 90_000.0)), "largest gaps are BI 2024"),
])
def test_the_shape_of_a_gap_says_why(detail, report, change, says):
    found = _find(detail, loss_report__x=change(report, detail))
    assert found and all(e.severity == "error" and e.check == "report agrees with the detail: x" for e in found) and says in found[0].message


def test_what_the_report_counts_is_told_apart_from_an_error(detail, report):
    s = summarize(detail, END)["loss_summary"]
    s = s.assign(incurred_loss=s.paid_loss + s.case_loss)
    plain = s.groupby(["origin_start", "evaluation_date", "coverage"], as_index=False)[["paid_loss", "incurred_loss"]].sum()
    assert all("agree without claim expenses" in e.message for e in _find(detail, loss_report__x=plain))
    said = Loaded("loss_report", plain, (), "", (), Definitions(alae="not included"))
    assert _find(detail, loss_report__x=said) == ()
    no_cat = s[~s["cat"]].groupby(["origin_start", "evaluation_date", "coverage"], as_index=False)[["paid_loss", "paid_alae"]].sum()
    assert all("agree without catastrophes" in e.message for e in _find(detail, loss_report__x=no_cat))
    net = Loaded("loss_report", report.assign(paid_loss=report.paid_loss * 0.6, incurred_loss=report.incurred_loss * 0.6), (), "", (), Definitions(losses="net of reinsurance"))
    assert {e.severity for e in _find(detail, loss_report__x=net)} == {"warning"}


def test_years_and_older_claims_missing_from_the_detail(detail, report):
    c, t = detail["claims"], detail["claim_transactions"]
    only = lambda x: detail | {"claims": x, "claim_transactions": t[t.claim_id.isin(x.claim_id)]}
    gone = only(c[c.loss_date >= "2022-01-01"])
    found = _find(gone, loss_report__x=report)
    assert any("for 2021, and the detail has none" in e.message for e in found), found
    part = only(c[(c.loss_date >= "2022-01-01") | c.claim_id.str.endswith(("1", "3", "7"))])
    found = _find(part, loss_report__x=report)
    assert any("older records may be missing" in e.message for e in found), found


def test_names():
    assert is_report("loss_report@reserving study", ()) and is_report("loss_summary", ("claims",)) and not is_report("loss_summary", ("loss_summary",)) and not is_report("claims", ("claims",))
    with pytest.raises(ValueError, match="is not a report"):
        is_report("claims@copy", ())
    with pytest.raises(ValueError, match="is not a report"):
        is_report("loss_report@../x", ())


def test_only_exact_copies_of_claims_are_taken_out(detail):
    c, t = detail["claims"], detail["claim_transactions"]
    same = c[c.claim_id == "BI202105"]
    other = c[c.claim_id == "BI202106"].assign(coverage="PD")
    paid = t[t.claim_id == "BI202105"]
    fixed = drop_repeated_claims(pd.concat([c, same, other], ignore_index=True), pd.concat([t, paid], ignore_index=True))
    assert fixed.removed == ("BI202105",) and fixed.left == ("BI202106",) and "claim and coverage" in fixed.why
    assert len(fixed.claims) == len(c) + 1 and len(fixed.transactions) == len(t) and fixed.paid_removed == paid.paid_loss.sum() + paid.paid_alae.sum()
    # payments that were not copied stay, and so do two equal payments on one day of a claim listed once
    twice = pd.concat([t, t[t.claim_id == "BI202107"]], ignore_index=True)
    kept = drop_repeated_claims(pd.concat([c, same], ignore_index=True), twice)
    assert len(kept.transactions) == len(twice) and kept.paid_removed == 0 and "no payments listed twice" in kept.message
