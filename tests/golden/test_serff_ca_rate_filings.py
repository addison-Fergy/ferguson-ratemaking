"""Four approved California personal auto rate filings, rebuilt end to end through ``FilingRun``.

* CSAA General (SERFF WSUN-134134042, CDI 24-1171), approved 1/22/2025 at +6.2%.
  Highest permitted change +14.7%. Years end March 31.
* CSAA Insurance Exchange (SERFF WSUN-134058272, CDI 24-746), approved 8/7/2024
  at +6.9%. Highest permitted change +20.1% with all three variances it asked
  for (2A, 7C, 8A), the version tested here. Years end December 31. It is a
  sister company of CSAA General, so it is not a fully independent third case.
* The Exchange's filing before that (SERFF WSUN-133802823, CDI 23-2721), approved
  3/6/2024 at +9.5%. Tested on its last workbooks, with data to 2023Q3 and the
  one variance it asked for (7C): highest permitted change +26.4%. (The +30.2%
  on its SERFF page is the same with data to 2023Q2.) Years end September 30.
* Safeway (SERFF PERR-133597619, CDI 23-708), approved 4/12/2024 at +8.6%.
  Highest permitted change +17.8%. Years end September 30.

The first group feeds the run the carrier's data with the carrier's own
selections and checks the permitted range. The rest checks what the engine
works out by itself from the same data: development averages, fitted trends,
premium at current rates and the claim count behind credibility.

These tests isolate one coverage at a time, so they simplify four things. The same
filings run whole and unsimplified in ``test_serff_ca_native_runs``:

* years that do not end December 31: every date is moved to a December year end;
* fees added to premium after trend: folded into the current rate level factor;
* a different number of years by coverage: one run per coverage;
* claims closed without payment left out of credibility: the standard is
  scaled so that the run lands on the filed credibility.

Three of the workbooks trended to a date other than the approved effective date
(CSAA General's to 1/1/2025, the Exchange's to 10/1/2024 although approved for
8/1/2024, Safeway's to 6/1/2023). The tests use the workbooks' dates.
"""

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from ferguson_ratemaking.data.aggregate import triangle
from ferguson_ratemaking.run.choices import Choice
from ferguson_ratemaking.run.filing import ExpenseRule, FilingRun, Settings
from ferguson_ratemaking.run.methods import California
from ferguson_ratemaking.trend import exponential_fit

DATA = Path(__file__).parents[1] / "data"
FILINGS = {
    "csaa": {
        "months": 9,  # from the filing's year end to December 31
        "trended_to": "2025-01-01",
        "effective": "2025-04-01",
        "prior": "2024-06-01",
        "term": 12,
        "terms": {6: 0.026061, 12: 0.973939},
        "overall": 0.147111,
        "trend_period": 2.25,  # counted in months; the Department's form now counts days, which gives 2.2567
        # Exhibit 2, in the order of the filing's coverages
        "changes": {
            "2017-08-06": (-0.163495, 0.059184, 0, -0.078, 0.18, -0.340653, 0.192, 0.207),
            "2018-06-25": (-0.043126, 0.242889, 0.01, -0.15, 0.07, 0.106841, 0.245, 0.15),
            "2024-06-01": (0.7, 0.045, -0.3, 0, -0.3, 0.7, 0.6, 0.2),
        },
    },
    "csaa_exchange": {
        "months": 0,
        "trended_to": "2024-10-01",
        "effective": "2024-10-01",
        "prior": "2024-04-04",
        "term": 12,
        "terms": {12: 1.0},
        "overall": 0.200829,
        "changes": {
            "2017-01-01": (0, 0.234, -0.187, 0, 0.14, -0.04, 0.07, -0.15),
            "2018-01-01": (0.02, 0.11, 0.215, 0.25, 0.6, -0.025, 0.05, -0.07),
            "2023-09-01": (0.092, 0.006, -0.304, -0.194, 0.313, 0.652, 0.164, 0.987),
            "2024-04-04": (0.132, 0.035, -0.074, 0.161, 0.118, 0.197, 0.065, 0.143),
        },
        # its workbook trends 2.2567 years where the engine counts 2.25
        "tolerance": 0.002,
    },
    "csaa_exchange_2023": {
        "months": 3,
        "trended_to": "2024-04-01",
        "effective": "2024-04-01",
        "prior": "2023-09-01",
        "term": 12,
        "terms": {12: 1.0},
        "overall": 0.264134,
        "changes": {
            "2017-01-01": (0, 0.234, -0.187, 0, 0.14, -0.04, 0.07, -0.15),
            "2018-01-01": (0.02, 0.11, 0.215, 0.25, 0.6, -0.025, 0.05, -0.07),
            "2023-09-01": (0.092, 0.006, -0.304, -0.194, 0.313, 0.652, 0.164, 0.987),
        },
        # its workbook also trends slightly longer than the engine; worst is property damage, 0.25 point
        "tolerance": 0.003,
    },
    "safeway": {
        "months": 3,
        "trended_to": "2023-06-01",
        "effective": "2023-06-01",
        "prior": "2021-01-01",
        "term": 8,  # average, rounded to a whole month as the CDI template asks
        "terms": {6: 0.700548, 12: 0.299452},
        "overall": 0.178272,
        # Exhibit 2's changes, on the dates its Exhibit 4 rate levels move: up to three months after the listed ones
        "changes": {
            "2016-04-02": (-0.11, 0.3717, -0.0372, -0.1394, -0.348, 0.1482, -0.2438),
            "2017-11-03": (0.088, 0.159, -0.006, -0.002, -0.222, 0.016, -0.275),
            "2020-01-16": (0.05, 0.081, -0.027, 0.025, -0.143, -0.05, -0.266),
            "2021-04-03": (-0.089, 0.076, -0.048, 0.098, -0.088, -0.323, -0.11),
        },
    },
}
FILED = {name: json.loads((DATA / f"ca_filing_{name}.json").read_text()) for name in FILINGS}
EACH = [(name, c) for name, d in FILED.items() for c in d]


def moved(day: str, name: str) -> pd.Timestamp:
    return pd.Timestamp(day) + pd.DateOffset(months=FILINGS[name]["months"])


def quarter(q: int, name: str) -> pd.Timestamp:
    return moved(f"{q // 10}-{3 * (q % 10) - 2:02d}-01", name)


def last_year(d: dict) -> int:
    return max(int(y) for y in d["triangles"]["Incurred Loss & DCCE"])


def years_used(d: dict) -> list[int]:
    return [i for i, x in enumerate(d["rate"]["earned_premium"]) if x]


def tables(name: str, c: str) -> dict[str, pd.DataFrame]:
    d, f = FILED[name][c], FILINGS[name]
    t = {k: {int(y): row for y, row in v.items()} for k, v in d["triangles"].items()}
    losses = []
    for y, row in t["Incurred Loss & DCCE"].items():
        for j, incurred in enumerate(row):
            paid, reported, with_pay, without = (
                t[k][y][j]
                for k in (
                    "Paid Loss & DCCE",
                    "Reported Claim Count",
                    "Closed With Payment Claim Count",
                    "Closed Without Payment Claim Count",
                )
            )
            losses.append(
                {
                    "origin_start": pd.Timestamp(y, 1, 1),
                    "evaluation_date": pd.Timestamp(y + j, 12, 31),
                    "paid_loss": paid,
                    "paid_alae": 0.0,
                    "case_loss": incurred - paid,
                    "case_alae": 0.0,
                    "reported": reported,
                    "closed": with_pay + without,
                    "closed_with_pay": with_pay,
                }
            )
    whole = d["premium_quarters"][-24:]  # six full years
    k = list(FILED[name]).index(c)
    return {
        "premium_summary": pd.DataFrame(
            {
                "period_start": [quarter(q, name) for q, *_ in whole],
                "earned_exposure": [e for _, e, _, _ in whole],
                "earned_premium": [p for _, _, p, _ in whole],
                "coverage": c,
            }
        ),
        "loss_summary": pd.DataFrame(losses).assign(coverage=c),
        "rate_changes": pd.DataFrame(
            {"effective_date": [moved(day, name) for day in f["changes"]], "change": [x[k] for x in f["changes"].values()]}
        ),
        "expenses": pd.DataFrame({"calendar_year": [last_year(d)], "category": ["none"], "amount": [0.0]}),
    }


def rebuilt(name: str, c: str) -> FilingRun:
    """The carrier's data and the carrier's selections."""
    d, f = FILED[name][c], FILINGS[name]
    r, used, first = d["rate"], years_used(d), last_year(d) - 5
    premium = sum(r["earned_premium"][i] * r["on_level_factor"][i] * r["premium_trend_factor"][i] + r["fees"][i] for i in used)
    losses = sum(r["losses"][i] * r["development_factor"][i] * r["loss_trend_factor"][i] for i in used)
    level = {first + i: 1.0 for i in range(6)} | {
        first + i: r["on_level_factor"][i] + r["fees"][i] / r["premium_trend_factor"][i] / r["earned_premium"][i] for i in used
    }
    effective = moved(f["trended_to"], name)
    since = pd.Timestamp(f["effective"]) - pd.Timestamp(f["prior"])
    settings = Settings(
        (c,),
        date(last_year(d), 12, 31),
        effective.date(),
        years=len(used),
        term_months=f["term"],
        past_terms=f["terms"],
        ulae_category=None,
        expense_rules={"none": ExpenseRule("earned")},
        method="california",
        california={
            c: California(
                prior_effective=(effective - since).date(),
                ancillary_income=sum(r["ancillary_income"][i] for i in used) / premium,
                **d["department"],
            )
        },
        plan_changes=False,
    )
    chosen = {
        f"development/{c}": tuple(d["selected_development"][:9]),
        f"tail/{c}": d["selected_development"][9],
        f"loss trend/{c}": d["loss_trend"],
        f"premium trend/{c}": d["premium_trend"],
        f"on-level method/{c}": level,
        f"catastrophe ratio/{c}": (r["cat_factor"][used[-1]] - 1) * losses / premium,
    }
    run = FilingRun(settings, tables(name, c), [Choice(k, v, "carrier", "as filed") for k, v in chosen.items()])
    claims = sum(u.claims for u in run[f"ultimates/{c}"] if u.year - first in used)
    standard = claims / d["credibility"] ** 2 if d["credibility"] < 1 else 1.0
    return run.choose("full credibility claims", standard, "carrier", "as filed")


@pytest.fixture(scope="module")
def runs():
    return {(name, c): rebuilt(name, c) for name, c in EACH}


# ---- the whole filing ------------------------------------------------------------


@pytest.mark.parametrize("name, c", EACH)
def test_permitted_range_with_the_carriers_selections(runs, name, c):
    # the template counts trend years in days (2.2502 and 2.0024 years, against 2.25 and 2.0 here), hence the tolerance
    got, d = runs[name, c][f"indication/{c}"], FILED[name][c]
    assert got.credibility == pytest.approx(d["credibility"], abs=1e-9)
    within = FILINGS[name].get("tolerance", 0.001)
    assert got.permitted.maximum == pytest.approx(d["change_at_max"], abs=within)
    assert got.permitted.minimum == pytest.approx(d["change_at_min"], abs=within)


@pytest.mark.parametrize("name", FILINGS)
def test_overall_highest_permitted_change(runs, name):
    weight = {c: d["adjusted_premium"] for c, d in FILED[name].items()}
    overall = sum(w * runs[name, c][f"indication/{c}"].permitted.maximum for c, w in weight.items()) / sum(weight.values())
    assert overall == pytest.approx(FILINGS[name]["overall"], abs=FILINGS[name].get("tolerance", 0.0005))


# ---- what the engine works out from the data ----------------------------------------


@pytest.mark.parametrize("name, c", EACH)
def test_development_factors(runs, name, c):
    got = runs[name, c][f"development/{c}"].averages["volume weighted, last 3"]
    assert got == pytest.approx(FILED[name][c]["selected_development"][:9], rel=1e-9)


def rolling(rows, top, bottom):
    windows = [rows[i - 3 : i + 1] for i in range(3, len(rows))]
    return [sum(r[top] or 0 for r in w) / sum(r[bottom] or 0 for r in w) for w in windows]


@pytest.mark.parametrize("name, c", EACH)
def test_fitted_trends(name, c):
    d = FILED[name][c]
    q = d["loss_quarters"]
    # closed frequency, reported frequency, paid severity, severity with payments of earlier years
    series = rolling(q, 2, 1), rolling(q, 3, 1), rolling(q, 4, 2), rolling(q, 5, 2)
    assert len(d["loss_fits"]) == 5
    for points, filed in d["loss_fits"].items():
        assert [exponential_fit(s, 4, int(points)).annual_change for s in series] == pytest.approx(filed, abs=1e-9)
    premium = rolling(d["premium_quarters"], 3, 1)
    for points, (filed,) in d["premium_fits"].items():
        assert exponential_fit(premium, 4, int(points)).annual_change == pytest.approx(filed, abs=1e-9)


@pytest.mark.parametrize("name, c", EACH)
def test_premium_at_current_rates(runs, name, c):
    d = FILED[name][c]
    got = runs[name, c].choose(f"on-level method/{c}", "parallelogram", "test")[f"on-level/{c}"].value
    for i in years_used(d):
        # CSAA prints Comprehensive's 1.70 as 1.697; Safeway's dates are inferred from its quarterly rate levels
        assert got[last_year(d) - 5 + i] == pytest.approx(d["rate"]["on_level_factor"][i], rel=0.006)


@pytest.mark.parametrize("name, c", EACH)
def test_credibility_leaves_out_claims_closed_without_payment(runs, name, c):
    d = FILED[name][c]
    s, first = runs[name, c][f"losses/{c}"], last_year(d) - 5
    now = triangle(s.assign(paying=s.reported - (s.closed - s.closed_with_pay)), "paying")
    claims = sum(now.latest(first + i)[1] for i in years_used(d))
    assert min(1.0, (claims / 3000) ** 0.5) == pytest.approx(d["credibility"], abs=1e-9)


# ---- the engine's own loss trend, on data nobody tuned it to -------------------------


def quarterly(name: str, c: str) -> pd.DataFrame:
    rows = FILED[name][c]["loss_quarters"][-24:]
    return pd.DataFrame(
        {
            "period_start": [quarter(r[0], name) for r in rows],
            "claims": [r[2] for r in rows],
            "reported": [r[3] for r in rows],
            "loss": [r[4] for r in rows],
            "coverage": c,
        }
    )


@pytest.mark.parametrize("name", ("csaa_exchange", "csaa_exchange_2023"))
@pytest.mark.parametrize("c", ("Bodily Injury", "Property Damage", "Comprehensive"))
def test_a_steady_trend_far_from_recent_years_is_flagged(runs, name, c):
    """A book this large fixes its long-run trend closely, so a check on noise alone let these three pass."""
    given = runs[name, c]
    run = FilingRun(given.settings, given.tables | {"quarterly_losses": quarterly(name, c)})
    trend = run[f"trend/{c}"]
    low, high = trend.range
    assert (high - low) / 2 < 0.03  # not noisy
    assert trend.annual < FILED[name][c]["loss_trend"] and trend.options["reported frequency and severity, 12 points"] > trend.annual + 0.05
    assert any("may be too low" in x for x in trend.concerns)
    assert f"loss trend/{c}" in run.needs_choice
