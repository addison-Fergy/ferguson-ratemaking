"""The four filings of ``test_serff_ca_rate_filings``, given to ``FilingRun`` as they are.

One run per filing with every coverage in it: the filing's own year end, its own
number of years by coverage, a table of fees, no expense table, and
California's credibility standards left on their defaults. Nothing is moved,
folded in or scaled. The carrier's selections go in through the run's choices.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from ferguson_ratemaking.exhibits.filing import package
from ferguson_ratemaking.run.choices import Choice, Pick
from ferguson_ratemaking.run.filing import FilingRun, Settings
from ferguson_ratemaking.run.methods import California
from ferguson_ratemaking.run.store import replay, save_run

from .test_serff_ca_rate_filings import EACH, FILED, FILINGS, last_year, years_used

ENDS = {"csaa": "2024-03-31", "csaa_exchange": "2023-12-31", "csaa_exchange_2023": "2023-09-30", "safeway": "2022-09-30"}


def year(name: str, y: int, age: int = 0) -> pd.Timestamp:
    """First day of the year the filing calls ``y``, or the last day of its (age+1)th twelve months."""
    end = pd.Timestamp(ENDS[name])
    last = max(last_year(d) for d in FILED[name].values())
    first = end + pd.Timedelta(days=1) - pd.DateOffset(years=last - y + 1)
    return first if not age else first + pd.DateOffset(years=age) - pd.Timedelta(days=1)


def day(q: int) -> pd.Timestamp:
    return pd.Timestamp(q // 10, 3 * (q % 10) - 2, 1)


def tables(name: str) -> dict[str, pd.DataFrame]:
    premium, losses, quarters, rates, fees = [], [], [], [], []
    for k, (c, d) in enumerate(FILED[name].items()):
        premium += [{"period_start": day(q), "coverage": c, "earned_exposure": e, "earned_premium": p} for q, e, p, _ in d["premium_quarters"]]
        quarters += [
            {"period_start": day(q), "coverage": c, "claims": n, "reported": r, "loss": x, "closed_loss": all_paid}
            for q, _, n, r, x, all_paid in d["loss_quarters"]
        ]
        t = {n: {int(y): row for y, row in v.items()} for n, v in d["triangles"].items()}
        for y, row in t["Incurred Loss & DCCE"].items():
            for j, incurred in enumerate(row):
                paid, reported, with_pay, without = (
                    t[n][y][j] for n in ("Paid Loss & DCCE", "Reported Claim Count", "Closed With Payment Claim Count", "Closed Without Payment Claim Count")
                )
                losses.append(
                    {"origin_start": year(name, y), "evaluation_date": year(name, y, j + 1), "coverage": c, "paid_loss": paid, "paid_alae": 0.0}
                    | {"case_loss": incurred - paid, "case_alae": 0.0, "reported": reported, "closed": with_pay + without, "closed_with_pay": with_pay}
                )
        rates += [{"effective_date": pd.Timestamp(when), "coverage": c, "change": x[k]} for when, x in FILINGS[name]["changes"].items()]
        fees += [{"period_start": year(name, last_year(d) - 5 + i), "coverage": c, "amount": d["rate"]["fees"][i]} for i in years_used(d)]
    return {
        "premium_summary": pd.DataFrame(premium),
        "loss_summary": pd.DataFrame(losses),
        "quarterly_losses": pd.DataFrame(quarters),
        "rate_changes": pd.DataFrame(rates),
        "fees": pd.DataFrame(fees),
    }


def already_restated(name: str) -> dict[str, pd.DataFrame]:
    """The carrier's own premium at current rates by quarter, and no history of rate changes."""
    t = tables(name)
    del t["rate_changes"]
    restated = [x for d in FILED[name].values() for _, _, _, x in d["premium_quarters"]]
    return t | {"premium_summary": t["premium_summary"].assign(on_level_premium=restated)}


def settings(name: str) -> Settings:
    f, effective, law = FILINGS[name], pd.Timestamp(FILINGS[name]["trended_to"]), {}
    since = pd.Timestamp(f["effective"]) - pd.Timestamp(f["prior"])
    for c, d in FILED[name].items():
        r, used = d["rate"], years_used(d)
        premium = sum(r["earned_premium"][i] * r["on_level_factor"][i] * r["premium_trend_factor"][i] + r["fees"][i] for i in used)
        law[c] = California(
            prior_effective=(effective - since).date(), ancillary_income=sum(r["ancillary_income"][i] for i in used) / premium, **d["department"]
        )
    return Settings(
        tuple(FILED[name]),
        date.fromisoformat(ENDS[name]),
        effective.date(),
        years={c: len(years_used(d)) for c, d in FILED[name].items()},
        term_months=f["term"],
        past_terms=f["terms"],
        method="california",
        california=law,
        trend_period=f.get("trend_period"),
        plan_changes=False,
    )


def selections(name: str) -> list[Choice]:
    out = []
    for c, d in FILED[name].items():
        r, used, first = d["rate"], years_used(d), last_year(d) - 5
        premium = sum(r["earned_premium"][i] * r["on_level_factor"][i] * r["premium_trend_factor"][i] + r["fees"][i] for i in used)
        losses = sum(r["losses"][i] * r["development_factor"][i] * r["loss_trend_factor"][i] for i in used)
        chosen = {
            "tail": d["selected_development"][9],
            "loss trend": d["loss_trend"],
            "premium trend": d["premium_trend"],
            "on-level method": {first + i: (r["on_level_factor"][i] if i in used else 1.0) for i in range(6)},
            "catastrophe ratio": (r["cat_factor"][used[-1]] - 1) * losses / premium,
        }
        out += [Choice(f"{k}/{c}", v, "carrier", "as filed") for k, v in chosen.items()]
    return out


@pytest.fixture(scope="module")
def runs():
    return {name: FilingRun(settings(name), tables(name), selections(name)) for name in FILINGS}


@pytest.mark.parametrize("name, c", EACH)
def test_permitted_range(runs, name, c):
    got, d = runs[name][f"indication/{c}"], FILED[name][c]
    within = FILINGS[name].get("tolerance", 0.002)  # a day in the trend period moves Safeway's collision, up 88%, by 0.0016
    assert got.credibility == pytest.approx(d["credibility"], abs=1e-9)  # 3,000 claims, without those closed for nothing
    assert got.permitted.maximum == pytest.approx(d["change_at_max"], abs=within)
    assert got.permitted.minimum == pytest.approx(d["change_at_min"], abs=within)


@pytest.mark.parametrize("name", FILINGS)
def test_overall_highest_permitted_change(runs, name):
    weight = {c: d["adjusted_premium"] for c, d in FILED[name].items()}
    overall = sum(w * runs[name][f"indication/{c}"].permitted.maximum for c, w in weight.items()) / sum(weight.values())
    assert overall == pytest.approx(FILINGS[name]["overall"], abs=FILINGS[name].get("tolerance", 0.0005))


@pytest.mark.parametrize("name, c", EACH)
def test_default_development_is_the_factor_filed(runs, name, c):
    assert list(runs[name][f"development/{c}"].selected)[:9] == pytest.approx(FILED[name][c]["selected_development"][:9], rel=1e-9)


@pytest.mark.parametrize("name, c", EACH)
def test_every_fitted_premium_trend(runs, name, c):
    got = FilingRun(runs[name].settings, already_restated(name))[f"premium series/{c}"].options
    for points, (filed,) in FILED[name][c]["premium_fits"].items():
        assert got[f"{points} points"] == pytest.approx(filed, abs=1e-9)


@pytest.mark.parametrize("name", FILINGS)
def test_the_run_starts_from_a_trend_the_state_allows(name):
    run = FilingRun(settings(name), tables(name))
    for c in FILED[name]:
        view, loss, premium = run[f"growth/{c}"], run[f"trend/{c}"], run[f"premium trend/{c}"]
        chosen = next(o for o in view.options if o.label == view.recommended)
        assert (loss.annual, premium.annual) == pytest.approx((chosen.loss, chosen.premium)) and premium.label == f"{chosen.points} points"
        assert abs(chosen.net - view.estimate_net) == min(abs(o.net - view.estimate_net) for o in view.options)
        assert len(view.reasons) >= 3
    worth = [x.points for x in run.concerns if x.points is not None]
    assert worth == sorted(worth, reverse=True) and min(worth) >= 0.02
    assert all(x.points < 0.02 for x in run.small_concerns)


def test_choosing_another_allowed_trend_moves_both():
    run = FilingRun(settings("csaa"), tables("csaa"))
    c = "Collision"
    rows = run.growth_options(c)
    assert [r["net"] for r in rows] == sorted(r["net"] for r in rows) and sum(r["recommended"] for r in rows) == 1 == sum(r["chosen"] for r in rows)
    pick = next(r for r in rows if not r["chosen"] and r["premium trend"] == "24 points")
    after = run.choose_growth(c, pick["trend"], "actuary", "the longest view")
    assert after[f"indication/{c}"].permitted.maximum == pytest.approx(pick["change"])
    assert after[f"premium trend/{c}"].label == "24 points" and after[f"trend/{c}"].label == pick["trend"]
    with pytest.raises(ValueError, match="not an allowed trend"):
        run.choose_growth(c, "none", "actuary")
    # a loss trend with a premium trend over other points is allowed only with a variance
    odd = after.choose(f"premium trend/{c}", Pick("8 points"), "actuary", "test")
    assert any("needs a variance" in x.message and x.item == f"loss trend/{c}" for x in odd.concerns)
    assert not any("needs a variance" in x.message for x in after.concerns)


def test_no_rate_history_when_premium_comes_restated():
    run = FilingRun(settings("safeway"), already_restated("safeway"))
    level = run["on-level/BI"].value
    first = last_year(FILED["safeway"]["BI"]) - 5
    for i in years_used(FILED["safeway"]["BI"]):
        assert level[first + i] == pytest.approx(FILED["safeway"]["BI"]["rate"]["on_level_factor"][i], rel=0.01)


def test_exhibits_and_a_saved_run(runs, tmp_path):
    run = runs["csaa"].complete()
    p = package(run)
    assert p.check().clean
    titles = {e.title for e in p.exhibits}
    assert {"Annual premium trend at current rates, Bodily Injury", "Trends the state allows, Bodily Injury"} <= titles
    assert replay(save_run(run, tmp_path)).same
    assert np.isfinite(run["overall change"]["indicated"])
