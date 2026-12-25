"""A year with premium and no claims is experience: it stays in the answer at zero, whichever year it is."""
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from ferguson_ratemaking.data.aggregate import triangle
from ferguson_ratemaking.data.schema import ColumnMapping, load
from ferguson_ratemaking.data.summary import summarize
from ferguson_ratemaking.development import AVERAGES, Triangle, geometric_average, simple_average, volume_weighted_average
from ferguson_ratemaking.exhibits.filing import development_exhibit, ultimate_exhibit
from ferguson_ratemaking.run.choices import Choice, Pick
from ferguson_ratemaking.run.filing import FilingRun, Settings
from ferguson_ratemaking.run.graph import StepFailed
from ferguson_ratemaking.run.steps_experience import development_averages

END = date(2025, 12, 31)
SETTINGS = Settings(("PD",), END, date(2026, 7, 1), years=3, loss_cap=100_000.0, plan_changes=False,
                    accepted={"a year of claims is missing": "removed on purpose"})
CHOICES = [Choice("loss trend/PD", 0.05, "test"), Choice("on-level method/PD", "parallelogram", "test")]


@pytest.fixture(scope="module")
def frames(carrier):
    return {k: getattr(t, "frame", t) for k, t in carrier["tables"].items()}


def without(frames, *years):
    c = frames["claims"]
    c = c[~((c.coverage == "PD") & c.loss_date.dt.year.isin(years))]
    t = frames["claim_transactions"]
    return frames | {"claims": c, "claim_transactions": t[t.claim_id.isin(c.claim_id)]}


def totals(tables):
    out = summarize(tables, END, cap=100_000.0) | {k: tables[k] for k in ("rate_changes", "expenses")}
    return {k: load(t, ColumnMapping(k, {c: c for c in t})) if k in ("premium_summary", "loss_summary", "quarterly_losses") else t for k, t in out.items()}


@pytest.mark.parametrize("empty", [2021, 2023, 2024, 2025])
@pytest.mark.parametrize("path", ["detail", "totals"])
def test_an_empty_year_stays_at_zero(frames, empty, path):
    tables = without(frames, empty)
    run = FilingRun(SETTINGS, tables if path == "detail" else totals(tables), CHOICES)
    ult = {u.year: u for u in run["ultimates/PD"]}
    assert sorted(ult) == [2021, 2022, 2023, 2024, 2025]
    assert (ult[empty].reported, ult[empty].selected, ult[empty].claims) == (0, 0, 0)
    i = run["indication/PD"]
    assert [y.year for y in i.exhibit.years] == [2023, 2024, 2025]
    assert i.claims == sum(ult[y].claims for y in (2023, 2024, 2025))
    (found,) = run["data checks"].of("a year of claims is missing")
    assert found.severity == "error" and found.examples == (f"PD {empty}",)
    tri, factors = development_exhibit(run, "PD")
    assert len(tri.rows) == 5 and len(ultimate_exhibit(run, "PD").rows) == 5


def test_the_empty_latest_year_lowers_the_answer(frames):
    """The premium of the empty year is in the loss ratio, and no older year takes its place."""
    run = FilingRun(SETTINGS, without(frames, 2025), CHOICES)
    years = run["indication/PD"].exhibit.years
    assert years[-1].projected_premium > 0 and years[-1].projected_loss_ratio == 0
    assert run["indication/PD"].indicated_change < FilingRun(SETTINGS, frames, CHOICES)["indication/PD"].indicated_change


@pytest.mark.parametrize("method", ["bornhuetter-ferguson", "cape cod", "benktander"])
def test_expected_loss_methods_still_expect_something(frames, method):
    ult = FilingRun(SETTINGS, without(frames, 2025), [*CHOICES, Choice("ultimate method/PD", method, "test")])["ultimates/PD"]
    assert ult[-1].year == 2025 and ult[-1].reported == 0 and ult[-1].selected > 0


def test_loads_use_the_same_years(frames):
    c, t = frames["claims"], frames["claim_transactions"]
    big = c[(c.coverage == "PD") & (c.loss_date.dt.year == 2022)].claim_id.iloc[0]
    t = t.assign(paid_loss=t.paid_loss.where(t.claim_id != big, 500_000.0))
    tables = without(frames | {"claim_transactions": t}, 2025)
    load_over = lambda label: FilingRun(SETTINGS, tables, [*CHOICES, Choice("excess load/PD", Pick(label), "test")])["loads/PD"]["excess"].value
    assert load_over("last 3 years") == 0.0  # 2022 is the fourth year back
    assert load_over("all years") > 0


def test_a_busy_coverage_without_a_year_stops_the_run(frames):
    """Claims under another coverage name must not pass as a year without losses."""
    with pytest.raises(StepFailed, match="no PD claims in 2025.* under another coverage name"):
        FilingRun(replace(SETTINGS, accepted=None), without(frames, 2025), CHOICES)["indication/PD"]


def test_a_small_coverage_without_a_year_only_warns(frames):
    c = frames["claims"]
    few = c[(c.coverage == "PD") & (c.loss_date.dt.year < 2025)].groupby(c.loss_date.dt.year).head(3)
    c = pd.concat([c[c.coverage != "PD"], few])
    t = frames["claim_transactions"]
    run = FilingRun(replace(SETTINGS, accepted=None), frames | {"claims": c, "claim_transactions": t[t.claim_id.isin(c.claim_id)]}, CHOICES)
    assert run["indication/PD"].exhibit.years[-1].year == 2025
    (found,) = run["data checks"].of("a year without claims")
    assert found.severity == "warning" and found.examples == ("PD 2025",)


def test_complete_books_raise_nothing(frames):
    report = FilingRun(SETTINGS, frames, CHOICES)["data checks"]
    assert not report.of("a year without claims") and not report.of("a year of claims is missing")


def test_a_factor_of_zero_is_named(frames):
    tables = totals(frames)
    s = tables["loss_summary"].frame.copy()
    later = s.evaluation_date.dt.year > s.origin_start.dt.year
    s.loc[later, ["paid_loss", "paid_alae", "case_loss", "case_alae"]] = 0.0
    with pytest.raises(StepFailed, match="running totals"):
        FilingRun(SETTINGS, tables | {"loss_summary": s}, CHOICES)["development/PD"]


def test_the_triangle_takes_years_from_the_caller():
    s = pd.DataFrame({"origin_start": pd.to_datetime(["2022-01-01"] * 3 + ["2023-01-01"] * 2), "age": [12, 24, 36, 12, 24],
                      "evaluation_date": pd.to_datetime(["2022-12-31", "2023-12-31", "2024-12-31", "2023-12-31", "2024-12-31"]), "x": [1.0, 2, 3, 4, 5]})
    assert triangle(s, "x").rows == {2022: (1, 2, 3), 2023: (4, 5)}
    assert triangle(s, "x", years=(2021, 2024)).rows == {2021: (0, 0, 0), 2022: (1, 2, 3), 2023: (4, 5), 2024: (0,)}
    late = triangle(s[s.age > 12], "x", years=(2024,))  # nothing was ever known at 12 months
    assert late.ages == (12, 24, 36) and late.rows[2024] == (0,)


def test_averages_leave_out_a_year_with_nothing_to_grow_from():
    tri = Triangle((12, 24), {1: (100.0, 150.0), 2: (0.0, 0.0), 3: (100.0, 250.0), 4: (0.0, 40.0), 5: (10.0,)})
    assert tri.link_ratios() == {1: [1.5], 2: [None], 3: [2.5], 4: [None], 5: [None]}
    assert simple_average(tri, 0) == 2.0
    assert volume_weighted_average(tri, 0) == 440 / 200  # late first reports are still growth
    averages = development_averages(tri)
    assert averages["simple, all years"] == (2.0,) and averages["volume weighted, all years"] == (2.2,)
    assert all(f(Triangle((12, 24), {1: (4.0, 8.0), 2: (4.0, 8.0), 3: (4.0, 8.0)}), 0) == pytest.approx(2.0) for f in AVERAGES.values())


def test_a_triangle_of_yearly_amounts_is_named():
    with pytest.raises(ValueError, match="running totals"):
        geometric_average(Triangle((12, 24), {1: (100.0, -5.0)}), 0)
    assert geometric_average(Triangle((12, 24), {1: (100.0, 0.0), 2: (100.0, 90.0)}), 0) == 0.0


def test_an_empty_first_year_counts_too(frames):
    """With more years asked for than there are, the empty first year still counts."""
    i = FilingRun(replace(SETTINGS, years=5), without(frames, 2021), CHOICES)["indication/PD"]
    assert [y.year for y in i.exhibit.years] == [2021, 2022, 2023, 2024, 2025]
