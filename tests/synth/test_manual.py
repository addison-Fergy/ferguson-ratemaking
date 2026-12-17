"""Generator step 3: rating manual and rate history."""
import pytest

from ferguson_ratemaking.synth import load_carrier
from ferguson_ratemaking.synth.book import draw_book
from ferguson_ratemaking.synth.manual import Manual, build_history, rate_vehicles, tie_out_sample


@pytest.fixture(scope="module")
def history():
    carrier, template = load_carrier("ca_auto_example")
    carrier = carrier.resized(3_000)
    book = draw_book(carrier, template)
    manuals, changes = build_history(carrier, template, book)
    return carrier, template, book, manuals, changes


def test_fast_rater_ties_out_to_the_engine_to_the_cent(history):
    _, _, book, manuals, _ = history
    assert tie_out_sample(manuals[-1], book.vehicles, n=200) == 0
    assert tie_out_sample(manuals[0], book.vehicles, n=200, seed=1) == 0


def test_current_rates_hit_the_average_premium_targets(history):
    _, template, book, manuals, _ = history
    targets = template.raw["manual"]["average_premium_targets"]["values"]
    prem = rate_vehicles(manuals[-1], book.vehicles)
    for cov, target in targets.items():
        avg = prem.loc[book.vehicles[f"has_{cov}"], cov].mean()
        # base rates are whole dollars, so a small base rate cannot land closer than half a dollar's worth
        tol = 0.5 / manuals[-1].base_rates[cov] + 0.005
        assert avg == pytest.approx(target, rel=tol), cov


def test_history_shape(history):
    carrier, _, _, manuals, changes = history
    assert len(manuals) == carrier.rate_changes + 1 and len(changes) == carrier.rate_changes
    assert [m.version for m in manuals] == list(range(carrier.rate_changes + 1))
    assert manuals[0].effective_date == carrier.history_start
    dates = [m.effective_date for m in manuals[1:]]
    assert dates == sorted(dates) and len(set(dates)) == len(dates)
    assert [c.effective_date for c in changes] == dates
    end = carrier.history_start.replace(year=carrier.history_start.year + carrier.years_history)
    assert all(carrier.history_start < d < end for d in dates)


def test_recorded_changes_are_measured_on_the_book(history):
    _, _, book, manuals, changes = history
    for c in changes:
        new = rate_vehicles(manuals[c.version_to], book.vehicles).to_numpy().sum()
        old = rate_vehicles(manuals[c.version_from], book.vehicles).to_numpy().sum()
        assert c.overall_change == pytest.approx(new / old - 1, abs=1e-4)
        assert -0.1 < c.overall_change < 0.2


def test_only_the_named_tables_move(history):
    _, _, _, manuals, changes = history
    for c in changes:
        old, new = manuals[c.version_from], manuals[c.version_to]
        moved = {n for n in new.tables if new.tables[n] != old.tables[n]}
        assert moved == set(c.tables_moved)
        assert (c.kind == "base only") == (not moved)
        assert old.tables["good_driver"] == new.tables["good_driver"]   # the 20% good driver discount never moves


def test_manual_is_not_a_copy_of_the_filed_one(history):
    _, template, _, manuals, _ = history
    filed = template.raw["manual"]["tables"]["years_licensed"]["BI"]
    ours = manuals[-1].tables["years_licensed"]["BI"]
    assert ours.keys() == filed.keys() and ours != filed


def test_rating_plan_follows_the_filed_order(history):
    _, template, _, manuals, _ = history
    plan = manuals[-1].plans()["Comp"]
    names = [s.source.name for s in plan.steps]
    assert names[0] == "Comp base rate" and names[-1] == "Comp good_driver"
    assert "Comp deductible" in names and "Comp abs" not in names   # ABS applies to liability only


def test_manual_round_trips(history):
    _, _, _, manuals, _ = history
    m = manuals[2]
    assert Manual.from_dict(m.to_dict()) == m


def test_same_seed_same_history(history):
    carrier, template, book, manuals, changes = history
    again, again_changes = build_history(carrier, template, book)
    assert [m.to_dict() for m in again] == [m.to_dict() for m in manuals]
    assert again_changes == changes
