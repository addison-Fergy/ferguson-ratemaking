"""Drafts at any time, a final package only when every judgment is approved as it stands."""
from dataclasses import replace
from datetime import date

import pytest

from ferguson_ratemaking.exhibits import final
from ferguson_ratemaking.exhibits.filing import package
from ferguson_ratemaking.exhibits.final import NotReady, blockers, contents, final_package, package_list, package_lists, parse
from ferguson_ratemaking.exhibits.states import UnknownRequirement
from ferguson_ratemaking.modeling.model import RatingModel
from ferguson_ratemaking.modeling.terms import Factor
from ferguson_ratemaking.run.choices import Choice, Pick
from ferguson_ratemaking.run.factors import FactorStudy
from ferguson_ratemaking.run.filing import FilingRun, Settings
from ferguson_ratemaking.run.methods import California
from ferguson_ratemaking.run.store import load_run, replay, save_run

COVERAGES = ("BI", "PD", "MP", "UM", "Comp", "Coll")
GOOD = "PD good_driver"


@pytest.fixture(scope="module")
def run(carrier):
    ticks = iter(range(10_000))
    return FilingRun(Settings(COVERAGES, date(2025, 12, 31), date(2026, 7, 1), years=3, loss_cap=100_000.0), carrier["tables"],
                     [Choice(f"filed change/{c}", 0.05, "actuary", "market") for c in COVERAGES] + [Choice(f"loss trend/{c}", 0.08 if c == "UM" else 0.05, "actuary", "industry trend; too few claims here") for c in COVERAGES],
                     current_plan=carrier["plan"], book=carrier["book"], clock=lambda: f"t{next(ticks)}")


@pytest.fixture(scope="module")
def approved(run):
    return run.approve([r.item for r in run.review()], "Dana", "reviewed line by line")


def test_nothing_is_final_until_everything_is_approved(run, approved):
    draft = package(run)
    assert not draft.final and draft.check().clean  # a draft never waits
    assert {r.status for r in run.review()} == {"open"} and set(run.choices) | {"settings"} <= {r.item for r in run.review()}
    with pytest.raises(NotReady) as e:
        final_package(run)
    assert len(e.value.blockers) == len(run.review()) and "is not approved" in str(e.value)
    assert approved.not_approved == () and blockers(approved) == ()
    done = final_package(approved)
    assert done.package.final and done.package.check().clean and done.package.run_id == approved.id != run.id
    rows = done.package.exhibit("Approvals").rows
    assert len(rows) == len(approved.review()) and {r["by"] for r in rows} == {"Dana"}
    # the numbers are the draft's
    assert done.package.exhibit("Summary") == draft.exhibit("Summary")
    # one left out is enough to stop it
    with pytest.raises(NotReady, match="1 things stand.*tail/BI is not approved"):
        final_package(approved.withdraw_approval("tail/BI", "Dana", "second thoughts"))
    # and an edited final is a draft again
    e = done.package.exhibit("Summary")
    assert not done.package.with_exhibit(e).final


def test_changing_an_approved_number_reopens_it_and_what_rests_on_it(approved):
    status = lambda r: {x.item: x.status for x in r.review() if not x.approved}
    new = approved.choose("tail/PD", 1.02, "actuary", "slow claims")
    assert status(new) == {"tail/PD": "changed", "ultimate method/PD": "changed", "expected loss ratio/PD": "changed", "filed change/PD": "evidence changed"}
    assert any("tail/PD changed after Dana approved it" in b for b in blockers(new))
    # who chose it, or why, is not the number
    assert status(approved.choose("tail/PD", 1.0, "actuary", "no development after ten years")) == {}
    # putting it back restores the approval, and approving the new one settles it
    assert status(new.choose("tail/PD", 1.0, "actuary")) == {}
    assert new.approve(list(status(new)), "Lee").not_approved == ()
    assert [x.by for x in new.approve("tail/PD", "Lee").review() if x.item == "tail/PD"] == ["Lee"]
    # settings, and data that moves a pick, reopen what they touch
    assert "settings" in status(approved.with_settings(years=2))
    t = approved.tables["claim_transactions"]
    more = replace(t, frame=t.frame.assign(paid_loss=t.frame.paid_loss * 1.1)) if hasattr(t, "frame") else t.assign(paid_loss=t.paid_loss * 1.1)
    after = status(approved.with_tables(claim_transactions=more))
    assert after["loss trend/PD"] in ("changed", "evidence changed") and "premium trend/PD" not in after and "profit provision" not in after


def test_approvals_are_saved_with_the_run(approved, tmp_path):
    folder = save_run(approved, tmp_path)
    back = load_run(folder)
    assert back.approvals == approved.approvals and back.not_approved == () and back.id == approved.id and replay(folder).same
    assert load_run(save_run(approved.choose("tail/PD", 1.02, "x"), tmp_path)).not_approved


def test_an_approval_needs_a_person_and_a_judgment(run):
    for who in ("", " ", "engine default"):
        with pytest.raises(ValueError, match="name of the person"):
            run.approve("tail/BI", who)
    with pytest.raises(KeyError, match="nothing called tail/XX"):
        run.approve("tail/XX", "Dana")


def test_a_selection_that_strays_needs_a_reason_and_a_filed_change_must_be_permitted(run):
    import math
    m = RatingModel("m", "poisson", 0.0, (Factor("good_driver", ("N", "Y"), "N"),), ((math.log(0.6),),))
    new = run.with_studies([FactorStudy(GOOD, model="m")], {"m": m}).choose(f"factors/{GOOD}", Pick("current"), "actuary")
    new = new.approve([r.item for r in new.review()], "Dana")
    assert blockers(new) == (f"Factor support, {GOOD}: Y strays from the indication without a reason",)
    ok = new.choose(f"factors/{GOOD}", Pick("current"), "actuary", "the law sets this discount")
    done = final_package(ok)
    assert {"model", "factor change"} & final.situations(ok, done.package) == {"model"}  # current factors kept, so no class plan
    q = California(date(2025, 1, 1), 0.36, 0.036, 0.193, 0.21, 1.07, 0.33, 1.15, 0.86, 0.082, -0.06)
    ca = run.with_settings(method="california", california={c: q for c in COVERAGES}).choose("filed change/PD", 3.0, "actuary")
    # the state gives a range, and nobody has said why this is the change to file
    assert "filed change/PD" in ca.needs_choice and any(b.startswith("filed change/PD is the company's decision") for b in blockers(ca))
    with pytest.raises(ValueError, match="which to file is the company's decision"):
        ca.approve("filed change/PD", "Dana")
    ca = ca.choose("filed change/PD", 3.0, "actuary", "a test of the range")
    ca = ca.approve([r.item for r in ca.review()], "Dana")
    assert "the filed change for PD is outside the range California permits" in blockers(ca)


def test_the_package_list_sets_the_states_documents_beside_the_engines(run, approved):
    pack = package(run)
    by = {e.document.id: e for e in contents(run, pack)}
    assert by["exhibit 7"].status == "numbers ready" and len(by["exhibit 7"].exhibits) == 2 * len(COVERAGES)
    assert by["exhibit 2"].exhibits == ("Rate history",) and by["exhibit 3"].exhibits == ("Policy terms",)
    assert by["affidavit"].status == "to do" and by["affidavit"].next == "sign"
    assert by["exhibit 15"].document.title == "Rate Classification Relativities" and by["exhibit 13"].status == "not needed"
    assert by["class plan application"].status == "not needed" and by["model forms"].status == "not needed"
    assert {e.document.id: e for e in contents(run, pack, also=["variance"], supplied=["affidavit"])}["exhibit 13"].status == "to do"
    # a changed factor calls for the class plan too
    t = run.current_plan.table(GOOD)
    changed = run.with_new_factors([t.with_values({"Y": 0.79})])
    by = {e.document.id: e for e in contents(changed, package(changed))}
    assert by["class plan application"].status == "to do" and by["class plan exhibit 12"].status == "numbers ready" and "new table/" + GOOD in changed.not_approved
    done = final_package(approved, supplied=["affidavit"])
    assert "affidavit" not in {e.document.id for e in done.outstanding} and "memorandum" in {e.document.id for e in done.outstanding}
    assert len(done.package.exhibit("Contents").rows) == sum(e.status != "not needed" for e in done.contents)


def test_every_list_has_its_source_and_only_names_documents_the_engine_can_make(run):
    pack = package(run, maximum_increase=0.05)
    for docs in package_lists().values():
        for d in docs:
            assert d.source and d.url.startswith("https://") and d.asks
            assert d.confirmed or d.note
    assert not any(e.missing for e in contents(run, pack) if e.document.id in ("exhibit 2", "exhibit 7", "exhibit 8", "exhibit 19"))
    q = California(date(2025, 1, 1), 0.36, 0.036, 0.193, 0.21, 1.07, 0.33, 1.15, 0.86, 0.082, -0.06)  # its numbered exhibits come with its method
    run = run.with_settings(method="california", california={c: q for c in COVERAGES})
    pack = package(run, maximum_increase=0.05)
    bad = {e.document.id: e.missing for e in contents(run, pack, also=["factor change", "rule change"]) if e.missing and e.document.id != "class plan exhibit 6"}
    assert bad == {}
    with pytest.raises(UnknownRequirement, match="has to be researched"):
        package_list("TX", "personal auto")
    with pytest.raises(UnknownRequirement):
        final_package(run, state="NV")
    with pytest.raises(KeyError, match="unknown"):
        contents(run, pack, supplied=["exhibit 99"])
    with pytest.raises(ValueError, match="unknown situation"):
        parse([{"state": "X", "line": "y", "documents": [{"id": "a", "when": "sometimes", "who": "form"}]}])
