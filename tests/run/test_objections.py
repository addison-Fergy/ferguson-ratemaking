"""Objection letters: reading them, expecting them, and drafting answers that say only what the run knows."""
from dataclasses import replace
from datetime import date, datetime

import pytest

from ferguson_ratemaking.exhibits.filing import package
from ferguson_ratemaking.objections import draft_reply, filings_read, likely_objections, objections_exhibit, read_letter, read_workbook, state_checks, topic, topics
from ferguson_ratemaking.objections.bank import parse
from ferguson_ratemaking.california import years_needed
from ferguson_ratemaking.objections.evidence import EVIDENCE
from ferguson_ratemaking.objections.letters import coverages_in, match
from ferguson_ratemaking.objections.state_checks import diagonal_changes
from ferguson_ratemaking.run.choices import Choice, Pick
from ferguson_ratemaking.run.filing import FilingRun, Settings

COVERAGES = ("BI", "PD", "MP", "UM", "Comp", "Coll")
LETTER = """
Objection Letter Date                              06/16/2023
Dear Filer,
   Introduction:
Thank you for your application. However, to meet basic compliance for this filing, please respond to the objection(s) below.
   Objection 1
         Comments: Coverage/Form/Program 1: BI
1. Why did the Company choose the 16 point annual trend? Why is this the most
actuarially sound choice?
2. Annual Paid Losses & DCCE does not match between Exhibit 7 (Converted) and Exhibit 8 for years 20173, 20183, and
20213.
Coverage/Form/Program 2: PD
1. Please explain why the closing rate in the latest two diagonals is lower than before.
   Objection 2
         - New Prior Approval Rate Application (Supporting Document)
         Comments: Please update Exhibit 20 to include the following:
1. Number of policies
2. Current average premium
   Objection 3
         Comments: What is the capital of France?
   Conclusion:
   Sincerely,
   The Department
"""


# ---- reading a letter --------------------------------------------------------------------

def test_a_letter_becomes_its_questions():
    q = read_letter(LETTER)
    assert [x.number for x in q] == ["1.1", "1.2", "1.1", "2", "3"]
    assert [x.topic.id if x.topic else None for x in q] == ["trend selection", "exhibit 7 against exhibit 8", "changing development", "exhibit 20", None]
    assert [x.coverages for x in q] == [("BI",), ("BI",), ("PD",), (), ()]
    assert q[0].text.endswith("actuarially sound choice?") and q[1].periods == ("20173", "20183", "20213") and q[1].exhibits == ("7", "8")
    assert "2. Current average premium" in q[3].text  # the list belongs to the question above it


def test_coverage_names():
    assert coverages_in("Uninsured Motorist Bodily Injury") == ("UM",) and coverages_in("Uninsured Motorist Property Damage") == ("UMPD",)
    assert coverages_in("BI, PD and Collision") == ("BI", "PD", "Coll") and coverages_in("Medical Payments") == ("MP",)


def test_a_waiver_request_is_one_question():
    q = read_letter("Our records indicate that the deemer date is May 1. We ask for a waiver.\n(1) Send it on letterhead.\n(2) Include the file number.")
    assert len(q) == 1 and q[0].topic.id == "deemer waiver"


# ---- the bank -----------------------------------------------------------------------------

def test_the_bank_holds_together():
    assert len(topics()) > 50 and filings_read() == 34
    for t in topics():
        assert set(t.evidence) <= set(EVIDENCE) and 0 <= t.filings <= filings_read() and t.prevent
        assert bool(t.opening) <= bool(t.evidence)  # nothing is claimed to be shown where the engine has nothing to show
        for x in t.examples:
            assert match(x.question)[0].id == t.id
    with pytest.raises(KeyError):
        topic("no such thing")
    row = {"id": "a", "title": "", "stage": "nowhere", "patterns": []}
    with pytest.raises(ValueError, match="unknown stage"):
        parse({"topics": [row]})


# ---- a filled workbook ----------------------------------------------------------------------

def test_reading_a_filled_template(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    general, prem, dev, loss = wb.active, wb.create_sheet("3.Exhibit 5"), wb.create_sheet("5.Exhibit 7 - Annual"), wb.create_sheet("6.Exhibit 8")
    general.title = "1.General"
    for r, row in enumerate([("Proposed Effective Date", datetime(2026, 1, 1)), ("Detailed Line Description",), (), (), ("", "", "BI"), (), *((),) * 10,
                             ("Most Recent Fiscal Period in Loss and Premium Trend", "", 20244), ("What is the average policy term", "", 6),
                             ("Does Exhibit 7 - Paid Claim Counts include Closed without Payment?", "", "No"), ("Does the Company-Specific Loss Trend Data include DCCE?", "", "Includes")], 1):
        for c, v in enumerate(row, 1):
            general.cell(r, c, v)
    quarters = [20231, 20232, 20233, 20234, 20241, 20242, 20243, 20244]
    for sheet, heading in ((prem, 6), (loss, 5)):
        sheet.cell(heading, 2, "BI")
        sheet.cell(10, 2, "Calendar YYYYQ")
    for i, q in enumerate(quarters):
        for c, v in ((2, q), (4, 100), (5, 5000), (6, 5000)):
            prem.cell(11 + i, c, v)
        for c, v in ((2, q), (4, 100), (5, 5), (6, 6), (7, 0 if q == 20232 else 250), (8, 0 if q == 20232 else 260)):
            loss.cell(11 + i, c, v)
    dev.cell(5, 2, "BI")
    dev.cell(8, 2, "Selected Ultimate Loss"), dev.cell(8, 4, "Paid - Loss & DCCE")
    row = 30
    for name, new, late in (("Paid Loss & DCCE", 400, 350), ("Reported Claim Count", 20, 4), ("Paid Claim Count", 15, 5), ("Closed Without Payment Claim Count", 6, 0)):
        dev.cell(row, 1, f"Non-Catastrophe {name} Development - Annual Triangles")
        dev.cell(row + 2, 2, "Fiscal Accident Year")
        dev.cell(row + 3, 2, 20234), dev.cell(row + 3, 4, new), dev.cell(row + 3, 5, new + late)
        dev.cell(row + 4, 2, 20244), dev.cell(row + 4, 4, new)
        row += 20
    wb.save(tmp_path / "std.xlsx")
    e = read_workbook(tmp_path / "std.xlsx")
    c = e["BI"]
    assert e.effective == date(2026, 1, 1) and e.latest_quarter == 20244 and e.term_months == 6 and e.paid_counts_include_unpaid is False
    assert list(c.losses.index) == quarters and c.losses.reported.sum() == 48 and c.basis == "Paid - Loss & DCCE"
    assert c.triangles["paid"] == {20234: (400.0, 750.0), 20244: (400.0,)}
    assert diagonal_changes(c.triangles["paid"]) == {20234: 400.0, 20244: 750.0}
    found = {f.topic: f for f in state_checks(e) if f.must_fix}
    # 15 paid and 6 closed for nothing are more than 20 reported, and 20 and 6 more than 24
    assert found["claim counts out of order"].cells == ((20234, 12), (20234, 24), (20244, 12))
    assert found["closed claims without dollars"].cells == (20232,)
    gap = next(f for f in state_checks(e) if f.message.startswith("paid losses differ"))
    assert gap.cells == (20234, 20244) and gap.size == pytest.approx(350 / 750)  # 400 against three quarters of 250
    openpyxl.Workbook().save(tmp_path / "other.xlsx")
    with pytest.raises(ValueError, match="not a filled Standard Exhibits Template"):
        read_workbook(tmp_path / "other.xlsx")


def test_years_needed():
    assert years_needed([100, 3000], 3000) == 1  # the latest year is enough
    assert years_needed([900, 900, 2400], 3000) == 2
    assert years_needed([10] * 3 + [900] * 3, 3000) == 3  # never fully credible in three: three
    assert years_needed([60] * 8, 3000) == 4  # 187.5 claims are 25% credible
    assert years_needed([1] * 8, 3000) == 6


# ---- on a filing run -----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def run(carrier):
    return FilingRun(Settings(COVERAGES, date(2025, 12, 31), date(2026, 7, 1), years=3), carrier["tables"],
                     [Choice(f"filed change/{c}", 0.12, "actuary", "market") for c in COVERAGES]
                     + [Choice("loss trend/BI", 0.06, "actuary", "Attorney involvement rose from 40% to 55% of claims since 2022")],
                     current_plan=carrier["plan"], book=carrier["book"], clock=lambda: "now")


@pytest.fixture(scope="module")
def pack(run):
    return package(run)


def test_flags_come_in_order_and_say_what_is_missing(run, pack):
    flags = likely_objections(run, pack)
    order = [("fix", "explain", "expect").index(f.kind) for f in flags]
    assert order == sorted(order) and len({f.topic.id for f in flags}) == len(flags)
    by = {f.topic.id: f for f in flags}
    size = by["size of the change"]
    assert "+12.0%" in size.message and set(size.waiting) == {f"filed change/{c}" for c in COVERAGES}  # "market" is no reason
    trend = by["trend selection"]
    assert "loss trend/BI" not in trend.waiting and "loss trend/PD" in trend.waiting and not trend.answered
    assert by["deemer waiver"].kind == "expect" and "Affidavit" in by["missing exhibits"].message
    assert "factor weights" not in by  # no factors are being changed
    table = objections_exhibit(flags)
    assert len(table.rows) == len(flags) and "Likely question" in table.text()


def test_giving_the_reasons_settles_a_flag(run):
    why = "Repair costs per claim rose 9% a year since 2022 on this book"
    for c in COVERAGES:
        run = run.choose(f"loss trend/{c}", 0.05, "actuary", why).choose(f"premium trend/{c}", 0.01, "actuary", why)
    assert next(f for f in likely_objections(run) if f.topic.id == "trend selection").answered


def test_a_draft_says_what_the_run_knows_and_no_more(run, pack):
    d = draft_reply(LETTER, run, pack, filing="ABCD-1", letter_date="06/16/2023")
    trend, ties, closing, impact, other = d.answers
    assert trend.coverages == ("BI",) and "BI: losses +6.0% a year (entered by hand)" in trend.text
    assert "Attorney involvement rose from 40% to 55%" in trend.text  # the recorded reason, word for word
    assert closing.coverages == ("PD",) and "why the development for PD was chosen" in closing.text
    n, a, b = len(pack.impact.rows), pack.impact.current.sum(), pack.impact.proposed.sum()
    assert f"{n:,} policies in force: premium {a:,.0f} now and {b:,.0f} proposed" in impact.text
    assert ties.evidence[0].lines and "Exhibit 8" in ties.text
    assert d.unmatched == (other.question,) and other.gaps and not other.evidence
    said = d.text()
    assert said.startswith("DRAFT, not reviewed.") and all("> " + line in said for a in d.answers for line in a.question.text.split("\n"))
    assert "For the signer" not in said and "For the signer" in d.text(notes=True)
    assert {number for number, _ in d.open} >= {"1.1", "2", "3"} and said.count("[TO ADD:") == len(d.open)
    with pytest.raises(ValueError, match="no question"):
        draft_reply("Dear Filer,\nSincerely,", run)


def test_numbers_already_given_are_pointed_to(run):
    d = draft_reply("1. Why was this trend selected for BI?\n2. Please justify the BI loss trend selected.", run)
    assert "The numbers are in the answer to question 1." in d.answers[1].text and "+6.0%" not in d.answers[1].text


def test_a_letter_about_another_trend_is_noticed(run):
    now = run.choose("loss trend/PD", Pick("frequency and severity, 12 points"), "actuary", "Steady growth in parts prices over the last 12 quarters")
    a = draft_reply("1. Why was the 20 pt trend selected for PD?", now).answers[0]
    assert any("the letter says 20 points and this run uses 12" in g for g in a.gaps)


def test_a_coverage_the_run_does_not_have(run):
    a = draft_reply("1. Why was this trend selected for Rental?", run).answers[0]
    assert any("Rental: the question names it" in g for g in a.gaps)


def test_every_kind_of_evidence_reads_the_run(run, pack):
    from ferguson_ratemaking.objections.evidence import Source

    bare, full = Source.of(run), Source.of(run, pack)
    for name, f in EVIDENCE.items():
        for s in (bare, full):
            e = f(s, "BI")
            assert e.lines or e.missing, name
            made = {d.id for d in pack.documents}
            assert not e.lines or name == "factors" or set(e.exhibits) <= made | {"Contents", "Allowed trends, BI"}, (name, set(e.exhibits) - made)


def test_the_states_exhibit_numbers_are_cited_when_the_package_has_them(run, pack):
    from ferguson_ratemaking.objections.evidence import Source

    one = pack.exhibits[0]
    made = replace(pack, exhibits=(*(e for e in pack.exhibits if not e.id.startswith(("Exhibit 14", "Exhibit 20"))),
                                   *(replace(one, id=i) for i in ("Exhibit 14", "Exhibit 14 base rates", "Exhibit 20", "Exhibit 20, BI"))))
    s = Source.of(run, made)
    assert EVIDENCE["base rates"](s, "BI").exhibits == ("Exhibit 14", "Exhibit 14 base rates")
    assert EVIDENCE["impact"](s, "BI").exhibits == ("Exhibit 20", "Exhibit 20, BI")
