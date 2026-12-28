"""A California rate filing as a folder: the state's forms filled in, the memorandum, the exhibits, and what is still missing.

``prepare`` does the work and ``RateFiling.write`` saves it. The blank forms are
not part of this package, because the Department replaces them often and turns
away old ones; pass the paths of the current ones from its website.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..exhibits.california import NOT_APPLICABLE
from ..exhibits.consistency import ConsistencyReport
from ..exhibits.filing import Package, package
from ..exhibits.sheet import Column, Exhibit, exhibit
from ..forms import ca_application, ca_rate_template, ca_standard_exhibits
from ..forms.questions import WHO, Filled, Missing, Question
from ..run.filing import FilingRun
from . import ca_memorandum, excel, word
from .writeup import Writeup

FORMS = {  # name -> (questions, file name)
    "rate template": (ca_rate_template.QUESTIONS, "Prior Approval Rate Template"),
    "standard exhibits": (ca_standard_exhibits.QUESTIONS, "Standard Exhibits Template"),
    "stacked rate changes": (ca_application.STACKED_QUESTIONS, "Stacked Rate Change Template"),
    "application": (ca_application.QUESTIONS, "Prior Approval Rate Application"),
}
EXTRA = {"standard exhibits": ca_standard_exhibits.BY_COVERAGE, "application": ca_application.OWN}
STATE = ("Exhibit 4", "Exhibit 6", "Exhibit 9", "Exhibit 11", "Exhibit 12", "Exhibit 14", "Exhibit 15", "Exhibit 20")  # the numbered exhibits the templates do not make
CARRIER_DOCUMENTS = {  # checklist documents only a person or the insurer can finish -> (what, who, where)
    "affidavit": ("The affidavit, signed with Adobe Sign by an authorized officer", "carrier", "the insurer's officer, once everything else is done"),
    "eligibility guidelines": ("The complete eligibility guidelines", "carrier", "the insurer's underwriting manual"),
    "rate manual": ("The rate and rule manual: current, marked with the changes, and proposed", "carrier", "the insurer's manual; the engine makes the rate pages"),
    "exhibit 18": ("Exhibit 18: rules and eligibility guidelines, with the support and rate impact of each change", "carrier", "the insurer's rule manual"),
    "exhibit 17": ("Exhibit 17: how the super group's companies offer good drivers the lowest rate", "carrier", "the insurer's group structure"),
    "exhibit 6": ("Exhibit 6: fees by year, at the amounts charged and at current amounts", "carrier", "the insurer's billing system"),
    "exhibit 20": ("Exhibit 20: every policy in force priced on the current and proposed rates", "carrier", "the rating plan and a list of policies in force"),
    "rating samples": ("Rating samples", "carrier", "the rating plan and a list of policies in force"),
    "group information": ("Page 2, the companies of the group", "carrier", "the insurer's group structure"),
    "model forms": ("The Department's model form for each model", "us", "the model's documentation"),
}


@dataclass(frozen=True)
class RateFiling:
    run_id: str
    pack: Package
    forms: Mapping[str, Filled]
    memorandum: Writeup
    missing: tuple[Missing, ...]
    header: str
    notes: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # by document

    def check(self) -> ConsistencyReport:
        """Exhibits, memorandum and rate pages against each other and the run."""
        return self.pack.check(self.memorandum.statements)

    def disagreements(self, run: FilingRun) -> tuple[Any, ...]:
        """Where the state's own formulas and the engine give different numbers. Needs LibreOffice."""
        known = {"rate template": ca_rate_template.compare, "standard exhibits": ca_standard_exhibits.compare}
        return tuple(a for k, f in known.items() if k in self.forms for a in f(self.forms[k], run) if a.form is not None and not a.agrees)

    def missing_exhibit(self) -> Exhibit:
        return missing_exhibit(self.missing)

    def write(self, folder: str | Path, *, pdfs: bool = False) -> tuple[Path, ...]:
        """Every file of the filing, numbered in the order a person needs them."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        out = [excel.write(folder / "0 What is still missing.xlsx", [self.missing_exhibit(), notes_exhibit(self.notes)], title="What is still missing", header=self.header, contents=False)]
        for n, k in enumerate(("application", "rate template", "standard exhibits", "stacked rate changes"), 1):
            if k in self.forms:
                f = self.forms[k]
                out.append(f.save(folder / f"{n} {FORMS[k][1]}{f.form.path.suffix}"))
        out.append(word.write(folder / "5 Filing Memorandum.docx", self.memorandum))
        numbered, support, samples, manual = self.groups()
        out.append(excel.write(folder / "6 Exhibits 4 to 20.xlsx", numbered, title="Exhibits not in the Standard Exhibits Template", header=self.header))
        out.append(excel.write(folder / "7 Exhibit 19 Supplemental Information.xlsx", support, title="Exhibit 19, Supplemental Information", header=self.header))
        if samples:
            out.append(excel.write(folder / "8 Rating Samples.xlsx", samples, title="Rating samples", header=self.header))
        if manual:
            out.append(excel.write(folder / "9 Rate Pages.xlsx", manual, title="Rate pages, current and proposed", header=self.header))
        if pdfs:
            out += [word.pdf(p) for p in out if p.suffix != ".xlsm" and not p.name.startswith("0 ")]
        return tuple(out)

    def groups(self) -> tuple[list[Exhibit], ...]:
        """Exhibits as the filing divides them: the state's numbers, support, samples, rate pages."""
        sample = {s.worksheet.id for s in self.pack.samples} | {"Sample risks"}
        pages = [p.page for p in self.pack.manual.pages] if self.pack.manual else []
        named = lambda e: any(e.id == s or e.id.startswith((s + ",", s + " ")) for s in STATE)
        numbered = [*[e for e in self.pack.exhibits if named(e)], *(_not_applicable(k) for k in ("exhibit 12", "exhibit 15"))]
        numbered.sort(key=lambda e: int(e.id.split()[1].strip(",")))
        support = [e for e in self.pack.exhibits if not named(e) and e.id not in sample]
        # the total impact comes first in Exhibit 20, so the older layout is not repeated
        support = [e for e in support if not e.id.startswith(("Rate impact, uncapped", "Premium trend, "))]
        samples = [*[e for e in self.pack.exhibits if e.id in sample], *(s.worksheet for s in self.pack.samples)]
        return numbered, support, samples, pages


def _not_applicable(id: str) -> Exhibit:
    return exhibit(id.capitalize(), f"{id.capitalize()}: does not apply", [Column("why", "Explanation", "text")], [{"why": NOT_APPLICABLE[id]}])


def missing_exhibit(items: Iterable[Missing]) -> Exhibit:
    """Who has to supply what, the carrier first."""
    order = {"carrier": 0, "us": 1, "engine": 2}
    rows = [{"who": "Carrier" if m.who == "carrier" else "Us", "what": m.asks, "where": m.source, "for": m.document} for m in sorted(items, key=lambda m: order[m.who])]
    n = sum(r["who"] == "Carrier" for r in rows)
    return exhibit("Missing", "What is still missing", [Column("who", "Who supplies it", "text"), Column("what", "What is missing", "text"), Column("where", "Where it is found", "text"), Column("for", "Needed for", "text")],
                   rows, footnotes=[f"{n} from the carrier, {len(rows) - n} from us" if rows else "nothing is missing"])


def notes_exhibit(notes: Mapping[str, Iterable[str]]) -> Exhibit:
    return exhibit("Notes", "Before you submit", [Column("document", "Document", "text"), Column("note", "Note", "text")], [{"document": k, "note": n[:1].upper() + n[1:]} for k, ns in notes.items() for n in ns])


def merge(items: Iterable[Missing]) -> tuple[Missing, ...]:
    """One line for each thing, naming every document that needs it and every coverage it is needed for."""
    items, seen = list(items), {}
    alike: dict[tuple[str, str], list[Missing]] = {}
    for m in items:  # "Bodily Injury: triangles of ..." with an id that ends in the coverage
        if "/" in m.id and ": " in m.asks:
            alike.setdefault((m.who, m.asks.split(": ", 1)[1]), []).append(m)
    for (_, rest), same in alike.items():
        if len(same) > 1:
            one = replace(same[0], asks=f"{rest[:1].upper() + rest[1:]}, for {', '.join(m.asks.split(': ', 1)[0] for m in same)}", id=same[0].id.split("/")[0])
            items[items.index(same[0])] = one
            items = [m for m in items if m not in same[1:]]
    for m in items:
        key = m.id or m.asks
        if key in seen:
            old = seen[key]
            if m.document not in old.document.split("; "):
                seen[key] = replace(old, document=f"{old.document}; {m.document}")
        else:
            seen[key] = m
    return tuple(seen.values())


def questions() -> tuple[Question, ...]:
    """Every question the four forms ask, each once. ``ca_memorandum.ANSWERS`` holds the memorandum's."""
    out: dict[str, Question] = {}
    for qs, _ in FORMS.values():
        for q in qs:
            out.setdefault(q.id, q)
    return tuple(out.values())


def prepare(run: FilingRun, blanks: Mapping[str, str | Path], answers: Mapping[str, Any] | None = None, *, names: Mapping[str, str] | None = None, supplied: Iterable[str] = (), **options: Any) -> RateFiling:
    """Fill in and write everything this run supports.

    ``blanks`` maps names in ``FORMS`` to the state's blank files; one left out
    is reported as missing. ``answers`` takes the ids of every form's questions
    and of the memorandum's together; each goes wherever it is asked for.
    ``supplied`` names documents a person has finished, by checklist id, such as
    "affidavit". ``options`` go to ``package``.
    """
    answers, names, supplied = dict(answers or {}), dict(names or {}), set(supplied)
    if set(blanks) - set(FORMS):
        raise KeyError(f"no form is called {', '.join(sorted(set(blanks) - set(FORMS)))}; the forms are {', '.join(FORMS)}")
    takes = {k: {q.id for q in qs} | set(EXTRA.get(k, ())) for k, (qs, _) in FORMS.items()}
    odd = sorted(set(answers) - set().union(*takes.values(), ca_memorandum.ANSWERS))
    if odd:
        raise KeyError(f"nothing in the filing asks for {', '.join(odd)}")
    own = lambda k: {q: v for q, v in answers.items() if q in takes[k]}
    pack = package(run, **options)
    memo = ca_memorandum.memorandum(run, pack, {k: v for k, v in answers.items() if k in ca_memorandum.ANSWERS}, names=names)
    pack = ca_memorandum.with_memorandum(pack, memo)
    forms: dict[str, Filled] = {}
    missing: list[Missing] = []
    for k in ("rate template", "standard exhibits", "stacked rate changes"):
        if k in blanks:
            make = {"rate template": ca_rate_template.fill, "standard exhibits": ca_standard_exhibits.fill}.get(k)
            forms[k] = make(blanks[k], run, own(k), names=names) if make else ca_application.fill_stacked(blanks[k], run, own(k))
    made = {e.id for e in pack.exhibits}
    ready = {"memorandum", "exhibit 4", "exhibit 9", "exhibit 11", "exhibit 12", "exhibit 14", "exhibit 15", "exhibit 19", *forms, *supplied}
    if "standard exhibits" in forms:
        ready |= {f"exhibit {n}" for n in (1, 2, 3, 5, 7, 8, 10)}
    ready |= {k.lower() for k in ("Exhibit 6", "Exhibit 20") if k in made}
    if pack.samples:
        ready.add("rating samples")
    if "application" in blanks:
        filled = ca_application.fill(blanks["application"], run, own("application"), names=names, attached=ready)
        forms["application"] = replace(filled, missing=tuple(m for m in filled.missing if not m.id.startswith("checklist/")), notes=tuple(n for n in filled.notes if not n.startswith("not on the checklist")))
        for i in ca_application.checklist(filled):
            if i.must and i.id not in ready and ", Page" not in i.title:
                asks, who, where = CARRIER_DOCUMENTS.get(i.id, (i.title, "us", ""))
                missing.append(Missing("Checklist of the application", asks, who, where, f"checklist/{i.id}"))
    for k, (_, title) in FORMS.items():
        if k in forms:
            missing += forms[k].missing
        else:
            missing.append(Missing(title, f"The Department's current blank {title}", "us", "insurance.ca.gov, Prior Approval Rate Filing Information", f"blank/{k}"))
    missing += memo.missing
    header = f"{answers.get('company') or '[insurer]'}, private passenger automobile, effective {run.settings.effective:%B %-d, %Y}"
    notes = {f.title: f.notes for f in forms.values() if f.notes}
    return RateFiling(run.id, pack, forms, memo, merge(missing), header, notes)


__all__ = ["FORMS", "RateFiling", "merge", "missing_exhibit", "prepare", "questions"]
