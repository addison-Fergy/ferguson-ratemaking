"""A first draft of the answer to an objection letter.

``draft_reply`` restates each question word for word and sets under it what the
filing run can say: its numbers, the reason recorded for each judgment, and the
documents that show them. It writes no reason of its own. Where a reason or a
fact is missing, the draft has a gap in brackets for a person to fill, and
``open`` lists every gap.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Iterable, Mapping

from ..exhibits.filing import Package
from ..run.filing import FilingRun
from ..run.growth import points_in
from .bank import Example
from .evidence import EVIDENCE, WHOLE, Evidence, Source, general, judgments, reason
from .letters import Question, coverages_in, read_letter
from .workbook import StandardExhibits

_POINTS = re.compile(r"\b(\d{1,2})[- ]?(?:pt|point|quarter)s?\b", re.I)


@dataclass(frozen=True)
class Answer:
    question: Question
    coverages: tuple[str, ...]  # the run's names for the coverages the question is about
    opening: str
    evidence: tuple[Evidence, ...]
    reasons: tuple[str, ...]  # recorded in the run, word for word
    gaps: tuple[str, ...]  # what a person has to add before it can be sent
    notes: tuple[str, ...]  # for the person who signs, not for the letter
    similar: tuple[Example, ...]

    @property
    def text(self) -> str:
        """The part meant for the letter, gaps included."""
        out = [self.opening] if self.opening else []
        for e in self.evidence:
            out += e.lines
        out += self.reasons
        shown = tuple(dict.fromkeys(x for e in self.evidence for x in e.exhibits))
        if shown and any(e.lines for e in self.evidence):
            out.append(f"Shown in: {'; '.join(shown)}.")
        out += [f"[TO ADD: {g}]" for g in self.gaps]
        return "\n".join(out)


@dataclass(frozen=True)
class ReplyDraft:
    answers: tuple[Answer, ...]
    run_id: str
    filing: str = ""
    letter_date: str = ""

    @property
    def open(self) -> tuple[tuple[str, str], ...]:
        """(question number, what is missing) for every gap. The draft cannot be sent while any is left."""
        return tuple((a.question.number, g) for a in self.answers for g in a.gaps)

    @property
    def unmatched(self) -> tuple[Question, ...]:
        """Questions the bank has nothing like. A person answers these from the start."""
        return tuple(a.question for a in self.answers if not a.question.topics)

    def text(self, notes: bool = False) -> str:
        """The letter. ``notes`` adds what the signer should know, under each answer."""
        out = [f"DRAFT, not reviewed. {len(self.open)} gaps to fill." if self.open else "DRAFT, not reviewed."]
        out.append(" ".join(x for x in ("Response to the objection letter", f"dated {self.letter_date}" if self.letter_date else "", f"on filing {self.filing}" if self.filing else "") if x) + ".")
        for a in self.answers:
            out += ["", f"Question {a.question.number}", *(f"> {x}" for x in a.question.text.split("\n")), "", "Response", a.text]
            if notes:
                said = [*a.notes, *(f"a similar question: {x.filing}, {x.date}" for x in a.similar)]
                if a.question.topic is not None and a.question.topic.answered:
                    said.append(f"how it went before: {a.question.topic.answered}")
                out += ["", "For the signer, not for the letter:", *(f"- {x}" for x in said)] if said else []
        return "\n".join(out) + "\n"


def _named(question: Question, run: FilingRun) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(the run's coverages the question names, names in the question the run does not have)."""
    own = {c: set(coverages_in(c)) or {c} for c in run.settings.coverages}
    asked = set(question.coverages) - {"BIPD"} | ({"BI", "PD"} if "BIPD" in question.coverages and not any("BIPD" in v for v in own.values()) else {"BIPD"} & set(question.coverages))
    here = tuple(c for c, names in own.items() if names & asked)
    return here, tuple(sorted(asked - set().union(*own.values())))


def _together(rows: Iterable[tuple[str, str]], every: int) -> list[str]:
    """(coverage, text with "{c}" where the coverage goes): the same text for several coverages, once. ``every``: how many there are in all."""
    seen: dict[str, dict[str, None]] = {}
    for c, text in rows:
        seen.setdefault(text, {}).setdefault(c)
    return [text.replace("{c}", "every coverage" if len(cs) == every > 2 else ", ".join(cs)) for text, cs in seen.items()]


def answer(question: Question, source: Source, earlier: Mapping[tuple[str, str], str] | None = None) -> Answer:
    """``earlier``: (kind of evidence, coverage) -> number of the question whose answer already shows it."""
    run, t = source.run, question.topic
    covers, unknown = _named(question, run)
    if t is None:
        return Answer(question, covers, "", (), (), ("an answer: nothing like this question has been recorded",), (), ())
    about = covers or run.settings.coverages
    every = len(run.settings.coverages)
    evidence, notes, missing, before = [], [], [], {}
    for name in t.evidence:
        for c in about[:1] if name in WHOLE else about:
            if (at := (earlier or {}).get((name, c))) is not None:
                before.setdefault(at)
                continue
            e = EVIDENCE[name](source, c)
            evidence.append(e)
            notes += [f"{c}: {n}" for n in e.notes]
            missing += [(c, m) for m in e.missing]
    reasons, unexplained = [], []
    for c in about if evidence or not before else ():  # said with the numbers, in the earlier answer
        for n in judgments(t.id, run, c):
            who, why = reason(run, n)
            said = n.removesuffix(f"/{c}") + (" for {c}" if n.endswith(f"/{c}") else "")
            if who and why:
                reasons.append((c, f"The reason for the {said}: {why}" + ("" if why.endswith((".", "?", "!")) else ".")))
            if not who:
                unexplained.append((c, f"why the {said} was chosen: the engine set it and nobody has reviewed it"))
            elif general(why):
                unexplained.append((c, f"a fuller reason for the {said}: " + (f"\"{why}\" is too short to stand as an answer" if why else f"{who} gave none")))
    if before:
        reasons.insert(0, ("", f"The numbers are in the answer to question {', '.join(before)}."))
    if "growth" in t.evidence and (said := {int(n) for n in _POINTS.findall(question.text)}):
        for c in covers:
            n = points_in(run[f"trend/{c}"].label)
            if n is not None and n not in said:
                unexplained.append((c, f"which is right for {{c}}: the letter says {' and '.join(map(str, sorted(said)))} points and this run uses {n}"))
    gaps = [*_together(missing, every), *_together(unexplained, every), *(f"{u}: the question names it and this run has no such coverage" for u in unknown), *t.needs]
    others = [x.title.lower() for x in question.topics[1:3]]
    if others:
        notes.append(f"it may also be about: {'; '.join(others)}")
    opening = t.opening if any(e.lines for e in evidence) else ""
    return Answer(question, covers, opening, tuple(evidence), tuple(_together(reasons, every)), tuple(dict.fromkeys(gaps)), tuple(dict.fromkeys(notes)), t.examples)


def _drafted(questions: Iterable[Question], source: Source) -> tuple[Answer, ...]:
    out, earlier = [], {}
    for q in questions:
        a = answer(q, source, earlier)
        out.append(a)
        if q.topic is not None:
            for name in q.topic.evidence:
                for c in a.coverages or source.run.settings.coverages:
                    earlier.setdefault((name, c), q.number)
    return tuple(out)


def draft_reply(letter: str | tuple[Question, ...], run: FilingRun, package: Package | None = None, *, workbook: StandardExhibits | None = None, filing: str = "", letter_date: str | date = "") -> ReplyDraft:
    """``letter`` is the letter's text, or questions already read from it."""
    questions = read_letter(letter) if isinstance(letter, str) else letter
    if not questions:
        raise ValueError("no question was found in the letter")
    s = Source.of(run, package, workbook)
    return ReplyDraft(_drafted(questions, s), run.id, filing, str(letter_date))


__all__ = ["Answer", "ReplyDraft", "answer", "draft_reply"]
