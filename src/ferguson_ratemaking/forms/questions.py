"""What a form asks for that the engine cannot work out, and who has it.

Each :class:`Question` says what is wanted, where it is usually found, who can
supply it and which cells take the answer. An answer is one value, or a table
as a list of rows. Nothing is guessed: an unanswered question leaves its cells
empty and is listed as missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from numbers import Real
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .workbook import Difference, Form, FormError, differences, recalculate

WHO = {
    "carrier": "the carrier",
    "us": "us",  # the people preparing the filing: public figures, wording, choices
    "engine": "us, by giving the engine more data or another choice",
}
KINDS = {"any": object, "text": str, "money": Real, "number": Real, "share": Real, "date": (date, datetime), "choice": str}


@dataclass(frozen=True)
class Question:
    id: str
    asks: str
    who: str  # key of WHO
    source: str  # where it is found
    sheet: str = ""
    cells: tuple[tuple[str, ...], ...] = ()  # rows of cells; one cell for a single value
    kind: str = "money"
    choices: tuple[str, ...] = ()
    suggested: bool = False  # the form carries the state's own formula here, to be replaced only by a newer figure
    needed: bool = True  # False: may be left out without a gap
    up_to: bool = False  # the cells are the most rows there is room for

    def __post_init__(self) -> None:
        if self.who not in WHO or self.kind not in KINDS:
            raise ValueError(f"{self.id}: unknown person '{self.who}' or kind '{self.kind}'")

    def rows(self, answer: Any) -> tuple[tuple[Any, ...], ...]:
        """The answer in the shape of the cells."""
        given = answer if isinstance(answer, (list, tuple)) else [answer]
        flat = [r if isinstance(r, (list, tuple)) else [r] for r in given]
        if len(self.cells) == 1 and len(flat) == len(self.cells[0]) and all(len(r) == 1 for r in flat):
            flat = [[r[0] for r in flat]]
        cells = self.cells
        if self.up_to:
            if len(flat) > len(cells):
                raise ValueError(f"{self.id}: the form has room for {len(cells)} rows, not {len(flat)}")
            cells = cells[: len(flat)]
        if [len(r) for r in flat] != [len(r) for r in cells]:
            want = f"{len(self.cells)} rows of {len(self.cells[0])}" if len(self.cells) > 1 else f"{len(self.cells[0])} value{'s' if len(self.cells[0]) > 1 else ''}"
            raise ValueError(f"{self.id}: the form wants {want}")
        for v in (v for r in flat for v in r):
            if v is None:
                continue
            if not isinstance(v, KINDS[self.kind]) or (isinstance(v, bool) and self.kind != "text"):  # type: ignore[arg-type]
                raise ValueError(f"{self.id}: {v!r} is not a {self.kind}")
            if self.choices and v not in self.choices:
                raise ValueError(f"{self.id}: {v!r} is not one of {', '.join(self.choices)}")
            if self.kind == "share" and not -1.0 <= v <= 5.0:
                raise ValueError(f"{self.id}: {v} should be a share, such as 0.25 for 25%")
        return tuple(tuple(r) for r in flat)


@dataclass(frozen=True)
class Missing:
    """Something a document still needs, and who can supply it."""

    document: str
    asks: str
    who: str  # key of WHO
    source: str = ""
    id: str = ""

    @property
    def supplier(self) -> str:
        return WHO[self.who]


@dataclass
class Filled:
    """A form with everything known written into it."""

    title: str
    form: Form
    blank: Form
    missing: tuple[Missing, ...]
    notes: tuple[str, ...] = ()  # what a person should know about how it was filled
    given: Mapping[str, Any] = field(default_factory=dict)
    _answers: dict[tuple[str, str], Any] | None = field(default=None, repr=False)

    def worked_out(self) -> dict[tuple[str, str], Any]:
        """The form's own answers, from its own formulas."""
        if self._answers is None:
            self._answers = recalculate(self.form)
        return self._answers

    def altered(self) -> tuple[Difference, ...]:
        """Anything changed other than cells meant to be typed into. The state's suggested figures replaced by newer ones are not counted."""
        mine = {(p.sheet, p.cell) for p in self.form.puts if p.replaced}
        return tuple(d for d in differences(self.blank, self.form) if (d.sheet, d.cell) not in mine)

    def complaints(self) -> tuple[str, ...]:
        """The error and warning messages the form itself shows, page by page."""
        out, shown = [], {s for s in self.form.sheets if self.form.shown(s)}
        for (sheet, cell), v in self.worked_out().items():
            if sheet in shown and not self.form.hidden(sheet, cell) and isinstance(v, str) and v.lstrip().startswith("←"):
                out.append(f"{sheet}: {v.lstrip(' ←')}")
        return tuple(dict.fromkeys(out))

    def save(self, path: str | Path, *, answers: bool = True) -> Path:
        """``answers`` stores the worked-out values too, so previews and the state's readers do not show stale ones."""
        bad = self.altered()
        if bad:
            raise FormError(f"{self.title}: {bad[0].sheet} {bad[0].cell} {bad[0].what}; a state's form may only be filled in")
        if answers:
            worked = self.worked_out()
            shown = {s: {} for s in self.form.sheets}  # type: ignore[var-annotated]
            for (s, c), v in worked.items():
                shown[s][c] = v
            keep = {}
            for s in self.form.sheets:
                for c in self.form.cells(s):
                    f = self.form.formula(s, c)
                    if f is not None and "[1]" not in f:  # a link to the state's own file keeps the state's value
                        v = shown[s].get(c)
                        if not (isinstance(v, str) and v.startswith("#") and not str(self.form.value(s, c) or "").startswith("#")):
                            keep[s, c] = v
            self.form.store(keep)
        return self.form.save(path)


def write_answers(form: Form, questions: Iterable[Question], answers: Mapping[str, Any], document: str) -> list[Missing]:
    """Write what is known; what is not comes back."""
    questions = tuple(questions)
    gone = []
    for q in questions:
        a = answers.get(q.id)
        if a is None:
            if q.needed:
                gone.append(Missing(document, q.asks, q.who, q.source, q.id))
            continue
        for cells, values in zip(q.cells, q.rows(a)):
            for cell, v in zip(cells, values):
                if v is not None:
                    form.put(q.sheet, cell, v, q.asks, replace_default=q.suggested)
    return gone


def check_answers(answers: Mapping[str, Any], *known: Sequence[Question]) -> None:
    """Refuse an answer no form asks for, which is usually a misspelled name."""
    ids = {q.id for qs in known for q in qs}
    odd = sorted(set(answers) - ids)
    if odd:
        raise KeyError(f"no question is called {', '.join(odd)}")


__all__ = ["Filled", "Missing", "Question", "WHO", "check_answers", "write_answers"]
