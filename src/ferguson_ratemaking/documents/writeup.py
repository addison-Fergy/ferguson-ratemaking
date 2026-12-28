"""A filing's prose as data: sections of text, tables and gaps.

Numbers never sit in the text as typed digits. A sentence names a fact,
``{{filed change/BI|percent 1}}``, and the number is filled in from the run, so
``Package.check`` compares it with every exhibit. Whoever rewrites a section, a
person or a model, uses :meth:`Writeup.rewrite` with the same names; a fact the
run does not have is refused. What nobody has supplied yet is a :class:`Gap`,
which the document shows in color and the list of missing items repeats.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Sequence

from ..exhibits.sheet import Column, Exhibit, Statement
from ..forms.questions import WHO, Missing

_FACT = re.compile(r"\{\{([^{}|]+)\|(percent|money|number|factor)(?: (\d))?(\+?)\}\}")


@dataclass(frozen=True)
class Text:
    template: str
    shown: str = ""  # with the numbers in place
    statements: tuple[Statement, ...] = ()
    bullet: bool = False


@dataclass(frozen=True)
class Gap:
    asks: str
    who: str = "carrier"  # key of forms.questions.WHO
    source: str = ""
    id: str = ""

    def __post_init__(self) -> None:
        if self.who not in WHO:
            raise ValueError(f"unknown person '{self.who}'")


@dataclass(frozen=True)
class Table:
    exhibit: Exhibit


Part = Text | Gap | Table


@dataclass(frozen=True)
class Section:
    id: str
    heading: str
    parts: tuple[Part, ...]
    level: int = 1
    by: str = "engine"  # who wrote the text


class _Writer:
    """Puts facts into sentences."""

    def __init__(self, document: str, facts: Mapping[str, Any]) -> None:
        self.document, self.facts = document, facts

    def text(self, template: str, place: str, bullet: bool = False) -> Text:
        said: list[Statement] = []

        def put(m: re.Match) -> str:
            name, style, decimals, sign = m.group(1).strip(), m.group(2), int(m.group(3) or 0), m.group(4)
            if name not in self.facts:
                raise KeyError(f"{self.document}, {place}: the run has no fact called '{name}'")
            c = Column("x", "", style, decimals)
            value = self.facts[name]
            said.append(Statement(self.document, place, name, c.rounded(value), c.places))
            shown = c.show(value)
            return f"+{shown}" if sign and c.rounded(value) > 0 else shown

        shown = _FACT.sub(put, template)
        if "{{" in shown:
            raise ValueError(f"{self.document}, {place}: cannot read {shown[shown.index('{{'):][:60]}")
        return Text(template, shown, tuple(said), bullet)


@dataclass(frozen=True)
class Writeup:
    id: str
    title: str
    lines: tuple[str, ...]  # under the title: insurer, line, effective date
    sections: tuple[Section, ...]
    facts: Mapping[str, Any]

    def section(self, id: str) -> Section:
        return next(s for s in self.sections if s.id == id)

    @property
    def statements(self) -> tuple[Statement, ...]:
        """Every number the text states, to be checked beside the exhibits."""
        return tuple(x for s in self.sections for p in s.parts for x in (p.statements if isinstance(p, Text) else p.exhibit.statements() if isinstance(p, Table) else ()))

    @property
    def missing(self) -> tuple[Missing, ...]:
        return tuple(Missing(self.title, p.asks, p.who, p.source, p.id or f"{self.id}/{s.id}") for s in self.sections for p in s.parts if isinstance(p, Gap))

    def rewrite(self, id: str, paragraphs: Sequence[str], by: str, *, keep_gaps: bool = True) -> "Writeup":
        """Replace a section's text. Tables stay, and so do gaps unless the new text closes them."""
        if not by.strip():
            raise ValueError("say who wrote this")
        old, w = self.section(id), _Writer(self.title, self.facts)
        rest = tuple(p for p in old.parts if isinstance(p, Table) or (keep_gaps and isinstance(p, Gap)))
        new = replace(old, parts=(*(w.text(t, old.heading) for t in paragraphs), *rest), by=by)
        return replace(self, sections=tuple(new if s.id == id else s for s in self.sections))

    def plain(self) -> str:
        """As plain text, to read or to hand to a model."""
        out = [self.title, *self.lines, ""]
        for s in self.sections:
            out += ["#" * s.level + " " + s.heading, ""]
            for p in s.parts:
                out += [p.exhibit.text() if isinstance(p, Table) else f"[TO COMPLETE, {WHO[p.who]}: {p.asks}]" if isinstance(p, Gap) else ("- " if p.bullet else "") + p.shown, ""]
        return "\n".join(out)


class Drafting:
    """Collects sections. Each ``section`` call takes strings (sentences with facts), gaps, exhibits, or None to skip."""

    def __init__(self, id: str, title: str, lines: Iterable[str], facts: Mapping[str, Any]) -> None:
        self.id, self.title, self.lines, self.facts = id, title, tuple(lines), facts
        self.sections: list[Section] = []
        self._writer = _Writer(title, facts)

    def section(self, id: str, heading: str, *parts: Any, level: int = 1) -> None:
        out: list[Part] = []
        for p in parts:
            if p is None or p == "":
                continue
            if isinstance(p, str):
                bullet = p.startswith("* ")
                out.append(self._writer.text(p[2:] if bullet else p, heading, bullet))
            else:
                out.append(Table(p) if isinstance(p, Exhibit) else p)
        self.sections.append(Section(id, heading, tuple(out), level))

    def done(self) -> Writeup:
        return Writeup(self.id, self.title, self.lines, tuple(self.sections), self.facts)


__all__ = ["Drafting", "Gap", "Section", "Table", "Text", "Writeup"]
