"""Do all the documents in a filing show the same numbers?

Regulators compare the memo, exhibits, forms and rate pages with each other. A
number that differs between two of them brings an objection. Every document
states named facts (see ``sheet.Statement``), and three things are checked:

1. every statement of a fact agrees with every other, allowing only for rounding
2. every statement agrees with the filing run it came from
3. totals add up from the rows shown

A fact stated in one document only, and missing from the run, cannot be
checked. Those are reported too, so a clean result means what it says.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from ..rounding import round_half_up
from .sheet import TOTAL, Exhibit, Statement


@dataclass(frozen=True)
class Mismatch:
    kind: str  # between documents | against the run | total | rate pages
    fact: str
    first: str  # where, and what it shows
    second: str

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"{self.fact}: {self.first}; {self.second}"


@dataclass(frozen=True)
class ConsistencyReport:
    mismatches: tuple[Mismatch, ...]
    checked: int  # statements compared with something
    unchecked: tuple[Statement, ...]  # nothing to compare with

    @property
    def clean(self) -> bool:
        return not self.mismatches and not self.unchecked


def _agree(a: Statement, b: Statement) -> bool:
    if a.places is None or b.places is None:
        return a.shown == b.shown
    if a.places == b.places:
        return abs(a.shown - b.shown) < 10 ** -a.places / 1000
    # shown to different places: one true number could round to both
    fine, coarse = max(a.places, b.places), min(a.places, b.places)
    return abs(a.shown - b.shown) <= 0.5 * 10 ** -coarse + 0.5 * 10 ** -fine + 1e-12


def _where(s: Statement) -> str:
    return f"{s.document} ({s.place}) shows {s.shown if s.places is None else f'{s.shown:,.{s.places}f}'}"


def check_consistency(documents: Iterable[Exhibit | Sequence[Statement]], source: Mapping[str, Any] | None = None) -> ConsistencyReport:
    """``source`` holds each fact at full precision, e.g. ``filing.facts(run)``."""
    documents = list(documents)
    found: list[Mismatch] = []
    by_fact: dict[str, list[Statement]] = {}
    for d in documents:
        if isinstance(d, Exhibit):
            found += _totals(d)
        for s in d.statements() if isinstance(d, Exhibit) else d:
            by_fact.setdefault(s.fact, []).append(s)
    checked, alone = 0, []
    for fact, said in by_fact.items():
        known = source is not None and fact in source
        if known:
            for s in said:
                v = source[fact]  # type: ignore[index]
                want = v if s.places is None or isinstance(v, str) or v is None else round_half_up(float(v), s.places)
                if not _agree(s, Statement("the run", "", fact, want, None if isinstance(want, str) or want is None else s.places)):
                    found.append(Mismatch("against the run", fact, _where(s), f"the run gives {want}"))
        if len(said) == 1 and not known:
            alone.append(said[0])
            continue
        checked += len(said)
        for i, a in enumerate(said):
            for b in said[i + 1:]:
                if not _agree(a, b):
                    found.append(Mismatch("between documents", fact, _where(a), _where(b)))
    return ConsistencyReport(tuple(found), checked, tuple(alone))


def _totals(e: Exhibit) -> list[Mismatch]:
    """Displayed rows against the displayed total; each row may be off by half a unit of rounding."""
    out = []
    if e.total is None:
        return out
    for c in e.columns:
        if not c.adds or e.total.get(c.key) is None:
            continue
        shown = [c.rounded(r[c.key]) for r in e.rows if r.get(c.key) is not None]
        total = e.cell(TOTAL, c.key)
        if abs(sum(shown) - total) > 0.5 * 10 ** -c.places * (len(shown) + 1) + 1e-9:
            out.append(Mismatch("total", f"{e.id}, {c.heading}", f"the rows add to {c.show(sum(shown))}", f"the total shows {c.show(total)}"))
    return out
