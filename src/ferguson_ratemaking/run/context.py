"""What the carrier knows that its data does not show yet.

A claims department that settles faster, a new repair network, a book that is
moving into cheaper territories: each can make past growth a poor guide. A note
says so, with who said it and where it comes from. It changes no number. It is
shown beside the growth rates it bears on, and since it is part of what a trend
rests on, adding one reopens the approval of that trend.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .graph import content_hash

LEANINGS = ("higher", "lower", "")  # which way it would move growth in losses, or not said


@dataclass(frozen=True)
class Context:
    text: str
    coverages: tuple[str, ...]
    by: str
    when: str = field(compare=False)
    leaning: str = ""
    source: str = ""  # the document or person behind it

    @property
    def id(self) -> str:
        return content_hash((self.text, self.coverages, self.by, self.leaning, self.source))[:8]


def note(text: str, coverages: tuple[str, ...], by: str, when: str, leaning: str, source: str, known: tuple[str, ...]) -> Context:
    if not text.strip() or not by.strip():
        raise ValueError("a note needs what is known and the name of who says so")
    if leaning not in LEANINGS:
        raise ValueError(f"a note can lean 'higher' or 'lower', or not at all; got '{leaning}'")
    odd = [c for c in coverages if c not in known]
    if odd or not coverages:
        raise ValueError(f"a note has to name coverages of this run ({', '.join(known)})" + (f"; {', '.join(odd)} is not one" if odd else ""))
    return Context(text.strip(), tuple(dict.fromkeys(coverages)), by, when, leaning, source)


__all__ = ["Context", "LEANINGS", "note"]
