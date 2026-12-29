"""Judgments, kept with their reasons.

A choice is either a number (or list of numbers) or a ``Pick``: the name of one
of the alternatives a step lays out, such as "volume weighted, last 3". A pick
follows the data when it is refreshed; a number stays until someone changes it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

DEFAULT = "engine default"


@dataclass(frozen=True)
class Pick:
    label: str


# California's formula gives a lowest and a highest change and leaves the rate between them to the company. A draft needs
# a number to go on with, so it shows the highest until a person decides.
UNDECIDED = Pick("not decided, shown at the highest permitted")


@dataclass(frozen=True)
class Selected:
    """Factors: one of the alternatives, with some rows set by hand, each with its reason."""

    start: Pick
    by_hand: tuple[tuple[tuple[Any, ...], float, str], ...] = ()  # (row, factor, reason)

    def __str__(self) -> str:
        return self.start.label + (f", {len(self.by_hand)} set by hand" if self.by_hand else "")


@dataclass(frozen=True)
class Choice:
    name: str
    value: Any  # number, tuple of numbers, mapping, Pick, or Selected
    source: str = DEFAULT  # who: "actuary", "prior filing", ...
    rationale: str = ""

    @property
    def reviewed(self) -> bool:
        return self.source != DEFAULT


@dataclass(frozen=True)
class Decided:
    """What a step ended up using, beside everything it could have used."""

    value: Any
    label: str  # the alternative's name, or "entered"
    alternatives: Mapping[str, Any] = field(default_factory=dict)


def decide(choice: Any, alternatives: Mapping[str, Any]) -> Decided:
    """Resolve a choice's value against a step's alternatives."""
    if isinstance(choice, Pick):
        if choice.label not in alternatives:
            raise ValueError(f"there is no alternative '{choice.label}'; choose from {', '.join(alternatives)}")
        return Decided(alternatives[choice.label], choice.label, dict(alternatives))
    return Decided(choice, "entered", dict(alternatives))
