"""Explicit selections and a lightweight audit trail."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Selection:
    """A value chosen by judgment, not computed from data.

    Examples: selected loss trend, tail factor, profit provision, credibility
    standard. Keeping the source and rationale with the number is what lets a
    reviewing actuary or regulator see why the indication came out as it did.
    """

    name: str
    value: float
    source: str = "unspecified"  # e.g. "actuary", "agent:trend-v1", "prior filing"
    rationale: str = ""

    def __float__(self) -> float:
        return float(self.value)


def value_of(x: float | Selection) -> float:
    """Accept either a plain number or a Selection."""
    return float(x.value) if isinstance(x, Selection) else float(x)


@dataclass(frozen=True)
class Step:
    """One line of an audit trail: what was computed, how, and from what."""

    name: str
    value: Any
    formula: str
    inputs: dict[str, Any] = field(default_factory=dict)
    reference: str = ""  # e.g. "W&M ch. 8"
