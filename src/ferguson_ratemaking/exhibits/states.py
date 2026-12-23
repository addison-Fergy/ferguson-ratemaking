"""State filing requirements as data, each with its source and the date it was checked.

Laws change, so a requirement is only as good as its last check. ``require``
refuses a state or topic that is not in the file instead of guessing, and
``stale`` lists what needs checking again. An expert confirms every entry
before a filing relies on it: these are working notes, not legal advice.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from importlib import resources
from typing import Any, Iterable, Mapping

TOPICS = ("filing system", "rate standard", "hearing threshold", "rate information", "catastrophe models", "reinsurance cost", "predictive models", "rate manual")


@dataclass(frozen=True)
class Requirement:
    state: str
    lines: tuple[str, ...]  # "personal auto", "homeowners", ...; "all" for every property and casualty line
    topic: str
    summary: str
    values: Mapping[str, Any]  # the numbers a program needs, e.g. {"days_before_use": 60}
    citation: str
    url: str
    last_checked: date
    applies_from: date | None = None  # for filings made on or after
    applies_until: date | None = None
    note: str = ""

    def applies(self, line: str, on: date) -> bool:
        return (line in self.lines or "all" in self.lines) and (self.applies_from is None or on >= self.applies_from) and (
            self.applies_until is None or on <= self.applies_until)


class UnknownRequirement(LookupError):
    pass


def parse(records: Iterable[Mapping[str, Any]]) -> tuple[Requirement, ...]:
    out = []
    for r in records:
        for k in ("citation", "url", "last_checked", "summary"):
            if not r.get(k):
                raise ValueError(f"{r.get('state')} {r.get('topic')}: every requirement needs a {k.replace('_', ' ')}")
        if r["topic"] not in TOPICS:
            raise ValueError(f"unknown topic '{r['topic']}'")
        day = lambda k: date.fromisoformat(r[k]) if r.get(k) else None
        out.append(Requirement(r["state"], tuple(r["lines"]), r["topic"], r["summary"], dict(r.get("values", {})), r["citation"], r["url"],
                               date.fromisoformat(r["last_checked"]), day("applies_from"), day("applies_until"), r.get("note", "")))
    return tuple(out)


@lru_cache(maxsize=1)
def requirements() -> tuple[Requirement, ...]:
    return parse(json.loads(resources.files(__package__).joinpath("state_requirements.json").read_text()))


def for_filing(state: str, line: str, on: date, known: Iterable[Requirement] | None = None) -> tuple[Requirement, ...]:
    """What applies to a filing made on a date."""
    rows = [r for r in (requirements() if known is None else known) if r.state == state]
    if not rows:
        raise UnknownRequirement(f"no requirements are recorded for {state}: they have to be researched before filing there")
    return tuple(r for r in rows if r.applies(line, on))


def require(state: str, line: str, topic: str, on: date, known: Iterable[Requirement] | None = None) -> Requirement:
    hits = [r for r in for_filing(state, line, on, known) if r.topic == topic]
    if not hits:
        raise UnknownRequirement(f"nothing is recorded for {state}, {line}, {topic} on {on}")
    return max(hits, key=lambda r: ("all" not in r.lines, r.applies_from or date.min))


def stale(on: date, months: int = 6, known: Iterable[Requirement] | None = None) -> tuple[Requirement, ...]:
    """Entries not checked in the last ``months``."""
    return tuple(r for r in (requirements() if known is None else known) if (on - r.last_checked).days > months * 30.4375)


@dataclass(frozen=True)
class Notice:
    requirement: Requirement
    message: str


def notices(state: str, line: str, *, filed: date, effective: date, overall_change: float, known: Iterable[Requirement] | None = None) -> tuple[Notice, ...]:
    """What a filing's own dates and size trigger under the recorded rules."""
    out = []
    for r in for_filing(state, line, filed, known):
        v = r.values
        days = (effective - filed).days
        if "days_before_use" in v and days < v["days_before_use"]:
            out.append(Notice(r, f"the filing is {days} days before the effective date; {v['days_before_use']} are needed"
                              + (f", or file within {v['days_after_use']} days after use" if "days_after_use" in v else "")))
        if "hearing_increase_over" in v and overall_change > v["hearing_increase_over"] + 1e-12:
            out.append(Notice(r, f"an increase of {overall_change:.1%} is above {v['hearing_increase_over']:.0%}, so a hearing must be held if one is requested in time"))
        if v.get("system") == "prior approval" and "decrease_without_approval" in v and -v["decrease_without_approval"] - 1e-12 <= overall_change < 0:
            out.append(Notice(r, f"a decrease of {-overall_change:.1%} may take effect without prior approval"))
        elif v.get("system") == "prior approval":
            out.append(Notice(r, "rates cannot be used until approved"))
    return tuple(out)
