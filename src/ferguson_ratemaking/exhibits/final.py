"""The documents a state asks for, and the gate between a draft and a final package.

What a state wants is data (``package_lists.json``), one list per state and
line, each entry with its source and the date it was read. ``contents`` sets
that list beside what the engine has made, so it is clear what is ready, what
a person still has to write, sign or supply, and what was never confirmed.

A draft can be made at any time with ``filing.package``. ``final_package``
refuses until every judgment is approved as it stands, the documents agree with
each other, and nothing filed breaks a rule the engine knows.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import date
from fnmatch import fnmatchcase
from functools import lru_cache
from importlib import resources
from typing import Any, Iterable, Mapping, Sequence

from ..run.filing import FilingRun
from .filing import Package, factor_exhibits, package
from .sheet import Column, Exhibit, exhibit
from .states import UnknownRequirement

LAUNCH = ("CA", "personal auto")  # the first state and line, until another is chosen
SITUATIONS = ("always", "rate change", "factor change", "rule change", "model", "variance", "super group", "group filing")
ROUNDING = 0.001  # how far rounding the base rates may carry a coverage past the permitted range
WHO = {"form": "fill in the state's form", "writing": "write", "signature": "sign", "carrier": "get from the carrier"}


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    asks: str
    when: str  # the situation that calls for it
    shows: tuple[str, ...]  # the engine's documents that hold its numbers
    who: str  # form | writing | signature | carrier
    source: str
    url: str
    last_checked: date
    confirmed: bool = True  # False: listed by the state, but its content was not verified
    note: str = ""


def parse(records: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str], tuple[Document, ...]]:
    out = {}
    for r in records:
        rows = []
        for d in r["documents"]:
            if d["when"] not in SITUATIONS or d["who"] not in WHO:
                raise ValueError(f"{d['id']}: unknown situation '{d['when']}' or person '{d['who']}'")
            rows.append(Document(d["id"], d["title"], d["asks"], d["when"], tuple(d["shows"]), d["who"], d["source"], d["url"], date.fromisoformat(d["last_checked"]),
                                 d.get("confirmed", True), d.get("note", "")))
        if len({x.id for x in rows}) != len(rows):
            raise ValueError(f"{r['state']} {r['line']}: a document is listed twice")
        out[r["state"], r["line"]] = tuple(rows)
    return out


@lru_cache(maxsize=1)
def package_lists() -> dict[tuple[str, str], tuple[Document, ...]]:
    return parse(json.loads(resources.files(__package__).joinpath("package_lists.json").read_text()))


def package_list(state: str, line: str, known: Mapping[tuple[str, str], tuple[Document, ...]] | None = None) -> tuple[Document, ...]:
    known = package_lists() if known is None else known
    if (state, line) not in known:
        have = ", ".join(f"{s} {l}" for s, l in known)
        raise UnknownRequirement(f"no package list is recorded for {state} {line} (there is {have}); it has to be researched first")
    return known[state, line]


def situations(run: FilingRun, pack: Package) -> frozenset[str]:
    """What the run itself shows. A variance, a group or a super group has to be said."""
    out = {"always"}
    if any(float(run[f"filed/{c}"].value) != 0.0 for c in run.settings.coverages) or (pack.manual is not None and pack.manual.changed):
        out.add("rate change")
    if pack.manual is not None:
        bases = {*run.current_plan.base_tables, *run.starting_plan.base_tables}
        if any(p.changed and p.table not in bases for p in pack.manual.pages):
            out.add("factor change")
        if pack.manual.rule_changes:
            out.add("rule change")
    if any(s.model is not None for s in run.studies):
        out.add("model")
    return frozenset(out)


@dataclass(frozen=True)
class Entry:
    document: Document
    status: str  # not needed | supplied | numbers ready | to do | confirm
    exhibits: tuple[str, ...] = ()  # engine documents that hold its numbers
    missing: tuple[str, ...] = ()  # engine documents it would use that were not made

    @property
    def next(self) -> str:
        """What is left for a person."""
        if self.status in ("not needed", "supplied"):
            return ""
        if self.status == "confirm":
            return "confirm what the state wants here"
        return WHO[self.document.who] if self.document.who != "carrier" or not self.exhibits else "check against what the state asks"


def contents(run: FilingRun, pack: Package, *, state: str = LAUNCH[0], line: str = LAUNCH[1], also: Iterable[str] = (), supplied: Iterable[str] = (),
             known: Mapping[tuple[str, str], tuple[Document, ...]] | None = None) -> tuple[Entry, ...]:
    """The state's list against what exists. ``also`` adds situations; ``supplied`` names documents a person has finished."""
    docs = package_list(state, line, known)
    odd = (set(also) - set(SITUATIONS)) | (set(supplied) - {d.id for d in docs})
    if odd:
        raise KeyError(f"unknown: {', '.join(sorted(odd))}")
    now = situations(run, pack) | set(also)
    made = [d.id for d in pack.documents]
    out = []
    for d in docs:
        if d.when not in now:
            out.append(Entry(d, "not needed"))
            continue
        wanted = [s.replace("{coverage}", c) for s in d.shows for c in (run.settings.coverages if "{coverage}" in s else ("",))]
        found = {w: [m for m in made if fnmatchcase(m, w)] for w in wanted}
        have = tuple(dict.fromkeys(m for ms in found.values() for m in ms))
        status = "supplied" if d.id in set(supplied) else "confirm" if not d.confirmed else "numbers ready" if have and all(found.values()) else "to do"
        out.append(Entry(d, status, have, tuple(w for w, ms in found.items() if not ms)))
    return tuple(out)


def contents_exhibit(entries: Sequence[Entry]) -> Exhibit:
    return exhibit("Contents", "What the filing needs", [Column("title", "Document", "text"), Column("status", "Status", "text"), Column("next", "Left to do", "text"), Column("note", "Note", "text"), Column("source", "Source", "text")],
                   [{"title": e.document.title, "status": e.status, "next": e.next, "note": e.document.note, "source": f"{e.document.source}, read {e.document.last_checked}"} for e in entries if e.status != "not needed"])


# ---- the gate --------------------------------------------------------------------------

class NotReady(RuntimeError):
    """A final package was asked for too early. ``blockers`` lists every reason."""

    def __init__(self, blockers: Sequence[str]) -> None:
        self.blockers = tuple(blockers)
        super().__init__(f"{len(self.blockers)} things stand between this draft and a final package: " + "; ".join(self.blockers[:5])
                         + (f"; and {len(self.blockers) - 5} more" if len(self.blockers) > 5 else ""))


def blockers(run: FilingRun, pack: Package | None = None) -> tuple[str, ...]:
    """Everything in the way of a final package, most basic first. Empty means it can be made."""
    words = {"open": "is not approved", "changed": "changed after {by} approved it", "evidence changed": "rests on evidence that changed after {by} approved it"}
    choose = set(run.needs_choice)
    out = [f"{r.item} is the company's decision; someone has to choose it, with a reason" if r.item in choose and r.item.startswith("filed change/")
           else f"{r.item} rests on too little data for the engine to choose; someone has to, with a reason" if r.item in choose
           else f"{r.item} {words[r.status].format(by=r.by)}" for r in run.review() if not r.approved or r.item in choose]
    # factors have a check of their own below, on the rows that stray from the indication
    out += [f"{d.item} was set to {d.value} by {d.chosen_by} and approved with no reason recorded" for d in run.decisions()
            if d.status == "approved" and not d.explained and d.item not in choose and not d.item.startswith("factors/")]
    out += [f"the filed change for {c} is outside the range California permits" for c in run.not_permitted]
    if "proposed plan" in run.graph.steps:
        for c, change in run["proposed plan"][1].change_by_coverage.items():
            p = run[f"indication/{c}"].permitted
            if p is not None and p.allows(float(run[f"filed/{c}"].value)) and not p.allows(change, ROUNDING):
                out.append(f"rounded as the manual prints them, the {c} base rates change premium by {change:+.2%}, outside the range California permits")
    for s in run.studies:
        out += [f"{f.exhibit.title}: {', '.join(f.unexplained)} strays from the indication without a reason" for f in factor_exhibits(run, s.table) if f.unexplained]
    if pack is not None:
        if pack.run_id != run.id:
            out.append("the documents were made from another version of the run")
        r = pack.check()
        out += [str(m) for m in r.mismatches]
        out += [f"{s.document}, {s.place}: nothing to check it against" for s in r.unchecked]
    return tuple(out)


@dataclass(frozen=True)
class FinalPackage:
    package: Package
    contents: tuple[Entry, ...]

    @property
    def outstanding(self) -> tuple[Entry, ...]:
        """Documents a person still has to finish before it can be sent."""
        return tuple(e for e in self.contents if e.status not in ("not needed", "supplied"))


def approval_exhibit(run: FilingRun) -> Exhibit:
    return exhibit("Approvals", "Approvals", [Column("item", "Judgment", "text"), Column("value", "Value", "text"), Column("chosen", "Chosen by", "text"), Column("reason", "Reason", "text"),
                                                  Column("by", "Approved by", "text"), Column("when", "When", "text"), Column("note", "Note", "text")],
                   [{"item": r.item, "value": r.shown, "chosen": r.chosen_by, "reason": r.reason, "by": r.by, "when": r.when, "note": r.note} for r in sorted(run.review(), key=lambda r: r.item)])


def final_package(run: FilingRun, *, state: str = LAUNCH[0], line: str = LAUNCH[1], also: Iterable[str] = (), supplied: Iterable[str] = (), **options: Any) -> FinalPackage:
    """The package for sign-off to be sent. Raises :class:`NotReady` with every reason while something is open.

    It holds the engine's part. ``outstanding`` lists what people still have
    to write, sign or fill in. ``options`` go to ``filing.package``.
    """
    package_list(state, line)
    early = blockers(run)
    if early:
        raise NotReady(early)
    p = package(run, **options)
    late = blockers(run, p)
    if late:
        raise NotReady(late)
    listed = contents(run, p, state=state, line=line, also=also, supplied=supplied)
    extra = (approval_exhibit(run), contents_exhibit(listed))
    p = replace(p, exhibits=(*p.exhibits, *extra), built={**p.built, **{e.id: e for e in extra}}, final=True)
    return FinalPackage(p, listed)
