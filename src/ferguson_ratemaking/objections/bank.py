"""What California asks about personal auto filings, collected from real objection letters.

``question_bank.json`` holds it as data: each topic with the wording that marks
it, how often it was asked, which of the engine's numbers answer it, what only
the carrier can supply, and real questions with the SERFF number and date they
come from. Adding a topic, a state or a line is a change to the file.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any, Mapping

STAGES = ("intake", "reconciliation", "actuarial", "impact", "class plan", "procedure")


@dataclass(frozen=True)
class Example:
    filing: str  # SERFF tracking number
    date: str
    question: str


@dataclass(frozen=True)
class Topic:
    id: str
    title: str
    stage: str
    patterns: tuple[tuple[re.Pattern[str], int], ...]  # with a weight: 3 where the wording settles it, written with a leading ! in the file
    exhibits: tuple[str, ...]  # the state's exhibits it is about
    evidence: tuple[str, ...]  # names in ``reply.EVIDENCE``: numbers of the run that answer it
    choices: tuple[str, ...]  # judgments of the run whose recorded reason answers it
    opening: str  # how the draft answer begins, true of any filing
    needs: tuple[str, ...]  # what only the carrier can supply
    prevent: str  # what to do before filing so that it is not asked
    answered: str  # what carriers answered, and how it went
    filings: int  # how many of the filings with letters were asked
    examples: tuple[Example, ...]


def parse(record: Mapping[str, Any]) -> tuple[Topic, ...]:
    out = []
    for t in record["topics"]:
        if t["stage"] not in STAGES:
            raise ValueError(f"{t['id']}: unknown stage '{t['stage']}'")
        out.append(Topic(t["id"], t["title"], t["stage"], tuple((re.compile(p.removeprefix("!"), re.I), 3 if p.startswith("!") else 1) for p in t["patterns"]), tuple(t["exhibits"]), tuple(t["evidence"]), tuple(t["choices"]),
                         t["opening"], tuple(t["needs"]), t["prevent"], t["answered"], t["filings"], tuple(Example(**x) for x in t["examples"])))
    if len({t.id for t in out}) != len(out):
        raise ValueError("a topic is listed twice")
    return tuple(out)


@lru_cache(maxsize=1)
def _record() -> Mapping[str, Any]:
    return json.loads(resources.files(__package__).joinpath("question_bank.json").read_text())


@lru_cache(maxsize=1)
def topics() -> tuple[Topic, ...]:
    return parse(_record())


def topic(id: str) -> Topic:
    for t in topics():
        if t.id == id:
            return t
    raise KeyError(f"the question bank has no topic '{id}'")


def filings_read() -> int:
    """How many filings with objection letters the counts are out of."""
    return int(_record()["filings"])
