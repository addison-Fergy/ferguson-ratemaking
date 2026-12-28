"""An objection letter, split into its questions.

``read_letter`` takes the letter's text, as copied from SERFF or taken from its
PDF, and gives each question in the Department's own words with the coverages,
exhibits and years it names and the topics of the question bank it matches. A
question that matches nothing keeps an empty topic, so a person sees it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping

from .bank import Topic, topics

# the Department's names and abbreviations for coverages
COVERAGE_WORDS: Mapping[str, str] = {
    "BI": r"(?<!uninsured motorist )(?<!motorists )bodily injury|\bBI\b", "PD": r"(?<!uninsured motorist )(?<!motorists )property damage|\bPD\b", "BIPD": r"\bBIPD\b|\bBI/PD\b|\bBI & PD\b",
    "MP": r"medical payments?|\bmed ?pay\b|\bMED\b|\bMPC?\b", "UM": r"uninsured ?(?:/ ?underinsured )?motorists?(?! property| PD)|\bUM(?:BI)?\b|\bUIM\b",
    "UMPD": r"uninsured motorists? (?:property damage|PD)|\bUMPD\b", "Comp": r"comprehensive (?:cov|phys)|\bcomprehensive\b(?! (?:explan|justif|review|analy|list|summ|resp))|\bcomp\b|\bCP\b",
    "Coll": r"\bcollision\b|\bcoll\b|\bCL\b", "Rental": r"\brental(?: reimb\w*)?\b|\bRR\b", "Towing": r"\btowing\b|roadside|\bERS\b",
}
_HEAD = re.compile(r"^\s*(?:(?:for\s+)?coverage(?:/form/program)?\s*#?\s*\d+\s*[,:]\s*(?P<a>[^:\n]{1,60}?)\s*:?|(?P<b>(?:bodily injury|property damage|medical payments?|uninsured motorists?[^:\n]{0,25}|comprehensive|collision|rental[^:\n]{0,20}|towing[^:\n]{0,20}|BIPD|BI|PD|MED|MPC?|UM(?:BI|PD)?|COMP|COLL|CP|CL|RR)\s*:?))\s*$", re.I)
_ABOUT = re.compile(r"^\s*(?:RE:\s*)?(?:Standard )?Exhibits? #?\d{1,2}(?:\s*(?:,|&|and)\s*\d{1,2})*\s*:?\s*$", re.I)
_ITEM = re.compile(r"^\s*(?:\(?(?P<n>\d{1,2})[.)]\s*(?!\d)|\((?P<l>[a-h])\)\s+)(?P<rest>\S.*)?$")
_NOISE = re.compile(r"^\s*(?:Objection Letter (?:Status|Date).*|Submitted Date.*|Respond By Date.*|Dear .*,?|Introduction:|Sincerely,?|Thank you\.?|Thanks\.?|SERFF Tracking #.*|State:\s.*|TOI/Sub-TOI:.*|Product Name:.*|Project Name/Number:.*|PDF Pipeline.*|\d{8}|- .*\((?:Supporting Document|Rate|Form)\))\s*$")
_COURTESY = re.compile(r"^(?:thank(?:s| you)\b[^.]*\.\s*)?(?:however, to meet basic compliance (?:for|with) this filing, )?(?:please (?:see|respond to) the (?:attach(?:ed)? )?(?:additional )?objections?.{0,60}|please see (?:the )?(?:attached )?(?:objection )?letter.{0,30})?$|^(?:rate template and standard exhibits|general) completion and reconciliation$|^please provide additional information listed below\.?$|^per .{0,20}discussion.{0,60}following:?$", re.I | re.S)
_ASKS = re.compile(r"\?|\b(?:please|explain|provide|submit|update|revise|confirm|clarify|why|how|what)\b", re.I)
_EXHIBIT = re.compile(r"\bexhibits?\s*#?\s*(\d{1,2}[A-C]?)((?:\s*(?:,|and|&|/|or)\s*(?:exhibits?\s*)?\d{1,2}\b(?!/))*)", re.I)
_YEAR = re.compile(r"\((?:19|20)\d{3}, ?\d{2,3}\)|\b(?:19|20)\d\d[1-4]\b|\b20[0-3]\d\b(?!-\d)")


@dataclass(frozen=True)
class Question:
    number: str  # as the letter numbers it, or its place in the letter
    text: str  # the Department's words
    coverages: tuple[str, ...]  # keys of COVERAGE_WORDS; empty when none is named
    exhibits: tuple[str, ...]
    periods: tuple[str, ...]  # years, quarters (YYYYQ) and (year, months) cells it names
    topics: tuple[Topic, ...]  # best match first; empty when the bank has nothing like it

    @property
    def topic(self) -> Topic | None:
        return self.topics[0] if self.topics else None


def coverages_in(text: str) -> tuple[str, ...]:
    return tuple(k for k, p in COVERAGE_WORDS.items() if re.search(p, text, re.I))


def match(text: str, bank: Iterable[Topic] | None = None) -> tuple[Topic, ...]:
    """Topics whose wording the text uses: the most telling wording first, then the order of the bank."""
    flat = " ".join(text.split())
    scored = [(sum(w for p, w in t.patterns if p.search(flat)), -i, t) for i, t in enumerate(topics() if bank is None else bank)]
    return tuple(t for n, _, t in sorted(scored, key=lambda x: (-x[0], -x[1])) if n)


def _blocks(text: str) -> list[tuple[str, list[str]]]:
    """(objection number, lines) without letter headings and signatures."""
    out: list[tuple[str, list[str]]] = [("", [])]
    for line in text.replace("\r", "").split("\n"):
        if re.match(r"^\s*Conclusion:", line) or re.match(r"^\s*Sincerely,?\s*$", line):
            break
        if m := re.match(r"^\s*Objection\s+(\d+)\s*$", line):
            out.append((m[1], []))
            continue
        line = re.sub(r"^\s*(?:Introduction|Comments):\s*", "", line)
        if not _NOISE.match(line):
            out[-1][1].append(line.rstrip())
    return [(n, lines) for n, lines in out if any(x.strip() for x in lines)]


def _whole(items: list[tuple[str, list[str], str]]) -> list[tuple[str, list[str], str]]:
    """"Provide the following: 1. policies 2. premium" is one question, unless its items ask something themselves."""
    out: list[tuple[str, list[str], str]] = []
    i = 0
    while i < len(items):
        number, held, under = items[i]
        j = i + 1
        if not number and " ".join(held).rstrip().endswith(":"):
            while j < len(items) and items[j][0] and items[j][2] == under:
                j += 1
            inside = items[i + 1 : j]
            if inside and all(len(" ".join(x[1])) < 130 and not _ASKS.search(" ".join(x[1])) for x in inside):
                out.append((number, held + [f"{x[0].split('.')[-1]}. {' '.join(x[1])}" for x in inside], under))
                i = j
                continue
        out.append(items[i])
        i += 1
    return out


def read_letter(text: str, bank: Iterable[Topic] | None = None) -> tuple[Question, ...]:
    known = tuple(topics() if bank is None else bank)
    out: list[Question] = []

    def add(number: str, lines: list[str], under: str) -> None:
        words = "\n".join(x.strip() for x in lines if x.strip())
        if not re.search(r"[A-Za-z]{3}", words) or _COURTESY.match(" ".join(words.split())):
            return
        named = coverages_in(words) or coverages_in(under)
        exhibits: dict[str, None] = {}
        for m in _EXHIBIT.finditer(words):
            for x in re.findall(r"\d{1,2}[A-C]?", m[0]):
                exhibits.setdefault(x)
        out.append(Question(number, words, named, tuple(exhibits), tuple(dict.fromkeys(_YEAR.findall(words))), match(words, known)))

    for block, lines in _blocks(text):
        whole = "\n".join(lines)
        if re.search(r"waive|waiver", whole, re.I) and re.search(r"deemer", whole, re.I) and not re.search(r"\?|exhibit|manual", whole, re.I):
            add(block or str(len(out) + 1), lines, "")  # its numbered lines are instructions for one request
            continue
        items: list[tuple[str, list[str], str]] = []  # (number, lines, coverage heading); no number for words outside the list
        under, number, held, last, inner = "", "", [], 0, 0
        for line in lines:
            if h := _HEAD.match(line):
                items.append((number, held, under))
                under, number, held, last, inner = h["a"] or h["b"], "", [], 0, 0
                continue
            if _ABOUT.match(line) and any(x.strip() for x in held):  # "Exhibit 8" on a line of its own starts another subject
                items.append((number, held, under))
                number, held, inner = "", [line], 0
                continue
            m = _ITEM.match(line)
            n = int(m["n"]) if m and m["n"] else 0
            # a list inside a question: "update Exhibit 20 to include:" and then 1, 2, 3
            if n and number and (n == inner + 1 if inner else n == 1 and " ".join(held).rstrip().endswith(":")):
                inner = n
                held.append(line)
                continue
            # a wrapped line can start with a number, so an item has to follow the one before it
            if n and (n == last + 1 or (n == 1 and last)):
                items.append((number, held, under))
                last, inner = n, 0
                number, held = f"{block}.{last}" if block else str(last), [m["rest"] or ""]
            else:
                held.append(line)
        items.append((number, held, under))
        items = _whole([x for x in items if x[1]])
        listed = any(x[0] for x in items)
        for number, held, under in items:
            if number or not listed or _ASKS.search(" ".join(held)):  # words around a list count only when they ask something
                add(number or block or str(len(out) + 1), held, under)
    return tuple(out)
