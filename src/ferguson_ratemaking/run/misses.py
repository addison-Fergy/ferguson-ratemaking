"""How far recommended growth rates have missed, and the band that puts round a new one.

Trends are uncertain on nearly every coverage, so a warning on each one points
nowhere. What helps is the size of the usual miss. It was measured: twenty
approved California personal auto filings were cut one and two years short, the
engine recommended a trend from what was left, and the quarters that followed
showed what really happened. ``data/past_misses.json`` holds every one of those
misses. ``band`` turns them into the range that held the outcome eight times in
ten.

The band says nothing about which trend is right. It was measured for the
engine's recommendation, so it stays where that puts it when a person chooses
another.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any, Mapping

import numpy as np

SHARE = 0.8  # of past outcomes inside the band
FEW_BOOKS = 50  # fewer whole filings than this make a thin sample
LINE = "personal auto"


@dataclass(frozen=True)
class Band:
    """Where the outcome lay ``share`` of the time, measured from the recommended trend."""

    centre: float
    low: float
    high: float
    cases: int
    filings: int
    carriers: int
    years_ahead: float  # from the last data to the middle of the hidden year
    share: float = SHARE

    @property
    def thin(self) -> bool:
        return self.cases < FEW_BOOKS

    @property
    def basis(self) -> str:
        n = f"{self.cases} coverages in " if self.cases != self.filings else ""
        return f"{n}{self.filings} California filings from {self.carriers} carrier groups, looking {self.years_ahead:g} years past the data"


@lru_cache(maxsize=1)
def evidence() -> Mapping[str, Any]:
    return json.loads(resources.files(__package__).joinpath("data/past_misses.json").read_text())


def horizon(years: float) -> str:
    """The measured horizon that stands for this one. Between two, the farther: a miss grows with time."""
    known = sorted(evidence()["horizons"], key=float)
    return next((k for k in known if years <= float(k) + 0.25), known[-1])


def applies(method: str, line: str) -> bool:
    return method == "california" and line.strip().lower() == LINE


def band(what: str, centre: float, years: float) -> Band:
    """``what``: ``growth`` (a year, net of premium), ``level`` (the change a cost gives) or ``book`` (the same for the whole filing)."""
    h = horizon(years)
    data = evidence()["horizons"][h]
    column = {"growth": 3, "level": 4}
    rows = [(r[0], r[column[what]]) for r in data["coverages"]] if what != "book" else [tuple(r) for r in data["books"]]
    low, high = np.quantile([m for _, m in rows], [(1 - SHARE) / 2, (1 + SHARE) / 2])
    move = lambda m: (1.0 + centre) * math.exp(float(m)) - 1.0
    return Band(centre, move(low), move(high), len(rows), len(data["books"]), len({g for g, _ in rows}), float(h))


__all__ = ["Band", "SHARE", "applies", "band", "evidence", "horizon"]
