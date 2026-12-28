"""The numbers in California's Standard Exhibits, from a filled workbook or from a filing run.

The Department recalculates these exhibits and compares them with each other
before a person reads anything. ``StandardExhibits`` holds what it compares, so
``state_checks`` can do the same first.

``read_workbook`` reads a filled template, any edition from 2019 on. It reads
saved cell values only and runs no macros. ``from_run`` takes the same numbers
from a filing run, where the run has them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from ..run.growth import points_in

# short name -> the template's name for the triangle
TRIANGLES = {
    "paid": "Paid Loss & DCCE", "paid loss": "Paid Loss", "paid dcce": "Paid DCCE",
    "incurred": "Incurred Loss & DCCE", "incurred loss": "Incurred Loss", "incurred dcce": "Incurred DCCE",
    "reported count": "Reported Claim Count", "paid count": "Paid Claim Count",
    "closed with payment": "Closed With Payment Claim Count", "closed without payment": "Closed Without Payment Claim Count",
}
SERIES = ("exposure", "closed", "reported", "paid", "closed_paid")  # Exhibit 8's columns, in order

Triangle = Mapping[int, tuple[float | None, ...]]  # year ending (YYYYQ) -> value at 12, 24, ... months


@dataclass(frozen=True)
class TrendPick:
    """What Exhibit 8 or Exhibit 5 selects."""

    points: int | None = None
    frequency_basis: str = ""  # Reported | Closed
    severity_basis: str = ""  # Paid | Total Paid (w/Partials)
    frequency_points: int | None = None  # where a filing gives the two different lengths
    annual: float | None = None  # after credibility for losses
    credibility: float | None = None
    period: float | None = None  # trend period in years, for the latest year


@dataclass(frozen=True)
class CoverageExhibits:
    name: str
    premium: pd.DataFrame | None = None  # by quarter (YYYYQ): exposure, earned, on_level
    losses: pd.DataFrame | None = None  # by quarter: SERIES
    complement: pd.DataFrame | None = None  # by quarter: SERIES, from the industry
    triangles: Mapping[str, Triangle] = field(default_factory=dict)  # by the short names above
    ultimates: Mapping[str, tuple[float | None, ...]] = field(default_factory=dict)  # "Paid - Loss & DCCE" -> by year, oldest first
    basis: str = ""  # the development method selected, in the template's words
    premium_trend: TrendPick = TrendPick()
    loss_trend: TrendPick = TrendPick()


@dataclass(frozen=True)
class StandardExhibits:
    coverages: tuple[CoverageExhibits, ...]
    source: str = ""
    edition: str = ""
    effective: date | None = None
    latest_quarter: int | None = None  # YYYYQ
    paid_counts_include_unpaid: bool | None = None  # does "paid claims" also count claims closed for nothing
    closed_counts_include_unpaid: bool | None = None  # the same for Exhibit 8's closed claims
    losses_include_dcce: bool | None = None
    complement_includes_dcce: bool | None = None
    tracks_incurred_dcce: bool | None = None
    term_months: float | None = None
    rate_changes: tuple[tuple[date, Mapping[str, float]], ...] | None = None  # Exhibit 2; None where the edition has none

    def __getitem__(self, coverage: str) -> CoverageExhibits:
        return next(c for c in self.coverages if c.name == coverage)


# ---- reading a workbook -------------------------------------------------------------

Rows = list[list[Any]]


def _cell(rows: Rows, r: int, c: int) -> Any:
    return rows[r][c] if 0 <= r < len(rows) and 0 <= c < len(rows[r]) else None


def _num(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _text(x: Any) -> str:
    return " ".join(str(x).split()) if x is not None else ""


def _find(rows: Rows, start: str, column: int = 0, after: int = 0) -> int | None:
    return next((r for r in range(after, len(rows)) if _text(_cell(rows, r, column)).startswith(start)), None)


def _sheet(book: Mapping[str, Rows], name: str) -> Rows | None:
    """A sheet by what it holds: the number in front of its name moves between editions."""
    return next((v for k, v in book.items() if k.split(".", 1)[-1].strip() == name), None)


def _points(x: Any) -> int | None:
    t = _text(x)
    return int(t.split()[0]) if t.endswith("pt") and t.split()[0].isdigit() else None


def _yes(x: Any, yes: str = "Yes") -> bool | None:
    t = _text(x)
    return None if not t else t.startswith(yes)


def _series(rows: Rows, at: int, head: int, names: tuple[str, ...]) -> pd.DataFrame | None:
    out, r = {}, head + 1
    while (q := _num(_cell(rows, r, at))) is not None:
        out[int(q)] = [_num(_cell(rows, r, at + 2 + j)) for j in range(len(names))]
        r += 1
    f = pd.DataFrame.from_dict(out, orient="index", columns=list(names), dtype=float)
    return None if f.empty or f.isna().all().all() else f


def _beside(rows: Rows, label: str, at: int, lo: int, hi: int, width: int = 6) -> list[Any]:
    r = next((r for r in range(lo, min(hi, len(rows))) if _text(_cell(rows, r, at)).startswith(label)), None)
    return [] if r is None else [v for c in range(at + 1, at + 1 + width) if (v := _cell(rows, r, c)) is not None]


def _coverage_columns(rows: Rows, row: int, names: list[str]) -> dict[str, int]:
    """Coverage -> column its block starts in. Blocks are in the order of the General page, so a misspelt heading still finds its place."""
    at = [c for c, v in enumerate(rows[row]) if _text(v)] if row < len(rows) else []
    exact = {_text(rows[row][c]): c for c in at}
    return {n: exact.get(n, at[i] if i < len(at) else -1) for i, n in enumerate(names)}


def read_workbook(path: str | Path) -> StandardExhibits:
    try:
        import openpyxl
    except ImportError as e:  # pragma: no cover
        raise ImportError('reading a workbook needs openpyxl: pip install -e ".[data]"') from e
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    book = {}
    for ws in wb.worksheets:
        ws.reset_dimensions()
        book[ws.title] = [list(r) for r in ws.iter_rows(values_only=True)]
    wb.close()
    return from_sheets(book, Path(path).name)


def from_sheets(book: Mapping[str, Rows], source: str = "") -> StandardExhibits:
    """``book``: sheet name -> rows of cell values."""
    general, prem, dev, loss = (_sheet(book, n) for n in ("General", "Exhibit 5", "Exhibit 7 - Annual", "Exhibit 8"))
    gone = [n for n, s in (("General", general), ("Exhibit 5", prem), ("Exhibit 7 - Annual", dev), ("Exhibit 8", loss)) if s is None]
    if gone:
        raise ValueError(f"{source or 'the workbook'} is not a filled Standard Exhibits Template: it has no {', '.join(gone)} page")
    top = _find(general, "Detailed Line Description")
    names = []
    for r in range((top or 0) + 3, (top or 0) + 13):
        n = _text(_cell(general, r, 2))
        if n and not n.isdigit():
            names.append(n)

    def answer(start: str) -> Any:
        r = _find(general, start)
        return None if r is None else _cell(general, r, 2)

    when = _find(general, "Proposed Effective Date")
    day = _cell(general, when, 1) if when is not None else None
    settings = book.get("Settings", [])
    edition = _text(next((_cell(settings, r, 1) for r in range(len(settings)) if _text(_cell(settings, r, 0)).startswith("Edition_Date")), ""))
    latest = _num(answer("Most Recent Fiscal Period in Loss and Premium Trend"))
    head5 = next((r for r in range(len(prem)) if _text(_cell(prem, r, 1)).startswith("Calendar YYYYQ")), 9)
    heads8 = [r for r in range(len(loss)) if _text(_cell(loss, r, 1)).startswith("Calendar YYYYQ")]
    at5, at8 = _coverage_columns(prem, 5, names), _coverage_columns(loss, 4, names)
    at7 = _coverage_columns(dev, 4, names)
    out = []
    for n in names:
        p, q, t = at5[n], at8[n], at7[n]
        pick5, pick8 = _beside(prem, "Selected", p, head5, len(prem)), _beside(loss, "Selected", q, heads8[0], heads8[1] if len(heads8) > 1 else len(loss))
        end = heads8[1] if len(heads8) > 1 else len(loss)
        freq, sev, both = (_beside(loss, k, q, heads8[0], end) for k in ("Frequency:", "Severity:", "Pure Premium:"))
        numbers = [_num(v) for v in both]
        numbers = [v for v in numbers if v is not None]
        periods = [v for v in _beside(loss, "Year in Experience", q, heads8[0], end) + _beside(loss, "Trend Period", q, heads8[0], end) if _num(v)]
        words = lambda row: next((_text(v) for v in row if isinstance(v, str) and _points(v) is None), "")
        shapes, selected, ultimates = _triangles(dev, t)
        out.append(CoverageExhibits(
            n, _series(prem, p, head5, ("exposure", "earned", "on_level")), _series(loss, q, heads8[0], SERIES),
            _series(loss, q, heads8[1], SERIES) if len(heads8) > 1 else None, shapes, ultimates, selected,
            TrendPick(next((_points(v) for v in pick5 if _points(v)), None), annual=next((v for v in map(_num, pick5) if v is not None), None)),
            TrendPick(next((_points(v) for v in (*sev, *pick8) if _points(v)), None), words(freq), words(sev), next((_points(v) for v in (*freq, *pick8) if _points(v)), None),
                      numbers[-1] if numbers else None, numbers[1] if len(numbers) > 2 else None, _num(periods[0]) if periods else None)))
    return StandardExhibits(
        tuple(out), source, edition, day.date() if isinstance(day, datetime) else None, int(latest) if latest else None,
        _yes(answer("Does Exhibit 7 - Paid Claim Counts include Closed without")),
        # editions from 2025 no longer ask: closed claims leave out those closed for nothing
        _yes(answer("Does Exhibit 8 - Closed Claim Counts include Closed without")) or False,
        _yes(answer("Does the Company-Specific Loss Trend Data"), "Includes"), _yes(answer("Does the Complement Loss Trend Data"), "Includes"),
        _yes(answer("Does the Company track DCCE")), _num(answer("What is the average policy term")), _rate_history(book, names))


def _triangles(dev: Rows, at: int) -> tuple[dict[str, Triangle], str, dict[str, tuple[float | None, ...]]]:
    shapes: dict[str, Triangle] = {}
    wanted = {f"Non-Catastrophe {v} Development - Annual Triangles": k for k, v in TRIANGLES.items()}
    for r in range(len(dev)):
        k = wanted.get(_text(_cell(dev, r, 0)))
        if k is None:
            continue
        ages = next((h for h in range(r, r + 6) if _text(_cell(dev, h, at)).startswith("Fiscal") or _text(_cell(dev, h, 0)).startswith("Fiscal")), r + 4)
        rows = {}
        for y in range(ages + 1, ages + 11):
            year = _num(_cell(dev, y, at)) or _num(_cell(dev, y, 0))
            if year:
                cells = [_num(_cell(dev, y, at + 2 + j)) for j in range(10)]
                while cells and cells[-1] is None:
                    cells.pop()
                rows[int(year)] = tuple(cells)
        shapes[k] = rows
    picks = [v for v in _beside(dev, "Selected Ultimate Loss", at, 0, 12) if isinstance(v, str)]
    ultimates = {}
    for r in range(8, 24):
        name = _text(_cell(dev, r, 0))
        if name.startswith(("Paid - ", "Incurred - ")):
            ultimates[name] = tuple(_num(_cell(dev, r, at + 2 + j)) for j in range(10))
    return shapes, _text(picks[0]) if picks else "", ultimates


def _rate_history(book: Mapping[str, Rows], names: list[str]) -> tuple[tuple[date, Mapping[str, float]], ...] | None:
    s = _sheet(book, "Exhibit 2")
    head = None if s is None else _find(s, "CDI Filing Number")
    if s is None or head is None:
        return None
    at = {n: c for n in names for c in range(2, len(s[head])) if _text(s[head][c]) == n}
    out = []
    for r in range(head + 1, len(s)):
        when = _cell(s, r, 1)
        if isinstance(when, datetime):
            out.append((when.date(), {n: _num(_cell(s, r, c)) or 0.0 for n, c in at.items()}))
    return tuple(sorted(out, key=lambda x: x[0]))


# ---- the same numbers from a run ------------------------------------------------------

def _ends(start: Any, months: int) -> int:
    """YYYYQ of the last quarter in the ``months`` that begin on ``start``."""
    last = pd.Timestamp(start) + pd.DateOffset(months=months) - pd.Timedelta(days=1)
    return last.year * 10 + last.quarter


def from_run(run: Any) -> StandardExhibits:
    """What Exhibits 5, 7 and 8 will show if they are filled from this run.

    A run holds no count of paid claims, so checks on that triangle wait for the
    workbook. DCCE appears apart only where the loss data has it apart.
    """
    s, out = run.settings, []
    prepared = {c: run[f"losses/{c}"] for c in s.coverages}
    apart = any((p.paid_alae != 0).any() for p in prepared.values())
    reserves = any((p.case_alae != 0).any() for p in prepared.values())
    for c in s.coverages:
        p = prepared[c][~prepared[c]["cat"]]
        over = lambda k: p[k].fillna(0.0) if k in p else 0.0
        values = {"paid": p.paid_loss + p.paid_alae + over("paid_excess"), "incurred": p.incurred_loss + p.incurred_alae + over("incurred_excess")}
        if apart:
            values |= {"paid loss": p.paid_loss + over("paid_excess"), "paid dcce": p.paid_alae, "incurred loss": p.incurred_loss + over("incurred_excess"), "incurred dcce": p.incurred_alae}
        if "reported" in p:
            values["reported count"] = p.reported
        if "closed" in p and "closed_with_pay" in p:
            values |= {"closed with payment": p.closed_with_pay, "closed without payment": p.closed - p.closed_with_pay}
        shapes = {}
        for k, v in values.items():
            t = p.assign(_v=v).pivot_table(index="origin_start", columns="age", values="_v", aggfunc="sum", min_count=1)
            t = t.reindex(columns=range(12, 121, 12)).iloc[-10:]
            shapes[k] = {_ends(y, 12): tuple(None if pd.isna(x) else float(x) for x in row)[: 10 if len(t) < 10 else len(t) - i] for i, (y, row) in enumerate(t.iterrows())}
        q = run[f"trend series/{c}"].quarters
        losses = None
        if run.sources.quarterly and q is not None and len(q):
            losses = pd.DataFrame({"exposure": q.earned_exposure, "closed": q.claims, "reported": q.get("reported"), "paid": q.loss, "closed_paid": q.get("closed_loss")}, dtype=float)
            losses.index = [_ends(d, 3) for d in q.index]
        t, m, dev = run[f"trend/{c}"], run[f"premium trend/{c}"], run[f"development/{c}"]
        n, view = points_in(t.label), run[f"growth/{c}"]
        z = next((o.credibility for o in view.options if o.label == t.label), None) if view is not None else None
        pick = TrendPick(n, "Reported" if t.label.startswith("reported") else "Closed", "Total Paid (w/Partials)" if "closed severity" in t.label else "Paid", n, t.annual, z) if n else TrendPick(annual=t.annual)
        length = m.label.removesuffix(" points")
        out.append(CoverageExhibits(c, None, losses, None, shapes, {}, f"{dev.basis.capitalize()} - Loss & DCCE", TrendPick(int(length) if length.isdigit() else None, annual=m.annual), pick))
    return StandardExhibits(tuple(out), "the filing run", "", s.effective, _ends(pd.Timestamp(s.valuation) + pd.Timedelta(days=1) - pd.DateOffset(months=3), 3), None, False,
                            True, None, reserves if apart else None, float(s.term_months), None)
