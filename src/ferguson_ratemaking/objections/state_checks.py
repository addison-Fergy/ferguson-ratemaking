"""The comparisons California makes on every rate filing, made first.

The Department recalculates the Standard Exhibits and compares them with each
other. Its letters word the results the same way each time, for example "Annual
Closed Claim Counts does not match between Exhibit 7 (Converted) and Exhibit 8
for years 20201 and 20211". Each function here repeats one of those comparisons
and names the same cells.

Not every difference is a mistake: Exhibit 7 is by accident year and leaves out
claims older than its first year. The point is to correct it or have the
explanation ready before the question comes.
"""
from __future__ import annotations

import calendar
import math
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable, Iterable

from ..onlevel import RateChange, parallelogram_onlevel_factor
from .workbook import CoverageExhibits, StandardExhibits, Triangle

THRESHOLD = 0.05  # template pages R1 and R2, editions from October 2025: a larger gap between Exhibits 7 and 8 must be explained in the memo
SHOWN = 0.0005  # smallest gap the letters name: fitted to every cell of the 06/16/2023 (PERR-133597619) and 08/01/2024 (WSUN-134134042) letters
TREND_CLAIMS = 6000.0  # full credibility for a trend, personal auto
BIG_GAP = 0.05  # paid and incurred ultimates further apart than this, in the latest two years, were asked about


@dataclass(frozen=True)
class Finding:
    topic: str  # id in the question bank
    coverage: str  # "" for the whole filing
    where: str
    message: str
    cells: tuple[Any, ...] = ()  # years, quarters, or (year, months) where it shows
    size: float | None = None  # largest relative difference, where there is one
    must_fix: bool = False  # the numbers contradict each other, or a rule sets the answer


# ---- pieces ---------------------------------------------------------------------------

def diagonal_changes(t: Triangle) -> dict[int, float]:
    """Exhibit 7 "converted": what the accident years' running totals grew by in each calendar year ending in the same quarter."""
    years, out = sorted(t), {}
    for k, end in enumerate(years):
        grew = 0.0
        for i, y in enumerate(years[: k + 1]):
            row, age = t[y], k - i
            now = row[age] if age < len(row) else None
            if now is None:
                return {}
            grew += now - ((row[age - 1] or 0.0) if age else 0.0)
        out[end] = grew
    return out


def yearly(c: CoverageExhibits, column: str) -> dict[int, float]:
    """Exhibit 8's quarters added up to years ending where Exhibit 7's do."""
    if c.losses is None or not c.triangles:
        return {}
    ends = {y for t in c.triangles.values() for y in t}
    s = c.losses[column]
    quarters = list(s.index)
    return {q: float(s.iloc[i - 3 : i + 1].sum()) for i, q in enumerate(quarters) if i >= 3 and q in ends and s.iloc[i - 3 : i + 1].notna().all()}


def _cells(a: Triangle, b: Triangle, bad: Callable[[float, float], bool]) -> tuple[tuple[int, int], ...]:
    return tuple((y, 12 * (j + 1)) for y in sorted(a) for j, x in enumerate(a[y]) if y in b and j < len(b[y]) and x is not None and b[y][j] is not None and bad(x, b[y][j]))


def _add(a: Triangle, b: Triangle, sign: float = 1.0) -> Triangle:
    return {y: tuple(None if u is None or v is None else u + sign * v for u, v in zip(a[y], b[y])) for y in a if y in b}


def _some(t: Triangle | None) -> bool:
    return t is not None and any(x for row in t.values() for x in row)


def _decimal(d: date) -> float:
    return d.year + (d - date(d.year, 1, 1)).days / (366 if calendar.isleap(d.year) else 365)


def listed(cells: Iterable[Any], most: int = 8) -> str:
    x = [f"({c[0]}, {c[1]})" if isinstance(c, tuple) else str(c) for c in cells]
    return ", ".join(x[:most]) + (f" and {len(x) - most} more" if len(x) > most else "")


# ---- one coverage ---------------------------------------------------------------------

def claim_counts(e: StandardExhibits, c: CoverageExhibits) -> list[Finding]:
    t, out = c.triangles, []
    paid, reported, with_pay, without = (t.get(k) for k in ("paid count", "reported count", "closed with payment", "closed without payment"))
    over = lambda a, b: a > b + 1e-6
    where = "Exhibit 7"
    if _some(paid) and _some(reported) and _some(without) and not e.paid_counts_include_unpaid:
        if cells := _cells(_add(paid, without), reported, over):
            out.append(Finding("claim counts out of order", c.name, where, f"paid claims plus claims closed without payment exceed reported claims at {listed(cells)}", cells, must_fix=True))
    if _some(paid) and _some(with_pay):
        closed = _add(with_pay, without) if e.paid_counts_include_unpaid and without else with_pay
        name = "claims closed with and without payment exceed" if e.paid_counts_include_unpaid else "claims closed with payment exceed"
        if cells := _cells(closed, paid, over):
            out.append(Finding("claim counts out of order", c.name, where, f"{name} paid claims at {listed(cells)}", cells, must_fix=True))
        elif not _cells(paid, closed, over):
            also = " and without" if e.paid_counts_include_unpaid else ""
            out.append(Finding("paid counts equal closed counts", c.name, where, f"paid claims equal claims closed with{also} payment in every cell, so no open claim shows a payment"))
    return out


def loss_triangles(e: StandardExhibits, c: CoverageExhibits) -> list[Finding]:
    t, out = c.triangles, []
    for kind in ("", " loss"):
        paid, incurred = t.get(f"paid{kind}"), t.get(f"incurred{kind}")
        if _some(paid) and _some(incurred) and (cells := _cells(incurred, paid, lambda a, b: a < b - 0.5)):
            out.append(Finding("loss triangles out of order", c.name, "Exhibit 7", f"incurred losses{'' if kind else ' with DCCE'} are below paid at {listed(cells)}", cells))
            break
    for k in ("paid", "incurred"):
        parts = [t.get(f"{k}{x}") for x in ("", " loss", " dcce")]
        if k == "incurred" and e.tracks_incurred_dcce is False:
            parts[2] = t.get("paid dcce")  # with no reserves for DCCE, incurred DCCE is what was paid
        if all(_some(x) for x in parts[:2]) and parts[2]:
            if cells := _cells(parts[0], _add(parts[1], parts[2]), lambda a, b: abs(a - b) > 1.0):
                out.append(Finding("loss triangles out of order", c.name, "Exhibit 7", f"{k} loss and DCCE is not {k} loss plus {'paid' if k == 'incurred' and e.tracks_incurred_dcce is False else k} DCCE at {listed(cells)}", cells, must_fix=True))
    return out


def dcce(e: StandardExhibits, c: CoverageExhibits) -> list[Finding]:
    t, out = c.triangles, []
    paid, incurred = t.get("paid dcce"), t.get("incurred dcce")
    if _some(t.get("paid loss")):
        zero = [n for n, x in (("paid", paid), ("incurred", incurred)) if x is not None and x and not _some(x) and (n == "paid" or e.tracks_incurred_dcce)]
        if zero:
            out.append(Finding("no dcce shown", c.name, "Exhibit 7", f"the {' and '.join(zero)} DCCE triangle{'s are' if len(zero) > 1 else ' is'} all zero"))
    if e.tracks_incurred_dcce and _some(paid) and _some(incurred) and not _cells(incurred, paid, lambda a, b: abs(a - b) > 0.5):
        out.append(Finding("incurred dcce equals paid dcce", c.name, "Exhibit 7", "incurred DCCE equals paid DCCE in every cell, though the General page says DCCE reserves are tracked", must_fix=True))
    if e.tracks_incurred_dcce is False and c.basis == "Incurred - Loss & DCCE":
        out.append(Finding("incurred dcce equals paid dcce", c.name, "Exhibit 7", "incurred loss and DCCE is selected, though the General page says DCCE reserves are not tracked"))
    if e.losses_include_dcce is False and "DCCE" in c.basis:
        out.append(Finding("trend data treats dcce differently", c.name, "Exhibits 7 and 8", "losses are developed with DCCE and the company's trend data leaves it out"))
    if e.losses_include_dcce and e.complement_includes_dcce is False and c.complement is not None and (c.loss_trend.credibility or 1.0) < 1.0:
        out.append(Finding("trend data treats dcce differently", c.name, "Exhibit 8", "the company's trend data includes DCCE and the complement's does not"))
    return out


def odd_amounts(e: StandardExhibits, c: CoverageExhibits) -> list[Finding]:
    out = []
    for k in ("paid loss", "paid dcce", "paid"):
        if cells := tuple((y, 12 * (j + 1)) for y, row in sorted(c.triangles.get(k, {}).items()) for j, x in enumerate(row) if x is not None and x < -0.5):
            out.append(Finding("negative amounts", c.name, "Exhibit 7", f"{k.replace('dcce', 'DCCE')} is negative at {listed(cells)}", cells))
            break
    if c.losses is not None:
        q, dollars = c.losses, c.losses.closed_paid.fillna(0)
        gone = () if e.closed_counts_include_unpaid else tuple(int(x) for x in q.index[(q.closed > 0) & (dollars == 0)])
        if gone and dollars.any():
            out.append(Finding("closed claims without dollars", c.name, "Exhibit 8", f"claims closed with payment but total paid is zero in {listed(gone)}", gone, must_fix=True))
        if none := tuple(int(x) for x in q.index[(q.closed == 0) & (dollars > 0)]):
            out.append(Finding("closed claims without dollars", c.name, "Exhibit 8", f"total paid is above zero but no claim closed in {listed(none)}", none, must_fix=True))
    return out


def exhibits_7_and_8(e: StandardExhibits, c: CoverageExhibits) -> list[Finding]:
    """The same claims by accident year and by calendar quarter."""
    t, out = c.triangles, []
    closed = t.get("closed with payment", {})
    if e.closed_counts_include_unpaid and "closed without payment" in t:
        closed = _add(closed, t["closed without payment"])
    pairs = (("paid losses", t.get("paid" if e.losses_include_dcce is not False else "paid loss", {}), "paid"), ("reported claims", t.get("reported count", {}), "reported"), ("closed claims", closed, "closed"))
    for name, triangle, column in pairs:
        if not _some(triangle):
            continue
        ours, theirs = diagonal_changes(triangle), yearly(c, column)
        gaps = {y: ours[y] - theirs[y] for y in ours if y in theirs and abs(ours[y] - theirs[y]) > SHOWN * abs(theirs[y])}
        if gaps:
            share = {y: abs(g) / abs(theirs[y]) if theirs[y] else math.inf for y, g in gaps.items()}
            worst = max(share, key=lambda y: share[y])
            size = share[worst]
            by = "" if math.isinf(size) else f", by up to {size:.1%} ({ours[worst]:,.0f} against {theirs[worst]:,.0f} in {worst})"
            out.append(Finding("exhibit 7 against exhibit 8", c.name, "Exhibits 7 and 8", f"{name} differ for the years ending {listed(sorted(gaps))}{by}", tuple(sorted(gaps)), size, size > THRESHOLD))
    return out


def development(e: StandardExhibits, c: CoverageExhibits) -> list[Finding]:
    out = []
    late = []
    for k in ("paid", "paid loss", "incurred", "incurred loss"):
        rows = [r for r in c.triangles.get(k, {}).values() if len(r) == 10 and r[8] and r[9] is not None]
        if rows and abs(rows[0][9] / rows[0][8] - 1) > 0.001:
            late.append((k, rows[0][9] / rows[0][8]))
    if late:
        moves = ", ".join(f"{k.replace('dcce', 'DCCE')} x{f:.4f}" for k, f in late)
        out.append(Finding("development at the last age", c.name, "Exhibit 7", f"losses still move between 108 and 120 months ({moves})", size=max(abs(f - 1) for _, f in late)))
    kind = "Pure Loss" if "Pure Loss" in c.basis else "Loss & DCCE"
    paid, incurred = (c.ultimates.get(f"{k} - {kind}", ()) for k in ("Paid", "Incurred"))
    years = sorted(c.triangles.get("paid", {}))
    gaps = {y: i / p - 1 for y, p, i in list(zip(years, paid, incurred))[-2:] if p and i is not None and abs(i / p - 1) > BIG_GAP}
    if gaps:
        worst = max(gaps, key=lambda y: abs(gaps[y]))
        out.append(Finding("paid or incurred development", c.name, "Exhibit 7", f"the incurred ultimate is {abs(gaps[worst]):.0%} {'above' if gaps[worst] > 0 else 'below'} the paid one for {worst}; {c.basis or 'neither'} is selected", tuple(gaps), abs(gaps[worst])))
    return out


def trend_credibility(e: StandardExhibits, c: CoverageExhibits) -> list[Finding]:
    """The square root rule on 6,000 claims, counted over every quarter behind the fitted points."""
    p, s = c.loss_trend, c.losses
    if p.credibility is None or p.points is None or s is None or not p.frequency_basis:
        return []
    column = "reported" if p.frequency_basis.startswith("Reported") else "closed"
    n = float(s[column].iloc[-(p.points + 3):].sum())
    want = min(1.0, math.sqrt(max(n, 0.0) / TREND_CLAIMS))
    if abs(want - p.credibility) < 0.005:
        return []
    return [Finding("trend credibility", c.name, "Exhibits 8 and 10", f"trend credibility is {p.credibility:.1%}; {n:,.0f} {column} claims over the {p.points} points give {want:.1%}", size=abs(want - p.credibility), must_fix=True)]


def current_level(e: StandardExhibits, c: CoverageExhibits) -> list[Finding]:
    """Premium at current rates against the parallelogram method on the listed rate changes."""
    if not e.rate_changes or c.premium is None or not e.term_months:
        return []
    changes = [RateChange(_decimal(d), x.get(c.name, 0.0)) for d, x in e.rate_changes]
    off = {}
    for q, row in c.premium.iterrows():
        if not row.earned or not row.on_level or math.isnan(row.on_level):
            continue
        a = q // 10 + (q % 10 - 1) / 4
        want = parallelogram_onlevel_factor(changes, a, a + 0.25, e.term_months / 12).factor
        if abs(row.on_level / row.earned - want) > 0.005:
            off[int(q)] = row.on_level / row.earned / want - 1
    if not off:
        return []
    worst = max(off, key=lambda q: abs(off[q]))
    return [Finding("premium at current rates", c.name, "Exhibit 5", f"factors to current rates differ from the parallelogram method in {listed(off)}, by up to {abs(off[worst]):.1%}", tuple(off), abs(off[worst]))]


def trend_choice(e: StandardExhibits, c: CoverageExhibits) -> list[Finding]:
    """The selections the Department asks an actuary to justify."""
    p, out = c.loss_trend, []
    if p.points is None:
        return out
    text = f"{p.points} points, {p.frequency_basis.lower()} frequency, {p.severity_basis.lower()} severity"
    if p.frequency_points is not None and p.frequency_points != p.points:
        out.append(Finding("different points for frequency and severity", c.name, "Exhibit 8", f"frequency uses {p.frequency_points} points and severity {p.points}"))
    if c.premium_trend.points is not None and c.premium_trend.points != p.points:
        out.append(Finding("different points for premium and losses", c.name, "Exhibits 5 and 8", f"premium uses {c.premium_trend.points} points and losses {p.points}; the instructions ask for the same number", must_fix=True))
    out.append(Finding("trend selection", c.name, "Exhibits 5 and 8", f"selected: {text}"))
    if p.points >= 20 and _quick(c):
        out.append(Finding("long trend on a fast coverage", c.name, "Exhibits 5 and 8", f"{p.points} points on a coverage whose claims close quickly"))
    if c.premium_trend.annual is not None and c.premium_trend.annual < -0.01:
        out.append(Finding("falling premium trend", c.name, "Exhibit 5", f"average premium at current rates falls {abs(c.premium_trend.annual):.1%} a year"))
    return out


def _quick(c: CoverageExhibits) -> bool:
    """Is a year's paid loss nearly complete a year later? True of property damage, comprehensive and collision."""
    rows = [r for r in c.triangles.get("paid", {}).values() if len(r) >= 4 and r[1] and r[3]]
    return bool(rows) and sum(r[1] for r in rows) >= 0.95 * sum(r[3] for r in rows)


def trend_period(e: StandardExhibits, c: CoverageExhibits) -> list[Finding]:
    """From the middle of the latest year to the average date losses happen under the new rates, which last a year."""
    p, q = c.loss_trend.period, e.latest_quarter
    if p is None or q is None or e.effective is None or not e.term_months:
        return []
    middle = date(q // 10 - (1 if q % 10 < 3 else 0), (q % 10 - 3) % 4 * 3 + 4 if q % 10 != 2 else 1, 1)
    want = (e.effective - middle).days / 365.25 + 0.5 + e.term_months / 24
    if abs(want - p) <= 0.01:
        return []
    return [Finding("trend period", c.name, "Exhibits 5 and 8", f"the trend period is {p:.3f} years; dates and a {e.term_months:g} month term give {want:.3f}", size=abs(want - p), must_fix=True)]


CHECKS = (claim_counts, loss_triangles, dcce, odd_amounts, exhibits_7_and_8, development, trend_credibility, current_level, trend_period, trend_choice)


def state_checks(e: StandardExhibits) -> tuple[Finding, ...]:
    """Every comparison, coverage by coverage."""
    return tuple(f for c in e.coverages for check in CHECKS for f in check(e, c))
