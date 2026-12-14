"""Arithmetic checks on a filing's own exhibits.

Regulators recompute the totals, averages and percent changes that a filing
shows and object when they do not tie. These functions do the same so an
exhibit can be checked before it is filed (or a competitor's exhibit read with
care). Each returns a list of :class:`Finding`; an empty list means the exhibit
ties within the stated tolerance.

* :func:`check_total` compares a column's parts with the total it shows.
* :func:`check_dislocation_rows` checks a customer dislocation (rate impact)
  table: each band's change lies in its range, average premiums and average
  dollar changes equal the band's premium over its count, the percent change
  shown matches, and the total row ties to the bands.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .rounding import round_half_up


@dataclass(frozen=True)
class Finding:
    row: str
    check: str
    expected: float
    shown: float

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"{self.row}: {self.check} computes {self.expected:,.2f}, exhibit shows {self.shown:,.2f}"


def check_total(row: str, parts: Sequence[float], shown_total: float, tolerance: float = 0.5) -> list[Finding]:
    total = sum(parts)
    return [] if abs(total - shown_total) <= tolerance else [Finding(row, "sum of parts", total, shown_total)]


@dataclass(frozen=True)
class DislocationRow:
    """One band of a dislocation exhibit, as printed. Changes are decimals (0.05 = 5%)."""

    low: float  # band is (low, high]
    high: float
    policies: int
    current_premium: float
    proposed_premium: float
    average_current: float | None = None
    average_proposed: float | None = None
    average_dollar_change: float | None = None
    shown_change: float | None = None

    @property
    def label(self) -> str:
        return f"{self.low:+.0%} to {self.high:+.0%}"


def check_dislocation_rows(
    rows: Sequence[DislocationRow],
    total: DislocationRow | None = None,
    dollar_tolerance: float = 1.0,
    change_decimals: int = 2,
) -> list[Finding]:
    """Check every band and the total row of a dislocation exhibit.

    ``dollar_tolerance`` allows for averages printed from unrounded premiums;
    ``change_decimals`` is the precision the exhibit shows percent changes at
    (2 for whole percents). Empty bands are skipped.
    """
    out: list[Finding] = []

    def band(r: DislocationRow, label: str) -> None:
        if r.policies == 0:
            return
        change = r.proposed_premium / r.current_premium - 1
        if label != "Total" and not (r.low - 1e-9 < change <= r.high + 1e-9):
            out.append(Finding(label, "change within band", change, (r.low + r.high) / 2))
        for name, expected, shown in (
            ("average current premium", r.current_premium / r.policies, r.average_current),
            ("average proposed premium", r.proposed_premium / r.policies, r.average_proposed),
            ("average dollar change", (r.proposed_premium - r.current_premium) / r.policies,
             r.average_dollar_change),
        ):
            if shown is not None and abs(expected - shown) > dollar_tolerance:
                out.append(Finding(label, name, expected, shown))
        if r.shown_change is not None and round_half_up(change, change_decimals) != round_half_up(
            r.shown_change, change_decimals
        ):
            out.append(Finding(label, "percent change", change, r.shown_change))

    for r in rows:
        band(r, r.label)
    if total is not None:
        out += check_total("Total", [r.policies for r in rows], total.policies, 0)
        out += check_total("Total", [r.current_premium for r in rows], total.current_premium,
                           0.5 * len(rows))
        out += check_total("Total", [r.proposed_premium for r in rows], total.proposed_premium,
                           0.5 * len(rows))
        band(total, "Total")
    return out
