"""Rounding as exhibits do it.

Python's built-in round() rounds half to even and works on binary floats, so
round(1.295, 2) gives 1.29. Actuarial exhibits (and Excel) round half up on
the decimal value shown, giving 1.30. Every ``decimals=`` convention in this
package goes through :func:`round_half_up`.
"""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal


def round_half_up(x: float, decimals: int) -> float:
    q = Decimal(1).scaleb(-decimals)
    # Like Excel, first clean binary noise past 12 decimal places, so
    # 0.75 * 0.95 + 0.25 * 1.045 (stored as 0.97374999...) rounds as 0.97375.
    # repr() then gives the shortest decimal that round-trips the float.
    return float(Decimal(repr(round(x, 12))).quantize(q, rounding=ROUND_HALF_UP))


def maybe_round(x: float, decimals: int | None) -> float:
    return x if decimals is None else round_half_up(x, decimals)
