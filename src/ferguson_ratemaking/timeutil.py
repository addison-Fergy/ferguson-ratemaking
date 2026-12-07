"""Date helpers. Calculations work in decimal years."""
from __future__ import annotations

import calendar
from datetime import date


def year_fraction(d: date) -> float:
    """Convert a date to a decimal year: date(2024, 7, 1) -> about 2024.497.

    Uses actual days in the year, so July 1 is not exactly .5. When a filing
    states trend periods in months, pass decimal years directly instead.
    """
    days_in_year = 366 if calendar.isleap(d.year) else 365
    return d.year + (d.timetuple().tm_yday - 1) / days_in_year


def months(n: float) -> float:
    """Express n months in years."""
    return n / 12.0
