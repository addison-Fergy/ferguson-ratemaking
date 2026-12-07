"""Written, earned and unearned premium or exposure (W&M ch. 4 and 5).

Premium and exposure are earned evenly (pro rata) over the policy term.
All times are decimal years.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Policy:
    effective: float  # decimal year
    term: float  # in years, e.g. 0.5 for six-month policies
    premium: float = 0.0
    exposure: float = 1.0  # exposure units for the full term (e.g. 1 car-year)

    @property
    def expiration(self) -> float:
        return self.effective + self.term


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def earned_fraction(policy: Policy, period_start: float, period_end: float) -> float:
    """Share of the policy's term that falls inside [period_start, period_end)."""
    if policy.term <= 0:
        raise ValueError("policy term must be positive")
    return _overlap(policy.effective, policy.expiration, period_start, period_end) / policy.term


def written(policies: Iterable[Policy], period_start: float, period_end: float, *, what: str = "premium") -> float:
    """Written premium or exposure: full amount of policies effective in the period."""
    return sum(getattr(p, what) for p in policies if period_start <= p.effective < period_end)


def earned(policies: Iterable[Policy], period_start: float, period_end: float, *, what: str = "premium") -> float:
    """Earned premium or exposure: pro-rata share of each policy inside the period."""
    return sum(getattr(p, what) * earned_fraction(p, period_start, period_end) for p in policies)


def unearned(policies: Iterable[Policy], as_of: float, *, what: str = "premium") -> float:
    """Unearned premium or exposure at a date, for policies written before that date."""
    return sum(
        getattr(p, what) * (1.0 - earned_fraction(p, p.effective, as_of))
        for p in policies
        if p.effective < as_of
    )


def in_force(policies: Iterable[Policy], as_of: float, *, what: str = "exposure") -> float:
    """In-force exposure (or premium) at a single point in time."""
    return sum(getattr(p, what) for p in policies if p.effective <= as_of < p.expiration)
