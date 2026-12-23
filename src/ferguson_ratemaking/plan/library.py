"""Which version of a plan applies to a policy, by effective date."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .model import Plan


@dataclass(frozen=True)
class PlanLibrary:
    """Every filed version of one program (one state, line and company)."""

    versions: tuple[Plan, ...]

    def __post_init__(self) -> None:
        for renewal in (False, True):
            dates = [_effective(p, renewal) for p in self.versions]
            if len(set(dates)) != len(dates):
                raise ValueError(f"two versions share a {'renewal' if renewal else 'new business'} effective date")

    def in_effect(self, policy_effective: date, renewal: bool = False) -> Plan:
        """The latest version effective on or before the policy's own effective date.

        New and renewal business often start on different dates, so the same
        day can rate a new policy on one version and a renewal on another.
        """
        started = [p for p in self.versions if _effective(p, renewal) <= policy_effective]
        if not started:
            raise LookupError(f"no plan version in effect on {policy_effective}")
        return max(started, key=lambda p: _effective(p, renewal))


def _effective(p: Plan, renewal: bool) -> date:
    d = p.effective_renewal if renewal and p.effective_renewal is not None else p.effective_new
    if d is None:
        raise ValueError(f"plan version '{p.version}' has no effective date")
    return d
