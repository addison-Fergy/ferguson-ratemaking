"""A rating plan as structured data, a rater, and the rater tie-out check (W&M ch. 2, 14).

A rating plan is an ordered list of steps (the rating algorithm) that read
factor tables (the rate pages). Storing it as data, not as a PDF, is what lets
Ferguson re-rate an in-force book, solve a base rate, measure off-balance,
cap changes and print redlined rate pages from one source.

Steps and what they do to the running premium:

* ``Base``           premium = value (base rate, possibly looked up by key)
* ``ClassRated``     premium = sum over classes of rate x exposure / per (workers comp)
* ``Multiply``       premium *= value (a relativity)
* ``OneMinus``       premium *= 1 - sum of values (discounts that add, W&M ch. 14 "1 - D1 - D2")
* ``ScheduleMod``    premium *= 1 + sum of mods, capped at +/- max (schedule rating)
* ``Add``            premium += value (endorsement charge, expense fee, expense constant)
* ``Minimum``        premium = max(premium, value)

Exhibits and manuals round after each step (usually to the penny) and the
final premium to the dollar. ``step_decimals`` and ``final_decimals`` encode
that; ``None`` means full precision.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Sequence, Union

from ..rounding import maybe_round

Policy = Mapping[str, Any]


# ---- Sources: where a step gets its number ---------------------------------

@dataclass(frozen=True)
class Constant:
    name: str
    value: float

    def __call__(self, policy: Policy) -> float:
        return self.value


@dataclass(frozen=True)
class Attribute:
    """A number carried on the policy itself (exposures, a selected schedule credit)."""

    name: str
    key: str
    default: float | None = None

    def __call__(self, policy: Policy) -> float:
        if self.key not in policy and self.default is not None:
            return self.default
        return float(policy[self.key])


@dataclass(frozen=True)
class Lookup:
    """A factor table keyed on one or more policy attributes.

    ``keys=("protection_class", "construction")`` reads a two-way table whose
    keys are tuples. A one-way table uses plain keys.
    """

    name: str
    keys: tuple[str, ...]
    table: Mapping[Any, float]
    default: float | None = None

    def key_of(self, policy: Policy) -> Any:
        vals = tuple(policy[k] for k in self.keys)
        return vals[0] if len(vals) == 1 else vals

    def __call__(self, policy: Policy) -> float:
        k = self.key_of(policy)
        if k in self.table:
            return float(self.table[k])
        if self.default is not None:
            return self.default
        raise KeyError(f"{self.name}: no entry for {k!r}")

    def scaled(self, factor: float) -> "Lookup":
        return replace(self, table={k: v * factor for k, v in self.table.items()})


@dataclass(frozen=True)
class Interpolated:
    """A table on a numeric key with straight-line interpolation (W&M Table 2.4).

    ``beyond``: (increment, addition) extends the table past its last point, as in
    "Additional $15K: +0.03". ``decimals`` rounds the interpolated factor, as
    manuals usually do (2 or 3 places).
    """

    name: str
    key: str
    points: tuple[tuple[float, float], ...]
    beyond: tuple[float, float] | None = None
    decimals: int | None = None

    def __call__(self, policy: Policy) -> float:
        x = float(policy[self.key])
        xs = [p[0] for p in self.points]
        if x < xs[0]:
            raise ValueError(f"{self.name}: {x} below table minimum {xs[0]}")
        if x > xs[-1]:
            if self.beyond is None:
                raise ValueError(f"{self.name}: {x} above table maximum {xs[-1]}")
            inc, add = self.beyond
            y = self.points[-1][1] + (x - xs[-1]) / inc * add
        else:
            i = bisect.bisect_left(xs, x)
            if xs[i] == x:
                y = self.points[i][1]
            else:
                (x0, y0), (x1, y1) = self.points[i - 1], self.points[i]
                y = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return maybe_round(y, self.decimals)


Source = Union[Constant, Attribute, Lookup, Interpolated, Callable[[Policy], float]]


def _name(src: Source) -> str:
    return getattr(src, "name", getattr(src, "__name__", "value"))


# ---- Steps ------------------------------------------------------------------

@dataclass(frozen=True)
class Base:
    source: Source
    name: str = "base rate"


@dataclass(frozen=True)
class ClassRated:
    """Sum over the policy's classes of rate x exposure / per (W&M Table 2.27).

    The policy carries ``exposures_key`` -> {class: exposure} (e.g. payroll).
    """

    rates: Mapping[Any, float]
    exposures_key: str = "payroll"
    per: float = 100.0
    name: str = "manual premium"


@dataclass(frozen=True)
class Multiply:
    source: Source
    name: str | None = None


@dataclass(frozen=True)
class OneMinus:
    """premium x (1 - sum of discounts). Each source returns a discount (0.10 = 10%)."""

    sources: tuple[Source, ...]
    name: str = "discounts"
    max_total: float | None = None  # cap on the cumulative discount, if the manual has one


@dataclass(frozen=True)
class ScheduleMod:
    """premium x (1 + capped sum of schedule credits(-) and debits(+)) (W&M Tables 2.24, 15.6).

    The policy carries ``key`` -> list of individual modifications.
    """

    key: str
    max_abs: float
    name: str = "schedule rating"


@dataclass(frozen=True)
class Add:
    source: Source
    name: str | None = None


@dataclass(frozen=True)
class Minimum:
    source: Source
    name: str = "minimum premium"


Step = Union[Base, ClassRated, Multiply, OneMinus, ScheduleMod, Add, Minimum]


@dataclass(frozen=True)
class RatingLine:
    step: str
    value: float  # factor, amount, or (for the base) the starting premium
    premium: float  # running premium after the step (after step rounding)


@dataclass(frozen=True)
class Rated:
    premium: float
    variable_premium: float  # premium before additive steps and minimums (unrounded to the dollar)
    lines: tuple[RatingLine, ...]


@dataclass(frozen=True)
class RatingPlan:
    """An ordered rating algorithm plus its rounding rule."""

    name: str
    steps: tuple[Step, ...]
    step_decimals: int | None = 2
    final_decimals: int | None = 0
    version: str = ""

    def rate(self, policy: Policy) -> Rated:
        prem = 0.0
        variable = None
        lines: list[RatingLine] = []
        for st in self.steps:
            if isinstance(st, Base):
                v = st.source(policy)
                prem = v
                label = st.name
            elif isinstance(st, ClassRated):
                ex = policy[st.exposures_key]
                v = sum(maybe_round(st.rates[c] * x / st.per, self.step_decimals) for c, x in ex.items())
                prem = v
                label = st.name
            elif isinstance(st, Multiply):
                v = st.source(policy)
                prem *= v
                label = st.name or _name(st.source)
            elif isinstance(st, OneMinus):
                d = sum(s(policy) for s in st.sources)
                if st.max_total is not None:
                    d = min(d, st.max_total)
                v = 1.0 - d
                prem *= v
                label = st.name
            elif isinstance(st, ScheduleMod):
                total = sum(policy.get(st.key, ()))
                v = 1.0 + max(-st.max_abs, min(st.max_abs, total))
                prem *= v
                label = st.name
            elif isinstance(st, Add):
                if variable is None:
                    variable = prem
                v = st.source(policy)
                prem += v
                label = st.name or _name(st.source)
            elif isinstance(st, Minimum):
                if variable is None:
                    variable = prem
                v = st.source(policy)
                prem = max(prem, v)
                label = st.name
            else:  # pragma: no cover
                raise TypeError(st)
            prem = maybe_round(prem, self.step_decimals)
            lines.append(RatingLine(label, v, prem))
        final = maybe_round(prem, self.final_decimals)
        return Rated(final, prem if variable is None else variable, tuple(lines))

    def premium(self, policy: Policy) -> float:
        return self.rate(policy).premium

    # ---- edits that a filing makes ----
    def replace_source(self, name: str, new: Source) -> "RatingPlan":
        """Swap the source of the step(s) that read the table called ``name``."""
        steps = []
        hit = False
        for st in self.steps:
            if isinstance(st, (Base, Multiply, Add, Minimum)) and _name(st.source) == name:
                st = replace(st, source=new)
                hit = True
            elif isinstance(st, OneMinus) and any(_name(s) == name for s in st.sources):
                st = replace(st, sources=tuple(new if _name(s) == name else s for s in st.sources))
                hit = True
            steps.append(st)
        if not hit:
            raise KeyError(name)
        return replace(self, steps=tuple(steps))

    def scale_base(self, factor: float, decimals: int | None = None) -> "RatingPlan":
        """Multiply every base rate (all keys) by ``factor``, rounding rates if the manual does."""
        steps = []
        for st in self.steps:
            if isinstance(st, Base):
                src = st.source
                if isinstance(src, Lookup):
                    src = replace(src, table={k: maybe_round(v * factor, decimals) for k, v in src.table.items()})
                elif isinstance(src, Constant):
                    src = replace(src, value=maybe_round(src.value * factor, decimals))
                else:
                    raise TypeError("scale_base needs a Constant or Lookup base rate")
                st = replace(st, source=src)
            elif isinstance(st, ClassRated):
                st = replace(st, rates={k: maybe_round(v * factor, decimals) for k, v in st.rates.items()})
            steps.append(st)
        return replace(self, steps=tuple(steps))


def rate_book(plan: RatingPlan | Mapping[str, RatingPlan], policies: Sequence[Policy]) -> list[float]:
    """Premium for every policy. A mapping of plans (one per coverage) sums across coverages."""
    if isinstance(plan, RatingPlan):
        return [plan.premium(p) for p in policies]
    return [sum(pl.premium(p) for pl in plan.values()) for p in policies]


# ---- Tie-out ------------------------------------------------------------------

@dataclass(frozen=True)
class TieOut:
    policies: int
    share_within: float  # share of policies within the per-policy tolerance
    total_rated: float
    total_actual: float
    total_difference: float  # rated / actual - 1
    passed: bool
    worst: tuple[tuple[int, float], ...]  # (policy index, rated - actual), largest first


def tie_out(
    rated: Sequence[float],
    actual: Sequence[float],
    per_policy_tolerance: float = 1.0,
    required_share: float = 0.99,
    total_tolerance: float = 0.001,
    show_worst: int = 10,
) -> TieOut:
    """Does the rater reproduce the carrier's premiums? (Ferguson factor spec.)

    Passes when at least ``required_share`` of policies are within
    ``per_policy_tolerance`` dollars and the total is within ``total_tolerance``
    (0.001 = 0.1%). Run it on the in-force listing before trusting any re-rate,
    off-balance or dislocation number built on the rater.
    """
    if len(rated) != len(actual):
        raise ValueError("rated and actual differ in length")
    diffs = [r - a for r, a in zip(rated, actual)]
    n = len(diffs)
    within = sum(1 for d in diffs if abs(d) <= per_policy_tolerance + 1e-9)
    tr, ta = sum(rated), sum(actual)
    tdiff = tr / ta - 1.0
    share = within / n
    worst = sorted(enumerate(diffs), key=lambda t: -abs(t[1]))[:show_worst]
    return TieOut(n, share, tr, ta, tdiff, share >= required_share and abs(tdiff) <= total_tolerance, tuple(worst))
