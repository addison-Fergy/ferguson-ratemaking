"""The rating plan format, version 2: a whole rating algorithm as data.

A plan holds:

* ``entities``: the records inside a policy, such as vehicles and drivers, or
  locations with buildings below them. A policy is a plain nested record:
  ``{"territory": 3, "vehicles": [{"symbol": 12}, ...], "drivers": [...]}``.
* ``coverages``: what is priced. A calculation can run once per coverage.
* ``tables``: every base rate, factor and rule table (the rate pages).
* ``calculations``: the order of calculation. Each one runs on every record of
  its level, top to bottom, and later ones can read its result. An
  :class:`Assignment` in the same list links records (which driver is rated on
  which vehicle).

Everything is frozen and comparable. ``serialize`` saves and loads it, and
``rater.rate`` prices a policy.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Iterator, Mapping, Union

from .expressions import Agg, Attr, Const, Expr, IsLinked, Look, Ref, children
from .tables import Table

OPS = ("set", "multiply", "add", "subtract", "divide", "at_least", "at_most")
ROUNDING_MODES = ("half_up", "up", "down", "half_even")
METHODS = ("highest_each", "highest_once", "given")


@dataclass(frozen=True)
class Rounding:
    """Round to ``decimals`` places, or to a multiple of ``increment`` (5 = nearest $5)."""

    decimals: int = 0
    mode: str = "half_up"  # half away from zero, as Excel and manuals do
    increment: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in ROUNDING_MODES:
            raise ValueError(f"unknown rounding mode {self.mode!r}")


PENNY, DOLLAR = Rounding(2), Rounding(0)


@dataclass(frozen=True)
class Entity:
    """A kind of record inside a policy. ``field`` holds the list on the parent record.

    The list may hold records, plain values (read as ``_value``) or be a mapping
    such as payroll by class (read as ``_key`` and ``_value``).
    """

    name: str
    field: str
    parent: str = "policy"


@dataclass(frozen=True)
class Step:
    """One line of a rating worksheet: change the running value."""

    label: str
    op: str
    value: Expr
    when: Expr | None = None  # skip the step unless true
    coverages: tuple[str, ...] | None = None  # skip the step for other coverages ("n/a" on the worksheet)
    round: Rounding | None = None  # applied to the running value after the step
    value_round: Rounding | None = None  # applied to the step's own value first
    save_as: str | None = None  # keep the running value as a named subtotal

    def __post_init__(self) -> None:
        if self.op not in OPS:
            raise ValueError(f"unknown step {self.op!r}")


@dataclass(frozen=True)
class Calculation:
    """A named worksheet, run once per record of ``level`` (and per coverage)."""

    name: str
    steps: tuple[Step, ...]
    level: str = "policy"
    by_coverage: bool = False
    when: Expr | None = None  # e.g. the vehicle carries the coverage, or it is a motorcycle
    otherwise: Any = 0.0  # the result where ``when`` is false


@dataclass(frozen=True)
class Assignment:
    """Link one ``choose`` record to each ``level`` record (rated driver per vehicle).

    ``score`` and ``eligible`` see the candidate first, then the record it would
    be assigned to, then the policy.

    * ``highest_each``: every record takes its highest-scoring eligible candidate.
    * ``highest_once``: pairs are taken from the highest score down and each
      candidate is used once. A record left over follows ``leftover``: ``none``
      leaves the link empty, ``reuse`` takes its best candidate again.
    * ``given``: ``score`` is a yes/no that picks the candidate (the carrier
      already assigned it). Exactly one candidate must match.

    Ties go to the earlier record in the list.
    """

    link: str
    level: str
    choose: str
    score: Expr
    method: str = "highest_each"
    eligible: Expr | None = None
    leftover: str = "none"

    def __post_init__(self) -> None:
        if self.method not in METHODS or self.leftover not in ("none", "reuse"):
            raise ValueError(f"unknown assignment rule {self.method!r} / {self.leftover!r}")


Item = Union[Calculation, Assignment]


@dataclass(frozen=True)
class Plan:
    name: str
    tables: tuple[Table, ...]
    calculations: tuple[Item, ...]
    premium: str  # the policy-level calculation that is the policy's premium
    coverage_premium: str | None = None  # the by-coverage calculation filings report on
    entities: tuple[Entity, ...] = ()
    coverages: tuple[str, ...] = ()
    base_tables: tuple[str, ...] = ()  # tables holding base rates, which a base rate solve scales
    carry_forward: tuple[tuple[str, Expr], ...] = ()  # kept for the next renewal, e.g. capped premium
    version: str = ""
    state: str = ""
    line: str = ""
    effective_new: date | None = None
    effective_renewal: date | None = None  # None: same as new business
    notes: str = ""

    # ---- access ----
    def table(self, name: str) -> Table:
        for t in self.tables:
            if t.name == name:
                return t
        raise KeyError(f"plan has no table '{name}'")

    def entity(self, name: str) -> Entity:
        for e in self.entities:
            if e.name == name:
                return e
        raise KeyError(f"plan has no entity '{name}'")

    def chain(self, level: str) -> tuple[str, ...]:
        """A level and those above it: ("vehicle", "policy")."""
        out = [level]
        while out[-1] != "policy":
            out.append(self.entity(out[-1]).parent)
            if len(out) > len(self.entities) + 1:
                raise ValueError(f"entity '{level}' is inside itself")
        return tuple(out)

    # ---- edits that a filing makes ----
    def with_table(self, table: Table) -> "Plan":
        """Replace the table of the same name."""
        self.table(table.name)
        return replace(self, tables=tuple(table if t.name == table.name else t for t in self.tables))

    def scale_base(self, factor: float | Mapping[str, float], decimals: int | None | str = "published") -> "Plan":
        """Multiply the base rates by one factor, or by a factor per coverage.

        Rounds as each base table is published, to ``decimals``, or not at all (None).
        """
        if not self.base_tables:
            raise ValueError("the plan does not say which tables are base rates (base_tables)")
        out = self
        for name in self.base_tables:
            out = out.with_table(self.table(name).scaled(factor, decimals))
        return out

    # ---- checks ----
    def problems(self) -> list[str]:
        """Everything that would stop the plan from rating, found without a policy."""
        out: list[str] = []
        names = [t.name for t in self.tables]
        out += [f"two tables are called '{n}'" for n in sorted({n for n in names if names.count(n) > 1})]
        for t in self.tables:
            out += t.problems()
        levels = {"policy"} | {e.name for e in self.entities}
        for e in self.entities:
            if e.parent not in levels:
                out.append(f"entity '{e.name}' is inside unknown '{e.parent}'")
        if out:
            return out
        done: dict[str, tuple[str, bool]] = {}  # calculation -> (level, by_coverage)
        links: set[str] = set()
        for item in self.calculations:
            if isinstance(item, Assignment):
                bad = [x for x in (item.level, item.choose) if x not in levels]
                out += [f"assignment '{item.link}' uses unknown entity '{b}'" for b in bad]
                if not bad:
                    scope = self.chain(item.choose) + self.chain(item.level)
                    for e in (item.score, item.eligible):
                        out += self._expr_problems(e, f"assignment '{item.link}'", scope, done, links, set())
                links.add(item.link)
                continue
            where = f"calculation '{item.name}'"
            if item.name in done:
                out.append(f"{where} is defined twice")
            if item.level not in levels:
                out.append(f"{where} runs on unknown entity '{item.level}'")
                continue
            if item.by_coverage and not self.coverages:
                out.append(f"{where} runs by coverage but the plan lists no coverages")
            scope = self.chain(item.level)
            out += self._expr_problems(item.when, where, scope, done, links, set())
            if not item.steps or item.steps[0].op != "set":
                out.append(f"{where} must start with a 'set' step")
            local: set[str] = set()
            for st in item.steps:
                here = f"{where}, step '{st.label}'"
                for e in (st.when, st.value):
                    out += self._expr_problems(e, here, scope, done, links, local)
                for c in st.coverages or ():
                    if c not in self.coverages:
                        out.append(f"{here}: unknown coverage '{c}'")
                if st.save_as:
                    local.add(st.save_as)
            done[item.name] = (item.level, item.by_coverage)
        if done.get(self.premium) != ("policy", False):
            out.append(f"premium '{self.premium}' must be a policy-level calculation, not by coverage")
        if self.coverage_premium is not None and not done.get(self.coverage_premium, ("", False))[1]:
            out.append(f"coverage_premium '{self.coverage_premium}' must be a by-coverage calculation")
        out += [f"base table '{b}' does not exist" for b in self.base_tables if b not in names]
        for k, e in self.carry_forward:
            out += self._expr_problems(e, f"carry_forward '{k}'", ("policy",), done, links, set())
        return out

    def _expr_problems(self, e: Expr | None, where: str, scope: tuple[str, ...], done: Mapping, links: set,
                       local: set) -> list[str]:
        if e is None:
            return []
        out: list[str] = []
        if isinstance(e, Look):
            t = next((t for t in self.tables if t.name == e.table), None)
            if t is None:
                return [f"{where}: no table called '{e.table}'"]
            if e.keys is not None and len(e.keys) != len(t.keys):
                out.append(f"{where}: table '{e.table}' has {len(t.keys)} keys, {len(e.keys)} given")
            for k in e.keys if e.keys is not None else [k.expr for k in t.keys]:
                out += self._expr_problems(k, where, scope, done, links, local)
            return out
        if isinstance(e, Ref):
            name = e.name.split(".", 1)
            if e.name not in local and len(name) == 1:
                if e.name not in done:
                    out.append(f"{where}: '{e.name}' is not calculated before it is used")
                elif done[e.name][0] not in scope:
                    out.append(f"{where}: '{e.name}' is on {done[e.name][0]} records, not visible from here")
            elif len(name) == 2 and name[0] not in links:
                out.append(f"{where}: no link called '{name[0]}'")
        if isinstance(e, IsLinked) and e.link not in links:
            out.append(f"{where}: no link called '{e.link}'")
        if isinstance(e, Agg):
            if e.over == "coverage":
                if not self.coverages:
                    out.append(f"{where}: totals coverages but the plan lists none")
            elif e.over not in {x.name for x in self.entities}:
                return [f"{where}: no entity called '{e.over}'"]
            else:
                if not set(self.chain(e.over)[1:]) & set(scope):
                    out.append(f"{where}: '{e.over}' records are not below {scope[0]}")
                scope = self.chain(e.over) + scope
        for c in children(e):
            out += self._expr_problems(c, where, scope, done, links, local)
        return out

    def attributes(self) -> tuple[str, ...]:
        """Every policy field the plan reads: the data an in-force listing must supply."""
        found: dict[str, None] = {}
        for e in self._expressions():
            for a in _walk(e, self):
                if isinstance(a, Attr) and a.name not in ("coverage", "_key", "_value"):
                    found.setdefault(a.name)
        return tuple(found)

    def _expressions(self) -> Iterator[Expr]:
        for item in self.calculations:
            if isinstance(item, Assignment):
                yield item.score
                if item.eligible is not None:
                    yield item.eligible
            else:
                if item.when is not None:
                    yield item.when
                for st in item.steps:
                    yield st.value
                    if st.when is not None:
                        yield st.when
        for _, e in self.carry_forward:
            yield e


def _walk(e: Expr, plan: Plan) -> Iterator[Expr]:
    yield e
    inner = children(e)
    if isinstance(e, Look) and e.keys is None:
        inner = tuple(k.expr for k in plan.table(e.table).keys)
    for c in inner:
        yield from _walk(c, plan)


# ---- shorthand for the common worksheet lines ----

def start(table_or_value: str | float | Expr, label: str = "base rate", **kw: Any) -> Step:
    return Step(label, "set", _source(table_or_value), **kw)


def times(table_or_value: str | float | Expr, label: str | None = None, **kw: Any) -> Step:
    return Step(label or _label(table_or_value), "multiply", _source(table_or_value), **kw)


def plus(table_or_value: str | float | Expr, label: str | None = None, **kw: Any) -> Step:
    return Step(label or _label(table_or_value), "add", _source(table_or_value), **kw)


def at_least(table_or_value: str | float | Expr, label: str = "minimum premium", **kw: Any) -> Step:
    return Step(label, "at_least", _source(table_or_value), **kw)


def _source(x: str | float | Expr) -> Expr:
    if isinstance(x, str):
        return Look(x)
    return Const(x) if isinstance(x, (int, float)) else x


def _label(x: Any) -> str:
    if isinstance(x, str):
        return x
    return getattr(x, "table", getattr(x, "name", "value"))
