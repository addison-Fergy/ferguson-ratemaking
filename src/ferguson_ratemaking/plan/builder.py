"""Build a rating plan from scratch, one piece at a time.

A ``Draft`` is a plan being written: coverages with base rates, rating
variables, factor tables, and charges or minimums, in the order they apply. It
may be incomplete, and can be saved that way. ``problems`` lists everything
still missing, in words; ``build`` gives the finished ``Plan`` once nothing is.

    d = (Draft("Homeowners", state="CA", line="homeowners")
         .with_coverage("all perils", 900)
         .with_variable("territory", ["1", "2"])
         .with_factor("territory", {"1": 1.0, "2": 1.25}))
    plan = d.build()

A draft never changes: each call returns a new one. Mistakes that make no sense
(a factor for a variable nobody declared) are refused at once; gaps are listed.
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Sequence, Union

from . import serialize
from .expressions import Agg, Attr, Const, Expr, Look, Ref
from .model import Assignment, Calculation, Entity, Plan, Rounding, Step
from .tables import ANY, Band, Key, Table, TableError

FORMAT = "ferguson.plan-draft/1"
KINDS = ("category", "whole number", "number")
BASE = "base rate"
BY_COVERAGE, PREMIUM = "coverage premium", "premium"


class DraftError(ValueError):
    """The piece added does not fit the draft."""


@dataclass(frozen=True)
class Variable:
    """Something risks are rated on.

    ``category`` has a list of values. ``whole number`` (age, years) and
    ``number`` (amount of insurance) have a range, and their factors are given
    by band or as a curve. ``on`` says which record holds it.
    """

    name: str
    kind: str = "category"
    values: tuple[Any, ...] = ()
    low: float | None = None
    high: float | None = None
    on: str = "policy"
    field: str = ""  # the column in the carrier's data, when it has another name

    @property
    def source(self) -> str:
        return self.field or self.name


@dataclass(frozen=True)
class Coverage:
    name: str
    base_rate: float | None = None


@dataclass(frozen=True)
class FactorTable:
    name: str
    variables: tuple[str, ...]
    rows: tuple[tuple[tuple[Any, ...], float | None], ...]  # None: still to be filled in
    by_coverage: bool = False  # the first cell of each row is then the coverage
    coverages: tuple[str, ...] | None = None  # None: every coverage
    curve: bool = False  # read between the rows
    decimals: int | None = None


@dataclass(frozen=True)
class Charge:
    """A flat amount, a percentage or a minimum, where ``when`` holds."""

    name: str
    op: str  # add | multiply | at_least | at_most
    value: float
    when: Expr | None = None
    coverages: tuple[str, ...] | None = None
    per: str = "coverage"  # coverage: on each coverage's premium; policy: once, on the total


@dataclass(frozen=True)
class RatedPerson:
    """Which driver is rated on each vehicle: the one with the highest ``by`` factor."""

    entity: Entity
    link: str
    by: str
    once: bool = False  # each driver is used on one vehicle first


@dataclass(frozen=True)
class Problem:
    where: str
    message: str
    blocking: bool = True  # False: worth a look, but the plan can rate

    def __str__(self) -> str:
        return f"{self.where}: {self.message}"


Item = Union[FactorTable, Charge]


@dataclass(frozen=True)
class Draft:
    name: str
    state: str = ""
    line: str = ""
    unit: Entity | None = None  # what is rated, when a policy holds several (vehicles, locations)
    person: RatedPerson | None = None
    carried: str | None = None  # the yes/no field that says a coverage is carried, such as "has_{coverage}"
    coverages: tuple[Coverage, ...] = ()
    variables: tuple[Variable, ...] = ()
    items: tuple[Item, ...] = ()  # in order of calculation
    round_each: int | None = None  # decimals after every step; None rounds only the coverage premium
    round_premium: int = 2
    base_decimals: int = 2
    notes: str = ""

    # ---- lookups ----
    def _names(self) -> list[str]:
        return [x.name for x in (*self.coverages, *self.variables)]

    def variable(self, name: str) -> Variable:
        return _find(self.variables, name, "variable")

    def item(self, name: str) -> Item:
        return _find(self.items, name, "factor table or charge")

    def _coverages(self, given: Iterable[str] | None) -> tuple[str, ...] | None:
        if given is None:
            return None
        given = (given,) if isinstance(given, str) else tuple(given)
        for c in given:
            _find(self.coverages, c, "coverage")
        return given

    # ---- what is insured ----
    def with_unit(self, name: str, field: str) -> "Draft":
        """A policy covers several of these: ``with_unit("vehicle", "vehicles")``."""
        return replace(self, unit=Entity(name, field))

    def with_rated_person(self, name: str, field: str, *, link: str, by: str, once: bool = False) -> "Draft":
        """``with_rated_person("driver", "drivers", link="rated_driver", by="years licensed")``."""
        if self.unit is None:
            raise DraftError("say what is rated first (with_unit); a driver is assigned to a vehicle")
        return replace(self, person=RatedPerson(Entity(name, field), link, by, once))

    def with_coverage(self, name: str, base_rate: float | None = None) -> "Draft":
        """Add a coverage, or change its base rate."""
        if base_rate is not None and not base_rate > 0:
            raise DraftError(f"the base rate for {name} must be more than 0")
        return replace(self, coverages=_put(self.coverages, Coverage(name, base_rate)))

    def with_variable(self, name: str, values: Sequence[Any] | None = None, *, low: float | None = None, high: float | None = None,
                      whole: bool = False, on: str | None = None, field: str = "") -> "Draft":
        """Add a variable, or change its values. Give ``values`` for a category, ``low`` and ``high`` for a number."""
        number = low is not None or high is not None
        if number and values is not None:
            raise DraftError(f"{name} has either values or a range, not both")
        if number and (low is None or high is None or not low < high):
            raise DraftError(f"{name} needs both a lowest and a highest value")
        if on is None:
            on = next((v.on for v in self.variables if v.name == name), self.unit.name if self.unit else "policy")
        if on not in self._records():
            raise DraftError(f"{name} is on '{on}', but the policy has {', '.join(self._records())}")
        vs = tuple(values or ())
        if len(set(vs)) != len(vs):
            raise DraftError(f"{name} lists a value twice")
        kind = "category" if not number else "whole number" if whole else "number"
        return replace(self, variables=_put(self.variables, Variable(name, kind, vs, low, high, on, field)))

    def _records(self) -> list[str]:
        return ["policy", *([self.unit.name] if self.unit else []), *([self.person.entity.name] if self.person else [])]

    # ---- factors ----
    def with_factor(self, variables: str | Sequence[str], values: Mapping[Any, Any] | Sequence[Any] | None = None, *, name: str | None = None,
                    by_coverage: bool = False, coverages: Iterable[str] | None = None, curve: bool = False, decimals: int | None = None) -> "Draft":
        """Add or replace a factor table.

        ``values`` maps each value (or band such as "16-20", "65+", "up to 5")
        to its factor, or with ``by_coverage`` maps coverage to such a mapping.
        For two variables the keys are pairs. A list of rows without factors, or
        nothing for a category, makes a table to be filled in later.
        """
        names = (variables,) if isinstance(variables, str) else tuple(variables)
        vs = [self.variable(v) for v in names]
        name = name or " x ".join(names)
        if name == BASE or any(c.name == name for c in self.coverages):
            raise DraftError(f"a factor table cannot be called '{name}'")
        if curve and sum(v.kind != "category" for v in vs) != 1:
            raise DraftError(f"{name}: a curve needs exactly one number to run along")
        if values is None:
            if any(v.kind != "category" for v in vs):
                raise DraftError(f"{name}: list the bands (or the points of the curve)")
            values = list(itertools.product(*(v.values for v in vs)))
        cov = self._coverages(coverages)
        if by_coverage and isinstance(values, Mapping):
            cov = self._coverages(values)
            pairs = [((c, *self._cells(name, vs, k, curve)), _factor(name, k, f)) for c, part in values.items() for k, f in part.items()]
        else:
            flat = list(values.items()) if isinstance(values, Mapping) else [(k, None) for k in values]
            pairs = [(self._cells(name, vs, k, curve), _factor(name, k, f)) for k, f in flat]
            if by_coverage:
                pairs = [((c, *cells), f) for c in cov or [c.name for c in self.coverages] for cells, f in pairs]
        table = FactorTable(name, names, tuple(pairs), by_coverage, cov, curve, decimals)
        return replace(self, items=_put(self.items, table))

    def with_table(self, table: Table, coverages: Iterable[str] | None = None) -> "Draft":
        """A finished table, such as one made from a GLM. Its keys must be variables of the draft."""
        by = table.keys[0].name == "coverage"
        keys = table.keys[1:] if by else table.keys
        d = self
        for k in keys:
            v = d.variable(k.name)
            if (v.kind == "category") != (k.kind == "exact"):
                raise DraftError(f"table '{table.name}' reads {k.name} by {'band' if k.kind != 'exact' else 'value'}, but it is a {v.kind}")
        rows = tuple((tuple(c), _factor(table.name, c, v)) for c, v in table.rows)
        cov = d._coverages(dict.fromkeys(c[0] for c, _ in rows)) if by else d._coverages(coverages)
        return replace(d, items=_put(d.items, FactorTable(table.name, tuple(k.name for k in keys), rows, by, cov, any(k.kind == "interpolate" for k in keys), table.decimals)))

    def set_factor(self, table: str, row: Any, value: float, coverage: str | None = None) -> "Draft":
        """One factor. A row the table does not have is added."""
        t = self.item(table)
        if not isinstance(t, FactorTable):
            raise DraftError(f"'{table}' is a charge, not a factor table")
        cells = self._cells(table, [self.variable(v) for v in t.variables], row, t.curve)
        if t.by_coverage != (coverage is not None):
            raise DraftError(f"'{table}' {'has a factor for each coverage; say which' if t.by_coverage else 'has the same factors for every coverage'}")
        if coverage is not None:
            self._coverages([coverage])
            cells = (coverage, *cells)
        value = _factor(table, row, value)
        rows = tuple((c, value if c == cells else f) for c, f in t.rows)
        if cells not in dict(t.rows):
            rows += ((cells, value),)
        cov = t.coverages if coverage is None or t.coverages is None or coverage in t.coverages else (*t.coverages, coverage)
        return replace(self, items=_put(self.items, replace(t, rows=rows, coverages=cov)))

    def _cells(self, table: str, vs: Sequence[Variable], key: Any, curve: bool) -> tuple[Any, ...]:
        key = key if isinstance(key, tuple) else (key,)
        if len(key) != len(vs):
            raise DraftError(f"{table}: {key} has {len(key)} values, but the table is by {' and '.join(v.name for v in vs)}")
        out = []
        for v, k in zip(vs, key):
            if k == ANY:
                out.append(k)
            elif v.kind == "category":
                if v.values and k not in v.values:
                    raise DraftError(f"{table}: {v.name} has no value {k!r}; it has {_some(v.values)}")
                out.append(k)
            elif curve:
                if isinstance(k, bool) or not isinstance(k, (int, float)):
                    raise DraftError(f"{table}: a curve's points are numbers, not {k!r}")
                out.append(k)
            else:
                out.append(k if isinstance(k, Band) else band(k, whole=v.kind == "whole number"))
        return tuple(out)

    # ---- charges and minimums ----
    def with_charge(self, name: str, *, amount: float | None = None, percent: float | None = None, when: Expr | None = None,
                    coverages: Iterable[str] | None = None, per: str = "coverage") -> "Draft":
        """A flat ``amount`` or a ``percent`` (0.05 adds 5%, -0.1 takes off 10%), for risks where ``when`` holds."""
        if (amount is None) == (percent is None):
            raise DraftError(f"{name}: give an amount or a percentage")
        if percent is not None and percent <= -1:
            raise DraftError(f"{name}: a discount cannot be 100% or more")
        return self._charge(Charge(name, "add", amount, when, self._coverages(coverages), per) if amount is not None
                            else Charge(name, "multiply", 1.0 + percent, when, self._coverages(coverages), per))  # type: ignore[operator]

    def with_minimum(self, amount: float, *, name: str = "minimum premium", coverages: Iterable[str] | None = None, per: str = "policy") -> "Draft":
        return self._charge(Charge(name, "at_least", amount, None, self._coverages(coverages), per))

    def _charge(self, c: Charge) -> "Draft":
        if c.per not in ("coverage", "policy"):
            raise DraftError(f"{c.name}: applies per coverage or per policy")
        if c.per == "policy" and c.coverages is not None:
            raise DraftError(f"{c.name}: a charge on the whole policy has no coverages")
        return replace(self, items=_put(self.items, c))

    # ---- order ----
    def without(self, name: str) -> "Draft":
        """Take out a table, charge, coverage or variable."""
        if any(x.name == name for x in self.items):
            return replace(self, items=tuple(x for x in self.items if x.name != name))
        using = [x.name for x in self.items if isinstance(x, FactorTable) and name in x.variables]
        if using:
            raise DraftError(f"'{name}' is used by {', '.join(using)}; take that out first")
        if name not in self._names():
            raise DraftError(f"the draft has nothing called '{name}'")
        items = []
        for x in self.items:
            if x.coverages is not None and name in x.coverages:
                x = replace(x, coverages=tuple(c for c in x.coverages if c != name))
                if isinstance(x, FactorTable) and x.by_coverage:
                    x = replace(x, rows=tuple(r for r in x.rows if r[0][0] != name))
                if not x.coverages:
                    continue
            items.append(x)
        return replace(self, coverages=tuple(c for c in self.coverages if c.name != name), variables=tuple(v for v in self.variables if v.name != name), items=tuple(items))

    def moved(self, name: str, *, before: str) -> "Draft":
        """Change the order of calculation."""
        x, target = self.item(name), self.item(before)
        rest = [i for i in self.items if i is not x]
        at = rest.index(target) if target is not x else self.items.index(x)
        return replace(self, items=(*rest[:at], x, *rest[at:]))

    # ---- what is missing ----
    def problems(self) -> list[Problem]:
        """Everything still to do before the plan can rate, then what is worth a second look."""
        out: list[Problem] = []
        add = lambda where, message, blocking=True: out.append(Problem(where, message, blocking))
        if not self.coverages:
            add("coverages", "there are none yet")
        for c in self.coverages:
            if c.base_rate is None:
                add(c.name, "has no base rate")
        twice = {n for n in self._names() if self._names().count(n) > 1}
        for n in sorted(twice):
            add(n, "is both a coverage and a variable; rename one")
        used = {v for x in self.items if isinstance(x, FactorTable) for v in x.variables}
        for v in self.variables:
            if v.kind == "category" and not v.values:
                add(v.name, "has no values yet")
            if v.on not in self._records():
                add(v.name, f"is on '{v.on}', which is not part of the policy")
            if v.name not in used:
                add(v.name, "is not used by any factor table", False)
        for x in self.items:
            if isinstance(x, FactorTable):
                out += self._table_problems(x)
        if self.person is not None:
            by = next((x for x in self.items if x.name == self.person.by), None)
            if not isinstance(by, FactorTable):
                add(f"rated {self.person.entity.name}", f"is chosen by '{self.person.by}', which is not a factor table")
            elif not any(self.variable(v).on == self.person.entity.name for v in by.variables if any(u.name == v for u in self.variables)):
                add(f"rated {self.person.entity.name}", f"is chosen by '{self.person.by}', which does not depend on the {self.person.entity.name}")
        if not any(p.blocking for p in out):  # the plan's own checks, for anything a condition refers to
            out += [Problem("plan", m) for m in self._plan().problems()]
        return sorted(out, key=lambda p: not p.blocking)

    def _table_problems(self, x: FactorTable) -> list[Problem]:
        out = []
        blank = [c for c, f in x.rows if f is None]
        if blank:
            out.append(Problem(x.name, f"{len(blank)} of {len(x.rows)} factors are not filled in ({_some([_words(c) for c in blank])})"))
        gone = [v for v in x.variables if all(u.name != v for u in self.variables)]
        if gone:
            return [*out, Problem(x.name, f"uses {', '.join(gone)}, which is not a variable")]
        if not x.rows:
            return [*out, Problem(x.name, "has no rows")]
        t = self._table(x)
        found = t.problems()
        out += [Problem(x.name, p.split(": ", 1)[-1] if p.startswith(f"table '{x.name}':") else p.replace(f"table '{x.name}' ", "")) for p in found if "nothing between" not in p]
        if any("overlap" in p or "twice" in p for p in found):
            return out
        # look up every kind of risk the variables allow
        covs = (x.coverages or tuple(c.name for c in self.coverages)) if x.by_coverage else (None,)
        vs = [self.variable(v) for v in x.variables]
        points = [self._points(v, [c[i + x.by_coverage] for c, _ in x.rows]) for i, v in enumerate(vs)]
        whole = replace(t, rows=tuple((c, 1.0) for c, _ in t.rows))
        for c in covs:
            lost = []
            for p in itertools.product(*points):
                try:
                    whole.value(*(() if c is None else (c,)), *p)
                except TableError:
                    lost.append(p)
            if lost:
                out.append(Problem(x.name, ("" if c is None else f"for {c}, ") + f"there is no factor for {_gaps(vs, lost)}"))
        extra = [c for c, _ in x.rows if any(v.kind == "category" and v.values and k != ANY and k not in v.values for v, k in zip(vs, c[x.by_coverage:]))]
        if extra:
            out.append(Problem(x.name, f"has a row for {_some([_words(c) for c in extra])}, which is not one of the variable's values"))
        for c in covs:
            fs = [f for cells, f in x.rows if f is not None and (c is None or cells[0] == c)]
            if fs and not x.curve and all(abs(f - 1.0) > 1e-9 for f in fs):
                out.append(Problem(x.name, ("" if c is None else f"for {c}, ") + "no row is at 1.00, so the base rate is not any risk's own rate", False))
            if fs and len(fs) > 1 and len(set(fs)) == 1:
                out.append(Problem(x.name, ("" if c is None else f"for {c}, ") + "every factor is the same, so it does nothing", False))
        return out

    @staticmethod
    def _points(v: Variable, cells: Sequence[Any]) -> list[Any]:
        """Values that reach every part of the variable's range."""
        if v.kind == "category":
            return list(v.values)
        lo, hi = v.low, v.high
        assert lo is not None and hi is not None
        if v.kind == "whole number" and hi - lo <= 1000:
            return list(range(math.ceil(lo), math.floor(hi) + 1))
        edges = {lo, hi}
        for c in cells:
            ends = [e for e in ((c.low, c.high) if isinstance(c, Band) else (c,)) if e is not None and e != ANY]
            edges |= {e for e in ends if lo <= e <= hi}
        s = sorted(edges)
        return sorted({*s, *((a + b) / 2 for a, b in zip(s, s[1:]))})

    # ---- the plan ----
    def build(self) -> Plan:
        """The finished plan. Raises with the whole list when something is missing."""
        stop = [p for p in self.problems() if p.blocking]
        if stop:
            raise DraftError(f"the plan is not finished, {len(stop)} to do: " + "; ".join(map(str, stop)))
        return self._plan()

    def _expr(self, v: Variable) -> Expr:
        return Attr(f"{self.person.link}.{v.source}" if self.person is not None and v.on == self.person.entity.name else v.source)

    def _table(self, x: FactorTable) -> Table:
        keys = [Key("coverage")] if x.by_coverage else []
        for v in map(self.variable, x.variables):
            kind = "exact" if v.kind == "category" else "interpolate" if x.curve else "range"
            keys.append(Key(v.name, kind, "both" if v.kind == "whole number" else "left", self._expr(v)))
        return Table(x.name, tuple(keys), tuple((c, 1.0 if f is None else f) for c, f in x.rows), decimals=x.decimals)

    def _plan(self) -> Plan:
        each = None if self.round_each is None else Rounding(self.round_each)
        base = Table.of(BASE, "coverage", {c.name: float(c.base_rate or 0) for c in self.coverages}, decimals=self.base_decimals)
        by_cov, whole = [Step(BASE, "set", Look(BASE), round=each)], []
        tables = [base]
        for x in self.items:
            if isinstance(x, FactorTable):
                tables.append(self._table(x))
                by_cov.append(Step(x.name, "multiply", Look(x.name), coverages=x.coverages, round=each))
            else:
                (by_cov if x.per == "coverage" else whole).append(Step(x.name, x.op, Const(x.value), x.when, x.coverages, round=each if x.per == "coverage" else Rounding(self.round_premium)))
        # its own step, so it happens whichever of the others apply
        by_cov.append(Step("round to premium", "add", Const(0), round=Rounding(self.round_premium)))
        total: Expr = Agg("sum", "coverage", Ref(BY_COVERAGE))
        if self.unit is not None:
            total = Agg("sum", self.unit.name, total)
        calcs: list[Any] = []
        if self.person is not None:
            calcs.append(self._assignment(self.person))
        calcs.append(Calculation(BY_COVERAGE, tuple(by_cov), self.unit.name if self.unit else "policy", True, Attr(self.carried) if self.carried else None))
        calcs.append(Calculation(PREMIUM, (Step("coverage premiums", "set", total, round=Rounding(self.round_premium)), *whole)))
        entities = tuple(e for e in (self.unit, self.person.entity if self.person else None) if e is not None)
        return Plan(self.name, tuple(tables), tuple(calcs), PREMIUM, BY_COVERAGE, entities, tuple(c.name for c in self.coverages), (BASE,),
                    state=self.state, line=self.line, notes=self.notes)

    def _assignment(self, p: RatedPerson) -> Assignment:
        by = self.item(p.by)
        assert isinstance(by, FactorTable)
        keys: list[Expr] = [Attr(self.variable(v).source) for v in by.variables]  # the candidate's own fields come first
        if by.by_coverage:
            keys.insert(0, Const((by.coverages or tuple(c.name for c in self.coverages))[0]))
        return Assignment(p.link, self.unit.name, p.entity.name, Look(by.name, tuple(keys)), "highest_once" if p.once else "highest_each",  # type: ignore[union-attr]
                          leftover="reuse" if p.once else "none")

    def data_needed(self) -> dict[str, tuple[str, ...]]:
        """The columns an in-force listing must have, by record."""
        out: dict[str, list[str]] = {r: [] for r in self._records()}
        for v in self.variables:
            if any(isinstance(x, FactorTable) and v.name in x.variables for x in self.items):
                out[v.on].append(v.source)
        if self.carried:
            out[self.unit.name if self.unit else "policy"] += [self.carried.replace("{coverage}", c.name) for c in self.coverages]
        known = {c for cs in out.values() for c in cs}
        asked = Plan("", (), (Calculation("x", tuple(Step(x.name, "set", Const(0), x.when) for x in self.items if isinstance(x, Charge))),), "x").attributes()
        out["policy"] += [a for a in asked if a.split(".")[-1] not in known]  # or on the unit: a record can read both
        return {k: tuple(dict.fromkeys(v)) for k, v in out.items()}

    # ---- save and load ----
    def dumps(self) -> str:
        return json.dumps({"format": FORMAT, "draft": serialize.encode(self)}, indent=1, allow_nan=False)

    @classmethod
    def loads(cls, text: str) -> "Draft":
        d = json.loads(text)
        if d.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file (format is {d.get('format')!r})")
        out = serialize.decode(d["draft"])
        if not isinstance(out, Draft):
            raise ValueError("the file does not hold a draft")
        return out


serialize.register({"draft": Draft, "draft_variable": Variable, "draft_coverage": Coverage, "draft_table": FactorTable, "draft_charge": Charge, "draft_person": RatedPerson})


# ---- a new variable in a plan that is already filed ------------------------------------

def add_factor(plan: Plan, table: Table, *, calculation: str | None = None, after: str | None = None, coverages: Iterable[str] | None = None) -> Plan:
    """The plan with one more factor table, multiplied in after step ``after`` (last, if not given)."""
    if any(t.name == table.name for t in plan.tables):
        raise DraftError(f"the plan already has a table '{table.name}'; change its values with with_table")
    name = calculation or plan.coverage_premium or plan.premium
    calc = next((c for c in plan.calculations if isinstance(c, Calculation) and c.name == name), None)
    if calc is None:
        raise DraftError(f"the plan has no calculation '{name}'")
    labels = [s.label for s in calc.steps]
    if after is not None and after not in labels:
        raise DraftError(f"'{name}' has no step '{after}'; it has {_some(labels)}")
    at = len(labels) if after is None else labels.index(after) + 1
    near = calc.steps[at - 1]
    step = Step(table.name, "multiply", Look(table.name), coverages=None if coverages is None else tuple(coverages), round=near.round)
    calcs = tuple(replace(c, steps=(*c.steps[:at], step, *c.steps[at:])) if c is calc else c for c in plan.calculations)
    out = replace(plan, tables=(*plan.tables, table), calculations=calcs)
    bad = out.problems()
    if bad:
        raise DraftError("; ".join(bad))
    return out


def drop_factor(plan: Plan, table: str) -> Plan:
    """The plan without a factor table and the steps that multiply it in."""
    plan.table(table)
    gone = lambda s: isinstance(s, Step) and s.op == "multiply" and isinstance(s.value, Look) and s.value.table == table
    calcs = tuple(c if isinstance(c, Assignment) else replace(c, steps=tuple(s for s in c.steps if not gone(s))) for c in plan.calculations)
    out = replace(plan, tables=tuple(t for t in plan.tables if t.name != table), calculations=calcs, base_tables=tuple(b for b in plan.base_tables if b != table))
    bad = out.problems()
    if bad:
        raise DraftError(f"'{table}' cannot be taken out: " + "; ".join(bad))
    return out


# ---- words -------------------------------------------------------------------------

def band(text: Any, whole: bool = False) -> Band:
    """"16-20", "65+", "under 25", "up to 5" or a single number.

    Bands of whole numbers include both ends. Other bands include the lower end
    and stop short of the upper one, so "0-100" and "100-200" meet at 100, and
    "up to" is refused there because it would leave the end itself out.
    """
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        if not whole:
            raise DraftError(f"{text} is one value; give a band, or make the table a curve")
        return Band(text, text)
    s = str(text).strip().lower().replace(",", "").replace("$", "").replace("–", "-")
    try:
        if s.endswith("+"):
            return Band(_num(s[:-1]), None)
        if s.startswith("under "):
            x = _num(s[6:])
            return Band(None, x - 1 if whole else x)
        if s.startswith("up to "):
            if not whole:
                raise DraftError(f"write 'under {s[6:]}': a band of a number stops short of its upper end")
            return Band(None, _num(s[6:]))
        if "-" in s[1:]:
            at = s.index("-", 1)
            lo, hi = _num(s[:at]), _num(s[at + 1:])
            if lo > hi or (lo == hi and not whole):
                raise DraftError(f"the band {text!r} is empty")
            return Band(lo, hi)
        x = _num(s)
    except DraftError:
        raise
    except ValueError:
        raise DraftError(f"{text!r} is not a band; write 16-20, 65+ or under 25") from None
    return band(x, whole)


def _num(s: str) -> float:
    x = float(s)
    if not math.isfinite(x):
        raise ValueError(s)
    return int(x) if x.is_integer() else x


def _factor(table: str, row: Any, f: Any) -> float | None:
    if f is None:
        return None
    f = f.item() if hasattr(f, "item") else f
    if isinstance(f, bool) or not isinstance(f, (int, float)) or not math.isfinite(f) or not f > 0:
        raise DraftError(f"{table}: the factor for {_words(row) if isinstance(row, tuple) else row} must be a number above 0, not {f!r}")
    return f


def _find(items: Sequence[Any], name: str, what: str) -> Any:
    for x in items:
        if x.name == name:
            return x
    raise DraftError(f"there is no {what} called '{name}'" + (f"; there is {_some([x.name for x in items])}" if items else " yet"))


def _put(items: tuple, new: Any) -> tuple:
    """Replace the item of the same name where it stands, or add at the end."""
    if any(x.name == new.name for x in items):
        return tuple(new if x.name == new.name else x for x in items)
    return (*items, new)


def _words(cells: tuple) -> str:
    return " / ".join(map(str, cells))


def _some(items: Sequence[Any], n: int = 5) -> str:
    return ", ".join(map(str, items[:n])) + (f" and {len(items) - n} more" if len(items) > n else "")


def _gaps(vs: Sequence[Variable], lost: Sequence[tuple]) -> str:
    """Runs of whole numbers read as one gap: "age 26-29"."""
    if len(vs) == 1 and vs[0].kind == "whole number":
        runs: list[list[Any]] = []
        for (x,) in lost:
            if runs and x == runs[-1][1] + 1:
                runs[-1][1] = x
            else:
                runs.append([x, x])
        return f"{vs[0].name} " + _some([str(a) if a == b else f"{a}-{b}" for a, b in runs])
    return _some([" and ".join(f"{v.name} {k:g}" if isinstance(k, float) else f"{v.name} {k}" for v, k in zip(vs, p)) for p in lost])
