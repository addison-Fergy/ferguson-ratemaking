"""Price one policy on a version 2 plan, showing every step.

This is the reference rater: plain Python, one policy at a time, with a full
worksheet. The book rater must agree with it to the cent.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

from ..rounding import round_half_up
from .expressions import EMPTY, Agg, Attr, Const, Expr, Fn, IsLinked, Look, Ref
from .model import Assignment, Calculation, Plan, Rounding
from .tables import TableError


class RatingError(ValueError):
    """A policy could not be priced. ``where`` names the record and the step."""

    def __init__(self, message: str, where: str = "") -> None:
        super().__init__(f"{where}: {message}" if where else message)
        self.message, self.where = message, where


class MissingField(RatingError):
    pass


ABSENT = object()  # the record has no such field, so look on the record above


def apply_rounding(x: float, r: Rounding | None) -> float:
    if r is None:
        return x
    unit = r.increment if r.increment is not None else 10.0 ** -r.decimals
    if r.mode == "half_up" and r.increment is None:
        return round_half_up(x, r.decimals)
    n = round(x / unit, 9)  # clear float noise before deciding which way to go
    if r.mode == "up":
        n = math.ceil(n)
    elif r.mode == "down":
        n = math.floor(n)
    elif r.mode == "half_even":
        n = round(n)
    else:
        n = math.copysign(math.floor(abs(n) + 0.5), n)
    return round(n * unit, 12)


def is_blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


@dataclass(eq=False)
class Node:
    """One record of the policy while it is being rated."""

    entity: str
    record: Mapping[str, Any]
    path: str
    parent: "Node | None" = None
    children: dict[str, list["Node"]] = field(default_factory=dict)
    results: dict[tuple[str, str | None], Any] = field(default_factory=dict)
    links: dict[str, "Node | None"] = field(default_factory=dict)

    def chain(self) -> tuple["Node", ...]:
        out, n = [], self
        while n is not None:
            out.append(n)
            n = n.parent
        return tuple(out)


def build(plan: Plan, policy: Mapping[str, Any]) -> tuple[Node, dict[str, list[Node]]]:
    """The policy as a tree of nodes, and every node by entity."""
    root = Node("policy", policy, "policy")
    by: dict[str, list[Node]] = {"policy": [root]}
    waiting = list(plan.entities)
    while waiting:
        ready = [e for e in waiting if e.parent in by]
        if not ready:
            raise RatingError(f"entity '{waiting[0].name}' is not below the policy")
        for e in ready:
            waiting.remove(e)
            by[e.name] = []
            for p in by[e.parent]:
                kids = []
                for i, rec in enumerate(_records(p.record.get(e.field), e.field)):
                    prefix = "" if p is root else p.path + "/"
                    kids.append(Node(e.name, rec, f"{prefix}{e.name}[{i + 1}]", p))
                p.children[e.name] = kids
                by[e.name] += kids
    return root, by


def _records(value: Any, name: str) -> list[Mapping[str, Any]]:
    if is_blank(value):
        return []
    if isinstance(value, Mapping):
        return [{"_key": k, "_value": v} for k, v in value.items()]
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise RatingError(f"field '{name}' should be a list of records, got {value!r}")
    return [v if isinstance(v, Mapping) else {"_value": v} for v in value]


@dataclass
class Scope:
    """What an expression can see: records nearest first, the coverage, subtotals."""

    nodes: tuple[Node, ...]
    coverage: str | None = None
    subtotals: dict[str, Any] = field(default_factory=dict)


class Evaluator:
    def __init__(self, plan: Plan) -> None:
        self.plan = plan
        self.tables = {t.name: t for t in plan.tables}
        self.parents = {e.name: e.parent for e in plan.entities}

    def value(self, e: Expr, s: Scope) -> Any:
        if isinstance(e, Const):
            return e.value
        if isinstance(e, Attr):
            return self.attribute(e, s)
        if isinstance(e, Look):
            t = self.tables[e.table]
            keys = e.keys if e.keys is not None else tuple(k.expr for k in t.keys)
            try:
                return t.value(*(self.value(k, s) for k in keys))
            except TableError as err:
                raise RatingError(str(err)) from None
            except TypeError:
                raise RatingError(f"table '{t.name}': a key is a list, not a single value") from None
        if isinstance(e, Ref):
            return self.reference(e, s)
        if isinstance(e, Fn):
            return self.function(e, s)
        if isinstance(e, Agg):
            return self.aggregate(e, s)
        if isinstance(e, IsLinked):
            for n in s.nodes[1:]:
                if e.link in n.links:
                    return n.links[e.link] is s.nodes[0]
            raise RatingError(f"no link called '{e.link}' here")
        raise TypeError(e)

    def attribute(self, e: Attr, s: Scope) -> Any:
        name = e.name
        if name == "coverage":
            if s.coverage is None:
                raise RatingError("no coverage is being rated here")
            return s.coverage
        if "{coverage}" in name:
            name = name.replace("{coverage}", str(s.coverage))
        v = self._find(name, s)
        if is_blank(v):
            if e.default is not None:
                return e.default
            raise MissingField(f"field '{name}' is missing")
        return v

    def _find(self, name: str, s: Scope) -> Any:
        for n in s.nodes:
            v = _dig(n.record, name)
            if v is not ABSENT:
                return v
        if "." in name:
            head, rest = name.split(".", 1)
            for n in s.nodes:
                if head in n.links:
                    target = n.links[head]
                    v = ABSENT if target is None else _dig(target.record, rest)
                    return None if v is ABSENT else v
        return None

    def reference(self, e: Ref, s: Scope) -> Any:
        if e.name in s.subtotals:
            return s.subtotals[e.name]
        name, nodes = e.name, s.nodes
        cov = e.coverage if e.coverage is not None else s.coverage
        if "." in name and not any((name, c) in n.results for n in nodes for c in (cov, None)):
            link, name = name.split(".", 1)
            holder = next((n for n in nodes if link in n.links), None)
            target = holder.links[link] if holder else None
            if target is None:
                raise RatingError(f"nothing is linked as '{link}'")
            nodes = target.chain()
        for n in nodes:
            for c in (cov, None) if e.coverage is None else (cov,):
                if (name, c) in n.results:
                    return n.results[name, c]
        raise RatingError(f"'{name}' has no result here" + (f" for coverage {cov}" if cov else ""))

    def function(self, e: Fn, s: Scope) -> Any:
        op, a = e.op, e.args
        if op == "if":
            return self.value(a[1] if self.value(a[0], s) else a[2], s)
        if op == "and":
            return all(self.value(x, s) for x in a)
        if op == "or":
            return any(self.value(x, s) for x in a)
        if op == "present":
            try:
                return not is_blank(self.value(a[0], s))
            except MissingField:
                return False
        v = [self.value(x, s) for x in a]
        if op == "not":
            return not v[0]
        if op == "eq":
            return v[0] == v[1]
        if op == "ne":
            return v[0] != v[1]
        if op == "in":
            return v[0] in v[1:]
        try:
            return _NUMERIC[op](*v)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError) as err:
            raise RatingError(f"cannot {op} {', '.join(map(repr, v))} ({err})") from None

    def aggregate(self, e: Agg, s: Scope) -> Any:
        if e.over == "coverage":
            scopes = [Scope(s.nodes, c) for c in self.plan.coverages]
        else:
            above = self.plan.chain(e.over)[1:]
            holder = next((n for n in s.nodes if n.entity in above), None)
            if holder is None:
                raise RatingError(f"no '{e.over}' records below this one")
            between = above[:above.index(holder.entity)]  # levels skipped, nearest the records first
            scopes = [Scope((*k.chain()[:len(between) + 1], *s.nodes), s.coverage)
                      for k in _descendants(holder, (*reversed(between), e.over))]
        for x in scopes:
            x.subtotals = s.subtotals
        if e.where is not None:
            scopes = [x for x in scopes if self.value(e.where, x)]
        if e.op == "count":
            return len(scopes)
        vals = [self.value(e.value, x) for x in scopes]
        if not vals:
            empty = e.empty if e.empty is not None else EMPTY.get(e.op)
            if empty is None:
                raise RatingError(f"{e.op} over no {e.over} records")
            return empty
        if e.op == "any":
            return any(vals)
        if e.op == "all":
            return all(vals)
        try:
            if e.op == "sum":
                return math.fsum(vals)
            if e.op == "mean":
                return math.fsum(vals) / len(vals)
            if e.op == "product":
                return math.prod(vals)
            return min(vals) if e.op == "min" else max(vals)
        except TypeError as err:
            raise RatingError(f"cannot take {e.op} of {vals!r} ({err})") from None


def _descendants(node: Node, levels: Sequence[str]) -> list[Node]:
    out = [node]
    for level in levels:
        out = [k for n in out for k in n.children[level]]
    return out


def _dig(rec: Mapping[str, Any], path: str) -> Any:
    """``rec["a"]["b"]`` for "a.b"; ABSENT when the record has no such field."""
    if path in rec:
        return rec[path]
    head, _, rest = path.partition(".")
    inner = rec.get(head)
    return _dig(inner, rest) if rest and isinstance(inner, Mapping) else ABSENT


_NUMERIC = {
    "add": lambda *v: sum(v), "sub": lambda a, b: a - b, "mul": lambda *v: math.prod(v), "div": lambda a, b: a / b,
    "min": min, "max": max, "pow": lambda a, b: a ** b, "abs": abs, "floor": math.floor, "ceil": math.ceil,
    "ln": math.log, "exp": math.exp, "round": lambda x, d: round_half_up(x, int(d)),
    "lt": lambda a, b: a < b, "le": lambda a, b: a <= b, "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b,
}

STEP_OPS = {
    "set": lambda run, v: v, "multiply": lambda run, v: run * v, "add": lambda run, v: run + v,
    "subtract": lambda run, v: run - v, "divide": lambda run, v: run / v, "at_least": max, "at_most": min,
}


@dataclass(frozen=True)
class Line:
    """One line of the worksheet."""

    calculation: str
    record: str  # "vehicle[1]"
    coverage: str | None
    step: str
    op: str
    value: Any  # the factor or amount used
    running: Any  # the running value after the step and its rounding


@dataclass(frozen=True)
class Rated:
    premium: float
    coverage_premium: Mapping[str, float]  # summed over records, when the plan names one
    results: Mapping[tuple[str, str, str | None], Any]  # (record, calculation, coverage) -> result
    links: Mapping[tuple[str, str], str | None]  # (record, link) -> linked record
    carry_forward: Mapping[str, Any]
    lines: tuple[Line, ...]

    def worksheet(self, calculation: str, record: str = "policy", coverage: str | None = None) -> tuple[Line, ...]:
        return tuple(l for l in self.lines
                     if l.calculation == calculation and l.record == record and l.coverage == coverage)


def rate(plan: Plan, policy: Mapping[str, Any]) -> Rated:
    """Price one policy. Raises :class:`RatingError` naming the record and step that failed."""
    ev = Evaluator(plan)
    root, by = build(plan, policy)
    lines: list[Line] = []
    for item in plan.calculations:
        if isinstance(item, Assignment):
            assign(ev, item, by[item.level])
        else:
            for node in by[item.level]:
                for cov in plan.coverages if item.by_coverage else (None,):
                    node.results[item.name, cov] = _run(ev, item, node, cov, lines)
    s = Scope((root,))
    cov_prem: dict[str, float] = {}
    if plan.coverage_premium is not None:
        level = next(c.level for c in plan.calculations
                     if isinstance(c, Calculation) and c.name == plan.coverage_premium)
        cov_prem = {c: math.fsum(n.results[plan.coverage_premium, c] for n in by[level]) for c in plan.coverages}
    everything = [n for ns in by.values() for n in ns]
    return Rated(
        root.results[plan.premium, None], cov_prem,
        {(n.path, c, cov): v for n in everything for (c, cov), v in n.results.items()},
        {(n.path, k): (t.path if t else None) for n in everything for k, t in n.links.items()},
        {k: ev.value(e, s) for k, e in plan.carry_forward}, tuple(lines),
    )


def _run(ev: Evaluator, calc: Calculation, node: Node, cov: str | None, lines: list[Line]) -> Any:
    s = Scope(node.chain(), cov)
    where = f"{node.path}, {calc.name}" + (f" ({cov})" if cov else "")
    try:
        if calc.when is not None and not ev.value(calc.when, s):
            return calc.otherwise
        run: Any = None
        for st in calc.steps:
            where_step = f"{where}, {st.label}"
            try:
                if st.coverages is not None and cov not in st.coverages:
                    continue
                if st.when is not None and not ev.value(st.when, s):
                    continue
                v = ev.value(st.value, s)
                if st.value_round is not None:
                    v = apply_rounding(v, st.value_round)
                if run is None and st.op != "set":
                    raise RatingError("nothing has been set yet")
                run = STEP_OPS[st.op](run, v)
                run = apply_rounding(run, st.round)
            except RatingError as err:
                raise type(err)(err.message, where_step) from None
            except (TypeError, ZeroDivisionError) as err:
                raise RatingError(f"cannot {st.op} {v!r} ({err})", where_step) from None
            if st.save_as:
                s.subtotals[st.save_as] = run
            lines.append(Line(calc.name, node.path, cov, st.label, st.op, v, run))
        if run is None:
            raise RatingError("no step applied, so there is no result", where)
        return run
    except RatingError as err:
        raise err if err.where else type(err)(err.message, where) from None


def assign(ev: Evaluator, a: Assignment, targets: Sequence[Node]) -> None:
    """Fill ``a.link`` on every target, separately under each parent record."""
    groups: dict[int, list[Node]] = {}
    for t in targets:
        groups.setdefault(id(t.parent), []).append(t)
    for group in groups.values():
        pairs = []  # (score, target position, candidate)
        for ti, t in enumerate(group):
            for ci, c in enumerate(_candidates(ev, a, t)):
                s = Scope((*(n for n in c.chain() if n not in t.chain()), *t.chain()))
                try:
                    if a.eligible is not None and not ev.value(a.eligible, s):
                        continue
                    pairs.append((ev.value(a.score, s), ti, ci, c))
                except RatingError as err:
                    raise type(err)(err.message, f"{t.path}, choosing {a.link}, {c.path}") from None
        for ti, t in enumerate(group):
            mine = [p for p in pairs if p[1] == ti]
            if a.method == "given":
                picked = [p for p in mine if p[0]]
                if len(picked) != 1:
                    raise RatingError(f"{len(picked)} {a.choose} records match, expected one", f"{t.path}, {a.link}")
                t.links[a.link] = picked[0][3]
            elif a.method == "highest_each":
                t.links[a.link] = min(mine, key=lambda p: (-p[0], p[2]))[3] if mine else None
        if a.method == "highest_once":
            used: set[int] = set()
            for t in group:
                t.links[a.link] = None
            for score, ti, ci, c in sorted(pairs, key=lambda p: (-p[0], p[1], p[2])):
                if group[ti].links[a.link] is None and id(c) not in used:
                    group[ti].links[a.link] = c
                    used.add(id(c))
            if a.leftover == "reuse":
                for ti, t in enumerate(group):
                    mine = [p for p in pairs if p[1] == ti]
                    if t.links[a.link] is None and mine:
                        t.links[a.link] = min(mine, key=lambda p: (-p[0], p[2]))[3]


def _candidates(ev: Evaluator, a: Assignment, target: Node) -> Iterator[Node]:
    """``choose`` records below the nearest record that holds them."""
    parent = ev.parents[a.choose]
    holder = next((n for n in target.chain() if n.entity == parent), None)
    if holder is None:
        raise RatingError(f"no '{a.choose}' records above or beside this one", target.path)
    return iter(holder.children[a.choose])
