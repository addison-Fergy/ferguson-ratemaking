"""Price a whole book at once on a version 2 plan (needs numpy).

Same rules and same answers as ``rater.rate``, on columns instead of one
policy at a time. A policy that cannot be priced goes on an exceptions list
with the record and step that failed, and the rest of the book is priced.

How it works: each kind of record is a table of columns with a pointer to its
parent row. Text and code columns are held as a list of distinct values plus a
position per row, so a factor table is read once per distinct combination of
keys (by the same ``Table.value`` the single-policy rater uses) and spread
over the rows.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

try:
    import numpy as np
except ImportError as err:  # pragma: no cover
    raise ImportError("rating a whole book needs numpy: pip install ferguson-ratemaking[fast]") from err

from .expressions import EMPTY, Agg, Attr, Const, Expr, Fn, IsLinked, Look, Ref
from .model import Assignment, Calculation, Plan, Rounding
from .rater import ABSENT, Rated, RatingError, _NUMERIC, _records, apply_rounding, is_blank, rate
from .tables import TableError


class _Failed:
    def __repr__(self) -> str:
        return "failed"


FAILED = _Failed()  # stands in for a value that already has an exception


# ---- columns -------------------------------------------------------------------

class Column:
    """Values by row, as an array, as (codes, distinct values), or both."""

    __slots__ = ("_array", "_codes", "_distinct")

    def __init__(self, array: np.ndarray | None = None, codes: np.ndarray | None = None,
                 distinct: list | None = None) -> None:
        self._array, self._codes, self._distinct = array, codes, distinct

    @classmethod
    def constant(cls, value: Any, n: int) -> "Column":
        return cls(codes=np.zeros(n, np.int64), distinct=[value])

    @classmethod
    def of(cls, values: Any) -> "Column":
        a = values if isinstance(values, np.ndarray) else None
        if a is None and hasattr(values, "to_numpy"):
            a = values.to_numpy()
        if a is not None and a.dtype.kind in "fiub":
            return cls(a.astype(bool) if a.dtype.kind == "b" else a.astype(float) if a.dtype.kind == "f" else a)
        seen: dict = {}
        codes = np.empty(len(values), np.int64)
        for i, v in enumerate(a.tolist() if a is not None else values):
            if v is not None and v is not ABSENT and (v != v):  # NaN, NaT
                v = None
            codes[i] = seen.setdefault((type(v), v), len(seen))
        return cls(codes=codes, distinct=[v for _, v in seen])

    def __len__(self) -> int:
        return len(self._codes if self._array is None else self._array)

    def take(self, idx: np.ndarray) -> "Column":
        return Column(None if self._array is None else self._array[idx],
                      None if self._codes is None else self._codes[idx], self._distinct)

    def coded(self) -> tuple[np.ndarray, list]:
        if self._codes is None:
            u, codes = np.unique(self._array, return_inverse=True)
            self._codes, self._distinct = codes.reshape(-1), u.tolist()
        return self._codes, self._distinct

    def numbers(self) -> tuple[np.ndarray, np.ndarray | None]:
        """(floats, rows that are not numbers). Failed values are NaN and not reported again."""
        if self._array is not None:
            return self._array.astype(float, copy=False), None
        bad = [not isinstance(v, (int, float)) and v is not FAILED for v in self._distinct]
        vals = np.array([float(v) if isinstance(v, (int, float)) else math.nan for v in self._distinct] or [math.nan])
        return vals[self._codes], (np.array(bad)[self._codes] if any(bad) else None)

    def truth(self) -> np.ndarray:
        if self._array is not None:
            return self._array.astype(bool) & ~_isnan(self._array)
        vals = np.array([v is not FAILED and bool(v) for v in self._distinct] or [False])
        return vals[self._codes]

    def matches(self, test: Callable[[Any], bool]) -> np.ndarray | None:
        """Rows whose value passes ``test``, or None when no value does."""
        if self._codes is None and self._array.dtype.kind in "iub":
            return None  # whole numbers and booleans cannot be blank or absent
        if self._codes is None:
            nan = np.isnan(self._array)
            return nan if nan.any() and test(math.nan) else None
        hit = [test(v) for v in self._distinct]
        if not any(hit):
            return None
        out = np.array(hit)[self._codes]
        return out if out.any() else None

    def values(self) -> list:
        if self._array is not None:
            return self._array.tolist()
        return [self._distinct[c] for c in self._codes.tolist()]

    def content(self) -> dict[str, Any]:
        """What the column holds, as plain data: for saving, and for telling two books apart."""
        if self._array is not None:
            return {"kind": self._array.dtype.kind, "values": self._array}
        order, codes = np.unique(self._codes, return_index=True)[1].argsort(), self._codes
        used = np.unique(codes)[order]  # in order of first appearance, unused values left out
        at = np.zeros(len(self._distinct), np.int64)
        at[used] = np.arange(len(used))
        return {"kind": "coded", "codes": at[codes], "distinct": [{"absent": True} if self._distinct[u] is ABSENT else self._distinct[u] for u in used]}

    @classmethod
    def from_content(cls, d: Mapping[str, Any]) -> "Column":
        if d["kind"] != "coded":
            return cls(np.asarray(d["values"], {"f": float, "i": np.int64, "u": np.uint64, "b": bool}[d["kind"]]))
        return cls(codes=np.asarray(d["codes"], np.int64), distinct=[ABSENT if isinstance(v, dict) else v for v in d["distinct"]])


def _isnan(a: np.ndarray) -> np.ndarray:
    return np.isnan(a) if a.dtype.kind == "f" else np.zeros(len(a), bool)


# ---- the book ------------------------------------------------------------------

@dataclass
class Records:
    """All records of one entity. ``parent`` is each record's row in the parent entity."""

    n: int
    columns: dict[str, Column]
    parent: np.ndarray | None = None
    position: np.ndarray | None = None  # 1, 2, 3... within the parent, for messages


class Book:
    """Policies and the records inside them, as columns."""

    def __init__(self, plan: Plan, records: dict[str, Records], ids: Sequence[Any] | None = None) -> None:
        self.records = records
        self.ids = list(ids) if ids is not None else None
        self.parents = {e.name: e.parent for e in plan.entities}
        self._up: dict[tuple[str, str], np.ndarray] = {}
        self._down: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return self.records["policy"].n

    def content(self) -> dict[str, Any]:
        """Everything in the book, as plain data."""
        return {"ids": self.ids, "parents": dict(self.parents), "records": {
            k: {"n": r.n, "parent": r.parent, "position": r.position, "columns": {c: v.content() for c, v in r.columns.items()}}
            for k, r in self.records.items()}}

    @classmethod
    def from_content(cls, d: Mapping[str, Any]) -> "Book":
        out = cls.__new__(cls)
        out.ids, out.parents, out._up, out._down = d["ids"], dict(d["parents"]), {}, {}
        rows = lambda v: None if v is None else np.asarray(v, np.int64)
        out.records = {k: Records(r["n"], {c: Column.from_content(v) for c, v in r["columns"].items()}, rows(r["parent"]), rows(r["position"]))
                       for k, r in d["records"].items()}
        return out

    @classmethod
    def from_policies(cls, plan: Plan, policies: Iterable[Mapping[str, Any]], id_field: str = "policy_id") -> "Book":
        """From nested policy records, as ``rater.rate`` takes them."""
        policies = list(policies)
        rows: dict[str, list] = {"policy": policies}
        out = {"policy": _records_table(policies, {e.field for e in plan.entities if e.parent == "policy"})}
        for e in _top_down(plan):
            recs, parent, position = [], [], []
            for p, rec in enumerate(rows[e.parent]):
                kids = _records(rec.get(e.field), e.field)
                recs += kids
                parent += [p] * len(kids)
                position += range(1, len(kids) + 1)
            rows[e.name] = recs
            t = _records_table(recs, {c.field for c in plan.entities if c.parent == e.name})
            t.parent, t.position = np.array(parent, np.int64), np.array(position, np.int64)
            out[e.name] = t
        ids = [p.get(id_field) for p in policies] if any(id_field in p for p in policies) else None
        return cls(plan, out, ids)

    @classmethod
    def from_tables(cls, plan: Plan, tables: Mapping[str, Any], keys: Mapping[str, str]) -> "Book":
        """From one flat table per entity (pandas DataFrames or dicts of columns).

        ``keys`` names each entity's id column. A child table carries its
        parent's id under the same name: ``{"policy": "policy_id", "vehicle":
        "vehicle_id"}`` expects ``policy_id`` in the vehicle table too. An
        entity with no children may leave out its own key.
        """
        cols = {name: {str(c): t[c] for c in (t.columns if hasattr(t, "columns") else t)} for name, t in tables.items()}
        out: dict[str, Records] = {}
        positions: dict[str, dict] = {}
        ids: dict[str, list] = {}
        for name in ("policy", *(e.name for e in _top_down(plan))):
            c = cols.get(name, {})
            n = len(next(iter(c.values()))) if c else 0
            rec = Records(n, {k: Column.of(v) for k, v in c.items()})
            if name in keys and keys[name] in rec.columns:
                ids[name] = rec.columns[keys[name]].values()
                positions[name] = {v: i for i, v in enumerate(ids[name])}
                if len(positions[name]) != n:
                    twice = [k for k, m in Counter(ids[name]).items() if m > 1][:3]
                    raise ValueError(f"{name} ids are not unique, e.g. {twice}")
            if name != "policy":
                parent = plan.entity(name).parent
                link = keys.get(parent)
                if n and (link not in rec.columns or parent not in positions):
                    raise ValueError(f"the {name} table needs its {parent}'s id column ({link!r})")
                own = rec.columns[link].values() if n else []
                lost = [v for v in own if v not in positions[parent]]
                if lost:
                    raise ValueError(f"{len(lost)} {name} rows point to a {parent} that is not in the book, e.g. {lost[:3]}")
                rec.parent = np.array([positions[parent][v] for v in own], np.int64)
                rec.position = _position(rec.parent)
            out[name] = rec
        return cls(plan, out, ids.get("policy"))

    # ---- moving between levels ----
    def up(self, entity: str, ancestor: str) -> np.ndarray:
        """For each ``entity`` row, the row of its ``ancestor``."""
        key = (entity, ancestor)
        if key not in self._up:
            idx, at = np.arange(self.records[entity].n), entity
            while at != ancestor:
                idx, at = self.records[at].parent[idx], self.parents[at]
            self._up[key] = idx
        return self._up[key]

    def down(self, ancestor: str, entity: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(rows of ``entity`` grouped by ancestor, first position, count per ancestor)."""
        key = (ancestor, entity)
        if key not in self._down:
            up = self.up(entity, ancestor)
            count = np.bincount(up, minlength=self.records[ancestor].n)
            self._down[key] = (np.argsort(up, kind="stable"), np.cumsum(count) - count, count)
        return self._down[key]

    def path(self, entity: str, row: int) -> str:
        parts = []
        while entity != "policy":
            r = self.records[entity]
            parts.append(f"{entity}[{int(r.position[row])}]")
            entity, row = self.parents[entity], int(r.parent[row])
        return "/".join(reversed(parts)) or "policy"

    def policy(self, plan: Plan, row: int) -> dict[str, Any]:
        """One policy back as a nested record, for ``rater.rate`` and its worksheet."""
        def record(entity: str, i: int) -> dict[str, Any]:
            rec = {}
            for k, c in self.records[entity].columns.items():
                v = c.take(np.array([i])).values()[0]
                if v is not ABSENT:
                    rec[k] = v
            for e in plan.entities:
                if e.parent == entity:
                    order, first, count = self.down(entity, e.name)
                    rec[e.field] = [record(e.name, int(j)) for j in order[first[i]:first[i] + count[i]]]
            return rec
        return record("policy", row)


def _top_down(plan: Plan) -> list:
    out, known, waiting = [], {"policy"}, list(plan.entities)
    while waiting:
        ready = [e for e in waiting if e.parent in known]
        if not ready:
            raise ValueError(f"entity '{waiting[0].name}' is not below the policy")
        out += ready
        known |= {e.name for e in ready}
        waiting = [e for e in waiting if e not in ready]
    return out


def _position(parent: np.ndarray) -> np.ndarray:
    order = np.argsort(parent, kind="stable")
    count = np.bincount(parent) if len(parent) else np.zeros(0, int)
    first = np.repeat(np.cumsum(count) - count, count)
    out = np.empty(len(parent), np.int64)
    out[order] = np.arange(len(parent)) - first + 1
    return out


def _records_table(recs: Sequence[Mapping[str, Any]], child_fields: set[str]) -> Records:
    flat = [_flatten(r, child_fields) for r in recs]
    names = dict.fromkeys(k for r in flat for k in r)
    return Records(len(recs), {k: Column.of([r.get(k, ABSENT) for r in flat]) for k in names})


def _flatten(rec: Mapping[str, Any], skip: set[str], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in rec.items():
        if not prefix and k in skip:
            continue
        if isinstance(v, Mapping):
            out |= {a: b for a, b in _flatten(v, skip, f"{prefix}{k}.").items() if a not in out}
        elif not isinstance(v, (list, tuple, set)):
            out[f"{prefix}{k}"] = v.item() if hasattr(v, "item") else v
    return out


# ---- evaluation ----------------------------------------------------------------

@dataclass
class View:
    """Rows being evaluated: for each visible entity, nearest first, its row index."""

    n: int
    nodes: tuple[tuple[str, np.ndarray], ...]
    coverage: str | None = None
    subtotals: dict[str, tuple[Column, np.ndarray]] = field(default_factory=dict)  # (value, was it set)

    def take(self, idx: np.ndarray) -> "View":
        return View(len(idx), tuple((e, i[idx]) for e, i in self.nodes), self.coverage,
                    {k: (c.take(idx), ok[idx]) for k, (c, ok) in self.subtotals.items()})

    def index(self, entity: str) -> np.ndarray:
        return next(i for e, i in self.nodes if e == entity)


@dataclass(frozen=True)
class PolicyException:
    row: int  # position of the policy in the book
    policy_id: Any
    where: str
    message: str

    def __str__(self) -> str:
        return f"policy {self.policy_id if self.policy_id is not None else self.row}: {self.where}: {self.message}"


class _Run:
    def __init__(self, plan: Plan, book: Book) -> None:
        self.plan, self.book = plan, book
        self.tables = {t.name: t for t in plan.tables}
        self.results: dict[str, dict[tuple[str, str | None], Column]] = {e: {} for e in book.records}
        self.links: dict[str, dict[str, np.ndarray]] = {e: {} for e in book.records}
        self.link_target: dict[tuple[str, str], str] = {}
        self.bad = np.zeros(len(book), bool)
        self.exceptions: list[PolicyException] = []
        self.where: Callable[[View, int], str] = lambda v, i: ""

    def fail(self, v: View, rows: np.ndarray, message: str | Callable[[int], str]) -> None:
        """Record the first failure of each policy not already on the list."""
        rows = np.flatnonzero(rows) if rows.dtype == bool else rows
        pol = v.index("policy")[rows]
        fresh = ~self.bad[pol]
        _, first = np.unique(pol[fresh], return_index=True)
        for i in rows[fresh][first].tolist():
            p = int(v.index("policy")[i])
            self.exceptions.append(PolicyException(
                p, self.book.ids[p] if self.book.ids else None, self.where(v, i), message if isinstance(message, str) else message(i)))
        self.bad[pol] = True

    # ---- expressions ----
    def value(self, e: Expr, v: View) -> Column:
        if isinstance(e, Const):
            return Column.constant(e.value, v.n)
        if isinstance(e, Attr):
            return self.attribute(e, v)
        if isinstance(e, Look):
            t = self.tables[e.table]
            keys = e.keys if e.keys is not None else tuple(k.expr for k in t.keys)
            return self.by_combination(v, t.value, [self.value(k, v) for k in keys])
        if isinstance(e, Ref):
            return self.reference(e, v)
        if isinstance(e, Fn):
            return self.function(e, v)
        if isinstance(e, Agg):
            return self.aggregate(e, v)
        if isinstance(e, IsLinked):
            me, mine = v.nodes[0]
            for ent, idx in v.nodes[1:]:
                if e.link in self.links[ent]:
                    same = self.link_target[ent, e.link] == me
                    return Column(self.links[ent][e.link][idx] == mine if same else np.zeros(v.n, bool))
            raise RatingError(f"no link called '{e.link}' here")
        raise TypeError(e)

    def by_combination(self, v: View, f: Callable[..., Any], cols: Sequence[Column]) -> Column:
        """Apply ``f`` once per distinct combination of values and spread the answers over the rows."""
        coded = [c.coded() for c in cols]
        combo, size = np.zeros(v.n, np.int64), 1
        for codes, distinct in coded:
            combo, size = combo * max(len(distinct), 1) + codes, size * max(len(distinct), 1)
            if size > 2 ** 40:  # squeeze before the numbers get too big
                u, combo = np.unique(combo, return_inverse=True)
                size = len(u)
        if size <= 4 * v.n + 1000:
            first = np.full(size, -1, np.int64)
            first[combo[::-1]] = np.arange(v.n)[::-1]
            used = np.flatnonzero(first >= 0)
            rank = np.empty(size, np.int64)
            rank[used] = np.arange(len(used))
            codes, sample = rank[combo], first[used]
        else:
            _, sample, codes = np.unique(combo, return_index=True, return_inverse=True)
        out, errors = [], {}
        for k, i in enumerate(sample.tolist()):
            args = [d[c[i]] for c, d in coded]
            if any(a is FAILED or (isinstance(a, float) and a != a) for a in args):
                out.append(FAILED)
                continue
            try:
                out.append(f(*args))
            except (TableError, TypeError) as err:
                out.append(FAILED)
                errors[k] = str(err)
        if errors:
            self.fail(v, np.isin(codes, list(errors)), lambda i: errors[int(codes[i])])
        return Column(codes=codes, distinct=out)

    def attribute(self, e: Attr, v: View) -> Column:
        name = e.name
        if name == "coverage":
            if v.coverage is None:
                raise RatingError("no coverage is being rated here")
            return Column.constant(v.coverage, v.n)
        if "{coverage}" in name:
            name = name.replace("{coverage}", str(v.coverage))
        found: Column | None = None
        for ent, idx in v.nodes:
            col = self.book.records[ent].columns.get(name)
            if col is None:
                continue
            col = col.take(idx)
            found = col if found is None else _fill(found, col)
            if found.matches(lambda x: x is ABSENT) is None:
                break
        if found is None and "." in name:
            head, rest = name.split(".", 1)
            for ent, idx in v.nodes:
                if head in self.links[ent]:
                    to = self.links[ent][head][idx]
                    col = self.book.records[self.link_target[ent, head]].columns.get(rest)
                    if col is not None:
                        col = col.take(np.maximum(to, 0)) if len(col) else Column.constant(None, v.n)
                        found = _put(col, to < 0, None) if (to < 0).any() else col
                    break
        if found is None:
            found = Column.constant(None, v.n)
        blank = found.matches(lambda x: x is ABSENT or is_blank(x))
        if blank is not None:
            if e.default is None:
                self.fail(v, blank, f"field '{name}' is missing")
            found = _put(found, blank, FAILED if e.default is None else e.default)
        return found

    def reference(self, e: Ref, v: View) -> Column:
        if e.name in v.subtotals:
            col, ok = v.subtotals[e.name]
            if ok.all():
                return col
            self.fail(v, ~ok, f"'{e.name}' has no result here")
            return _put(col, ~ok, FAILED)
        name, nodes = e.name, v.nodes
        cov = e.coverage if e.coverage is not None else v.coverage
        covs = (cov, None) if e.coverage is None else (cov,)
        gone = None
        if "." in name and not any((name, c) in self.results[ent] for ent, _ in nodes for c in covs):
            link, name = name.split(".", 1)
            ent, idx = next((ent, idx) for ent, idx in nodes if link in self.links[ent])
            to, target = self.links[ent][link][idx], self.link_target[ent, link]
            gone = to < 0
            if gone.any():
                self.fail(v, gone, f"nothing is linked as '{link}'")
            if not self.book.records[target].n:
                return Column.constant(FAILED, v.n)
            to = np.maximum(to, 0)
            nodes = tuple((a, self.book.up(target, a)[to]) for a in self.plan.chain(target))
        for ent, idx in nodes:
            for c in covs:
                if (name, c) in self.results[ent]:
                    col = self.results[ent][name, c].take(idx)
                    return col if gone is None or not gone.any() else _put(col, gone, FAILED)
        raise RatingError(f"'{name}' has no result here" + (f" for coverage {cov}" if cov else ""))

    def function(self, e: Fn, v: View) -> Column:
        op, a = e.op, e.args
        if op == "if":
            test = self.value(a[0], v).truth()
            if test.all():
                return self.value(a[1], v)
            if not test.any():
                return self.value(a[2], v)
            yes, no = np.flatnonzero(test), np.flatnonzero(~test)
            return _join(v.n, [(yes, self.value(a[1], v.take(yes))), (no, self.value(a[2], v.take(no)))])
        if op in ("and", "or"):
            out = np.full(v.n, op == "and")
            open_ = np.arange(v.n)  # rows not yet decided
            for x in a:
                t = self.value(x, v if len(open_) == v.n else v.take(open_)).truth()
                out[open_] = t
                open_ = open_[t if op == "and" else ~t]
                if not len(open_):
                    break
            return Column(out)
        if op == "present":
            return Column(self.present(a[0], v))
        if op == "not":
            return Column(~self.value(a[0], v).truth())
        cols = [self.value(x, v) for x in a]
        if op in ("eq", "ne", "in"):
            same = self.by_combination(v, {"eq": lambda x, y: x == y, "ne": lambda x, y: x != y,
                                           "in": lambda x, *o: x in o}[op], cols)
            return same
        nums = [self.numbers(c, v, op) for c in cols]
        if op in ("lt", "le", "gt", "ge"):
            f = {"lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal}[op]
            return Column(f(*nums))
        if op == "round":
            d = {int(x) for x in np.unique(nums[1][~np.isnan(nums[1])]).tolist()}
            out = np.full(v.n, np.nan)
            for places in d:
                at = nums[1].astype(float) == places
                out[at] = round_column(nums[0][at], Rounding(places))
            return Column(out)
        out = nums[0]
        with np.errstate(all="ignore"):
            if op in ("abs", "floor", "ceil", "ln", "exp"):
                out = {"abs": np.abs, "floor": np.floor, "ceil": np.ceil, "ln": np.log, "exp": np.exp}[op](out)
            for x in nums[1:]:
                out = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide, "pow": np.power,
                       "min": np.minimum, "max": np.maximum}[op](out, x)
        wrong = ~np.isfinite(out)
        for x in nums:
            wrong &= ~np.isnan(x)
        if wrong.any():
            self.fail(v, wrong, lambda i: f"cannot {op} {', '.join(repr(float(x[i])) for x in nums)}")
            out = np.where(wrong, np.nan, out)
        return Column(out)

    def present(self, e: Expr, v: View) -> np.ndarray:
        """Try the expression without recording a missing field as an exception."""
        if not isinstance(e, Attr):
            raise RatingError("'present' works on a field")
        probe = _Run(self.plan, self.book)
        probe.results, probe.links, probe.link_target = self.results, self.links, self.link_target
        col = probe.attribute(Attr(e.name), v)
        gone = col.matches(lambda x: x is FAILED or is_blank(x))
        return np.ones(v.n, bool) if gone is None else ~gone

    def numbers(self, c: Column, v: View, op: str) -> np.ndarray:
        x, bad = c.numbers()
        if bad is not None and bad.any():
            codes, distinct = c.coded()
            self.fail(v, bad, lambda i: f"cannot {op} {distinct[codes[i]]!r}")
        return x

    def aggregate(self, e: Agg, v: View) -> Column:
        if e.over == "coverage":
            nc = len(self.plan.coverages)
            rows = np.tile(np.arange(v.n), nc)
            keep, vals = [], []
            for c in self.plan.coverages:
                w = View(v.n, v.nodes, c, v.subtotals)
                ok = np.ones(v.n, bool) if e.where is None else self.value(e.where, w).truth()
                keep.append(ok)
                if e.op == "count":
                    vals.append(np.ones(v.n))
                elif ok.all():
                    vals.append(self._agg_values(e, w))
                else:
                    x = np.full(v.n, np.nan)
                    at = np.flatnonzero(ok)
                    if len(at):
                        x[at] = self._agg_values(e, w.take(at))
                    vals.append(x)
            ok = np.concatenate(keep)
            rows, x = rows[ok], np.concatenate(vals)[ok]
        else:
            above = self.plan.chain(e.over)[1:]
            holder = next((ent for ent, _ in v.nodes if ent in above), None)
            if holder is None:
                raise RatingError(f"no '{e.over}' records below this one")
            order, first, count = self.book.down(holder, e.over)
            at = v.index(holder)
            rows, kids = _spread(at, order, first, count)
            between = (e.over, *above[:above.index(holder)])
            w = View(len(rows), (*((b, self.book.up(e.over, b)[kids]) for b in between),
                                 *((ent, idx[rows]) for ent, idx in v.nodes)), v.coverage,
                     {k: (c.take(rows), ok[rows]) for k, (c, ok) in v.subtotals.items()})
            if e.where is not None:
                ok = np.flatnonzero(self.value(e.where, w).truth())
                w, rows = w.take(ok), rows[ok]
            x = np.ones(len(rows)) if e.op == "count" else self._agg_values(e, w)
        return self._reduce(e, v, rows, x)

    def _agg_values(self, e: Agg, w: View) -> np.ndarray:
        c = self.value(e.value, w)
        return c.truth().astype(float) if e.op in ("any", "all") else self.numbers(c, w, f"take the {e.op} of")

    def _reduce(self, e: Agg, v: View, rows: np.ndarray, x: np.ndarray) -> Column:
        count = np.bincount(rows, minlength=v.n)
        if e.op == "count":
            return Column(count)
        if e.op in ("sum", "mean", "any", "all"):
            total = np.bincount(rows, weights=x, minlength=v.n)
            if e.op == "any":
                out = total > 0
            elif e.op == "all":
                out = total == count
            else:
                with np.errstate(all="ignore"):
                    out = total if e.op == "sum" else total / count
        else:
            f, start = {"product": (np.multiply, 1.0), "min": (np.minimum, np.inf), "max": (np.maximum, -np.inf)}[e.op]
            out = np.full(v.n, start)
            f.at(out, rows, x)
        none = count == 0
        if none.any():
            empty = e.empty if e.empty is not None else EMPTY.get(e.op)
            if empty is None:
                self.fail(v, none, f"{e.op} over no {e.over} records")
            out = np.where(none, np.nan if empty is None else empty, out)
        return Column(out)

    # ---- the plan's items ----
    def calculation(self, calc: Calculation) -> None:
        n = self.book.records[calc.level].n
        nodes = tuple((a, self.book.up(calc.level, a)) for a in self.plan.chain(calc.level))
        for cov in self.plan.coverages if calc.by_coverage else (None,):
            v = View(n, nodes, cov)
            label = f"{calc.name}" + (f" ({cov})" if cov else "")
            self.where = lambda w, i, label=label: f"{self.book.path(calc.level, int(w.index(calc.level)[i]))}, {label}"
            rows = np.arange(n)
            if calc.when is not None:
                rows = np.flatnonzero(self.value(calc.when, v).truth())
            if len(rows) == n:
                out = self.steps(calc, v, label)
            else:
                out = _join(n, [(rows, self.steps(calc, v.take(rows), label)),
                                (np.setdiff1d(np.arange(n), rows, assume_unique=True), None)], calc.otherwise)
            self.results[calc.level][calc.name, cov] = out

    def steps(self, calc: Calculation, v: View, label: str) -> Column:
        run: Column = Column.constant(FAILED, v.n)
        ready = np.zeros(v.n, bool)
        level = calc.level
        for st in calc.steps:
            if st.coverages is not None and v.coverage not in st.coverages:
                continue
            self.where = lambda w, i, st=st: f"{self.book.path(level, int(w.index(level)[i]))}, {label}, {st.label}"
            rows = np.arange(v.n)
            if st.when is not None:
                rows = np.flatnonzero(self.value(st.when, v).truth())
                if not len(rows):
                    continue
            every = len(rows) == v.n
            w = v if every else v.take(rows)
            col = self.value(st.value, w)
            if st.value_round is not None:
                col = Column(round_column(self.numbers(col, w, "round"), st.value_round))
            if st.op != "set":
                cur = run if every else run.take(rows)
                if not ready[rows].all():
                    self.fail(w, ~ready[rows], "nothing has been set yet")
                a, b = self.numbers(cur, w, st.op), self.numbers(col, w, st.op)
                with np.errstate(all="ignore"):
                    x = _STEPS[st.op](a, b)
                if st.op == "divide" and (b == 0).any():
                    self.fail(w, b == 0, "cannot divide by 0")
                    x = np.where(b == 0, np.nan, x)
                col = Column(x)
            if st.round is not None:
                col = Column(round_column(self.numbers(col, w, "round"), st.round))
            run = col if every else _join(v.n, [(rows, col), (np.setdiff1d(np.arange(v.n), rows, assume_unique=True), run)],
                                          keep=True)
            ready[rows] = True
            if st.save_as:
                if every:
                    v.subtotals[st.save_as] = (col, np.ones(v.n, bool))
                else:
                    ok = np.zeros(v.n, bool)
                    old = v.subtotals.get(st.save_as)
                    if old is not None:
                        ok |= old[1]
                    ok[rows] = True
                    v.subtotals[st.save_as] = (run if old is None else _overlay(old[0], rows, col), ok)
        if not ready.all():
            self.where = lambda w, i: f"{self.book.path(level, int(w.index(level)[i]))}, {label}"
            self.fail(v, ~ready, "no step applied, so there is no result")
        return run

    def assignment(self, a: Assignment) -> None:
        n = self.book.records[a.level].n
        chain = self.plan.chain(a.level)
        holder = next((e for e in chain if e == self.plan.entity(a.choose).parent), None)
        if holder is None:
            raise RatingError(f"no '{a.choose}' records above or beside {a.level}")
        order, first, count = self.book.down(holder, a.choose)
        targets, cands = _spread(self.book.up(a.level, holder), order, first, count)
        mine = tuple((e, self.book.up(a.choose, e)[cands]) for e in self.plan.chain(a.choose) if e not in chain)
        v = View(len(targets), (*mine, *((e, self.book.up(a.level, e)[targets]) for e in chain)))
        self.where = lambda w, i: (f"{self.book.path(a.level, int(w.index(a.level)[i]))}, choosing {a.link}, "
                                   f"{self.book.path(a.choose, int(w.index(a.choose)[i]))}")
        if a.eligible is not None:
            ok = np.flatnonzero(self.value(a.eligible, v).truth())
            v, targets, cands = v.take(ok), targets[ok], cands[ok]
        score = self.value(a.score, v)
        out = np.full(n, -1, np.int64)
        if a.method == "given":
            pick = score.truth()
            hits = np.bincount(targets[pick], minlength=n)
            out[targets[pick]] = cands[pick]
            if (hits != 1).any():
                w = View(n, tuple((e, self.book.up(a.level, e)) for e in chain))
                self.where = lambda w, i: f"{self.book.path(a.level, int(w.index(a.level)[i]))}, {a.link}"
                self.fail(w, hits != 1, lambda i: f"{int(hits[i])} {a.choose} records match, expected one")
        else:
            s = self.numbers(score, v, "rank")
            # pairs are generated in list order, so a stable sort sends ties to the earlier record
            best = np.lexsort((np.arange(len(s)), -s, targets))
            t = targets[best]
            lead = best[np.r_[True, t[1:] != t[:-1]]] if len(t) else best
            top = np.full(n, -1, np.int64)
            top[targets[lead]] = cands[lead]
            if a.method == "highest_each":
                out = top
            else:
                group = self.book.records[a.level].parent if a.level != "policy" else np.arange(n)
                used: set[int] = set()
                for i in np.lexsort((np.arange(len(s)), targets, -s, group[targets])).tolist():
                    ti, ci, g = int(targets[i]), int(cands[i]), int(group[targets[i]])
                    if out[ti] < 0 and (g, ci) not in used:
                        out[ti] = ci
                        used.add((g, ci))
                if a.leftover == "reuse":
                    out = np.where(out < 0, top, out)
        self.links[a.level][a.link] = out
        self.link_target[a.level, a.link] = a.choose


_STEPS = {"multiply": np.multiply, "add": np.add, "subtract": np.subtract, "divide": np.divide,
          "at_least": np.maximum, "at_most": np.minimum}


def _spread(at: np.ndarray, order: np.ndarray, first: np.ndarray, count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs (row, child) for every child of the holder each row sits on."""
    c = count[at]
    rows = np.repeat(np.arange(len(at)), c)
    offset = np.arange(len(rows)) - np.repeat(np.cumsum(c) - c, c)
    return rows, order[np.repeat(first[at], c) + offset]


def _put(col: Column, rows: np.ndarray, value: Any) -> Column:
    """The column with ``value`` on the rows where the mask is true."""
    if col._array is not None and (value is FAILED or isinstance(value, (int, float)) and not isinstance(value, bool)):
        return Column(np.where(rows, np.nan if value is FAILED else float(value), col._array.astype(float)))
    codes, distinct = col.coded()
    return Column(codes=np.where(rows, len(distinct), codes), distinct=[*distinct, value])


def _fill(a: Column, b: Column) -> Column:
    """``a``, with ``b`` on the rows where ``a`` is absent."""
    gone = a.matches(lambda x: x is ABSENT)
    return _overlay(a, np.flatnonzero(gone), b.take(np.flatnonzero(gone)))


def _overlay(base: Column, rows: np.ndarray, new: Column) -> Column:
    if base._array is not None and new._array is not None and base._array.dtype == new._array.dtype:
        out = base._array.copy()
        out[rows] = new._array
        return Column(out)
    ca, da = base.coded()
    cb, db = new.coded()
    codes = ca.copy()
    codes[rows] = cb + len(da)
    return Column(codes=codes, distinct=[*da, *db])


def _join(n: int, parts: Sequence[tuple[np.ndarray, Column | None]], otherwise: Any = 0.0, keep: bool = False) -> Column:
    """One column from pieces: (rows, their values). ``None`` means ``otherwise``.
    With ``keep`` the last piece is full length and holds values for its rows."""
    if all(c is None or c._array is not None for _, c in parts) and not isinstance(otherwise, (str, bool)):
        kinds = {c._array.dtype.kind for _, c in parts if c is not None}
        out = np.full(n, float(otherwise) if otherwise is not None else np.nan)
        for rows, c in parts:
            if c is not None and len(rows):
                out[rows] = c._array[rows] if keep and len(c) == n else c._array
        return Column(out.astype(bool)) if kinds == {"b"} and all(c is not None for _, c in parts) else Column(out)
    out_codes, distinct = np.zeros(n, np.int64), []
    for rows, c in parts:
        codes, d = (np.zeros(len(rows), np.int64), [otherwise]) if c is None else c.coded()
        out_codes[rows] = (codes[rows] if c is not None and keep and len(codes) == n else codes) + len(distinct)
        distinct += d
    return Column(codes=out_codes, distinct=distinct)


def round_column(x: np.ndarray, r: Rounding) -> np.ndarray:
    """``rater.apply_rounding`` on an array, with the same answer in every case.

    The array arithmetic is only trusted away from the point where rounding
    changes direction; the few values close to it go through the exact rule.
    """
    unit = r.increment if r.increment is not None else 10.0 ** -r.decimals
    y = np.abs(x / unit if r.increment is not None or r.decimals < 0 else x * 10.0 ** r.decimals)
    if r.mode in ("half_up", "half_even"):
        n = np.floor(y + 0.5)
        near = np.abs(y - np.floor(y) - 0.5) < 1e-5
        n = np.copysign(n, x)
    else:
        signed = np.copysign(y, x)
        n = np.ceil(signed) if r.mode == "up" else np.floor(signed)
        near = np.abs(y - np.round(y)) < 1e-5
    out = n / 10.0 ** r.decimals if r.increment is None and r.decimals >= 0 else np.round(n * unit, 12)
    near |= (y > 1e9) & np.isfinite(y)
    at = np.flatnonzero(near)
    if len(at):
        u, back = np.unique(x[at], return_inverse=True)
        out[at] = np.array([apply_rounding(a, r) for a in u.tolist()])[back]
    return out


# ---- results -------------------------------------------------------------------

@dataclass(frozen=True)
class RatedBook:
    plan: Plan
    book: Book
    premium: np.ndarray  # per policy; NaN where the policy is on the exceptions list
    coverage_premium: Mapping[str, np.ndarray]  # per policy, by coverage
    exceptions: tuple[PolicyException, ...]
    ok: np.ndarray  # policies that were priced
    carry_forward: Mapping[str, list] = field(default_factory=dict)  # per policy, for the next renewal
    _run: _Run = field(repr=False, compare=False, default=None)

    @property
    def total(self) -> float:
        return math.fsum(self.premium[self.ok].tolist())

    def coverage_totals(self) -> dict[str, float]:
        return {c: math.fsum(x[self.ok].tolist()) for c, x in self.coverage_premium.items()}

    def result(self, calculation: str, coverage: str | None = None) -> list:
        """A calculation's result on every record of its level, in book order."""
        level = next(c.level for c in self.plan.calculations if isinstance(c, Calculation) and c.name == calculation)
        return [None if x is FAILED or is_blank(x) else x
                for x in self._run.results[level][calculation, coverage].values()]

    def exception_summary(self) -> list[tuple[str, int]]:
        """(what went wrong, how many policies), most common first."""
        return Counter(f"{e.where.split(', ', 1)[-1]}: {e.message}" for e in self.exceptions).most_common()

    def explain(self, row: int) -> Rated:
        """The full worksheet of one policy, from the single-policy rater."""
        return rate(self.plan, self.book.policy(self.plan, row))


def rate_book(plan: Plan, book: Book | Iterable[Mapping[str, Any]]) -> RatedBook:
    """Price every policy. Policies that cannot be priced are listed, not raised.

    A mistake in the plan itself (an unknown table, a result used before it is
    calculated) is raised, since it would fail every policy.
    """
    if not isinstance(book, Book):
        book = Book.from_policies(plan, book)
    wrong = plan.problems()
    if wrong:
        raise ValueError("the plan has problems: " + "; ".join(wrong[:5]))
    run = _Run(plan, book)
    for item in plan.calculations:
        run.assignment(item) if isinstance(item, Assignment) else run.calculation(item)
    root = View(len(book), (("policy", np.arange(len(book))),))
    run.where = lambda v, i: "policy, kept for renewal"
    carry = {k: run.value(e, root).values() for k, e in plan.carry_forward}
    premium = run.results["policy"][plan.premium, None].numbers()[0].astype(float).copy()
    odd = np.isnan(premium) & ~run.bad
    if odd.any():  # a premium that is text, not a number
        run.where = lambda v, i: "policy"
        run.fail(root, odd, "the premium is not a number")
    premium[run.bad] = np.nan
    by_cov: dict[str, np.ndarray] = {}
    if plan.coverage_premium is not None:
        level = next(c.level for c in plan.calculations if isinstance(c, Calculation) and c.name == plan.coverage_premium)
        up = book.up(level, "policy")
        for c in plan.coverages:
            x = run.results[level][plan.coverage_premium, c].numbers()[0]
            by_cov[c] = np.where(run.bad, np.nan, np.bincount(up, weights=x, minlength=len(book)))
    return RatedBook(plan, book, premium, by_cov, tuple(sorted(run.exceptions, key=lambda e: e.row)), ~run.bad, carry, run)
