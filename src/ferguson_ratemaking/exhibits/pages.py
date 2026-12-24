"""Current and proposed rate pages, with every change marked.

One page per rating table, straight from the rating plan, so the filed manual
cannot drift from the plan that was tested. ``plan_from_pages`` goes the other
way: it rebuilds a plan from the pages, which proves the pages carry the rates
that were priced.

Marks follow common manual practice: (I) increase, (R) reduction, (N) new,
(D) deleted, (C) other change.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

from ..plan.model import Assignment, Plan
from ..plan.tables import Table
from .consistency import Mismatch
from .sheet import Column, Exhibit, exhibit


def cell_name(cells: tuple) -> str:
    return " / ".join(str(c) for c in cells)


def rate_fact(table: str, cells: tuple) -> str:
    return f"rate/{table}/{cell_name(cells)}"


def _mark(old: Any, new: Any) -> str:
    if old is None:
        return "(N)"
    if new is None:
        return "(D)"
    if old == new:
        return ""
    if isinstance(old, (int, float)) and isinstance(new, (int, float)) and not isinstance(old, bool):
        return "(I)" if new > old else "(R)"
    return "(C)"


def _places(*tables: Table | None) -> int:
    """Enough decimals to print every value exactly: rate pages do not round."""
    most = 0
    for t in tables:
        for _, v in t.rows if t is not None else ():
            if isinstance(v, float) and not v.is_integer():
                most = max(most, next((d for d in range(1, 12) if abs(round(v, d) - v) < 1e-12), 12))
        most = max(most, (t.decimals or 0) if t is not None else 0)
    return most


@dataclass(frozen=True)
class RatePage:
    table: str
    page: Exhibit
    increases: int
    reductions: int
    new: int
    deleted: int
    other: int

    @property
    def changed(self) -> bool:
        return any((self.increases, self.reductions, self.new, self.deleted, self.other))


def rate_page(current: Table | None, proposed: Table | None) -> RatePage:
    t = proposed if proposed is not None else current
    if t is None:
        raise ValueError("there is no table to show")
    if current is not None and proposed is not None and len(current.keys) != len(proposed.keys):
        # a different layout: the old table is gone and a new one takes its place
        old, new = dict(), dict(proposed.rows)
    else:
        old, new = dict(current.rows) if current else {}, dict(proposed.rows) if proposed else {}
    order = list(new) + [c for c in old if c not in new]
    money = proposed is not None and any(isinstance(v, (int, float)) and abs(v) >= 20 for v in new.values())
    text = any(isinstance(v, str) for v in (*old.values(), *new.values()))
    places = _places(current, proposed)
    style = "text" if text else "money" if money else "factor"
    cols = [Column("_cell", "Applies to", "text"), Column("current", "Current", style, places), Column("proposed", "Proposed", style, places),
            Column("change", "Change", "percent", 1), Column("mark", "", "text")]
    rows = []
    for c in order:
        a, b = old.get(c), new.get(c)
        number = isinstance(a, (int, float)) and isinstance(b, (int, float)) and a
        rows.append({"_cell": cell_name(c), "current": a, "proposed": b, "change": b / a - 1 if number and a != b else None, "mark": _mark(a, b)})
    notes = [f"{' / '.join(k.name for k in t.keys)}"] if t.keys else []
    notes += [n for n in (_rule(t),) if n]
    if current is not None and proposed is not None and _rule(current) != _rule(proposed):
        notes.append(f"(C) Previously: {_rule(current) or 'no such rule'}")
    e = exhibit(f"Rate page: {t.name}", t.name, cols, rows, footnotes=notes, facts={"proposed": f"rate/{t.name}/{{}}", "current": f"current rate/{t.name}/{{}}"})
    marks = [r["mark"] for r in rows]
    return RatePage(t.name, e, marks.count("(I)"), marks.count("(R)"), marks.count("(N)"), marks.count("(D)"), marks.count("(C)"))


def _rule(t: Table) -> str:
    """How the table is read, where that is more than looking up a row."""
    out = []
    if any(k.kind == "interpolate" for k in t.keys):
        out.append("values between rows are interpolated" + (f" and rounded to {t.interpolation_decimals} places" if t.interpolation_decimals is not None else ""))
    if t.beyond is not None:
        out.append(f"past the last row, add {t.beyond[1]:g} for each {t.beyond[0]:g}")
    for who, (each, add) in t.beyond_by:
        out.append(f"past the last row for {who}, add {add:g} for each {each:g}")
    if t.default is not None:
        out.append(f"all others: {t.default}")
    return "; ".join(out)


@dataclass(frozen=True)
class RateManual:
    pages: tuple[RatePage, ...]
    rule_changes: tuple[str, ...]  # changes to the calculation itself, in words

    @property
    def changed(self) -> tuple[RatePage, ...]:
        return tuple(p for p in self.pages if p.changed)

    def page(self, table: str) -> RatePage:
        return next(p for p in self.pages if p.table == table)


def rate_manual(current: Plan, proposed: Plan) -> RateManual:
    old, new = {t.name: t for t in current.tables}, {t.name: t for t in proposed.tables}
    names = list(new) + [n for n in old if n not in new]
    return RateManual(tuple(rate_page(old.get(n), new.get(n)) for n in names), tuple(rule_changes(current, proposed)))


def rule_changes(current: Plan, proposed: Plan) -> list[str]:
    """What changed in the rating algorithm, apart from table values."""
    out = []
    a = {(c.link if isinstance(c, Assignment) else c.name): c for c in current.calculations}
    b = {(c.link if isinstance(c, Assignment) else c.name): c for c in proposed.calculations}
    out += [f"'{n}' is new" for n in b if n not in a] + [f"'{n}' is removed" for n in a if n not in b]
    if [n for n in a if n in b] != [n for n in b if n in a]:
        out.append("the calculations run in a different order")
    for n in (n for n in b if n in a and a[n] != b[n]):
        x, y = a[n], b[n]
        if isinstance(x, Assignment) or isinstance(y, Assignment):
            out.append(f"the assignment rule '{n}' changed")
            continue
        before = len(out)
        xs, ys = {s.label: s for s in x.steps}, {s.label: s for s in y.steps}
        out += [f"{n}: step '{l}' is new" for l in ys if l not in xs] + [f"{n}: step '{l}' is removed" for l in xs if l not in ys]
        for l in ys:
            if l in xs and xs[l] != ys[l]:
                what = [f.name for f in fields(xs[l]) if getattr(xs[l], f.name) != getattr(ys[l], f.name)]
                out.append(f"{n}: step '{l}' changed ({', '.join({'op': 'operation', 'when': 'condition', 'value_round': 'rounding of the value', 'round': 'rounding'}.get(w, w) for w in what)})")
        if [l for l in xs if l in ys] != [l for l in ys if l in xs]:
            out.append(f"{n}: the steps run in a different order")
        if len(out) == before:
            out.append(f"{n}: when or where it applies changed")
    for f, label in (("coverages", "the coverages"), ("entities", "the records in a policy"), ("premium", "the premium calculation"),
                     ("coverage_premium", "the premium by coverage"), ("carry_forward", "what is kept for renewal")):
        if getattr(current, f) != getattr(proposed, f):
            out.append(f"{label} changed")
    return out


def plan_from_pages(plan: Plan, manual: RateManual) -> Plan:
    """The plan with every rate read back from the proposed pages, as printed."""
    out = plan
    for t in plan.tables:
        page = manual.page(t.name).page
        printed = {r["_cell"]: page.cell(i, "proposed") for i, r in enumerate(page.rows) if r.get("proposed") is not None}
        missing = [cell_name(c) for c, _ in t.rows if cell_name(c) not in printed]
        if missing:
            raise ValueError(f"the page '{t.name}' does not show {missing[0]}")
        out = out.with_table(t.map_values(lambda c, v: v if isinstance(v, bool) else type(v)(printed[cell_name(c)]) if isinstance(v, (int, float)) else printed[cell_name(c)]))
    return out


def check_pages(plan: Plan, manual: RateManual) -> list[Mismatch]:
    """Every printed rate against the plan that was priced, and every row present."""
    out = []
    priced = {t.name: t for t in plan.tables}
    for p in manual.pages:
        t = priced.pop(p.table, None)
        rows = dict((cell_name(c), v) for c, v in t.rows) if t is not None else {}
        for i, r in enumerate(p.page.rows):
            shown = p.page.cell(i, "proposed")
            want = rows.pop(r["_cell"], None)
            if shown != want and not (isinstance(want, (int, float)) and isinstance(shown, (int, float)) and abs(shown - want) < 1e-9):
                out.append(Mismatch("rate pages", rate_fact(p.table, (r["_cell"],)), f"the page shows {shown}", f"the plan has {want}"))
        out += [Mismatch("rate pages", rate_fact(p.table, (c,)), "the page has no such row", f"the plan has {v}") for c, v in rows.items()]
    out += [Mismatch("rate pages", n, "there is no page", "the plan has the table") for n in priced]
    return out


def with_page(manual: RateManual, table: str, page: Exhibit) -> RateManual:
    return replace(manual, pages=tuple(replace(p, page=page) if p.table == table else p for p in manual.pages))
