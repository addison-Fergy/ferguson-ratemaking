"""Turn a version 1 ``RatingPlan`` into a version 2 ``Plan`` with the same premiums."""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping

from ..textbook import rating_plan as v1
from .expressions import Agg, Attr, Const, Expr, Look, Ref, greatest, least, round_to
from .model import Calculation, Entity, Plan, Rounding, Step
from .tables import Key, Table


class _Builder:
    def __init__(self) -> None:
        self.tables: dict[str, Table] = {}
        self.entities: dict[str, Entity] = {}
        self.base_tables: list[str] = []

    def add_base(self, table: Table, coverages: tuple[str, ...] | None) -> str:
        """Base rates get a coverage key, so a solve can move one coverage alone."""
        if coverages:
            table = replace(table, keys=(Key("coverage"), *table.keys),
                            rows=tuple(((coverages[0], *c), v) for c, v in table.rows))
        name = self.add(table)
        if name not in self.base_tables:
            self.base_tables.append(name)
        return name

    def add(self, table: Table) -> str:
        name, n = table.name, 2
        while name in self.tables and self.tables[name] != replace(table, name=name):
            name, n = f"{table.name} ({n})", n + 1
        self.tables[name] = replace(table, name=name)
        return name

    def source(self, src: v1.Source, base: bool = False, coverages: tuple[str, ...] | None = None) -> Expr:
        if isinstance(src, v1.Attribute):
            return Attr(src.key, src.default)
        if isinstance(src, v1.Constant):
            t = Table.of(src.name, [], {(): src.value})
        elif isinstance(src, v1.Lookup):
            rows = tuple((k if len(src.keys) > 1 else (k,), v) for k, v in src.table.items())
            t = Table(src.name, tuple(Key(k) for k in src.keys), rows, default=src.default)
        elif isinstance(src, v1.Interpolated):
            t = Table(src.name, (Key(src.key, "interpolate"),), tuple(((x,), y) for x, y in src.points),
                      beyond=src.beyond, interpolation_decimals=src.decimals)
        else:
            raise TypeError(f"{v1._name(src)} is a Python function, which a plan cannot store as data")
        return Look(self.add_base(t, coverages) if base else self.add(t))

    def child(self, field: str) -> str:
        self.entities[field] = Entity(field, field)
        return field

    def steps(self, plan: v1.RatingPlan, coverages: tuple[str, ...] | None = None) -> list[Step]:
        rnd = None if plan.step_decimals is None else Rounding(plan.step_decimals)
        out: list[Step] = []
        for st in plan.steps:
            if isinstance(st, v1.Base):
                op, value = "set", self.source(st.source, True, coverages)
            elif isinstance(st, v1.ClassRated):
                rates = self.add_base(Table.of(f"{st.name} rates", Key("class", source=Attr("_key")), dict(st.rates)),
                                      coverages)
                each = Look(rates) * Attr("_value") / st.per
                if plan.step_decimals is not None:
                    each = round_to(each, plan.step_decimals)
                op, value = "set", Agg("sum", self.child(st.exposures_key), each)
            elif isinstance(st, v1.Multiply):
                op, value = "multiply", self.source(st.source)
            elif isinstance(st, v1.OneMinus):
                total = self.source(st.sources[0])
                for s in st.sources[1:]:
                    total = total + self.source(s)
                op, value = "multiply", 1.0 - (total if st.max_total is None else least(total, st.max_total))
            elif isinstance(st, v1.ScheduleMod):
                total = Agg("sum", self.child(st.key), Attr("_value"))
                op, value = "multiply", 1.0 + greatest(-st.max_abs, least(st.max_abs, total))
            elif isinstance(st, v1.Add):
                op, value = "add", self.source(st.source)
            else:
                op, value = "at_least", self.source(st.source)
            out.append(Step(st.name or v1._name(st.source), op, value, coverages=coverages, round=rnd))
        if plan.final_decimals is not None:
            out.append(Step("final rounding", "add", Const(0.0), coverages=coverages, round=Rounding(plan.final_decimals)))
        return out


def from_v1(plan: v1.RatingPlan | Mapping[str, v1.RatingPlan], name: str | None = None) -> Plan:
    """Same premiums, new format. A mapping (one plan per coverage) becomes one plan
    that rates every coverage and adds them, as ``rating_plan.rate_book`` does."""
    b = _Builder()
    if isinstance(plan, v1.RatingPlan):
        steps = tuple(b.steps(plan))
        return Plan(name or plan.name, tuple(b.tables.values()), (Calculation("premium", steps),), "premium",
                    entities=tuple(b.entities.values()), base_tables=tuple(b.base_tables), version=plan.version)
    steps = tuple(s for cov, p in plan.items() for s in b.steps(p, (cov,)))
    calcs = (
        Calculation("coverage premium", steps, by_coverage=True),
        Calculation("premium", (Step("sum of coverages", "set", Agg("sum", "coverage", Ref("coverage premium"))),)),
    )
    return Plan(name or "converted plan", tuple(b.tables.values()), calcs, "premium", "coverage premium",
                entities=tuple(b.entities.values()), coverages=tuple(plan), base_tables=tuple(b.base_tables),
                version=next(iter(plan.values())).version)
