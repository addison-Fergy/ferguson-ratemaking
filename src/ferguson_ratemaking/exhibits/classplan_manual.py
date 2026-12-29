"""Class plan Exhibits 9 and 10: how the rate manual was developed, and the state's sample risks worked step by step.

Exhibit 9 follows each relativity from the sequential analysis to the printed
factor, and each base rate from today's manual to the proposed one, measured by
pricing every policy again. Exhibit 10 prices the four examples of page CP-9 on
both manuals, shows every step, and checks that nothing but rounding, a minimum
or a sum follows the good driver discount.

How an example fits a carrier's own categories is the carrier's to say. A field
the plan needs and nobody gave is listed as missing, never assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

from ..classplan import ClassPlan
from ..forms.questions import Missing
from ..plan.balance import Rebalance, rebalance
from ..plan.book import Book
from ..plan.expressions import Agg, Attr, Const, Expr, Look, children
from ..plan.model import Calculation, Plan, Rounding, Step
from ..plan.rater import MissingField, Rated, RatingError, rate
from ..plan.tables import Table
from .impact import _worksheet
from .pages import cell_name, rule_changes
from .sheet import Column, Exhibit, Mark, exhibit

STATUTORY_DISCOUNT = 0.20  # Insurance Code 1861.02(b)(2)
_say = lambda s: s[:1].upper() + s[1:]


# ---- Exhibit 9 -----------------------------------------------------------------------------


@dataclass(frozen=True)
class RateDevelopment:
    current: Plan
    proposed: Plan  # with the printed factors and base rates
    balance: Rebalance
    changes: Mapping[str, float]  # filed change by coverage
    exhibits: tuple[Exhibit, ...]
    facts: Mapping[str, Any] = field(repr=False, default_factory=dict)


def develop_manual(plan: ClassPlan, current: Plan, book: Book, changes: Mapping[str, float] | None = None, *, names: Mapping[str, str] | None = None) -> RateDevelopment:
    """The proposed manual and Exhibit 9.

    ``changes`` is the filed change by coverage; a coverage left out keeps its
    premium. ``book`` is the policies in force, which both manuals must price.
    """
    say, ch = names or {}, dict(changes or {})
    odd = sorted(set(ch) - set(current.coverages))
    if odd:
        raise ValueError(f"the plan has no coverage {', '.join(odd)}")
    for f in plan.factors:
        gone = [c for c in plan.coverages if c in f.current and c not in f.tables]
        if gone:
            raise ValueError(f"{f.name}, {gone[0]}: the class plan does not say which table of the manual holds it; take the factors from the plan with factors_from_plan")
    ch = {c: float(ch.get(c, 0.0)) for c in current.coverages}
    new = plan.new_plan(current)
    b = rebalance(current, new, book, {c: x for c, x in ch.items() if b_has(current, c)})
    final, facts = b.solve.plan, {}
    base = _base_rates(current, final, b, ch, say, facts)
    out = (_steps(plan, current, final, b), *(_factors(plan, c, final, say, facts) for c in plan.coverages), base, _tables(plan, current, final))
    return RateDevelopment(current, final, b, ch, out, facts)


def b_has(plan: Plan, coverage: str) -> bool:
    return any(coverage in cells for t in plan.base_tables for cells, _ in plan.table(t).rows)


def _steps(plan: ClassPlan, current: Plan, final: Plan, b: Rebalance) -> Exhibit:
    lines = [("Relativities", "Exhibit 4 gives each category a credibility weighted relativity. The relativities of a factor average 1.00 over the exposures.")]
    if plan.bandings:
        lines.append(("Bands", "Exhibit 5 puts each ZIP code in a frequency band and a severity band. The manual lists the band of each ZIP code."))
    lines += [
        ("Re-basing", "Each relativity is multiplied by the average of today's printed factors, so that the new factors stand on the same base as the manual's own. The constant is one number for each factor and coverage, and does not change how one category compares with another."),
        ("Rounding", f"The result is rounded to {plan.decimals} decimal places, as the manual prints it."),
    ]
    if any(p.by_hand for ps in plan.initial.values() for p in ps):
        lines.append(("Factors set by hand", "Some factors were chosen by hand. The notes give the reasons."))
    if plan.correction:
        lines.append(("Weight correction", f"Factors whose weights were out of order were {'tempered' if plan.correction == 'temper' else 'pumped'}: each category's distance from the average was multiplied by the correction factor of Exhibit 7."))
    lines += [
        ("Base rates", "Every policy in force was priced on the current manual, and again with the new factors at today's base rates. The first premium over the second is the offset that keeps the premium level."),
        ("Rate change", "Base rates were then set so that each coverage's premium changes by the amount filed, and rounded as the manual prints them."),
        ("Check", "Every policy was priced once more on the printed manual. The change this gives is shown beside the change filed."),
    ]
    note = [f"{int(b.counted.sum()):,} policies were priced on both manuals" + (f"; {len(b.excluded):,} could not be priced and are left out" if b.excluded else "")]
    return exhibit("Class plan exhibit 9, method", "Exhibit 9: how the rate manual was developed", [Column("n", "Step", "text"), Column("what", "What", "text"), Column("how", "How it is done", "text")],
                   [{"n": str(i), "what": a, "how": t} for i, (a, t) in enumerate(lines, 1)], footnotes=note)


def _factors(plan: ClassPlan, c: str, final: Plan, say: Mapping[str, str], facts: dict[str, Any]) -> Exhibit:
    rows, notes, marks = [], [], []
    names = {f.name: f.tables[c] for f in plan.factors if c in f.tables}
    corrected = any(p.correction != 1 for p in plan.passes[c])
    for first, last in zip(plan.initial[c], plan.passes[c]):
        printed = _printed(final.table(names[first.factor]), c)
        for i, (x, y) in enumerate(zip(first.levels, last.levels)):
            constant = x.current / x.complement
            r = {"factor": _say(first.factor) if i == 0 else "", "category": x.category, "weighted": x.weighted, "constant": constant, "product": x.weighted * constant, "selected": x.selected, "printed": printed[x.category]}
            if corrected:
                r["correction"] = last.correction if last.correction != 1 else None
            fact = f"manual factor/{names[first.factor]}/{c}/{x.category}"
            facts[fact] = y.selected  # what the analysis chose; the exhibit shows what the manual prints
            marks.append(Mark(len(rows), "printed", fact))
            rows.append(r)
        if first.by_hand:
            notes.append(f"{_say(first.factor)}: some factors were set by hand: {first.by_hand}")
    cols = [Column("factor", "Factor", "text"), Column("category", "Category", "text"), Column("weighted", "Credibility weighted relativity, Exhibit 4", "factor", 4, "(1)"), Column("constant", "Re-basing constant", "factor", 4, "(2)"),
            Column("product", "Re-based relativity", "factor", 5, "(1) x (2)"), Column("selected", "Selected factor", "factor", plan.decimals, "(4)")]
    if corrected:
        cols.append(Column("correction", "Weight correction, Exhibit 7", "factor", 4, "(5)"))
        notes.append("a corrected factor is the average selected factor times 1 plus the correction times the category's distance from 1.00")
    cols.append(Column("printed", "Factor in the manual", "factor", plan.decimals, f"({6 if corrected else 5})"))
    e = exhibit(f"Class plan exhibit 9 factors, {c}", f"Exhibit 9: from relativities to the manual's factors, {say.get(c, c)}", cols, rows,
                footnotes=["re-basing constant: the average of today's printed factors over the exposures of the analysis", f"selected factor: column (3) rounded to {plan.decimals} places, unless set by hand", *notes])
    return replace(e, marks=tuple(marks))


def _printed(t: Table, c: str) -> dict[str, float]:
    at = next((i for i, k in enumerate(t.keys) if k.name == "coverage"), None)
    return {str(next(x for i, x in enumerate(cells) if i != at)): float(v) for cells, v in t.rows if at is None or cells[at] == c}


def _base_rates(current: Plan, final: Plan, b: Rebalance, ch: Mapping[str, float], say: Mapping[str, str], facts: dict[str, Any]) -> Exhibit:
    rows, marks, places = [], [], 0
    for name in current.base_tables:
        old, new = current.table(name), dict(final.table(name).rows)
        at = next(i for i, k in enumerate(old.keys) if k.name == "coverage")
        for cells, v in old.rows:
            c = cells[at]
            if c not in b.solve.factor:
                continue
            rest = cell_name(tuple(x for i, x in enumerate(cells) if i != at))
            r = {"coverage": say.get(c, c), "row": rest, "now": v, "offset": b.offbalance[c], "change": ch[c], "arithmetic": v * b.offbalance[c] * (1 + ch[c]), "solved": v * b.solve.factor[c], "printed": new[cells], "achieved": b.change[c]}
            places = max(places, len(f"{new[cells]:.6f}".rstrip("0").split(".")[1]))
            fact = f"base rate/{name}/{cell_name(cells)}"
            facts |= {fact: new[cells], f"filed change/{c}": ch[c], f"achieved change/{c}": b.change[c]}
            marks += [Mark(len(rows), "printed", fact), Mark(len(rows), "change", f"filed change/{c}"), Mark(len(rows), "achieved", f"achieved change/{c}")]
            rows.append(r)
    several = any(r["row"] for r in rows)
    for r in rows:
        if not several:
            del r["row"]
    e = exhibit("Class plan exhibit 9, base rates", "Exhibit 9: development of the base rates", [
        Column("coverage", "Coverage", "text"), *([Column("row", "Base rate", "text")] if several else []), Column("now", "Current base rate", "money", max(places, 2), "(1)"), Column("offset", "Offset for the new factors", "factor", 5, "(2)"),
        Column("change", "Filed rate change", "percent", 2, "(3)"), Column("arithmetic", "Needed before rounding of premiums", "money", 3, "(1) x (2) x (1 + (3))"), Column("solved", "Needed, solved on the policies in force", "money", 3, "(5)"),
        Column("printed", "Base rate in the manual", "money", max(places, 2), "(6)"), Column("achieved", "Change the printed manual gives", "percent", 2, "(7)")], rows,
        footnotes=["the offset is measured by pricing every policy in force, so it includes every discount and minimum; Exhibit 8 shows the same effect from the relativities alone",
                   "column (5) is column (4) adjusted for the rounding of each premium and for minimum premiums, where the manual has them",
                   "column (7) differs from column (3) only because base rates are printed to a set number of decimals"])
    return replace(e, marks=tuple(marks))


def _tables(plan: ClassPlan, current: Plan, final: Plan) -> Exhibit:
    old = {t.name: t for t in current.tables}
    analyzed = {n for f in plan.factors for n in f.tables.values()}
    bands = {n for b in plan.bandings for f in plan.factors if f.name == b.factor for n in f.tables.values()}
    rows = []
    for t in final.tables:
        if t.name not in old:
            how = "New: the band of each ZIP code, from Exhibit 5"
        elif t.name in final.base_tables:
            how = "Base rates, developed in this exhibit" if t != old[t.name] else "Base rates, not changed"
        elif t.name in bands:
            how = "Replaced by the factors of the new bands"
        elif t.name in analyzed:
            how = "Factors from the sequential analysis" if t != old[t.name] else "Analyzed, no change"
        else:
            how = "Not part of the class plan analysis, not changed"
        rows.append({"table": t.name, "how": how, "rows": len(t.rows)})
    return exhibit("Class plan exhibit 9, tables", "Exhibit 9: every table of the manual", [Column("table", "Table", "text"), Column("rows", "Rows", "number", 0, "(1)"), Column("how", "How it was developed", "text")], rows,
                   footnotes=rule_changes(current, final) or ["the order of calculation does not change"])


# ---- Exhibit 10 ----------------------------------------------------------------------------


@dataclass(frozen=True)
class StateExample:
    title: str
    facts: tuple[str, ...]
    cover: str


STATE_EXAMPLES: Mapping[int, StateExample] = {  # page CP-9, edition of February 1, 2019
    1: StateExample("ZIP code 90036, Los Angeles", ("1 at-fault property damage accident", "15,000 miles a year", "licensed 2 years", "single male", "2.4 grade point average", "drives 15 miles each way to school", "2001 Ford Escort LX, 4 cylinder automatic 4-door sedan"),
                    "BI 15/30, PD 5, medical payments 2,000, UMPD 3,500, no comprehensive or collision"),
    2: StateExample("ZIP code 92612, Irvine", ("no violations", "16,000 miles a year", "licensed 22 years", "single female", "drives 20 miles each way to work", "waiver of collision deductible", "2008 Honda Accord LX, 4 cylinder sedan"),
                    "BI 100/300, PD 50, medical payments 5,000, UMBI 30/60, comprehensive deductible 100, collision deductible 200"),
    3: StateExample("ZIP code 94605, Oakland, a family", (
        "driver 1: 1 speeding ticket, 20,000 miles a year, licensed 28 years, principal operator, married male, drives 35 miles to work each way",
        "driver 2: 1 speeding ticket, 12,000 miles a year, licensed 26 years, principal operator, married female, drives 10 miles to work each way",
        "driver 3: clean record, licensed 1 year, non-principal operator, pleasure use of vehicle 1, single male",
        "vehicle 1: 2008 Ford Explorer XLT, 4-door, 2-wheel drive, principal operator is driver 2", "vehicle 2: 2008 Toyota Prius, 4-door hatchback, principal operator is driver 1"),
                    "BI 100/300, PD 50, medical payments 5,000, UMBI 30/60, comprehensive deductible 100, collision deductible 200"),
    4: StateExample("ZIP code 95826, Sacramento, a motorcycle", ("no convictions, no at-fault accidents", "single male", "pleasure use", "licensed 15 years", "12,000 miles a year", "2004 Harley Davidson Dyna FSR"),
                    "BI 100/300, PD 50, medical payments 5,000, UMBI 30/60, comprehensive deductible 100, collision deductible 200"),
}
COMMON = "no persistency, no multi-policy, non-smokers"


@dataclass(frozen=True)
class Example:
    """One of the state's examples as this carrier rates it.

    ``policy`` is the rating record the plan prices. ``assumptions`` says, in
    whole sentences, where the example does not fit the plan and what was used
    instead, such as the closest deductible. A program that cannot write the
    example gives the reason in ``not_applicable`` instead.
    """

    policy: Mapping[str, Any] | None = None
    assumptions: Sequence[str] = ()
    not_applicable: str = ""


@dataclass(frozen=True)
class RatingLogic:
    term_months: int | None
    premiums: Mapping[int, tuple[float, float]]  # example -> current, proposed
    examples: Mapping[int, Example]
    exhibits: tuple[Exhibit, ...]
    problems: tuple[str, ...]  # the good driver discount is not last, or too small
    missing: tuple[Missing, ...]
    facts: Mapping[str, Any] = field(repr=False, default_factory=dict)


def rating_logic(current: Plan, proposed: Plan, examples: Mapping[int, Example] | None = None, *, term_months: int | None = None, good_driver: str = "good driver", names: Mapping[str, str] | None = None) -> RatingLogic:
    """Exhibit 10. ``examples`` is keyed 1 to 4, as on page CP-9. ``good_driver`` is what the discount's step or table is called."""
    given, say = dict(examples or {}), names or {}
    odd = [n for n in given if n not in STATE_EXAMPLES]
    if odd:
        raise ValueError(f"page CP-9 has examples 1 to 4, not {odd[0]}")
    if term_months not in (None, 6, 12):
        raise ValueError("page CP-9 offers a term of six months or a year")
    doc, missing = "Class plan exhibit 10", []
    if term_months is None:
        missing.append(Missing(doc, "Whether the premiums are for six months or a year", "carrier", "the rate manual", "policy term"))
    order, problems = _order(proposed, good_driver, say)
    premiums, sheets, assumed, facts = {}, [], [], {}
    for n, s in STATE_EXAMPLES.items():
        x = given.get(n)
        if x is not None and x.not_applicable.strip():
            assumed.append({"n": str(n), "state": s.title, "used": f"Not rated. {x.not_applicable}"})
            continue
        if x is None or x.policy is None:
            missing.append(Missing(doc, f"Example {n} ({s.title}) as the plan rates it: {', '.join(needed(proposed))}. The state describes it as: {'; '.join(s.facts)}; {s.cover}; {COMMON}", "carrier", "page CP-9, with the carrier's rating rules", f"rating example {n}"))
            continue
        rated: list[Rated] = []
        for which, p in (("current", current), ("proposed", proposed)):
            try:
                rated.append(rate(p, x.policy))
            except MissingField:
                missing.append(Missing(doc, f"Example {n} ({s.title}): the {which} manual also needs {', '.join(_absent(p, x.policy))}", "carrier", "page CP-9, with the carrier's rating rules", f"rating example {n}"))
                break
            except RatingError as e:
                missing.append(Missing(doc, f"Example {n} ({s.title}) cannot be rated on the {which} manual: {e}", "carrier", "page CP-9, with the carrier's rating rules", f"rating example {n}"))
                break
        if len(rated) < 2:
            continue
        old, new = rated
        premiums[n] = (old.premium, new.premium)
        facts |= {f"example {n}, current": old.premium, f"example {n}, proposed": new.premium}
        problems += [p for p in _small(new, good_driver) if p not in problems]
        w = _worksheet(n, old, new)
        sheets.append(replace(w, id=f"Class plan exhibit 10, example {n}", title=f"Exhibit 10: example {n}, {s.title}", footnotes=(*w.footnotes, "the state's example: " + "; ".join((*s.facts, s.cover))),
                              marks=(Mark(-1, "r0", f"example {n}, current"), Mark(-1, "r1", f"example {n}, proposed"))))
        assumed += [{"n": str(n) if i == 0 else "", "state": s.title if i == 0 else "", "used": _sentence(a)} for i, a in enumerate(x.assumptions)] or [{"n": str(n), "state": s.title, "used": "None. The example fits the plan as the state describes it."}]
    term = {6: "six months", 12: "one year", None: "a term still to be given"}[term_months]
    rows = [{"n": str(n), "title": s.title, "now": premiums[n][0] if n in premiums else None, "new": premiums[n][1] if n in premiums else None, "change": premiums[n][1] / premiums[n][0] - 1 if n in premiums and premiums[n][0] else None} for n, s in STATE_EXAMPLES.items()]
    head = exhibit("Class plan exhibit 10, summary", "Exhibit 10: premiums of the state's examples", [Column("n", "Example", "text"), Column("title", "Risk", "text"), Column("now", "Current premium", "money", 2, "(1)"), Column("new", "Proposed premium", "money", 2, "(2)"), Column("change", "Change", "percent", 1, "(2) / (1) - 1")], rows,
                   footnotes=[f"premiums are for {term}", f"the state's examples all assume {COMMON}"])
    head = replace(head, marks=tuple(Mark(i, k, f"example {n}, {w}") for i, n in enumerate(STATE_EXAMPLES) if n in premiums for k, w in (("now", "current"), ("new", "proposed"))))
    notes = exhibit("Class plan exhibit 10, assumptions", "Exhibit 10: company assumptions", [Column("n", "Example", "text"), Column("state", "Risk", "text"), Column("used", "Assumption", "text")], assumed, footnotes=[f"the policy term is {term}"]) if assumed else None
    order = replace(order, footnotes=(*order.footnotes, *problems)) if problems else order
    return RatingLogic(term_months, premiums, given, (head, order, *([notes] if notes else []), *sheets), tuple(problems), tuple(missing), facts)


def _sentence(s: str) -> str:
    return s if s.rstrip().endswith((".", "!", "?")) else s.rstrip() + "."


def needed(plan: Plan) -> tuple[str, ...]:
    """The policy fields a plan reads, one for each coverage where the name depends on it, leaving out those with a default."""
    out: dict[str, None] = {}

    def walk(e: Expr) -> None:
        if isinstance(e, Attr) and e.default is None and e.name not in ("coverage", "_key", "_value"):
            for c in plan.coverages if "{coverage}" in e.name else ("",):
                out.setdefault(e.name.replace("{coverage}", c))
        for x in (*children(e), *([k.expr for k in plan.table(e.table).keys] if isinstance(e, Look) and e.keys is None else [])):
            walk(x)

    for e in plan._expressions():
        walk(e)
    return tuple(out)


def _absent(plan: Plan, policy: Mapping[str, Any]) -> list[str]:
    have: set[str] = set()

    def walk(r: Any, path: str = "") -> None:
        if isinstance(r, Mapping):
            for k, v in r.items():
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    continue
                have.update((str(k), f"{path}{k}"))
                walk(v, f"{path}{k}.")
        elif isinstance(r, (list, tuple)):
            for v in r:
                walk(v)

    walk(policy)
    return [a for a in needed(plan) if a not in have and a.rsplit(".", 1)[-1] not in have] or ["a field on one of its vehicles or drivers"]


_plain = lambda s: s.replace("_", " ").lower()


def _is_discount(st: Step, name: str) -> bool:
    return _plain(name) in _plain(st.label) or (isinstance(st.value, Look) and _plain(name) in _plain(st.value.table))


OPERATIONS = {"set": "start with", "multiply": "multiply by", "add": "add", "subtract": "subtract", "divide": "divide by", "at_least": "at least", "at_most": "at most"}


def _rounding(r: Rounding | None) -> str:
    if r is None:
        return ""
    unit = f"${r.increment:g}" if r.increment else "cent" if r.decimals == 2 else "dollar" if r.decimals == 0 else f"{r.decimals} places"
    return {"half_up": "nearest ", "half_even": "nearest ", "up": "up to the next ", "down": "down to the "}[r.mode] + unit


def _does_nothing(st: Step) -> bool:
    """A step that adds 0 or multiplies by 1 is how a manual's separate rounding line is written."""
    return isinstance(st.value, Const) and (st.op, st.value.value) in (("add", 0), ("subtract", 0), ("multiply", 1), ("divide", 1))


def _order(plan: Plan, name: str, say: Mapping[str, str]) -> tuple[Exhibit, list[str]]:
    """Every step of the manual in order, and what comes after the good driver discount."""
    rows, after, without, seen = [], [], [], False
    for calc in (c for c in plan.calculations if isinstance(c, Calculation)):
        covers = plan.coverages if calc.by_coverage else ("",)
        holds, discounted = any(_is_discount(s, name) for s in calc.steps), set()
        lines: list[dict[str, Any]] = []
        for st in calc.steps:
            mine = [c for c in covers if st.coverages is None or c in st.coverages]
            still = _does_nothing(st)
            late = [c for c in mine if c in discounted or (seen and not holds)] if st.op in ("multiply", "divide", "add", "subtract") and not still else []
            if _is_discount(st, name):
                discounted.update(mine)
            elif late:
                after.append(f"{calc.name}: '{st.label}' comes after the good driver discount" + (f" for {', '.join(say.get(c, c) for c in late)}" if late != [""] else ""))
            label = next((st.label.removeprefix(f"{c} ") for c in plan.coverages if st.label.startswith(f"{c} ")), st.label)  # "BI symbol" and "PD symbol" are one line of a manual
            if isinstance(st.value, Agg) and st.value.op == "sum":
                over, inner = [st.value.over], st.value.value
                while isinstance(inner, Agg) and inner.op == "sum":
                    over, inner = [*over, inner.over], inner.value
                label = f"the sum over every {' and '.join(over)}"
            line = {"step": label, "op": "round" if still else OPERATIONS[st.op], "round": _rounding(st.round), "covers": mine}
            # coverages share a line where the same step comes after everything both have done so far
            done = max((i for i, r in enumerate(lines) if set(r["covers"]) & set(mine)), default=-1)
            same = next((r for r in lines[done + 1 :] if all(r[k] == line[k] for k in ("step", "op", "round"))), None)
            if same:
                same["covers"] = [c for c in covers if c in same["covers"] or c in mine]
            else:
                lines.insert(done + 1, line)
        for n, r in enumerate(lines, 1):
            where = "" if not calc.by_coverage else "all" if len(r["covers"]) == len(plan.coverages) else ", ".join(say.get(c, c) for c in r["covers"])
            rows.append({"calc": _say(calc.name) if n == 1 else "", "n": str(n), "op": r["op"], "step": "" if r["op"] == "round" else _plain(r["step"]), "covers": where, "round": r["round"]})
        if holds:
            seen, without = True, [c for c in covers if c and c not in discounted]
    problems = list(dict.fromkeys(after))
    if not seen:
        problems.append(f"no step of the manual is called '{name}', so the good driver discount cannot be shown")
    elif without:
        problems.append(f"no good driver discount is applied to {', '.join(say.get(c, c) for c in without)}")
    good = [] if problems else ["the good driver discount is the last factor applied to every coverage; only rounding, a minimum premium or the sum of the coverages can follow it"]
    return exhibit("Class plan exhibit 10, order", "Exhibit 10: the order of calculation", [Column("calc", "Calculation", "text"), Column("n", "Step", "text"), Column("op", "Operation", "text"), Column("step", "Factor or amount", "text"), Column("covers", "Coverages", "text"), Column("round", "Rounded to", "text")], rows, footnotes=good), problems


def _small(r: Rated, name: str) -> list[str]:
    """A discount below what the law asks for, where this risk gets one."""
    return [f"the good driver discount for {l.coverage or 'the policy'} is {1 - l.value:.1%}, below the {STATUTORY_DISCOUNT:.0%} the law requires" for l in r.lines
            if _plain(name) in _plain(l.step) and l.op == "multiply" and isinstance(l.value, (int, float)) and 1 - STATUTORY_DISCOUNT + 1e-9 < l.value < 1]


__all__ = ["Example", "RateDevelopment", "RatingLogic", "STATE_EXAMPLES", "StateExample", "develop_manual", "needed", "rating_logic"]
