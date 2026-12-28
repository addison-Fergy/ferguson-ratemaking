"""Does the rate manual give the premiums customers are actually charged?

A manual can hold an old page, or a factor typed wrong, and still price every
policy. Nothing in the plan itself shows it. Pricing the policies in force on
the manual and comparing with what each was charged does. Where the two differ,
the pattern usually points at one page: every policy that uses a row of it is
off by the same factor.

``check_charged`` compares, and names the rows that explain the differences
with the value each would need. Those values are evidence for the carrier to
confirm. They are never put into the plan.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Iterator, Mapping

import numpy as np
import pandas as pd

from .book import FAILED, Book, RatedBook, View, _Run, rate_book
from .expressions import Expr, Look, children
from .model import Calculation, Plan
from .tables import printed_places

NAME = "rate manual agrees with premiums charged"
MATCHING = 0.99  # share of premiums that must match
TOTAL = 0.001  # and how close their total must be
FEWEST = 30  # fewer comparable premiums than this prove nothing
GROUP = 3  # premiums that must share a row before it can be blamed: one alone always fits
PAGES = 3  # most tables to name for a coverage
CLEARS = 0.2  # share of the difference, on premiums that use a table, which moving its rows has to take away
ROW_COST = 3.0  # what moving a row costs, in average wrong premiums
ROUNDS = 8  # refits after a table is added


@dataclass(frozen=True)
class RowFinding:
    """One row of a table, with the value the premiums charged point to."""

    table: str
    cells: tuple[Any, ...]
    printed: float
    implied: float
    premiums: int  # charged premiums that use the row


@dataclass(frozen=True)
class CoverageMatch:
    coverage: str
    compared: int
    matching: int
    charged: float
    manual: float


@dataclass(frozen=True)
class ChargedCheck:
    status: str  # agrees | differs | too few
    compared: int
    matching: int
    charged: float
    manual: float
    by_coverage: tuple[CoverageMatch, ...] = ()
    left_out: Mapping[str, int] = field(default_factory=dict)  # why premiums were not compared -> how many
    rows: tuple[RowFinding, ...] = ()  # rows that explain the differences, by table
    after: float | None = None  # share that would match with the implied values
    notes: tuple[str, ...] = ()

    @property
    def share(self) -> float:
        return self.matching / self.compared if self.compared else 0.0

    @property
    def tables(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(r.table for r in self.rows))

    @property
    def message(self) -> str:
        if self.status == "too few":
            text = f"only {self.compared:,} premiums charged could be compared with the manual, too few to prove it"
        else:
            text = (f"{self.matching:,} of {self.compared:,} premiums charged match the manual ({self.share:.1%}); "
                    f"together they are {self.charged:,.0f} against {self.manual:,.0f} on the manual")
        if self.rows:
            text += f". {len(self.rows)} values in {', '.join(self.tables)} explain most of the difference"
            text += f"; with the values the premiums point to, {self.after:.1%} would match" if self.after is not None else ""
        return text


def check_charged(plan: Plan, book: Book, charged: pd.DataFrame, *, since: Any = None, tolerance: float = 0.5) -> ChargedCheck:
    """Price the book on the plan and compare with ``charged`` (the ``charged_premium`` table).

    Premiums are compared by vehicle (or whatever the plan rates by coverage)
    where ``charged`` has ``risk_id`` and the book has that id, and by policy
    otherwise. ``since`` is the day the plan's rates took effect: a premium
    rated before it was charged on other rates and is left out.
    """
    if plan.coverage_premium is None:
        raise ValueError("the plan does not say which calculation is the premium by coverage")
    rated = rate_book(plan, book)
    level = _calculation(plan, plan.coverage_premium).level
    left: Counter = Counter()
    d, by_risk, notes = _usable(plan, book, charged, level, since, left)
    ours = _ours(plan, rated, level, by_risk)
    d = d.merge(ours, how="left", on=["key", "coverage"])
    gone = d.manual.isna()
    left["not in the book, or the manual cannot price it"] += int(gone.sum())
    d = d[~gone]
    left = Counter({k: n for k, n in left.items() if n})
    close = (d.premium - d.manual).abs() <= tolerance + 1e-9
    per = tuple(CoverageMatch(c, len(g), int(close[g.index].sum()), float(g.premium.sum()), float(g.manual.sum())) for c, g in d.groupby("coverage", sort=False))
    n, hit, a, b = len(d), int(close.sum()), float(d.premium.sum()), float(d.manual.sum())
    if n < FEWEST:
        return ChargedCheck("too few", n, hit, a, b, per, dict(left), notes=tuple(notes))
    if hit >= MATCHING * n and abs(a - b) <= max(TOTAL * abs(a), tolerance):
        return ChargedCheck("agrees", n, hit, a, b, per, dict(left), notes=tuple(notes))
    single = d.records == 1  # with two cars in one premium there is no telling which is off
    rows = _explain(plan, rated, level, d[single & (d.premium > 0) & (d.manual > 0)])
    after = None
    if rows:
        again = _ours(fixed := _with(plan, rows), rate_book(fixed, book), level, by_risk)
        x = d[["key", "coverage", "premium"]].merge(again, how="left", on=["key", "coverage"])
        after = float(((x.premium - x.manual).abs() <= tolerance + 1e-9).mean())
        if after <= hit / n:  # the pattern did not hold up
            rows, after = (), None
    if any(n > 1 for n in _together(plan, rated, level, d, rows).values()):
        notes.append("more than one page is off for the same premiums, so only the values multiplied together are certain, not each by itself")
    if not rows:
        notes.append("no page of the manual explains the differences by itself; look at the rating steps, rounding, and the data the policies were rated on")
    return ChargedCheck("differs", n, hit, a, b, per, dict(left), rows, after, tuple(notes))


def _calculation(plan: Plan, name: str) -> Calculation:
    return next(c for c in plan.calculations if isinstance(c, Calculation) and c.name == name)


def _usable(plan: Plan, book: Book, charged: pd.DataFrame, level: str, since: Any, left: Counter) -> tuple[pd.DataFrame, bool, list[str]]:
    d, notes = charged.reset_index(drop=True), []
    keep = d.coverage.isin(plan.coverages)
    left["a coverage the plan does not rate"] += int((~keep).sum())
    d = d[keep]
    known = d.premium.notna()
    left["no premium given"] += int((~known).sum())
    d = d[known]
    flag = d["current_rates"] if "current_rates" in d else pd.Series(None, index=d.index, dtype=object)
    dated = pd.to_datetime(d["rated_on"]) if "rated_on" in d else pd.Series(pd.NaT, index=d.index)
    stale = flag.map(lambda x: x is not None and x == x and not x).astype(bool)
    if since is not None:
        stale |= flag.isna() & dated.notna() & (dated < pd.Timestamp(since))
    left["rated before the current rates took effect"] += int(stale.sum())
    if bool((flag.isna() & dated.isna()).any()):
        notes.append("some premiums do not say when they were rated, so they were taken to be on the current rates")
    d = d[~stale]
    column = f"{level}_id"
    by_risk = level != "policy" and "risk_id" in d and d.risk_id.notna().all() and column in book.records[level].columns
    if level != "policy" and not by_risk:
        notes.append(f"compared by policy, because the premiums charged and the book do not both name each {level}")
    key = _pair(d.policy_id, d.risk_id) if by_risk else _text(d.policy_id)
    d = pd.DataFrame({"key": key, "coverage": d.coverage, "premium": d.premium.astype(float)}, index=d.index)
    return d.groupby(["key", "coverage"], as_index=False, sort=False).premium.sum(), by_risk, notes


def _text(values: Any) -> pd.Series:
    return pd.Series(values).map(lambda v: str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)).astype(object)


def _pair(a: Any, b: Any) -> pd.Series:
    return _text(a) + "\x1f" + _text(b)


def _ours(plan: Plan, rated: RatedBook, level: str, by_risk: bool) -> pd.DataFrame:
    """The manual's premium by key and coverage, with the book record behind it where there is only one."""
    book, up = rated.book, rated.book.up(level, "policy")
    ids = book.ids if book.ids is not None else list(range(len(book)))
    policy = _text(ids).to_numpy()[up]
    key = _pair(policy, book.records[level].columns[f"{level}_id"].values()).to_numpy() if by_risk else policy
    parts = []
    for c in plan.coverages:
        x = rated._run.results[level][plan.coverage_premium, c].numbers()[0]
        at = np.flatnonzero(rated.ok[up] & np.isfinite(x) & (x != 0))
        parts.append(pd.DataFrame({"key": key[at], "coverage": c, "manual": x[at], "record": at}))
    f = pd.concat(parts, ignore_index=True)
    return f.groupby(["key", "coverage"], as_index=False, sort=False).agg(manual=("manual", "sum"), record=("record", "first"), records=("record", "size"))


# ---- which page explains the differences ------------------------------------------


def _looks(e: Expr | None) -> Iterator[Look]:
    if e is None:
        return
    if isinstance(e, Look):
        yield e
    for x in children(e):
        yield from _looks(x)


def _rows_used(plan: Plan, rated: RatedBook, level: str, coverage: str, records: np.ndarray) -> dict[str, np.ndarray]:
    """For each table read directly by the premium, or by a calculation above it: the row each record uses, -1 for none."""
    book, chain, out = rated.book, plan.chain(level), {}
    for calc in plan.calculations:
        if not isinstance(calc, Calculation) or calc.level not in chain:
            continue
        cov = coverage if calc.by_coverage else None
        rows = book.up(level, calc.level)[records]
        for step in calc.steps:
            if step.coverages is not None and cov not in step.coverages:
                continue
            for look in _looks(step.value):
                table = plan.table(look.table)
                if any(k.kind == "interpolate" for k in table.keys) or not all(isinstance(v, (int, float)) for _, v in table.rows):
                    continue
                run = _Run(plan, book)
                run.results, run.links, run.link_target = rated._run.results, rated._run.links, rated._run.link_target
                numbered = replace(table, rows=tuple((c, i) for i, (c, _) in enumerate(table.rows)), default=-1)
                view = View(len(rows), tuple((a, book.up(calc.level, a)[rows]) for a in plan.chain(calc.level)), cov)
                try:
                    keys = look.keys if look.keys is not None else tuple(k.expr for k in table.keys)
                    got = run.by_combination(view, numbered.value, [run.value(k, view) for k in keys])
                except (ValueError, StopIteration, KeyError):  # reads a subtotal, or something only set while rating
                    continue
                found = np.array([-1 if v is FAILED else v for v in got.values()], np.int64)
                out[look.table] = np.where(out[look.table] >= 0, out[look.table], found) if look.table in out else found
    return out


def _explain(plan: Plan, rated: RatedBook, level: str, d: pd.DataFrame) -> tuple[RowFinding, ...]:
    """The tables whose rows, each moved by one factor, take away the most of the difference.

    Tables are added one at a time and all refitted together, because two wrong pages hide each other.
    """
    if len(d) < FEWEST:
        return ()
    d = d.reset_index(drop=True)
    used: dict[str, np.ndarray] = {}
    for c, g in d.groupby("coverage"):
        for t, rows in _rows_used(plan, rated, level, c, g.record.to_numpy()).items():
            used.setdefault(t, np.full(len(d), -1, np.int64))[g.index] = rows
    size = {t: len(plan.table(t).rows) for t in used}
    charged, manual = d.premium.to_numpy(), d.manual.to_numpy()
    found: dict[str, np.ndarray] = {}
    x = manual
    for _ in range(PAGES * d.coverage.nunique()):
        off, best = _off(charged, x), None
        for t in sorted(used.keys() - found.keys()):
            on = used[t] >= 0
            before = off[on].sum()
            if before <= 0:
                continue
            factor, moved = _by_row(used[t], size[t], charged, x)
            if not 0 < moved < on.sum():
                continue
            # every row that moves is one more thing fitted, so it has to earn its place; the base rate alone beats a page that all moved by the same
            after = _off(charged, x * factor[used[t]])[on].sum() * on.sum() / (on.sum() - moved) + ROW_COST * moved * before / on.sum()
            if before - after >= CLEARS * before and (best is None or before - after > best[0]):
                best = (before - after, t, factor)
        if best is None:
            break
        found[best[1]] = best[2]
        for _ in range(ROUNDS if len(found) > 1 else 0):
            for t in found:
                others = manual * np.prod([f[used[k]] for k, f in found.items() if k != t], axis=0)
                found[t] = _by_row(used[t], size[t], charged, others)[0]
        x = manual * np.prod([f[used[k]] for k, f in found.items()], axis=0)
    out = []
    for t, factor in found.items():
        table, count = plan.table(t), np.bincount(used[t][used[t] >= 0], minlength=size[t])
        places = printed_places(table)
        for i, (cells, value) in enumerate(table.rows):
            new = float(round(value * factor[i], places))
            if new != round(value, places):
                out.append(RowFinding(t, cells, float(value), new, int(count[i])))
    return tuple(out)


def _off(charged: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Dollars apart, beyond what rounding to the dollar explains."""
    return np.maximum(np.abs(charged - x) - 0.5, 0.0)


def _by_row(rows: np.ndarray, size: int, charged: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, int]:
    """The factor for each row (the last entry stands for 'no row'), and how many rows it moves."""
    factor, r = np.ones(size + 1), np.log(charged / x)
    order = np.lexsort((r, rows))
    ends = np.flatnonzero(np.r_[True, np.diff(rows[order]) != 0, True])
    moved = 0
    for a, b in zip(ends, ends[1:]):
        at = order[a:b]
        if rows[at[0]] < 0 or len(at) < GROUP:
            continue
        weight = np.cumsum(x[at])  # a large premium pins the factor down more closely, because rounding matters less
        f = math.exp(r[at][np.searchsorted(weight, weight[-1] / 2)])
        if _off(charged[at], x[at] * f).sum() < _off(charged[at], x[at]).sum():
            factor[rows[at[0]]] = f
            moved += 1
    return factor, moved


def _together(plan: Plan, rated: RatedBook, level: str, d: pd.DataFrame, rows: tuple[RowFinding, ...]) -> dict[str, int]:
    """How many of the tables found each coverage reads."""
    names = {r.table for r in rows}
    return {c: len(names & set(_rows_used(plan, rated, level, c, g.record.to_numpy()[:1]))) for c, g in d.groupby("coverage")} if len(names) > 1 else {}


def _with(plan: Plan, rows: tuple[RowFinding, ...]) -> Plan:
    for t in dict.fromkeys(r.table for r in rows):
        plan = plan.with_table(plan.table(t).with_values({r.cells: r.implied for r in rows if r.table == t}))
    return plan


__all__ = ["NAME", "ChargedCheck", "CoverageMatch", "RowFinding", "check_charged"]
