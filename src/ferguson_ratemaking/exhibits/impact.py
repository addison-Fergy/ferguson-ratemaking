"""What the filing does to policyholders: how much, why, and worked examples."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from ..plan.book import Book, rate_book
from ..plan.model import Plan
from ..plan.rater import Rated
from .pages import rule_changes
from .sheet import Column, Exhibit, exhibit


@dataclass(frozen=True)
class Driver:
    """One rating table's effect if it were the only thing that changed."""

    name: str
    overall: float
    largest_increase: float
    largest_decrease: float
    policies_moved: int


@dataclass(frozen=True)
class Impact:
    """Rate impact of one plan change on one book. Policies either plan cannot price are left out."""

    current_plan: Plan
    proposed_plan: Plan
    book: Book
    rows: np.ndarray  # book row of every policy counted
    current: np.ndarray
    proposed: np.ndarray
    capped: np.ndarray  # what renewals would pay under the cap; equals proposed without one
    effects: Mapping[str, np.ndarray]  # by driver: proposed / current - 1 with only that change
    not_priced: int
    by_coverage: Mapping[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # current and proposed premium of the same policies

    @property
    def change(self) -> np.ndarray:
        return self.proposed / self.current - 1.0

    @property
    def capped_change(self) -> np.ndarray:
        return self.capped / self.current - 1.0

    @property
    def drivers(self) -> tuple[Driver, ...]:
        """Largest effect on any policy first."""
        now = float(self.current.sum())
        out = [Driver(k, float((self.current * e).sum()) / now, float(e.max(initial=0.0)), float(e.min(initial=0.0)), int((np.abs(e) > 1e-9).sum()))
               for k, e in self.effects.items()]
        return tuple(sorted(out, key=lambda d: (-max(d.largest_increase, -d.largest_decrease), d.name)))

    def main_reason(self) -> list[str]:
        """For each policy, the change that pushes hardest in the direction its premium moved."""
        names = list(self.effects)
        if not names:
            return [""] * len(self.rows)
        logs = np.log1p(np.clip(np.vstack([self.effects[n] for n in names]), -0.999999, None))
        total = np.log(self.proposed / self.current)
        toward = np.where(total >= 0, logs, -logs)
        best = toward.argmax(axis=0)
        return [names[b] if toward[b, i] > 1e-9 and abs(total[i]) > 1e-9 else "" for i, b in enumerate(best)]


def policy_impact(
    current_plan: Plan,
    proposed_plan: Plan,
    book: Book,
    *,
    maximum_increase: float | None = None,
    maximum_decrease: float | None = None,
    drivers: bool = True,
) -> Impact:
    """Re-rate the book on both plans.

    Each driver is measured by moving one rating table alone from the current to
    the proposed plan, so effects multiply (nearly) rather than add. A change to
    the algorithm itself has no table: it shows up as ``rating rules``.
    """
    now, new = rate_book(current_plan, book), rate_book(proposed_plan, book)
    counted = now.ok & new.ok & (np.nan_to_num(now.premium) > 0) & (np.nan_to_num(new.premium) > 0)
    if not counted.any():
        raise ValueError("no policy can be priced on both plans")
    a, b = now.premium[counted], new.premium[counted]
    capped = b.copy()
    if maximum_increase is not None:
        capped = np.minimum(capped, a * (1.0 + maximum_increase))
    if maximum_decrease is not None:
        capped = np.maximum(capped, a * (1.0 - maximum_decrease))
    effects: dict[str, np.ndarray] = {}
    if drivers:
        old = {t.name: t for t in current_plan.tables}
        product = np.ones(len(a))

        def effect(plan: Plan) -> np.ndarray:
            r = rate_book(plan, book)
            return np.where(r.ok, np.nan_to_num(r.premium), now.premium)[counted] / a - 1.0
        bases = [t for t in proposed_plan.tables if t.name in proposed_plan.base_tables and t.name in old and old[t.name] != t]
        if bases:  # base rates move together
            p = current_plan
            for t in bases:
                p = p.with_table(t)
            effects["base rates"] = effect(p)
        for t in proposed_plan.tables:
            if t.name in old and old[t.name] != t and t not in bases:
                effects[t.name] = effect(current_plan.with_table(t))
        if rule_changes(current_plan, proposed_plan) or set(old) != {t.name for t in proposed_plan.tables}:
            for e in effects.values():
                product *= 1.0 + e
            effects["rating rules"] = b / a / product - 1.0
    return Impact(current_plan, proposed_plan, book, np.flatnonzero(counted), a, b, capped, effects, int((~counted).sum()),
                  {c: (np.nan_to_num(now.coverage_premium[c])[counted], np.nan_to_num(new.coverage_premium[c])[counted]) for c in now.coverage_premium if c in new.coverage_premium})


# ---- dislocation -----------------------------------------------------------------

def _buckets(low: float, high: float, width: float, edge: float) -> list[tuple[float | None, float | None]]:
    """(low, high] buckets of ``width``, open-ended past ``edge``. No change at all has its own bucket."""
    most = round(edge / width)
    first = max(math.ceil(low / width - 1e-9) - 1, -most) if low < 0 else 0
    last = min(math.ceil(high / width - 1e-9), most) if high > 0 else 0
    out: list[tuple[float | None, float | None]] = [(k * width, (k + 1) * width) for k in range(first, last)]
    if low <= first * width - 1e-9:
        out.insert(0, (None, first * width))
    if high > last * width + 1e-9:
        out.append((last * width, None))
    return out


def dislocation_exhibit(impact: Impact, *, capped: bool = False, width: float = 0.05, edge: float = 0.50, id: str | None = None) -> Exhibit:
    """Policies by size of change, in 5% buckets, with the most common reason in each."""
    after = impact.capped if capped else impact.proposed
    change = after / impact.current - 1.0
    change = np.where(np.abs(change) < 1e-9, 0.0, change)
    why = impact.main_reason()
    rows = []

    def add(label: str, idx: np.ndarray) -> None:
        if len(idx) == 0:
            rows.append({"band": label, "policies": 0, "share": 0.0, "current": 0.0, "proposed": 0.0})
            return
        said: dict[str, int] = {}
        for i in idx:
            if why[i]:
                said[why[i]] = said.get(why[i], 0) + 1
        reason = max(sorted(said), key=lambda k: said[k]) if said else ""
        a, b = float(impact.current[idx].sum()), float(after[idx].sum())
        rows.append({"band": label, "policies": len(idx), "share": len(idx) / len(change), "current": a, "proposed": b,
                     "average": b / a - 1.0, "dollars": (b - a) / len(idx), "reason": reason})
    zero = change == 0.0
    placed = False
    for lo, hi in _buckets(float(change.min()), float(change.max()), width, edge):
        if not placed and (lo is None or lo >= -1e-12) and lo is not None:
            add("no change", np.flatnonzero(zero))
            placed = True
        inside = ~zero & (change > lo + 1e-12 if lo is not None else True) & (change <= hi + 1e-12 if hi is not None else True)
        label = f"{hi:+.0%} or less" if lo is None else f"more than {lo:+.0%}" if hi is None else f"{lo:+.0%} to {hi:+.0%}"
        add(label.replace("+0%", "0%").replace("-0%", "0%"), np.flatnonzero(inside))
    if not placed:
        add("no change", np.flatnonzero(zero))
    kind = "capped" if capped else "uncapped"
    a, b = float(impact.current.sum()), float(after.sum())
    cols = [Column("band", "Change", "text"), Column("policies", "Policies", adds=True), Column("share", "Share", "percent", 1),
            Column("current", "Current premium", "money", adds=True), Column("proposed", "Proposed premium", "money", adds=True),
            Column("average", "Average change", "percent", 1), Column("dollars", "Average dollars", "money"), Column("reason", "Most common reason", "text")]
    notes = [_ends(float(change.min()), float(change.max())),
             "a policy's reason is the one table whose change, on its own, moves its premium most in the direction it moved"]
    if impact.not_priced:
        notes.append(f"{impact.not_priced} policies could not be priced on both plans and are left out")
    return exhibit(id or f"Rate impact, {kind}", f"Rate impact on current policies, {kind}", cols, rows,
                   total={"share": 1.0, "average": b / a - 1.0, "dollars": (b - a) / len(change)}, footnotes=notes,
                   total_facts={"policies": "policies in force", "current": "in-force premium, current", "proposed": f"in-force premium, proposed {kind}",
                                "average": f"overall rate impact, {kind}"})


def _ends(low: float, high: float) -> str:
    """The two ends of the changes, named for what they are."""
    if low > 0:
        return f"every policy goes up, from {low:+.1%} to {high:+.1%}"
    if high < 0:
        return f"every policy goes down, from {high:+.1%} to {low:+.1%}"
    up = f"largest increase {high:+.1%}" if high > 0 else "no policy goes up"
    down = f"largest decrease {low:+.1%}" if low < 0 else "no policy goes down"
    return f"{up}, {down}"


def driver_exhibit(impact: Impact, top: int = 5) -> Exhibit:
    """The changes that swing premiums most (NAIC checklist C.7.a asks for five)."""
    d = impact.drivers
    n = len(impact.rows)
    return exhibit("Rate impact drivers", "What moves premiums most", [
        Column("name", "Change", "text"), Column("overall", "Overall effect", "percent", 1), Column("up", "Largest increase", "percent", 1),
        Column("down", "Largest decrease", "percent", 1), Column("moved", "Policies moved", "percent", 1)],
        [{"name": x.name, "overall": x.overall, "up": x.largest_increase, "down": x.largest_decrease, "moved": x.policies_moved / n} for x in d[:top]],
        footnotes=["each effect is measured with that change alone; together they multiply"])


# ---- sample risks ----------------------------------------------------------------

@dataclass(frozen=True)
class SampleRisk:
    policy: Any
    row: int
    description: Mapping[str, Any]
    current: Rated
    proposed: Rated
    worksheet: Exhibit

    @property
    def change(self) -> float:
        return self.proposed.premium / self.current.premium - 1.0


def pick_samples(impact: Impact, count: int = 10) -> list[int]:
    """Book rows spread evenly from the largest decrease to the largest increase. Same book, same picks."""
    n = len(impact.rows)
    order = np.lexsort((impact.rows, np.round(impact.change, 10)))
    at = sorted({round(k * (n - 1) / max(count - 1, 1)) for k in range(min(count, n))})
    return [int(impact.rows[order[i]]) for i in at]


def sample_risks(impact: Impact, rows: Sequence[int] | None = None, *, count: int = 10, show: Sequence[str] = ()) -> tuple[SampleRisk, ...]:
    """Worked examples with every rating step on both plans.

    ``show`` lists policy fields to describe the risk by. The premiums come from
    the single-policy rater, a second engine beside the one that priced the book.
    """
    out = []
    for k, row in enumerate(rows if rows is not None else pick_samples(impact, count), 1):
        policy = impact.book.policy(impact.current_plan, row)
        old, new = _rate(impact.current_plan, policy), _rate(impact.proposed_plan, policy)
        out.append(SampleRisk(impact.book.ids[row] if impact.book.ids is not None else row, row, {f: policy.get(f) for f in show}, old, new, _worksheet(k, old, new)))
    return tuple(out)


def _rate(plan: Plan, policy: Mapping[str, Any]) -> Rated:
    from ..plan.rater import rate
    return rate(plan, policy)


def _worksheet(number: int, old: Rated, new: Rated) -> Exhibit:
    """Current and proposed steps lined up; a step on one plan only leaves the other blank."""
    def keyed(r: Rated) -> dict:
        out: dict = {}
        for l in r.lines:
            k = (l.record, l.coverage or "", l.calculation, l.step)
            i = 0
            while (*k, i) in out:
                i += 1
            out[(*k, i)] = l
        return out
    a, b = keyed(old), keyed(new)
    order = list(b)
    for i, k in enumerate(a):  # steps the new plan dropped go back where they were
        if k not in b:
            before = next((j for j in reversed(list(a)[:i]) if j in order), None)
            order.insert(order.index(before) + 1 if before else 0, k)
    rows = []
    for k in order:
        x, y = a.get(k), b.get(k)
        l = y or x
        rows.append({"record": k[0], "coverage": k[1], "step": k[3], "op": l.op.replace("_", " "), "v0": _plain(x and x.value), "r0": _plain(x and x.running),
                     "v1": _plain(y and y.value), "r1": _plain(y and y.running)})
    cols = [Column("record", "Record", "text"), Column("coverage", "Coverage", "text"), Column("step", "Step", "text"), Column("op", "Operation", "text"),
            Column("v0", "Current factor", "factor", 4), Column("r0", "Current premium", "factor", 4), Column("v1", "Proposed factor", "factor", 4), Column("r1", "Proposed premium", "factor", 4)]
    return exhibit(f"Sample risk {number}", f"Sample risk {number}: {new.premium / old.premium - 1:+.1%}", cols, rows,
                   total={"r0": old.premium, "r1": new.premium}, total_facts={"r0": f"sample premium {number}, current", "r1": f"sample premium {number}, proposed"})


def _plain(v: Any) -> Any:
    return None if v is None else v if isinstance(v, str) else float(v)


def sample_summary(samples: Sequence[SampleRisk]) -> Exhibit:
    fields = list(samples[0].description) if samples else []
    cols = [Column("n", "Sample", "text"), *(Column(f"d_{f}", f, "text") for f in fields), Column("current", "Current", "money", 2), Column("proposed", "Proposed", "money", 2),
            Column("change", "Change", "percent", 1)]
    return exhibit("Sample risks", "Sample risks", cols, [
        {"n": str(i), "current": s.current.premium, "proposed": s.proposed.premium, "change": s.change} | {f"d_{f}": "" if s.description[f] is None else str(s.description[f]) for f in fields}
        for i, s in enumerate(samples, 1)], facts={"current": "sample premium {}, current", "proposed": "sample premium {}, proposed"})


def check_samples(samples: Sequence[SampleRisk], impact: Impact, plan_as_printed: Plan) -> list:
    """Each sample priced a third way, from the printed rate pages, and against the book's premium."""
    from .consistency import Mismatch
    out = []
    place = {int(r): i for i, r in enumerate(impact.rows)}
    for i, s in enumerate(samples, 1):
        printed = _rate(plan_as_printed, impact.book.policy(plan_as_printed, s.row)).premium
        for what, v in (("the printed rate pages give", printed), ("the book was priced at", float(impact.proposed[place[s.row]]))):
            if abs(v - s.proposed.premium) > 1e-6:
                out.append(Mismatch("rate pages", f"sample premium {i}, proposed", f"the worksheet shows {s.proposed.premium}", f"{what} {v}"))
    return out
