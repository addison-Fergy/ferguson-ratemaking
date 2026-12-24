"""Base rates that hit a premium target on the real book, every coverage at once.

``solve_base_rates`` finds a factor per coverage (or one for the whole plan) by
re-rating the book, so minimum premiums, caps, fees and rounding are honored.
``rebalance`` is the filing question: with these new factors, what do base
rates have to be for each coverage to change by the filed amount?
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from ..audit import Selection, value_of
from .book import Book, PolicyException, RatedBook, rate_book
from .model import Plan

ALL = "all"  # the key used when one factor moves every base rate


@dataclass(frozen=True)
class BaseRateSolve:
    factor: Mapping[str, float]  # by coverage, or {"all": k}
    target: Mapping[str, float]
    achieved: Mapping[str, float]  # with the published (rounded) base rates
    unrounded: Mapping[str, float]  # what the factors reach before base rates are rounded
    plan: Plan  # with the solved, published base rates
    rated: RatedBook
    passes: int  # times the book was re-rated

    @property
    def largest_miss(self) -> float:
        """Biggest relative gap between a target and the published rates' premium."""
        return max(abs(self.achieved[c] / t - 1.0) for c, t in self.target.items())


def _totals(rated: RatedBook, by_coverage: bool, rows: np.ndarray) -> dict[str, float]:
    if by_coverage:
        return {c: math.fsum(x[rows].tolist()) for c, x in rated.coverage_premium.items()}
    return {ALL: math.fsum(rated.premium[rows].tolist())}


def solve_base_rates(
    plan: Plan,
    book: Book,
    target: float | Mapping[str, float],
    *,
    decimals: int | None | str = "published",
    tolerance: float = 1e-6,
    max_passes: int = 80,
    policies: np.ndarray | None = None,
) -> BaseRateSolve:
    """Factors on the base rates that bring the book to ``target``.

    ``target``: total premium for the whole policy (one factor moves every base
    rate), or a total per coverage (a factor per coverage, solved together in
    the same passes). Coverages left out keep their base rates. ``policies`` is
    a mask of policies to count; by default every policy that can be priced.

    ``tolerance`` is relative. When rounding makes the exact total unreachable
    the closest total found is used; ``achieved`` always shows the real result.
    """
    by_cov = isinstance(target, Mapping)
    goal = {str(k): float(v) for k, v in target.items()} if by_cov else {ALL: float(target)}
    if by_cov and plan.coverage_premium is None:
        raise ValueError("the plan does not name a coverage_premium, so targets by coverage cannot be measured")
    if by_cov and set(goal) - set(plan.coverages):
        raise ValueError(f"unknown coverages {sorted(set(goal) - set(plan.coverages))}")
    if any(not g > 0 for g in goal.values()):
        raise ValueError("premium targets must be positive")
    passes = 0

    def totals(k: Mapping[str, float]) -> dict[str, float]:
        nonlocal passes
        passes += 1
        rated = rate_book(plan.scale_base(dict(k) if by_cov else k[ALL], None), book)
        return _totals(rated, by_cov, rows)

    first = rate_book(plan, book)
    rows = first.ok if policies is None else np.asarray(policies, bool) & first.ok
    start = _totals(first, by_cov, rows)
    if any(start[c] <= 0 for c in goal):
        raise ValueError(f"no premium to scale for {[c for c in goal if start[c] <= 0]}")

    # Premium never falls when a base rate rises, so keep a bracket per coverage and
    # tighten every bracket in the same pass: straight-line guesses, halving when those stall.
    lo = {c: (0.0, None) for c in goal}  # (factor, total) known to be under the target
    hi: dict[str, tuple[float, float] | None] = {c: None for c in goal}
    best = {c: (1.0, start[c]) for c in goal}
    k = {c: goal[c] / start[c] for c in goal}
    done: set[str] = set()
    seen = {c: [(1.0, start[c])] for c in goal}
    while len(done) < len(goal) and passes < max_passes:
        t = totals(k)
        for c in goal:
            if c in done:
                continue
            seen[c].append((k[c], t[c]))
            if abs(t[c] - goal[c]) < abs(best[c][1] - goal[c]):
                best[c] = (k[c], t[c])
            if abs(t[c] / goal[c] - 1.0) <= tolerance:
                done.add(c)
                continue
            if t[c] < goal[c]:
                lo[c] = (k[c], t[c])
            else:
                hi[c] = (k[c], t[c])
            (k0, t0), (k1, t1) = seen[c][-2:]
            guess = k1 + (goal[c] - t1) * (k1 - k0) / (t1 - t0) if t1 != t0 else math.nan
            low, high = lo[c][0], hi[c][0] if hi[c] else math.inf
            if not low < guess < high or len(seen[c]) % 4 == 0:
                guess = (low + high) / 2 if hi[c] else max(low, k1) * 2
            if guess > 1e6:
                raise ValueError(f"no base rate reaches the target for {c}")
            if hi[c] and high - low < 1e-8 * high:
                done.add(c)
                k[c] = best[c][0]
                continue
            k[c] = guess
        for c in done:
            k[c] = best[c][0]
    k = {c: best[c][0] for c in goal}
    # measured again together, since a coverage's premium may depend on another's base rate
    unrounded = totals(k)
    final = plan.scale_base(k if by_cov else k[ALL], decimals)
    rated = rate_book(final, book)
    achieved = _totals(rated, by_cov, rows)
    return BaseRateSolve(k, goal, {c: achieved[c] for c in goal}, {c: unrounded[c] for c in goal}, final, rated, passes + 2)


@dataclass(frozen=True)
class Rebalance:
    current: Mapping[str, float]  # premium today, by coverage (or "all")
    before: Mapping[str, float]  # proposed factors at today's base rates
    offbalance: Mapping[str, float]  # current / before: the factor that would keep premium level
    solve: BaseRateSolve
    current_book: RatedBook
    excluded: tuple[PolicyException, ...]  # policies one of the plans cannot price; left out of every total
    counted: np.ndarray  # policies in the totals

    @property
    def change(self) -> dict[str, float]:
        """The change the published rates deliver, by coverage."""
        return {c: self.solve.achieved[c] / self.current[c] - 1.0 for c in self.solve.target}

    @property
    def overall_change(self) -> float:
        now = math.fsum(self.current_book.premium[self.counted].tolist())
        return math.fsum(self.solve.rated.premium[self.counted].tolist()) / now - 1.0


def rebalance(
    current: Plan,
    proposed: Plan,
    book: Book,
    change: float | Selection | Mapping[str, float | Selection],
    *,
    decimals: int | None | str = "published",
    **options: Any,
) -> Rebalance:
    """Solve the proposed plan's base rates so the book changes by the filed amount.

    ``proposed`` carries the new factors at today's base rates. ``change`` is the
    filed change overall, or by coverage. Only policies both plans can price are
    counted, so the change compares like with like; the others are returned.
    """
    by_cov = isinstance(change, Mapping)
    now, new = rate_book(current, book), rate_book(proposed, book)
    rows = now.ok & new.ok
    if not rows.any():
        raise ValueError("no policy can be priced on both plans: " + "; ".join(str(e) for e in (now.exceptions + new.exceptions)[:3]))
    cur, before = _totals(now, by_cov, rows), _totals(new, by_cov, rows)
    if by_cov:
        target: Any = {c: cur[c] * (1.0 + value_of(x)) for c, x in change.items()}
    else:
        target = cur[ALL] * (1.0 + value_of(change))
    solved = solve_base_rates(proposed, book, target, decimals=decimals, policies=rows, **options)
    out = {e.row: e for e in new.exceptions} | {e.row: e for e in now.exceptions}
    return Rebalance(cur, before, {c: cur[c] / before[c] for c in cur if before[c]}, solved, now,
                     tuple(out[r] for r in sorted(out)), rows)
