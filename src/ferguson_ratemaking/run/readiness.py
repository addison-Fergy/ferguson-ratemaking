"""What the files at hand are enough for, what is missing, and what each further file would add.

A filing is a list of abilities ("overall indication", "customer impact"). Each
can be reached by one or more routes, best first, and a route is a set of
inputs. That list is data: a line or a state can bring its own. ``readiness``
compares it with the tables given, without calculating anything, so it can be
asked again after every upload.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from ..data.schema import Loaded

# input -> how to ask a carrier for it
INPUTS: dict[str, str] = {
    "policy_transactions": "policy transactions: every new policy, renewal, change and cancellation with dates and premium",
    "claims": "a claim list: one row per claim with loss, report and close dates",
    "claim_transactions": "claim payments and reserve changes with dates",
    "premium_summary": "earned premium and exposure by year and coverage",
    "premium_summary:quarterly": "earned premium and exposure by quarter instead of by year",
    "premium_summary.written_premium": "written premium in the yearly premium table",
    "premium_summary.on_level_premium": "earned premium already restated to current rates",
    "loss_summary": "loss triangles: paid and case losses by accident year at each year-end",
    "loss_summary:valuations": "loss triangles with every past year-end, not only the latest",
    "loss_summary.reported": "reported claim counts in the triangles",
    "loss_summary.closed_with_pay": "counts of claims closed with payment in the triangles",
    "loss_summary.incurred_excess": "losses above the large loss cap, in their own column of the triangles",
    "loss_summary.cat": "catastrophe losses shown apart from the rest in the triangles",
    "claims.cat_code": "catastrophe codes on the claim list",
    "quarterly_losses": "claims closed with payment, claims reported and dollars paid by quarter",
    "quarterly_losses.closed_loss": "all dollars ever paid on the claims closed in each quarter, partial payments included",
    "fees": "policy fees and flat charges that count as premium, by year and coverage",
    "industry_losses": "industry paid claims, losses and exposure by quarter for the state, such as ISO Fast Track",
    "rate_changes": "the history of rate changes with effective dates",
    "expenses": "expenses by year and category",
    "rating plan": "the current rating manual, entered as a rating plan",
    "book": "a listing of policies in force with their rating variables",
    "charged_premium": "the premium each policy in force is charged, by coverage, to prove the rating manual",
    "loss_report": "paid and reserved losses by year from the financial statements or a reserving study, before reinsurance, to compare the claims with",
    "new factors": "proposed factor tables",
    "model table": "a GLM coefficient table",
    "model predictions": "the model's own predictions for a sample of policies",
    "modeling data": "exposure, claims and losses by policy with the rating variables",
}


@dataclass(frozen=True)
class Route:
    needs: tuple[str, ...]
    how: str  # what the engine does this way


@dataclass(frozen=True)
class Ability:
    name: str
    routes: tuple[Route, ...]  # best first
    after: tuple[str, ...] = ()  # abilities it rests on
    essential: bool = True  # part of every filing


_DETAIL_LOSS = ("claims", "claim_transactions")
_TRIANGLE = ("loss_summary", "loss_summary:valuations", "loss_summary.reported")

ABILITIES: tuple[Ability, ...] = (
    Ability("premium at current rates", (
        Route(("policy_transactions", "rate_changes"), "each transaction restated by the changes made after its term began"),
        Route(("premium_summary", "premium_summary.on_level_premium", "rate_changes"), "the carrier's own restated premium, or the parallelogram method"),
        Route(("premium_summary", "premium_summary.on_level_premium"), "the carrier's own restated premium"),
        Route(("premium_summary", "rate_changes"), "the parallelogram method on yearly premium"))),
    Ability("ultimate losses", (
        Route(_DETAIL_LOSS, "triangles built from claim detail at any cap"),
        Route(_TRIANGLE, "the carrier's own triangles")), after=("premium at current rates",)),
    Ability("loss trend", (
        Route(("policy_transactions", *_DETAIL_LOSS), "rolling quarterly series from detail"),
        Route(("premium_summary", "premium_summary:quarterly", *_DETAIL_LOSS), "rolling quarterly series"),
        Route(("policy_transactions", "loss_summary", "quarterly_losses"), "rolling quarterly series"),
        Route(("premium_summary", "premium_summary:quarterly", "loss_summary", "quarterly_losses"), "rolling quarterly series"),
        Route(("premium_summary", *_TRIANGLE, "loss_summary.closed_with_pay"), "one point a year, read off the triangles"),
        Route(("policy_transactions", *_TRIANGLE, "loss_summary.closed_with_pay"), "one point a year, read off the triangles"))),
    Ability("expense provisions", (
        Route(("policy_transactions", "expenses"), "ratios to written or earned premium"),
        Route(("premium_summary", "premium_summary.written_premium", "expenses"), "ratios to written or earned premium"),
        Route(("premium_summary", "expenses"), "ratios to earned premium only"))),
    Ability("large loss load", (
        Route(_DETAIL_LOSS, "capped at any amount"), Route((*_TRIANGLE, "loss_summary.incurred_excess"), "at the carrier's own cap")), essential=False),
    Ability("catastrophe load", (
        Route((*_DETAIL_LOSS, "claims.cat_code"), "from the book's coded catastrophes"),
        Route((*_TRIANGLE, "loss_summary.cat"), "from the triangles' catastrophe rows")), essential=False),
    Ability("overall indication", (Route((), "loss ratio method"),), after=("premium at current rates", "ultimate losses", "expense provisions")),
    Ability("new base rates", (Route(("rating plan", "book"), "solved by re-rating every policy"),), after=("overall indication",)),
    Ability("customer impact", (Route(("rating plan", "book"), "every policy priced on both plans"),), after=("new base rates",)),
    Ability("rate pages", (Route(("rating plan", "book"), "current and proposed pages with changes marked"),), after=("new base rates",)),
    Ability("factors from a carrier's GLM", (
        Route(("model table", "model predictions"), "read in and proved against the carrier's predictions"), Route(("model table",), "read in, without proof")), essential=False),
    Ability("rate manual proved", (Route(("rating plan", "book", "charged_premium"), "every policy in force priced on the manual and compared with what it is charged"),), essential=False),
    Ability("losses proved against the financial statements", (Route(("loss_report",), "each year's losses compared; a report at one steady share of them points to reinsurance"),), after=("ultimate losses",), essential=False),
    Ability("factors from one-way analysis", (Route(("rating plan", "modeling data"), "losses against exposure or premium, by level of each rating variable"),), essential=False),
    Ability("factors from a new GLM", (Route(("modeling data",), "fitted here"),), essential=False),
)

# the state's formula brings its own expense provision, so no expense table is needed, and it counts fees as premium
CALIFORNIA: tuple[Ability, ...] = (
    *(Ability(a.name, (Route((), "the state's efficiency standard, from the Department's published figures or given in the settings"),)) if a.name == "expense provisions" else a for a in ABILITIES),
    Ability("fees counted as premium", (Route(("fees",), "added to the premium of the years used, not trended or restated"),), essential=False),
)


@dataclass(frozen=True)
class Status:
    name: str
    ready: bool
    how: str  # the route in use, when ready
    missing: tuple[tuple[str, ...], ...]  # each a set of inputs that would do, fewest first
    better: str = ""  # a better route that is not open yet
    essential: bool = True


@dataclass(frozen=True)
class Unlock:
    input: str
    ask: str
    enables: tuple[str, ...]  # not possible now, possible with this file alone
    improves: tuple[str, ...]  # possible now, better with it
    helps: tuple[str, ...]  # still needs something else as well


@dataclass(frozen=True)
class Readiness:
    statuses: tuple[Status, ...]
    unlocks: tuple[Unlock, ...]  # most useful first
    have: frozenset[str]

    def __getitem__(self, name: str) -> Status:
        for s in self.statuses:
            if s.name == name:
                return s
        raise KeyError(f"there is no ability named '{name}'")

    @property
    def ready(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.statuses if s.ready)

    @property
    def blocked(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.statuses if not s.ready)

    @property
    def next_file(self) -> Unlock | None:
        return self.unlocks[0] if self.unlocks else None

    def rows(self) -> list[dict[str, Any]]:
        """For a screen: every ability, whether it can run, how, and the shortest list of what it lacks."""
        return [{"ability": s.name, "ready": s.ready, "how": s.how, "needs": [INPUTS.get(i, i) for i in (s.missing[0] if s.missing else ())], "better with": s.better}
                for s in self.statuses]


def inventory(tables: Mapping[str, pd.DataFrame | Loaded], *, valuation: Any = None, also: Iterable[str] = ()) -> frozenset[str]:
    """The inputs present. A table with no rows, or a column with no values, is not present.

    ``also`` names what is not a table: "rating plan", "book", "model table".
    A rate history may be empty, since a carrier may have changed nothing.
    """
    have = set(also)
    unknown = have - set(INPUTS)
    if unknown:
        raise KeyError(f"no input is called {', '.join(sorted(unknown))}")
    for name, t in tables.items():
        f = t.frame if isinstance(t, Loaded) else t
        if len(f) == 0 and name != "rate_changes":
            continue
        have |= {name, name.partition("@")[0]}  # "loss_report@reserving study" is a loss report
        have |= {k for k in INPUTS if k.startswith(name + ".") and k.split(".", 1)[1] in f and f[k.split(".", 1)[1]].notna().any()}
        if name == "loss_summary":
            last = f.evaluation_date.max() if valuation is None else pd.Timestamp(valuation)
            first, dates = f.origin_start.min(), set(f.evaluation_date)
            wanted = [last - pd.DateOffset(years=k) + pd.offsets.MonthEnd(0) for k in range(100)]
            wanted = [d for d in wanted if d > first]
            if wanted and set(wanted) <= dates and len(wanted) > 1:
                have.add("loss_summary:valuations")
        if name == "premium_summary":
            starts = pd.DatetimeIndex(f.period_start.unique()).sort_values()  # a first year may be partial, as in a 27 quarter exhibit
            if len(starts) >= 4 and starts.month.isin([1, 4, 7, 10]).all() and (starts == pd.date_range(starts[0], periods=len(starts), freq="QS")).all():
                have.add("premium_summary:quarterly")
    return frozenset(have)


def _tables(route: Route) -> set[str]:
    return {n.split(".")[0].split(":")[0] for n in route.needs}


def _solve(have: frozenset[str], abilities: Sequence[Ability]) -> dict[str, tuple[int | None, tuple[tuple[str, ...], ...]]]:
    """For each ability: the best open route, and the sets of inputs that would open it."""
    out: dict[str, tuple[int | None, tuple[tuple[str, ...], ...]]] = {}
    for a in abilities:
        gone = [x for x in a.after if x not in out]
        if gone:
            raise ValueError(f"'{a.name}' rests on {', '.join(gone)}, which is not listed before it")
        ways = [frozenset(n for n in r.needs if n not in have) for r in a.routes]
        for x in a.after:
            ways = [w | frozenset(more) for w in ways for more in ((out[x][1] or ((),)) if out[x][0] is None else ((),))]
        small = [w for w in set(ways) if w and not any(v < w for v in ways)]
        open_ = all(out[x][0] is not None for x in a.after)
        best = next((i for i, r in enumerate(a.routes) if open_ and set(r.needs) <= have), None)
        out[a.name] = (best, tuple(sorted((tuple(sorted(w)) for w in small), key=lambda w: (len({n.split('.')[0].split(':')[0] for n in w}), len(w), w))) if best is None else ())
    return out


def _with(name: str, have: frozenset[str]) -> frozenset[str]:
    """The inputs once this file arrives: a table asked for by name comes with everything the request describes."""
    more = {name, name.split(".")[0].split(":")[0]}
    if name == "loss_summary":
        more |= {"loss_summary:valuations", "loss_summary.reported"}
    return have | more


def readiness(tables: Mapping[str, pd.DataFrame | Loaded], *, valuation: Any = None, also: Iterable[str] = (), abilities: Sequence[Ability] = ABILITIES) -> Readiness:
    """What can run now, what is missing for the rest, and what each missing input would change.

    For a filing on California's formula, pass ``abilities=CALIFORNIA``.
    """
    have = inventory(tables, valuation=valuation, also=also)
    now = _solve(have, abilities)
    statuses = []
    for a in abilities:
        best, missing = now[a.name]
        better = ""
        if best:
            lacks = [n for n in a.routes[0].needs if n not in have]
            better = f"{a.routes[0].how}, with {'; '.join(INPUTS.get(n, n) for n in lacks)}"
        statuses.append(Status(a.name, best is not None, a.routes[best].how if best is not None else "", missing, better, a.essential))
    wanted = {n for a in abilities for r in a.routes for n in r.needs} - have
    unlocks = []
    for n in sorted(wanted):
        if n in ("loss_summary:valuations", "loss_summary.reported") and "loss_summary" not in have:
            continue  # part of asking for the triangles
        if n != n.split(".")[0].split(":")[0] and n.split(".")[0].split(":")[0] not in have:
            continue  # a column of a table that is not here yet
        then = _solve(_with(n, have), abilities)
        enables = tuple(a.name for a in abilities if now[a.name][0] is None and then[a.name][0] is not None)
        improves = tuple(a.name for a in abilities if now[a.name][0] is not None and then[a.name][0] < now[a.name][0])  # type: ignore[operator]
        shortest = {a.name: now[a.name][1][0] for a in abilities if now[a.name][1]}
        helps = tuple(k for k, w in shortest.items() if n in w and k not in enables)
        if enables or improves or helps:
            unlocks.append(Unlock(n, INPUTS.get(n, n), enables, improves, helps))
    weight = {a.name: 2 if a.essential else 1 for a in abilities}
    unlocks.sort(key=lambda u: (-sum(weight[k] for k in u.enables), -sum(weight[k] for k in u.helps), -len(u.improves), u.input))
    return Readiness(tuple(statuses), tuple(unlocks), have)
