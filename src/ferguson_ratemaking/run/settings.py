"""What a filing run is asked to do: its settings, the tables it can read, and a starting point for every judgment."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Mapping

from ..credibility import classical_full_credibility_claims
from .choices import UNDECIDED, Choice, Pick
from .department import Company
from .growth import FITTED, RECOMMENDED, SAME_POINTS
from .methods import California, ModeledCat, Reinsurance, TargetReturn

RUN_TABLES = (
    "policy_transactions",
    "claims",
    "claim_transactions",
    "rate_changes",
    "expenses",
    "premium_summary",
    "loss_summary",
    "quarterly_losses",
    "industry_losses",
    "fees",
    "charged_premium",
)


@dataclass(frozen=True)
class ExpenseRule:
    """How one expense category enters the rates."""

    basis: str = "written"  # premium it relates to: written | earned
    fixed: float | Mapping[str, float] = 0.0  # share that does not vary with premium, or that share by coverage
    include: bool = True  # False for costs a filing may not count
    # how fixed dollars reach a coverage: "premium" gives each the same ratio; "exposure" gives each the same
    # dollars per exposure, so a coverage with a small premium carries a large fixed ratio (W&M ch. 7)
    spread: str = "premium"

    def __post_init__(self) -> None:
        shares = self.fixed.values() if isinstance(self.fixed, Mapping) else (self.fixed,)
        if not all(0.0 <= x <= 1.0 for x in shares):
            raise ValueError("the fixed share of an expense must be between 0 and 1")
        if self.spread not in ("premium", "exposure"):
            raise ValueError(f"unknown way to spread fixed expense '{self.spread}'; choose premium or exposure")
        if self.spread == "exposure" and isinstance(self.fixed, Mapping):
            raise ValueError("give one fixed share for the company to spread by exposure, or a share for each coverage, not both")

    def share(self, coverage: str) -> float:
        if not isinstance(self.fixed, Mapping):
            return self.fixed
        if coverage not in self.fixed:
            raise ValueError(f"the rule gives no fixed share for {coverage}")
        return self.fixed[coverage]


@dataclass(frozen=True)
class Settings:
    coverages: tuple[str, ...]
    valuation: date
    effective: date  # when the new rates start
    # accident years in the indication, or the number for each coverage. None is the state's rule where there is one
    # (California's counts claims, coverage by coverage; ``run.years_for`` tells what it came to), and five years elsewhere
    years: int | Mapping[str, int] | None = None
    term_months: int = 12  # policy length going forward
    in_effect_months: int = 12  # how long the new rates are expected to last
    loss_cap: float | None = None  # per claim (or occurrence); the excess is spread over all years
    ulae_category: str | None = "ulae"
    expense_rules: Mapping[str, ExpenseRule] | None = (
        None  # by category; None treats all as variable with written premium
    )
    past_terms: Mapping[int, float] | None = (
        None  # policy length in months -> share of premium, for yearly premium totals; None is term_months
    )
    accepted: Mapping[str, str] | None = None  # data check -> why its errors may stand
    method: str = "loss ratio"  # loss ratio | pure premium | california
    # the Department's figures, by coverage; given what the company knows, they are worked out from what the Department published
    california: Mapping[str, California] | Company | None = None
    modeled_cat: Mapping[str, ModeledCat] | None = None  # by coverage
    reinsurance: Mapping[str, Reinsurance] | None = None
    target_return: TargetReturn | None = None  # makes "target return" a choice for the profit provision
    # month accident years start in; None reads it from the loss triangles, and is January for detailed records
    year_begins: int | None = None
    # years of trend from the latest experience year to the new rates under California's formula; None counts them as the
    # Department's own form does. A filing that stated another period can be reproduced by entering it
    trend_period: float | None = None
    line: str = "personal auto"  # past growth misses are known for California personal auto only
    plan_changes: bool = True  # build the proposed plan when a rating plan and book are given

    def __post_init__(self) -> None:
        if isinstance(self.california, Company):
            object.__setattr__(self, "california", self.california.figures(self.coverages))
        if self.year_begins is not None and self.year_begins not in range(1, 13):
            raise ValueError("years begin in a month from 1 to 12")
        if isinstance(self.years, Mapping) and set(self.years) != set(self.coverages):
            raise ValueError("give the number of years for every coverage, or one number for all")
        if self.trend_period is not None and (self.method != "california" or self.trend_period < 0):
            raise ValueError("a trend period is entered only for California's formula, in years")

    def years_set(self, coverage: str) -> int | None:
        """The number of years someone set, or None where the rule decides. ``run.years_for`` always has a number."""
        return self.years[coverage] if isinstance(self.years, Mapping) else self.years


def year_begins(s: Settings, tables: Mapping[str, Any]) -> int:
    """The month the run's years start in: as set, or as the loss triangles have it."""
    seen = None
    if not {"claims", "claim_transactions"} <= set(tables) and "loss_summary" in tables:
        t = getattr(tables["loss_summary"], "frame", tables["loss_summary"])
        months = set(t.origin_start.dropna().dt.month) if "origin_start" in t else set()
        seen = months.pop() if len(months) == 1 else None
    if s.year_begins is None:
        return seen or 1
    if seen is not None and seen != s.year_begins:
        name = lambda m: date(2000, m, 1).strftime("%B")
        raise ValueError(f"the settings start each year in {name(s.year_begins)}, but the loss triangles start theirs in {name(seen)}")
    return s.year_begins


@dataclass(frozen=True)
class Sources:
    """Which tables the run reads. Detailed records are used where they are given, totals where they are not."""

    premium: str  # detail | totals
    losses: str
    quarterly: bool = True  # is there a quarterly loss series to fit trends to
    industry: tuple[str, ...] = ()  # coverages with an industry loss series to weight their trends with
    expenses: bool = True  # False when the California formula runs without an expense table
    fees: bool = False
    restated: bool = False  # no rate changes are listed, but the carrier gives its premium at current rates
    charged: bool = False  # premiums charged on the policies in force, to prove the rate manual with

    @classmethod
    def of(cls, tables: Mapping[str, Any], method: str = "loss ratio") -> "Sources":
        gone = []
        premium = "detail" if "policy_transactions" in tables else "totals" if "premium_summary" in tables else ""
        losses = (
            "detail"
            if {"claims", "claim_transactions"} <= set(tables)
            else "totals"
            if "loss_summary" in tables
            else ""
        )
        if not premium:
            gone.append("policy_transactions or premium_summary")
        if not losses:
            gone.append("claims and claim_transactions, or loss_summary")
        frame = lambda k: getattr(tables[k], "frame", tables[k])
        restated = premium == "totals" and "on_level_premium" in (p := frame("premium_summary")) and bool(p.on_level_premium.notna().all())
        restated = restated and ("rate_changes" not in tables or not len(frame("rate_changes")))
        # California's formula uses the state's expense standard, not the carrier's expenses
        gone += [t for t in ("rate_changes", "expenses") if t not in tables and not (t == "expenses" and method == "california") and not (t == "rate_changes" and restated)]
        if gone:
            raise ValueError(f"the run needs {'; '.join(gone)}")
        return cls(premium, losses, losses == "detail" or "quarterly_losses" in tables, _industry(tables), "expenses" in tables, "fees" in tables, restated, "charged_premium" in tables)

    @property
    def detail(self) -> bool:
        return self.premium == self.losses == "detail"

    @property
    def tables(self) -> tuple[str, ...]:
        return (
            *(("policy_transactions",) if self.premium == "detail" else ("premium_summary",)),
            *(("claims", "claim_transactions") if self.losses == "detail" else ("loss_summary",)),
            *(("quarterly_losses",) if self.losses == "totals" and self.quarterly else ()),
            *(("industry_losses",) if self.industry else ()),
            *(("fees",) if self.fees else ()),
        )


def _industry(tables: Mapping[str, Any]) -> tuple[str, ...]:
    if "industry_losses" not in tables:
        return ()
    t = getattr(tables["industry_losses"], "frame", tables["industry_losses"])
    if "coverage" not in t or t.coverage.isna().any():
        raise ValueError("every row of the industry losses has to name the run's coverage it stands for")
    return tuple(sorted(t.coverage.unique()))


DETAIL = Sources("detail", "detail")


# Severity plus a quarter of the frequency change, weighted with the industry's trend, or with the run's other
# coverages where there is no industry series. Frequency swings rarely last: counting all or half of the 2020 drop
# missed by more on California industry data, three carriers' filed experience and simulated histories. No method
# tried came close on the first two (typical misses of 12 to 15 points a year), so it is a starting point for a
# person, not a finding.
DEFAULT_TREND = {True: "weighted with the industry, separate ", False: "weighted with the book, separate "}


USUAL_YEARS = 5  # in the indication, where no state's rule decides
CALIFORNIA_CLAIMS = 3000  # claims for full credibility, not counting those closed without payment


def standard_choices(s: Settings, *, profit: float = 0.05, sources: Sources = DETAIL) -> tuple[Choice, ...]:
    """A starting point for every judgment, marked as not reviewed."""
    unit, ca = "quarters" if sources.quarterly else "years", s.method == "california"
    if s.target_return is not None and s.method != "california":
        profit = Pick("target return")  # type: ignore[assignment]
    level = "by policy" if sources.premium == "detail" else "carrier's own" if sources.restated else "parallelogram"
    out = [
        Choice("profit provision", profit),
        Choice("full credibility claims", CALIFORNIA_CLAIMS if ca else round(classical_full_credibility_claims(0.90, 0.05))),
    ]
    for c in s.coverages:
        out += [
            Choice(f"development/{c}", Pick("volume weighted, last 3" if ca else "volume weighted, all years")),
            Choice(f"tail/{c}", 1.0),
            Choice(f"loss basis/{c}", "incurred"),
            Choice(f"ultimate method/{c}", "chain ladder"),
            Choice(f"expected loss ratio/{c}", None),
            Choice(f"loss trend/{c}", Pick(RECOMMENDED if ca else DEFAULT_TREND[c in sources.industry] + unit)),
            Choice(f"premium trend/{c}", Pick(SAME_POINTS if ca else FITTED)),
            Choice(f"on-level method/{c}", level),
            Choice(f"excess load/{c}", Pick("all years")),
            Choice(
                f"catastrophe ratio/{c}", Pick("none" if c in (s.modeled_cat or {}) else "all years")
            ),  # a model already covers what history would
            Choice(
                f"complement/{c}", Pick("net trend since the prior rates" if s.method == "california" else "no change")
            ),
            Choice(f"filed change/{c}", UNDECIDED if ca else Pick("credibility weighted")),
        ]
        if s.method == "pure premium":
            out += [
                Choice(f"fixed expense/{c}", Pick("latest year")),
                Choice(f"fixed expense trend/{c}", 0.0),
                Choice(f"outside pure premium/{c}", None),
            ]
    return tuple(out)
