"""What a filing run is asked to do: its settings, the tables it can read, and a starting point for every judgment."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Mapping

from ..credibility import classical_full_credibility_claims
from .choices import Choice, Pick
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
    years: int = 5  # accident years in the indication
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
    california: Mapping[str, California] | None = None  # the Department's figures, by coverage
    modeled_cat: Mapping[str, ModeledCat] | None = None  # by coverage
    reinsurance: Mapping[str, Reinsurance] | None = None
    target_return: TargetReturn | None = None  # makes "target return" a choice for the profit provision
    plan_changes: bool = True  # build the proposed plan when a rating plan and book are given


@dataclass(frozen=True)
class Sources:
    """Which tables the run reads. Detailed records are used where they are given, totals where they are not."""

    premium: str  # detail | totals
    losses: str
    quarterly: bool = True  # is there a quarterly loss series to fit trends to
    industry: tuple[str, ...] = ()  # coverages with an industry loss series to weight their trends with

    @classmethod
    def of(cls, tables: Mapping[str, Any]) -> "Sources":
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
        gone += [t for t in ("rate_changes", "expenses") if t not in tables]
        if gone:
            raise ValueError(f"the run needs {'; '.join(gone)}")
        return cls(premium, losses, losses == "detail" or "quarterly_losses" in tables, _industry(tables))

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


def standard_choices(s: Settings, *, profit: float = 0.05, sources: Sources = DETAIL) -> tuple[Choice, ...]:
    """A starting point for every judgment, marked as not reviewed."""
    unit = "quarters" if sources.quarterly else "years"
    if s.target_return is not None and s.method != "california":
        profit = Pick("target return")  # type: ignore[assignment]
    level = "by policy" if sources.premium == "detail" else "parallelogram"
    out = [
        Choice("profit provision", profit),
        Choice("full credibility claims", round(classical_full_credibility_claims(0.90, 0.05))),
    ]
    for c in s.coverages:
        out += [
            Choice(f"development/{c}", Pick("volume weighted, all years")),
            Choice(f"tail/{c}", 1.0),
            Choice(f"loss basis/{c}", "incurred"),
            Choice(f"ultimate method/{c}", "chain ladder"),
            Choice(f"expected loss ratio/{c}", None),
            Choice(f"loss trend/{c}", Pick(DEFAULT_TREND[c in sources.industry] + unit)),
            Choice(f"premium trend/{c}", 0.0),
            Choice(f"on-level method/{c}", level),
            Choice(f"excess load/{c}", Pick("all years")),
            Choice(
                f"catastrophe ratio/{c}", Pick("none" if c in (s.modeled_cat or {}) else "all years")
            ),  # a model already covers what history would
            Choice(
                f"complement/{c}", Pick("net trend since the prior rates" if s.method == "california" else "no change")
            ),
            Choice(f"filed change/{c}", Pick("credibility weighted")),
        ]
        if s.method == "pure premium":
            out += [
                Choice(f"fixed expense/{c}", Pick("latest year")),
                Choice(f"fixed expense trend/{c}", 0.0),
                Choice(f"outside pure premium/{c}", None),
            ]
    return tuple(out)
