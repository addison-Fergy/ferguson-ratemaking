"""California's published figures, and what they come to for one company.

The Department of Insurance publishes the efficiency standard, leverage factor
and reserve ratios by line of business once a year, and the yields a company's
investments are taken to earn every month. They are bundled here as data with
their dates. ``Company`` holds what only the company knows: how it sells, what
it invests in, its reserves and surplus, its excluded expenses. Together they
give the eleven figures of ``methods.California`` for every coverage:

    Settings(..., method="california", california=Company(date(2025, 1, 1), answers))

``answers`` uses the names and shapes of the questions in
``forms.ca_rate_template``, so the same answers fill in the Department's
workbook, whose pages 3 to 5 this follows line by line.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from datetime import date
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Mapping, Sequence

from .methods import California

LIABILITY, DAMAGE = "Private Passenger Auto Liability", "Private Passenger Auto Physical Damage"
ASSETS = (  # the rows of page 3.2, and where each stands in the Department's bondYields.xlsx
    ("government bonds, short", 10), ("government bonds, intermediate", 11), ("government bonds, long", 12),
    ("other taxable bonds, short", 14), ("other taxable bonds, intermediate", 15), ("other taxable bonds, long", 16),
    ("tax-exempt bonds, short", None), ("tax-exempt bonds, intermediate", 19), ("tax-exempt bonds, long", 20),
    ("common stock, dividends", 23), ("common stock, capital gains", 24), ("preferred stock", 25), ("mortgage loans", 26), ("real estate", 27), ("cash", 28),
    ("other assets, dividends", 30), ("other assets, capital gains", 31),
)
MAX_OVER_RISK_FREE, MIN_RETURN = 0.06, -0.06  # 10 CCR 2644.16
# 10 CCR 2644.10(b): the pay allowed for the five best paid, 1,077 x 10^(a + b x log10 of premium in millions, at least 70)
PAY = ((1.46, 0.406), (1.414, 0.349), (1.231, 0.382), (1.247, 0.358), (1.246, 0.342))
NEEDS = {  # what the company answers -> rows, columns, what it is
    "marketing system": (1, 3, "shares of business sold by captive agents, directly, and by independent agents"),
    "bonds": (8, 5, "bonds by issuer and time to maturity"),
    "bond funds": (1, 1, "bond funds without a maturity date"),
    "other investments": (6, 1, "common stock, preferred stock, mortgage loans, real estate, cash, other"),
    "investment expense": (1, 1, "investment expense"),
    "reserves and surplus": (4, 1, "loss reserves, loss adjustment reserves, unearned premium, surplus"),
    "premium under Proposition 103": (2, 3, "countrywide premium subject and not subject to Proposition 103, last three years"),
    "executive pay": (5, 6, "salary and bonus of the five best paid, last three years"),
    "advertising": (1, 6, "institutional and other advertising, last three years"),
    "political spending": (1, 3, "political contributions and lobbying, last three years"),
    "bad faith": (1, 3, "bad faith judgments, last three years"),
    "discrimination defense": (1, 3, "unsuccessful defense of discrimination claims, last three years"),
    "fines": (1, 3, "fines and penalties, last three years"),
    "affiliate payments": (1, 3, "excessive payments to affiliates, last three years"),
}
_DAMAGE = re.compile(r"\b(comp|comprehensive|otc|cp|coll|collision|cl|physical damage|rental|rental reimbursement|towing|road|roadside|emergency road|glass)\b", re.I)
_LIABILITY = re.compile(r"\b(bi|bodily injury|pd|property damage|bipd|liability|mp|mpc|med ?pay|medical payments?|medical|um|umbi|umpd|uim|uninsured|underinsured|csl)\b", re.I)


def line_of(coverage: str) -> str | None:
    """Which of the Department's two private passenger auto lines a coverage belongs to, by its name. None when the name does not settle it."""
    words = re.sub(r"[_/]", " ", coverage)
    if re.search(r"waiver|deductible", words, re.I):  # a collision deductible paid because the other driver was uninsured
        return None
    damage, liability = bool(_DAMAGE.search(words)), bool(_LIABILITY.search(re.sub(r"physical damage", "", words, flags=re.I)))
    return None if damage == liability else DAMAGE if damage else LIABILITY


@dataclass(frozen=True)
class Published:
    """The Department's figures, each set with its date."""

    lines: Mapping[str, Mapping[str, float]]  # line -> captive, direct, independent, leverage, unearned premium, losses
    yields: Mapping[str, float]
    tax: Mapping[str, float]  # on the income of each asset
    expense_tax: float  # the tax that investment expense saves
    underwriting_tax: float
    risk_free: float
    yield_month: str  # "2026-07"
    dates: Mapping[str, str]  # each set of factors -> its data year and revision
    source: str = ""

    def with_yields(self, workbook: str | Path) -> "Published":
        """The same factors with the yields and risk free rate of a newer bondYields.xlsx from the Department's page."""
        import openpyxl

        book = openpyxl.load_workbook(workbook, data_only=True, read_only=False)
        if "Latest" not in book.sheetnames:
            raise ValueError(f"{Path(workbook).name} has no sheet 'Latest'; it should be the Department's bondYields.xlsx")
        s = book["Latest"]
        numbers = {name: s[f"E{row}"].value for name, row in ASSETS if row is not None} | {"risk free": s["E6"].value}
        gone = [k for k, v in numbers.items() if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < 0.5]
        if gone:
            raise ValueError(f"{Path(workbook).name} has no usable yield for {', '.join(gone)}; the Department may have moved its cells")
        month = _month(s["A1"].value)
        free = float(numbers.pop("risk free"))  # type: ignore[arg-type]
        return replace(self, yields=_tax_exempt({k: float(v) for k, v in numbers.items()}, self.tax), risk_free=free, yield_month=month)  # type: ignore[arg-type]

    def form_answers(self) -> dict[str, Any]:
        """These yields as answers for the Department's rate template, whose own may be older."""
        return {"yields": [self.yields[name] for name, _ in ASSETS], "risk free rate": self.risk_free, "yield month": f"{date.fromisoformat(self.yield_month + '-01'):%B %Y}"}

    def to_dict(self) -> dict[str, Any]:
        return {k: dict(v) if isinstance(v, Mapping) else v for k, v in vars(self).items()}


def _tax_exempt(yields: Mapping[str, float], tax: Mapping[str, float]) -> dict[str, float]:
    """Page 3.2 takes short tax-exempt bonds to earn what taxable ones do after tax."""
    return {**yields, "tax-exempt bonds, short": yields["other taxable bonds, short"] * (1 - tax["other taxable bonds, short"])}


def _month(text: Any) -> str:
    import pandas as pd

    try:
        return f"{pd.Timestamp(text if not isinstance(text, str) else '1 ' + text.strip()):%Y-%m}"
    except ValueError as e:
        raise ValueError(f"'{text}' is not a month, such as November 2026") from e


@lru_cache(maxsize=1)
def published() -> Published:
    """The figures that come with the engine."""
    return Published(**json.loads((resources.files(__package__) / "data" / "ca_department.json").read_text()))


@dataclass(frozen=True)
class Company:
    """What a company brings to California's formula. ``Settings`` turns it into each coverage's figures."""

    prior_effective: date | Mapping[str, date]  # when the current rates took effect
    answers: Mapping[str, Any]  # by the names in NEEDS
    ancillary_income: float | Mapping[str, float] = 0.0  # to projected premium
    lines: Mapping[str, str] = field(default_factory=dict)  # coverage -> LIABILITY or DAMAGE, for names that do not say
    published: Published | None = None  # None is what comes with the engine

    def figures(self, coverages: Sequence[str]) -> dict[str, California]:
        """The Department's formula inputs for each coverage."""
        p = self.published or published()
        a = {k: _grid(k, self.answers.get(k)) for k in NEEDS}
        gone = [f"{k} ({NEEDS[k][2]})" for k, v in a.items() if v is None]
        if gone:
            raise ValueError(f"California's formula needs {len(gone)} more figures from the company: {'; '.join(gone)}")
        lines = {c: self.lines.get(c) or line_of(c) for c in coverages}
        unclear = [c for c, v in lines.items() if v not in p.lines]
        if unclear:
            raise ValueError(f"say in 'lines' whether {', '.join(unclear)} is {LIABILITY} or {DAMAGE}; the name does not settle it, and the figures differ")
        mix = a["marketing system"][0]  # type: ignore[index]
        if abs(sum(mix) - 1.0) > 1e-9 or min(mix) < 0:
            raise ValueError("the marketing system shares have to add to 1")
        excluded = excluded_expense(a)  # type: ignore[arg-type]
        earn, tax = investment_return(a, p)  # type: ignore[arg-type]
        said = "; ".join(f"{k} {v}" for k, v in p.dates.items())
        out = {}
        for c in coverages:
            f = p.lines[lines[c]]  # type: ignore[index]
            standard = sum(share * f[k] for share, k in zip(mix, ("captive", "direct", "independent"))) - excluded
            out[c] = California(_of(self.prior_effective, c), standard, earn, tax, p.underwriting_tax, f["losses"], f["unearned premium"], 1.0 / f["leverage"], f["leverage"],
                                p.risk_free + MAX_OVER_RISK_FREE, MIN_RETURN, _of(self.ancillary_income, c), said, p.yield_month)
        return out


def _of(x: Any, c: str) -> Any:
    if isinstance(x, Mapping):
        if c not in x:
            raise ValueError(f"nothing is given for {c}")
        return x[c]
    return x


def _grid(name: str, answer: Any) -> list[list[float]] | None:
    """The answer as rows of numbers, in the shape page 3 or 4 has."""
    if answer is None:
        return None
    rows, columns, _ = NEEDS[name]
    given = [list(r) if isinstance(r, (list, tuple)) else [r] for r in (answer if isinstance(answer, (list, tuple)) else [answer])]
    if rows == 1 and len(given) == columns and all(len(r) == 1 for r in given):
        given = [[r[0] for r in given]]
    if [len(r) for r in given] != [columns] * rows:
        raise ValueError(f"{name}: {rows} rows of {columns} are needed ({NEEDS[name][2]})")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for r in given for v in r):
        raise ValueError(f"{name}: every figure has to be a number; give 0 where there is none")
    return [[float(v) for v in r] for r in given]


def excluded_expense(a: Mapping[str, list[list[float]]]) -> float:
    """Pages 4.1 and 4.2: excluded expenses to countrywide premium, the average of three years (10 CCR 2644.10)."""
    ratios = []
    for y in range(3):
        subject, rest = a["premium under Proposition 103"][0][y], a["premium under Proposition 103"][1][y]
        if not subject + rest > 0:
            raise ValueError("premium under Proposition 103: every year needs countrywide premium")
        size = math.log10(max(subject / 1e6, 70.0))
        pay = sum(max(sum(a["executive pay"][k][2 * y:2 * y + 2]) - 1077 * 10 ** (x + b * size), 0.0) for k, (x, b) in enumerate(PAY))
        other = sum(a[k][0][y] for k in ("political spending", "bad faith", "discrimination defense", "fines", "affiliate payments"))
        ratios.append((pay + a["advertising"][0][2 * y] + other) / (subject + rest))
    return sum(ratios) / 3


def investment_return(a: Mapping[str, list[list[float]]], p: Published) -> tuple[float, float]:
    """Pages 3.1 and 3.2: the yield on reserves and surplus, and the tax rate on it (10 CCR 2644.20)."""
    bonds, (stock, preferred, loans, estate, cash, other) = a["bonds"], (r[0] for r in a["other investments"])
    spans = (slice(0, 1), slice(1, 3), slice(3, 5))  # one year or less, up to ten, longer
    held = lambda rows: [sum(sum(bonds[r][s]) for r in rows) for s in spans]
    government, exempt, taxable = held((0,)), held((2,)), held((1, 3, 4, 5, 6, 7))
    taxable[2] += a["bond funds"][0][0]
    amounts = dict(zip((name for name, _ in ASSETS), (*government, *taxable, *exempt, stock, stock, preferred, loans, estate, cash, other, other)))
    income = {k: v * p.yields[k] for k, v in amounts.items()}
    expense, base = a["investment expense"][0][0], sum(r[0] for r in a["reserves and surplus"])
    net = sum(income.values()) - expense
    if not net > 0 or not base > 0:
        raise ValueError("the investments have to earn more than they cost, and reserves and surplus have to be more than 0")
    return net / base, (sum(v * p.tax[k] for k, v in income.items()) - expense * p.expense_tax) / net


__all__ = ["ASSETS", "Company", "DAMAGE", "LIABILITY", "NEEDS", "Published", "line_of", "published"]
