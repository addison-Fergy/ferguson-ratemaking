"""The industry's losses, to set a carrier's own trend beside.

California asks for them wherever a coverage has too few claims to stand on its
own. ``industry_losses`` gives the bundled series, under the run's coverage
names, as the ``industry_losses`` table of a run:

    tables["industry_losses"] = industry_losses({"BI": "BI", "Comp": "Comp"}, valuation=date(2025, 12, 31))

A carrier with a later or closer series should use its own instead.
"""
from __future__ import annotations

from functools import lru_cache
from importlib import resources
from typing import Any, Mapping

import pandas as pd

SERIES = {"BI": ("BI",), "PD": ("PD",), "BIPD": ("BI", "PD"), "Comp": ("Comp",), "Coll": ("Coll",)}
SOURCE = "ISO Fast Track, California private passenger auto, from the standard exhibits of public rate filings"
STALE = 2  # quarters without industry data before the valuation date that are worth saying


@lru_cache(maxsize=1)
def _bundled() -> pd.DataFrame:
    with resources.files(__package__).joinpath("data/industry_ca_personal_auto.csv").open() as f:
        return pd.read_csv(f, comment="#", parse_dates=["period_start"])


def industry_losses(coverages: Mapping[str, str], *, valuation: Any = None) -> pd.DataFrame:
    """``coverages``: the run's coverage -> BI, PD, BIPD (both together), Comp or Coll. One series may serve several.

    Medical payments, uninsured motorist and smaller coverages have no series here. Name the closest one
    for them only as a judgment, and say so.
    """
    odd = sorted(set(coverages.values()) - set(SERIES))
    if odd:
        raise ValueError(f"there is no industry series called {', '.join(odd)}; choose from {', '.join(SERIES)}")
    all_, out = _bundled(), []
    for name, series in coverages.items():
        d = all_[all_.coverage.isin(SERIES[series])].groupby("period_start", as_index=False).agg(earned_exposure=("earned_exposure", "first"), claims=("claims", "sum"), loss=("loss", "sum"))
        out.append(d.astype({"earned_exposure": float, "claims": float, "loss": float}).assign(coverage=name))
    f = pd.concat(out, ignore_index=True)
    if valuation is not None:
        f = f[f.period_start + pd.DateOffset(months=3) <= pd.Timestamp(valuation) + pd.Timedelta(days=1)].reset_index(drop=True)
    return f


# California fires with auto claims: first day, last day, name. The code for them is often missing from a claim file.
EVENTS = (("2017-10-08", "2017-10-12", "October 2017 North Bay fires"), ("2017-12-04", "2017-12-10", "December 2017 Thomas Fire"),
          ("2018-11-08", "2018-11-12", "November 2018 Camp and Woolsey fires"), ("2020-08-16", "2020-08-22", "August 2020 lightning fires"),
          ("2025-01-07", "2025-01-12", "January 2025 Los Angeles fires"))


@lru_cache(maxsize=1)
def benchmark() -> dict[str, tuple[tuple[str, float], ...]]:
    """The industry's average paid claim by coverage and quarter, for the data checks that ask whether a claim file looks like auto claims."""
    f = _bundled()
    return {c: tuple((str(q.date()), round(l / n, 2)) for q, l, n in zip(g.period_start, g.loss, g.claims)) for c, g in f.groupby("coverage")}


def plausibility_checks(line: str) -> dict[str, Any]:
    """What ``standard_checks`` can compare a file with, for a line there is industry data for."""
    return {"benchmark": benchmark(), "events": EVENTS} if line == "personal auto" else {}


def quarters_behind(last_quarter_end: Any, valuation: Any) -> int:
    """Whole quarters between the last industry quarter and the valuation date."""
    a, b = pd.Timestamp(last_quarter_end), pd.Timestamp(valuation)
    return max(((b.year - a.year) * 12 + b.month - a.month) // 3, 0)


__all__ = ["EVENTS", "SERIES", "SOURCE", "STALE", "benchmark", "industry_losses", "plausibility_checks", "quarters_behind"]
