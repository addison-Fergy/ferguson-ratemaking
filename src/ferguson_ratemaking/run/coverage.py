"""Everything a person needs to choose one coverage's growth rate, in one place.

``coverage_view(run, "BI")`` gathers the trends the state allows with the
change each would give and what that does to the whole filing, the band that
past misses put round the engine's recommendation, the history, what the
industry shows, what the carrier has said, and who chose what and why. It is
plain data (``to_dict``) for a screen or a worksheet, and changes nothing.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import pandas as pd

from ..trend import exponential_fit
from .context import Context
from .filing import Decision, FilingRun
from .growth import CALIFORNIA_WINDOWS, points_in
from .industry import STALE, quarters_behind
from .misses import Band, band


@dataclass(frozen=True)
class Option:
    trend: str
    premium_trend: str
    loss: float  # a year
    premium: float
    net: float
    credibility: float | None
    change: float  # the highest permitted change it gives, or the indicated one where no state sets a range
    overall: float  # the same for the whole filing, with every other coverage as it stands
    in_band: bool | None  # whether its net growth lies where past outcomes did; None where there is no band
    recommended: bool
    chosen: bool


@dataclass(frozen=True)
class Industry:
    given: bool
    note: str
    through: pd.Timestamp | None = None
    quarters_behind: int = 0
    growth: Mapping[str, float] | None = None  # yearly growth in industry losses per car, by the window it was fitted to


@dataclass(frozen=True)
class CoverageView:
    coverage: str
    share: float  # of premium at current rates
    change: float  # with what is chosen now
    overall: float
    loss: float  # the growth in use
    premium: float
    net: float
    options: tuple[Option, ...]  # lowest net growth first
    limited: bool  # whether a state's rule limits them
    growth_band: Band | None
    change_band: Band | None
    history: pd.DataFrame  # by quarter, rolling four quarters: frequency, severity, average premium, loss ratio at current rates
    reasons: tuple[str, ...]  # why the engine recommends what it does
    evidence: tuple[str, ...]  # what else in the data bears on it
    industry: Industry
    context: tuple[Context, ...]
    decisions: tuple[Decision, ...]  # loss trend, premium trend and filed change
    needs_choice: bool  # whether someone still has to choose, with a reason

    @property
    def recommended(self) -> Option | None:
        return next((o for o in self.options if o.recommended), None)

    @property
    def chosen(self) -> Option | None:
        """The option in use. None when the growth was entered by hand."""
        return next((o for o in self.options if o.chosen), None)

    def to_dict(self) -> dict[str, Any]:
        """Plain values for JSON: dates as text, numbers that do not exist as None."""
        d = asdict(self)
        d["history"] = self.history.to_dict("records")
        d["context"] = [asdict(x) | {"id": x.id} for x in self.context]
        for k in ("growth_band", "change_band"):
            b = getattr(self, k)
            if b is not None:
                d[k] |= {"thin": b.thin, "basis": b.basis}
        return _plain(d)


def coverage_view(run: FilingRun, coverage: str) -> CoverageView:
    if coverage not in run.settings.coverages:
        raise KeyError(f"'{coverage}' is not a coverage of this run")
    i, t, p, view = run[f"indication/{coverage}"], run[f"trend/{coverage}"], run[f"premium trend/{coverage}"], run[f"growth/{coverage}"]
    now = lambda x: x.credibility_weighted_change if x.permitted is None else x.permitted.maximum
    share, change = run.shares[coverage], now(i)
    overall = sum(run.shares[c] * now(run[f"indication/{c}"]) for c in run.settings.coverages)
    bands = run.growth_band(coverage)
    options = () if view is None else tuple(
        Option(r["trend"], r["premium trend"], r["loss"], r["premium"], r["net"], r["credibility"], r["change"], overall + share * (r["change"] - change),
               None if bands is None else bands[0].low <= r["net"] <= bands[0].high, r["recommended"], r["chosen"])
        for r in run.growth_options(coverage))
    names = (f"loss trend/{coverage}", f"premium trend/{coverage}", f"filed change/{coverage}")
    by_name = {d.item: d for d in run.decisions()}
    return CoverageView(
        coverage, share, change, overall, t.annual, p.annual, (1 + t.annual) / (1 + p.annual) - 1, options, bool(view is not None and view.options),
        *(bands or (None, None)), _history(t, p), () if view is None else view.reasons, _evidence(t, p, options), _industry(run, coverage),
        tuple(x for x in run.context if coverage in x.coverages), tuple(by_name[n] for n in names if n in by_name), names[0] in run.needs_choice)


def overall_band(run: FilingRun) -> Band | None:
    """The band for the whole filing. ``thin`` says it rests on few filings; misses on one coverage partly cancel those on another."""
    s = run.settings
    bands = [run.growth_band(c) for c in s.coverages]
    if any(b is None for b in bands):
        return None
    return band("book", sum(run.shares[c] * b[1].centre for c, b in zip(s.coverages, bands)), bands[0][1].years_ahead)  # type: ignore[index]


def _history(t: Any, p: Any) -> pd.DataFrame:
    keep = [k for k in ("quarter_end", "claims", "loss", "frequency", "reported_frequency", "severity", "closed_severity", "pure_premium") if k in t.data]
    f = t.data[keep].copy()
    if len(p.data) and "quarter_end" in f:
        f = f.merge(p.data[["quarter_end", "average_premium"]].rename(columns={"average_premium": "premium_at_current_rates"}), how="left", on="quarter_end")
        f["loss_to_premium"] = f.pure_premium / f.premium_at_current_rates
    return f.reset_index(drop=True)


def _evidence(t: Any, p: Any, options: tuple[Option, ...]) -> tuple[str, ...]:
    out = [*t.concerns, *p.concerns]
    if len(options) > 1:
        out.append(f"the trends offered would put the change anywhere from {min(o.change for o in options):+.1%} to {max(o.change for o in options):+.1%}")
    return tuple(out)


def _industry(run: FilingRun, c: str) -> Industry:
    if c not in run.sources.industry:
        z = run[f"indication/{c}"].credibility
        return Industry(False, "no industry losses are given for this coverage" + (f", and its own claims have {z:.0%} credibility" if z < 1 else ""))
    series = run[f"industry trend/{c}"]
    end = pd.Timestamp(series.data.quarter_end.iloc[-1])
    late = quarters_behind(end, run.settings.valuation)
    grow = {}
    for n in CALIFORNIA_WINDOWS.points:
        x = series.data.pure_premium.iloc[-n:]
        if len(x) == n and (x > 0).all():
            grow[f"{n} points"] = exponential_fit(x.tolist(), 4, n).annual_change
    text = f"industry losses run through {end.date()}"
    if late >= STALE:
        text += f", {late} quarters before the carrier's own; a trend that turned since then does not show"
    of = points_in(run[f"trend/{c}"].label)
    if of is not None and f"{of} points" in grow:
        text += f"; over the same {of} points they grew {grow[f'{of} points']:+.1%} a year"
    return Industry(True, text, end, late, grow)


def _plain(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if x is None or x is pd.NaT:
        return None
    if isinstance(x, pd.Timestamp):
        return x.date().isoformat()
    if hasattr(x, "item"):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


__all__ = ["CoverageView", "Industry", "Option", "coverage_view", "overall_band"]
