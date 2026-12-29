"""The table behind a class plan, from raw policy and claim records.

``build_experience`` turns policy transactions and claims into a row for every
combination of rating categories: exposure, claims and loss by coverage. That
is what ``classplan.analyze`` reads.

* A vehicle's cover is cut into pieces wherever something about it changed, so
  a claim meets the categories in effect on the day of the loss, and exposure
  is split the same way.
* The adjustments the class plan instructions ask for are made claim by claim,
  in this order: growth to one date, the cap at the minimum limits for
  liability, development to the final amount, and division by the factors of
  things that are not rating factors, such as the deductible and the symbol.
* Nothing is dropped silently. Claims without cover on the day of the loss,
  blank categories and exposure that differs from the policy file's own total
  are findings, and an adjustment that was not asked for is listed as open.

``claims`` in the result is the number actually reported, because credibility
rests on it. Only ``loss`` is adjusted.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..development import age_to_ultimate, volume_weighted_average
from ..plan.expressions import Attr
from ..plan.model import Plan
from ..plan.tables import Band, Table, TableError
from .aggregate import Cap, _date, claims_as_of, loss_summary, premium_by_period, triangle, year_of
from .schema import DataException

NEED = ("policy_id", "risk_id", "coverage", "booked_date", "effective_date", "expiration_date", "written_exposure")
OPEN = {  # adjustment not made -> what is left to do
    "limit": "cap liability losses at the minimum limits",
    "common": "put physical damage losses on one deductible and adjust them for the vehicle",
}
TOLERANCE = 0.001  # exposure may differ this much from the policy file's own total
FEW_LOST = 0.01  # share of claims without cover that is worth a warning; more is an error


@dataclass(frozen=True)
class Limit:
    """A liability limit: for each claim, and for all claims of one accident where they share an ``occurrence_id``."""

    each: float
    accident: float | None = None

    def __post_init__(self) -> None:
        if not self.each > 0 or (self.accident is not None and self.accident < self.each):
            raise ValueError("a limit must be above zero, and the accident's limit at least the claim's")


# Vehicle Code 16056, as amended by SB 1107: 30/60/15 for policies issued or renewed from January 1, 2025
CALIFORNIA_MINIMUM: Mapping[str, Limit] = {"BI": Limit(30_000, 60_000), "PD": Limit(15_000)}


@dataclass(frozen=True)
class Adjustments:
    """What is done to the losses. Anything left out is named in ``ClassExperience.open``.

    ``trend`` holds the yearly growth in claim frequency and in average claim by
    coverage. ``development`` is by coverage and accident year; without it the
    factors come from the claims themselves, capped the same way. ``divide_by``
    names, by coverage, the plan's tables whose factors are taken out of the
    losses because they are not rating factors.
    """

    limits: Mapping[str, Limit] = field(default_factory=dict)
    trend: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    trend_to: Any = None  # default: the middle of the last year
    development: Mapping[tuple[str, int], float] | None = None
    divide_by: Mapping[str, Sequence[str]] = field(default_factory=dict)
    include_defense: bool = True  # defense costs, outside the limits
    include_catastrophes: bool = False
    net_of_recoveries: bool = True


@dataclass(frozen=True)
class Bands:
    """Ranges that turn a number, such as 8,432 miles, into the plan's category."""

    ranges: tuple[Band, ...]
    closed: str = "both"

    def label(self, v: Any) -> str | None:
        try:
            x = float(str(v).replace(",", ""))
        except ValueError:
            return None
        return next((str(b) for b in self.ranges if b.contains(x, self.closed)), None)


def bands_from_plan(plan: Plan, tables: Sequence[str]) -> dict[str, Bands]:
    """The ranges of tables such as "annual mileage", by the policy field they read."""
    out: dict[str, Bands] = {}
    for name in tables:
        for t in plan.tables:
            if t.name != name and not any(t.name == f"{c} {name}" for c in plan.coverages):
                continue
            for i, k in enumerate(t.keys):
                if k.kind == "range":
                    column = getattr(k.expr, "name", k.name)
                    now = Bands(tuple(dict.fromkeys(cells[i] for cells, _ in t.rows if isinstance(cells[i], Band))), k.closed)
                    if out.setdefault(column, now) != now:
                        raise ValueError(f"the tables for '{name}' do not all use the same ranges; analyze them one coverage at a time")
    return out


@dataclass(frozen=True)
class ClassExperience:
    table: pd.DataFrame  # coverage, exposure, claims, loss and the rating columns
    columns: tuple[str, ...]
    begin: date
    end: date
    as_of: date
    adjustments: Adjustments
    steps: pd.DataFrame  # by coverage: the losses after each adjustment
    development: Mapping[tuple[str, int], float]
    lost: pd.DataFrame  # claims without cover on the day of the loss, left out
    findings: tuple[DataException, ...]
    open: Mapping[str, tuple[str, ...]]  # adjustments still to be made -> coverages

    @property
    def coverages(self) -> tuple[str, ...]:
        return tuple(self.steps.index)

    @property
    def ok(self) -> bool:
        return not any(f.severity == "error" for f in self.findings)

    def answers(self, names: Mapping[str, str] | None = None) -> dict[str, str]:
        """What Exhibit 1 has to say about the data, as far as it was done here."""
        say, a = names or {}, self.adjustments
        listed = lambda cs: _join([say.get(c, c) for c in cs])
        day = lambda d: f"{d:%B} {d.day}, {d.year}"
        cats = "Catastrophe claims are included." if a.include_catastrophes else "Claims marked as catastrophes are left out."
        out = {"experience": f"The data are the insurer's own policies and claims with losses from {day(self.begin)} to {day(self.end)}, as known on {day(self.as_of)}. {cats}"}
        done = []
        if a.trend:
            done.append(f"Losses of {listed([c for c in self.coverages if c in a.trend])} were brought to the cost level of {day(_day(a.trend_to))}.")
        for c, m in a.limits.items():
            if c in self.coverages:
                done.append(f"{say.get(c, c)} losses were capped at ${m.each:,.0f} a claim" + (f" and ${m.accident:,.0f} an accident." if m.accident else "."))
        done.append("Losses were developed to their expected final amount by accident year.")
        for c, ts in a.divide_by.items():
            if c in self.coverages and ts:
                done.append(f"{say.get(c, c)} losses were divided by the current factors for {_join([t.removeprefix(c + ' ') for t in ts])}, which puts every vehicle on the same terms.")
        if not self.open:
            out["loss adjustments"] = " ".join(done)
        return out


def build_experience(
    policy_transactions: pd.DataFrame,
    claims: pd.DataFrame,
    claim_transactions: pd.DataFrame,
    columns: Sequence[str],
    as_of: Any,
    *,
    end: Any = None,
    years: int = 3,
    coverages: Sequence[str] | None = None,
    adjustments: Adjustments | None = None,
    bands: Mapping[str, Bands] | None = None,
    plan: Plan | None = None,
    liability: Sequence[str] = ("BI", "PD"),
    physical_damage: Sequence[str] = ("Comp", "Coll"),
) -> ClassExperience:
    """The class plan table for ``years`` accident years ending on ``end`` (default: the latest that ``as_of`` covers).

    The three frames are the standard tables of ``data.schema``. ``columns`` are
    the rating columns, and the ZIP code when bands are built; keep them on the
    policy table with ``ColumnMapping.keep``. ``plan`` is the current rating
    plan, needed only for ``divide_by``.
    """
    a, bands, cut = adjustments or Adjustments(), dict(bands or {}), _date(as_of)
    last = _date(end) if end is not None else pd.Timestamp(cut.year if (cut.month, cut.day) == (12, 31) else cut.year - 1, 12, 31)
    after = last + pd.Timedelta(days=1)
    if after.day != 1 or (cut + pd.Timedelta(days=1)).day != 1:
        raise ValueError("end and as_of must be month ends")
    if last > cut:
        raise ValueError("the experience cannot end after the day the data were taken")
    if years < 1:
        raise ValueError("the experience needs at least one year")
    first = after - pd.DateOffset(years=years)
    a = replace(a, trend_to=_day(a.trend_to) if a.trend_to is not None else (after - pd.DateOffset(months=6)).date())
    columns, coverages = tuple(columns), tuple(coverages or dict.fromkeys(policy_transactions.coverage.dropna()))
    _have(policy_transactions, NEED, "the policy table")
    _have(claims, ("claim_id", "policy_id", "coverage", "loss_date", "report_date"), "the claims table")
    extra = _divide_columns(a, plan, coverages)
    _have(policy_transactions, (*columns, *extra), "the policy table", " (keep it when the file is loaded, with ColumnMapping.keep)")
    findings: list[DataException] = []
    t = policy_transactions[policy_transactions.coverage.isin(coverages) & (policy_transactions.booked_date <= cut)].reset_index(drop=True)
    if t.empty:
        raise ValueError("the policy table has nothing for these coverages")
    for c in NEED:
        if t[c].isna().any():
            raise ValueError(f"{int(t[c].isna().sum())} policy rows have no {c}; settle the data exceptions first")
    pieces = _pieces(t, first, after, findings)
    _tie(t, pieces, cut, first, after, findings)
    attributes = list(dict.fromkeys((*columns, *extra)))
    for c in attributes:
        pieces[c] = t[c].to_numpy(object)[pieces.row]
    for c, b in bands.items():
        if c in columns:
            pieces[c] = pieces[c].map({v: b.label(v) for v in pieces[c].dropna().unique()})
    for c in columns:
        blank = pieces[c].isna()
        if blank.any():
            findings.append(DataException("blank category", "error", "policy_transactions", f"{c}: {pieces.exposure[blank].sum():,.1f} of {pieces.exposure.sum():,.1f} exposures have no category, or one outside the plan's ranges", int(blank.sum()),
                                          tuple(map(str, t.policy_id.to_numpy()[pieces.row[blank]][:5]))))
    known = _claims(claims, claim_transactions, cut, first, last, coverages, a)
    known, lost = _match(known, pieces)
    if len(lost):
        share = len(lost) / (len(known) + len(lost))
        findings.append(DataException("claim without cover", "error" if share > FEW_LOST else "warning", "claims", f"{len(lost):,} claims ({share:.1%}) have no vehicle with that coverage on the day of the loss; they are left out",
                                      len(lost), tuple(map(str, lost.claim_id[:5])), float((lost.incurred_loss + lost.incurred_alae).sum())))
    if "occurrence_id" not in claims and any(m.accident for m in a.limits.values()):
        findings.append(DataException("no accident number", "note", "claims", "claims do not say which accident they come from, so only the limit for each claim is applied"))
        a = replace(a, limits={k: Limit(m.each) for k, m in a.limits.items()})
    begins = first.month
    factors = dict(a.development) if a.development is not None else _development(claims, claim_transactions, cut, first, last, coverages, a, begins, findings)
    known, steps = _adjust(known, pieces, a, factors, plan, coverages, begins)
    keys = ["coverage", *columns]
    x = pieces.groupby(keys, dropna=False, sort=True).exposure.sum()
    y = known.assign(claims=1.0).groupby([known.coverage, *(pieces[c].to_numpy()[known.piece] for c in columns)], dropna=False)[["claims", "loss"]].sum()
    y.index = y.index.set_names(keys)
    table = x.to_frame().join(y).fillna({"claims": 0.0, "loss": 0.0}).reset_index()
    table["coverage"] = pd.Categorical(table.coverage, coverages, ordered=True)
    table = table.sort_values(keys, kind="stable").assign(coverage=lambda d: d.coverage.astype(object)).reset_index(drop=True)
    steps.insert(0, "exposure", pieces.groupby("coverage").exposure.sum().reindex(steps.index).fillna(0.0))
    todo = {"limit": tuple(c for c in coverages if c in liability and c not in a.limits), "common": tuple(c for c in coverages if c in physical_damage and not a.divide_by.get(c))}
    return ClassExperience(table, columns, first.date(), last.date(), cut.date(), a, steps, factors, lost, tuple(findings), {k: v for k, v in todo.items() if v})


# ---- exposure ----------------------------------------------------------------------------


def _pieces(t: pd.DataFrame, first: pd.Timestamp, after: pd.Timestamp, findings: list[DataException]) -> pd.DataFrame:
    """Every stretch of cover in the period with nothing changing inside it, and the policy row that describes it.

    Works for carriers that book an endorsement as the difference and for those
    that take the old record off and put the new one on.
    """
    eff, exp = (t[c].to_numpy("datetime64[D]").astype(np.int64) for c in ("effective_date", "expiration_date"))
    if (exp < eff).any():
        raise ValueError(f"{int((exp < eff).sum())} transactions end before they begin")
    key = t.groupby(["policy_id", "risk_id", "coverage"], sort=False).ngroup().to_numpy()
    x = t.written_exposure.to_numpy(float)
    run = exp > eff
    rate = np.where(run, x / np.maximum(exp - eff, 1), 0.0)
    kind = t.transaction_type.to_numpy(object) if "transaction_type" in t else np.full(len(t), "")
    order = np.lexsort((np.arange(len(t)), t.booked_date.to_numpy("datetime64[D]").astype(np.int64)))
    place = np.empty(len(t), np.int64)
    place[order] = np.arange(len(t))
    # a row that takes cover away does not say what the cover is
    tells = run & (x >= 0) & (kind != "cancellation")
    rows = np.arange(len(t))
    events = pd.DataFrame({"key": np.concatenate([key[run], key[run]]), "day": np.concatenate([eff[run], exp[run]]), "rate": np.concatenate([rate[run], -rate[run]]),
                           "row": np.concatenate([np.where(tells, rows, -1)[run], np.full(run.sum(), -1)]), "place": np.concatenate([place[run], np.full(run.sum(), -1)])})
    events = events.sort_values(["key", "day", "place"], kind="stable")
    e = events.groupby(["key", "day"], sort=True).rate.sum().reset_index()
    said = events[events.row >= 0].drop_duplicates(["key", "day"], keep="last")[["key", "day", "row"]]
    e = e.merge(said, on=["key", "day"], how="left")
    e["on"] = e.groupby("key").rate.cumsum()
    e["row"] = e.groupby("key").row.ffill()
    e["stop"] = e.groupby("key").day.shift(-1)
    e = e[e.stop.notna()]
    lo, hi = (int(d.to_datetime64().astype("datetime64[D]").astype(np.int64)) for d in (first, after))
    e = e.assign(start=e.day.clip(lower=lo), stop=e.stop.astype(np.int64).clip(upper=hi))
    e = e[e.stop > e.start]
    below = e.on < -1e-9
    if below.any():
        findings.append(DataException("cover below zero", "warning", "policy_transactions", "more cover was taken off than was ever put on; those days are left out", int(below.sum()),
                                      tuple(map(str, t.policy_id.to_numpy()[np.unique(key, return_index=True)[1][e.key[below]]][:5]))))
    e = e[(e.on > 1e-9) & e.row.notna()]
    out = e.assign(exposure=e.on * (e.stop - e.start), row=e.row.astype(np.int64))[["row", "start", "stop", "exposure"]].reset_index(drop=True)
    for c in ("policy_id", "risk_id", "coverage"):
        out[c] = t[c].to_numpy(object)[out.row]
    return out


def _tie(t: pd.DataFrame, pieces: pd.DataFrame, cut: pd.Timestamp, first: pd.Timestamp, after: pd.Timestamp, findings: list[DataException]) -> None:
    """The pieces against the exposure the indication earns from the same rows."""
    p = t.assign(written_premium=0.0)
    m = premium_by_period(p, cut, period="M")
    want = m[(m.period_start >= first) & (m.period_start < after)].groupby("coverage").earned_exposure.sum()
    have = pieces.groupby("coverage").exposure.sum()
    for c, w in want.items():
        h = float(have.get(c, 0.0))
        if abs(h - w) > TOLERANCE * max(abs(w), 1.0):
            findings.append(DataException("exposure does not tie", "error", "policy_transactions", f"{c}: {h:,.1f} exposures by category against {w:,.1f} earned in the policy file"))


# ---- claims --------------------------------------------------------------------------------


def _claims(claims: pd.DataFrame, transactions: pd.DataFrame, cut: pd.Timestamp, first: pd.Timestamp, last: pd.Timestamp, coverages: Sequence[str], a: Adjustments) -> pd.DataFrame:
    c = claims[claims.coverage.isin(coverages) & (claims.loss_date >= first) & (claims.loss_date <= last)]
    if not a.include_catastrophes and "cat_code" in c:
        c = c[c.cat_code.isna()]
    known = claims_as_of(c, transactions[transactions.claim_id.isin(c.claim_id)], cut, net_of_recoveries=a.net_of_recoveries).reset_index(drop=True)
    return known.assign(incurred_loss=known.paid_loss + known.case_loss, incurred_alae=(known.paid_alae + known.case_alae) if a.include_defense else 0.0)


def _match(c: pd.DataFrame, pieces: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The piece of cover each claim falls in.

    A claim that does not name its vehicle is matched when the policy had only
    one with that coverage on the day.
    """
    c = c.assign(day=c.loss_date.to_numpy("datetime64[D]").astype(np.int64), piece=-1)
    p = pieces[["policy_id", "risk_id", "coverage", "start", "stop"]].assign(at=np.arange(len(pieces)))
    risk = c.risk_id if "risk_id" in c else pd.Series(None, index=c.index, dtype=object)
    for named in (True, False):
        some = c[risk.notna() if named else risk.isna()]
        if some.empty:
            continue
        keys = ["policy_id", "coverage", *(["risk_id"] if named else [])]
        hit = some.reset_index()[["index", "day", *keys]].merge(p if named else p.drop(columns="risk_id"), on=keys)
        hit = hit[(hit.start <= hit.day) & (hit.day < hit.stop)]
        hit = hit[~hit["index"].duplicated(keep=False)]
        c.loc[hit["index"], "piece"] = hit["at"].to_numpy()
    found = c.piece >= 0
    return c[found].reset_index(drop=True), c[~found].drop(columns=["day", "piece"]).reset_index(drop=True)


def _capped(c: pd.DataFrame, limits: Mapping[str, Limit]) -> np.ndarray:
    loss = c.loss.to_numpy(float).copy()
    for cov, m in limits.items():
        mine = (c.coverage == cov).to_numpy()
        loss[mine] = np.minimum(loss[mine], m.each)
        if m.accident is not None and "occurrence_id" in c:
            event = c.occurrence_id.where(c.occurrence_id.notna(), c.claim_id)[mine]
            whole = pd.Series(loss[mine], index=event.index).groupby(event).transform("sum").to_numpy()
            loss[mine] *= np.where(whole > m.accident, m.accident / np.where(whole > 0, whole, 1.0), 1.0)
    return loss


def _adjust(c: pd.DataFrame, pieces: pd.DataFrame, a: Adjustments, development: Mapping[tuple[str, int], float], plan: Plan | None, coverages: Sequence[str], begins: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    to, sums = pd.Timestamp(a.trend_to), {}
    note = lambda name, v: sums.__setitem__(name, pd.Series(v, dtype=float).groupby(c.coverage.to_numpy()).sum())
    note("claims", np.ones(len(c)))
    note("reported", c.incurred_loss.to_numpy(float) + c.incurred_alae.to_numpy(float))
    time = (to - c.loss_date).dt.days.to_numpy() / 365.25
    often, size = ((1.0 + c.coverage.map({k: v[i] for k, v in a.trend.items()}).astype(float).fillna(0.0).to_numpy()) ** time for i in (0, 1))
    c = c.assign(loss=c.incurred_loss.to_numpy(float) * size)
    defense = c.incurred_alae.to_numpy(float) * size
    note("trended", (c.loss + defense) * often)
    c["loss"] = _capped(c, a.limits)
    loss = (c.loss + defense) * often
    note("capped", loss)
    year = year_of(c.loss_date, begins)
    gone = sorted({(k, int(y)) for k, y in zip(c.coverage, year)} - set(development))
    if gone:
        raise ValueError(f"no development factor for {gone[0][0]}, {gone[0][1]}")
    loss = loss * np.array([development[k, int(y)] for k, y in zip(c.coverage, year)], float)
    note("developed", loss)
    loss = loss / _divisor(c, pieces, a, plan)
    note("adjusted", loss)
    steps = pd.DataFrame(sums).reindex(list(coverages)).fillna(0.0)
    return c.assign(loss=loss), steps


def _development(claims: pd.DataFrame, transactions: pd.DataFrame, cut: pd.Timestamp, first: pd.Timestamp, last: pd.Timestamp, coverages: Sequence[str], a: Adjustments, begins: int, findings: list[DataException]) -> dict[tuple[str, int], float]:
    """Expected final over reported to date, by coverage and accident year, from every year the claims file has."""
    out, years = {}, range(first.year + (begins > 1), last.year + 1)
    measure = ("incurred_loss", "incurred_alae") if a.include_defense else ("incurred_loss",)
    c = claims if a.include_catastrophes or "cat_code" not in claims else claims[claims.cat_code.isna()]
    for k in coverages:
        mine = c[(c.coverage == k) & (c.loss_date <= cut)]
        try:
            limit = a.limits.get(k)
            s = loss_summary(mine, transactions[transactions.claim_id.isin(mine.claim_id)], cut, cap=Cap(limit.each) if limit else None, net_of_recoveries=a.net_of_recoveries, year_begins=begins)
            tri = triangle(s, measure, cat=None)
            links = []
            for j in range(len(tri.ages) - 1):
                try:
                    links.append(volume_weighted_average(tri, j))
                except (ValueError, ZeroDivisionError):
                    links.append(1.0)
            ultimate = dict(zip(tri.ages, age_to_ultimate(links, tail=1.0)))
            for y in years:
                out[k, y] = ultimate[tri.ages[len(tri.rows[y]) - 1]] if y in tri.rows else 1.0
        except ValueError as e:
            findings.append(DataException("no development", "warning", "claims", f"{k}: losses are used as reported, because {e}"))
            out |= {(k, y): 1.0 for y in years}
    return out


# ---- things that are not rating factors ------------------------------------------------------


def _divide_columns(a: Adjustments, plan: Plan | None, coverages: Sequence[str]) -> list[str]:
    if any(a.divide_by.values()) and plan is None:
        raise ValueError("dividing losses by the plan's factors needs the current rating plan")
    out = []
    for c, names in a.divide_by.items():
        for n in names if c in coverages else ():
            for k in plan.table(n).keys:  # type: ignore[union-attr]
                if k.name == "coverage":
                    continue
                if not isinstance(k.expr, Attr):
                    raise ValueError(f"table '{n}' does not read a policy field directly, so losses cannot be divided by it")
                out.append(k.expr.name)
    return out


def _divisor(c: pd.DataFrame, pieces: pd.DataFrame, a: Adjustments, plan: Plan | None) -> np.ndarray:
    out = np.ones(len(c))
    for cov, names in a.divide_by.items():
        mine = np.flatnonzero((c.coverage == cov).to_numpy())
        for n in names if len(mine) else ():
            t: Table = plan.table(n)  # type: ignore[union-attr]
            at = pieces.iloc[c.piece.to_numpy()[mine]]
            cells = [[cov] * len(mine) if k.name == "coverage" else at[k.expr.name].tolist() for k in t.keys]
            for i, key in zip(mine, zip(*cells)):
                try:
                    v = t.value(*(float(str(x).replace(",", "")) if k.kind != "exact" else x for x, k in zip(key, t.keys)))
                except (TableError, ValueError):
                    raise ValueError(f"table '{n}' has no factor for {', '.join(map(str, key))}, which claim {c.claim_id.iloc[i]} needs") from None
                if not v > 0:
                    raise ValueError(f"table '{n}' has a factor of {v} for {', '.join(map(str, key))}")
                out[i] *= v
    return out


# ---- small things -----------------------------------------------------------------------------


def _have(frame: pd.DataFrame, columns: Sequence[str], what: str, hint: str = "") -> None:
    gone = [c for c in dict.fromkeys(columns) if c not in frame]
    if gone:
        raise ValueError(f"{what} has no column {', '.join(gone)}{hint}")


def _day(d: Any) -> date:
    return _date(d).date()


def _join(words: Sequence[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1] if words else ""


__all__ = ["Adjustments", "Bands", "CALIFORNIA_MINIMUM", "ClassExperience", "Limit", "OPEN", "bands_from_plan", "build_experience"]
