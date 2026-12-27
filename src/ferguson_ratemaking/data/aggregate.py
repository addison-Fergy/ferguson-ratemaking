"""From transactions to the numbers an indication uses (W&M ch. 3 to 6).

Policy transactions earn evenly over their own effective period, so an
endorsement or cancellation earns from the day it takes effect. Claim
transactions are read as of each valuation date, so a triangle shows what was
known then. ``as_of`` leaves out anything booked later.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ..development import Triangle

PERIODS = {"Y": 12, "H": 6, "Q": 3, "M": 1}
LOSSES = ("paid_loss", "paid_alae", "case_loss", "case_alae")
COUNTS = ("reported", "closed", "closed_with_pay", "closed_no_pay", "open")


def _date(d: Any) -> pd.Timestamp:
    return pd.Timestamp(d).normalize()


def period_start(dates: pd.Series, months: int, year_begins: int = 1) -> pd.Series:
    """First day of the period each date falls in. ``year_begins``: 7 for July fiscal years."""
    m = dates.dt.year * 12 + dates.dt.month - 1 - (year_begins - 1)
    first = (m // months) * months + (year_begins - 1)
    known = first.notna()
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    f = first[known].astype(int)
    out[known] = pd.to_datetime({"year": f // 12, "month": f % 12 + 1, "day": 1})
    return out


def year_of(dates: pd.Series, year_begins: int = 1) -> pd.Series:
    """The year each date belongs to, named for the calendar year it ends in: with ``year_begins`` 10, October 2022 is in 2023."""
    return dates.dt.year + (dates.dt.month >= year_begins).astype(int) - (1 if year_begins == 1 else 0)


def year_start(year: int, year_begins: int = 1) -> pd.Timestamp:
    """The first day of a year named as ``year_of`` names it."""
    return pd.Timestamp(int(year) - (year_begins > 1), year_begins, 1)


def year_lag(year_begins: int = 1) -> float:
    """How far such a year starts before January 1 of the year it is named for, in years."""
    return 0.0 if year_begins == 1 else (13 - year_begins) / 12


def _edges(first: pd.Timestamp, last: pd.Timestamp, months: int, year_begins: int) -> list[pd.Timestamp]:
    at = period_start(pd.Series([first]), months, year_begins)[0]
    out = [at]
    while out[-1] <= last:
        out.append(out[-1] + pd.DateOffset(months=months))
    return out


def _known(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    gone = [c for c in columns if c not in frame.columns]
    if gone:
        raise KeyError(f"the data has no column {', '.join(gone)}")
    for c in columns:
        if frame[c].isna().any():
            raise ValueError(f"{int(frame[c].isna().sum())} rows have no {c}; settle the data exceptions first")


def premium_by_period(
    transactions: pd.DataFrame,
    as_of: Any,
    *,
    period: str = "Y",
    by: Sequence[str] = ("coverage",),
    basis: str = "calendar",
    year_begins: int = 1,
) -> pd.DataFrame:
    """Written and earned premium and exposure.

    ``calendar``: written when booked, earned as time passes. ``policy``: both
    belong to the period the policy term began in (needs ``term_effective_date``).
    A transaction whose effective period has no length (a flat fee) earns at once.
    """
    if basis not in ("calendar", "policy"):
        raise ValueError("basis must be 'calendar' or 'policy'")
    by, months, cut = list(by), PERIODS[period], _date(as_of)
    need = ["booked_date", "effective_date", "expiration_date", "written_premium", "written_exposure", *by]
    _known(transactions, need + (["term_effective_date"] if basis == "policy" else []))
    t = transactions[transactions.booked_date <= cut]
    amounts = ["written_premium", "written_exposure"]
    if t.empty:
        raise ValueError(f"nothing was booked by {cut.date()}")
    eff, exp = t.effective_date.to_numpy("datetime64[D]").astype(np.int64), t.expiration_date.to_numpy("datetime64[D]").astype(np.int64)
    if (exp < eff).any():
        raise ValueError(f"{int((exp < eff).sum())} transactions end before they begin")
    span = np.maximum(exp - eff, 1)
    end = int((cut + pd.Timedelta(days=1)).to_datetime64().astype("datetime64[D]").astype(np.int64))

    def share(lo: int, hi: int) -> np.ndarray:
        inside = np.clip(np.minimum(exp, hi) - np.maximum(eff, lo), 0, None) / span
        return np.where(exp == eff, ((eff >= lo) & (eff < hi)).astype(float), inside)

    def add(frame: pd.DataFrame, start: Any, weight: np.ndarray, names: tuple[str, str]) -> pd.DataFrame:
        f = frame[by].copy()
        f["period_start"] = start
        for a, n in zip(amounts, names):
            f[n] = frame[a].to_numpy(float) * weight
        return f.groupby(["period_start", *by], dropna=False).sum()

    earned_names, written_names = ("earned_premium", "earned_exposure"), ("written_premium", "written_exposure")
    ones = np.ones(len(t))
    parts = []
    if basis == "policy":
        start = period_start(t.term_effective_date, months, year_begins).to_numpy()
        parts = [add(t, start, ones, written_names), add(t, start, share(-10 ** 9, end), earned_names)]
    else:
        parts.append(add(t, period_start(t.booked_date, months, year_begins).to_numpy(), ones, written_names))
        edges = _edges(min(t.effective_date.min(), t.booked_date.min()), cut, months, year_begins)
        for a, b in zip(edges, edges[1:]):
            lo, hi = (int(x.to_datetime64().astype("datetime64[D]").astype(np.int64)) for x in (a, b))
            w = share(lo, min(hi, end))
            hit = w != 0
            if hit.any():
                parts.append(add(t[hit], a, w[hit], earned_names))
    out = pd.concat(parts).groupby(level=list(range(len(by) + 1)), dropna=False).sum(min_count=1).fillna(0.0)
    return out.reset_index()[["period_start", *by, *written_names, *earned_names]]


def in_force(transactions: pd.DataFrame, on: Any, *, by: Sequence[str] = ("coverage",)) -> pd.DataFrame:
    """Annual premium and exposure units on cover at the end of a day."""
    d = _date(on)
    _known(transactions, ["effective_date", "expiration_date", "written_premium", "written_exposure", *by])
    t = transactions[(transactions.booked_date <= d) & (transactions.effective_date <= d) & (transactions.expiration_date > d)]
    years = (t.expiration_date - t.effective_date).dt.days / 365.0
    return (t[list(by)].assign(annual_premium=t.written_premium / years, exposure=t.written_exposure / years)
            .groupby(list(by), dropna=False).sum().reset_index())


# ---- claims ----------------------------------------------------------------------

def _running(claims: pd.DataFrame, transactions: pd.DataFrame, net: bool) -> pd.DataFrame:
    """Claim transactions with running paid totals, in date order."""
    _known(transactions, ["claim_id", "transaction_date", *LOSSES])
    if claims.claim_id.duplicated().any():
        raise ValueError(f"{int(claims.claim_id.duplicated().sum())} claim numbers appear twice; settle the data exceptions first")
    lost = ~transactions.claim_id.isin(claims.claim_id)
    if lost.any():
        raise ValueError(f"{int(lost.sum())} claim transactions have no claim; settle the data exceptions first")
    t = transactions.copy()
    if net and "recovered" in t:
        t["paid_loss"] = t.paid_loss - t.recovered.fillna(0.0)
    t = t.sort_values("transaction_date", kind="stable")
    t[["paid_loss", "paid_alae"]] = t.groupby("claim_id", sort=False)[["paid_loss", "paid_alae"]].cumsum()
    return t


def claims_as_of(claims: pd.DataFrame, transactions: pd.DataFrame, date: Any, *, net_of_recoveries: bool = True) -> pd.DataFrame:
    """Each claim known by a date: running paid, case reserve and status on that date."""
    return _as_of(claims, _running(claims, transactions, net_of_recoveries), _date(date))


def _as_of(claims: pd.DataFrame, running: pd.DataFrame, cut: pd.Timestamp) -> pd.DataFrame:
    last = running[running.transaction_date <= cut].drop_duplicates("claim_id", keep="last")[["claim_id", *LOSSES]]
    out = claims[claims.report_date <= cut].merge(last, on="claim_id", how="left")
    out[list(LOSSES)] = out[list(LOSSES)].fillna(0.0)
    out["is_closed"] = (out.close_date <= cut).fillna(False) if "close_date" in out else False
    return out


@dataclass(frozen=True)
class Cap:
    """Limit each claim's losses, and keep what is above as its own column."""

    amount: float
    include_alae: bool = False


def _origin(c: pd.DataFrame, origin: str, months: int, year_begins: int) -> pd.Series:
    col = {"accident": "loss_date", "report": "report_date", "policy": "policy_effective_date"}.get(origin)
    if col is None:
        raise ValueError("origin must be 'accident', 'report' or 'policy'")
    _known(c, [col])
    return period_start(c[col], months, year_begins)


def _limit(c: pd.DataFrame, cap: Cap) -> pd.DataFrame:
    """Capped by claim, or by occurrence and coverage where claims share one.

    The occurrence's cap is shared among its claims in proportion to their losses.
    """
    occ = c.occurrence_id.where(c.occurrence_id.notna(), c.claim_id) if "occurrence_id" in c else c.claim_id
    keys = [occ, c.coverage]
    c = c.copy()
    parts = [("paid_loss", "paid_alae"), ("incurred_loss", "incurred_alae")]
    for loss, alae in parts:
        subject = c[loss] + (c[alae] if cap.include_alae else 0.0)
        total = subject.groupby(keys).transform("sum")
        share = np.where(total > cap.amount, cap.amount / total.where(total > 0, 1.0), 1.0)
        kind = loss.split("_")[0]
        c[f"{kind}_excess"] = subject * (1 - share)
        c[loss] = c[loss] * share
        if cap.include_alae:
            c[alae] = c[alae] * share
    return c


def loss_summary(
    claims: pd.DataFrame,
    transactions: pd.DataFrame,
    as_of: Any,
    *,
    by: Sequence[str] = ("coverage",),
    origin: str = "accident",
    origin_months: int = 12,
    step_months: int = 12,
    cap: Cap | None = None,
    net_of_recoveries: bool = True,
    year_begins: int = 1,
) -> pd.DataFrame:
    """Losses and counts by origin period at every valuation, in long form.

    Valuations step back from ``as_of``; an age is months from the start of the
    origin period. Incurred is paid plus case (no IBNR). ``cat`` is a column
    when claims carry catastrophe codes, so they can be kept apart. With a cap,
    ``paid_excess`` and ``incurred_excess`` hold what was taken out.
    """
    last = _date(as_of)
    if (last + pd.Timedelta(days=1)).day != 1:
        raise ValueError("as_of must be a month end")
    by = list(by)
    claims = claims.copy()
    claims["cat"] = claims.cat_code.notna() if "cat_code" in claims else False
    claims["origin_start"] = _origin(claims, origin, origin_months, year_begins)
    _known(claims, [*by, "loss_date", "report_date"])
    running = _running(claims, transactions, net_of_recoveries)
    first = claims.origin_start.min()
    keys = [*by, "cat", "origin_start"]
    out, cut = [], last
    while cut > first:
        c = _as_of(claims, running, cut)
        c["incurred_loss"], c["incurred_alae"] = c.paid_loss + c.case_loss, c.paid_alae + c.case_alae
        paid = (c.paid_loss + c.paid_alae) > 0
        c = c.assign(reported=1, closed=c.is_closed.astype(int), closed_with_pay=(c.is_closed & paid).astype(int),
                     closed_no_pay=(c.is_closed & ~paid).astype(int), open=(~c.is_closed).astype(int))
        extra = []
        if cap:
            c, extra = _limit(c, cap), ["paid_excess", "incurred_excess"]
        cols = [*LOSSES, "incurred_loss", "incurred_alae", *extra, *COUNTS]
        g = c.groupby(keys, dropna=False)[cols].sum().reset_index()
        if cap:  # what stays in case is what is left of the capped incurred
            g["case_loss"], g["case_alae"] = g.incurred_loss - g.paid_loss, g.incurred_alae - g.paid_alae
        g["evaluation_date"] = cut
        out.append(g)
        cut = (cut + pd.Timedelta(days=1) - pd.DateOffset(months=step_months)) - pd.Timedelta(days=1)
    if not out:
        raise ValueError("no claims were known by the valuation date")
    f = pd.concat(out, ignore_index=True)
    after = f.evaluation_date + pd.Timedelta(days=1)
    f["age"] = (after.dt.year - f.origin_start.dt.year) * 12 + after.dt.month - f.origin_start.dt.month
    money = [c for c in f if c.startswith(("paid_", "case_", "incurred_"))]
    f[money] = f[money].round(2)
    return f[[*keys, "evaluation_date", "age", *money, *COUNTS]].sort_values([*keys, "age"]).reset_index(drop=True)


def triangle(summary: pd.DataFrame, measure: str | Sequence[str], *, cat: bool | None = False, years: Sequence[int] = (),
             **where: Any) -> Triangle:
    """One development triangle from ``loss_summary``.

    ``measure`` may be several columns to add, such as ``("incurred_loss", "incurred_alae")``.
    ``cat=False`` leaves catastrophes out, None puts them in. ``where`` picks rows:
    ``coverage="BI"``. Origins with nothing reported at an age are 0 there. ``years`` are accident
    years that must have a row even with no claims at all, such as every year with premium; only
    the caller can know of them, because a claim file does not mention a year without claims.
    A year that does not begin in January is named for the calendar year it ends in.
    """
    s = summary if cat is None or "cat" not in summary else summary[summary["cat"].fillna(False).astype(bool) == cat]
    for k, v in where.items():
        s = s[s[k] == v]
    if s.empty:
        raise ValueError(f"no losses for {where}")
    if "age" not in s:
        after = s.evaluation_date + pd.Timedelta(days=1)
        s = s.assign(age=(after.dt.year - s.origin_start.dt.year) * 12 + after.dt.month - s.origin_start.dt.month)
    cols = [measure] if isinstance(measure, str) else list(measure)
    v = s[cols].sum(axis=1).groupby([s.origin_start, s.age]).sum().unstack("age")
    evals = summary.evaluation_date.max()
    ages = sorted(v.columns)
    step = min(np.diff(ages)) if len(ages) > 1 else 12
    ages = list(range(ages[0], ages[-1] + 1, int(step)))
    after = evals + pd.Timedelta(days=1)
    starts = pd.DatetimeIndex(sorted(v.index))
    if years and _annual(starts):
        starts = starts.union(pd.DatetimeIndex([year_start(y, starts[0].month) for y in years]))
        youngest = (after.year - starts[-1].year) * 12 + after.month - starts[-1].month
        ages = [*range(youngest, ages[0], int(step)), *ages]
    if len(starts) > 1:  # an origin with no claims at all is still a row
        width = min(((b.year - a.year) * 12 + b.month - a.month) for a, b in zip(starts, starts[1:]))
        starts = pd.date_range(starts[0], starts[-1], freq=pd.DateOffset(months=int(width)))
    rows = {}
    for o in starts:
        oldest = (after.year - o.year) * 12 + after.month - o.month
        have = [a for a in ages if a <= oldest]
        rows[o.year + (o.month > 1) if _annual(starts) else o.year * 100 + o.month] = tuple(
            float(x) if o in v.index and a in v.columns and not np.isnan(x := v.at[o, a]) else 0.0 for a in have)
    return Triangle(tuple(int(a) for a in ages), rows)


def _annual(starts: pd.DatetimeIndex) -> bool:
    return len({d.month for d in starts}) == 1


def large_losses(claims: pd.DataFrame, transactions: pd.DataFrame, as_of: Any, threshold: float, *,
                 include_alae: bool = False, net_of_recoveries: bool = True) -> pd.DataFrame:
    """Claims whose incurred is above the threshold, largest first, with the amount above it."""
    c = claims_as_of(claims, transactions, as_of, net_of_recoveries=net_of_recoveries)
    c["incurred"] = c.paid_loss + c.case_loss + ((c.paid_alae + c.case_alae) if include_alae else 0.0)
    c = c[c.incurred > threshold].assign(excess=lambda d: d.incurred - threshold)
    keep = ["claim_id", "coverage", "loss_date", *(k for k in ("cat_code", "occurrence_id") if k in c), "incurred", "excess"]
    return c[keep].sort_values(["incurred", "claim_id"], ascending=[False, True]).reset_index(drop=True)


def trend_data(
    policy_transactions: pd.DataFrame,
    claims: pd.DataFrame,
    claim_transactions: pd.DataFrame,
    as_of: Any,
    *,
    coverage: str,
    basis: str = "calendar",
    window: int = 4,
    include_alae: bool = True,
    include_cat: bool = False,
    net_of_recoveries: bool = True,
) -> pd.DataFrame:
    """Quarterly frequency, severity, pure premium and average premium, each over the last ``window`` quarters.

    ``calendar``: claims closed with payment and dollars paid in the quarter, so
    no development is needed. ``accident``: claims reported and incurred to date
    by quarter of loss; recent quarters are immature and need development first.
    Only full windows are shown.
    """
    return roll(quarter_totals(policy_transactions, claims, claim_transactions, as_of, coverage=coverage, basis=basis, include_alae=include_alae,
                               include_cat=include_cat, net_of_recoveries=net_of_recoveries), window)


def quarter_totals(
    policy_transactions: pd.DataFrame,
    claims: pd.DataFrame,
    claim_transactions: pd.DataFrame,
    as_of: Any,
    *,
    coverage: str,
    basis: str = "calendar",
    include_alae: bool = True,
    include_cat: bool = False,
    net_of_recoveries: bool = True,
) -> pd.DataFrame:
    """Exposure, premium, claims and losses of every finished quarter, on the bases ``trend_data`` describes."""
    cut = _date(as_of)
    pol = policy_transactions[policy_transactions.coverage == coverage]
    e = premium_by_period(pol, cut, period="Q").set_index("period_start")[["earned_exposure", "earned_premium"]]
    cl = claims[claims.coverage == coverage]
    if not include_cat and "cat_code" in cl:
        cl = cl[cl.cat_code.isna()]
    tx = claim_transactions[claim_transactions.claim_id.isin(cl.claim_id) & (claim_transactions.transaction_date <= cut)]
    if basis == "calendar":
        paid = tx.paid_loss + (tx.paid_alae if include_alae else 0.0)
        if net_of_recoveries and "recovered" in tx:
            paid = paid - tx.recovered.fillna(0.0)
        loss = paid.groupby(period_start(tx.transaction_date, 3)).sum()
        payers = tx.assign(p=paid).groupby("claim_id").p.sum()
        done = cl[(cl.close_date <= cut) & cl.claim_id.isin(payers.index[payers > 0])]
        count = done.groupby(period_start(done.close_date, 3)).size()
        new = cl[cl.report_date <= cut]
        reported = new.groupby(period_start(new.report_date, 3)).size()
        whole = done.claim_id.map(payers).groupby(period_start(done.close_date, 3)).sum()
    elif basis == "accident":
        c = claims_as_of(cl, tx, cut, net_of_recoveries=net_of_recoveries)
        q = period_start(c.loss_date, 3)
        total = c.paid_loss + c.case_loss + ((c.paid_alae + c.case_alae) if include_alae else 0.0)
        loss, count, reported = total.groupby(q).sum(), (total > 0).groupby(q).sum(), None
        whole = None
    else:
        raise ValueError("basis must be 'calendar' or 'accident'")
    return by_quarter(e, count, loss, cut, reported, whole)


def by_quarter(
    exposure: pd.DataFrame, count: pd.Series, loss: pd.Series, cut: pd.Timestamp, reported: pd.Series | None = None, closed_loss: pd.Series | None = None
) -> pd.DataFrame:
    """Totals by first day of the quarter, one row for every finished quarter.

    ``reported`` adds claims reported and ``closed_loss`` everything paid on the claims closed, where they are known."""
    e = exposure[["earned_exposure", "earned_premium"]]
    quarters = pd.date_range(e.index.min(), e.index.max(), freq="QS")
    if quarters[-1] + pd.DateOffset(months=3) > cut + pd.Timedelta(days=1):
        quarters = quarters[:-1]  # an unfinished quarter
    out = e.reindex(quarters).fillna(0.0).assign(claims=count.reindex(quarters).fillna(0.0), loss=loss.reindex(quarters).fillna(0.0))
    more = {"reported": reported, "closed_loss": closed_loss}
    return out.assign(**{k: v.reindex(quarters).fillna(0.0) for k, v in more.items() if v is not None})


def first_full_quarter(claims: pd.DataFrame, transactions: pd.DataFrame, as_of: Any, *, coverage: str, first_exposure: Any, share: float = 0.8) -> pd.Timestamp | None:
    """Where calendar quarters stop missing old claims, or None when they never do.

    A claim file that starts with the policy history has no claims from before it. Its first
    quarters then show too few closings, and mostly small quick ones, so frequency seems to
    climb. This is the quarter by which ``share`` of paid claims, going by the file's first two years of
    losses, would have closed.
    """
    cut = _date(as_of)
    c = claims[claims.coverage == coverage]
    if c.empty or "close_date" not in c or c.loss_date.min() < _date(first_exposure) - pd.Timedelta(days=92):
        return None
    t = transactions[transactions.claim_id.isin(c.claim_id) & (transactions.transaction_date <= cut)]
    paid = (t.paid_loss + t.paid_alae).groupby(t.claim_id).sum()
    first = c.loss_date.min()
    old = c[(c.close_date <= cut) & c.claim_id.isin(paid.index[paid > 0]) & (c.loss_date < first + pd.Timedelta(days=730))]
    if old.empty:
        return None
    days = float((old.close_date - old.loss_date).dt.days.quantile(share))
    return period_start(pd.Series([first + pd.Timedelta(days=round(days) + 45)]), 3)[0]  # to the nearest quarter


def roll(quarters: pd.DataFrame, window: int = 4) -> pd.DataFrame:
    """``by_quarter`` totals as frequency, severity and premium over the last ``window`` quarters."""
    r = quarters.rolling(window).sum().dropna()
    r = r[r.earned_exposure > 0]
    out = pd.DataFrame({
        "quarter_end": r.index + pd.DateOffset(months=3) - pd.Timedelta(days=1),
        "exposure": r.earned_exposure, "claims": r.claims, "loss": r.loss,
        "frequency": r.claims / r.earned_exposure, "severity": r.loss / r.claims.where(r.claims > 0),
        "pure_premium": r.loss / r.earned_exposure, "average_premium": r.earned_premium / r.earned_exposure})
    if "reported" in r:
        out = out.assign(reported=r.reported, reported_frequency=r.reported / r.earned_exposure)
    if "closed_loss" in r:
        out = out.assign(closed_severity=r.closed_loss / r.claims.where(r.claims > 0))
    return out.reset_index(drop=True)
