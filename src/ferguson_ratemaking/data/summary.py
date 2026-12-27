"""Yearly totals and triangles a carrier has already added up, made ready for an indication.

``premium_years``     premium and exposure by calendar year for one coverage
``losses``            one coverage's losses at every year-apart valuation, as ``aggregate.loss_summary`` gives them
``calendar_paid``     what was paid between two valuations, read off the triangle's diagonals
``yearly_trend``      calendar year frequency and severity from the same diagonals
``quarterly_trend``   the usual rolling four-quarter series, from quarterly totals
``summarize``         the same tables built from detailed records

A total cannot be taken apart again, so each function refuses what the table
cannot support and says which file would.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd

from .aggregate import Cap, LOSSES, by_quarter, claims_as_of, loss_summary, period_start, premium_by_period, roll, year_of, year_start


def _day(d: Any) -> pd.Timestamp:
    return pd.Timestamp(d).normalize()


def one_coverage(table: pd.DataFrame, coverage: str, what: str) -> pd.DataFrame:
    """The coverage's rows. A table that names no coverage at all stands for the only one."""
    if "coverage" not in table or table.coverage.isna().all():
        return table.assign(coverage=coverage)
    if table.coverage.isna().any():
        raise ValueError(f"{int(table.coverage.isna().sum())} rows of the {what} name no coverage")
    out = table[table.coverage == coverage]
    if out.empty:
        raise ValueError(f"the {what} has no rows for {coverage}")
    return out


def premium_years(summary: pd.DataFrame, valuation: Any, year_begins: int = 1) -> pd.DataFrame:
    """Yearly totals from yearly, quarterly or monthly rows, indexed by year. Every year between the first and last must be there.

    Rows may start part way through the first year, as a 27-quarter exhibit does: that year is left out."""
    s = summary[summary.period_start <= _day(valuation)]
    money = [c for c in ("written_premium", "written_exposure", "earned_premium", "earned_exposure", "on_level_premium") if c in s and s[c].notna().any()]
    for c in money:
        if s[c].isna().any():
            raise ValueError(f"{int(s[c].isna().sum())} rows of the premium summary have no {c}")
    if s.empty:
        raise ValueError("the premium summary has nothing before the valuation date")
    named = year_of(s.period_start, year_begins)
    out = s.groupby(named)[money].sum()
    gone = sorted(set(range(int(out.index.min()), int(out.index.max()) + 1)) - set(out.index))
    if gone:
        raise ValueError(f"the premium summary has no {', '.join(map(str, gone))}")
    rows = s.groupby(named).period_start.nunique()
    if rows.max() == 1 and year_begins != 1 and set(s.period_start.dt.month) != {year_begins}:
        raise ValueError(
            f"premium is by year from {s.period_start.min():%B}, but losses are by year from {year_start(2000, year_begins):%B}; send premium by quarter"
        )
    if len(rows) > 1 and rows.iloc[0] < rows.max() and s.period_start.min() > year_start(rows.index[0], year_begins):
        rows, out = rows.iloc[1:], out.iloc[1:]  # the rows begin part way through this year
    short = [str(y) for y in rows.index[:-1] if rows[y] < rows.max()]
    if short:
        raise ValueError(f"the premium summary has only part of {', '.join(short)}")
    out.index.name = None
    return out.assign(year=out.index)


def losses(summary: pd.DataFrame, valuation: Any, cap: float | None = None, year_begins: int = 1) -> pd.DataFrame:
    """Losses by accident year and valuation, a year apart back from ``valuation``.

    A missing valuation would read as zero losses, so it is refused.
    """
    cut = _day(valuation)
    s = summary.copy()
    for c in LOSSES:
        if s[c].isna().any():
            raise ValueError(f"{int(s[c].isna().sum())} rows of the loss summary have no {c}")
    s["cat"] = s["cat"].fillna(False).astype(bool) if "cat" in s else False
    if s.evaluation_date.max() < cut:
        raise ValueError(f"the loss summary stops at {s.evaluation_date.max().date()}, before the valuation date {cut.date()}")
    if cap is not None and ("incurred_excess" not in s or s.incurred_excess.isna().any()):
        raise ValueError(f"totals cannot be capped at {cap:,.0f}: send them capped with the excess in its own column, send claim detail, or run without a cap")
    first = s.origin_start.min()
    dates, d = [], cut
    while d > first:
        dates.append(d)
        d = (d + pd.Timedelta(days=1) - pd.DateOffset(years=1)) - pd.Timedelta(days=1)
    gone = sorted(set(dates) - set(s.evaluation_date))
    if gone:
        raise ValueError("the loss summary has no valuation at " + ", ".join(str(g.date()) for g in gone) + "; development needs every year-end back to the first accident year")
    s = s[s.evaluation_date.isin(dates)]
    plain = s[~s["cat"]]
    for o in sorted(plain.origin_start.unique()):
        have, need = set(plain.evaluation_date[plain.origin_start == o]), {x for x in dates if x > o}
        begun = [x for x in need if have and x >= min(have)]  # none reported yet is a true zero; a hole after that is not
        if set(begun) - have:
            raise ValueError(f"accident year {year_of(pd.Series([pd.Timestamp(o)]), year_begins)[0]} has no losses at {min(set(begun) - have).date()} but has some before it")
    s["origin_start"] = period_start(s.origin_start, 12, year_begins)
    s["incurred_loss"], s["incurred_alae"] = s.paid_loss + s.case_loss, s.paid_alae + s.case_alae
    add = [c for c in (*LOSSES, "incurred_loss", "incurred_alae", "paid_excess", "incurred_excess", "reported", "closed", "closed_with_pay") if c in s]
    if cap is None and "incurred_excess" in s:  # nothing is to be held out, so put it back
        s["incurred_loss"] += s.incurred_excess.fillna(0.0)
        if "paid_excess" not in s:
            raise ValueError("the loss summary is capped but does not show the paid amount above the cap")
        s["paid_loss"] += s.paid_excess.fillna(0.0)
        s["case_loss"] = s.incurred_loss - s.paid_loss
        add = [c for c in add if c not in ("paid_excess", "incurred_excess")]
    out = s.groupby(["cat", "origin_start", "evaluation_date"])[add].sum(min_count=1).reset_index()
    after = out.evaluation_date + pd.Timedelta(days=1)
    out["age"] = (after.dt.year - out.origin_start.dt.year) * 12 + after.dt.month - out.origin_start.dt.month
    return out


def calendar_change(prepared: pd.DataFrame, columns: Sequence[str], valuation: Any, year_begins: int = 1) -> pd.Series:
    """What the columns' running totals grew by in each calendar year, from one diagonal to the next.

    Only years whose opening diagonal is known, or which nothing came before.
    """
    if (_day(valuation) + pd.Timedelta(days=1)).month != year_begins:
        raise ValueError("payments by year can only be read from year-end valuations")
    at = prepared[list(columns)].sum(axis=1).groupby(prepared.evaluation_date.dt.year).sum().sort_index()
    grew = at.diff()
    first = at.index[0]
    if year_of(prepared.origin_start, year_begins).min() == first:
        grew[first] = at[first]
    return grew.dropna()


def calendar_paid(prepared: pd.DataFrame, valuation: Any, year_begins: int = 1) -> pd.Series:
    return calendar_change(prepared, [c for c in ("paid_loss", "paid_alae", "paid_excess") if c in prepared], valuation, year_begins)


def yearly_trend(prepared: pd.DataFrame, premium: pd.DataFrame, valuation: Any, year_begins: int = 1) -> pd.DataFrame:
    """Calendar year frequency, severity and pure premium, one point a year, without catastrophes."""
    if "closed_with_pay" not in prepared or prepared.closed_with_pay.isna().any():
        raise ValueError("a loss trend needs claims closed with payment, by quarter or in the loss triangles; or enter a trend")
    p = prepared[~prepared["cat"]]
    f = pd.DataFrame({"claims": calendar_change(p, ["closed_with_pay"], valuation, year_begins), "loss": calendar_paid(p, valuation, year_begins)})
    if "reported" in p and p.reported.notna().all():
        f["reported"] = calendar_change(p, ["reported"], valuation, year_begins)
    f = f.join(premium[["earned_exposure", "earned_premium"]], how="inner")
    f = f[f.earned_exposure > 0]
    out = pd.DataFrame({
        "quarter_end": [year_start(y + 1, year_begins) - pd.Timedelta(days=1) for y in f.index], "exposure": f.earned_exposure, "claims": f.claims, "loss": f.loss,
        "frequency": f.claims / f.earned_exposure, "severity": f.loss / f.claims.where(f.claims > 0),
        "pure_premium": f.loss / f.earned_exposure, "average_premium": f.earned_premium / f.earned_exposure})
    if "reported" in f:
        out = out.assign(reported=f.reported, reported_frequency=f.reported / f.earned_exposure)
    return out.reset_index(drop=True)


def quarterly_trend(quarters: pd.DataFrame, premium: pd.DataFrame, valuation: Any) -> pd.DataFrame:
    """Rolling four-quarter series of ``quarter_totals``."""
    return roll(quarter_totals(quarters, premium, valuation))


def quarter_totals(quarters: pd.DataFrame, premium: pd.DataFrame, valuation: Any) -> pd.DataFrame:
    """Exposure, premium, claims and losses by quarter. Exposure comes from the same table, or from a quarterly premium table."""
    q = quarters.assign(q=period_start(quarters.period_start, 3)).groupby("q")
    own = [c for c in ("earned_exposure", "earned_premium") if c in quarters and quarters[c].notna().all()]
    if len(own) == 2:
        e = q[own].sum()
    else:
        starts = pd.DatetimeIndex(premium.period_start.unique()).sort_values()  # the first year may be partial, as in a 27 quarter exhibit
        if not len(starts) or not starts.equals(pd.date_range(starts[0], periods=len(starts), freq="QS")):
            raise ValueError("quarterly losses need exposure and premium by quarter as well")
        e = premium.groupby("period_start")[["earned_exposure", "earned_premium"]].sum()
    count, loss = q.claims.sum(), q.loss.sum()
    reported = q.reported.sum() if "reported" in quarters and quarters.reported.notna().all() else None
    every = pd.date_range(max(e.index.min(), count.index.min()), min(e.index.max(), count.index.max()), freq="QS")
    gone = [d for d in every if d not in count.index or d not in e.index]
    if gone:
        raise ValueError(f"the quarterly tables have no quarter starting {gone[0].date()}")
    closed = q.closed_loss.sum() if "closed_loss" in quarters and quarters.closed_loss.notna().all() else None
    return by_quarter(e.loc[every], count, loss, _day(valuation), reported, closed)


def first_full_period(prepared: pd.DataFrame, share: float = 0.8) -> pd.Timestamp | None:
    """``aggregate.first_full_quarter`` for claims known only from triangles that start at their first accident year.

    The triangles show how many of a year's paid claims have closed at each age.
    """
    p = prepared[~prepared["cat"]]
    if "closed_with_pay" not in p or p.closed_with_pay.isna().any() or p.empty:
        return None
    t = p.pivot_table(index="origin_start", columns="age", values="closed_with_pay", aggfunc="sum")
    ages, done = list(t.columns), [1.0]
    for a, b in zip(ages[::-1][1:], ages[::-1]):  # from the oldest age back
        both = t[[a, b]].dropna()
        grew = both[b].sum()
        done.append(done[-1] * (both[a].sum() / grew if grew > 0 else 1.0))
    closed = pd.Series(done[::-1], index=ages)
    x, y = [0.0, *map(float, ages)], [0.0, *closed.cummax()]
    at = next((x[i] if y[i] == y[i - 1] else x[i - 1] + (share - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]) for i in range(1, len(x)) if y[i] >= share), x[-1])
    # ages count from the start of the accident year; losses happen half a year later on average
    days = max(at - 6.0, 0.0) * 30.4375
    return period_start(pd.Series([p.origin_start.min() + pd.Timedelta(days=round(days) + 45)]), 3)[0]


def leaves_out_older(quarters: pd.DataFrame, prepared: pd.DataFrame, year_begins: int = 1) -> bool:
    """Whether quarterly closings are only those of the triangles' own accident years, so claims from before are missing."""
    p = prepared[~prepared["cat"]]
    first = int(year_of(p.origin_start, year_begins).min())
    of = year_of(quarters.index.to_series(), year_begins)
    if "closed_with_pay" not in p or p.closed_with_pay.isna().any() or of.iloc[0] > first + 1:
        return False
    whole = quarters.claims.groupby(of).agg(["sum", "size"])
    own = p.closed_with_pay.groupby(p.evaluation_date.dt.year).sum()
    years = [y for y in (first, first + 1) if y in whole.index and whole.loc[y, "size"] == 4 and y in own.index and (y == first or y - 1 in own.index)]
    if not years:
        return False
    theirs = sum(own[y] - (own[y - 1] if y > first else 0.0) for y in years)
    return bool(whole["sum"].loc[years].sum() <= 1.02 * theirs)


def quarterly_losses(claims: pd.DataFrame, transactions: pd.DataFrame, valuation: Any, quarters: Sequence[Any]) -> pd.DataFrame:
    """Claims closed with payment, claims reported and dollars paid by calendar quarter, from claim detail."""
    c, t = claims, transactions
    plain = c[c.cat_code.isna()] if "cat_code" in c else c
    known = t[t.claim_id.isin(plain.claim_id) & (t.transaction_date <= _day(valuation))]
    paid = known.paid_loss + known.paid_alae - (known.recovered.fillna(0.0) if "recovered" in known else 0.0)
    whose = known.claim_id.map(plain.set_index("claim_id").coverage)
    loss = paid.groupby([whose.rename("coverage"), period_start(known.transaction_date, 3).rename("period_start")]).sum()
    now = claims_as_of(plain, known, valuation)
    done = now[now.is_closed & (now.paid_loss + now.paid_alae > 0)]
    closed = [done.coverage, period_start(done.close_date, 3).rename("period_start")]
    count, whole = done.groupby(closed).size(), done.claim_id.map(paid.groupby(known.claim_id).sum()).groupby(closed).sum()
    new = plain[plain.report_date <= _day(valuation)]
    reported = new.groupby([new.coverage, period_start(new.report_date, 3).rename("period_start")]).size()
    every = pd.MultiIndex.from_product([sorted(c.coverage.unique()), list(quarters)], names=["coverage", "period_start"])
    return pd.DataFrame({k: v.reindex(every).fillna(0.0) for k, v in (("claims", count), ("loss", loss), ("reported", reported), ("closed_loss", whole))}).reset_index()


def summarize(tables: Mapping[str, pd.DataFrame], valuation: Any, *, cap: float | None = None) -> dict[str, pd.DataFrame]:
    """Premium, loss and quarterly tables from detailed records, in the form a carrier would send them."""
    p, c, t = tables["policy_transactions"], tables["claims"], tables["claim_transactions"]
    premium = premium_by_period(p, valuation, period="Q")
    s = loss_summary(c, t, valuation, cap=None if cap is None else Cap(cap))
    keep = ["origin_start", "evaluation_date", "coverage", "cat", *LOSSES, *(k for k in ("paid_excess", "incurred_excess") if k in s), "reported", "closed", "closed_with_pay"]
    return {"premium_summary": premium, "loss_summary": s[keep], "quarterly_losses": quarterly_losses(c, t, valuation, sorted(premium.period_start.unique()))}
