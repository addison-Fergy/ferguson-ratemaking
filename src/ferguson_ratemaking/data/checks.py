"""Data checks written as data, and the exceptions report a person signs off.

A check is a name, a kind, the table it reads and its settings, so a state or a
carrier can add its own without code (``Check.from_dict``). Each kind is one
function here. A finding says what is wrong, how many rows, how much money and
which rows; it never changes the data.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .aggregate import year_of
from .plausibility import PLAUSIBILITY
from .schema import TABLES, DataException, Loaded


@dataclass(frozen=True)
class Check:
    name: str
    kind: str
    table: str
    severity: str = "error"  # error | warning | note
    settings: Mapping[str, Any] = field(default_factory=dict)
    why: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind of check '{self.kind}'; choose from {', '.join(sorted(KINDS))}")
        if self.severity not in ("error", "warning", "note"):
            raise ValueError(f"unknown severity '{self.severity}'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Check":
        return cls(**d)


Tables = Mapping[str, pd.DataFrame]
KINDS: dict[str, Callable[..., Iterable[tuple]]] = {}


def _kind(f: Callable) -> Callable:
    KINDS[f.__name__] = f
    return f


KINDS.update(PLAUSIBILITY)


def _keys(df: pd.DataFrame, table: str, mask: pd.Series | np.ndarray) -> tuple[str, ...]:
    key = [k for k in (TABLES[table].key if table in TABLES else ()) if k in df] or [df.columns[0]]
    return tuple(" / ".join("" if pd.isna(v) else str(v) for v in r) for r in df.loc[mask, key].head(5).itertuples(index=False))


# Each kind yields (message, mask of rows or None, amount or None, examples or None).

@_kind
def unique(df: pd.DataFrame, tables: Tables, *, columns: Sequence[str], **_: Any):
    cols = [c for c in columns if c in df]
    again = df.duplicated(cols)
    if again.any():
        yield f"{int(again.sum())} rows repeat an earlier {' + '.join(cols)}", again, None, None


@_kind
def same_facts(df: pd.DataFrame, tables: Tables, *, columns: Sequence[str], ignoring: str, amounts_from: str | None = None, **_: Any):
    """Rows alike in every way that matters but numbered differently: a copy under a new number."""
    cols = [c for c in columns if c in df]
    d = df[cols + [ignoring]].copy()
    if amounts_from:
        t = tables.get(amounts_from)
        if t is None:
            return
        total = (t.paid_loss.fillna(0) + t.paid_alae.fillna(0)).groupby(t[ignoring]).sum().round(2)
        last = (t.case_loss.fillna(0) + t.case_alae.fillna(0)).groupby(t[ignoring]).last().round(2)
        d["_paid"], d["_case"] = d[ignoring].map(total), d[ignoring].map(last)
        cols += ["_paid", "_case"]
    d = d.drop_duplicates(ignoring)
    again = d.duplicated(cols)
    if again.any():
        mask = pd.Series(False, index=df.index)
        mask[again[again].index] = True
        money = float((d.loc[again, "_paid"].fillna(0) + d.loc[again, "_case"].fillna(0)).sum()) if amounts_from else None
        yield f"{int(again.sum())} rows match another row in everything but {ignoring}; likely copies under a new number", mask, money, None


@_kind
def one_value(df: pd.DataFrame, tables: Tables, *, column: str, same_as: str | None = None, **_: Any):
    """A filing is for one state. Rows of another would be added into the same totals."""
    def names(t: pd.DataFrame) -> pd.Series:
        v = t[column].astype("string").str.strip().str.upper()
        return v.mask(v == "")
    mine = names(df)
    share = mine.value_counts()
    if len(share) > 1:
        yield (f"{column} has {len(share)} values ({', '.join(f'{k}: {n:,} rows' for k, n in share.head(5).items())}), and their numbers would be added together; "
               f"keep one {column}", mine.notna() & (mine != share.index[0]), None, None)
    elif len(share) and same_as in tables and column in tables[same_as]:
        theirs = names(tables[same_as]).dropna().unique()
        if len(theirs) and share.index[0] not in theirs:
            yield f"{column} is {share.index[0]} here but {', '.join(sorted(theirs))} in {same_as}", mine.notna(), None, None


@_kind
def date_order(df: pd.DataFrame, tables: Tables, *, first: str, then: str, **_: Any):
    if first in df and then in df:
        bad = df[then] < df[first]
        if bad.any():
            yield f"{then} is before {first}", bad, None, None


@_kind
def date_within(df: pd.DataFrame, tables: Tables, *, column: str, last: str | None = None, first: str | None = None, **_: Any):
    if column in df:
        bad = pd.Series(False, index=df.index)
        if last:
            bad |= df[column] > pd.Timestamp(last)
        if first:
            bad |= df[column] < pd.Timestamp(first)
        if bad.any():
            yield f"{column} is outside {first or 'the start'} to {last or 'the end'}", bad, None, None


@_kind
def exists_in(df: pd.DataFrame, tables: Tables, *, column: str, other: str, other_column: str | None = None, **_: Any):
    if other in tables and column in df:
        bad = df[column].notna() & ~df[column].isin(tables[other][other_column or column])
        if bad.any():
            yield f"{column} is not in {other}", bad, None, None


@_kind
def sign(df: pd.DataFrame, tables: Tables, *, column: str, when: str, values: Sequence[str], expect: str, **_: Any):
    """Cancellations should reduce premium, new business should add it."""
    hit = df[when].isin(values)
    bad = hit & ((df[column] > 0) if expect == "negative" else (df[column] < 0))
    if bad.any():
        yield (f"{column} on {' and '.join(values)} transactions should be {'zero or negative' if expect == 'negative' else 'zero or positive'}",
               bad, float(df.loc[bad, column].abs().sum() * 2), None)


@_kind
def goes_with(df: pd.DataFrame, tables: Tables, *, a: str, b: str, when: str | None = None, values: Sequence[str] = (), **_: Any):
    """Premium without exposure, or exposure without premium."""
    bad = (df[a].fillna(0) != 0) & (df[b].fillna(0) == 0)
    if when:
        bad &= df[when].isin(values)
    if bad.any():
        yield f"{a} with no {b}", bad, float(df.loc[bad, a].abs().sum()), None


@_kind
def running_total(df: pd.DataFrame, tables: Tables, *, column: str, group: str, tolerance: float = 0.01, **_: Any):
    """A running total should not go below zero: more taken back than was ever there."""
    order = df.sort_values("transaction_date", kind="stable") if "transaction_date" in df else df
    run = order.groupby(group)[column].cumsum()
    bad = (run < -tolerance).reindex(df.index)
    if bad.any():
        yield f"running {column} goes below zero", bad, float(-run.min()), None


@_kind
def not_negative(df: pd.DataFrame, tables: Tables, *, columns: Sequence[str], **_: Any):
    for c in columns:
        if c in df:
            bad = df[c] < 0
            if bad.any():
                yield f"{c} is negative", bad, float(-df.loc[bad, c].sum()), None


@_kind
def closed_with_reserve(df: pd.DataFrame, tables: Tables, *, as_of: str, **_: Any):
    t = tables.get("claim_transactions")
    if t is None or "close_date" not in df:
        return
    cut = pd.Timestamp(as_of)
    t = t[t.transaction_date <= cut].sort_values("transaction_date", kind="stable")
    left = (t.case_loss.fillna(0) + t.case_alae.fillna(0)).groupby(t.claim_id).last()
    held = df.claim_id.map(left).fillna(0)
    bad = (df.close_date <= cut) & (held.abs() > 0.01)
    if bad.any():
        yield "closed claims still carry a case reserve", bad, float(held[bad].sum()), None


@_kind
def loss_in_policy(df: pd.DataFrame, tables: Tables, **_: Any):
    """Every loss should fall while its policy and coverage were on."""
    t = tables.get("policy_transactions")
    if t is None:
        return
    span = t.groupby(["policy_id", "coverage"]).agg(a=("effective_date", "min"), b=("expiration_date", "max"))
    j = df[["policy_id", "coverage", "loss_date"]].join(span, on=["policy_id", "coverage"])
    bad = j.a.notna() & ((j.loss_date < j.a) | (j.loss_date >= j.b + pd.Timedelta(days=1)))
    if bad.any():
        yield "loss date is outside the policy's cover", bad, None, None
    never = j.a.isna() & df.policy_id.isin(t.policy_id)
    if never.any():
        yield "the policy never had this coverage", never, None, None


@_kind
def event_cluster(df: pd.DataFrame, tables: Tables, *, days: int = 3, chance: float = 1e-6, minimum: int = 10, only_uncoded: bool = True,
                  territory: str = "territory", **_: Any):
    """More claims in a few days than chance allows: probably a catastrophe nobody coded."""
    d = df[df.cat_code.isna()] if only_uncoded and "cat_code" in df else df
    if d.empty:
        return
    from scipy.stats import poisson
    for cov, g in d.groupby("coverage"):
        daily = g.groupby("loss_date").size()
        daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()), fill_value=0)
        roll = daily.rolling(days, min_periods=1).sum()
        usual = daily.rolling(181, center=True, min_periods=60).mean() * days
        if usual.isna().all():
            continue
        # spread beyond Poisson (weekends, seasons) is measured from the data itself
        spread = max(float(((roll - usual) ** 2).median() / 0.455 / max(usual.median(), 1e-9)), 1.0)
        p = poisson.sf(((roll - 1) / spread).clip(lower=0), usual / spread)
        found = pd.Series(p, index=roll.index)
        hot = found[(found < chance) & (roll >= minimum)]
        while len(hot):
            end = roll[hot.index].idxmax()
            start = end - pd.Timedelta(days=days - 1)
            mask = (df.coverage == cov) & df.loss_date.between(start, end) & df.index.isin(d.index)
            where = ""
            if territory in df and df.loc[mask, territory].notna().any():
                top = df.loc[mask, territory].value_counts()
                if top.iloc[:3].sum() > 0.5 * top.sum():
                    where = f", mostly in {territory} {', '.join(map(str, top.index[:3]))}"
            yield (f"{int(roll[end])} {cov} claims from {start.date()} to {end.date()} where about {usual[end]:.0f} are usual{where}; "
                   "is this an uncoded catastrophe?", mask, None, None)
            hot = hot[(hot.index < start - pd.Timedelta(days=days)) | (hot.index > end + pd.Timedelta(days=days))]


@_kind
def code_break(df: pd.DataFrame, tables: Tables, *, column: str, date: str, share: float = 0.5, **_: Any):
    """Codes that stop on the day others start: the coding scheme changed and needs one mapping."""
    if column not in df or date not in df:
        return
    d = df[[column, date]].dropna()
    if d.empty:
        return
    g = d.groupby(column)[date].agg(["min", "max", "size"])
    begin, end = d[date].min(), d[date].max()
    slack = (end - begin) * 0.05
    late, early = g[g["min"] > begin + slack], g[g["max"] < end - slack]
    if late.empty or early.empty:
        return
    # the break: the date most new codes first appear on or after
    at = late["min"].sort_values().iloc[0]
    old, new = early[early["max"] <= at + slack], late[late["min"] >= at]
    if len(old) and len(new) and old["size"].sum() + new["size"].sum() > share * len(d):
        mask = df[column].isin(new.index)
        yield (f"{len(old)} {column} codes stop and {len(new)} new ones start around {at.date()}: "
               "the coding changed, so old and new codes need mapping to one scheme", mask, None,
               tuple(f"new {v}" for v in list(new.index)[:3]) + tuple(f"old {v}" for v in list(old.index)[:3]))


@_kind
def gap_in_time(df: pd.DataFrame, tables: Tables, *, date: str, by: Sequence[str] = (), low: float = 0.4, **_: Any):
    """A month with far fewer rows than its neighbours: a missing or partial extract."""
    d = df.dropna(subset=[date])
    for key, g in (d.groupby(list(by)) if by else [("", d)]):
        m = g.groupby(g[date].dt.to_period("M")).size()
        m = m.reindex(pd.period_range(m.index.min(), m.index.max(), freq="M"), fill_value=0)
        if len(m) < 6 or m.median() < 20:
            continue
        near = pd.concat([m.shift(1), m.shift(-1)], axis=1).min(axis=1)
        thin = m[(m < low * near)]
        for month, n in thin.iloc[int(len(thin) > 0 and thin.index[0] == m.index[0]):].items():  # history may start mid-month
            name = f" for {' / '.join(map(str, key if isinstance(key, tuple) else (key,)))}" if by else ""
            yield f"only {n} rows in {month}{name}, against {int(near[month])} or more in the months beside it", None, None, (str(month),)


@_kind
def jump(df: pd.DataFrame, tables: Tables, *, top: str, bottom: str, period: str, by: Sequence[str] = (), limit: float = 0.15,
         changes: str | None = "rate_changes", yearly: bool = False, **_: Any):
    """A ratio (premium per exposure, say) that moves more than rate changes explain.

    ``yearly`` adds single records up by calendar year first."""
    if yearly:
        df = df.assign(**{period: pd.to_datetime(df[period].dt.year.astype("Int64").astype("string") + "-01-01")})
    groups = [c for c in by if c in df]
    rates = tables.get(changes) if changes else None
    for key, g in (df.groupby(groups) if groups else [((), df)]):
        s = g.groupby(period)[[top, bottom]].sum().sort_index()
        s = s[s[bottom] > 0]
        r = s[top] / s[bottom]
        for a, b in zip(r.index, r.index[1:]):
            move = r[b] / r[a] - 1
            filed = 0.0
            if rates is not None:
                q = rates
                if "coverage" in rates and groups == ["coverage"] and rates.coverage.notna().any():
                    q = rates[rates.coverage == (key[0] if isinstance(key, tuple) else key)]
                # earned over time, so changes of this and the prior period both count, in part
                near = q[(q.effective_date > a - (b - a)) & (q.effective_date < b + (b - a))].change
                lo, hi = float(np.prod(1 + near.clip(upper=0)) - 1), float(np.prod(1 + near.clip(lower=0)) - 1)
                filed = min(max(move, lo), hi)
            if abs(move - filed) > limit:
                label = " / ".join(map(str, key if isinstance(key, tuple) else (key,))) if groups else "in total"
                yield (f"{top} per {bottom} moves {move:+.1%} from {pd.Timestamp(a).date()} to {pd.Timestamp(b).date()} ({label}), "
                       "more than the rate changes explain; is part of it on another basis, such as net of reinsurance?", None,
                       float(abs(move - filed) * s.at[b, top]), (str(pd.Timestamp(b).date()),))


@_kind
def shrinking(df: pd.DataFrame, tables: Tables, *, column: str = "reported", tolerance: float = 0.02, **_: Any):
    """Reported counts should not fall as an accident period ages: claims were deleted."""
    groups = [c for c in ("coverage", "cat", "origin_start") if c in df]
    if column not in df:
        return
    s = df.groupby([c for c in groups if c != "cat"] + ["evaluation_date"], dropna=False)[column].sum().reset_index()
    s = s.sort_values("evaluation_date")
    prior = s.groupby([c for c in groups if c != "cat"], dropna=False)[column].cummax()
    lost = prior - s[column]
    bad = s[(lost > tolerance * prior) & (lost >= 3)].assign(lost=lost)
    for when, g in bad.groupby("evaluation_date"):
        first = g.origin_start.min().year, g.origin_start.max().year
        yield (f"at {when.date()}, {column} counts for {len(g)} older periods ({first[0]} to {first[1]}) are below an earlier valuation by "
               f"{int(g.lost.sum())} in all; were closed claims purged?", None, None,
               tuple(f"{getattr(r, 'coverage', '')} {r.origin_start.year}".strip() for r in g.head(5).itertuples()))


@_kind
def empty_years(df: pd.DataFrame, tables: Tables, *, as_of: str, chance: bool, expected: float = 10.0, year_begins: int = 1, **_: Any):
    """A year with premium and no claims: a quiet year, or a year the extract left out.

    The other years' claims say how many to expect. ``chance`` picks the years
    where none could happen (fewer than ``expected``); otherwise the years where it could not.
    """
    cut = pd.Timestamp(as_of)
    p, totals = tables.get("policy_transactions"), tables.get("premium_summary")
    size: dict[Any, pd.Series] = {}  # coverage -> how much business each year had
    if p is not None:
        p = p[p.effective_date <= cut]
        for c, g in p.groupby("coverage"):
            n = g.groupby(year_of(g.effective_date, year_begins)).size()
            size[c] = n.reindex(n.index.union(year_of(g.expiration_date.clip(upper=cut).dropna(), year_begins).unique()), fill_value=0)
    elif totals is not None:
        t = totals if "coverage" in totals else totals.assign(coverage="")
        t = t[(t.earned_premium > 0) & (t.period_start <= cut)]
        size = {c: g.groupby(year_of(g.period_start, year_begins)).earned_premium.sum() for c, g in t.groupby("coverage")}
    d = df if "coverage" in df else df.assign(coverage="")
    if "loss_date" in d:
        claims = d.groupby(["coverage", year_of(d.loss_date, year_begins)]).size()
    else:
        if d.evaluation_date.max() < cut:
            return  # the whole table is out of date, and the losses step says so
        d = d[d.evaluation_date == d.evaluation_date.max()]
        n = d.reported if "reported" in d else pd.Series(0.0, index=d.index)  # no counts: nothing to expect
        claims = n.groupby([d.coverage, year_of(d.origin_start, year_begins)]).sum()
    for c, n in size.items():
        if c not in claims.index.get_level_values(0):
            continue  # a coverage with no losses at all cannot be run
        have = claims[c].reindex(n.index)
        rate = have.sum() / max(n[have.notna()].sum(), 1e-9)
        gone = [y for y in n.index[have.isna()] if (n[y] * rate < expected) == chance]
        if gone:
            years, usual = ", ".join(map(str, gone)), sum(n[y] * rate for y in gone)
            end = ("the year counts as zero losses, so confirm that nothing is missing" if chance
                   else f"about {usual:,.0f} would be usual, so claims are missing, purged or under another coverage name")
            yield f"no {f'{c} ' if c else ''}claims in {years}, though premium was earned; {end}", None, None, tuple(f"{c} {y}".strip() for y in gone)


def _written(tables: Tables, year_begins: int = 1) -> pd.Series | None:
    """Premium by year, from whichever premium table is here."""
    p, totals = tables.get("policy_transactions"), tables.get("premium_summary")
    if p is not None:
        return p.written_premium.groupby(year_of(p.booked_date, year_begins)).sum()
    if totals is not None:
        has = "written_premium" in totals and totals.written_premium.notna().all()
        return totals["written_premium" if has else "earned_premium"].groupby(year_of(totals.period_start, year_begins)).sum()
    return None


def _against_premium(amounts: pd.Series, tables: Tables, what: str, low: float, high: float, swing: float | None, year_begins: int = 1):
    """Yearly amounts over premium: at an impossible level, or in one year far from the other years."""
    premium = _written(tables, year_begins)
    if premium is None:
        return
    both = pd.concat([amounts.rename("a"), premium.rename("p")], axis=1).dropna()
    both = both[both.p > 0]
    if both.empty or not both.a.sum():
        return
    level = both.a.sum() / both.p.sum()
    if swing is None:
        if not low <= level <= high:
            yield (f"{what} are {level:,.2%} of premium over all years; one of the two is probably in other units, such as thousands or cents",
                   None, None, None)
        return
    ratio = both.a / both.p
    for y in ratio.index if len(ratio) > 2 else ():
        usual = ratio.drop(y).median()
        if usual > 0 and not 1 / swing <= ratio[y] / usual <= swing:
            yield (f"{what} are {ratio[y]:.1%} of premium in {y}, against {usual:.1%} in a usual year; "
                   "is part of the year missing, repeated or in other units?", None, float(abs(ratio[y] - usual) * both.p[y]), (str(y),))


@_kind
def loss_level(df: pd.DataFrame, tables: Tables, *, low: float = 0.1, high: float = 3.0, swing: float | None = None, year_begins: int = 1, **_: Any):
    """Losses against premium. ``swing`` compares each year with the others instead of judging the level."""
    if "origin_start" in df:
        d = df[df.evaluation_date == df.evaluation_date.max()]
        loss = d[["paid_loss", "case_loss"]].sum(axis=1).groupby(year_of(d.origin_start, year_begins)).sum()
    else:
        t = tables.get("claim_transactions")
        if t is None:
            return
        t = t.sort_values("transaction_date", kind="stable").groupby("claim_id")
        loss = df.claim_id.map(t.paid_loss.sum() + t.case_loss.last()).groupby(year_of(df.loss_date, year_begins)).sum()
    yield from _against_premium(loss, tables, "losses", low, high, swing, year_begins)


@_kind
def expense_level(df: pd.DataFrame, tables: Tables, *, low: float = 0.03, high: float = 1.0, swing: float | None = None, **_: Any):
    yield from _against_premium(df.amount.groupby(df.calendar_year.astype(int)).sum(), tables, "expenses", low, high, swing)


@_kind
def usual_items(df: pd.DataFrame, tables: Tables, *, column: str, items: Mapping[str, Sequence[str]], minimum: int = 1, **_: Any):
    """Kinds of row that nearly every carrier has. ``items`` is a name and the words that show it is there."""
    if len(df) < minimum:
        return
    have = df[column].dropna().astype(str).str.lower().unique()
    for name, words in items.items():
        if not any(w in h for h in have for w in words):
            yield f"no {name} anywhere in {column}; was it left out of the file?", None, None, None


@_kind
def reaches(df: pd.DataFrame, tables: Tables, *, date: str, as_of: str, days: int = 45, **_: Any):
    """A file that stops before the valuation date. One with few rows may simply have been quiet."""
    cut, d = pd.Timestamp(as_of), df[date].dropna()
    d = d[d <= cut]
    if d.empty or (d > d.max() - pd.Timedelta(days=365)).sum() < 60:
        return
    if (cut - d.max()).days > days:
        yield f"the last {date} is {d.max().date()}, {(cut - d.max()).days} days before the valuation date {cut.date()}; is the file up to date?", None, None, None


@_kind
def periods_reach(df: pd.DataFrame, tables: Tables, *, date: str, as_of: str, **_: Any):
    """Totals by month, quarter or year whose last period ends before the valuation date."""
    starts, cut = pd.DatetimeIndex(sorted(df[date].dropna().unique())), pd.Timestamp(as_of)
    if len(starts) < 2:
        return
    months = min((b.year - a.year) * 12 + b.month - a.month for a, b in zip(starts, starts[1:]))
    if months < 1:
        return
    end = starts[-1] + pd.DateOffset(months=months) - pd.Timedelta(days=1)
    if end < cut:
        yield f"the totals stop at {end.date()}, before the valuation date {cut.date()}, so the last year is only partly here", None, None, None


@_kind
def years_reach(df: pd.DataFrame, tables: Tables, *, column: str, as_of: str, **_: Any):
    """Every calendar year that is complete at the valuation date should be here."""
    cut = pd.Timestamp(as_of)
    last = cut.year if (cut.month, cut.day) == (12, 31) else cut.year - 1
    have = set(df[column].dropna().astype(int))
    gone = sorted(set(range(min(have), last + 1)) - have) if have else []
    if gone:
        yield f"no rows for {', '.join(map(str, gone))}, though the run is valued at {cut.date()}", None, None, tuple(map(str, gone))


@_kind
def paid_as_total(df: pd.DataFrame, tables: Tables, *, share: float = 0.8, minimum: int = 20, **_: Any):
    """Each payment at least as large as the one before, claim after claim: running totals, not payments."""
    d = df[df.paid_loss > 0]
    if "transaction_date" in d:
        d = d.sort_values(["claim_id", "transaction_date"], kind="stable")
    several = d[d.groupby("claim_id").claim_id.transform("size") >= 3]
    never_falls = several.paid_loss.diff().where(several.claim_id == several.claim_id.shift()).fillna(0).ge(0).groupby(several.claim_id).all()
    if len(never_falls) >= minimum and never_falls.mean() > share:
        yield (f"on {never_falls.mean():.0%} of the {len(never_falls):,} claims with three or more payments, no payment is smaller than the one before; "
               "these look like running totals, which would be added up again", None, None, None)


@_kind
def far_above(df: pd.DataFrame, tables: Tables, *, times: float = 10.0, minimum: int = 50, **_: Any):
    """One payment many times the next largest of its coverage: a slip in typing, or a loss worth knowing about."""
    claims = tables.get("claims")
    if claims is None:
        return
    cover = df.claim_id.map(claims.drop_duplicates("claim_id").set_index("claim_id").coverage)
    for c, g in df[df.paid_loss > 0].groupby(cover):
        top = g.paid_loss.nlargest(2)
        if len(g) >= minimum and top.iloc[0] > times * top.iloc[1]:
            yield (f"a {c} payment of {top.iloc[0]:,.0f} is {top.iloc[0] / top.iloc[1]:.0f} times the next largest", df.index == top.index[0],
                   float(top.iloc[0]), None)


@_kind
def no_reserves(df: pd.DataFrame, tables: Tables, *, minimum: int = 20, **_: Any):
    """Open claims, and not one with a case reserve."""
    claims = tables.get("claims")
    if claims is None or "close_date" not in claims:
        return
    still = int(claims.close_date.isna().sum())
    if still >= minimum and not (df.case_loss.fillna(0) != 0).any():
        yield f"{still:,} claims are open but no transaction carries a case reserve", None, None, None


@_kind
def paid_falls(df: pd.DataFrame, tables: Tables, *, share: float = 0.25, **_: Any):
    """Losses paid to date should not drop much: a mistyped figure, or yearly amounts instead of running totals."""
    groups = [c for c in ("coverage", "origin_start") if c in df]
    s = df.groupby([*groups, "evaluation_date"], dropna=False).paid_loss.sum().reset_index().sort_values("evaluation_date")
    g = s.groupby(groups, dropna=False).paid_loss
    s = s.assign(before=g.shift(), peak=g.transform("max"))
    bad = s[(s.before > 0) & (s.paid_loss < (1 - share) * s.before) & (s.before > 0.1 * s.peak)]
    if len(bad):
        w = bad.loc[(bad.before - bad.paid_loss).idxmax()]
        name = f"{w.coverage} " if "coverage" in bad else ""
        yield (f"paid to date falls by more than {share:.0%} in {len(bad)} places, most for {name}{w.origin_start.year}: {w.before:,.0f} becomes "
               f"{w.paid_loss:,.0f} at {w.evaluation_date.date()}; is a figure mistyped, or are these yearly amounts?", None, float(w.before - w.paid_loss),
               tuple(f"{getattr(r, 'coverage', '')} {r.origin_start.year}".strip() for r in bad.head(5).itertuples()))


@_kind
def case_holds_paid(df: pd.DataFrame, tables: Tables, *, months: int = 36, minimum: int = 5, **_: Any):
    """Years old enough to be mostly settled should hold less in reserve than they have paid."""
    d = df[(df.paid_loss > 0) & (df.evaluation_date >= df.origin_start + pd.DateOffset(months=months))]
    if len(d) >= minimum and (d.case_loss >= d.paid_loss).mean() > 0.9:
        yield f"case reserves are at least as large as paid losses even {months} months on; does the case column already include paid?", None, float(d.case_loss.sum()), None


# ---- the rate history against the premium it should have produced -----------------------

def _renewal_moves(p: pd.DataFrame) -> pd.DataFrame:
    """How the same risk's price for the same coverage moved from one term to the next, by coverage and pair of months.

    Months count from year 0. Each row adds up every renewal from month ``a`` to month ``b``.
    """
    t = p[p.transaction_type.isin(["new", "renewal"]) & (p.written_exposure > 0) & (p.written_premium > 0)]
    keys = [k for k in ("coverage", "policy_id", "risk_id") if k in t and t[k].notna().any()]
    codes = [pd.factorize(t[k])[0] for k in keys]
    day = t.effective_date.to_numpy("datetime64[D]").astype(np.int64)
    order = np.lexsort((day, *codes[::-1]))
    codes, day = [k[order] for k in codes], day[order]
    if len(order) < 2:
        return pd.DataFrame(columns=["coverage", "a", "b", "n", "move"])
    same_risk = np.logical_and.reduce([k[1:] == k[:-1] for k in codes])
    # rows of one risk and one start date (a policy file without risk numbers has several) are one price
    first = np.flatnonzero(np.r_[True, ~(same_risk & (day[1:] == day[:-1]))])
    money = np.add.reduceat(t.written_premium.to_numpy(float)[order], first)
    rate = money / np.add.reduceat(t.written_exposure.to_numpy(float)[order], first)
    follows = np.logical_and.reduce([k[first][1:] == k[first][:-1] for k in codes])
    start = pd.DatetimeIndex(day[first].astype("datetime64[D]"))
    month = (start.year * 12 + start.month - 1).to_numpy()
    # a price that moved by more than 60% is another car or another deductible, not a rate change
    keep = follows & (np.abs(np.log(rate[1:] / rate[:-1])) < np.log(1.6)) & (month[1:] > month[:-1])
    names = t.coverage.to_numpy()[order][first]
    f = pd.DataFrame({"coverage": names[1:][keep], "a": month[:-1][keep], "b": month[1:][keep], "was": rate[:-1][keep], "now": rate[1:][keep]})
    g = f.groupby(["coverage", "a", "b"], observed=True).agg(n=("was", "size"), was=("was", "sum"), now=("now", "sum")).reset_index()
    return g.assign(move=np.log(g.now / g.was))[["coverage", "a", "b", "n", "move"]]


def _steps_seen(g: pd.DataFrame, months: Sequence[int]) -> np.ndarray:
    """The size (in logs) of the price step at each month that best explains the renewals, beside a steady drift."""
    a, b = g.a.to_numpy(), g.b.to_numpy()
    x = np.column_stack([(b - a) / 12.0, *((a < m) & (b >= m) for m in months)]).astype(float)
    w = np.sqrt(g.n.to_numpy(float))
    return np.linalg.lstsq(x * w[:, None], g.move.to_numpy() * w, rcond=None)[0]


@_kind
def rates_match_renewals(df: pd.DataFrame, tables: Tables, *, tolerance: float = 0.03, pairs: int = 500, spread: float = 4.0, **_: Any):
    """Each listed rate change should show in what the same risks paid at their next renewal, and nothing else should.

    A change that is missing, has the wrong sign or belongs to other coverages puts past premium
    at the wrong level. Renewals of the same risk show the real change, because the mix of business
    cannot move them. Differences under ``tolerance``, or under ``spread`` times the
    book's own noise, are left alone.
    """
    p = tables.get("policy_transactions")
    if p is None or not {"transaction_type", "effective_date", "written_premium", "written_exposure"} <= set(p):
        return
    moves = _renewal_moves(p)
    named = "coverage" in df and df.coverage.notna().any()
    when = df.renewal_date.fillna(df.effective_date) if "renewal_date" in df else df.effective_date
    when = pd.to_datetime(when)  # an empty table may have no types
    listed = df.assign(month=when.dt.year * 12 + when.dt.month - 1)
    wrong: dict[int, list[tuple[str, float | None, float]]] = {}  # month -> coverage, listed (None: not at all), seen
    checked = []
    for c, g in moves.groupby("coverage"):
        if g.n.sum() < pairs:
            continue
        checked.append(c)
        mine = listed[(listed.coverage == c) | listed.coverage.isna()] if named else listed
        said = np.log1p(mine.change.astype(float)).groupby(mine.month).sum()
        said = said[(said.index > g.a.min()) & (said.index <= g.b.max())]
        g = g[~g.a.isin(said.index) & ~g.b.isin(said.index)]  # the month of a change holds both rates
        # a change at the very end has too few renewals behind it to be judged
        after = {m: int(g.n[(g.a < m) & (g.b >= m)].sum()) for m in said.index}
        known = [m for m in said.index if after[m] >= pairs / 10]
        found: list[int] = []
        if g.n.sum() < pairs:
            continue
        w = g.n.to_numpy(float)
        a, b = g.a.to_numpy(), g.b.to_numpy()
        offset = sum((said[m] * ((a < m) & (b >= m)) for m in said.index if m not in known), np.zeros(len(g)))
        g = g.assign(move=g.move - offset)
        noise = 0.0
        for _round in range(16):  # what is left after the listed changes: look for a step nobody listed
            months = [*known, *found]
            fit = _steps_seen(g, months)
            left = g.move.to_numpy() - fit[0] * (b - a) / 12.0 - sum((s * ((a < m) & (b >= m)) for m, s in zip(months, fit[1:])), np.zeros(len(g)))
            size = {}
            for m in range(int(a.min()) + 3, int(b.max()) + 1):
                over = (a < m) & (b >= m)
                if w[over].sum() >= pairs / 10 and w[~over].sum() > 0 and all(abs(m - k) > 2 for k in months):
                    size[m] = float(np.average(left[over], weights=w[over]) - np.average(left[~over], weights=w[~over]))
            if not size:
                break
            s = pd.Series(size)
            noise = float((s - s.median()).abs().median() * 1.4826)
            m = int(s.abs().idxmax())
            if abs(np.expm1(_steps_seen(g, [*months, m])[-1])) <= tolerance:
                break  # only now is ``noise`` free of real steps
            found.append(m)
        seen = dict(zip([*known, *found], _steps_seen(g, [*known, *found])[1:]))
        for m, v in seen.items():
            told = float(np.expm1(said.get(m, 0.0)))
            if abs(np.expm1(v) - told) > max(tolerance, spread * noise):
                wrong.setdefault(m, []).append((str(c), told if m in said.index else None, float(np.expm1(v))))
    # one unlisted change can be placed a month apart in different coverages
    for m in sorted(wrong):
        near = m + 1
        if near in wrong and not (listed.month.isin([m, near])).any():
            wrong[near] = wrong.pop(m) + wrong[near]
    for m, rows in sorted(wrong.items()):
        at = f"{m // 12}-{m % 12 + 1:02d}"
        rows.sort(key=lambda r: -abs(r[2] - (r[1] or 0.0)))
        has = (listed.month == m).any()
        shown = ", ".join(f"{c} {seen:+.1%}" + ("" if not has else " (not listed)" if told is None else f" (listed {told:+.1%})") for c, told, seen in rows[:6])
        start = "the rate history does not match the premium" if has else "the premium shows a rate change that the rate history does not list"
        yield f"{start}: around {at} the same risks renewed at {shown}; premium at current rates rests on this", None, None, (at,)


# ---- running them ----------------------------------------------------------------

@dataclass(frozen=True)
class Report:
    exceptions: tuple[DataException, ...]
    checks_run: tuple[str, ...]
    checks_skipped: tuple[str, ...]  # their table or column was not supplied

    @property
    def ok(self) -> bool:
        return not any(e.severity == "error" for e in self.exceptions)

    def of(self, check: str) -> tuple[DataException, ...]:
        return tuple(e for e in self.exceptions if e.check == check)

    def rows(self) -> list[dict[str, Any]]:
        """For an exhibit or a screen: worst first."""
        order = {"error": 0, "warning": 1, "note": 2}
        return [{"severity": e.severity, "check": e.check, "table": e.table, "finding": e.message, "rows": e.count,
                 "amount": e.amount, "examples": ", ".join(e.examples)}
                for e in sorted(self.exceptions, key=lambda e: (order[e.severity], e.table, e.check))]


def run_checks(tables: Mapping[str, pd.DataFrame | Loaded], checks: Sequence[Check] | None = None, *, as_of: Any = None) -> Report:
    """Run every check whose table is here. Loading exceptions are carried into the report."""
    found: list[DataException] = []
    frames: dict[str, pd.DataFrame] = {}
    for name, t in tables.items():
        if isinstance(t, Loaded):
            found += t.exceptions
            frames[name] = t.frame
        else:
            frames[name] = t
    if checks is None:
        checks = standard_checks(as_of)
    ran, skipped = [], []
    for c in checks:
        df = frames.get(c.table)
        need = _needs(c)
        if df is None or any(n not in df for n in need):
            skipped.append(c.name)
            continue
        ran.append(c.name)
        for message, mask, amount, examples in KINDS[c.kind](df, frames, **c.settings):
            if mask is not None:
                mask = pd.Series(mask, index=df.index).fillna(False).astype(bool)
            found.append(DataException(c.name, c.severity, c.table, message, 1 if mask is None else int(mask.sum()),
                                       examples if examples is not None else _keys(df, c.table, mask) if mask is not None else (),
                                       amount if amount is None else round(amount, 2),
                                       () if mask is None else tuple(df.index[mask].tolist())))
    return Report(tuple(found), tuple(ran), tuple(skipped))


# columns a kind reads that its settings do not name
READS = {"expense_level": ("calendar_year", "amount"), "paid_as_total": ("claim_id", "paid_loss"), "far_above": ("claim_id", "paid_loss"),
         "no_reserves": ("case_loss",), "paid_falls": ("origin_start", "evaluation_date", "paid_loss"),
         "case_holds_paid": ("origin_start", "evaluation_date", "paid_loss", "case_loss"), "rates_match_renewals": ("effective_date", "change"), "catastrophes_marked": ("coverage",)}


def _needs(c: Check) -> list[str]:
    s = c.settings
    one = [s[k] for k in ("column", "first", "then", "when", "a", "b", "date", "top", "bottom", "period", "ignoring") if isinstance(s.get(k), str)]
    if c.kind == "date_within":
        one = [s["column"]]
    if c.kind in ("loss_level", "names_fit", "unpaid_claims_here"):
        return ["loss_date", "claim_id"] if c.table == "claims" else ["origin_start", "evaluation_date", "paid_loss", "case_loss"]
    if c.kind == "shared_step":
        return ["loss_date", "claim_id"] if c.table == "claims" else ["period_start", "claims", "loss"]
    return [*one, *READS.get(c.kind, ())]


def standard_checks(as_of: Any = None, year_begins: int = 1, *, benchmark: Mapping[str, Any] | None = None, events: Sequence[Sequence[str]] = ()) -> tuple[Check, ...]:
    """The checks every filing starts with. Add to them; drop one only with a reason.

    ``year_begins`` is the month accident years start in, for the checks that add up by year.
    ``benchmark`` (the industry's average claim by coverage and quarter) and ``events`` (known
    catastrophes) are for the line and state; see ``plausibility``."""
    year = {} if year_begins == 1 else {"year_begins": year_begins}
    P, C, T = "policy_transactions", "claims", "claim_transactions"
    out = [
        Check("repeated transaction", "unique", P, settings={"columns": ["transaction_id", "coverage"]}),
        Check("one state", "one_value", P, settings={"column": "state"}),
        Check("one state", "one_value", C, settings={"column": "state", "same_as": P}),
        Check("one state", "one_value", "expenses", settings={"column": "state"}),
        Check("policy dates in order", "date_order", P, settings={"first": "effective_date", "then": "expiration_date"}),
        Check("return premium is negative", "sign", P, settings={"column": "written_premium", "when": "transaction_type", "values": ["cancellation"], "expect": "negative"}),
        Check("new premium is positive", "sign", P, settings={"column": "written_premium", "when": "transaction_type", "values": ["new", "renewal"], "expect": "positive"}),
        Check("premium has exposure", "goes_with", P, "warning",
              {"a": "written_premium", "b": "written_exposure", "when": "transaction_type", "values": ["new", "renewal", "cancellation", "reinstatement"]},
              "an endorsement can change price without changing exposure, so those are left out"),
        Check("missing months of policies", "gap_in_time", P, "warning", {"date": "booked_date"}),
        Check("territory codes hold still", "code_break", P, "error", {"column": "territory", "date": "booked_date"}),
        Check("repeated claim number", "unique", C, settings={"columns": ["claim_id"]}),
        Check("claim under two numbers", "same_facts", C, settings={
            "columns": ["policy_id", "risk_id", "coverage", "loss_date", "report_date", "close_date"], "ignoring": "claim_id", "amounts_from": T}),
        Check("reported after loss", "date_order", C, settings={"first": "loss_date", "then": "report_date"}),
        Check("closed after reported", "date_order", C, settings={"first": "report_date", "then": "close_date"}),
        Check("claim has a policy", "exists_in", C, settings={"column": "policy_id", "other": P}),
        Check("loss during cover", "loss_in_policy", C, "warning"),
        Check("uncoded catastrophe", "event_cluster", C, "warning"),
        Check("catastrophes are marked", "catastrophes_marked", C, "warning", {"events": [list(e) for e in events]}),
        Check("catastrophes are marked", "catastrophes_marked", "loss_summary", "note"),
        *(Check("losses are before reinsurance", "shared_step", t, "warning", {"benchmark": dict(benchmark or {})}) for t in (C, "quarterly_losses")),
        *(Check("claims closed without payment are here", "unpaid_claims_here", t, "warning", {**year, **({} if as_of is None else {"as_of": str(pd.Timestamp(as_of).date())})}) for t in (C, "loss_summary")),
        *(Check("coverages under their own names", "names_fit", t, "warning", {"benchmark": dict(benchmark), **year}) for t in (C, "loss_summary") if benchmark),
        Check("missing months of claims", "gap_in_time", C, "warning", {"date": "loss_date"}),
        Check("transaction has a claim", "exists_in", T, settings={"column": "claim_id", "other": C}),
        Check("claim has transactions", "exists_in", C, "warning", {"column": "claim_id", "other": T}),
        Check("repeated claim transaction", "unique", T, "warning", {"columns": ["claim_id", "transaction_date", *("paid_loss", "paid_alae", "case_loss", "case_alae")]}),
        Check("paid never below zero", "running_total", T, "warning", {"column": "paid_loss", "group": "claim_id"}),
        Check("reserves not negative", "not_negative", T, settings={"columns": ["case_loss", "case_alae"]}),
        Check("premium per exposure is steady", "jump", "premium_summary", "warning",
              {"top": "earned_premium", "bottom": "earned_exposure", "period": "period_start", "by": ["coverage"]}),
        Check("premium per exposure is steady", "jump", P, "warning",
              {"top": "written_premium", "bottom": "written_exposure", "period": "booked_date", "by": ["coverage"], "yearly": True}),
        Check("transaction under two numbers", "same_facts", P, "warning", {
            "columns": ["policy_id", "risk_id", "coverage", "transaction_type", "effective_date", "expiration_date", "booked_date", "written_premium", "written_exposure"],
            "ignoring": "transaction_id"}),
        Check("cancellations are here", "usual_items", P, "warning", {"column": "transaction_type", "items": {"cancellation": ["cancel"]}, "minimum": 1000}),
        Check("losses and premium in the same units", "loss_level", C, settings=year),
        Check("losses and premium in the same units", "loss_level", "loss_summary", settings=year),
        Check("losses are steady against premium", "loss_level", C, "warning", {"swing": 3.0, **year}),
        Check("losses are steady against premium", "loss_level", "loss_summary", "warning", {"swing": 3.0, **year}),
        Check("payments are single payments", "paid_as_total", T),
        Check("one payment far above the rest", "far_above", T, "warning"),
        Check("open claims have reserves", "no_reserves", T),
        Check("paid to date does not fall", "paid_falls", "loss_summary", "warning"),
        Check("case reserves leave out paid", "case_holds_paid", "loss_summary"),
        Check("repeated expense row", "unique", "expenses", settings={"columns": ["calendar_year", "category", "coverage", "state", "amount"]}),
        Check("expenses and premium in the same units", "expense_level", "expenses"),
        Check("expenses are steady against premium", "expense_level", "expenses", "warning", {"swing": 1.4}),
        Check("usual expenses are here", "usual_items", "expenses", "warning", {
            "column": "category", "items": {"commission": ["commission", "brokerage"], "unallocated loss adjustment expense (ULAE)": ["ulae", "adjust", "a&o"]}}),
        Check("claims do not disappear", "shrinking", "loss_summary", settings={"column": "reported"}),
        Check("repeated summary row", "unique", "loss_summary", settings={"columns": ["origin_start", "evaluation_date", "coverage", "cat"]}),
        Check("repeated premium row", "unique", "premium_summary", settings={"columns": ["period_start", "coverage"]}),
        Check("repeated quarter", "unique", "quarterly_losses", settings={"columns": ["period_start", "coverage"]}),
        Check("repeated industry quarter", "unique", "industry_losses", settings={"columns": ["period_start", "coverage"]}),
        Check("repeated charged premium", "unique", "charged_premium", settings={"columns": ["policy_id", "risk_id", "coverage"]}),
        Check("repeated fee row", "unique", "fees", settings={"columns": ["period_start", "coverage"]}),
        Check("rate history matches renewals", "rates_match_renewals", "rate_changes", "warning"),
        Check("repeated rate change", "unique", "rate_changes", settings={"columns": ["effective_date", "coverage"]}),
    ]
    if as_of is not None:
        last = str(pd.Timestamp(as_of).date())
        out += [
            *(Check(name, "empty_years", table, severity, {"as_of": last, "chance": chance, **year}) for table in (C, "loss_summary")
              for name, severity, chance in (("a year of claims is missing", "error", False), ("a year without claims", "warning", True))),
            Check("policies reach the valuation date", "reaches", P, "warning", {"date": "booked_date", "as_of": last}),
            Check("claims reach the valuation date", "reaches", C, "warning", {"date": "report_date", "as_of": last}),
            Check("payments reach the valuation date", "reaches", T, "warning", {"date": "transaction_date", "as_of": last}),
            Check("premium totals reach the valuation date", "periods_reach", "premium_summary", settings={"date": "period_start", "as_of": last}),
            Check("expenses reach the valuation date", "years_reach", "expenses", "warning", {"column": "calendar_year", "as_of": last}),
            Check("closed claims hold no reserve", "closed_with_reserve", C, "warning", {"as_of": last}),
            Check("nothing after the valuation date (claims)", "date_within", C, "warning", {"column": "report_date", "last": last}),
            Check("nothing after the valuation date (payments)", "date_within", T, "warning", {"column": "transaction_date", "last": last}),
            Check("nothing after the valuation date (policies)", "date_within", P, "warning", {"column": "booked_date", "last": last}),
        ]
    return tuple(out)


def dumps_checks(checks: Sequence[Check]) -> str:
    return json.dumps([c.to_dict() for c in checks], indent=1)


def loads_checks(text: str) -> tuple[Check, ...]:
    return tuple(Check.from_dict(d) for d in json.loads(text))
