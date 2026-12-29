"""Checks for data that is tidy, complete looking and wrong.

A missing catastrophe code, losses sent net of reinsurance, a claim list without
the claims that closed for nothing, two coverages under each other's names: every
row is valid, so only the pattern gives them away. Each kind here asks a
question and never says that the data is wrong; the carrier knows the answer.

Two of them compare with ``benchmark``, the industry's paid claims by coverage
and quarter as plain data, so another state or line can bring its own.
"""
from __future__ import annotations

import re
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

from .aggregate import period_start, year_of

NAMES = {  # industry series -> how carriers name the coverage; the first that fits counts
    "Comp": r"^(comp|cp|otc)\b|comprehensive|other than coll",
    "Coll": r"^(coll|cl)\b|collision",
    "PD": r"^(pd|pdl)\b|property damage",
    "BI": r"^(bi|bil)\b|bodily injury",
}
SERVICE = r"road|tow|labor|rental"
Benchmark = Mapping[str, Sequence[Sequence[Any]]]  # series -> rows of (first day of the quarter, average claim)


def series_for(coverage: Any) -> str | None:
    """The industry series a coverage's name points to; None for uninsured motorist and anything unclear."""
    name = str(coverage).strip().lower()
    if re.search(r"uninsured|underinsured|^u[mi]|waiver|deductible", name):
        return None
    return next((k for k, p in NAMES.items() if re.search(p, name)), None)


def _by_quarter(benchmark: Benchmark) -> dict[str, pd.Series]:
    return {k: pd.Series([float(x[1]) for x in rows], index=pd.to_datetime([x[0] for x in rows])).sort_index() for k, rows in benchmark.items()}


def _usual(s: pd.Series, when: pd.DatetimeIndex) -> np.ndarray:
    """The industry's average claim in each quarter. Outside the series the nearest quarter stands in."""
    x = lambda i: i.year + (i.month - 1) / 12
    return np.interp(x(when), x(pd.DatetimeIndex(s.index)), s.to_numpy(float))


def _amounts(claims: pd.DataFrame, t: pd.DataFrame) -> pd.Series:
    """Paid to date plus the latest reserve, by row of ``claims``."""
    g = t.sort_values("transaction_date", kind="stable").groupby("claim_id")
    return claims.claim_id.map(g.paid_loss.sum() + g.case_loss.last())


def _span(years: Sequence[int]) -> str:
    y = sorted(int(v) for v in years)
    return str(y[0]) if len(y) == 1 else f"{y[0]} to {y[-1]}" if y[-1] - y[0] == len(y) - 1 else ", ".join(map(str, y))


# ---- catastrophes ---------------------------------------------------------------------


def catastrophes_marked(df: pd.DataFrame, tables: Mapping[str, pd.DataFrame], *, events: Sequence[Sequence[str]] = (), minimum: int = 100, **_: Any) -> Iterator[tuple]:
    """Comprehensive pays for fire, flood and hail, so years of it without one marked claim need a word from the carrier.

    ``events`` lists known ones as (first day, last day, name). Claims in those days are
    counted for the message; a book can also have been elsewhere.
    """
    if "coverage" not in df:
        return
    comp = df[df.coverage.map({c: series_for(c) == "Comp" for c in df.coverage.dropna().unique()}).fillna(False).astype(bool)]
    if "loss_date" not in df:  # triangles
        if comp.empty or ("cat" in df and df["cat"].fillna(False).astype(bool).any()):
            return
        last = comp[comp.evaluation_date == comp.evaluation_date.max()]
        n = last.reported.sum() if "reported" in last else 0
        if n >= minimum:
            yield (f"the triangles hold {n:,.0f} comprehensive claims and no catastrophe row; are catastrophes mixed in with the rest, taken out, or were there none?",
                   None, None, None)
        return
    if "cat_code" in df and df.cat_code.notna().any() or len(comp) < minimum:
        return
    mask = pd.Series(False, index=df.index)
    seen = []
    for a, b, name in events:
        inside = comp.loss_date.between(pd.Timestamp(a), pd.Timestamp(b))
        if inside.any():
            mask |= inside.reindex(df.index, fill_value=False)
            seen.append(f"{int(inside.sum())} in the days of the {name}")
    years = year_of(comp.loss_date)
    yield (f"none of the {len(comp):,} comprehensive claims from {years.min()} to {years.max()} is marked as a catastrophe"
           + (f", among them {', '.join(seen)}" if seen else "") + "; was the code left out of the file, or were there none?",
           mask if seen else None, None, None)


# ---- losses net of reinsurance --------------------------------------------------------


def _claim_sizes(df: pd.DataFrame, tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame | None:
    """Coverage, quarter, number of claims, average log size and, from claims, its variance."""
    if "loss_date" in df:
        t = tables.get("claim_transactions")
        if t is None:
            return None
        c = df if "cat_code" not in df else df[df.cat_code.isna()]
        size = _amounts(c, t)
        c = c.assign(y=np.log(size.where(size > 0)), q=period_start(c.loss_date, 3)).dropna(subset=["y", "coverage"])
        g = c.groupby(["coverage", "q"]).y
        return pd.DataFrame({"n": g.size(), "y": g.mean()}).assign(var=lambda f: c.groupby("coverage").y.var().reindex(f.index.get_level_values(0)).to_numpy()).reset_index()
    d = df[(df.claims > 0) & (df.loss > 0)]
    d = d.assign(coverage=d.coverage if "coverage" in d else "")
    return pd.DataFrame({"coverage": d.coverage, "q": d.period_start, "n": d.claims.astype(float), "y": np.log(d.loss / d.claims)})


def shared_step(df: pd.DataFrame, tables: Mapping[str, pd.DataFrame], *, benchmark: Benchmark | None = None, smallest: float = 0.13, sure: float = 4.0,
                claims: int = 50, drift: float = 0.02, **_: Any) -> Iterator[tuple]:
    """The average claim of every coverage dropping by the same share in the same quarter.

    Inflation, repair costs and court awards move coverages apart. A quota share that
    starts, or a file that turns net, takes the same share off all of them at once.
    Each coverage is measured against its industry series where there is one, and may
    drift from it at its own steady pace, usually within ``drift`` a year. One without
    a series may grow at any steady pace. In 18 public California filings no step reached
    both limits: the closest were 10% (GEICO, late 2022) and a score of 3.0.
    """
    s = _claim_sizes(df, tables)
    if s is None or s.empty:
        return
    industry, fits = _by_quarter(benchmark or {}), {}
    quarters = sorted(s.q.unique())
    for c, g in s.groupby("coverage"):
        g = g.sort_values("q")
        if g.n.sum() < claims or len(g) < 12:
            continue
        when = pd.DatetimeIndex(g.q)
        name = series_for(c)
        y = g.y.to_numpy(float) - (np.log(_usual(industry[name], when)) if name in industry else 0.0)
        t = (when.year + (when.month - 1) / 12).to_numpy(float)
        w = np.sqrt(g.n.to_numpy(float))
        # chance variation of one claim: measured on the claims, or read off how quarters differ from the ones beside them
        var = float(g["var"].iloc[0]) if "loss_date" in df else float(np.median(np.diff(y) ** 2 / (1 / w[1:] ** 2 + 1 / w[:-1] ** 2)) / 0.455)
        fits[c] = (when, y, t - t.mean(), w, var)
    if len(fits) < 3:
        return
    best = None
    for at in quarters[4:-3]:
        rows = {}
        for c, (when, y, t, w, var) in fits.items():
            after = (when >= at).astype(float)
            if after.sum() < 3 or (1 - after).sum() < 4:
                continue
            x, z = np.column_stack([np.ones_like(t), t, after]) * w[:, None], y * w
            if series_for(c) in industry:  # a usual drift counts as one more observation of the pace
                x, z = np.vstack([x, [0.0, np.sqrt(var) / drift, 0.0]]), np.append(z, 0.0)
            b, *_rest = np.linalg.lstsq(x, z, rcond=None)
            left = z - x @ b
            noise = max(float(left @ left) / max(len(y) - 3, 1), var)
            rows[c] = (float(b[2]), float(np.sqrt(noise * np.linalg.pinv(x.T @ x)[2, 2])))
        if len(rows) < 3:
            continue
        step, se = (np.array([r[i] for r in rows.values()]) for i in (0, 1))
        weight = 1 / se**2
        common = float((step * weight).sum() / weight.sum())
        apart = float((((step - common) / se) ** 2).sum()) / (len(rows) - 1)  # 1 when they moved together
        score = abs(common) * np.sqrt(weight.sum()) / max(apart, 1.0) ** 0.5
        if best is None or score > best[0]:
            best = (score, common, at, rows)
    if best is None:
        return
    score, common, at, rows = best
    share = float(np.expm1(common))
    agree = [c for c, (b, e) in rows.items() if b * common > 0 and abs(b - common) < max(2.5 * e, 0.05)]
    clear = [c for c, (b, e) in rows.items() if b * common > 0 and abs(b) > 1.5 * e]
    if score < sure or abs(share) < smallest or len(agree) < max(3, len(rows) - 1) or len(clear) < 2:
        return
    q = pd.Timestamp(at)
    shown = ", ".join(f"{c} {np.expm1(b):+.0%}" for c, (b, _e) in sorted(rows.items(), key=lambda r: r[1][1])[:4])
    side = "from then on" if common < 0 else "before then"
    yield (f"the average claim of every coverage moves by about {share:+.0%} at once in the quarter starting {q.date()} ({shown}), beyond the usual growth; "
           f"are losses {side} net of reinsurance, such as a quota share? A loss total from the financial statements, given as loss_report@annual statement, would settle it",
           None, None, (str(q.date()),))


# ---- claims closed without payment ----------------------------------------------------


def unpaid_claims_here(df: pd.DataFrame, tables: Mapping[str, pd.DataFrame], *, lowest: float = 0.01, minimum: int = 100, as_of: str | None = None, year_begins: int = 1,
                       **_: Any) -> Iterator[tuple]:
    """Some claims always close for nothing. A file with almost none was drawn from payments, or purged of them."""
    if "loss_date" in df:
        t = tables.get("claim_transactions")
        if t is None or "close_date" not in df:
            return
        done = df[df.close_date.notna() & (True if as_of is None else df.close_date <= pd.Timestamp(as_of))]
        paid = done.claim_id.map(t.groupby("claim_id").paid_loss.sum()).fillna(0.0)
        f = pd.DataFrame({"coverage": done.coverage.astype(object).fillna(""), "year": year_of(done.close_date, year_begins), "closed": 1.0, "nothing": (paid.abs() < 0.005).astype(float)})
        what = "closed"
    else:
        d = df[df.evaluation_date == df.evaluation_date.max()]
        if "closed_with_pay" not in d or "closed" not in d or d[["closed", "closed_with_pay"]].isna().any().any():
            return
        f = pd.DataFrame({"coverage": d.coverage if "coverage" in d else "", "year": year_of(d.origin_start, year_begins), "closed": d.closed.astype(float), "nothing": (d.closed - d.closed_with_pay).astype(float)})
        what = "loss"
    n, zero = f.closed.sum(), f.nothing.sum()
    if n < minimum:
        return
    effect = "claim counts, reported frequency and the trends that use them leave those claims out"
    if zero < lowest * n:
        yield (f"{zero:,.0f} of {n:,.0f} closed claims were closed without payment, and a claim file usually has many; were they left out? If so, {effect}", None, None, None)
        return
    f = f[~f.coverage.astype(str).str.contains(SERVICE, case=False)]  # nearly every tow is paid
    n, zero = f.closed.sum(), f.nothing.sum()
    for by in ("coverage", "year"):  # one part of the file without them, beside others that have them
        g = f.groupby(by)[["closed", "nothing"]].sum()
        rest = (zero - g.nothing) / (n - g.closed).where(lambda x: x > 0)
        gone = g[(g.nothing < 0.1 * rest * g.closed) & (rest * g.closed >= 10)]
        if len(gone) and len(gone) < len(g):
            names = _span(gone.index) if by == "year" else ", ".join(map(str, gone.index))
            yield (f"{gone.nothing.sum():,.0f} of {gone.closed.sum():,.0f} closed claims {'of ' + what + ' year ' if by == 'year' else 'for '}{names} were closed without payment, "
                   f"against {zero - gone.nothing.sum():,.0f} of {n - gone.closed.sum():,.0f} in the rest; were they left out? If so, {effect}", None, None, tuple(map(str, gone.index))[:5])


# ---- coverages under each other's names -----------------------------------------------


def names_fit(df: pd.DataFrame, tables: Mapping[str, pd.DataFrame], *, benchmark: Benchmark, pairs: Sequence[Sequence[str]] = (("Comp", "Coll"), ("PD", "BI")), minimum: int = 30,
              year_begins: int = 1, **_: Any) -> Iterator[tuple]:
    """A collision claim costs more than twice a comprehensive one, everywhere and in every year. Where it is the other way round, ask."""
    if "coverage" not in df:
        return
    if "loss_date" in df:
        t = tables.get("claim_transactions")
        if t is None:
            return
        c = df if "cat_code" not in df else df[df.cat_code.isna()]
        f = c.assign(loss=_amounts(c, t), year=year_of(c.loss_date, year_begins), n=1.0)
        f = f[f.loss > 0]
    else:
        d = df[df.evaluation_date == df.evaluation_date.max()]
        d = d[~d["cat"].fillna(False).astype(bool)] if "cat" in d else d
        count = next((k for k in ("closed_with_pay", "reported") if k in d and d[k].notna().all()), None)
        if count is None:
            return
        f = d.assign(loss=d.paid_loss if count == "closed_with_pay" else d.paid_loss + d.case_loss, year=year_of(d.origin_start, year_begins), n=d[count].astype(float))
    f = f.assign(series=f.coverage.map({c: series_for(c) for c in f.coverage.dropna().unique()}))
    industry = _by_quarter(benchmark)
    for low, high in pairs:
        if low not in industry or high not in industry:
            continue
        s = f[f.series.isin([low, high])].groupby(["year", "series"])[["loss", "n"]].sum().unstack()
        if s.empty or not {("n", low), ("n", high)} <= set(s.columns):
            continue
        s = s[(s["n", low] >= minimum) & (s["n", high] >= minimum) & (s["loss", low] > 0) & (s["loss", high] > 0)]
        if s.empty:
            continue
        ratio = np.log((s["loss", low] / s["n", low]) / (s["loss", high] / s["n", high]))
        middle = pd.DatetimeIndex([pd.Timestamp(int(y), 7, 1) for y in s.index])
        usual = np.log(_usual(industry[low], middle) / _usual(industry[high], middle))
        # halfway to what a swap would show. Even is not enough: Safeway's own comprehensive claims cost as much as its collision ones
        wrong = s.index[ratio.to_numpy() > -0.5 * usual]
        if not len(wrong):
            continue
        w = s.loc[wrong].sum()
        names = {k: "/".join(sorted(map(str, f.coverage[f.series == k].unique()))) for k in (low, high)}
        a, b = w["loss", low] / w["n", low], w["loss", high] / w["n", high]
        there = float(np.exp(np.mean([u for y, u in zip(s.index, usual) if y in set(wrong)])))
        yield (f"the average {names[low]} claim is {a:,.0f} and the average {names[high]} claim {b:,.0f} in {_span(wrong)}; across the industry the first is usually about "
               f"{there:.0%} of the second. Are the two coverages under each other's names?", None, float(w["loss", low] + w["loss", high]), tuple(map(str, wrong))[:5])


PLAUSIBILITY = {f.__name__: f for f in (catastrophes_marked, shared_step, unpaid_claims_here, names_fit)}

__all__ = ["NAMES", "PLAUSIBILITY", "series_for"]
