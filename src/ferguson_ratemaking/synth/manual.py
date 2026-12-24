"""Generator step 3: set the rating manual and its history.

Gives the carrier its pricing rulebook (base rates and factor tables per
coverage) and every earlier version of it, so on-leveling later has exact
past rates to work from.

How (data model doc, section 4.5, step 3):

1. **Structure** comes from the line template's ``manual`` block: which
   factors apply to which coverage, in the filed order (AIG California manual
   Ed. 07-18, Rule 7), limit and deductible factors (Rule 8), penny rounding at
   each step and whole dollars at the end.
2. **Current rates.** Relativities start from the filed ones and are nudged
   (each non-base level times a small random factor), so the fictional carrier
   is not a copy. Base rates are then solved so the step 2 book's average
   premium per coverage lands on the template's targets.
3. **History, built backwards.** Each past rate change gets an effective date
   (about yearly, with gaps), a size (mostly increases, the odd decrease) and a
   kind (base rates only, or base rates plus a few factor tables). Undoing the
   changes one by one from today gives every older manual. The recorded change
   is measured, not assumed: the book re-rated on the new manual over the old.

Every manual converts to the engine's ``RatingPlan`` (one per coverage), and
``rate_vehicles`` prices a whole book at once; ``tie_out_sample`` checks the
two agree to the cent.
"""
from __future__ import annotations

import json
import math
import sys
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..textbook.rating_plan import Base, Constant, Lookup, Multiply, RatingPlan
from .book import Book, draw_book
from .config import CarrierConfig, LineTemplate, load_carrier

STEP = 3


@dataclass
class Manual:
    """One version of the rating manual, as data."""

    version: int
    effective_date: date
    base_rates: dict[str, float]                       # coverage -> base rate
    tables: dict[str, dict[str, dict[str, float]]]     # factor -> coverage -> level -> relativity
    limit_factors: dict[str, dict[str, float]]          # coverage -> BI limit tier -> factor
    deductible_factors: dict[str, dict[str, float]]     # coverage -> deductible -> factor
    rating_order: list[str]
    step_decimals: int = 2
    final_decimals: int = 0
    label: str = "SYNTHETIC: fictional carrier manual"

    @property
    def coverages(self) -> list[str]:
        return list(self.base_rates)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        d["effective_date"] = self.effective_date.isoformat()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Manual":
        d = dict(d)
        d["effective_date"] = date.fromisoformat(d["effective_date"])
        return cls(**d)

    # ---- the engine's rater ----
    def plans(self) -> dict[str, RatingPlan]:
        """One ``RatingPlan`` per coverage, steps in the manual's order."""
        out = {}
        for cov in self.coverages:
            steps = [Base(Constant(f"{cov} base rate", self.base_rates[cov]))]
            for name in self.rating_order:
                if name == "limit_or_deductible":
                    if cov in self.limit_factors:
                        steps.append(Multiply(Lookup(f"{cov} limit", ("bi_limit",), self.limit_factors[cov])))
                    elif cov in self.deductible_factors:
                        steps.append(Multiply(Lookup(f"{cov} deductible", ("physical_damage_deductible",),
                                                     self.deductible_factors[cov])))
                elif cov in self.tables.get(name, {}):
                    steps.append(Multiply(Lookup(f"{cov} {name}", (name,), self.tables[name][cov])))
            out[cov] = RatingPlan(f"{cov} v{self.version}", tuple(steps), self.step_decimals,
                                  self.final_decimals, version=str(self.version))
        return out


# ---- fast rater (same arithmetic, whole book at once) --------------------------

def _round(x: np.ndarray, decimals: int) -> np.ndarray:
    """Half up at ``decimals``, after cleaning float noise at 12 places, as rounding.round_half_up does."""
    scale = 10.0 ** decimals
    return np.floor(np.round(np.round(x, 12) * scale, 6) + 0.5) / scale


def _factor_columns(manual: Manual, cov: str) -> list[tuple[str, dict]]:
    cols = []
    for name in manual.rating_order:
        if name == "limit_or_deductible":
            if cov in manual.limit_factors:
                cols.append(("bi_limit", manual.limit_factors[cov]))
            elif cov in manual.deductible_factors:
                cols.append(("physical_damage_deductible", manual.deductible_factors[cov]))
        elif cov in manual.tables.get(name, {}):
            cols.append((name, manual.tables[name][cov]))
    return cols


def _compiled(manual: Manual) -> tuple[dict, dict]:
    """Factor tables as arrays, built once per manual object.

    Returns (vocabularies, steps): each rated column's levels across all
    coverages as a ``pd.Index``, and per coverage the (column, factors) steps
    with factors aligned to that vocabulary (NaN where a coverage has no entry).
    """
    cache = manual.__dict__.get("_compiled_cache")
    if cache is None:
        vocab: dict[str, list] = {}
        for cov in manual.coverages:
            for col, table in _factor_columns(manual, cov):
                vocab.setdefault(col, [])
                vocab[col] += [k for k in table if k not in vocab[col]]
        index = {col: pd.Index(keys) for col, keys in vocab.items()}
        steps = {cov: [(col, np.array([table.get(k, np.nan) for k in vocab[col]], float))
                       for col, table in _factor_columns(manual, cov)] for cov in manual.coverages}
        cache = (index, steps)
        manual.__dict__["_compiled_cache"] = cache
    return cache


def rate_vehicles(manual: Manual, vehicles: pd.DataFrame) -> pd.DataFrame:
    """Annual premium per vehicle and coverage (0 where the coverage is not carried).

    Same arithmetic as the manual's ``RatingPlan`` (penny rounding after each
    factor, whole dollars at the end), on whole columns at once.
    """
    index, steps = _compiled(manual)
    codes = {col: idx.get_indexer(vehicles[col].astype(str).to_numpy()) for col, idx in index.items()}
    out = {}
    for cov, cov_steps in steps.items():
        has = vehicles[f"has_{cov}"].to_numpy(bool)
        prem = np.full(len(vehicles), float(manual.base_rates[cov]))
        for col, factors in cov_steps:
            c = codes[col]
            f = np.where(c >= 0, factors[np.clip(c, 0, None)], np.nan)
            missing = has & np.isnan(f)
            if missing.any():
                bad = sorted(set(vehicles[col].astype(str).to_numpy()[missing]))[:5]
                raise KeyError(f"{cov} {col}: no factor for {bad}")
            prem = _round(prem * np.nan_to_num(f, nan=1.0), manual.step_decimals)
        out[cov] = np.where(has, _round(prem, manual.final_decimals), 0.0)
    return pd.DataFrame(out, index=vehicles.index)


def tie_out_sample(manual: Manual, vehicles: pd.DataFrame, n: int = 300, seed: int = 0) -> int:
    """Rate a sample with the engine's RatingPlan and the fast rater; return how many cents differ."""
    sample = vehicles.sample(min(n, len(vehicles)), random_state=seed)
    fast = rate_vehicles(manual, sample)
    plans = manual.plans()
    diffs = 0
    for idx, row in sample.astype({c: str for c in sample.columns if not c.startswith("has_")}).iterrows():
        for cov, plan in plans.items():
            if row[f"has_{cov}"]:
                diffs += int(round(abs(plan.premium(row.to_dict()) - fast.at[idx, cov]) * 100) > 0)
    return diffs


# ---- step 3 -------------------------------------------------------------------

def _nudge(table: dict[str, float], rng, sd: float) -> dict[str, float]:
    return {lv: (f if f == 1.0 else round(f * math.exp(rng.normal(0, sd)), 3)) for lv, f in table.items()}


def current_manual(carrier: CarrierConfig, t: LineTemplate, book: Book, rng) -> Manual:
    m = t.raw["manual"]
    tables = {name: {cov: _nudge(tab, rng, 0.04) for cov, tab in per.items()}
              for name, per in m["tables"].items()}
    tables["good_driver"] = deepcopy(m["tables"]["good_driver"])  # statutory 20% discount, not nudged
    manual = Manual(version=carrier.rate_changes, effective_date=carrier.history_start, base_rates=dict(m["base_rates_aig"]),
                    tables=tables, limit_factors=m["limit_factors"], deductible_factors=m["deductible_factors"],
                    rating_order=m["rating_order"], step_decimals=m["step_decimals"],
                    final_decimals=m["final_decimals"])
    targets = m["average_premium_targets"]["values"]
    veh = book.vehicles
    for _ in range(3):  # whole-dollar base rates; a few passes absorb the rounding
        prem = rate_vehicles(manual, veh)
        for cov in manual.coverages:
            has = veh[f"has_{cov}"].to_numpy(bool)
            avg = prem.loc[has, cov].mean()
            manual.base_rates[cov] = float(round(manual.base_rates[cov] * targets[cov] / avg))
    return manual


@dataclass
class RateChange:
    version_from: int
    version_to: int
    effective_date: date
    kind: str                         # "base only" or "base and factors"
    tables_moved: list[str]
    planned_change: float             # what the change was drawn to be
    overall_change: float = 0.0       # measured on the book
    by_coverage: dict[str, float] = field(default_factory=dict)


def _change_dates(carrier: CarrierConfig, rng) -> list[date]:
    years = rng.choice(np.arange(1, carrier.years_history), size=carrier.rate_changes, replace=False) \
        if carrier.rate_changes < carrier.years_history else np.arange(carrier.years_history)
    out = []
    for y in sorted(years):
        start = carrier.history_start.replace(year=carrier.history_start.year + int(y))
        out.append(start + timedelta(days=int(rng.integers(0, 330))))
    return out


def build_history(carrier: CarrierConfig, t: LineTemplate, book: Book) -> tuple[list[Manual], list[RateChange]]:
    rng = np.random.default_rng([carrier.seed, STEP])
    today = current_manual(carrier, t, book, rng)
    dates = _change_dates(carrier, rng)
    if dates:
        today.effective_date = dates[-1]
    else:
        today.effective_date = carrier.history_start
    # tables a rate change can reshape: any with a level other than 1.0
    movable = [n for n, per in today.tables.items() if n != "good_driver"
               and any(f != 1.0 for tab in per.values() for f in tab.values())]
    manuals = [today]
    changes: list[RateChange] = []
    newer = today
    for k in range(carrier.rate_changes, 0, -1):
        size = rng.uniform(-0.04, -0.005) if rng.random() < 0.15 else rng.uniform(0.02, 0.09)
        moved = [] if rng.random() < 0.5 else \
            sorted(str(x) for x in rng.choice(movable, size=int(rng.integers(1, 4)), replace=False))
        older = deepcopy(newer)
        older.__dict__.pop("_compiled_cache", None)  # tables change below; never reuse the newer manual's arrays
        older.version = k - 1
        older.effective_date = dates[k - 2] if k >= 2 else carrier.history_start
        for name in moved:  # the older manual had different relativities for these tables
            older.tables[name] = {cov: _nudge(tab, rng, 0.05) for cov, tab in newer.tables[name].items()}
        for cov in older.coverages:
            cov_size = size + rng.normal(0, 0.02)
            older.base_rates[cov] = float(round(newer.base_rates[cov] / (1 + cov_size)))
        manuals.append(older)
        changes.append(RateChange(k - 1, k, dates[k - 1], "base and factors" if moved else "base only",
                                  list(moved), round(size, 4)))
        newer = older
    manuals.reverse()
    changes.reverse()
    measure(manuals, changes, book)
    return manuals, changes


def measure(manuals: list[Manual], changes: list[RateChange], book: Book) -> None:
    """Fill each change's overall and by-coverage size: book premium on the new manual over the old."""
    prem = {m.version: rate_vehicles(m, book.vehicles) for m in manuals}
    for c in changes:
        new, old = prem[c.version_to], prem[c.version_from]
        c.overall_change = round(float(new.to_numpy().sum() / old.to_numpy().sum() - 1), 4)
        c.by_coverage = {cov: round(float(new[cov].sum() / old[cov].sum() - 1), 4) for cov in new.columns}


def write(folder: str | Path, manuals: list[Manual], changes: list[RateChange]) -> None:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manual_versions.json").write_text(json.dumps([m.to_dict() for m in manuals], indent=1) + "\n")
    rows = [{"version_from": c.version_from, "version_to": c.version_to, "effective_date": c.effective_date,
             "kind": c.kind, "tables_moved": "; ".join(c.tables_moved), "overall_change": c.overall_change,
             **{f"change_{k}": v for k, v in c.by_coverage.items()}} for c in changes]
    pd.DataFrame(rows).to_csv(out / "rate_changes.csv", index=False)


def main(argv: list[str]) -> None:
    if len(argv) != 3:
        raise SystemExit("python -m ferguson_ratemaking.synth.manual <carrier.json or name> <output folder>")
    carrier, template = load_carrier(argv[1])
    book = draw_book(carrier, template)
    manuals, changes = build_history(carrier, template, book)
    write(argv[2], manuals, changes)
    prem = rate_vehicles(manuals[-1], book.vehicles)
    print("current base rates:", manuals[-1].base_rates)
    print("average premium per vehicle carrying each coverage:",
          {c: round(float(prem.loc[book.vehicles[f'has_{c}'], c].mean()), 2) for c in prem.columns})
    print("average annual premium per vehicle (all coverages):", round(float(prem.sum(axis=1).mean()), 2))
    print(pd.read_csv(Path(argv[2]) / "rate_changes.csv").to_string(index=False))
    print("tie-out (cents differing in a 300-vehicle sample):", tie_out_sample(manuals[-1], book.vehicles))


if __name__ == "__main__":
    main(sys.argv)
