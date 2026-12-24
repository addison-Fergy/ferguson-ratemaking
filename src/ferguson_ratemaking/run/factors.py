"""Rating factors inside a filing run: what the evidence says, and what is selected.

A ``FactorStudy`` says where one rating table's indicated factors come from: a
model, fitted here or imported, or a one-way analysis of the rating experience.
Everything is put on the current table's own rows and scale, so current,
indicated and selected factors can be read across a line. A row the evidence
does not reach keeps its current factor and says so.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..credibility import square_root_credibility
from ..modeling.model import RatingModel
from ..modeling.terms import Curve, Factor, Interaction, Term
from ..plan.expressions import Attr
from ..plan.tables import ANY, Band, Table, TableError
from ..rounding import maybe_round
from .choices import Pick, Selected

EXPERIENCE = "modeling data"  # the table a one-way analysis reads
METHODS = ("pure premium", "loss ratio")


@dataclass(frozen=True)
class FactorStudy:
    """The evidence for one rating table.

    ``model`` names one of the run's models, or one per coverage for a table
    with a coverage column. Without it, the factors come from the experience:
    ``pure premium`` compares losses per exposure, and ``loss ratio`` compares
    losses with premium at current rates, which also allows for the other
    rating variables. ``base`` is the row held at its current factor; left out,
    it is the row at 1.00 with the most behind it.
    """

    table: str
    model: str | Mapping[str, str] | None = None
    term: str | None = None  # the model's name for this variable, when it differs from the table's
    coverage: str | None = None  # the experience this table prices, when it has no coverage column
    method: str = "pure premium"
    base: tuple[Any, ...] | None = None  # cells of the row, without the coverage
    threshold: float = 0.10  # a selection further than this from its indication needs a reason

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown one-way method '{self.method}'")

    @property
    def models(self) -> tuple[str, ...]:
        return () if self.model is None else (self.model,) if isinstance(self.model, str) else tuple(self.model.values())

    @property
    def default(self) -> Pick:
        return Pick("credibility weighted" if self.model is None else "indicated")


@dataclass(frozen=True)
class FactorRow:
    cells: tuple[Any, ...]
    current: float
    indicated: float | None  # None: the evidence says nothing about this row
    low: float | None = None  # confidence interval of the indication
    high: float | None = None
    exposure: float | None = None
    claims: float | None = None
    credibility: float | None = None
    weighted: float | None = None  # credibility weighted with the current factor


@dataclass(frozen=True)
class FactorEvidence:
    table: str
    source: str  # "GLM: BI frequency", "one-way pure premium"
    rows: tuple[FactorRow, ...]
    base: Mapping[Any, tuple[Any, ...]]  # coverage (or None) -> the row held
    notes: tuple[str, ...] = ()

    @property
    def silent(self) -> tuple[tuple[Any, ...], ...]:
        """Rows with no evidence, which stay where they are."""
        return tuple(r.cells for r in self.rows if r.indicated is None)

    def alternatives(self, decimals: int | None = None) -> dict[str, dict[tuple[Any, ...], float]]:
        def all_rows(f: Any) -> dict[tuple[Any, ...], float]:
            return {r.cells: r.current if r.indicated is None else maybe_round(f(r), decimals) for r in self.rows}
        out = {"current": {r.cells: r.current for r in self.rows}, "indicated": all_rows(lambda r: r.indicated),
               "halfway to indicated": all_rows(lambda r: (r.current + r.indicated) / 2)}
        if any(r.weighted is not None for r in self.rows):
            out["credibility weighted"] = all_rows(lambda r: r.weighted)
        return out


@dataclass(frozen=True)
class FactorSelection:
    table: Table  # the current table with the selected factors
    label: str  # the alternative chosen
    evidence: FactorEvidence
    reasons: Mapping[tuple[Any, ...], str] = field(default_factory=dict)  # for factors set by hand

    @property
    def values(self) -> dict[tuple[Any, ...], float]:
        return dict(self.table.rows)


def factor_evidence(study: FactorStudy, table: Table, models: Mapping[str, RatingModel], experience: pd.DataFrame | None, full_credibility: float) -> FactorEvidence:
    """Indicated factors for every row of the current ``table``."""
    at = next((i for i, k in enumerate(table.keys) if k.name == "coverage"), None)
    bad = [c for c, v in table.rows if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0]
    if bad:
        raise ValueError(f"table '{table.name}' does not hold factors (row {bad[0]})")
    if at is not None and any(c[at] == ANY for c, _ in table.rows):
        raise ValueError(f"table '{table.name}' has rows for every coverage at once; list them by coverage to study them")
    segments = [None] if at is None else list(dict.fromkeys(c[at] for c, _ in table.rows))
    if at is not None and study.coverage is not None:
        raise ValueError(f"table '{table.name}' has its own coverage column, so the study does not name one")
    if at is None and isinstance(study.model, Mapping):
        raise ValueError(f"table '{table.name}' has no coverage column, so it takes one model")
    rows: dict[tuple, FactorRow] = {}
    base: dict[Any, tuple] = {}
    notes: list[str] = []
    for seg in segments:
        part = replace(table, rows=tuple((c, v) for c, v in table.rows if at is None or c[at] == seg))
        wanted = None if study.base is None else tuple(study.base) if at is None else (*study.base[:at], seg, *study.base[at:])
        if wanted is not None and wanted not in dict(part.rows):
            raise ValueError(f"table '{table.name}' has no row {wanted} to hold")
        if study.model is None:
            if experience is None:
                raise ValueError(f"a one-way analysis needs the '{EXPERIENCE}' table")
            got, held = _one_way(study, part, at, experience, study.coverage if at is None else seg, wanted, full_credibility)
        else:
            name = study.model if isinstance(study.model, str) else study.model.get(seg)
            if name is None:  # no model for this coverage
                got, held = [FactorRow(c, v, None) for c, v in part.rows], next(iter(part.rows))[0]
            else:
                got, held, more = _from_model(study, part, at, models[name], wanted)
                notes += more
        rows |= {r.cells: r for r in got}
        base[seg] = held
    source = f"one-way {study.method}" if study.model is None else "GLM: " + ", ".join(dict.fromkeys(study.models))
    out = FactorEvidence(table.name, source, tuple(rows[c] for c, _ in table.rows), base, tuple(dict.fromkeys(notes)))
    return out if not out.silent else replace(out, notes=(*out.notes, f"{len(out.silent)} rows have no evidence and keep their current factor"))


def select_factors(table: Table, evidence: FactorEvidence, choice: Any) -> FactorSelection:
    """``choice`` is a Pick, or a Selected: a pick with some rows set by hand."""
    chosen = choice if isinstance(choice, Selected) else Selected(choice)
    if not isinstance(chosen.start, Pick):
        raise ValueError("factors are chosen by the name of an alternative, with rows set by hand on top")
    options = evidence.alternatives(_places(table))
    if chosen.start.label not in options:
        raise ValueError(f"there is no alternative '{chosen.start.label}'; choose from {', '.join(options)}")
    values = options[chosen.start.label] | {c: v for c, v, _ in chosen.by_hand}
    unknown = set(values) - {c for c, _ in table.rows}
    if unknown:
        raise ValueError(f"table '{table.name}' has no row {', '.join(sorted(map(str, unknown)))}")
    wrong = [c for c, v in values.items() if not v > 0]
    if wrong:
        raise ValueError(f"table '{table.name}': the factor for {wrong[0]} would be {values[wrong[0]]:g}; set it by hand or use credibility")
    return FactorSelection(table.with_values(values), chosen.start.label, evidence, {c: r for c, _, r in chosen.by_hand if r})


def _places(table: Table) -> int:
    """Decimals the table is published to: as it says, or as its factors are printed (at least 2)."""
    if table.decimals is not None:
        return table.decimals
    return max(2, *(next((d for d in range(7) if abs(v - round(v, d)) < 1e-9), 6) for _, v in table.rows))


# ---- one-way -----------------------------------------------------------------------

def _one_way(study: FactorStudy, table: Table, at: int | None, data: pd.DataFrame, coverage: Any, wanted: tuple | None, full: float) -> tuple[list[FactorRow], tuple]:
    if any(k.kind == "interpolate" for k in table.keys):
        raise ValueError(f"table '{table.name}' reads between its rows, so a one-way analysis cannot use it; use a model")
    if "coverage" in data:
        if coverage is None:
            raise ValueError(f"the experience is by coverage; say which one table '{table.name}' prices")
        data = data[data.coverage == coverage]
    weight = "exposure" if study.method == "pure premium" else "on_level_premium"
    columns = []
    for i, k in enumerate(table.keys):
        name = k.name if k.name in data or i == at else k.expr.name if isinstance(k.expr, Attr) else k.name
        columns.append(name)
    gone = [c for i, c in enumerate((*columns, weight, "loss", "claims")) if c not in data and i != at]
    if gone:
        raise ValueError(f"the experience has no {', '.join(gone)}")
    if len(data) == 0:
        raise ValueError(f"the experience has nothing for {coverage}")
    use = [c for i, c in enumerate(columns) if i != at]
    sums = data.assign(_w=data[weight].astype(float), _x=data["exposure"].astype(float) if "exposure" in data else np.nan).groupby(use, sort=False, dropna=False)[["_w", "_x", "loss", "claims"]].sum()
    finder = replace(table.map_values(lambda cells, _: cells), default=None)
    total: dict[tuple, np.ndarray] = {c: np.zeros(4) for c, _ in table.rows}
    lost = []
    for key, r in zip(sums.index, sums.to_numpy(float)):
        vals = list(key) if isinstance(key, tuple) else [key]
        if at is not None:
            vals.insert(at, coverage)
        try:
            total[finder.value(*vals)] += r
        except TableError:
            lost.append(" / ".join(map(str, vals)))
    if lost:
        raise ValueError(f"the experience has values table '{table.name}' does not: {', '.join(lost[:5])}")
    current = dict(table.rows)
    expected = {c: t[0] * (current[c] if study.method == "pure premium" else 1.0) for c, t in total.items()}
    whole, loss = sum(expected.values()), sum(t[2] for t in total.values())
    if not whole > 0 or not loss > 0:
        raise ValueError("the experience has no losses or nothing to compare them with")
    # change in each factor: its losses against what the current factors expect, relative to the whole table
    change = {c: (total[c][2] / expected[c]) / (loss / whole) for c in current if expected[c] > 0}
    z = {c: square_root_credibility(total[c][3], full) for c in change}
    held = wanted or _base(table, {c: total[c][0] for c in change if change[c] > 0})
    if held not in change:
        raise ValueError(f"the row held, {held}, has no experience")
    if not change[held] > 0:
        raise ValueError(f"the row held, {held}, has no losses; hold another one")
    w = {c: 1 + z[c] * (change[c] - 1) for c in change}
    rows = []
    for c, v in current.items():
        x = None if np.isnan(total[c][1]) else float(total[c][1])
        if c not in change:
            rows.append(FactorRow(c, v, None, exposure=x, claims=float(total[c][3]), credibility=0.0))
        else:
            rows.append(FactorRow(c, v, float(v * change[c] / change[held]), exposure=x, claims=float(total[c][3]), credibility=z[c], weighted=float(v * w[c] / w[held])))
    return rows, held


def _base(table: Table, weight: Mapping[tuple, float]) -> tuple:
    if not weight:
        raise ValueError(f"nothing can be compared with table '{table.name}'")
    current = dict(table.rows)
    return min(weight, key=lambda c: (abs(current[c] - 1.0) > 1e-9, -weight[c]))


# ---- from a model ------------------------------------------------------------------

def _from_model(study: FactorStudy, table: Table, at: int | None, model: RatingModel, wanted: tuple | None) -> tuple[list[FactorRow], tuple, list[str]]:
    names = [k.name for i, k in enumerate(table.keys) if i != at]
    known = {t.name for t in model.terms}
    tries = [study.term] if study.term else [table.name, " x ".join(names), " x ".join(reversed(names))]
    name = next((n for n in tries if n in known), None)
    if name is None:
        raise ValueError(f"model '{model.name}' has no term for table '{table.name}'; it has {', '.join(sorted(known))}")
    term, notes = model.term(name), []
    levels: dict[tuple, Any] = {}
    for cells, _ in table.rows:
        inner = [c for i, c in enumerate(cells) if i != at]
        level = _pair(term, inner, names) if isinstance(term, Interaction) else _level(term, inner[0]) if len(inner) == 1 else None
        if len(inner) != (2 if isinstance(term, Interaction) else 1):
            raise ValueError(f"table '{table.name}' has {len(inner)} rating variables but the model's term '{name}' has {len(term.variables)}")
        if level is not None:
            levels[cells] = level
    if not levels:
        raise ValueError(f"no row of table '{table.name}' matches a level of '{name}' in model '{model.name}'")
    if any(isinstance(t, Curve) for t in ((term.a, term.b) if isinstance(term, Interaction) else (term,))) and any(isinstance(c, Band) for cells in levels for c in cells):
        notes.append("the model's curve is read at the middle of each band")
    if wanted is not None and wanted not in levels:
        raise ValueError(f"the row held, {wanted}, is not in model '{model.name}'")
    own = (term.a.base, term.b.base) if isinstance(term, Interaction) else term.base
    held = wanted or _base(table, {c: float(level == own) for c, level in levels.items()})
    current = dict(table.rows)
    rel = dict(zip(levels, model.relativities(name, list(levels.values()), base=levels[held])))
    up = current[held]
    return [FactorRow(c, v, None) if c not in rel else FactorRow(c, v, rel[c].relativity * up, None if rel[c].low is None else rel[c].low * up, None if rel[c].high is None else rel[c].high * up)
            for c, v in current.items()], held, notes


def _pair(term: Interaction, cells: Sequence[Any], names: Sequence[str]) -> tuple[Any, Any] | None:
    if names[0] == term.b.name and names[1] == term.a.name:
        cells = cells[::-1]
    out = _level(term.a, cells[0]), _level(term.b, cells[1])
    return None if None in out else out


def _level(term: Term, cell: Any) -> Any:
    """The model's level (or value) for a cell of the rating table; None where it has none."""
    if cell == ANY:
        return None
    if isinstance(term, Curve):
        if isinstance(cell, Band):
            ends = [x for x in (cell.low, cell.high) if x is not None]
            return sum(ends) / len(ends) if ends else None
        return _number(cell)
    assert isinstance(term, Factor)
    if term.breaks:
        if not isinstance(cell, Band):
            x = _number(cell)
            level = None if x is None else term.level_of([x])[0]
            return level if level in term.levels else None
        for b in term.levels:
            if (b.low is None or (cell.low is not None and cell.low >= b.low)) and (b.high is None or (cell.high is not None and cell.high <= b.high)):
                return b
        if any(_overlap(cell, b) for b in term.levels):
            raise ValueError(f"the band {cell} of '{term.variable}' crosses the model's bands; use the same break points")
        return None
    level = dict(term.groups).get(cell, cell)
    if level in term.levels:
        return level
    same = {str(k): v for k, v in term.groups} | {str(v): v for v in term.levels}  # 3 in a manual, "3" in a file
    return same.get(str(cell))


def _overlap(a: Band, b: Band) -> bool:
    lo, hi = max(-np.inf if x.low is None else x.low for x in (a, b)), min(np.inf if x.high is None else x.high for x in (a, b))
    return bool(lo < hi)


def _number(x: Any) -> float | None:
    try:
        return None if isinstance(x, bool) else float(x)
    except (TypeError, ValueError):
        return None
