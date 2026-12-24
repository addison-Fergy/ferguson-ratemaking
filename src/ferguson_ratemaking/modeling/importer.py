"""Bring in a model someone else fitted, and prove we read it correctly.

Reads coefficient tables from CSV or Excel as R (``summary``, ``broom::tidy``),
SAS (``PROC GENMOD`` parameter estimates) and statsmodels write them, and plain
variable / level / coefficient (or relativity) tables. Layouts are recognised
from their column headings. Nothing is guessed silently: a row that cannot be
understood stops the import and is named.

The proof is ``check_predictions``: score the carrier's own rows and compare
with the carrier's own predictions.
"""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .model import RatingModel
from .terms import Curve, Factor, Fixed, Interaction, ModelDataError, as_columns, level_text, numeric


class ImportProblem(ValueError):
    """The table cannot be read as a model; the message says what is missing."""


HEADINGS = {
    "term": ("term", "variable", "parameter", "factor", "rating variable", "predictor", "effect", "name", "coefficient name", "parm"),
    "level": ("level", "level1", "value", "category", "class", "band", "level name"),
    "level2": ("level2",),
    "estimate": ("estimate", "coef", "coefficient", "coefficients", "beta", "parameter estimate", "coef."),
    "relativity": ("relativity", "exp(estimate)", "exp(coef)", "exp(beta)", "rel", "multiplier", "exp", "exponentiated"),
    "se": ("std. error", "std error", "std.error", "stderr", "standard error", "std err", "se", "std.err.", "standard_error", "bse"),
    "p": ("pr(>|z|)", "pr(>|t|)", "p.value", "p-value", "p value", "probchisq", "pr > chisq", "p>|z|", "p>|t|", "pvalue", "pvalues", "p_value"),
    "df": ("df",),
    "model": ("model", "coverage", "model name"),
}
INTERCEPT = {"(intercept)", "intercept", "const", "constant", "_cons", "base", "base value"}
NOT_COEFFICIENTS = {"scale", "dispersion", "dispersion parameter", "shape", "power"}


@dataclass(frozen=True)
class CoefficientRow:
    term: str
    level: str  # blank for a number used as a number, or when the term holds both (R)
    coefficient: float | None  # None when the software dropped it (NA in R)
    standard_error: float | None = None
    level2: str = ""
    reference: bool = False
    where: str = ""


def import_model(source: Any, **options: Any) -> RatingModel:
    """One model from a file or rows. See ``import_models`` for the options."""
    found = import_models(source, **options)
    if len(found) != 1:
        raise ImportProblem(f"the table holds {len(found)} models ({', '.join(found)}); use import_models")
    return next(iter(found.values()))


def import_models(
    source: Any,
    *,
    family: str,
    data: Any = None,
    variables: Sequence[str] = (),
    bases: Mapping[str, Any] | None = None,
    fixed: Sequence[Fixed] = (),
    power: float | None = None,
    sheet: str | None = None,
    name: str = "",
    predicts: str = "",
) -> dict[str, RatingModel]:
    """Models from a coefficient table, one per value of a model or coverage column if it has one.

    ``source`` is a .csv or .xlsx path, a DataFrame's rows, or a list of row lists
    with the headings first. ``data`` is a sample of the modelling data: it settles
    which numbers are categories, which level is the base when the table leaves it
    out (R and statsmodels do), and how R's joined names split. Without it, pass
    ``variables`` and ``bases``.
    """
    if family not in ("poisson", "gamma", "tweedie"):
        raise ImportProblem(f"unknown family {family!r}")
    if family == "tweedie" and power is None:
        raise ImportProblem("give the Tweedie power the model was fitted with")
    label = name or (Path(source).stem if isinstance(source, (str, Path)) else "imported model")
    cols = None if data is None else as_columns(data)
    out = {}
    for key, rows in read_rows(source, sheet).items():
        out[key or label] = _build(rows, key or label, family, cols, tuple(variables), dict(bases or {}), tuple(fixed),
                                   power, predicts, str(source.name if isinstance(source, Path) else source)
                                   if isinstance(source, (str, Path)) else "table")
    return out


# ---- reading the table -----------------------------------------------------------

def read_rows(source: Any, sheet: str | None = None) -> dict[str, list[CoefficientRow]]:
    """Coefficient rows by model name ('' when the table does not name models)."""
    tried = []
    for title, grid in _grids(source, sheet):
        at = next((i for i, r in enumerate(grid[:60]) if _header(r)), None)
        if at is None:
            tried.append(title)
            continue
        return _rows(grid[at:], at + 1)
    raise ImportProblem("no heading row with a term column and a coefficient or relativity column was found"
                        + (f" (looked in {', '.join(map(str, tried))})" if any(tried) else ""))


def _grids(source: Any, sheet: str | None) -> list[tuple[str, list[list[Any]]]]:
    if hasattr(source, "itertuples"):  # DataFrame, whose index may hold the names
        index = source.index
        named = any(isinstance(v, str) for v in index)
        head = ([index.name or ""] if named else []) + [str(c) for c in source.columns]
        body = [([i] if named else []) + list(r) for i, r in zip(index, source.itertuples(index=False))]
        return [("", [head, *body])]
    if not isinstance(source, (str, Path)):
        return [("", [list(r) for r in source])]
    path = Path(source)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            if sheet is not None and sheet not in book.sheetnames:
                raise ImportProblem(f"no sheet '{sheet}' in {path.name}; it has {', '.join(book.sheetnames)}")
            return [(n, [list(r) for r in book[n].iter_rows(values_only=True)]) for n in ([sheet] if sheet else book.sheetnames)]
        finally:
            book.close()
    text = path.read_text(encoding="utf-8-sig")
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    sep = max(",\t;|", key=first.count)
    return [("", list(csv.reader(text.splitlines(), delimiter=sep)))]


def _text(v: Any) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


def _header(row: Sequence[Any]) -> dict[str, int]:
    names = [re.sub(r"\s+", " ", _text(v).lower()) for v in row]
    found = {}
    for key, options in HEADINGS.items():
        at = next((names.index(o) for o in options if o in names), None)
        if at is not None:
            found[key] = at
    if "estimate" not in found and "relativity" not in found:
        return {}
    if "term" not in found:  # R and statsmodels leave the heading of the first column blank
        if names and names[0] in ("", "unnamed: 0", "x"):
            found["term"] = 0
        else:
            return {}
    return found


def _number(v: Any, where: str) -> float | None:
    if isinstance(v, bool):
        raise ImportProblem(f"{where}: {v!r} is not a number")
    if isinstance(v, (int, float, np.number)):
        return None if math.isnan(v) else float(v)
    s = _text(v).replace(",", "")
    if s.lower() in ("", "na", "nan", ".", "-", "n/a"):
        return None
    s = re.sub(r"^<\s*", "", s)
    try:
        return float(s)
    except ValueError:
        raise ImportProblem(f"{where}: {_text(v)!r} is not a number") from None


def _rows(grid: Sequence[Sequence[Any]], first: int) -> dict[str, list[CoefficientRow]]:
    at = _header(grid[0])
    out: dict[str, list[CoefficientRow]] = {}
    last_term = ""
    for i, raw in enumerate(grid[1:], first + 1):
        cell = lambda k: raw[at[k]] if k in at and at[k] < len(raw) else None
        term, level, where = _text(cell("term")), _text(cell("level")), f"row {i}"
        numbers = [cell("estimate"), cell("relativity")]
        if not any(_text(v) for v in numbers) and not level:
            if term:
                last_term = term  # a heading above its levels
            continue
        term = term or last_term  # merged or blank-below cells
        if not term:
            raise ImportProblem(f"{where} has a coefficient but no term")
        last_term = term
        if term.lower() in NOT_COEFFICIENTS:
            continue
        b, rel = _number(numbers[0], where), _number(numbers[1], where)
        if rel is not None:
            if rel <= 0:
                raise ImportProblem(f"{where}: relativity {rel:g} is not above 0")
            if b is None:
                b = math.log(rel)
            elif abs(math.exp(b) - rel) > 0.006 * max(rel, 1):
                raise ImportProblem(f"{where} ({term} {level}): coefficient {b:g} gives {math.exp(b):.4f}, but the table says {rel:g}")
        df = _number(cell("df"), where)
        out.setdefault(_text(cell("model")), []).append(CoefficientRow(
            term, level, b, _number(cell("se"), where), _text(cell("level2")),
            reference=b == 0 and (df == 0 or ("se" in at and not _number(cell("se"), where)) or "se" not in at), where=where))
    if not out:
        raise ImportProblem("the table has headings but no coefficients")
    return out


# ---- from rows to a model --------------------------------------------------------

@dataclass(frozen=True)
class _Part:
    variable: str
    level: str = ""
    kind: str = ""  # curve kind, for a number
    order: float = 0.0  # polynomial power or hinge knot


def _build(rows, name, family, cols, variables, bases, fixed, power, predicts, source) -> RatingModel:
    known = tuple(dict.fromkeys([*variables, *(cols or {})]))
    intercept, intercept_se, parsed, notes = None, None, [], []
    listed: dict[str, list[str]] = {}  # levels in the order the table shows them
    stated_base: dict[str, str] = {}
    for r in rows:
        if r.term.lower() in INTERCEPT:
            if intercept is not None:
                raise ImportProblem(f"{r.where}: a second intercept")
            if r.coefficient is None:
                raise ImportProblem(f"{r.where}: the intercept is blank")
            intercept, intercept_se = r.coefficient, r.standard_error
            continue
        parts = _parts(r, known)
        for p in parts:
            if not p.kind and p.level not in listed.setdefault(p.variable, []):
                listed[p.variable].append(p.level)
        if len(parts) == 1 and not parts[0].kind and r.reference:
            stated_base.setdefault(parts[0].variable, parts[0].level)
        if r.coefficient is None:
            notes.append(f"{r.where}: {r.term} {r.level}".rstrip() + " has no estimate, so its effect is none (1.00)")
        parsed.append((parts, r))
    if intercept is None:
        raise ImportProblem("the table has no intercept (base value); without it the model cannot be scored")

    curves = _curves([p for parts, _ in parsed if len(parts) == 1 for p in parts if p.kind])
    terms: dict[str, Any] = {}
    meanings: dict[str, dict[str, Any]] = {}
    for parts, _ in parsed:
        for p in parts:
            if p.variable in terms:
                continue
            if p.kind:
                if p.variable not in curves:
                    raise ImportProblem(f"'{p.variable}' is in an interaction but not in the model on its own")
                terms[p.variable] = curves[p.variable]
            else:
                terms[p.variable], meanings[p.variable] = _factor(
                    p.variable, listed[p.variable], stated_base.get(p.variable), bases.get(p.variable), cols)
    mixed = [v for v in curves if v in listed]
    if mixed:
        raise ImportProblem(f"'{mixed[0]}' appears both as a number and as levels")

    values: dict[tuple[str, tuple[str, ...]], tuple[float, float | None]] = {}
    order: list[Any] = []
    for parts, r in parsed:
        parts = tuple(sorted(parts, key=lambda p: list(terms).index(p.variable)))
        term = terms[parts[0].variable] if len(parts) == 1 else Interaction(*(terms[p.variable] for p in parts))
        if term not in order:
            order.append(term)
        labels = []
        for p in parts:
            t = terms[p.variable]
            if p.kind:
                labels.append(_curve_label(t, p))
            else:
                labels.append(level_text(meanings[p.variable][p.level]))
        b = r.coefficient or 0.0
        if tuple(labels) not in term.labels():  # a row for a base level
            if abs(b) > 1e-12:
                raise ImportProblem(f"{r.where}: {r.term} {r.level} is the base level but has coefficient {b:g}")
            continue
        key = (term.name, tuple(labels))
        if key in values:
            raise ImportProblem(f"{r.where}: {r.term} {r.level} appears twice")
        values[key] = (b, r.standard_error)
    coefs, errors = [], [intercept_se]
    for t in order:
        got = [values.get((t.name, lb)) for lb in t.labels()]
        gone = [" / ".join(lb) for lb, g in zip(t.labels(), got) if g is None]
        if gone:
            notes.append(f"{t.name}: the table has no row for {', '.join(gone[:5])}, taken as no effect")
        coefs.append(tuple(0.0 if g is None else g[0] for g in got))
        errors += [None if g is None else g[1] for g in got]
    p = {"poisson": 1.0, "gamma": 2.0}.get(family, power)
    return RatingModel(name, family, intercept, tuple(order), tuple(coefs), fixed, float(p), None, None, predicts,
                       f"imported from {source}", {}, tuple(notes),
                       tuple(errors) if any(e is not None for e in errors) else None)


_WRAPPED = re.compile(r"^(?:C|factor|as\.factor)\(\s*([^,()]+?)\s*(?:,.*)?\)(.*)$")
_REFUSED = re.compile(r"\b(ns|bs|cr|cc|poly|rcs|s|te)\(")


def _parts(r: CoefficientRow, known: Sequence[str]) -> tuple[_Part, ...]:
    pieces = [p.strip() for p in re.split(r"[:*]| x ", _shield(r.term))] if r.term not in known else [r.term]
    pieces = [p.replace("\0", ":").replace("\1", "*") for p in pieces]
    if len(pieces) > 2:
        raise ImportProblem(f"{r.where}: '{r.term}' combines more than two variables, which is not supported")
    levels = [r.level, r.level2]
    if len(pieces) == 2 and r.level and not r.level2:
        split = re.split(r"\s*(?:[:|/]| x )\s*", r.level)
        if len(split) == 2:
            levels = split
    out = []
    for piece in pieces:
        bare = piece in known or not re.search(r"[(\[]", piece)
        numeric_piece = _numeric_part(piece, r.where)
        if numeric_piece:
            out.append(numeric_piece)
            continue
        # level given in its own column
        if levels[0] and (piece in known or bare):
            out.append(_Part(piece, levels.pop(0)))
            levels.append("")
            continue
        out.append(_joined(piece, known, r))
    if len(out) == 2 and out[0].variable == out[1].variable:
        raise ImportProblem(f"{r.where}: '{r.term}' crosses a variable with itself")
    return tuple(out)


def _shield(term: str) -> str:
    """Protect ':' and '*' inside brackets, which belong to a name, not an interaction."""
    depth, out = 0, []
    for ch in term:
        depth += (ch in "([") - (ch in ")]")
        out.append({":": "\0", "*": "\1"}.get(ch, ch) if depth > 0 else ch)
    return "".join(out)


def _numeric_part(piece: str, where: str) -> _Part | None:
    if _REFUSED.search(piece):
        raise ImportProblem(f"{where}: '{piece}' is a spline or smooth whose shape is not in the table; "
                            "ask for the factor at each value instead")
    m = re.match(r"^(?:np\.)?log\((\w[\w.]*)\)$", piece)
    if m:
        return _Part(m[1], kind="log")
    m = re.match(r"^I\((\w[\w.]*)\s*(?:\^|\*\*)\s*(\d)\)$", piece)
    if m:
        return _Part(m[1], kind="polynomial", order=float(m[2]))
    m = re.match(r"^(?:pmax|np\.maximum)\((?:0,\s*)?(\w[\w.]*)\s*-\s*([\d.]+)(?:,\s*0)?\)$", piece)
    if m:
        return _Part(m[1], kind="hinge", order=float(m[2]))
    return None


def _joined(piece: str, known: Sequence[str], r: CoefficientRow) -> _Part:
    """'regionWest' (R), 'C(region)[T.West]' and 'region[T.West]' (statsmodels), or a number's name."""
    m = _WRAPPED.match(piece)
    name, rest = (m[1], m[2]) if m else ("", "")
    if not m:
        b = re.match(r"^([^\[\]]+)\[(?:T\.)?(.+)\]$", piece)
        if b:
            return _Part(b[1], b[2])
        if piece in known or not known:
            return _Part(piece, kind="linear")
        name = max((v for v in known if piece.startswith(v)), key=len, default="")
        if not name:
            raise ImportProblem(f"{r.where}: '{piece}' does not start with any known variable; pass its name in variables")
        rest = piece[len(name):]
    b = re.match(r"^\[(?:T\.)?(.+)\]$", rest)
    level = b[1] if b else rest
    if not level:
        raise ImportProblem(f"{r.where}: '{piece}' names a category but no level")
    return _Part(name, level)


def _curves(parts: Sequence[_Part]) -> dict[str, Curve]:
    by: dict[str, set[_Part]] = {}
    for p in parts:
        by.setdefault(p.variable, set()).add(p)
    out = {}
    for v, ps in by.items():
        kinds = {p.kind for p in ps}
        orders = sorted(p.order for p in ps if p.kind != "linear")
        if kinds == {"linear"}:
            out[v] = Curve(v, "linear", base=0.0)
        elif kinds == {"log"}:
            out[v] = Curve(v, "log", base=1.0)
        elif kinds == {"linear", "polynomial"} and orders == list(range(2, len(orders) + 2)):
            out[v] = Curve(v, "polynomial", degree=int(orders[-1]), base=0.0)
        elif kinds == {"linear", "hinge"} and orders[0] >= 0:
            out[v] = Curve(v, "hinge", knots=tuple(orders), base=0.0)
        else:
            raise ImportProblem(f"'{v}' mixes {', '.join(sorted(kinds))} terms in a way that is not supported")
    return out


def _curve_label(t: Curve, p: _Part) -> str:
    if t.kind in ("linear", "log"):
        return t.labels()[0][0]
    if p.kind == "linear":
        return t.labels()[0][0]
    return t.labels()[int(p.order) - 1 if p.kind == "polynomial" else 1 + t.knots.index(p.order)][0]


# ---- levels and bands ------------------------------------------------------------

def _factor(variable: str, shown: list[str], table_base: str | None, given_base: Any,
            cols: Mapping[str, np.ndarray] | None) -> tuple[Factor, dict[str, Any]]:
    """The factor, and what each printed level means."""
    raw = None
    if cols is not None:
        if variable not in cols:
            raise ImportProblem(f"the model uses '{variable}' but the data has no such column")
        raw = list(dict.fromkeys(cols[variable].tolist()))
    given = None if given_base is None else _text(given_base)
    if given is not None and table_base is not None and given != table_base:
        raise ImportProblem(f"'{variable}': the table shows {table_base} as the base, not {given}")
    base = given if given is not None else table_base
    printed = shown if base is None or base in shown else [base, *shown]
    if raw is not None and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw):
        here = {_text(v) for v in raw}
        if not here & set(printed):  # numbers in the data, ranges in the table
            whole = all(float(v).is_integer() for v in raw)
            return _banded(variable, printed, base, whole)
    if raw is None:
        if base is None:
            raise ImportProblem(f"'{variable}': the table does not show the base level; pass bases={{'{variable}': ...}} or data")
        return Factor(variable, tuple(printed), base), {s: s for s in printed}
    meaning = {_text(v): v for v in raw}
    if base is None:
        left = [v for v in meaning if v not in shown]
        if len(left) != 1:
            raise ImportProblem(f"'{variable}': the base level is not in the table and the data leaves "
                                f"{len(left)} candidates ({', '.join(left[:6]) or 'none'}); pass bases={{'{variable}': ...}}")
        base = left[0]
        printed = [base, *shown]
    lookup = {s: meaning.get(s, s) for s in printed}
    return Factor(variable, tuple(lookup.values()), lookup[base]), lookup


def _banded(variable: str, printed: list[str], base: str | None, whole: bool) -> tuple[Factor, dict[str, Any]]:
    spans = {s: _span(s, whole, variable) for s in printed}
    ordered = sorted(spans.items(), key=lambda kv: -math.inf if kv[1][0] is None else kv[1][0])
    gap = [(a, b) for (a, (_, hi)), (b, (lo, _)) in zip(ordered, ordered[1:]) if hi is None or lo is None or hi != lo]
    if base is None:
        lows, highs = {lo for lo, _ in spans.values()}, {hi for _, hi in spans.values()}
        if len(gap) == 1:
            a, b = gap[0]
            missing = (spans[a][1], spans[b][0])
        elif not gap and None not in lows:
            missing = (None, ordered[0][1][0])
        elif not gap and None not in highs:
            missing = (ordered[-1][1][1], None)
        else:
            raise ImportProblem(f"'{variable}': cannot tell which band is the base; pass bases={{'{variable}': ...}}")
        base = "\0base"
        spans[base] = missing
        ordered = sorted(spans.items(), key=lambda kv: -math.inf if kv[1][0] is None else kv[1][0])
        gap = [1 for (_, (_, hi)), (_, (lo, _)) in zip(ordered, ordered[1:]) if hi != lo]
    if gap:
        raise ImportProblem(f"'{variable}': the bands {', '.join(s for s, _ in ordered if s[0] != chr(0))} leave gaps or overlap")
    breaks = tuple(lo for _, (lo, _) in ordered[1:])
    f = Factor(variable, breaks=breaks)
    # Outer bands are open-ended in a Factor; that is what 'youngest listed' and 'oldest listed' mean in a rating table.
    levels = [f.level_of([breaks[0] - 1])[0], *(f.level_of([b])[0] for b in breaks)]
    meaning = {s: lv for (s, _), lv in zip(ordered, levels)}
    return Factor(variable, tuple(levels), meaning[base], breaks=breaks), meaning


def _span(s: str, whole: bool, variable: str) -> tuple[float | None, float | None]:
    """A printed band as (from, up to but not including)."""
    n = r"(-?[\d,]*\.?\d+(?:e[+-]?\d+)?)"
    num = lambda x: float(x.replace(",", ""))
    t = s.strip().lower().replace("–", "-").replace("$", "")

    def above(x: str, closed: bool) -> float:  # first value past x
        if not closed:
            return num(x)
        if whole:
            return num(x) + 1
        raise ImportProblem(f"'{variable}': band '{s}' includes its upper end, which matters for a number with decimals; "
                            "give the bands as [low, high)")
    m = re.match(rf"^([\[(])\s*({n[1:-1]}|-inf)\s*,\s*({n[1:-1]}|\+?inf)\s*([\])])$", t)
    if m:
        lo = None if m[2] == "-inf" else num(m[2]) if m[1] == "[" else above(m[2], True)
        return lo, None if m[3].endswith("inf") else above(m[3], m[4] == "]")
    m = re.match(rf"^{n}\s*(?:-|to)\s*(?:under|<)\s*{n}$", t)
    if m:
        return num(m[1]), num(m[2])
    m = re.match(rf"^{n}\s*(?:-|to)\s*{n}$", t)
    if m:
        return num(m[1]), above(m[2], True)
    m = re.match(rf"^{n}\s*(?:\+|and over|and up|or more|or older|and older)$", t) or re.match(rf"^(?:>=|over or equal)\s*{n}$", t)
    if m:
        return num(m[1]), None
    m = re.match(rf"^>\s*{n}$", t)
    if m:
        return above(m[1], True), None
    m = re.match(rf"^(?:<|under|less than)\s*{n}$", t)
    if m:
        return None, num(m[1])
    m = re.match(rf"^(?:<=|up to)\s*{n}$", t) or re.match(rf"^{n}\s*(?:or less|and under|or under)$", t)
    if m:
        return None, above(m[1], True)
    m = re.match(rf"^{n}$", t)
    if m and whole:
        return num(m[1]), num(m[1]) + 1
    raise ImportProblem(f"'{variable}': '{s}' is not in the data and does not read as a band")


# ---- proof -----------------------------------------------------------------------

@dataclass(frozen=True)
class PredictionCheck:
    rows: int
    matching: int
    tolerance: float
    largest_difference: float  # as a share of their prediction
    average_ratio: float  # ours / theirs
    diagnosis: tuple[str, ...]  # where the differences sit, most telling first

    @property
    def ok(self) -> bool:
        return self.matching == self.rows


def check_predictions(model: RatingModel, data: Any, theirs: str, *, exposure: str | None = None,
                      tolerance: float = 0.001) -> PredictionCheck:
    """Score the carrier's rows and compare with the carrier's own prediction column.

    Give ``exposure`` when their column is a total per row rather than a value per
    unit. The default tolerance of 0.1% allows for coefficients printed to 4 or so
    decimals. When rows differ, ``diagnosis`` names the variable and levels that
    explain it, including variables the imported model does not use.
    """
    cols = as_columns(data)
    their = numeric(cols[theirs], theirs)
    if exposure:
        their = their / numeric(cols[exposure], exposure)
    if len(their) == 0:
        raise ModelDataError("no rows to compare")
    if their.min() <= 0:
        raise ModelDataError(f"'{theirs}' has predictions at or below 0")
    ours = model.predict(cols)
    ratio = ours / their
    diff = np.abs(ratio - 1)
    good = diff <= tolerance
    notes: list[str] = []
    if not good.all():
        log = np.log(ratio)
        spread = float(np.var(log))
        if math.sqrt(spread) < tolerance:
            notes.append(f"every prediction is off by the same factor ({math.exp(float(log.mean())):.4f}): "
                         "check the intercept, or a fixed factor or exposure unit left out")
        else:
            scored = []
            for v in cols:
                if v in (theirs, exposure):
                    continue
                by = _explained(model, v, cols[v], log)
                if by is not None and by[0] / spread > 0.5:
                    scored.append((by[0] / spread, v, by[1]))
            for share, v, levels in sorted(scored, key=lambda s: (-round(s[0], 6), s[1]))[:3]:
                usual = float(np.median(list(levels.values())))
                off = [f"{k} (x{math.exp(m - usual):.4f})" for k, m in levels.items() if abs(m - usual) > tolerance]
                where = f": {', '.join(off[:6])}" if off else ""
                used = "" if v in model.variables or any(f.variable == v for f in model.fixed) else ", which the imported model does not use"
                notes.append(f"'{v}'{used} explains {share:.0%} of the difference{where}")
            if not scored:
                notes.append("no single variable explains the difference; look for a missing interaction or different source data")
    return PredictionCheck(len(their), int(good.sum()), tolerance, float(diff.max()), float(ours.sum() / their.sum()), tuple(notes))


def _explained(model: RatingModel, variable: str, values: np.ndarray, log: np.ndarray) -> tuple[float, dict[str, float]] | None:
    """Variance of the log ratio explained by a variable's levels, and the mean by level."""
    term = next((t for t in model.terms if isinstance(t, Factor) and t.variable == variable), None)
    lv = (term.level_of(values) if term else values).tolist()
    distinct = list(dict.fromkeys(lv))
    if len(distinct) > 50:
        if not all(isinstance(v, (int, float)) for v in distinct):
            return None
        x = np.asarray(lv, float)
        cuts = np.unique(np.quantile(x, np.linspace(0.05, 0.95, 19)))
        lv = [f"near {cuts[min(i, len(cuts) - 1)]:g}" for i in np.searchsorted(cuts, x)]
        distinct = list(dict.fromkeys(lv))
    if len(distinct) < 2:
        return None
    at = {v: i for i, v in enumerate(distinct)}
    code = np.array([at[v] for v in lv])
    n = np.bincount(code)
    mean = np.bincount(code, weights=log) / n
    between = float(n @ (mean - log.mean()) ** 2 / len(log))
    return between, {level_text(v): float(m) for v, m in zip(distinct, mean)}
