"""Factor tables: exact keys, bands ("30-39"), wildcards and interpolation.

A table is a list of rows, each a tuple of key cells and a value. The kind of
each key says how its cells are read:

* ``exact``        the cell equals the policy's value
* ``range``        the cell is a :class:`Band`; ``closed`` says which ends count
* ``interpolate``  the cell is a number and values between rows are read off
                   the straight line (at most one such key per table)

The cell ``ANY`` matches everything; a row with fewer ``ANY`` cells wins.
Values are usually factors or dollars, but may be codes (ZIP to territory).
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..rounding import maybe_round
from .expressions import Attr, Expr

ANY = "*"


class TableError(ValueError):
    """No row, or no value, for the key looked up."""


@dataclass(frozen=True)
class Band:
    """A numeric range. ``None`` means no limit on that side."""

    low: float | None = None
    high: float | None = None

    def contains(self, x: float, closed: str) -> bool:
        lo = self.low is None or x > self.low or (x == self.low and closed in ("left", "both"))
        hi = self.high is None or x < self.high or (x == self.high and closed in ("right", "both"))
        return lo and hi

    def __str__(self) -> str:
        if self.low is None:
            return f"up to {self.high:g}" if self.high is not None else "any"
        return f"{self.low:g}+" if self.high is None else f"{self.low:g}-{self.high:g}"


@dataclass(frozen=True)
class Key:
    name: str
    kind: str = "exact"  # exact | range | interpolate
    closed: str = "both"  # for ranges: both ("30-39" for whole ages) | left (30 <= x < 40) | right
    source: Expr | None = None  # where the key is read from; default: Attr(name)

    def __post_init__(self) -> None:
        if self.kind not in ("exact", "range", "interpolate") or self.closed not in ("both", "left", "right"):
            raise ValueError(f"bad key {self}")

    @property
    def expr(self) -> Expr:
        return self.source if self.source is not None else Attr(self.name)


@dataclass(frozen=True)
class Table:
    name: str
    keys: tuple[Key, ...]
    rows: tuple[tuple[tuple[Any, ...], Any], ...]
    default: Any = None  # used when no row matches; None: that is an error
    beyond: tuple[float, float] | None = None  # interpolation past the last row: (increment, addition)
    beyond_by: tuple[tuple[Any, tuple[float, float]], ...] = ()  # the same per first exact key, e.g. coverage
    interpolation_decimals: int | None = None
    decimals: int | None = None  # places the manual publishes; used when a filing rescales the table
    source: str = ""  # page or rule in the manual
    _index: Any = field(default=None, init=False, repr=False, compare=False)
    _found: dict = field(default_factory=dict, init=False, repr=False, compare=False)  # answers already looked up

    def __post_init__(self) -> None:
        if sum(k.kind == "interpolate" for k in self.keys) > 1:
            raise ValueError(f"{self.name}: only one interpolated key is supported")
        for cells, _ in self.rows:
            if len(cells) != len(self.keys):
                raise ValueError(f"{self.name}: row {cells} does not have {len(self.keys)} keys")
            for c, k in zip(cells, self.keys):
                if k.kind == "range" and not (isinstance(c, Band) or c == ANY):
                    raise ValueError(f"{self.name}: {k.name} is a range key, got {c!r}")
        object.__setattr__(self, "_index", self._build())

    # ---- construction helpers ----
    @classmethod
    def of(cls, name: str, keys: str | Key | Sequence[str | Key], values: Mapping[Any, Any], **kw: Any) -> "Table":
        """``Table.of("territory", "territory", {1: 0.8, 2: 0.9})``; tuple keys for several columns."""
        ks = [keys] if isinstance(keys, (str, Key)) else list(keys)
        kt = tuple(k if isinstance(k, Key) else Key(k) for k in ks)
        rows = tuple(((k if isinstance(k, tuple) else (k,)), v) for k, v in values.items())
        return cls(name, kt, rows, **kw)

    def _build(self) -> dict:
        """wildcard pattern -> exact cells -> list of (band cells, point, value)."""
        exact_pos = [i for i, k in enumerate(self.keys) if k.kind == "exact"]
        index: dict[tuple[int, ...], dict[tuple, list]] = {}
        for cells, v in self.rows:
            wild = tuple(i for i in exact_pos if cells[i] == ANY)
            ek = tuple(cells[i] for i in exact_pos if i not in wild)
            index.setdefault(wild, {}).setdefault(ek, []).append((cells, v))
        return dict(sorted(index.items(), key=lambda kv: len(kv[0])))

    # ---- reading ----
    def value(self, *vals: Any) -> Any:
        key = (vals, tuple(map(type, vals)))
        if key not in self._found:
            if len(self._found) > 200_000:
                self._found.clear()
            self._found[key] = self._value(vals)
        return self._found[key]

    def _value(self, vals: tuple) -> Any:
        if len(vals) != len(self.keys):
            raise ValueError(f"{self.name}: needs {len(self.keys)} keys")
        exact_pos = [i for i, k in enumerate(self.keys) if k.kind == "exact"]
        ip = next((i for i, k in enumerate(self.keys) if k.kind == "interpolate"), None)
        for wild, groups in self._index.items():
            group = groups.get(tuple(vals[i] for i in exact_pos if i not in wild))
            if group is None:
                continue
            hits = [(cells, v) for cells, v in group if self._in_bands(cells, vals)]
            if not hits:
                continue
            if ip is not None:
                first = next((vals[i] for i in exact_pos), None)
                return self._interpolate([(c[ip], v) for c, v in hits], vals[ip],
                                         dict(self.beyond_by).get(first, self.beyond))
            return min(hits, key=lambda h: sum(c == ANY for c in h[0]))[1]
        if self.default is not None:
            return self.default
        shown = ", ".join(f"{k.name}={v!r}" for k, v in zip(self.keys, vals))
        raise TableError(f"table '{self.name}' has no entry for {shown}")

    def _in_bands(self, cells: tuple, vals: tuple) -> bool:
        for c, v, k in zip(cells, vals, self.keys):
            if k.kind == "range" and c != ANY:
                if isinstance(v, (str, bool)) or not hasattr(v, "__float__"):
                    raise TableError(f"table '{self.name}': {k.name}={v!r} is not a number")
                if not c.contains(v, k.closed):
                    return False
        return True

    def _interpolate(self, points: list, x: Any, beyond: tuple[float, float] | None) -> float:
        if isinstance(x, (str, bool)) or not hasattr(x, "__float__"):
            raise TableError(f"table '{self.name}': {x!r} is not a number")
        x = float(x)
        points = sorted(points)
        xs = [p[0] for p in points]
        if x < xs[0]:
            raise TableError(f"table '{self.name}': {x:g} is below the first row, {xs[0]:g}")
        if x > xs[-1]:
            if beyond is None:
                raise TableError(f"table '{self.name}': {x:g} is above the last row, {xs[-1]:g}")
            inc, add = beyond
            y = points[-1][1] + (x - xs[-1]) / inc * add
        else:
            i = bisect.bisect_left(xs, x)
            if xs[i] == x:
                y = points[i][1]
            else:
                (x0, y0), (x1, y1) = points[i - 1], points[i]
                y = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return maybe_round(y, self.interpolation_decimals)

    # ---- edits a filing makes ----
    def map_values(self, f: Callable[[tuple, Any], Any]) -> "Table":
        return replace(self, rows=tuple((c, f(c, v)) for c, v in self.rows))

    def with_values(self, changes: Mapping[Any, Any]) -> "Table":
        """New values for some rows, by key cells. An unknown row is an error, not a new row."""
        ch = {(k if isinstance(k, tuple) else (k,)): v for k, v in changes.items()}
        unknown = set(ch) - {c for c, _ in self.rows}
        if unknown:
            raise KeyError(f"{self.name}: no such row {sorted(map(str, unknown))}")
        return self.map_values(lambda c, v: ch.get(c, v))

    def scaled(self, factor: float | Mapping[Any, float], decimals: int | None | str = "published") -> "Table":
        """Every value times ``factor``. A mapping gives a factor per coverage, read
        from the table's ``coverage`` key; coverages it leaves out do not move.
        ``decimals``: "published" rounds as this table is printed (see ``places_to_scale``), None keeps full precision."""
        d = places_to_scale(self) if decimals == "published" else decimals
        if not isinstance(factor, Mapping):
            return self.map_values(lambda c, v: maybe_round(v * factor, d))
        pos = next((i for i, k in enumerate(self.keys) if k.name == "coverage"), None)
        if pos is None:
            raise ValueError(f"{self.name} has no coverage key, so it cannot be scaled by coverage")
        return self.map_values(lambda c, v: maybe_round(v * factor[c[pos]], d) if c[pos] in factor else v)

    # ---- checks ----
    def problems(self) -> list[str]:
        """Duplicate rows, overlapping bands, and gaps between bands."""
        out: list[str] = []
        seen: set = set()
        for cells, _ in self.rows:
            if cells in seen:
                out.append(f"table '{self.name}': row {_show(cells)} appears twice")
            seen.add(cells)
        for i, k in enumerate(self.keys):
            if k.kind != "range":
                continue
            groups: dict[tuple, list[Band]] = {}
            for cells, _ in self.rows:
                if cells[i] != ANY:
                    groups.setdefault(cells[:i] + cells[i + 1:], []).append(cells[i])
            for rest, bands in groups.items():
                out += self._band_problems(k, rest, bands)
        return out

    def _band_problems(self, k: Key, rest: tuple, bands: Iterable[Band]) -> list[str]:
        out = []
        where = f"table '{self.name}' {k.name}" + (f" ({_show(rest)})" if rest else "")
        bs = sorted(set(bands), key=lambda b: float("-inf") if b.low is None else b.low)
        for a, b in zip(bs, bs[1:]):
            if a.high is None or b.low is None or b.low < a.high or (b.low == a.high and k.closed == "both"):
                out.append(f"{where}: bands {a} and {b} overlap")
            else:
                gap = b.low - a.high
                # "30-39" then "40-49" is continuous for whole numbers; anything wider is a hole
                if gap > (1 if k.closed == "both" else 0):
                    out.append(f"{where}: nothing between {a} and {b}")
        return out


MOST_PLACES = 6


def printed_places(table: Table) -> int:
    """Decimals the manual prints this table to: as the table says, or the most any of its values shows.

    Values that were never rounded get as many as keep rounding under a tenth of a percent of the smallest.
    """
    values = _values(table)
    if table.decimals is not None or not values:
        return table.decimals or 0
    for d in range(MOST_PLACES):
        if all(abs(v - round(v, d)) < 1e-9 * max(v, 1.0) for v in values):
            return d
    return _enough(values, 0.001)


def places_to_scale(table: Table) -> int:
    """As the table is printed, with more decimals where rounding could move its smallest value by over half a percent."""
    if table.decimals is not None:
        return table.decimals
    values = _values(table)
    return max(printed_places(table), _enough(values, 0.005)) if values else 0


def _values(table: Table) -> list[float]:
    return [abs(float(v)) for _, v in table.rows if isinstance(v, (int, float)) and not isinstance(v, bool) and v and math.isfinite(v)]


def _enough(values: Sequence[float], share: float) -> int:
    return min(max(math.ceil(-math.log10(min(values) * 2 * share)), 0), MOST_PLACES)


def _show(cells: tuple) -> str:
    return " / ".join(str(c) for c in cells)
