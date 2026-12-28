"""An exhibit as data: what to show, how it is rounded, and which facts it states."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, replace
from typing import Any, Iterable, Mapping, Sequence

from ..rounding import round_half_up

STYLES = ("text", "number", "factor", "percent", "money")
TOTAL = -1  # the row index of an exhibit's total line


@dataclass(frozen=True)
class Column:
    key: str
    heading: str
    style: str = "number"
    decimals: int = 0  # as displayed: 1 for 6.2%
    formula: str = ""  # shown under the heading, e.g. "(3) x (4)"
    adds: bool = False  # the total line is the sum of the rows

    def __post_init__(self) -> None:
        if self.style not in STYLES:
            raise ValueError(f"unknown column style '{self.style}'")

    @property
    def places(self) -> int:
        """Decimals of the stored number: a percent shown to 1 place is stored to 3."""
        return self.decimals + 2 if self.style == "percent" else self.decimals

    def rounded(self, v: Any) -> Any:
        return v if v is None or self.style == "text" or isinstance(v, str) else round_half_up(float(v), self.places)

    def show(self, v: Any) -> str:
        if v is None:
            return ""
        if self.style == "text" or isinstance(v, str):
            return str(v)
        x = self.rounded(v) + 0.0  # no "-0"
        sign, x = ("-" if x < 0 else ""), abs(x)
        if self.style == "percent":
            return f"{sign}{x * 100:,.{self.decimals}f}%"
        return f"{sign}{'$' if self.style == 'money' else ''}{x:,.{self.decimals}f}"


@dataclass(frozen=True)
class Mark:
    """This cell states a named fact, such as "filed change/BI"."""

    row: int  # TOTAL for the total line
    column: str
    fact: str


@dataclass(frozen=True)
class Statement:
    """A number as one document shows it. Exhibits make their own; a memo or a form adds its own the same way."""

    document: str
    place: str
    fact: str
    shown: Any  # the rounded number, or text
    places: int | None  # decimals of ``shown``; None for text


@dataclass(frozen=True)
class Live:
    """How a spreadsheet works a cell out, where a column's own formula cannot say it.

    ``{key@3}`` is column ``key`` on row 3, ``{key@0:3}`` rows 0 to 3, and
    ``{id!key@3}`` the same in another exhibit. Rows count from 0; ``total`` is
    the total line.
    """

    row: int
    column: str
    formula: str


@dataclass(frozen=True)
class Exhibit:
    id: str
    title: str
    columns: tuple[Column, ...]
    rows: tuple[Mapping[str, Any], ...]  # full precision; rounding happens on display
    total: Mapping[str, Any] | None = None
    footnotes: tuple[str, ...] = ()
    marks: tuple[Mark, ...] = ()
    live: tuple[Live, ...] = ()

    def __post_init__(self) -> None:
        keys = [c.key for c in self.columns]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{self.id}: two columns share a key")
        for r in (*self.rows, *((self.total,) if self.total else ())):
            if set(r) - set(keys):
                raise ValueError(f"{self.id}: a row has values for unknown columns {sorted(set(r) - set(keys))}")
        for m in self.marks:
            if m.column not in keys or not (m.row == TOTAL and self.total is not None or 0 <= m.row < len(self.rows)):
                raise ValueError(f"{self.id}: '{m.fact}' points at a cell that does not exist")

    def numbers(self) -> dict[str, str]:
        """The number printed over each column, "(4a)" as "4a", by column key. One without its own follows the column before."""
        out: dict[str, str] = {}
        last = 0
        for c in self.columns:
            own = re.fullmatch(r"\((\d+)([a-z]?)\)", c.formula)
            last = int(own.group(1)) if own else last + 1
            out[c.key] = f"{last}{own.group(2)}" if own else str(last)
        return out

    def column(self, key: str) -> Column:
        return next(c for c in self.columns if c.key == key)

    def cell(self, row: int, column: str) -> Any:
        """The number as shown (rounded)."""
        r = self.total if row == TOTAL else self.rows[row]
        return self.column(column).rounded(r.get(column))  # type: ignore[union-attr]

    def place(self, row: int, column: str) -> str:
        first = self.columns[0]
        r = self.total if row == TOTAL else self.rows[row]
        return f"{'total' if row == TOTAL else first.show(r.get(first.key))}, {self.column(column).heading}"  # type: ignore[union-attr]

    def with_cell(self, row: int, column: str, value: Any) -> "Exhibit":
        """An edited copy, as a person might make in a spreadsheet."""
        if row == TOTAL:
            return replace(self, total={**(self.total or {}), column: value})
        return replace(self, rows=tuple({**r, column: value} if i == row else r for i, r in enumerate(self.rows)))

    def statements(self) -> tuple[Statement, ...]:
        out = []
        for m in self.marks:
            v = self.cell(m.row, m.column)
            out.append(Statement(self.id, self.place(m.row, m.column), m.fact, v, None if isinstance(v, str) or v is None else self.column(m.column).places))
        return tuple(out)

    # ---- plain views ----
    def table(self) -> list[list[str]]:
        """Heading row, then every row as displayed."""
        rows = [*self.rows, *((self.total,) if self.total is not None else ())]
        return [[c.heading for c in self.columns], *([c.show(r.get(c.key)) for c in self.columns] for r in rows)]

    def text(self) -> str:
        t = self.table()
        width = [max(len(r[i]) for r in t) for i in range(len(self.columns))]
        lines = [self.title, ""]
        for r in t:
            lines.append("  ".join(v.ljust(w) if c.style == "text" else v.rjust(w) for v, w, c in zip(r, width, self.columns)).rstrip())
        return "\n".join(lines + ([""] + list(self.footnotes) if self.footnotes else []))

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "Exhibit":
        d = json.loads(s)
        return cls(d["id"], d["title"], tuple(Column(**c) for c in d["columns"]), tuple(d["rows"]), d["total"], tuple(d["footnotes"]),
                   tuple(Mark(**m) for m in d["marks"]), tuple(Live(**x) for x in d.get("live", ())))


def exhibit(id: str, title: str, columns: Sequence[Column], rows: Iterable[Mapping[str, Any]], *, total: Mapping[str, Any] | bool | None = None,
            footnotes: Sequence[str] = (), facts: Mapping[str, str] | None = None, total_facts: Mapping[str, str] | None = None, by: str | None = None, live: Sequence[Live] = ()) -> Exhibit:
    """Build an exhibit.

    ``total=True`` adds up the ``adds`` columns; a mapping gives other totals and
    is filled in with those sums. ``facts`` names a column's facts with the row
    label filled in: ``{"filed": "filed change/{}"}``, by the ``by`` column
    (default: the first).
    """
    rows = tuple(dict(r) for r in rows)
    by = by or columns[0].key
    if total is not None and total is not False:
        sums = {c.key: sum(r[c.key] for r in rows if r.get(c.key) is not None) for c in columns if c.adds}
        total = {columns[0].key: "Total"} | sums | (dict(total) if isinstance(total, Mapping) else {})
    marks = [Mark(i, k, f.format(r[by])) for k, f in (facts or {}).items() for i, r in enumerate(rows) if r.get(k) is not None]
    marks += [Mark(TOTAL, k, f) for k, f in (total_facts or {}).items()]
    return Exhibit(id, title, tuple(columns), rows, total or None, tuple(footnotes), tuple(marks), tuple(live))
