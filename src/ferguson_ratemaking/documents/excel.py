"""Exhibits as an Excel workbook whose arithmetic still works.

States ask for exhibits with their formulas. An exhibit says how a column is
worked out in the words printed over it, "(2) x (3)"; here those become cell
formulas. Each one is worked out in Python first and is written only if it
gives the engine's own number, so a spreadsheet can never disagree with the
exhibit it came from. Cells without a formula hold the full number, not the
rounded one.
"""

from __future__ import annotations

import ast
import operator
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from ..exhibits.sheet import TOTAL, Exhibit

_OPS: dict[type, Callable] = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}
_BAD = re.compile(r"[\[\]:*?/\\]")
_LIVE = re.compile(r"\{(?:([^{}!]+)!)?([^{}@!]+)@(total|\d+)(?::(\d+))?\}")
CLOSE = 1e-9


def _work_out(text: str) -> float:
    """Arithmetic on plain numbers, nothing else."""

    def go(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return go(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -go(n.operand)
        raise ValueError(text)

    return go(ast.parse(text, mode="eval"))


def _formula(how: str, find: Callable[[str], tuple[str, Any] | None], value: Any) -> str | None:
    """``how`` as a cell formula, if every number it names is on the page and it gives ``value``."""
    excel, plain, gone = [], [], False

    def put(m: re.Match) -> str:
        nonlocal gone
        hit = find(m.group(1))
        if hit is None or not isinstance(hit[1], (int, float)):
            gone = True
            return "0"
        excel.append(hit[0])
        plain.append(repr(float(hit[1])))
        return f"\0{len(excel) - 1}\0"

    text = re.sub(r"\((\d+[a-z]?)\)", put, how).replace(" x ", " * ")
    if gone or not excel or re.search(r"[A-Za-z]", text):
        return None
    fill = lambda parts: re.sub("\0(\\d+)\0", lambda m: parts[int(m.group(1))], text)
    try:
        got = _work_out(fill([f"({p})" for p in plain]).replace("^", "**"))
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return None
    return "=" + fill(excel) if abs(got - float(value)) <= CLOSE * max(1.0, abs(float(value))) else None


def _number_format(style: str, decimals: int) -> str:
    places = "." + "0" * decimals if decimals else ""
    return {"percent": f"0{places}%", "money": f'"$"#,##0{places};-"$"#,##0{places}', "factor": f"0{places}", "number": f"#,##0{places}"}.get(style, "General")


def sheet_names(exhibits: Sequence[Exhibit]) -> dict[str, str]:
    """Exhibit id -> a sheet name Excel accepts, no two alike."""
    out: dict[str, str] = {}
    for e in exhibits:
        base = _BAD.sub(" ", e.id).strip("' ")[:31]
        name, n = base, 2
        while name.lower() in {v.lower() for v in out.values()}:
            name = f"{base[: 31 - len(str(n)) - 1]} {n}"
            n += 1
        out[e.id] = name
    return out


def workbook(exhibits: Iterable[Exhibit], *, title: str, header: str = "", contents: bool = True):
    """The exhibits as an openpyxl workbook, one sheet each. ``header`` is printed at the top of every page."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    exhibits = tuple(exhibits)
    names, by_id = sheet_names(exhibits), {e.id: e for e in exhibits}
    book = Workbook()
    book.remove(book.active)
    plain, bold, given, small = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True), Font(name="Arial", size=10, color="1F3FBF"), Font(name="Arial", size=9, italic=True)
    shade, line = PatternFill("solid", fgColor="E8ECF1"), Side(style="thin", color="8A94A3")

    def text(ws: Any, row: int, column: int, v: str, font: Any, wrap: bool = False) -> Any:
        c = ws.cell(row, column, v)
        c.data_type = "s"  # a label that starts with "=" is still a label
        c.font, c.alignment = font, Alignment(wrap_text=wrap, vertical="top")
        return c

    if contents:
        ws = book.create_sheet("Contents")
        text(ws, 1, 1, title, Font(name="Arial", size=14, bold=True))
        if header:
            text(ws, 2, 1, header, plain)
        text(ws, 3, 1, "Blue numbers are data or selections. Black numbers are formulas.", small)
        for r, e in enumerate(exhibits, 5):
            c = text(ws, r, 1, e.id, Font(name="Arial", size=10, color="1F3FBF", underline="single"))
            c.hyperlink = f"#'{names[e.id].replace(chr(39), chr(39) * 2)}'!A1"
            text(ws, r, 2, e.title, plain)
        ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 38, 80

    FIRST = 5  # row of the first line of data
    letter = {e.id: {c.key: get_column_letter(i) for i, c in enumerate(e.columns, 1)} for e in exhibits}
    at = lambda e, row, key: f"{letter[e.id][key]}{FIRST + (len(e.rows) if row == TOTAL else row)}"
    for e in exhibits:
        ws = book.create_sheet(names[e.id])
        text(ws, 1, 1, e.title, Font(name="Arial", size=12, bold=True))
        if header:
            text(ws, 2, 1, header, small)
        number, live = e.numbers(), {(x.row, x.column): x.formula for x in e.live}
        keys = {v: k for k, v in number.items()}
        steps = {c.key for c in e.columns} >= {"n", "how"}
        lines = {str(r["n"]).strip("()"): i for i, r in enumerate(e.rows)} if steps else {}

        def resolve(m: re.Match, here: Exhibit = e) -> str:
            other = by_id.get(m.group(1)) if m.group(1) else here
            if other is None:
                raise KeyError(m.group(1))
            row = TOTAL if m.group(3) == "total" else int(m.group(3))
            cells = at(other, row, m.group(2)) + (f":{at(other, int(m.group(4)), m.group(2))}" if m.group(4) else "")
            return cells if other is here else f"'{names[other.id].replace(chr(39), chr(39) * 2)}'!{cells}"

        for i, c in enumerate(e.columns, 1):
            h = text(ws, 3, i, c.heading, bold, wrap=True)
            h.fill, h.alignment = shade, Alignment(wrap_text=True, vertical="bottom", horizontal="left" if c.style == "text" else "right")
            f = text(ws, 4, i, "" if steps else c.formula, small)
            f.border, f.alignment = Border(bottom=line), Alignment(horizontal="right", wrap_text=True)
        for row in [*range(len(e.rows)), *([TOTAL] if e.total is not None else [])]:
            values = e.total if row == TOTAL else e.rows[row]
            r = FIRST + (len(e.rows) if row == TOTAL else row)
            for i, c in enumerate(e.columns, 1):
                v = values.get(c.key)  # type: ignore[union-attr]
                if c.style == "text" or isinstance(v, str):
                    text(ws, r, i, "" if v is None else str(v), bold if row == TOTAL else plain, wrap=True)
                    if row == TOTAL:
                        ws.cell(r, i).border = Border(top=line)
                    continue
                formula = None
                if v is not None:
                    v = float(v)
                    if (row, c.key) in live:
                        try:
                            formula = "=" + _LIVE.sub(resolve, live[row, c.key])
                        except KeyError:  # it rests on an exhibit that is not in this workbook
                            formula = None
                    elif row == TOTAL and c.adds and e.rows:
                        same = sum(float(x[c.key]) for x in e.rows if x.get(c.key) is not None)
                        if abs(same - v) <= CLOSE * max(1.0, abs(v)):
                            formula = f"=SUM({at(e, 0, c.key)}:{at(e, len(e.rows) - 1, c.key)})"
                    elif steps and values.get("how"):  # type: ignore[union-attr]
                        def line_of(n: str) -> tuple[str, Any] | None:
                            if n not in lines:
                                return None
                            k = lines[n]
                            key = next((x.key for x in e.columns if x.style != "text" and e.rows[k].get(x.key) is not None), None)
                            return None if key is None else (at(e, k, key), e.rows[k][key])

                        formula = _formula(str(values["how"]), line_of, v)  # type: ignore[index]
                    elif c.formula and not re.fullmatch(r"\(\d+[a-z]?\)", c.formula):  # a bare number is the column's own name
                        formula = _formula(c.formula, lambda n: (at(e, row, keys[n]), values.get(keys[n])) if n in keys else None, v)  # type: ignore[union-attr]
                cell = ws.cell(r, i, formula or v)
                cell.number_format = _number_format(c.style, c.decimals)
                cell.font = bold if row == TOTAL else plain if formula else given
                cell.alignment = Alignment(vertical="top")
                if row == TOTAL:
                    cell.border = Border(top=line)
        end = FIRST + len(e.rows) + (e.total is not None) + 1
        for k, note in enumerate(e.footnotes):
            text(ws, end + k, 1, note, small)
        for i, c in enumerate(e.columns, 1):
            longest = max([len(c.show(x.get(c.key))) for x in (*e.rows, *((e.total,) if e.total else ()))] or [0])
            ws.column_dimensions[get_column_letter(i)].width = min(max(longest + 3, 11, min(len(c.heading), 16)), 60)
        ws.freeze_panes = f"A{FIRST}"
        ws.page_setup.orientation, ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = "landscape", 1, 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.print_title_rows = "1:4"
        ws.oddHeader.right.text, ws.oddFooter.left.text, ws.oddFooter.right.text = e.id.replace("&", "&&"), header.replace("&", "&&"), "Page &P of &N"
    return book


def write(path: str | Path, exhibits: Iterable[Exhibit], *, title: str, header: str = "", contents: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook(exhibits, title=title, header=header, contents=contents).save(path)
    return path


__all__ = ["sheet_names", "workbook", "write"]
