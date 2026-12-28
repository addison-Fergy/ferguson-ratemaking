"""Filling in a state's Excel form without changing the form.

A state's workbook is protected, runs on macros and says that its formulas may
not be altered. Spreadsheet libraries rewrite the whole file when they save, and
lose its buttons, drop-downs and macros on the way. ``Form`` edits only the
cells it is told to, inside the file as the state published it:

* a locked cell, or one that holds a formula, is refused
* a formula the state left unlocked as a suggestion is replaced only when asked
* every other part of the file is copied byte for byte

``differences`` compares a filled form with the blank one, so the claim that no
formula was touched is checked and not assumed. ``recalculate`` works the
form's own formulas out with LibreOffice, so its answers can be compared with
the engine's before anyone opens it.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import zipfile
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
S = f"{{{NS}}}"
ERRORS = ("#N/A", "#REF!", "#NAME?", "#DIV/0!", "#NULL!", "#NUM!", "#VALUE!")


class FormError(ValueError):
    """The form cannot take this value, or is not the form expected."""


def _xml(data: bytes):
    from lxml import etree

    return etree.fromstring(data, etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=True))


def _bytes(root) -> bytes:
    from lxml import etree

    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def column_number(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n


def column_letters(n: int) -> str:
    out = ""
    while n:
        n, r = divmod(n - 1, 26)
        out = chr(65 + r) + out
    return out


def split(ref: str) -> tuple[str, int]:
    m = re.fullmatch(r"([A-Z]{1,3})(\d+)", ref)
    if not m:
        raise FormError(f"'{ref}' is not a cell")
    return m[1], int(m[2])


def at(column: str | int, row: int) -> str:
    return f"{column if isinstance(column, str) else column_letters(column)}{row}"


def serial(d: date) -> int:
    """A date as Excel counts it."""
    return (date(d.year, d.month, d.day) - date(1899, 12, 30)).days


@dataclass
class _Sheet:
    part: str
    root: Any
    protected: bool
    cells: dict[str, Any]
    changed: bool = False


@dataclass(frozen=True)
class Put:
    """One value written, and what it is for."""

    sheet: str
    cell: str
    value: Any
    meaning: str = ""
    replaced: str = ""  # the suggested formula it took the place of


@dataclass
class Form:
    """A state's workbook, open for filling."""

    path: Path
    parts: dict[str, bytes]
    order: list[zipfile.ZipInfo]
    where: dict[str, str]  # sheet name -> part
    puts: list[Put] = field(default_factory=list)
    _open: dict[str, _Sheet] = field(default_factory=dict, repr=False)
    _strings: list[str] | None = field(default=None, repr=False)
    _unlocked: list[bool] | None = field(default=None, repr=False)

    @classmethod
    def read(cls, path: str | Path) -> "Form":
        path = Path(path)
        try:
            with zipfile.ZipFile(path) as z:
                order = z.infolist()
                parts = {i.filename: z.read(i) for i in order}
            book, rels = _xml(parts["xl/workbook.xml"]), _xml(parts["xl/_rels/workbook.xml.rels"])
        except (zipfile.BadZipFile, KeyError) as e:
            raise FormError(f"{path.name} is not an Excel workbook of the .xlsx or .xlsm kind") from e
        target = {r.get("Id"): r.get("Target") for r in rels}
        where = {}
        for s in book.iter(f"{S}sheet"):
            t = target[s.get(f"{{{REL}}}id")]
            where[s.get("name")] = t.lstrip("/") if t.startswith("/") else f"xl/{t}"
        return cls(path, parts, order, where)

    # ---- reading ----

    @property
    def sheets(self) -> tuple[str, ...]:
        return tuple(self.where)

    def _sheet(self, name: str) -> _Sheet:
        if name not in self._open:
            if name not in self.where:
                raise FormError(f"{self.path.name} has no sheet '{name}'")
            root = _xml(self.parts[self.where[name]])
            guard = root.find(f"{S}sheetProtection")
            self._open[name] = _Sheet(
                self.where[name], root, guard is not None and guard.get("sheet") in ("1", "true"), {c.get("r"): c for c in root.iter(f"{S}c")}
            )
        return self._open[name]

    def _text(self, i: int) -> str:
        if self._strings is None:
            root = _xml(self.parts["xl/sharedStrings.xml"])
            # phonetic guides (rPh) are not part of the text
            self._strings = ["".join(t.text or "" for t in si.iter(f"{S}t") if t.getparent().tag != f"{S}rPh") for si in root.iter(f"{S}si")]
        return self._strings[i]

    def formula(self, sheet: str, cell: str) -> str | None:
        c = self._sheet(sheet).cells.get(cell)
        f = None if c is None else c.find(f"{S}f")
        return None if f is None else (f.text or "") + (f" [shared {f.get('si')}]" if f.get("t") == "shared" else "")

    def value(self, sheet: str, cell: str) -> Any:
        """The stored value; for a formula, its last worked-out answer."""
        c = self._sheet(sheet).cells.get(cell)
        if c is None:
            return None
        kind, v = c.get("t"), c.find(f"{S}v")
        if kind == "inlineStr":
            return "".join(t.text or "" for t in c.iter(f"{S}t"))
        if v is None or v.text is None:
            return None
        if kind == "s":
            return self._text(int(v.text))
        if kind == "b":
            return v.text == "1"
        return v.text if kind in ("str", "e", "d") else float(v.text)

    def locked(self, sheet: str, cell: str) -> bool:
        """Whether Excel would refuse to change the cell."""
        s = self._sheet(sheet)
        if not s.protected:
            return False
        if self._unlocked is None:
            xfs = _xml(self.parts["xl/styles.xml"]).find(f"{S}cellXfs")
            self._unlocked = [(p := x.find(f"{S}protection")) is not None and p.get("locked") in ("0", "false") for x in xfs]
        c = s.cells.get(cell)
        return c is None or not self._unlocked[int(c.get("s", 0))]

    def cells(self, sheet: str) -> tuple[str, ...]:
        return tuple(self._sheet(sheet).cells)

    def expect(self, landmarks: Mapping[tuple[str, str], str]) -> None:
        """Refuse a form whose labels are not where the cell map says. A new edition may have moved them."""
        squeeze = lambda x: re.sub(r"\W+", " ", str(x or "")).strip().lower()
        wrong = [
            f"{sheet} {cell} should read '{text}' and reads '{str(self.value(sheet, cell) or '')[:60]}'"
            for (sheet, cell), text in landmarks.items()
            if sheet not in self.where or not squeeze(self.value(sheet, cell)).startswith(squeeze(text))
        ]
        if wrong:
            raise FormError(f"{self.path.name} is not the edition this was built for: " + "; ".join(wrong[:3]) + (f"; and {len(wrong) - 3} more" if len(wrong) > 3 else ""))

    # ---- writing ----

    def put(self, sheet: str, cell: str, value: Any, meaning: str = "", *, replace_default: bool = False) -> None:
        """Type ``value`` into a cell a person could type into. None clears it."""
        s = self._sheet(sheet)
        if self.locked(sheet, cell):
            raise FormError(f"{sheet} {cell} is locked, so it is not a cell to fill in")
        c = s.cells.get(cell) if s.cells.get(cell) is not None else self._new(s, cell)
        had, f = "", c.find(f"{S}f")
        if f is not None:
            if not replace_default:
                raise FormError(f"{sheet} {cell} holds a formula")
            if f.get("ref") and f.get("ref") != cell:
                raise FormError(f"{sheet} {cell} holds a formula other cells share")
            had = f.text or "shared formula"
            self._drop_chain()
        if isinstance(value, float) and value != value or value in (float("inf"), float("-inf")):
            raise FormError(f"{sheet} {cell} would hold something that is not a number")
        for child in list(c):
            c.remove(child)
        c.attrib.pop("t", None)
        self._fill(c, value)
        self._turn_control(sheet, cell, value)
        s.changed = True
        self.puts.append(Put(sheet, cell, value, meaning, had))

    def _turn_control(self, sheet: str, cell: str, value: Any) -> None:
        """Let a drop-down or check box that writes to this cell show the choice made, as it would had a person made it."""
        folder, _, name = self.where[sheet].rpartition("/")
        own = {"xl/ctrlProps/" + x for x in re.findall(r'Target="\.\./ctrlProps/([^"]+)"', self.parts.get(f"{folder}/_rels/{name}.rels", b"").decode())}
        named = dict(re.findall(r'<definedName name="([^"]+)"[^>]*>([^<]*)', self.parts["xl/workbook.xml"].decode()))
        for part in [p for p in self.parts if p.startswith("xl/ctrlProps/")]:
            data = self.parts[part]
            found = re.search(rb' fmlaLink="([^"]+)"', data)
            if not found:
                continue
            link = found.group(1).decode()
            page, _, link = named.get(link, link).replace("$", "").rpartition("!")
            if link != cell or (page.strip("'") != sheet if page else part not in own):
                continue
            if b'objectType="CheckBox"' in data:
                data = data.replace(b' checked="Checked"', b"")
                self.parts[part] = data.replace(b" fmlaLink=", b' checked="Checked" fmlaLink=', 1) if value else data
            else:
                self.parts[part] = re.sub(rb' sel="\d+"', b' sel="%d"' % int(value), data)

    @staticmethod
    def _fill(c, value: Any) -> None:
        from lxml import etree

        if value is None:
            return
        if isinstance(value, bool):
            c.set("t", "b")
            etree.SubElement(c, f"{S}v").text = str(int(value))
        elif isinstance(value, (date, datetime)):
            etree.SubElement(c, f"{S}v").text = str(serial(value))
        elif isinstance(value, str):
            c.set("t", "inlineStr")
            t = etree.SubElement(etree.SubElement(c, f"{S}is"), f"{S}t")
            t.text = value
            if value != value.strip() or "\n" in value:
                t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        else:
            x = float(value)
            etree.SubElement(c, f"{S}v").text = repr(int(x)) if x == int(x) and abs(x) < 1e15 else repr(x)

    @staticmethod
    def _new(s: _Sheet, cell: str):
        """A cell the file does not store yet, only possible on a sheet without protection."""
        from lxml import etree

        letters, row = split(cell)
        data = s.root.find(f"{S}sheetData")
        r = next((x for x in data if int(x.get("r")) >= row), None)
        if r is None or int(r.get("r")) != row:
            new = etree.Element(f"{S}row", r=str(row))
            data.append(new) if r is None else r.addprevious(new)
            r = new
        c = etree.Element(f"{S}c", r=cell)
        after = next((x for x in r if column_number(split(x.get("r"))[0]) > column_number(letters)), None)
        r.append(c) if after is None else after.addprevious(c)
        s.cells[cell] = c
        return c

    def _drop_chain(self) -> None:
        """The order Excel works formulas out in. Excel rebuilds it, and calls the file damaged if it names a cell without a formula."""
        if self.parts.pop("xl/calcChain.xml", None) is None:
            return
        for part, tag, key in (("[Content_Types].xml", "Override", "PartName"), ("xl/_rels/workbook.xml.rels", "Relationship", "Target")):
            root = _xml(self.parts[part])
            for x in [x for x in root if (x.get(key) or "").endswith("calcChain.xml")]:
                root.remove(x)
            self.parts[part] = _bytes(root)

    def show(self, sheet: str, visible: bool = True) -> None:
        """Turn a page on or off, as the form's own macro does when a coverage is named."""
        book = _xml(self.parts["xl/workbook.xml"])
        s = next((x for x in book.iter(f"{S}sheet") if x.get("name") == sheet), None)
        if s is None:
            raise FormError(f"{self.path.name} has no sheet '{sheet}'")
        s.attrib.pop("state", None) if visible else s.set("state", "veryHidden")
        self.parts["xl/workbook.xml"] = _bytes(book)

    def shown(self, sheet: str) -> bool:
        book = _xml(self.parts["xl/workbook.xml"])
        return any(x.get("name") == sheet and x.get("state") in (None, "visible") for x in book.iter(f"{S}sheet"))

    def hidden(self, sheet: str, cell: str) -> bool:
        """Whether the cell is in a hidden row."""
        row = self._sheet(sheet).root.find(f"{S}sheetData/{S}row[@r='{split(cell)[1]}']")
        return row is not None and row.get("hidden") in ("1", "true")

    def show_rows(self, sheet: str, rows: Iterable[int], visible: bool = True) -> None:
        s, want = self._sheet(sheet), set(rows)
        for r in s.root.iter(f"{S}row"):
            if int(r.get("r")) in want and (r.get("hidden") in ("1", "true")) == visible:
                r.attrib.pop("hidden", None) if visible else r.set("hidden", "1")
                s.changed = True

    def store(self, answers: Mapping[tuple[str, str], Any]) -> None:
        """Keep worked-out answers beside their formulas, for programs that show a file without working it out."""
        from lxml import etree

        for (sheet, cell), value in answers.items():
            s = self._sheet(sheet)
            c = s.cells.get(cell)
            if c is None or c.find(f"{S}f") is None:
                continue
            v = c.find(f"{S}v")
            if v is None:
                v = etree.SubElement(c, f"{S}v")
            c.attrib.pop("t", None)
            if value is None:
                c.set("t", "str")
                v.text = ""
            elif isinstance(value, bool):
                c.set("t", "b")
                v.text = str(int(value))
            elif isinstance(value, str):
                c.set("t", "e" if value in ERRORS else "str")
                v.text = value
            else:
                v.text = str(serial(value)) if isinstance(value, date) else repr(float(value))
            s.changed = True

    def save(self, path: str | Path) -> Path:
        """Write the filled form. Excel works everything out again when it opens."""
        for s in self._open.values():
            if s.changed:
                self.parts[s.part] = _bytes(s.root)
        book = _xml(self.parts["xl/workbook.xml"])
        calc = book.find(f"{S}calcPr")
        if calc is not None:
            calc.set("fullCalcOnLoad", "1")
            self.parts["xl/workbook.xml"] = _bytes(book)
        path = Path(path)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for i in self.order:
                if i.filename in self.parts:
                    z.writestr(zipfile.ZipInfo(i.filename, i.date_time), self.parts[i.filename], zipfile.ZIP_DEFLATED)
        return path


# ---- was the form left alone? -----------------------------------------------------------


@dataclass(frozen=True)
class Difference:
    sheet: str
    cell: str
    what: str


def _content(c) -> tuple:
    f = c.find(f"{S}f")
    return (None if f is None else (f.text, f.get("t"), f.get("si"), f.get("ref")), c.get("s"))


def differences(blank: Form, filled: Form) -> tuple[Difference, ...]:
    """Everything in the filled form a person could not have typed: changed formulas, locked cells, styles, macros and other parts.

    Suggested formulas replaced on purpose are in it too, so they can be explained. Empty means only input cells differ.
    """
    out = []
    if set(blank.where) != set(filled.where):
        out.append(Difference("", "", "sheets were added or removed"))
    mine = {*blank.where.values(), "xl/workbook.xml", "xl/calcChain.xml", "[Content_Types].xml", "xl/_rels/workbook.xml.rels"}
    for part in sorted({*blank.parts, *filled.parts} - mine):
        a, b = blank.parts.get(part), filled.parts.get(part)
        if part.startswith("xl/ctrlProps/") and a and b:  # a drop-down box may show another choice
            a, b = (re.sub(rb' sel="\d+"| checked="Checked"', b"", x) for x in (a, b))
        if a != b:
            out.append(Difference("", "", f"{part} was changed"))
    for name in blank.where:
        if name not in filled.where:
            continue
        a, b = blank._sheet(name), filled._sheet(name)
        for tag in ("sheetProtection", "dataValidations", "conditionalFormatting", "mergeCells"):
            x, y = ([_bytes(e) for e in s.root.iter(f"{S}{tag}")] for s in (a, b))
            if x != y:
                out.append(Difference(name, "", f"{tag} was changed"))
        for ref in sorted({*a.cells, *b.cells}, key=lambda r: (split(r)[1], column_number(split(r)[0]))):
            x, y = a.cells.get(ref), b.cells.get(ref)
            if x is None or y is None:
                if a.protected or x is not None:
                    out.append(Difference(name, ref, "cell was added" if x is None else "cell was removed"))
            elif _content(x) != _content(y):
                out.append(Difference(name, ref, "formula was changed" if x.find(f"{S}f") is not None else "a formula or format was added"))
            elif x.find(f"{S}f") is None and blank.locked(name, ref) and blank.value(name, ref) != filled.value(name, ref):
                out.append(Difference(name, ref, "locked value was changed"))
    return tuple(out)


# ---- the form's own answers ---------------------------------------------------------------


def calculator() -> str | None:
    return shutil.which("soffice") or shutil.which("libreoffice")


def _upward_ranges(formula: str) -> str:
    """OFFSET with a negative height, which Excel reads as "upward" and LibreOffice refuses, said another way."""
    out, i = "", 0
    while (k := formula.find("OFFSET(", i)) >= 0:
        start, depth, parts, j, quoted = k + 7, 0, [], k + 7, False
        while j < len(formula):
            ch = formula[j]
            if ch in "\"'":
                quoted = ch if not quoted else (False if quoted == ch else quoted)
            elif not quoted:
                if ch == ")" and depth == 0:
                    break
                depth += (ch == "(") - (ch == ")")
                if ch == "," and depth == 0:
                    parts.append(formula[start:j])
                    start = j + 1
            j += 1
        parts.append(formula[start:j])
        if len(parts) == 4 and parts[1].strip() == "0" and parts[3].strip().startswith("-"):
            height = parts[3].strip()
            parts = [parts[0], f"1+({height})", parts[2], f"-({height})"]
        out += formula[i : k + 7] + ",".join(_upward_ranges(p) for p in parts)
        i = j
    return out + formula[i:]


_today: date | None = None


@contextmanager
def as_of(day: date) -> Iterator[None]:
    """Work forms out as if it were ``day``. A state's form turns away data that is months old, so an old filing needs its own date."""
    global _today
    before, _today = _today, day
    try:
        yield
    finally:
        _today = before


def recalculate(form: Form | str | Path, sheets: Iterable[str] = ()) -> dict[tuple[str, str], Any]:
    """Every value of the form after its own formulas run, by (sheet, cell). ``sheets`` limits what is returned."""
    program = calculator()
    if program is None:
        raise RuntimeError("LibreOffice is needed to work out a form's formulas")
    import openpyxl

    with tempfile.TemporaryDirectory() as tmp:
        source = form if isinstance(form, Form) else Form.read(form)
        # without stored answers LibreOffice has to work every formula out
        copy = Form(source.path, dict(source.parts), list(source.order), dict(source.where))
        for name in copy.where:
            s = copy._sheet(name) if name not in source._open else deepcopy(source._open[name])
            for c in s.root.iter(f"{S}c"):
                if c.find(f"{S}f") is not None and c.find(f"{S}v") is not None:
                    c.remove(c.find(f"{S}v"))
                    c.attrib.pop("t", None)
                f = c.find(f"{S}f")
                if f is not None and f.text:  # in the copy that is worked out, never in the form
                    if "OFFSET(" in f.text:
                        f.text = _upward_ranges(f.text)
                    if _today is not None:
                        f.text = f.text.replace("TODAY()", f"DATE({_today.year},{_today.month},{_today.day})")
            s.changed = True
            copy._open[name] = s
        given = copy.save(Path(tmp) / f"form{source.path.suffix or '.xlsx'}")
        out = Path(tmp) / "out"
        done = subprocess.run(
            [program, f"-env:UserInstallation=file://{tmp}/profile", "--headless", "--convert-to", "xlsx:Calc MS Excel 2007 XML", "--outdir", str(out), str(given)],
            capture_output=True, text=True, timeout=600,
        )
        made = out / "form.xlsx"
        if not made.exists():
            raise RuntimeError(f"LibreOffice could not work out {source.path.name}: {done.stderr.strip()[-300:]}")
        book = openpyxl.load_workbook(made, data_only=True, read_only=True, keep_links=False)
        want = tuple(sheets) or source.sheets
        return {(n, c.coordinate): c.value for n in want for row in book[n].iter_rows() for c in row if c.value is not None}


__all__ = ["Difference", "Form", "FormError", "Put", "as_of", "at", "calculator", "column_letters", "column_number", "differences", "recalculate", "serial", "split"]
