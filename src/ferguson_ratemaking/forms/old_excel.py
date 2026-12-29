"""Fill in a state's form that is still an old Excel file (.xls).

The Department's class plan application is one. Converting it to a newer format
moves its check boxes, so the file itself is edited: values go into cells,
boxes are ticked, and every other record of the workbook stays as it was,
which ``changes`` proves.

A workbook in this format is a list of records inside a small file system.
Three things are touched besides the cells: the shared list of texts, the
places where each sheet starts, and an index of rows that Excel does not need
and works out again when the file is saved there.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from .workbook import Difference, FormError, Put, at, column_number, serial, split

BOF, EOF, BOUNDSHEET, SST, EXTSST, CONTINUE = 0x809, 0x0A, 0x85, 0xFC, 0xFF, 0x3C
INDEX, DBCELL, MERGED, OBJ, DRAWING, STRING = 0x20B, 0xD7, 0xE5, 0x5D, 0xEC, 0x207
BLANK, MULBLANK, LABELSST, LABEL, NUMBER, RK, MULRK, FORMULA, BOOLERR = 0x201, 0xBE, 0xFD, 0x204, 0x203, 0x27E, 0xBD, 0x06, 0x205
CELLS = (BLANK, MULBLANK, LABELSST, LABEL, NUMBER, RK, MULRK, FORMULA, BOOLERR)
AFTER_FORMULA = (STRING, 0x4BC, 0x221, 0x236)  # a formula's text answer, shared formula, array or table
MOST = 8224  # bytes in one record
ANCHOR = bytes.fromhex("000010f012000000")
CHECKED, CHECKED_TOO, KIND = 0x0A, 0x12, 0x15  # parts of a check box's record; Excel keeps its state twice
FREE, END, FAT_SECTOR = 0xFFFFFFFF, 0xFFFFFFFE, 0xFFFFFFFD


# ---- the file around the workbook ---------------------------------------------------------


class _Container:
    """The file system of an old Office file: sectors, and a table that says which follows which."""

    def __init__(self, data: bytes) -> None:
        if data[:8] != bytes.fromhex("d0cf11e0a1b11ae1"):
            raise FormError("the file is not an Excel workbook of the .xls kind")
        self.data = bytearray(data)
        self.size = 1 << struct.unpack_from("<H", data, 30)[0]
        count, self.directory = struct.unpack_from("<I", data, 44)[0], struct.unpack_from("<I", data, 48)[0]
        if count > 109:
            raise FormError("the file is too large for this reader")
        self.fat_sectors = list(struct.unpack_from("<109I", data, 76)[:count])
        self.fat = [x for s in self.fat_sectors for x in struct.unpack_from(f"<{self.size // 4}I", self.data, self._at(s))]
        self.entry, start, self.length = self._find("Workbook")
        self.chain = self._chain(start)

    def _at(self, sector: int) -> int:
        return 512 + sector * self.size

    def _chain(self, s: int) -> list[int]:
        out: list[int] = []
        while s < 0xFFFFFFFA:
            if s >= len(self.fat) or len(out) > len(self.fat):
                raise FormError("the file is damaged")
            out.append(s)
            s = self.fat[s]
        return out

    def _read(self, chain: Sequence[int]) -> bytes:
        return b"".join(bytes(self.data[self._at(s) : self._at(s) + self.size]) for s in chain)

    def _find(self, name: str) -> tuple[int, int, int]:
        for s in self._chain(self.directory):
            for k in range(0, self.size, 128):
                e = self._at(s) + k
                n = struct.unpack_from("<H", self.data, e + 64)[0]
                if n and bytes(self.data[e : e + n - 2]).decode("utf-16le") == name:
                    start, length = struct.unpack_from("<II", self.data, e + 116)
                    if length < 4096:
                        raise FormError("the workbook is smaller than this reader expects")
                    return e, start, length
        raise FormError("the file holds no workbook")

    @property
    def workbook(self) -> bytes:
        return self._read(self.chain)[: self.length]

    def with_workbook(self, stream: bytes) -> bytes:
        """The file with another workbook in it. Everything else keeps its place."""
        fat, data, chain = list(self.fat), bytearray(self.data), list(self.chain)
        sectors, per = list(self.fat_sectors), self.size // 4
        data += bytes(-(len(data) - 512) % self.size)

        def new() -> int:
            n = (len(data) - 512) // self.size
            data.extend(bytes(self.size))
            while n >= len(fat):
                fat.extend([FREE] * per)
                sectors.append(-1)
            return n

        need = max(-(-len(stream) // self.size), 1)
        while len(chain) < need:
            chain.append(new())
        for s in chain[need:]:
            fat[s] = FREE
        chain = chain[:need]
        for a, b in zip(chain, [*chain[1:], END]):
            fat[a] = b
        for i, s in enumerate(sectors):
            if s < 0:
                sectors[i] = new()
                fat[sectors[i]] = FAT_SECTOR
        for i, s in enumerate(chain):
            data[self._at(s) : self._at(s) + self.size] = stream[i * self.size : (i + 1) * self.size].ljust(self.size, b"\0")
        for i, s in enumerate(sectors):
            struct.pack_into(f"<{per}I", data, self._at(s), *fat[i * per : (i + 1) * per])
        struct.pack_into("<I", data, 44, len(sectors))
        struct.pack_into(f"<{len(sectors)}I", data, 76, *sectors)
        struct.pack_into("<II", data, self.entry + 116, chain[0], len(stream))
        return bytes(data)


# ---- texts ---------------------------------------------------------------------------------


def _text(s: str) -> bytes:
    """A text as the format stores it: its length, whether it needs wide letters, and the letters."""
    if len(s) > 32767:
        raise FormError("a cell holds at most 32,767 letters")
    try:
        return struct.pack("<HB", len(s), 0) + s.encode("latin-1")
    except UnicodeEncodeError:
        b = s.encode("utf-16le")
        return struct.pack("<HB", len(b) // 2, 1) + b


def _shared_texts(parts: Sequence[bytes]) -> list[str]:
    """The texts of the shared list, which may break off anywhere and go on in the next record."""
    count, part, p = struct.unpack_from("<I", parts[0], 4)[0], 0, 8

    def raw(n: int) -> bytes:
        nonlocal part, p
        out = b""
        while n:
            if p >= len(parts[part]):
                part, p = part + 1, 0
            piece = parts[part][p : p + n]
            out, p, n = out + piece, p + len(piece), n - len(piece)
        return out

    out = []
    for _ in range(count):
        n, flags = struct.unpack("<HB", raw(3))
        runs = struct.unpack("<H", raw(2))[0] if flags & 8 else 0
        extra = struct.unpack("<I", raw(4))[0] if flags & 4 else 0
        wide, s = flags & 1, ""
        while len(s) < n:
            if p >= len(parts[part]):  # letters that go on in a new record say again whether they are wide
                part, p = part + 1, 0
                wide, p = parts[part][0] & 1, 1
            take = min(n - len(s), (len(parts[part]) - p) // (2 if wide else 1))
            s, p = s + parts[part][p : p + take * (2 if wide else 1)].decode("utf-16le" if wide else "latin-1"), p + take * (2 if wide else 1)
        raw(4 * runs + extra)
        out.append(s)
    return out


def _rk(v: int) -> float:
    x = float(v >> 2 if v < 0x80000000 else (v >> 2) - (1 << 30)) if v & 2 else struct.unpack("<d", struct.pack("<Q", (v & 0xFFFFFFFC) << 32))[0]
    return x / 100 if v & 1 else x


# ---- the workbook -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Box:
    """A check box: its number on the sheet, and the cell it stands on or beside."""

    id: int
    row: int
    column: str


@dataclass
class OldForm:
    """A state's .xls workbook, open for filling."""

    path: Path
    records: list[tuple[int, bytes]]
    puts: list[Put] = field(default_factory=list)
    ticks: list[Put] = field(default_factory=list)
    _container: _Container | None = field(default=None, repr=False)
    _texts: list[str] = field(default_factory=list, repr=False)
    _added: list[str] = field(default_factory=list, repr=False)

    @classmethod
    def read(cls, path: str | Path) -> "OldForm":
        path = Path(path)
        box = _Container(path.read_bytes())
        stream, records, i = box.workbook, [], 0
        while i + 4 <= len(stream):
            t, n = struct.unpack_from("<HH", stream, i)
            records.append((t, stream[i + 4 : i + 4 + n]))
            i += 4 + n
        out = cls(path, records, _container=box)
        if any(t == 0x2F for t, _ in records[:10]):
            raise FormError(f"{path.name} is protected with a password")
        k = next((k for k, (t, _) in enumerate(records) if t == SST), None)
        out._texts = _shared_texts([records[k][1], *out._continued(k)]) if k is not None else []
        return out

    def _continued(self, k: int) -> list[bytes]:
        out = []
        while self.records[k + 1 + len(out)][0] == CONTINUE:
            out.append(self.records[k + 1 + len(out)][1])
        return out

    # ---- reading ----
    @property
    def sheets(self) -> tuple[str, ...]:
        return tuple(b[8 : 8 + b[6] * (1 + b[7])].decode("utf-16le" if b[7] else "latin-1") for t, b in self.records if t == BOUNDSHEET)

    def _span(self, sheet: str) -> range:
        """The records of a sheet. Sheets follow the workbook's own records in order."""
        if sheet not in self.sheets:
            raise FormError(f"{self.path.name} has no sheet '{sheet}'")
        starts = [i for i, (t, _) in enumerate(self.records) if t == BOF]
        k = self.sheets.index(sheet) + 1
        return range(starts[k], starts[k + 1] if k + 1 < len(starts) else len(self.records))

    def _cells(self, sheet: str) -> Iterator[tuple[int, int, int, int, int]]:
        """(record, row, column, format, place in a record that holds several)"""
        for i in self._span(sheet):
            t, b = self.records[i]
            if t in (MULBLANK, MULRK):
                row, first = struct.unpack_from("<HH", b)
                w = 2 if t == MULBLANK else 6
                for k in range((len(b) - 6) // w):
                    yield i, row, first + k, struct.unpack_from("<H", b, 4 + k * w)[0], k
            elif t in CELLS:
                yield i, *struct.unpack_from("<HHH", b), 0

    def _find(self, sheet: str, cell: str) -> tuple[int, int, int, int, int] | None:
        letters, row = split(cell)
        want = (row - 1, column_number(letters) - 1)
        return next((c for c in self._cells(sheet) if (c[1], c[2]) == want), None)

    def value(self, sheet: str, cell: str) -> Any:
        hit = self._find(sheet, cell)
        return None if hit is None else self._value(hit[0], hit[4])

    def _value(self, i: int, k: int) -> Any:
        t, b = self.records[i]
        if t == LABELSST:
            n = struct.unpack_from("<I", b, 6)[0]
            return self._texts[n] if n < len(self._texts) else self._added[n - len(self._texts)]
        if t == NUMBER:
            return struct.unpack_from("<d", b, 6)[0]
        if t == RK:
            return _rk(struct.unpack_from("<I", b, 6)[0])
        if t == MULRK:
            return _rk(struct.unpack_from("<I", b, 6 + 6 * k)[0])
        if t == FORMULA:
            if b[12:14] == b"\xff\xff":
                after = next((r for r in self.records[i + 1 : i + 4] if r[0] == STRING), None)
                return None if b[6] != 0 or after is None else after[1][3:].decode("utf-16le" if after[1][2] else "latin-1")
            return struct.unpack_from("<d", b, 6)[0]
        return None

    def values(self, sheet: str) -> dict[str, Any]:
        out = {at(c + 1, r + 1): self._value(i, k) for i, r, c, _, k in self._cells(sheet)}
        return {k: v for k, v in out.items() if v is not None}

    def expect(self, landmarks: Mapping[tuple[str, str], str]) -> None:
        """Refuse a form whose labels are not where the cell map says. A new edition may have moved them."""
        squeeze = lambda x: re.sub(r"\W+", " ", str(x or "")).strip().lower()
        wrong = [f"{s} {c} should read '{text}'" for (s, c), text in landmarks.items() if s not in self.sheets or not squeeze(self.value(s, c)).startswith(squeeze(text))]
        if wrong:
            raise FormError(f"{self.path.name} is not the edition this was built for: " + "; ".join(wrong[:3]) + (f"; and {len(wrong) - 3} more" if len(wrong) > 3 else ""))

    # ---- check boxes ----
    def _boxes(self, sheet: str) -> Iterator[tuple[Box, int]]:
        for i in self._span(sheet):
            t, b = self.records[i]
            if t != OBJ or len(b) < 8 or struct.unpack_from("<HHH", b) != (KIND, 0x12, 0x0B):
                continue
            before = self.records[i - 1][1]  # the drawing, which may go on in a record of its own
            p = before.find(ANCHOR)
            if self.records[i - 1][0] not in (DRAWING, CONTINUE) or p < 0:
                continue
            _, c1, _, r1, y1, _, _, r2, y2 = struct.unpack_from("<9H", before, p + 8)
            yield Box(struct.unpack_from("<H", b, 6)[0], int((r1 + y1 / 256 + r2 + y2 / 256) / 2 + 1), at(c1 + 1, 1)[:-1]), i

    def boxes(self, sheet: str) -> tuple[Box, ...]:
        return tuple(b for b, _ in self._boxes(sheet))

    def ticked(self, sheet: str, box: int) -> bool:
        b = self.records[self._box(sheet, box)][1]
        return any(struct.unpack_from("<H", b, p + 4)[0] == 1 for p in self._states(b))

    def _box(self, sheet: str, box: int) -> int:
        for b, i in self._boxes(sheet):
            if b.id == box:
                return i
        raise FormError(f"{sheet} has no check box {box}")

    @staticmethod
    def _states(b: bytes) -> list[int]:
        out, p = [], 0
        while p + 4 <= len(b):
            t, n = struct.unpack_from("<HH", b, p)
            if t in (CHECKED, CHECKED_TOO):
                out.append(p)
            p += 4 + n
            if t == 0:
                break
        return out

    def tick(self, sheet: str, box: int, meaning: str = "", on: bool = True) -> None:
        i = self._box(sheet, box)
        b = bytearray(self.records[i][1])
        for p in self._states(b):
            struct.pack_into("<H", b, p + 4, int(on))
        self.records[i] = (OBJ, bytes(b))
        self.ticks.append(Put(sheet, f"box {box}", on, meaning))

    # ---- writing ----
    def put(self, sheet: str, cell: str, value: Any, meaning: str = "", *, replace_default: bool = False) -> None:
        """Type ``value`` into a cell. The cell keeps its format; labels and formulas cannot be overwritten, whatever ``replace_default`` says."""
        letters, row = split(cell)
        r, c = row - 1, column_number(letters) - 1
        for i in self._span(sheet):
            if self.records[i][0] == MERGED:
                b = self.records[i][1]
                for k in range(struct.unpack_from("<H", b)[0]):
                    r1, r2, c1, c2 = struct.unpack_from("<4H", b, 2 + 8 * k)
                    if r1 <= r <= r2 and c1 <= c <= c2 and (r, c) != (r1, c1):
                        raise FormError(f"{sheet} {cell} is hidden inside the merged cell {at(c1 + 1, r1 + 1)}")
        hit = self._find(sheet, cell)
        mine = any((p.sheet, p.cell) == (sheet, cell) for p in self.puts)
        if hit is not None and self.records[hit[0]][0] not in (BLANK, MULBLANK) and not mine:
            raise FormError(f"{sheet} {cell} {'holds a formula' if self.records[hit[0]][0] == FORMULA else 'is part of the form'}, so it is not a cell to fill in")
        style = hit[3] if hit else 15  # 15 is the plain format
        new = self._record(r, c, style, value)
        if hit is None:
            before = [i for i, rr, cc, _, _ in self._cells(sheet) if rr == r and cc < c]
            later = [i for i, rr, cc, _, _ in self._cells(sheet) if rr == r and cc > c]
            if not before and not later:
                raise FormError(f"{sheet} {cell} is outside the form")
            place = later[0] if later else before[-1] + 1
            while not later and self.records[place][0] in AFTER_FORMULA:
                place += 1
            self.records.insert(place, new)
        elif self.records[hit[0]][0] == MULBLANK:
            i, b, k = hit[0], self.records[hit[0]][1], hit[4]
            first = struct.unpack_from("<H", b, 2)[0]
            formats = struct.unpack_from(f"<{(len(b) - 6) // 2}H", b, 4)
            self.records[i : i + 1] = [*_blanks(r, first, formats[:k]), new, *_blanks(r, c + 1, formats[k + 1 :])]
        else:
            self.records[hit[0]] = new
        self.puts.append(Put(sheet, cell, value, meaning))

    def _record(self, r: int, c: int, style: int, value: Any) -> tuple[int, bytes]:
        head = struct.pack("<HHH", r, c, style)
        if isinstance(value, (datetime, date)):
            value = serial(value.date() if isinstance(value, datetime) else value)
        if isinstance(value, str):
            if value not in self._added:
                self._added.append(value)
            return LABELSST, head + struct.pack("<I", len(self._texts) + self._added.index(value))
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or value in (float("inf"), float("-inf")):
            raise FormError(f"{value!r} is neither a number, a date nor a text")
        return NUMBER, head + struct.pack("<d", float(value))

    def store(self, sheet: str, cell: str, answer: float | str) -> None:
        """Keep a formula's answer with it, for readers that do not work formulas out. Excel works it out again when it opens the file."""
        hit = self._find(sheet, cell)
        if hit is None or self.records[hit[0]][0] != FORMULA:
            raise FormError(f"{sheet} {cell} holds no formula")
        i, b = hit[0], bytearray(self.records[hit[0]][1])
        if isinstance(answer, str):
            b[6:14] = b"\0\0\0\0\0\0\xff\xff"
        else:
            struct.pack_into("<d", b, 6, float(answer))
        self.records[i] = (FORMULA, bytes(b))
        k = i + 1
        while self.records[k][0] in AFTER_FORMULA and self.records[k][0] != STRING:
            k += 1
        if self.records[k][0] == STRING:
            del self.records[k]
        if isinstance(answer, str):
            self.records.insert(k, (STRING, _text(answer)))

    def save(self, path: str | Path) -> Path:
        out, used = [], 0
        for i, (t, b) in enumerate(self.records):
            if t in (INDEX, DBCELL, EXTSST):
                continue  # places in the old file; Excel makes them again
            if t == LABELSST:
                used += 1
            if t == FORMULA:
                b = b[:14] + struct.pack("<H", struct.unpack_from("<H", b, 14)[0] | 2) + b[16:]  # work out on opening
            out.append((t, b))
        if self._added:
            k = next(i for i, (t, _) in enumerate(out) if t == SST)
            last = k
            while out[last + 1][0] == CONTINUE:
                last += 1
            tail, rest = out[last][1], []
            for s in map(_text, self._added):
                if len(s) > MOST:
                    raise FormError("a text is too long for the form")
                if len(tail) + len(s) > MOST:
                    rest.append(tail)
                    tail = b""
                tail += s
            rest.append(tail)
            out[last : last + 1] = [(out[last][0] if n == 0 else CONTINUE, x) for n, x in enumerate(rest)]
            out[k] = (SST, struct.pack("<II", used, len(self._texts) + len(self._added)) + out[k][1][8:])
        starts, place = [], 0
        for t, b in out:
            if t == BOF:
                starts.append(place)
            place += 4 + len(b)
        sheet = iter(starts[1:])
        stream = b"".join(struct.pack("<HH", t, len(b)) + b for t, b in ((t, struct.pack("<I", next(sheet)) + b[4:]) if t == BOUNDSHEET else (t, b) for t, b in out))
        path = Path(path)
        path.write_bytes(self._container.with_workbook(stream))  # type: ignore[union-attr]
        return path


def _blanks(row: int, first: int, formats: Sequence[int]) -> list[tuple[int, bytes]]:
    if not formats:
        return []
    if len(formats) == 1:
        return [(BLANK, struct.pack("<HHH", row, first, formats[0]))]
    return [(MULBLANK, struct.pack(f"<HH{len(formats)}HH", row, first, *formats, first + len(formats) - 1))]


def changes(blank: OldForm, filled: OldForm) -> tuple[Difference, ...]:
    """Everything in the filled form a person could not have typed or ticked. Empty means only empty cells and boxes were filled."""
    out = []
    if blank.sheets != filled.sheets:
        return (Difference("", "", "sheets were added or removed"),)
    skip = {INDEX, DBCELL, EXTSST, SST, CONTINUE, BOUNDSHEET, STRING, *CELLS, OBJ}
    first = lambda f: next(i for i, (t, _) in enumerate(f.records) if t == EOF)
    if [r for r in blank.records[: first(blank)] if r[0] not in skip] != [r for r in filled.records[: first(filled)] if r[0] not in skip]:
        out.append(Difference("", "", "the workbook's settings were changed"))
    for s in blank.sheets:
        rest = [[f.records[i] for i in f._span(s) if f.records[i][0] not in skip] for f in (blank, filled)]
        if rest[0] != rest[1]:
            out.append(Difference(s, "", "the page's layout was changed"))
        now = {(r, c): (i, style, k) for i, r, c, style, k in filled._cells(s)}
        for i, r, c, style, k in blank._cells(s):
            ref, new = at(c + 1, r + 1), now.get((r, c))
            t = blank.records[i][0]
            if new is None or new[1] != style:
                out.append(Difference(s, ref, "the cell or its format is gone"))
            elif t == FORMULA:
                a, b = blank.records[i][1], filled.records[new[0]]
                if b[0] != FORMULA or a[20:] != b[1][20:]:
                    out.append(Difference(s, ref, "formula was changed"))
            elif t not in (BLANK, MULBLANK) and blank._value(i, k) != filled._value(new[0], new[2]):
                out.append(Difference(s, ref, "the form's own text was changed"))
        objects = []
        for f in (blank, filled):
            mine = []
            for i in f._span(s):
                if f.records[i][0] == OBJ:
                    b = bytearray(f.records[i][1])
                    for p in f._states(b):
                        struct.pack_into("<H", b, p + 4, 0)
                    mine.append(bytes(b))
            objects.append(mine)
        if objects[0] != objects[1]:
            out.append(Difference(s, "", "a check box was changed"))
    return tuple(out)


__all__ = ["Box", "OldForm", "changes"]
