"""A write-up as a Word document, and any document as a searchable PDF."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

from ..exhibits.sheet import Exhibit
from ..forms.questions import WHO
from ..forms.workbook import calculator
from .writeup import Gap, Table, Text, Writeup

GREY = "E8ECF1"


def _shade(cell: Any, color: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:color"), "auto")
    s.set(qn("w:fill"), color)
    cell._tc.get_or_add_tcPr().append(s)


def _table(doc: Any, e: Exhibit) -> None:
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(6)
    p.add_run(e.title).bold = True
    grid = e.table()
    t = doc.add_table(rows=len(grid), cols=len(grid[0]), style="Table Grid")
    small = Pt(8 if len(grid[0]) > 6 else 9)
    for r, row in enumerate(grid):
        last = r == len(grid) - 1 and e.total is not None
        for i, v in enumerate(row):
            cell = t.cell(r, i)
            para = cell.paragraphs[0]
            para.paragraph_format.space_after = Pt(1)
            run = para.add_run(v)
            run.font.size, run.bold = small, r == 0 or last
            if e.columns[i].style != "text":
                para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if r == 0:
                _shade(cell, GREY)
        pr = t.rows[r]._tr.get_or_add_trPr()
        pr.append(OxmlElement("w:cantSplit"))
        if r == 0:  # repeated at the top of every page
            h = OxmlElement("w:tblHeader")
            h.set(qn("w:val"), "true")
            pr.append(h)
    for note in e.footnotes:
        n = doc.add_paragraph()
        n.paragraph_format.space_after = Pt(0)
        run = n.add_run(note[:1].upper() + note[1:])
        run.italic, run.font.size = True, Pt(8)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def _field(paragraph: Any, code: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    for kind, text in (("begin", None), (None, code), ("end", None)):
        run = paragraph.add_run()
        if kind:
            f = OxmlElement("w:fldChar")
            f.set(qn("w:fldCharType"), kind)
        else:
            f = OxmlElement("w:instrText")
            f.set(qn("xml:space"), "preserve")
            f.text = text
        run._r.append(f)


def document(w: Writeup):
    """The write-up as a python-docx document. Gaps are highlighted and start with TO COMPLETE."""
    from docx import Document
    from docx.enum.text import WD_COLOR_INDEX
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(1)
        s.top_margin = s.bottom_margin = Inches(0.9)
        foot = s.footer.paragraphs[0]
        foot.add_run(f"{w.title}    Page ")
        _field(foot, "PAGE")
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    for n, size in ((1, 14), (2, 12), (3, 11)):
        h = doc.styles[f"Heading {n}"]
        h.font.name, h.font.size, h.font.color.rgb = "Calibri", Pt(size), RGBColor(0x1F, 0x2A, 0x44)
    top = doc.add_paragraph()
    r = top.add_run(w.title)
    r.bold, r.font.size = True, Pt(18)
    for x in w.lines:
        doc.add_paragraph(x).paragraph_format.space_after = Pt(0)
    for s in w.sections:
        doc.add_heading(s.heading, min(s.level, 3))
        for p in s.parts:
            if isinstance(p, Table):
                _table(doc, p.exhibit)
            elif isinstance(p, Gap):
                run = doc.add_paragraph().add_run(f"[TO COMPLETE by {WHO[p.who].split(',')[0]}: {p.asks}]")
                run.font.highlight_color, run.bold = WD_COLOR_INDEX.YELLOW, True
            elif isinstance(p, Text):
                doc.add_paragraph(p.shown, style="List Bullet" if p.bullet else None)
    doc.core_properties.title, doc.core_properties.author = w.title, ""
    return doc


def write(path: str | Path, w: Writeup) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    document(w).save(str(path))
    return path


def pdf(source: str | Path, folder: str | Path | None = None) -> Path:
    """A searchable PDF of a Word or Excel file, made by LibreOffice."""
    source, program = Path(source), calculator()
    if program is None:
        raise RuntimeError("LibreOffice is needed to make a PDF")
    out = Path(folder or source.parent)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        done = subprocess.run([program, f"-env:UserInstallation=file://{tmp}/profile", "--headless", "--convert-to", "pdf", "--outdir", str(out), str(source)], capture_output=True, text=True, timeout=600)
    made = out / f"{source.stem}.pdf"
    if not made.exists():
        raise RuntimeError(f"LibreOffice could not print {source.name}: {done.stderr.strip()[-300:]}")
    return made


__all__ = ["document", "pdf", "write"]
