"""Render reports/technical_report.md -> reports/technical_report.pdf.

Only reportlab is available in this environment (no pandoc / weasyprint /
markdown), so this is a small self-contained Markdown subset renderer covering
exactly the constructs used in the technical report: ATX headings, paragraphs,
bullet / numbered lists, GitHub-style tables, fenced code blocks, blockquotes
and inline **bold** / `code`. Unicode text is supported via DejaVu fonts
(bundled with matplotlib).

Usage:  python reports/build_report_pdf.py [input.md] [output.pdf]
"""
from __future__ import annotations

import html
import os
import re
import sys

from matplotlib import get_data_path
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, HRFlowable, KeepTogether,
                                ListFlowable, ListItem, PageTemplate, Paragraph,
                                Preformatted, Spacer, Table, TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IN = os.path.join(HERE, "technical_report.md")
DEFAULT_OUT = os.path.join(HERE, "technical_report.pdf")


def register_fonts() -> tuple[str, str, str]:
    """Register DejaVu Sans (regular/bold) + Mono; fall back to Helvetica."""
    ttf_dir = os.path.join(get_data_path(), "fonts", "ttf")
    try:
        pdfmetrics.registerFont(TTFont("Body", os.path.join(ttf_dir, "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("Body-Bold", os.path.join(ttf_dir, "DejaVuSans-Bold.ttf")))
        pdfmetrics.registerFont(TTFont("Body-Oblique", os.path.join(ttf_dir, "DejaVuSans-Oblique.ttf")))
        pdfmetrics.registerFont(TTFont("Mono", os.path.join(ttf_dir, "DejaVuSansMono.ttf")))
        pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold",
                                      italic="Body-Oblique", boldItalic="Body-Bold")
        return "Body", "Body-Bold", "Mono"
    except Exception:
        return "Helvetica", "Helvetica-Bold", "Courier"


FONT, FONT_BOLD, FONT_MONO = register_fonts()

_ss = getSampleStyleSheet()
STYLES = {
    "h1": ParagraphStyle("h1", parent=_ss["Heading1"], fontName=FONT_BOLD, fontSize=17,
                         leading=21, spaceBefore=4, spaceAfter=6, textColor=colors.HexColor("#111111")),
    "h2": ParagraphStyle("h2", parent=_ss["Heading2"], fontName=FONT_BOLD, fontSize=13.5,
                         leading=17, spaceBefore=12, spaceAfter=5, textColor=colors.HexColor("#1a3d6d")),
    "h3": ParagraphStyle("h3", parent=_ss["Heading3"], fontName=FONT_BOLD, fontSize=11.5,
                         leading=15, spaceBefore=9, spaceAfter=4, textColor=colors.HexColor("#26426b")),
    "body": ParagraphStyle("body", parent=_ss["BodyText"], fontName=FONT, fontSize=9.6,
                           leading=13.6, spaceAfter=5, alignment=TA_LEFT),
    "bullet": ParagraphStyle("bullet", parent=_ss["BodyText"], fontName=FONT, fontSize=9.6,
                             leading=13.4, spaceAfter=2),
    "quote": ParagraphStyle("quote", parent=_ss["BodyText"], fontName=FONT, fontSize=9.4,
                            leading=13, leftIndent=10, textColor=colors.HexColor("#444444"),
                            borderColor=colors.HexColor("#bbbbbb"), borderWidth=0, spaceAfter=5),
    "code": ParagraphStyle("code", parent=_ss["Code"], fontName=FONT_MONO, fontSize=8.1,
                           leading=10.6, textColor=colors.HexColor("#1b1b1b")),
    "cell": ParagraphStyle("cell", parent=_ss["BodyText"], fontName=FONT, fontSize=8.4,
                           leading=10.6, spaceAfter=0),
    "cellh": ParagraphStyle("cellh", parent=_ss["BodyText"], fontName=FONT_BOLD, fontSize=8.4,
                            leading=10.6, spaceAfter=0, textColor=colors.white),
}
LIST_STYLE = ParagraphStyle("list", parent=STYLES["bullet"])


def inline(text: str) -> str:
    """Markdown inline -> reportlab MiniHTML, escaping XML first."""
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r'<font face="%s" size="8.4">\1</font>' % FONT_MONO, text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # links -> label only
    return text


def split_table_row(line: str) -> list[str]:
    cells = line.strip().strip("|").split("|")
    return [c.strip() for c in cells]


def render_table(rows: list[list[str]], avail: float) -> Table:
    ncols = max(len(r) for r in rows)
    data = []
    for ri, row in enumerate(rows):
        row = row + [""] * (ncols - len(row))
        style = STYLES["cellh"] if ri == 0 else STYLES["cell"]
        data.append([Paragraph(inline(c), style) for c in row])
    col_w = avail / ncols
    tbl = Table(data, colWidths=[col_w] * ncols, repeatRows=1, hAlign="LEFT")
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#26426b")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c2ccd8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f9")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return tbl


def parse(md: str, avail: float) -> list:
    story: list = []
    lines = md.split("\n")
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("```"):
            i += 1
            buf = []
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            story.append(Spacer(1, 2))
            story.append(Preformatted("\n".join(buf), STYLES["code"],
                                      maxLineLength=200))
            story.append(Spacer(1, 3))
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m:
            level = min(len(m.group(1)), 3)
            story.append(Paragraph(inline(m.group(2)), STYLES[f"h{level}"]))
            i += 1
            continue

        if re.match(r"^---+$", stripped) or re.match(r"^\*\*\*+$", stripped):
            story.append(HRFlowable(width="100%", thickness=0.6,
                                    color=colors.HexColor("#c2ccd8"),
                                    spaceBefore=4, spaceAfter=6))
            i += 1
            continue

        if stripped.startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            story.append(Paragraph(" ".join(buf), STYLES["quote"]))
            continue

        if stripped.startswith("|"):
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                r = lines[i].strip()
                if not re.match(r"^\|[\s:\-|]+\|$", r):
                    rows.append(split_table_row(r))
                i += 1
            if rows:
                story.append(Spacer(1, 2))
                story.append(render_table(rows, avail))
                story.append(Spacer(1, 5))
            continue

        if re.match(r"^[-*]\s+", stripped):
            items = []
            while i < n and re.match(r"^[-*]\s+", lines[i].strip()):
                items.append(ListItem(Paragraph(inline(lines[i].strip()[1:].strip()),
                                                STYLES["bullet"]),
                                      leftIndent=12))
                i += 1
            story.append(ListFlowable(items, bulletType="bullet", start="•",
                                      leftIndent=14, bulletFontName=FONT, bulletFontSize=8))
            story.append(Spacer(1, 3))
            continue

        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                items.append(ListItem(Paragraph(inline(re.sub(r"^\d+\.\s+", "", lines[i].strip())),
                                                STYLES["bullet"]), leftIndent=12))
                i += 1
            story.append(ListFlowable(items, bulletType="1", leftIndent=14,
                                      bulletFontName=FONT, bulletFontSize=8.6))
            story.append(Spacer(1, 3))
            continue

        buf = [stripped]
        i += 1
        while i < n and lines[i].strip() and not re.match(
                r"^(#{1,6}\s|[-*]\s|\d+\.\s|\||>|```|---+$)", lines[i].strip()):
            buf.append(lines[i].strip())
            i += 1
        story.append(Paragraph(inline(" ".join(buf)), STYLES["body"]))

    return story


def build(md_path: str, pdf_path: str) -> None:
    with open(md_path, "r", encoding="utf-8") as fh:
        md = fh.read()

    doc = BaseDocTemplate(pdf_path, pagesize=A4,
                          leftMargin=18 * mm, rightMargin=18 * mm,
                          topMargin=16 * mm, bottomMargin=16 * mm,
                          title="Pixels to Prognosis - Technical Report",
                          author="Pixels to Prognosis team")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont(FONT, 7.5)
        canvas.setFillColor(colors.HexColor("#888888"))
        canvas.drawString(doc.leftMargin, 9 * mm,
                          "Pixels to Prognosis - Round 2 Technical Report")
        canvas.drawRightString(A4[0] - doc.rightMargin, 9 * mm, "Page %d" % d.page)
        canvas.restoreState()

    doc.addPageTemplates([PageTemplate(id="body", frames=[frame], onPage=footer)])
    doc.build(parse(md, doc.width))
    print("Wrote %s (%d bytes)" % (pdf_path, os.path.getsize(pdf_path)))


if __name__ == "__main__":
    inp = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IN
    out = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT
    build(inp, out)
