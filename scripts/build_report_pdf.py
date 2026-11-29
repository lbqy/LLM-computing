"""Build the standalone Chinese attention report from REPORT.md.

The supported Markdown subset is intentionally small: headings, paragraphs,
bold/inline code, tables, fenced code, display math, local images, lists, and
explicit ``<!-- pagebreak -->`` markers. Fonts are embedded in the PDF.

Usage:
    python scripts/build_report_pdf.py
    python scripts/build_report_pdf.py --source REPORT.md --output output/pdf/Attention_Report.pdf

Dependencies: reportlab, matplotlib, pillow. A project-local .localtools/pdfdeps
installation is used when present. The default CJK fonts are Windows SimSun and
SimHei; --font-dir can select another directory containing the same font files.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import math
import os
from pathlib import Path
import re
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[1]
LOCAL_DEPS = ROOT / ".localtools" / "pdfdeps"
if LOCAL_DEPS.exists():
    sys.path.insert(0, str(LOCAL_DEPS))

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Flowable, Frame, Image, KeepTogether, PageBreak,
    PageTemplate, Paragraph, Spacer, Table, TableStyle,
)
from PIL import Image as PILImage


INK = colors.HexColor("#18243b")
ACCENT = colors.HexColor("#234c71")
MUTED = colors.HexColor("#586575")
LIGHT = colors.HexColor("#f2f5f8")
RULE = colors.HexColor("#ccd6e0")
PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN_X = 18 * mm
MARGIN_TOP = 20 * mm
MARGIN_BOTTOM = 18 * mm
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN_X


def register_fonts(directory: Path) -> None:
    files = {"Body": "simsun.ttc", "Heading": "simhei.ttf", "Code": "consola.ttf"}
    missing = [str(directory / name) for name in files.values() if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing PDF font files: " + ", ".join(missing))
    for name, filename in files.items():
        pdfmetrics.registerFont(TTFont(name, str(directory / filename), subfontIndex=0))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Heading", italic="Body", boldItalic="Heading")
    pdfmetrics.registerFontFamily("Heading", normal="Heading", bold="Heading", italic="Heading", boldItalic="Heading")
    pdfmetrics.registerFontFamily("Code", normal="Code", bold="Code", italic="Code", boldItalic="Code")


def make_styles() -> dict[str, ParagraphStyle]:
    base = dict(fontName="Body", fontSize=10.5, leading=16, textColor=INK,
                wordWrap="CJK", allowWidows=0, allowOrphans=0)
    return {
        "body": ParagraphStyle("body", **base, spaceAfter=7),
        "h1": ParagraphStyle("h1", fontName="Heading", fontSize=21, leading=28,
                             textColor=INK, spaceAfter=12, keepWithNext=True),
        "h2": ParagraphStyle("h2", fontName="Heading", fontSize=14.5, leading=20,
                             textColor=ACCENT, spaceBefore=9, spaceAfter=8, keepWithNext=True),
        "h3": ParagraphStyle("h3", fontName="Heading", fontSize=11.7, leading=17,
                             textColor=ACCENT, spaceBefore=7, spaceAfter=5, keepWithNext=True),
        "caption": ParagraphStyle("caption", fontName="Body", fontSize=9, leading=13,
                                  textColor=MUTED, alignment=TA_CENTER, wordWrap="CJK", spaceAfter=7),
        "table": ParagraphStyle("table", fontName="Body", fontSize=9.3, leading=13,
                                textColor=INK, wordWrap="CJK", spaceAfter=0),
        "table_head": ParagraphStyle("table_head", fontName="Heading", fontSize=9.3,
                                     leading=13, textColor=INK, wordWrap="CJK", spaceAfter=0),
        "bullet": ParagraphStyle("bullet", **base, leftIndent=12, firstLineIndent=-10,
                                 spaceAfter=4),
        "reference": ParagraphStyle("reference", fontName="Body", fontSize=8.7,
                                    leading=11.5, textColor=INK, wordWrap="CJK",
                                    spaceAfter=3, allowWidows=0, allowOrphans=0),
    }


def inline(text: str) -> str:
    """Escape content first, then enable the deliberate inline formatting."""
    # Labels remain self-contained, with no external PDF hyperlink annotations.
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    tokens = re.split(r"(`[^`]+`)", text)
    out = []
    for token in tokens:
        if token.startswith("`") and token.endswith("`"):
            code = html.escape(token[1:-1])
            # Body font handles occasional Chinese text inside inline code.
            face = "Body" if re.search(r"[\u3400-\u9fff]", token) else "Code"
            out.append(f'<font name="{face}" size="9.2">{code}</font>')
        else:
            token = html.escape(token)
            token = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", token)
            out.append(token)
    return "".join(out)


class CodeBlock(Flowable):
    """A readable code box that can split at line boundaries if necessary."""

    def __init__(self, lines: list[str], continued: bool = False):
        super().__init__()
        self.source_lines = lines or [""]
        self.continued = continued
        self.padding = 10
        self.font_size = 8.6
        self.leading = 11.5
        self.spaceBefore = 3
        self.spaceAfter = 9
        self.lines = self.source_lines

    def wrap(self, availWidth: float, availHeight: float):
        self.width = availWidth
        max_width = max(pdfmetrics.stringWidth(line.expandtabs(4), "Code", self.font_size)
                        for line in self.source_lines)
        usable = max(50, availWidth - 2 * self.padding)
        self.font_size = max(7.7, min(8.6, 8.6 * usable / max(usable, max_width)))
        self.leading = self.font_size * 1.34
        char_width = pdfmetrics.stringWidth("M", "Code", self.font_size)
        max_chars = max(20, int(usable / char_width))
        self.lines = []
        for line in self.source_lines:
            line = line.expandtabs(4)
            if len(line) <= max_chars:
                self.lines.append(line)
            else:
                indentation = min(len(line) - len(line.lstrip()) + 4, 16)
                self.lines.extend(textwrap.wrap(line, width=max_chars,
                                               subsequent_indent=" " * indentation,
                                               replace_whitespace=False, drop_whitespace=False,
                                               break_long_words=True, break_on_hyphens=False))
        self.height = len(self.lines) * self.leading + 2 * self.padding
        return self.width, self.height

    def split(self, availWidth: float, availHeight: float):
        self.wrap(availWidth, availHeight)
        count = int((availHeight - 2 * self.padding) / self.leading)
        if count < 3 or count >= len(self.lines):
            return []
        return [CodeBlock(self.lines[:count], self.continued), CodeBlock(self.lines[count:], True)]

    def draw(self):
        canvas = self.canv
        canvas.setFillColor(LIGHT)
        canvas.setStrokeColor(RULE)
        canvas.roundRect(0, 0, self.width, self.height, 4, fill=1, stroke=0)
        canvas.setFillColor(INK)
        canvas.setFont("Code", self.font_size)
        y = self.height - self.padding - self.font_size
        for line in self.lines:
            # Inline Chinese comments use CJK text instead of missing glyphs.
            x = self.padding
            for token in re.split(r"([\u3400-\u9fff]+)", line):
                font = "Body" if re.search(r"[\u3400-\u9fff]", token) else "Code"
                canvas.setFont(font, self.font_size)
                canvas.drawString(x, y, token)
                x += pdfmetrics.stringWidth(token, font, self.font_size)
            y -= self.leading


def table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def make_table(lines: list[str], styles: dict[str, ParagraphStyle]) -> Table:
    raw = [table_cells(line) for line in lines]
    if len(raw) >= 2 and all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in raw[1]):
        raw.pop(1)
    count = max(map(len, raw))
    raw = [row + [""] * (count - len(row)) for row in raw]
    desired = []
    for col in range(count):
        lengths = [pdfmetrics.stringWidth(re.sub(r"[`*]", "", row[col]), "Body", 9.3)
                   for row in raw]
        desired.append(max(42, min(165, max(lengths) + 12)))
    if sum(desired) <= CONTENT_WIDTH:
        widths = [w + (CONTENT_WIDTH - sum(desired)) / count for w in desired]
    else:
        minimum = 34 if count >= 7 else 43
        remaining = CONTENT_WIDTH - minimum * count
        weights = [max(1, w - minimum) for w in desired]
        widths = [minimum + remaining * weight / sum(weights) for weight in weights]
    rows = [[Paragraph(inline(cell), styles["table_head" if i == 0 else "table"])
             for cell in row] for i, row in enumerate(raw)]
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT", spaceBefore=3, spaceAfter=10)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eff5")),
        ("LINEBELOW", (0, 0), (-1, 0), .6, ACCENT),
        ("LINEBELOW", (0, -1), (-1, -1), .5, RULE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return table


def equation(latex: str, cache: Path) -> Image:
    config_directory = ROOT / "tmp" / "pdfs" / "mplconfig"
    config_directory.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(config_directory)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import mathtext
    from matplotlib.font_manager import FontProperties
    cache.mkdir(parents=True, exist_ok=True)
    latex = latex.strip().replace(r"\displaystyle", "")
    name = hashlib.sha256(latex.encode()).hexdigest()[:20] + ".png"
    path = cache / name
    if not path.exists():
        mathtext.math_to_image(f"${latex}$", str(path), prop=FontProperties(size=12.5),
                              dpi=240, format="png", color="#18243b")
    with PILImage.open(path) as bitmap:
        width, height = bitmap.size
    width, height = width * 72 / 240, height * 72 / 240
    factor = min(1.0, CONTENT_WIDTH / width)
    flow = Image(str(path), width=width * factor, height=height * factor)
    flow.hAlign = "CENTER"
    flow.spaceBefore = 4
    flow.spaceAfter = 9
    return flow


def parse_markdown(source: Path, styles: dict[str, ParagraphStyle]):
    lines = source.read_text(encoding="utf-8-sig").splitlines()
    story = []
    index = 0
    in_references = False
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line == "<!-- pagebreak -->":
            if story and not isinstance(story[-1], PageBreak):
                story.append(PageBreak())
            index += 1
            continue
        if line.startswith("<!--"):
            index += 1
            continue
        if line.startswith("```"):
            block = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                block.append(lines[index])
                index += 1
            if index == len(lines):
                raise ValueError("Unclosed code fence in Markdown")
            story.append(CodeBlock(block))
            index += 1
            continue
        if line.startswith("$$"):
            expression = line[2:]
            if expression.endswith("$$"):
                expression = expression[:-2]
            else:
                chunks = [expression]
                index += 1
                while index < len(lines) and not lines[index].strip().endswith("$$"):
                    chunks.append(lines[index].strip())
                    index += 1
                if index == len(lines):
                    raise ValueError("Unclosed display equation in Markdown")
                chunks.append(lines[index].strip()[:-2])
                expression = " ".join(chunks)
            story.append(equation(expression, ROOT / "tmp" / "pdfs" / "equations"))
            index += 1
            continue
        heading = re.match(r"^(#{1,3})\s+(.+)$", line)
        if heading:
            in_references = heading.group(2).strip() == "参考资料"
            story.append(Paragraph(inline(heading.group(2)), styles[f"h{len(heading.group(1))}"]))
            index += 1
            continue
        if line.startswith("|"):
            block = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                block.append(lines[index])
                index += 1
            story.append(make_table(block, styles))
            continue
        image_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        if image_match:
            image_path = (source.parent / image_match.group(2)).resolve()
            with PILImage.open(image_path) as bitmap:
                width, height = bitmap.size
            draw_width = min(CONTENT_WIDTH, width * .5)
            picture = Image(str(image_path), width=draw_width, height=height * draw_width / width)
            picture.hAlign = "CENTER"
            caption = Paragraph(inline(image_match.group(1)), styles["caption"])
            story.append(KeepTogether([picture, Spacer(1, 4), caption]))
            index += 1
            continue
        bullet = re.match(r"^(?:[-*]\s+|\d+\.\s+)(.+)$", line)
        if bullet:
            prefix = "• " if line[0] in "-*" else line[:line.index(".") + 1] + " "
            story.append(Paragraph(inline(prefix + bullet.group(1)), styles["bullet"]))
            index += 1
            continue
        paragraph = [line]
        index += 1
        while index < len(lines):
            current = lines[index].strip()
            if (not current or current.startswith(("#", "|", "```", "$$", "<!--", "!["))
                    or re.match(r"^(?:[-*]\s+|\d+\.\s+)", current)):
                break
            paragraph.append(current)
            index += 1
        story.append(Paragraph(inline(" ".join(paragraph)),
                               styles["reference" if in_references else "body"]))
    while story and isinstance(story[-1], PageBreak):
        story.pop()
    return story


def page_chrome(canvas, document):
    canvas.saveState()
    canvas.setTitle("Attention 算子优化实验报告")
    canvas.setSubject("Triton attention optimization: FlashAttention principles, experiments and final results")
    canvas.setFont("Heading", 8.3)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN_X, PAGE_HEIGHT - 12 * mm, "Attention 算子优化实验报告")
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(.4)
    canvas.line(MARGIN_X, PAGE_HEIGHT - 14.5 * mm, PAGE_WIDTH - MARGIN_X, PAGE_HEIGHT - 14.5 * mm)
    canvas.setFont("Body", 8.5)
    canvas.drawCentredString(PAGE_WIDTH / 2, 10 * mm, str(document.page))
    canvas.restoreState()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "REPORT.md")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "pdf" / "Attention_Report.pdf")
    parser.add_argument("--font-dir", type=Path, default=Path("C:/Windows/Fonts"))
    args = parser.parse_args()
    register_fonts(args.font_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    document = BaseDocTemplate(str(args.output), pagesize=A4,
                               leftMargin=MARGIN_X, rightMargin=MARGIN_X,
                               topMargin=MARGIN_TOP, bottomMargin=MARGIN_BOTTOM,
                               title="Attention 算子优化实验报告", pageCompression=1)
    frame = Frame(MARGIN_X, MARGIN_BOTTOM, CONTENT_WIDTH,
                  PAGE_HEIGHT - MARGIN_TOP - MARGIN_BOTTOM,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    document.addPageTemplates(PageTemplate(id="report", frames=frame, onPage=page_chrome))
    document.build(parse_markdown(args.source, make_styles()))
    print(f"Created {args.output.resolve()} ({document.page} pages)")


if __name__ == "__main__":
    main()
