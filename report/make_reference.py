from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(r"C:\Users\Dan\Downloads\hakaton")
PATH = ROOT / "report" / "reference.docx"

doc = Document(PATH)

for section in doc.sections:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.0)

    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instruction)
    run._r.append(end)


def set_font(style, size=None, bold=None, italic=None, color=None):
    style.font.name = "Times New Roman"
    if size is not None:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if color is not None:
        style.font.color.rgb = RGBColor(*color)


def set_paragraph(style, line_spacing=None, before=None, after=None, indent=None, align=None, keep_next=None):
    paragraph = style.paragraph_format
    if line_spacing is not None:
        paragraph.line_spacing = line_spacing
    if before is not None:
        paragraph.space_before = Pt(before)
    if after is not None:
        paragraph.space_after = Pt(after)
    if indent is not None:
        paragraph.first_line_indent = Cm(indent)
    if align is not None:
        paragraph.alignment = align
    if keep_next is not None:
        paragraph.keep_with_next = keep_next


styles = doc.styles

for name, size in (
    ("Normal", 12),
    ("Body Text", 12),
    ("First Paragraph", 12),
    ("Compact", 10.5),
    ("Block Text", 11),
):
    try:
        style = styles[name]
    except KeyError:
        continue
    set_font(style, size)
    if name in ("Body Text", "First Paragraph"):
        set_paragraph(style, line_spacing=1.5, after=6, indent=1.25)
    elif name == "Normal":
        set_paragraph(style, line_spacing=1.15, after=6)
    else:
        set_paragraph(style, line_spacing=1.0, after=4)

for name, size, color in (
    ("Heading 1", 16, (0x1F, 0x38, 0x64)),
    ("Heading 2", 14, (0x1F, 0x38, 0x64)),
    ("Heading 3", 12, (0x2E, 0x54, 0x96)),
    ("Heading 4", 12, (0x2E, 0x54, 0x96)),
):
    try:
        style = styles[name]
    except KeyError:
        continue
    set_font(style, size, bold=True, color=color)
    set_paragraph(
        style,
        line_spacing=1.15,
        before=14 if name == "Heading 1" else 10,
        after=6,
        indent=0,
        keep_next=True,
    )

for name, size, bold in (
    ("Title", 22, True),
    ("Subtitle", 14, False),
    ("Author", 12, False),
    ("Date", 12, False),
):
    try:
        style = styles[name]
    except KeyError:
        continue
    set_font(style, size, bold=bold, color=(0x1F, 0x38, 0x64) if name == "Title" else None)
    set_paragraph(style, line_spacing=1.15, after=6, indent=0, align=WD_ALIGN_PARAGRAPH.CENTER)

for name in ("Image Caption", "Table Caption"):
    try:
        style = styles[name]
    except KeyError:
        continue
    set_font(style, 10, italic=True, color=(0x40, 0x40, 0x40))
    set_paragraph(style, line_spacing=1.0, after=8, indent=0, align=WD_ALIGN_PARAGRAPH.CENTER)

for name in ("Footnote Text", "Caption"):
    try:
        style = styles[name]
    except KeyError:
        continue
    set_font(style, 9 if name == "Footnote Text" else 10)
    set_paragraph(style, line_spacing=1.0, after=2, indent=0)

doc.save(PATH)
print("reference saved:", PATH)
