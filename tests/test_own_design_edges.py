"""Item 20 review fixes: odd uploads still give a readable own design (FitStyle.layout 5). White text from a colour
band, spot or pattern colours, LaTeX fonts, Word's symbol-font bullets, a stale font name next to a theme font, and
letter-spaced headings are read sensibly; Word's single line is the real font's; a character the look-alike lacks is
spelled out, not lost; and a Summary heading after the jobs is never alone at the bottom of a page. Taylor Quinn and
every company and school here are invented."""
import io
import re
import zipfile

import pdfplumber
import pytest
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from fpdf import FPDF

from app.pipeline import page_fit
from app.render.docx import resume_docx
from app.render.pdf import render_resume_pdf
from app.schemas import DesignSection, SourceDesign

from .test_own_design import (
    FONTS,
    _resume,
    design_module,
    fonts_module,
    person,
    sample_docx,
)

# the real fonts' single line in Word, as a share of the size
REAL_SINGLE = {"Arial": 1.149, "Georgia": 1.136, "Cambria": 1.172, "Calibri": 1.221, "Times New Roman": 1.15}
LINES = [
    ("SUMMARY", ["Data engineer who builds batch and streaming pipelines for Northwind Labs."]),
    ("EXPERIENCE", ["Northwind Labs, Senior Data Engineer", "- Built the order pipeline in Python and SQL.",
                    "- Cut the cost of the nightly jobs by a third.", "- Led a team of five engineers."]),
    ("EDUCATION", ["Tailspin University, B.S. in Computer Science"]),
    ("SKILLS", ["Python, SQL, Go, Airflow"]),
]


def light(color: str) -> bool:
    red, green, blue = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return 0.299 * red + 0.587 * green + 0.114 * blue > 160


# ---------------------------------------------------------------- small files
def raw_pdf(content: str, resources: str = "") -> bytes:
    """A one-page PDF with Helvetica (F1) and Helvetica-Bold (F2), its page drawn by `content` (a content stream),
    with `resources` added to the page's resources (colour spaces, patterns)."""
    fonts = ("Helvetica", "Helvetica-Bold")
    widths = " ".join(["500"] * 95)
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        ("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << "
         f"/F1 5 0 R /F2 6 0 R >> {resources} >> >>"),
        f"<< /Length {len(content.encode('latin-1'))} >>\nstream\n{content}\nendstream",
    ] + [f"<< /Type /Font /Subtype /Type1 /BaseFont /{font} /Encoding /WinAnsiEncoding /FirstChar 32 /LastChar 126 "
         f"/Widths [{widths}] /FontDescriptor << /Type /FontDescriptor /FontName /{font} /Flags 32 "
         "/FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >> >>"
         for font in fonts]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    return out


def raw_body(heading_color: str = "0 g") -> str:
    """The sections of Taylor Quinn's resume under the name, in 10.5 pt, each heading in 12 pt bold with a line."""
    out, y = [], 640
    for heading, rows in LINES:
        y -= 22
        out.append(f"BT {heading_color} /F2 12 Tf 54 {y} Td ({heading}) Tj ET")
        out.append(f"0 g 0.75 w 54 {y - 4} m 558 {y - 4} l S")
        for row in rows:
            y -= 14
            out.append(f"BT 0 g /F1 10.5 Tf 54 {y} Td ({row}) Tj ET")
    return "\n".join(out)


def band_pdf() -> bytes:
    """The name and contact line in white on a dark blue band across the top, as many templates print them."""
    pdf = FPDF(unit="pt", format="Letter")
    pdf.set_auto_page_break(False)
    pdf.c_margin = 0
    for style, file in (("", "Arimo-Regular.ttf"), ("B", "Arimo-Bold.ttf")):
        pdf.add_font("Arimo", style, str(FONTS / file))
    pdf.add_page()
    pdf.set_fill_color(0x1A, 0x33, 0x59)
    pdf.rect(0, 0, pdf.w, 100, style="F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Arimo", "B", 24)
    pdf.set_xy(0, 30)
    pdf.cell(w=pdf.w, h=30, text="Taylor Quinn", align="C")
    pdf.set_font("Arimo", "", 10.5)
    pdf.set_xy(0, 64)
    pdf.cell(w=pdf.w, h=14, text="taylor@example.com | (555) 010-2030", align="C")
    y = 130
    for heading, rows in LINES:
        pdf.set_text_color(0, 0, 0)
        pdf.set_font("Arimo", "B", 12)
        pdf.set_xy(43, y)
        pdf.cell(w=200, h=16, text=heading)
        y += 20
        pdf.set_font("Arimo", "", 10.5)
        for row in rows:
            pdf.set_xy(43, y)
            pdf.cell(w=500, h=14, text=row)
            y += 14
        y += 8
    return bytes(pdf.output())


def word_file(white_name: bool = False, both_fonts: bool = False, mark: str | None = None,
              mark_font: str | None = None, font: str | None = None) -> bytes:
    """Taylor Quinn's resume in Word, in the template's theme fonts unless `font` names one. `white_name`: the name in
    white; `both_fonts`: each run names Arial next to the theme's body font (Word shows the theme font); `mark` and
    `mark_font`: the bullet level's lvlText and its font."""
    document = Document()
    if font:
        normal = document.styles["Normal"]
        normal.font.name, normal.font.size = font, Pt(10.5)
        for key in ("w:ascii", "w:hAnsi"):
            normal.element.rPr.rFonts.set(qn(key), font)
        normal.paragraph_format.line_spacing = 1.0
    name = document.add_paragraph().add_run("Taylor Quinn")
    name.font.size, name.bold = Pt(22), True
    if white_name:
        name.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    document.add_paragraph("taylor@example.com | (555) 010-2030")
    for heading, rows in LINES:
        run = document.add_paragraph().add_run(heading)
        run.bold, run.font.size = True, Pt(12)
        for row in rows:
            if row.startswith("- "):
                paragraph = document.add_paragraph(row[2:], style="List Bullet")
            else:
                paragraph = document.add_paragraph(row)
            for line_run in paragraph.runs:
                line_run.font.size = Pt(10.5)
    if both_fonts:
        for properties in document.element.body.iter(qn("w:rPr")):
            fonts = OxmlElement("w:rFonts")
            for key, value in (("w:ascii", "Arial"), ("w:hAnsi", "Arial"), ("w:asciiTheme", "minorHAnsi"),
                               ("w:hAnsiTheme", "minorHAnsi")):
                fonts.set(qn(key), value)
            properties.insert(0, fonts)
    if mark is not None:
        for level in document.part.numbering_part.element.iter(qn("w:lvl")):
            kind = level.find(qn("w:numFmt"))
            if kind is None or kind.get(qn("w:val")) != "bullet":
                continue
            level.find(qn("w:lvlText")).set(qn("w:val"), mark)
            properties = level.find(qn("w:rPr"))
            if properties is None:
                properties = OxmlElement("w:rPr")
                level.append(properties)
            for old in properties.findall(qn("w:rFonts")):
                properties.remove(old)
            fonts = OxmlElement("w:rFonts")
            fonts.set(qn("w:ascii"), mark_font)
            fonts.set(qn("w:hAnsi"), mark_font)
            properties.insert(0, fonts)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def read(data: bytes, filename: str) -> SourceDesign | None:
    return design_module().read_design(data, filename)


# ---------------------------------------------------------------- colours a white page can show
def test_a_white_name_on_a_colour_band_is_not_copied_onto_a_white_page():
    design = read(band_pdf(), "resume.pdf")
    assert design is not None and not light(design.name_color), design.name_color
    word = read(word_file(white_name=True), "resume.docx")
    assert not light(word.name_color), word.name_color


def test_pale_colours_fall_back_to_readable_ones():
    design = SourceDesign(body_color="#FFFFFF", name_color="#F0F0F0", heading_color="#FFFFFF",
                          date_color="#EEEEEE", rule_color="#FFFFFF")
    assert design.body_color == "#000000"
    assert (design.name_color, design.heading_color, design.date_color) == ("#000000",) * 3
    assert not light(design.rule_color)
    blue = SourceDesign(body_color="#333333", heading_color="#FFFFFF", name_color="#2E74B5")
    assert (blue.heading_color, blue.name_color) == ("#333333", "#2E74B5")  # a readable colour is kept


def test_a_spot_colour_heading_is_not_read_as_white():
    spot = ("/ColorSpace << /CS0 [/Separation /PANTONE#20286 /DeviceCMYK << /FunctionType 2 /Domain [0 1] "
            "/C0 [0 0 0 0] /C1 [1 0.66 0 0.02] /N 1 >>] >>")
    content = "BT 0 g /F2 22 Tf 54 740 Td (Taylor Quinn) Tj ET\n" + raw_body("/CS0 cs 1 scn")
    design = read(raw_pdf(content, spot), "resume.pdf")
    assert design is not None and not light(design.heading_color), design.heading_color


def test_one_pattern_coloured_name_does_not_lose_the_whole_design():
    pattern = ("/Pattern << /P0 << /PatternType 2 /Shading << /ShadingType 2 /ColorSpace /DeviceRGB "
               "/Coords [0 0 600 0] /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> "
               ">> >> >>")
    content = "BT /Pattern cs /P0 scn /F2 22 Tf 54 740 Td (Taylor Quinn) Tj ET\n" + raw_body()
    design = read(raw_pdf(content, pattern), "resume.pdf")
    assert design is not None and not light(design.name_color)
    assert [section.kind for section in design.sections] == ["summary", "experience", "education", "skills"]


# ---------------------------------------------------------------- fonts
def test_latex_fonts_are_serif_and_cmbx_is_bold():
    fonts = fonts_module()
    for name in ("ABCDEF+CMR10", "NimbusRomNo9L-Regu", "TeXGyreTermes-Regular", "LinLibertineT", "SFRM1000"):
        assert fonts.look_alike(name) == "Tinos", name
    for name in ("NimbusSanL-Regu", "TeXGyreHeros-Bold"):
        assert fonts.look_alike(name) == "Arimo", name
    assert fonts.font_style("GHIJKL+CMBX12")[0] and fonts.font_style("SFBX1200")[0]
    assert not fonts.font_style("CMR10")[0]
    assert fonts.look_alike("Cambria") == "Caladea" and fonts.look_alike("Comic Sans") == "Arimo"


def test_the_word_copy_of_a_latex_design_names_a_font_word_has(word_design):
    latex = SourceDesign(source="pdf", font="CMR10", family="", heading_font="CMBX12", name_font="CMBX12",
                         size=10.5)
    assert latex.family == "Tinos"
    data = resume_docx(_resume(person(latex), 2), page_fit.design_style("Letter", design=latex))
    styles = zipfile.ZipFile(io.BytesIO(data)).read("word/styles.xml").decode()
    body = zipfile.ZipFile(io.BytesIO(data)).read("word/document.xml").decode()
    assert "CMR10" not in styles + body and "CMBX12" not in styles + body
    assert Document(io.BytesIO(data)).styles["Normal"].font.name == "Times New Roman"
    plain = resume_docx(_resume(person(word_design), 2), page_fit.design_style("Letter", design=word_design))
    assert Document(io.BytesIO(plain)).styles["Normal"].font.name == "Calibri"


def test_the_theme_font_wins_over_a_stale_ascii_name():
    design = read(word_file(both_fonts=True), "resume.docx")
    theme = read(word_file(), "resume.docx")
    assert design.font == theme.font != "Arial"
    assert design.family == theme.family


# ---------------------------------------------------------------- bullets
def test_word_symbol_font_bullets_are_drawn_as_their_symbols():
    assert read(word_file(mark="\u00a7", mark_font="Wingdings"), "resume.docx").bullet == "\u25aa"
    assert read(word_file(mark="\u00b7", mark_font="Symbol"), "resume.docx").bullet == "\u2022"
    assert read(word_file(mark="\u2013", mark_font="Calibri"), "resume.docx").bullet == "\u2013"


def test_a_private_use_or_section_sign_bullet_is_never_kept():
    for mark in ("\uf0fe", "\ue000", "\u00a7"):
        assert SourceDesign(bullet=mark).bullet == "\u2022", repr(mark)
    assert SourceDesign(bullet="\u25aa").bullet == "\u25aa"


def test_a_pdf_bullet_in_a_symbol_font_is_read_as_its_symbol():
    def char(text, x0):
        return {"text": text, "x0": x0, "x1": x0 + 5}

    line = {"chars": [char("\uf0a7", 54), char(" ", 59)] + [char(c, 68 + 5 * i) for i, c in enumerate("Built it")]}
    assert design_module()._bullet([(None, [line], [])], 54) == ("\u25aa", 14.0)


# ---------------------------------------------------------------- letter-spaced headings
def test_letter_spaced_headings_are_found():
    kind = design_module().section_kind
    assert kind("E X P E R I E N C E") == "experience"
    assert kind("S K I L L S") == "skills" and kind("EXPERIENCE") == "experience"
    assert kind("A B C") is None


# ---------------------------------------------------------------- Word's single line
@pytest.mark.parametrize("font", list(REAL_SINGLE))
def test_a_single_spaced_word_file_keeps_its_line_pitch(font):
    design = read(word_file(font=font), "resume.docx")
    assert design.line_spacing == pytest.approx(REAL_SINGLE[font], abs=0.04)


def test_the_word_copy_of_an_arial_pdf_keeps_its_line_pitch():
    design = SourceDesign(source="pdf", font="Arial", family="Arimo", size=10.5, line_spacing=1.15)
    data = resume_docx(_resume(person(design), 2), page_fit.design_style("Letter", design=design))
    styles = zipfile.ZipFile(io.BytesIO(data)).read("word/styles.xml").decode()
    line = int(re.search(r'w:styleId="Normal".*?<w:spacing[^>]*w:line="(\d+)"', styles, re.DOTALL).group(1)) / 240
    assert line * REAL_SINGLE["Arial"] == pytest.approx(1.15, abs=0.03)


# ---------------------------------------------------------------- characters the look-alike lacks
@pytest.mark.parametrize("font", ["Cambria", "Open Sans", "Roboto"])
def test_a_rupee_sign_or_an_arrow_is_never_lost(font):
    design = SourceDesign(font=font, family="")
    resume = _resume(person(design), 1)
    resume.experience[0].bullets = ["Cut cloud spend by \u20b92.4 Cr a year and raised NPS \u2191 12 points."]
    pdf, _pages = render_resume_pdf(resume, page_fit.design_style("Letter", design=design))
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        text = " ".join(document.pages[0].extract_text().split())
    assert "\u20b92.4" in text or "Rs 2.4" in text, text
    assert "\u2191 12" in text or "up 12" in text, text


def test_plan_a_fonts_keep_the_rupee_sign():
    resume = _resume(person(), 1)
    resume.experience[0].bullets = ["Cut cloud spend by \u20b92.4 Cr a year and raised NPS \u2191 12 points."]
    pdf, _pages = render_resume_pdf(resume, page_fit.design_style("Letter"))
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        text = document.pages[0].extract_text()
    assert "\u20b92.4" in text and "\u2191" in text


# ---------------------------------------------------------------- a Summary after the jobs
def test_a_summary_heading_after_the_jobs_is_never_alone_at_a_page_bottom(word_design):
    design = word_design.model_copy(update={"sections": [
        DesignSection(kind="experience", text="EXPERIENCE"), DesignSection(kind="education", text="EDUCATION"),
        DesignSection(kind="summary", text="PROFILE")]})
    style = page_fit.design_style("Letter", design=design)
    base = _resume(person(design), 4)
    two_pages = 0
    for extra in range(60):
        resume = base.model_copy(deep=True)
        resume.experience[0].bullets += ["Built streaming pipelines in Python and Kafka."] * (extra // 3)
        resume.experience[1].bullets += ["Moved reports."] * (extra % 3)
        pdf, pages = render_resume_pdf(resume, style)
        if pages < 2:
            continue
        two_pages += 1
        with pdfplumber.open(io.BytesIO(pdf)) as document:
            assert document.pages[0].extract_text_lines()[-1]["text"] != "PROFILE", extra
    assert two_pages


@pytest.fixture(name="word_design", scope="module")
def _word_design():
    return read(sample_docx(), "resume.docx")
