"""Item 20: a Plan B resume keeps the look of the resume the person uploaded (FitStyle.layout 5, "own design"). The
design (fonts, sizes, margins, line spacing, heading style, bullet symbol, colors, the section heading words and their
order) is read from the uploaded file and saved on the profile (Profile.design). The PDF draws each font in a bundled
look-alike with the same letter widths (Calibri in Carlito, Arial in Arimo); the Word file names the real font. When
the reworded resume does not fit, the size goes down by at most 1 pt and the spacing is tightened before any bullet is
cut. Plan A, and Plan B for a profile saved without a design, print exactly as before (layout 4). Taylor Quinn and
every company, school and link here are invented.

New names are read from their modules inside the tests, so on the code before this change each test fails for its own
reason."""
import asyncio
import copy
import hashlib
import importlib
import io
from pathlib import Path

import pdfplumber
import pytest
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from fpdf import FPDF

from app.llm.fake_client import FakeClient
from app.pipeline import page_fit, rules
from app.pipeline.tailor import run_tailor
from app.prompts import line_targets, tailor_system
from app.render.docx import resume_docx
from app.render.pdf import render_resume_pdf, resume_sheet
from app.schemas import (
    Company,
    Contact,
    Education,
    FitStyle,
    Profile,
    Resume,
    ResumeExperience,
    SkillGroup,
    TailorResult,
)

from .test_two_pages import drawing

FONTS = Path(__file__).parents[1] / "app" / "render" / "fonts"
JD = ("Senior Data Engineer at Fabrikam. You will build ETL pipelines with Python, SQL, Airflow and Spark on AWS and "
      "Snowflake, mentor engineers, and work with stakeholders. We use Agile, CI/CD and Docker.")
BLUE = "2E74B5"
SUMMARY = ("Data engineer with eight years of experience building batch and streaming pipelines in Python and SQL "
           "for retail and finance teams.")
BULLETS = [
    "Built streaming pipelines in Python and Kafka for the finance team.",
    "Moved 120 reports to Snowflake and retired the old warehouse.",
]


def design_module():
    return importlib.import_module("app.parsing.design")


def fonts_module():
    return importlib.import_module("app.render.design_fonts")


# ---------------------------------------------------------------- the two sample files
def _bottom_border(paragraph, color: str) -> None:
    border, bottom = OxmlElement("w:pBdr"), OxmlElement("w:bottom")
    for key, value in (("w:val", "single"), ("w:sz", "8"), ("w:space", "1"), ("w:color", color)):
        bottom.set(qn(key), value)
    border.append(bottom)
    paragraph._p.get_or_add_pPr().append(border)


def _square_bullets(document) -> None:
    """The List Bullet style's first level prints a small square ('\u25aa') instead of the template's dot."""
    numbering = document.part.numbering_part.element
    num_id = document.styles["List Bullet"].element.pPr.numPr.numId.val
    num = next(n for n in numbering.findall(qn("w:num")) if n.get(qn("w:numId")) == str(num_id))
    abstract_id = num.find(qn("w:abstractNumId")).get(qn("w:val"))
    abstract = next(a for a in numbering.findall(qn("w:abstractNum")) if a.get(qn("w:abstractNumId")) == abstract_id)
    level = next(lvl for lvl in abstract.findall(qn("w:lvl")) if lvl.get(qn("w:ilvl")) == "0")
    level.find(qn("w:lvlText")).set(qn("w:val"), "\u25aa")
    fonts = level.find(f"{qn('w:rPr')}/{qn('w:rFonts')}")
    if fonts is not None:
        fonts.getparent().remove(fonts)


def sample_docx() -> bytes:
    """Taylor Quinn's resume in Word: Calibri 11 pt, 0.8 in margins, single lines, the name centred in 22 pt bold
    blue, blue bold headings in capitals with a blue line under them, square bullets, the dates on a right tab, and the
    sections in the order Summary, Experience, Skills, Education."""
    document = Document()
    for section in document.sections:
        section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = Inches(0.8)
    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    for key in ("w:ascii", "w:hAnsi", "w:cs"):
        normal.element.rPr.rFonts.set(qn(key), "Calibri")
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.0
    normal.paragraph_format.space_after = Pt(0)
    _square_bullets(document)

    def para(text: str = "", style: str | None = None):
        paragraph = document.add_paragraph(style=style)
        if text:
            paragraph.add_run(text)
        return paragraph

    name = para()
    name.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = name.add_run("Taylor Quinn")
    run.bold, run.font.size, run.font.color.rgb = True, Pt(22), RGBColor.from_string(BLUE)
    para("Austin, TX | taylor@example.com | (555) 010-2030").alignment = WD_ALIGN_PARAGRAPH.CENTER

    def heading(text: str) -> None:
        paragraph = para()
        paragraph.paragraph_format.space_before, paragraph.paragraph_format.space_after = Pt(10), Pt(4)
        run = paragraph.add_run(text)
        run.bold, run.font.size, run.font.color.rgb = True, Pt(12), RGBColor.from_string(BLUE)
        _bottom_border(paragraph, BLUE)

    def dated(left: str, dates: str) -> None:
        paragraph = para()
        paragraph.paragraph_format.tab_stops.add_tab_stop(Inches(6.9), WD_TAB_ALIGNMENT.RIGHT)
        paragraph.add_run(left).bold = True
        paragraph.add_run("\t" + dates)

    heading("SUMMARY")
    para(SUMMARY)
    heading("EXPERIENCE")
    dated("Northwind Labs", "Jan 2022 \u2013 Dec 2025")
    para("Senior Data Engineer, Austin, TX")
    for bullet in BULLETS:
        para(bullet, "List Bullet")
    dated("Bluefin Commerce", "Jun 2019 \u2013 Dec 2021")
    para("Data Engineer, Dallas, TX")
    para("Wrote the order services in Java for 300 stores.", "List Bullet")
    heading("SKILLS")
    para("Languages: Python, SQL, Go")
    heading("EDUCATION")
    dated("Tailspin University, B.S. in Computer Science", "2016")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def sample_pdf() -> bytes:
    """Taylor Quinn's resume as a PDF in Arimo: 10.5 pt dark gray body text with lines 1.3 times the size, 0.6 in
    margins, the name centred in 20 pt bold, black bold 12 pt headings in capitals with a black line under them, round
    bullets with the text 14 pt in, the dates on the right, and the sections Summary, Experience, Education, Skills."""
    margin, size, line = 0.6 * 72, 10.5, 1.3 * 10.5
    pdf = FPDF(unit="pt", format="Letter")
    pdf.set_auto_page_break(False)
    pdf.set_margins(margin, margin, margin)
    pdf.c_margin = 0
    for style, file in (("", "Arimo-Regular.ttf"), ("B", "Arimo-Bold.ttf")):
        pdf.add_font("Arimo", style, str(FONTS / file))
    pdf.add_page()
    width = pdf.w - 2 * margin
    y = margin

    def text(words: str, x: float = margin, bold: bool = False, points: float = size, color=(0x33, 0x33, 0x33),
             align: str = "L", cell: float = 0.0) -> None:
        pdf.set_font("Arimo", "B" if bold else "", points)
        pdf.set_text_color(*color)
        pdf.set_xy(x, y)
        pdf.cell(w=cell or pdf.get_string_width(words), h=points * 1.3, text=words, align=align)

    text("Taylor Quinn", bold=True, points=20, color=(0, 0, 0), align="C", cell=width)
    y += 20 * 1.3 + 4
    text("Austin, TX | taylor@example.com | (555) 010-2030", align="C", cell=width)
    y += line

    def heading(words: str) -> None:
        nonlocal y
        y += 10
        text(words, bold=True, points=12, color=(0, 0, 0))
        y += 12 * 1.3 + 1.5
        pdf.set_draw_color(0, 0, 0)
        pdf.set_line_width(0.75)
        pdf.line(margin, y, margin + width, y)
        y += 4

    def row(left: str, dates: str) -> None:
        nonlocal y
        text(left, bold=True)
        pdf.set_font("Arimo", "", size)
        text(dates, x=margin + width - pdf.get_string_width(dates))
        y += line

    def body(words: str, x: float = margin) -> None:
        nonlocal y
        text(words, x=x)
        y += line

    heading("SUMMARY")
    body(SUMMARY[:96])
    body(SUMMARY[96:].strip())
    heading("EXPERIENCE")
    row("Northwind Labs", "Jan 2022 \u2013 Dec 2025")
    body("Senior Data Engineer, Austin, TX")
    for bullet in BULLETS * 2:
        text("\u2022")
        body(bullet, margin + 14)
    row("Bluefin Commerce", "Jun 2019 \u2013 Dec 2021")
    body("Data Engineer, Dallas, TX")
    text("\u2022")
    body("Wrote the order services in Java for 300 stores.", margin + 14)
    heading("EDUCATION")
    row("Tailspin University, B.S. in Computer Science", "2016")
    heading("SKILLS")
    body("Languages: Python, SQL, Go")
    return bytes(pdf.output())


@pytest.fixture(name="word_design", scope="module")
def _word_design():
    return design_module().read_design(sample_docx(), "resume.docx")


@pytest.fixture(name="pdf_design", scope="module")
def _pdf_design():
    return design_module().read_design(sample_pdf(), "resume.pdf")


# ---------------------------------------------------------------- the fonts
@pytest.mark.parametrize(("name", "family"), [
    ("Calibri", "Carlito"), ("ABCDEF+Calibri-Bold", "Carlito"), ("Calibri,Bold", "Carlito"),
    ("Cambria", "Caladea"), ("ArialMT", "Arimo"), ("Arial-BoldMT", "Arimo"), ("Helvetica", "Arimo"),
    ("Aptos", "Arimo"), ("TimesNewRomanPSMT", "Tinos"), ("Times New Roman", "Tinos"), ("Georgia-Italic", "Gelasio"),
    ("Garamond", "EB Garamond"), ("EBGaramond-Bold", "EB Garamond"), ("Inter", "Inter"), ("Lato-Regular", "Lato"),
    ("Roboto", "Roboto"), ("Open Sans", "Open Sans"), ("OpenSans-Bold", "Open Sans"),
    ("Book Antiqua", "Tinos"), ("Palatino Linotype", "Tinos"), ("Verdana", "Arimo"), ("", "Arimo"),
])
def test_each_font_has_a_bundled_look_alike(name, family):
    assert fonts_module().look_alike(name) == family


def test_the_look_alikes_are_bundled_in_four_styles_with_their_licenses():
    module = fonts_module()
    readme = (FONTS / "README.txt").read_text(encoding="utf-8")
    for family in ("Carlito", "Caladea", "Arimo", "Tinos", "Gelasio", "Lato", "Roboto", "Open Sans"):
        stem = family.replace(" ", "")
        for style in ("Regular", "Bold", "Italic", "BoldItalic"):
            path = FONTS / f"{stem}-{style}.ttf"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert f"{digest}  {path.name}" in readme
        license_text = (FONTS / f"OFL-{stem}.txt").read_text(encoding="utf-8")
        assert "SIL Open Font License" in license_text and not any(
            line != line.rstrip() for line in license_text.splitlines())
        assert family in module.BUNDLED
    assert (FONTS / "make_design_fonts_ttf.py").exists()


# ---------------------------------------------------------------- reading the design
def test_a_word_file_is_read_into_its_design(word_design):
    design = word_design
    assert design is not None and design.source == "docx"
    assert (design.font, design.family, design.size) == ("Calibri", "Carlito", 11.0)
    assert (design.heading_size, design.heading_bold, design.heading_caps) == (12.0, True, True)
    assert design.heading_rule and design.rule_color == "#" + BLUE and design.heading_color == "#" + BLUE
    assert (design.name_size, design.name_bold, design.name_centered) == (22.0, True, True)
    assert design.name_color == "#" + BLUE and design.body_color == "#000000"
    assert design.margin_in == pytest.approx(0.8) and design.top_in == pytest.approx(0.8)
    assert 1.15 <= design.line_spacing <= 1.3  # Word's single line in Calibri: 1.22 times the size
    assert design.bullet == "\u25aa" and design.dates_right
    assert design.heading_before == pytest.approx(10) and design.heading_after == pytest.approx(4)
    assert [(s.kind, s.text) for s in design.sections] == [
        ("summary", "SUMMARY"), ("experience", "EXPERIENCE"), ("skills", "SKILLS"), ("education", "EDUCATION")]


def test_a_pdf_is_read_into_its_design(pdf_design):
    design = pdf_design
    assert design is not None and design.source == "pdf"
    assert (design.font, design.family, design.size) == ("Arimo", "Arimo", 10.5)
    assert (design.heading_size, design.heading_bold, design.heading_caps) == (12.0, True, True)
    assert design.heading_rule and design.rule_color == "#000000" and design.rule_width == pytest.approx(0.75)
    assert (design.name_size, design.name_bold, design.name_centered) == (20.0, True, True)
    assert design.body_color == "#333333" and design.heading_color == "#000000"
    assert design.margin_in == pytest.approx(0.6, abs=0.03)
    assert design.line_spacing == pytest.approx(1.3, abs=0.05)
    assert design.bullet == "\u2022" and design.bullet_indent == pytest.approx(14, abs=1) and design.dates_right
    assert [s.kind for s in design.sections] == ["summary", "experience", "education", "skills"]


def test_plain_text_and_unreadable_files_have_no_design():
    read = design_module().read_design
    assert read(b"Taylor Quinn\nEXPERIENCE\nNorthwind Labs", "resume.txt") is None
    assert read(b"PK\x03\x04 not a real file", "resume.docx") is None
    assert read(b"%PDF-1.4 broken", "resume.pdf") is None


def test_odd_values_are_kept_in_bounds():
    from app.schemas import SourceDesign

    design = SourceDesign(font="Calibri", family="Carlito", size=30, margin_in=3, top_in=0.1, line_spacing=3,
                          body_color="red", heading_color="#12345", bullet="ab", name_size=200, heading_size=1)
    assert (design.size, design.margin_in, design.top_in, design.line_spacing) == (12.5, 1.2, 0.4, 1.6)
    assert design.body_color == design.heading_color == "#000000" and design.bullet == "\u2022"
    assert design.name_size <= 36 and design.heading_size >= design.size * 0.8
    small = SourceDesign(font="Calibri", family="Carlito", size=6, margin_in=0.1, line_spacing=0.5)
    assert (small.size, small.margin_in, small.line_spacing) == (9.0, 0.4, 1.0)


# ---------------------------------------------------------------- the upload
def _upload(client, data: bytes, filename: str):
    return client.post("/api/resumes", files={"file": (filename, data)})


def test_the_upload_saves_the_design_and_the_profile_page_names_it(client):
    response = _upload(client, sample_docx(), "resume.docx")
    assert response.status_code == 200, response.text
    entry = response.json()["resume"]
    assert entry["profile"]["design"]["family"] == "Carlito"
    assert entry["design_note"] == ("Your design: Calibri 11 pt, headings in capitals with a line. The PDF uses "
                                    "Carlito, a look-alike; the Word file uses Calibri.")
    page = client.get("/profile").text
    assert "design_note" in page


def test_a_text_upload_saves_no_design(client):
    text = ("Taylor Quinn\nAustin, TX | taylor@example.com | (555) 010-2030\n\nEXPERIENCE\n"
            "Senior Data Engineer | Northwind Labs | Remote   Jan 2022 - Dec 2025\n- Built pipelines in Python.\n")
    response = _upload(client, text.encode(), "resume.txt")
    assert response.status_code == 200, response.text
    assert response.json()["resume"]["profile"]["design"] is None
    assert response.json()["resume"]["design_note"] == ""


def test_a_design_that_cannot_be_read_never_fails_the_upload(client, monkeypatch):
    module = design_module()

    def broken(*_args, **_kwargs):
        raise RuntimeError("cannot read")

    monkeypatch.setattr(module, "_read_docx", broken)
    response = _upload(client, sample_docx(), "resume.docx")
    assert response.status_code == 200, response.text
    assert response.json()["resume"]["profile"]["design"] is None


# ---------------------------------------------------------------- a Plan B run in the person's own design
JOBS = [
    ("Northwind Labs", "Senior Data Engineer", "Jan 2022", "Dec 2025", BULLETS + [
        "Rebuilt the nightly billing jobs so finance closed the books two days sooner."]),
    ("Bluefin Commerce", "Data Engineer", "Jun 2019", "Dec 2021", [
        "Wrote the order services in Java for 300 stores.", "Cut checkout errors by 40% with contract tests."]),
    ("Contoso", "Data Analyst", "Jul 2016", "May 2019", [
        "Cleaned the sales data in Excel every week.", "Built weekly sales dashboards for the regional managers."]),
]


def person(design=None) -> Profile:
    """Taylor Quinn with three finished jobs (no date depends on today), saved with `design` (a SourceDesign, or its
    dict: a profile read by the code before this change ignores it)."""
    data = Profile(
        name="Taylor Quinn",
        contact=Contact(email="taylor@example.com", phone="(555) 010-2030", location="Austin, TX"),
        companies=[Company(name=name, job_title=title, start=start, end=end, bullets=bullets)
                   for name, title, start, end, bullets in JOBS],
        education=[Education(school="Tailspin University", degree="B.S.", field="Computer Science", end="2016")],
    ).model_dump()
    if design is not None:
        data["design"] = design if isinstance(design, dict) else design.model_dump()
    return Profile.model_validate(data)


def tailor(router, db, profile, plan="B"):
    return asyncio.run(run_tailor(router, db, profile=profile, profile_id=None, jd=JD, model_id="demo-concise",
                                  plan=plan, time_limit=0))


def fonts_of(pdf: bytes) -> set[str]:
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        return {char["fontname"].split("+")[-1] for page in document.pages for char in page.chars}


def test_a_plan_b_run_uses_the_persons_own_design(router, db, word_design):
    result = tailor(router, db, person(word_design))
    assert result.status == "ok", result.error
    assert result.style.layout == 5 and result.style.design == word_design
    assert result.style.font_pt == 11.0 and result.style.margin_in == pytest.approx(0.8)
    pdf, _pages = render_resume_pdf(result.resume, result.style)
    used = fonts_of(pdf)
    assert used and all(name.startswith("Carlito") for name in used), used
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        lines = [line["text"] for line in document.pages[0].extract_text_lines()]
        chars = document.pages[0].chars
    order = [text for text in lines if text in ("SUMMARY", "EXPERIENCE", "SKILLS", "EDUCATION")]
    assert order == ["SUMMARY", "EXPERIENCE", "SKILLS", "EDUCATION"]  # the source's own order and words
    heading = [c for c in chars if c["text"] == "S" and round(c["size"], 1) == 12.0]
    assert heading and all(tuple(round(v, 2) for v in c["non_stroking_color"]) == (0.18, 0.45, 0.71)
                           for c in heading)
    assert any(c["text"] == "\u25aa" for c in chars)  # the source's own bullet
    word = Document(io.BytesIO(resume_docx(result.resume, result.style)))
    assert word.styles["Normal"].font.name == "Calibri"
    assert word.styles["Normal"].font.size == Pt(11)
    assert word.sections[0].left_margin == Inches(0.8)


def test_a_run_keeps_its_own_copy_of_the_design(router, db, word_design, pdf_design):
    result = tailor(router, db, person(word_design))
    saved = TailorResult.model_validate_json(result.model_dump_json())
    assert saved.style.design == word_design  # a new upload later changes nothing of this run
    before = drawing(resume_sheet(result.resume, result.style))
    assert drawing(resume_sheet(saved.resume, saved.style)) == before
    other = saved.model_copy(deep=True)
    other.resume.profile = person(pdf_design)
    assert drawing(resume_sheet(other.resume, saved.style)) == before


def _resume(profile: Profile, bullets: int) -> Resume:
    text = ("Designed and rolled out the event driven order service behind the public REST API with retries and "
            "rate limits for partners")
    return Resume(profile=profile, headline="Senior Data Engineer", summary=SUMMARY * 2,
                  skills=[SkillGroup(category="Languages", skills=["Python", "SQL", "Go"])],
                  experience=[ResumeExperience(company_index=i, job_title=profile.companies[i].job_title,
                                               bullets=[text] * bullets) for i in range(3)])


def test_a_long_resume_shrinks_by_at_most_one_point_before_any_bullet_is_cut(word_design):
    profile = person(word_design)
    style = page_fit.design_style("Letter", design=word_design)
    assert (style.layout, style.font_pt) == (5, 11.0)
    over = next(n for n in range(2, 12) if page_fit.measure(_resume(profile, n), "Letter", style) > 1)
    fitted = page_fit.fit_new(_resume(profile, over), "Letter", 1, style=style)
    assert fitted.pages == 1 and fitted.removed == 0
    assert 10.0 <= fitted.style.font_pt < 11.0 and fitted.style.margin_in >= 0.7 - 1e-9
    assert fitted.style.design == word_design
    compact = importlib.import_module("app.pipeline.fit").own_ladder(word_design)[-2]
    assert (compact.font_pt, compact.spacing) == (10.0, 0.75)
    too_long = next(n for n in range(over, 20) if page_fit.measure(_resume(profile, n), "Letter", compact) > 1)
    longest = page_fit.fit_new(_resume(profile, too_long), "Letter", 1, style=style)
    assert longest.removed > 0 and longest.style.font_pt == 10.0 and longest.style.spacing < 1
    assert longest.style.margin_in == pytest.approx(0.7)


def test_short_endings_are_measured_in_the_own_font(word_design):
    style = page_fit.design_style("Letter", design=word_design)
    resume = _resume(person(word_design), 2)
    endings = rules.text_endings(resume, "Letter", style)
    alone = [rules.text_ending(bullet, "Letter", True, style=style) for exp in resume.experience
             for bullet in exp.bullets]
    assert [e.lines for e in endings[1:]] == [e.lines for e in alone]
    assert [e.fill for e in endings[1:]] == pytest.approx([e.fill for e in alone])
    plan_a = rules.text_ending(resume.experience[0].bullets[0], "Letter", True)
    assert (plan_a.lines, plan_a.fill) != (alone[0].lines, alone[0].fill)
    assert rules.line_chars("Letter", style) != rules.line_chars("Letter")
    assert line_targets(style) != line_targets("Letter") and line_targets("Letter") == line_targets()


def test_the_own_design_runs_prompt_gives_its_own_line_lengths(router, db, monkeypatch, word_design):
    sent = []
    answer = FakeClient.generate_structured

    async def record(self, **kw):
        sent.append((kw["schema_name"], kw["system"], kw.get("context") or {}))
        return await answer(self, **kw)

    monkeypatch.setattr(FakeClient, "generate_structured", record)
    result = tailor(router, db, person(word_design))
    own = page_fit.design_style("Letter", design=word_design)
    drafts = [(system, context) for kind, system, context in sent if kind == "tailor_output"]
    assert drafts and drafts[0][0] == tailor_system("estimate", "us", False, plan="B", paper=own)
    assert drafts[0][0] != tailor_system("estimate", "us", False, plan="B", paper="Letter")
    assert FitStyle.model_validate(drafts[0][1]["style"]).design == word_design
    assert result.style.layout == 5


# ---------------------------------------------------------------- Plan A, and Plan B without a design, as before
# (pages, the digest of everything the PDF draws, the digest of the Word file's text), recorded on 7eeea6a for Taylor
# Quinn's three finished jobs; the code before this change ignored the profile's design
BEFORE = {
    "A": (1, "4290db73d308a6ff", "0f50f597f8080349"),
    "B": (1, "ca6f192b1066d710", "6d660907e481ff68"),
}


def word_text(data: bytes) -> str:
    return hashlib.sha256("\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs).encode()).hexdigest()[:16]


@pytest.mark.parametrize(("plan", "with_design"), [("A", False), ("A", True), ("B", False)])
def test_plan_a_and_plan_b_without_a_design_print_as_before(router, db, plan, with_design):
    design = design_module().read_design(sample_docx(), "resume.docx") if with_design else None
    result = tailor(router, db, person(design.model_dump() if design else None), plan=plan)
    assert result.status == "ok", result.error
    assert result.style.layout == 4 and result.style.design is None
    sheet = resume_sheet(result.resume, result.style)
    assert (sheet.pdf.page, drawing(sheet), word_text(resume_docx(result.resume, result.style))) == BEFORE[plan]


def test_old_saved_runs_and_profiles_load_without_a_design():
    old_profile = person().model_dump()
    old_profile.pop("design", None)
    assert Profile.model_validate(old_profile).design is None
    style = FitStyle.model_validate({"font_pt": 10.5, "margin_in": 0.7, "layout": 4})
    assert style.design is None and style.layout == 4
    with pytest.raises(ValueError):
        FitStyle(layout=6)
    copied = copy.deepcopy(style)
    assert copied == style


# ---------------------------------------------------------------- the pages and the README
def test_the_tailor_page_and_the_readme_say_what_plan_b_keeps():
    page = (Path(__file__).parents[1] / "app" / "web" / "templates" / "tailor.html").read_text(encoding="utf-8")
    assert "Your own job titles, projects and design." in page
    assert "Upload your resume again to keep its design." in page
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    assert "Plan B keeps the look of the resume you uploaded" in readme
