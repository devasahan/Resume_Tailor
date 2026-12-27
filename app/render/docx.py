"""DOCX export (editable copy), in the PDF's look: Inter (Word shows Arial where Inter is not installed), the same
sizes, colours, gaps and order, from the same helpers. Plain paragraphs, tab stops and the built-in bullet style: no
tables or text boxes. Word paginates the resume itself; keep-with-next and keep-together ask it to break pages the way
the PDF does, and a two-page resume's planned break (FitStyle.break_before_job: page 2 starts at the third job) is a
page break before that job's line. SemiBold and Bold text is bold here, Medium text regular: Word knows bold or not. The
contact line's email and its words for LinkedIn, GitHub and the website ('LinkedIn', 'GitHub', 'Portfolio'), and a
certification's 'Credential' (since layout 3, on the right of its line) or 'Verify' (a run made before), are real
hyperlinks in the line's own gray, as they are links on the PDF: the email without an underline, each word underlined
in its own colour, never Word's blue Hyperlink style.

Since layout 4 (every new resume) the Word copy mirrors the owner's own design (classic_docx): EB Garamond named as the
font (a computer without it shows another serif font), black text, the same order and texts as the PDF, a bottom border
under each heading, the dates on a right tab, the 'Certifications:' line with each name a black hyperlink without an
underline, and each skills row its label, a tab and its items with a hanging indent."""
from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime
from io import BytesIO

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree

from ..schemas import Contact, CoverLetter, FitStyle, Resume
from .pdf import (
    ACCENT,
    BLACK,
    BOLD,
    BULLET_GAP,
    BULLETS_GAP,
    C_ENTRY_GAP,
    C_HEADER_GAP,
    C_HEADING_AFTER,
    C_HEADING_SIZE,
    C_JOB_GAP,
    C_NAME_LINE,
    C_NAME_SIZE,
    C_RULE_DROP,
    C_SECTION_GAP,
    CLASSIC_INDENT,
    CLASSIC_LINE,
    CLASSIC_TOP,
    CONTACT_SIZE,
    COVER_STYLES,
    DATE_GAP,
    DATE_SIZE,
    DESIGN_SIZE,
    ENTRY_GAP,
    G_ITALIC,
    G_REGULAR,
    G_SMALL_CAPS,
    HEADER_GAP,
    HEADING_GAP,
    HEADING_SIZE,
    HEADING_TRACKING,
    INK,
    JOB_GAP,
    JOB_SIZE,
    LINE,
    MARKER,
    MARKER_END,
    MUTED,
    NAME_LINE,
    NAME_SIZE,
    NAME_TRACKING,
    REGULAR,
    RULE,
    RULE_GAP,
    SECTION_GAP,
    SEMIBOLD,
    SKILLS_ROW_GAP,
    TEXT,
    TEXT_INDENT,
    TITLE_LINE,
    TOP_MARGIN,
    Run,
    certification_dates,
    certification_names,
    classic_contact_runs,
    classic_skills_column,
    classic_title_line,
    company_runs,
    contact_runs,
    credential_line,
    education_dates,
    education_heading,
    education_runs,
    fit_size,
    fmt_dates,
    page_break_job,
    person_name,
    school_runs,
    skills_column,
    skills_label,
    split_certification_line,
    split_job_line,
    text_width,
    title_line,
    title_place_runs,
)

PAPER = {"Letter": (Inches(8.5), Inches(11)), "A4": (Inches(8.27), Inches(11.69))}
FONT = "Inter"
FALLBACK_FONT = "Arial"  # named in the font table: what Word uses where Inter is not installed
WORD_LINE = (1984 + 494) / 2048  # Word's single line for Inter (its ascender and descender), as a share of the size
CLASSIC_FONT, CLASSIC_FALLBACK = "EB Garamond", "Garamond"  # the new design's font, and the one Word shows without it
CLASSIC_WORD_LINE = (1007 + 298) / 1000  # Word's single line for EB Garamond, as a share of the size
# the run properties that follow w:spacing, in the order the schema keeps them
_AFTER_SPACING = ("w:w", "w:kern", "w:position", "w:sz", "w:szCs", "w:highlight", "w:u", "w:effect", "w:bdr", "w:shd",
                  "w:fitText", "w:vertAlign", "w:rtl", "w:cs", "w:em", "w:lang", "w:eastAsianLayout", "w:specVanish",
                  "w:oMath")


def _size(points: float) -> Pt:
    """A font size as Word keeps it, in whole half points, rounded down (as python-docx stored sizes before): Word's
    text is then never wider than the text measured at `points`, so a contact line or a job line broken to fit on the
    PDF stays on its lines in Word too."""
    return Pt(math.floor(points * 2 + 1e-9) / 2)


def _rgb(color: str) -> RGBColor:
    return RGBColor.from_string(color.lstrip("#").upper())


def _add_run(paragraph, run: Run, size: float):
    """`run` in its weight, colour and letter spacing, at `size` points."""
    added = paragraph.add_run(run.text)
    added.bold = run.bold or None  # SemiBold and Bold read as bold; Medium and Regular as regular
    if run.weight == G_ITALIC:  # the company line of the new design
        added.italic = True
    if run.weight == G_SMALL_CAPS:  # the name of the new design: Word draws the small letters as small capitals
        added.font.small_caps = True
    added.font.size = _size(size)
    added.font.color.rgb = _rgb(run.color)
    if run.tracking:  # w:spacing, in twentieths of a point
        spacing = OxmlElement("w:spacing")
        spacing.set(qn("w:val"), str(round(run.tracking * size * 20)))
        added._r.get_or_add_rPr().insert_element_before(spacing, *_AFTER_SPACING)
    return added


def _add_link(paragraph, run: Run, size: float):
    """`run` (as _add_run adds it) inside a real hyperlink to its address, an external relationship. It keeps the run's
    own look, never the Hyperlink style: underlined (a single line in the text's own colour, w:u single) when the run
    is (a word for a link: 'LinkedIn', 'Verify'), else no underline (w:u none), so the email looks as it does without
    its link."""
    added = _add_run(paragraph, run, size)
    added.font.underline = run.underline
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), paragraph.part.relate_to(run.link, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    added._r.addprevious(hyperlink)
    hyperlink.append(added._r)
    return added


def _fallback_font(doc, name: str = FONT, alternative: str = FALLBACK_FONT, family: str = "swiss") -> None:
    """Name Arial as Inter's alternative in the font table, so Word shows a similar sans serif where Inter is not
    installed (or, for the new design, Garamond as EB Garamond's, a serif). Only a hint: a template without a font
    table is left as it is."""
    try:
        part = doc.part.part_related_by(RELATIONSHIP_TYPE.FONT_TABLE)
    except KeyError:
        return
    fonts = parse_xml(part.blob)
    font = OxmlElement("w:font")
    font.set(qn("w:name"), name)
    for tag, value in (("w:altName", alternative), ("w:family", family), ("w:pitch", "variable")):
        child = OxmlElement(tag)
        child.set(qn("w:val"), value)
        font.append(child)
    fonts.append(font)
    part._blob = etree.tostring(fonts, xml_declaration=True, encoding="UTF-8", standalone=True)  # kept as bytes


def _setup(style: FitStyle, margin_in: float, font_pt: float, *, author: str, title: str,
           lang: str = "en-US", top_in: float | None = None, classic: bool = False) -> Document:
    """A new document of the style's paper and margins with its Normal style: Inter, or with `classic` (the new design,
    layout 4) EB Garamond in black with its tighter lines and its own top and bottom margins (CLASSIC_TOP)."""
    doc = Document()
    # python-docx's template says "python-docx" and a 2013 date; use the candidate's own details instead
    props, now = doc.core_properties, datetime.now(UTC).replace(microsecond=0)
    props.author = props.last_modified_by = author
    props.title, props.comments, props.language = title, "", lang
    props.created = props.modified = now
    # The text's own language, which Word proofs it in (en-GB: 'optimise' is right); the template says en-US
    defaults = doc.styles.element.find(f"{qn('w:docDefaults')}/{qn('w:rPrDefault')}/{qn('w:rPr')}")
    if defaults is not None:
        language = defaults.find(qn("w:lang"))
        if language is None:
            language = OxmlElement("w:lang")
            defaults.append(language)
        language.set(qn("w:val"), lang)
    section = doc.sections[0]
    section.page_width, section.page_height = PAPER[style.paper]
    top = (CLASSIC_TOP if classic else TOP_MARGIN) * margin_in if top_in is None else top_in
    section.left_margin = section.right_margin = Inches(margin_in)
    section.top_margin = section.bottom_margin = Inches(top)
    normal = doc.styles["Normal"]
    font = CLASSIC_FONT if classic else FONT
    normal.font.name = font
    fonts = normal.element.rPr.rFonts
    for key in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(key), font)
    normal.font.size = _size(font_pt)
    normal.font.color.rgb = _rgb(BLACK if classic else TEXT)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.space_before = Pt(0)
    # the PDF's line height (1.42 x the size; 1.17 in the new design)
    normal.paragraph_format.line_spacing = CLASSIC_LINE / CLASSIC_WORD_LINE if classic else LINE / WORD_LINE
    if classic:
        _fallback_font(doc, CLASSIC_FONT, CLASSIC_FALLBACK, "roman")
    else:
        _fallback_font(doc)
    return doc


def _text_width(style: FitStyle, margin_in: float) -> float:
    """The width between the side margins, in points."""
    return PAPER[style.paper][0].pt - 2 * 72 * margin_in


def _bottom_border(paragraph, space: float, color: str = RULE) -> None:
    """A thin rule under the paragraph (gray, or black under a heading of the new design), `space` points below its
    text."""
    pPr = paragraph._p.get_or_add_pPr()
    border = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    for key, value in (("w:val", "single"), ("w:sz", "6"), ("w:space", str(min(31, round(space)))),
                       ("w:color", color.lstrip("#"))):
        bottom.set(qn(key), value)
    border.append(bottom)
    pPr.insert_element_before(border, "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap",
                              "w:overflowPunct", "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN", "w:bidi",
                              "w:adjustRightInd", "w:snapToGrid", "w:spacing", "w:ind", "w:contextualSpacing",
                              "w:mirrorIndents", "w:suppressOverlap", "w:jc", "w:textDirection", "w:textAlignment",
                              "w:textboxTightWrap", "w:outlineLvl", "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr",
                              "w:pPrChange")


def _header(doc, name: str, headline: str, contact: Contact, body: float, width: float,
            specialties: Sequence[str] = ()):
    """The name, the title line (title_line: the title and the `specialties` that fit on its one line, the bars
    lighter) and the contact line, centred, as on the PDF (draw_header); returns the last of them. The contact line's
    email and its underlined words for LinkedIn, GitHub and the website are hyperlinks (contact_runs)."""
    def centred(lines: list[list[Run]], size: float, line: float, before: float):
        """One paragraph of these lines, each after a line break."""
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_before = Pt(before)
        paragraph.paragraph_format.line_spacing = line / WORD_LINE
        for index, runs in enumerate(lines):
            if index:
                paragraph.add_run().add_break()
            for run in runs:
                if run.link:
                    _add_link(paragraph, run, size)
                else:
                    _add_run(paragraph, run, size)
        return paragraph

    size = fit_size(name, BOLD, NAME_SIZE * body, width, tracking=NAME_TRACKING)
    last = centred([[Run(name, weight=BOLD, color=INK, tracking=NAME_TRACKING)]], size, NAME_LINE, 0.0)
    if headline:
        runs, title_size = title_line(headline, specialties, body, width)
        last = centred([runs], title_size, TITLE_LINE, HEADER_GAP * body)
    lines = contact_runs(contact, CONTACT_SIZE * body, width)  # broken between items, as on the PDF
    if lines:
        last = centred(lines, CONTACT_SIZE * body, LINE, HEADER_GAP * body)
    return last


def _heading(doc, text: str, body: float, width: float, unit: float) -> None:
    """A section heading as on the PDF: small spaced capitals in the accent colour, then a thin gray rule to the right
    margin, drawn as the leader of a right tab. Kept with the paragraph after it. `unit`: the body's gaps (as the
    PDF's Sheet.gap_unit)."""
    paragraph = doc.add_paragraph()
    fmt = paragraph.paragraph_format
    fmt.space_before, fmt.space_after = Pt(SECTION_GAP * unit), Pt(HEADING_GAP * unit)
    fmt.keep_with_next = True  # never alone at the bottom of a page
    fmt.tab_stops.add_tab_stop(Pt(width), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.LINES)
    size = HEADING_SIZE * body
    _add_run(paragraph, Run(text.upper(), weight=BOLD, color=ACCENT, tracking=HEADING_TRACKING), size)
    gap = RULE_GAP * body - text_width(" ", REGULAR, size)  # a space widened to the design's gap before the rule
    _add_run(paragraph, Run(" ", color=RULE, tracking=gap / size), size)
    _add_run(paragraph, Run("\t", color=RULE), size)  # the leader takes the tab's colour


def _row(doc, left: list[Run], right: str, width: float, size: float, body: float, rest: list[Run] | None = None,
         link: str = ""):
    """The left text (in the runs' styles; a run with a link a hyperlink, as a certification's 'Verify') at `size`,
    the dates right-aligned on a tab stop in smaller gray type, and `rest` (a long job line's second part) on a line of
    its own under them. With a `link`, the text on the right is a word for it, an underlined hyperlink in that gray, as
    on the PDF (Sheet.row): a certification's 'Credential'. A long left text then wraps in the room left of the word,
    as on the PDF: a right indent of the word's width and the gap before it keeps that room free, and the word's tab
    stop stays at the margin, past the indent (as a table of contents keeps its page numbers). Word puts the word
    beside the text's last line (the PDF beside its first), never past the margin or glued to the text."""
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.keep_together = True
    paragraph.paragraph_format.tab_stops.add_tab_stop(Pt(width), WD_TAB_ALIGNMENT.RIGHT)
    for run in left:
        if run.text:
            (_add_link if run.link else _add_run)(paragraph, run, size)
    if right and link:
        paragraph.paragraph_format.right_indent = Pt(text_width(right, REGULAR, DATE_SIZE * body) + DATE_GAP * body)
        _add_run(paragraph, Run("\t", color=MUTED), DATE_SIZE * body)
        _add_link(paragraph, Run(right, color=MUTED, link=link, underline=True), DATE_SIZE * body)
    elif right:
        _add_run(paragraph, Run("\t" + right, color=MUTED), DATE_SIZE * body)
    if rest:
        paragraph.add_run().add_break()
        for run in rest:
            (_add_link if run.link else _add_run)(paragraph, run, size)
    return paragraph


def _skills(doc, resume: Resume, body: float, width: float, unit: float, in_line: bool) -> None:
    """'Label:' then a tab to the values' column, with a hanging indent so the values wrap inside it; in line with their
    values at the ladder's very last step (`in_line`) or when the labels are too wide for the column, as on the PDF
    (draw_skills)."""
    values_x = None if in_line else skills_column(resume.skills, body, width)
    for index, group in enumerate(resume.skills):
        paragraph = doc.add_paragraph()
        fmt = paragraph.paragraph_format
        fmt.space_before = Pt(SKILLS_ROW_GAP * unit if index else 0.0)
        fmt.keep_together = True
        _add_run(paragraph, Run(f"{group.category}:", weight=SEMIBOLD, color=INK), body)
        if values_x is None:
            _add_run(paragraph, Run(" " + ", ".join(group.skills)), body)
            continue
        fmt.tab_stops.add_tab_stop(Pt(values_x))
        fmt.left_indent, fmt.first_line_indent = Pt(values_x), Pt(-values_x)
        _add_run(paragraph, Run("\t" + ", ".join(group.skills)), body)


def _bullet(doc, text: str, body: float, last: bool, unit: float, whole_job: bool = False) -> None:
    """A bullet in the built-in List Bullet style, its marker gray and where the PDF draws it. `whole_job` (layout 1):
    kept with the next bullet unless it is the job's last, so Word never splits a job across pages either."""
    paragraph = doc.add_paragraph(style="List Bullet")
    _add_run(paragraph, Run(text), body)
    fmt = paragraph.paragraph_format
    text_x = TEXT_INDENT * body
    marker_x = MARKER_END * body - text_width("• ", REGULAR, body)
    fmt.left_indent, fmt.first_line_indent = Pt(text_x), Pt(marker_x - text_x)
    fmt.space_after = Pt(0.0 if last else BULLET_GAP * unit)
    fmt.keep_together = True
    if whole_job and not last:
        fmt.keep_with_next = True
    mark = OxmlElement("w:rPr")  # the paragraph mark's colour, which Word gives the bullet
    color = OxmlElement("w:color")
    color.set(qn("w:val"), MARKER.lstrip("#"))
    mark.append(color)
    paragraph._p.get_or_add_pPr().insert_element_before(mark, "w:sectPr", "w:pPrChange")


def resume_docx(resume: Resume, style: FitStyle, document: str = "Resume") -> bytes:
    """The resume's Word copy at `style`, in its layout's look: the owner's own design since layout 4 (classic_docx)."""
    if style.layout >= 4:
        return classic_docx(resume, style, document)
    p = resume.profile
    body = style.font_pt
    unit = body * style.spacing  # the gaps between the body's parts, as on the PDF (exactly `body` at spacing 1)
    doc = _setup(style, style.margin_in, body, author=p.name, title=f"{p.name} - {document}",
                 lang="en-GB" if document == "CV" else "en-US")
    width = _text_width(style, style.margin_in)
    doc.styles["Normal"].paragraph_format.widow_control = True
    bullets = doc.styles["List Bullet"].element.pPr  # its contextual spacing would drop the gap between two bullets
    for flag in [] if bullets is None else bullets.findall(qn("w:contextualSpacing")):
        bullets.remove(flag)

    _header(doc, p.name, resume.headline, p.contact, body, width, resume.specialties)

    _heading(doc, "SUMMARY", body, width, unit)
    doc.add_paragraph().add_run(resume.summary)

    _heading(doc, "SKILLS", body, width, unit)
    _skills(doc, resume, body, width, unit, style.inline_skills)

    _heading(doc, "EXPERIENCE", body, width, unit)
    page_two = page_break_job(style, len(resume.experience))
    for index, exp in enumerate(resume.experience):
        company = p.companies[exp.company_index]
        dates = fmt_dates(company.start, company.end)
        room = width - (text_width(dates, REGULAR, DATE_SIZE * body) + DATE_GAP * body if dates else 0.0)
        left, rest = split_job_line(company, exp.job_title, JOB_SIZE * body, room)
        row = _row(doc, left, dates, width, JOB_SIZE * body, body, rest)
        row.paragraph_format.space_before = Pt(JOB_GAP * unit if index and index != page_two else 0.0)
        if index == page_two:  # page 2 starts here, at its top, as on the PDF
            row.paragraph_format.page_break_before = True
        row.paragraph_format.space_after = Pt(BULLETS_GAP * unit if exp.bullets else 0.0)
        row.paragraph_format.keep_with_next = True  # a job's line stays with its first bullet
        for number, bullet in enumerate(exp.bullets):
            _bullet(doc, bullet, body, last=number == len(exp.bullets) - 1, unit=unit, whole_job=bool(style.layout))

    def education() -> None:
        _heading(doc, "EDUCATION", body, width, unit)
        for index, edu in enumerate(p.education):
            row = _row(doc, education_runs(edu, style.layout), education_dates(edu, style.layout), width, body, body)
            row.paragraph_format.space_before = Pt(ENTRY_GAP * unit if index else 0.0)
            row.paragraph_format.keep_with_next = bool(edu.details)
            if edu.details:
                doc.add_paragraph().add_run(edu.details)

    def certifications() -> None:  # only ones the person has
        _heading(doc, "CERTIFICATIONS", body, width, unit)
        for index, cert in enumerate(resume.certifications):
            if style.layout >= 3:  # every one they saved, unexpired: an underlined 'Credential' on the right
                left, word, link = credential_line(cert)
                row = _row(doc, left, word, width, body, body, link=link)
            else:  # the picks they have, best for the job first, with their dates
                dates = certification_dates(cert)
                room = width - (text_width(dates, REGULAR, DATE_SIZE * body) + DATE_GAP * body if dates else 0.0)
                left, rest = split_certification_line(cert, body, room)  # 'Verify' under it when it does not fit
                row = _row(doc, left, dates, width, body, body, rest)
            row.paragraph_format.space_before = Pt(ENTRY_GAP * unit if index else 0.0)

    # since the two-page layout Certifications come before Education; before it, after (as on the PDF)
    sections = [(resume.certifications, certifications), (p.education, education)]
    for entries, draw in sections if style.layout >= 2 else sections[::-1]:
        if entries:
            draw()

    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _runs(paragraph, runs: list[Run], size: float) -> None:
    """Each run at `size`, a run with a link inside a hyperlink (_add_link: underlined only when the run is)."""
    for run in runs:
        if run.text:
            (_add_link if run.link else _add_run)(paragraph, run, size)


def classic_docx(resume: Resume, style: FitStyle, document: str = "Resume") -> bytes:
    """The Word copy of the owner's own design (FitStyle.layout 4), mirroring the PDF (pdf.classic_sheet): the
    centred header (the name in bold small capitals), then SUMMARY, PROFESSIONAL EXPERIENCE, EDUCATION AND
    CERTIFICATIONS and SKILLS, each heading with a black bottom border; each job's company line and dates on a right
    tab, its title line and its bullets (a hanging indent); the 'Certifications:' line with each name a black
    hyperlink without an underline; each skills row its bold label, a tab and its items with a hanging indent (in line
    at the ladder's very last step, or when the labels are too wide for a column).
    One difference from the PDF: when a company's name and company line are longer than one line (a company line
    near its 120 characters), Word puts the tab and the dates after the wrapped text, on the next line; the PDF keeps
    the dates on the first line. How far the text wraps depends on the font the reader's computer uses."""
    p = resume.profile
    body = style.font_pt
    unit = body * style.spacing
    doc = _setup(style, style.margin_in, body, author=p.name, title=f"{p.name} - {document}",
                 lang="en-GB" if document == "CV" else "en-US", classic=True)
    width = _text_width(style, style.margin_in)
    doc.styles["Normal"].paragraph_format.widow_control = True
    bullets = doc.styles["List Bullet"].element.pPr  # its contextual spacing would drop the gap between two bullets
    for flag in [] if bullets is None else bullets.findall(qn("w:contextualSpacing")):
        bullets.remove(flag)

    def centred(runs: list[Run], size: float, before: float = 0.0, line: float = CLASSIC_LINE):
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_before = Pt(before)
        paragraph.paragraph_format.line_spacing = line / CLASSIC_WORD_LINE
        _runs(paragraph, runs, size)
        return paragraph

    name = person_name(p.name)
    centred([Run(name, weight=G_SMALL_CAPS, color=BLACK)], fit_size(name, G_SMALL_CAPS, C_NAME_SIZE * body, width),
            line=C_NAME_LINE)
    if resume.headline:
        line, size = classic_title_line(resume.headline, resume.specialties, body, width)
        centred([Run(line, weight=G_REGULAR, color=BLACK)], size, C_HEADER_GAP * body)
    for index, runs in enumerate(classic_contact_runs(p.contact, body, width)):
        centred(runs, body, C_HEADER_GAP * body if index == 0 else 0.0)

    def heading(text: str) -> None:
        paragraph = doc.add_paragraph()
        fmt = paragraph.paragraph_format
        fmt.space_before, fmt.space_after = Pt(C_SECTION_GAP * unit), Pt(C_HEADING_AFTER * unit)
        fmt.keep_with_next = True  # never alone at the bottom of a page
        _add_run(paragraph, Run(text.upper(), weight=BOLD, color=BLACK), C_HEADING_SIZE * body)
        _bottom_border(paragraph, C_RULE_DROP * body, BLACK)

    def row(left: list[Run], right: str, before: float = 0.0):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.keep_together = True
        paragraph.paragraph_format.space_before = Pt(before)
        paragraph.paragraph_format.tab_stops.add_tab_stop(Pt(width), WD_TAB_ALIGNMENT.RIGHT)
        _runs(paragraph, left, body)
        if right:
            _add_run(paragraph, Run("\t" + right, weight=G_REGULAR, color=BLACK), body)
        return paragraph

    def plain(runs: list[Run], before: float = 0.0):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_before = Pt(before)
        _runs(paragraph, runs, body)
        return paragraph

    if resume.summary.strip():
        heading("SUMMARY")
        plain([Run(resume.summary, weight=G_REGULAR, color=BLACK)])

    if resume.experience:
        heading("PROFESSIONAL EXPERIENCE")
    page_two = page_break_job(style, len(resume.experience))
    text_x = CLASSIC_INDENT * body
    for index, exp in enumerate(resume.experience):
        company = p.companies[exp.company_index]
        first = row(company_runs(company), fmt_dates(company.start, company.end),
                    C_JOB_GAP * unit if index and index != page_two else 0.0)
        first.paragraph_format.keep_with_next = True  # a whole job on one page, as on the PDF
        if index == page_two:  # page 2 starts here, at its top, as on the PDF
            first.paragraph_format.page_break_before = True
        second = title_place_runs(company, exp.job_title)
        if second:
            plain(second).paragraph_format.keep_with_next = bool(exp.bullets)
        for number, bullet in enumerate(exp.bullets):
            paragraph = doc.add_paragraph(style="List Bullet")
            _add_run(paragraph, Run(bullet, weight=G_REGULAR, color=BLACK), body)
            fmt = paragraph.paragraph_format
            fmt.left_indent, fmt.first_line_indent = Pt(text_x), Pt(-text_x)  # the marker at the margin
            fmt.keep_together = True
            fmt.keep_with_next = number < len(exp.bullets) - 1
            mark = OxmlElement("w:rPr")  # the paragraph mark's colour, which Word gives the bullet
            color = OxmlElement("w:color")
            color.set(qn("w:val"), BLACK.lstrip("#"))
            mark.append(color)
            paragraph._p.get_or_add_pPr().insert_element_before(mark, "w:sectPr", "w:pPrChange")

    names = certification_names(resume.certifications, label=bool(p.education)) if resume.certifications else []
    if p.education or names:
        heading(education_heading(bool(p.education), bool(names)))
        for index, edu in enumerate(p.education):
            school = row(school_runs(edu, style.layout), education_dates(edu, style.layout),
                         C_ENTRY_GAP * unit if index else 0.0)
            school.paragraph_format.keep_with_next = bool(edu.details or names)
            if edu.details:
                plain([Run(edu.details, weight=G_REGULAR, color=BLACK)])
        if names:
            plain(names, C_ENTRY_GAP * unit if p.education else 0.0)

    if resume.skills:
        heading("SKILLS")
        values_x = None if style.inline_skills else classic_skills_column(resume.skills, body, width)
        for index, group in enumerate(resume.skills):
            paragraph = doc.add_paragraph()
            fmt = paragraph.paragraph_format
            fmt.space_before = Pt(C_ENTRY_GAP * unit if index else 0.0)
            fmt.keep_together = True
            _add_run(paragraph, Run(skills_label(group), weight=BOLD, color=BLACK), body)
            values = ", ".join(group.skills)
            if values_x is None:
                _add_run(paragraph, Run(" " + values, weight=G_REGULAR, color=BLACK), body)
                continue
            fmt.tab_stops.add_tab_stop(Pt(values_x))
            fmt.left_indent, fmt.first_line_indent = Pt(values_x), Pt(-values_x)
            _add_run(paragraph, Run("\t" + values, weight=G_REGULAR, color=BLACK), body)

    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def cover_docx(resume: Resume, letter: CoverLetter, paper: str = "Letter", lang: str = "en-US") -> bytes:
    """The same letter as the PDF: the resume's header (at its first size step), a thin gray rule, then the letter
    from its greeting to the signature."""
    p = resume.profile
    size, _line, gap = COVER_STYLES[0]
    style = FitStyle(font_pt=size, margin_in=1.0, paper=paper)  # type: ignore[arg-type]
    doc = _setup(style, 1.0, size, author=p.name, title=f"{p.name} - Cover Letter", lang=lang, top_in=1.0)
    last = _header(doc, p.name, resume.headline, p.contact, DESIGN_SIZE, _text_width(style, 1.0), resume.specialties)
    _bottom_border(last, size)  # the rule under the header, 1 em below it

    def para(text: str, after: float = 0.0, before: float = 0.0):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_before = Pt(before)
        paragraph.paragraph_format.space_after = Pt(after)
        paragraph.add_run(text)
        return paragraph

    para(letter.greeting, after=gap * size, before=2 * size)
    for text in letter.paragraphs:
        para(text, after=gap * size)
    para(letter.closing, after=gap * size + 18)  # room for a handwritten signature on a printout
    para(person_name(p.name))
    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
