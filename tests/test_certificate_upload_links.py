"""Certificate uploads keep each certification's link (Profile page > Upload certificates): a link on the line under a
certification, also under the lines LinkedIn puts under a name; a clickable name; a clickable word such as 'Link',
'View' or 'Show credential'; in a Word file (a hyperlink, or a HYPERLINK field code) or a PDF (a link annotation), in a
list, a table or a text box. Only a safe web address is read, never an issuer's own page, a link shared by two
lines stays on both (as the box keeps it), and the resume upload reader, the Certifications box, the files and the
prompts read as before. Taylor Quinn, every company, date and link here are invented."""
from __future__ import annotations

import time
from dataclasses import dataclass
from xml.sax.saxutils import escape, quoteattr

import pytest
from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import parse_xml
from fpdf import FPDF

from app.parsing.certificates import (
    _shown,
    box_line,
    certificate_text,
    read_certificate_text,
)
from app.parsing.heuristic import read_certification_list
from app.parsing.resume_parser import extract_text, linked_page
from app.schemas import Certification

from .test_api import tailor
from .test_certificate_upload import DEMO, FONTS, Answer, answer, taylor
from .test_certification_link_fixes import hyperlink, word_bytes
from .test_certification_links import stored, verify_links
from .test_link_speed import _letter, _Page

BADGE = "https://www.credly.com/badges/00000000-0000-4000-8000-00000000000"  # + a digit: one badge each
B1, B2, B3, B4, B5, B6 = (BADGE + str(digit) for digit in range(1, 7))
CKAD = "Certified Kubernetes Application Developer (CKAD)"
CSM = "Certified ScrumMaster (CSM)"
AWS = "AWS Certified Solutions Architect – Associate"
CKA = "Certified Kubernetes Administrator (CKA)"
PMP = "Project Management Professional (PMP)"
ANALYST = "Contoso Certified Data Analyst"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
SECONDS = 2.0  # a crafted file's read: far longer when a loop goes over each of its links again
LF_PAGE = "https://www.linkedin.com/company/the-linux-foundation/"  # LinkedIn's page of an issuer
SA_PAGE = "https://www.linkedin.com/company/scrum-alliance/"
LF_HOME = "https://www.linuxfoundation.org/"  # an issuer's home page
SHARED = "https://www.credly.com/users/taylor-quinn"  # the person's own Credly page: one link for all their badges
CERTIFICATE = ["CERTIFICATE OF COMPLETION", "This is to certify that", "Taylor Quinn", "has successfully completed",
               "Contoso Cloud Security Fundamentals", "Date of issue: 15/03/2024", "Fabrikam Training Institute"]
CERTIFICATE_LINE = "Contoso Cloud Security Fundamentals | Fabrikam Training Institute | Mar 2024"


# ------------------------------------------------------------------ files built in memory
@dataclass
class Field:
    """A HYPERLINK field code, as Word and other editors write a link: `simple` as w:fldSimple, else as w:fldChar runs
    (begin, the instruction in two w:instrText pieces, separate, the text, end)."""
    text: str
    instruction: str
    simple: bool = True


def add_field(paragraph, field: Field) -> None:
    if field.simple:
        paragraph._p.append(parse_xml(f"<w:fldSimple xmlns:w=\"{W}\" w:instr={quoteattr(field.instruction)}>"
                                      f'<w:r><w:t xml:space="preserve">{escape(field.text)}</w:t></w:r></w:fldSimple>'))
        return
    half = len(field.instruction) // 2
    for inner in ('<w:fldChar w:fldCharType="begin"/>',
                  f'<w:instrText xml:space="preserve">{escape(field.instruction[:half])}</w:instrText>',
                  f'<w:instrText xml:space="preserve">{escape(field.instruction[half:])}</w:instrText>',
                  '<w:fldChar w:fldCharType="separate"/>', f'<w:t xml:space="preserve">{escape(field.text)}</w:t>',
                  '<w:fldChar w:fldCharType="end"/>'):
        paragraph._p.append(parse_xml(f'<w:r xmlns:w="{W}">{inner}</w:r>'))


def add_pieces(paragraph, pieces) -> None:
    """A paragraph's pieces: a text (a run; "\\n" a line break), (text, address) a hyperlink, or a Field."""
    for piece in [pieces] if isinstance(pieces, str) else pieces:
        if isinstance(piece, Field):
            add_field(paragraph, piece)
        elif isinstance(piece, tuple):
            hyperlink(paragraph, *piece)
        elif piece == "\n":
            paragraph.add_run().add_break()
        else:
            paragraph.add_run(piece)


def word(*paragraphs) -> bytes:
    """A Word file of these paragraphs (each a text or a list of pieces: add_pieces)."""
    doc = Document()
    for pieces in paragraphs:
        add_pieces(doc.add_paragraph(), pieces)
    return word_bytes(doc)


def word_table(rows: list[list], heading: str = "My certifications") -> bytes:
    """A Word file holding a table: each cell a text or a list of pieces (add_pieces)."""
    doc = Document()
    doc.add_paragraph(heading)
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    for cells, row in zip(rows, table.rows):
        for pieces, cell in zip(cells, row.cells):
            add_pieces(cell.paragraphs[0], pieces)
    return word_bytes(doc)


def text_box_word(*lines) -> bytes:
    """A certificate made in Word: its lines in a text box (written twice, the second copy for old readers), each a
    text or a list of texts, (text, address) hyperlinks and simple Fields."""
    doc = Document()
    paragraph = doc.add_paragraph()

    def line_xml(pieces) -> str:
        inner = ""
        for piece in [pieces] if isinstance(pieces, str) else pieces:
            if isinstance(piece, Field):
                inner += (f"<w:fldSimple w:instr={quoteattr(piece.instruction)}><w:r>"
                          f'<w:t xml:space="preserve">{escape(piece.text)}</w:t></w:r></w:fldSimple>')
            elif isinstance(piece, tuple):
                rid = paragraph.part.relate_to(piece[1], RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
                inner += f'<w:hyperlink r:id="{rid}"><w:r><w:t>{escape(piece[0])}</w:t></w:r></w:hyperlink>'
            else:
                inner += f'<w:r><w:t xml:space="preserve">{escape(piece)}</w:t></w:r>'
        return f"<w:p>{inner}</w:p>"

    box = "<w:txbxContent>" + "".join(line_xml(line) for line in lines) + "</w:txbxContent>"
    paragraph._p.append(parse_xml(
        f'<w:r xmlns:w="{W}" xmlns:r="{R}" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">'
        f'<mc:AlternateContent><mc:Choice Requires="wps"><w:drawing>{box}</w:drawing></mc:Choice>'
        f"<mc:Fallback><w:pict>{box}</w:pict></mc:Fallback></mc:AlternateContent></w:r>"))
    return word_bytes(doc)


def pdf_list(*rows, width: float = 595.28) -> bytes:
    """A list saved as PDF: each row (pieces, dates) has its pieces left to right, a piece a text or (text, address)
    with a link annotation over its letters, and its dates on the right. The page is A4, or `width` points wide for a
    long row."""
    pdf = FPDF(unit="pt", format=(width, 841.89))
    pdf.add_font("Inter", "", str(FONTS / "Inter-Regular.ttf"))
    pdf.add_page()
    pdf.set_font("Inter", size=10)
    y = 60.0
    for pieces, dates in rows:
        x = 40.0
        for piece in [pieces] if isinstance(pieces, str) else pieces:
            text, address = piece if isinstance(piece, tuple) else (piece, "")
            pdf.text(x, y, text)
            if address:
                pdf.link(x, y - 9, pdf.get_string_width(text), 12, address)
            x += pdf.get_string_width(text)
        if dates:
            pdf.text(width - 40.28 - pdf.get_string_width(dates), y, dates)
        y += 18
    return bytes(pdf.output())


def pdf_table(*rows) -> bytes:
    """A table saved as PDF (lines around its cells) under a heading: each cell a text or (text, address) with a link
    over it."""
    pdf = FPDF()
    pdf.add_font("Inter", "", str(FONTS / "Inter-Regular.ttf"))
    pdf.add_page()
    pdf.set_font("Inter", "", 10)
    pdf.cell(0, 9, "My certifications", new_x="LMARGIN", new_y="NEXT")
    with pdf.table(first_row_as_headings=False) as table:
        for cells in rows:
            row = table.row()
            for cell in cells:
                text, address = cell if isinstance(cell, tuple) else (cell, None)
                row.cell(text, link=address)
    return bytes(pdf.output())


def lines_of(data: bytes, name: str) -> list[str]:
    """The box lines the built-in rules read from an uploaded file."""
    return [box_line(cert) for cert in read_certificate_text(certificate_text(data, name), "Taylor Quinn")]


# ------------------------------------------------------------------ a link on the line under a certification
UNDER = [f"{CKAD} | The Linux Foundation | 2024", B1, f"{CSM}, Scrum Alliance, Feb 2020", f"Verify: {B2}",
         f"{AWS} | Amazon Web Services | Mar 2025 - Mar 2028", f"Credential URL: {B3[len('https://'):]}",
         f"{PMP} | Project Management Institute | 2021", f"Show credential: {B4}"]
UNDER_LINES = [f"{CKAD} | The Linux Foundation | 2024 | {B1}", f"{CSM} | Scrum Alliance | Feb 2020 | {B2}",
               f"{AWS} | Amazon Web Services | Mar 2025 - Mar 2028 | {B3[len('https://'):]}",
               f"{PMP} | Project Management Institute | 2021 | {B4}"]


@pytest.mark.parametrize("kind", ["docx", "txt", "pdf"])
def test_a_link_on_the_line_under_a_certification_is_its_link(kind):
    """As the box reads it: a link alone on the line under a certification, maybe after its label ('Verify:',
    'Credential URL:'; with or without https://), is that certification's link, in any file."""
    data = {"docx": lambda: word("My certifications", *UNDER), "txt": lambda: "\n".join(UNDER).encode(),
            "pdf": lambda: pdf_list(*((line, "") for line in UNDER))}[kind]()
    assert lines_of(data, f"list.{kind}") == UNDER_LINES


LINKEDIN = ["Licenses & certifications", AWS, "Amazon Web Services (AWS)", "Issued Mar 2025 · Expires Mar 2028",
            "Credential ID 9QX7B2KLD1E4", B1, CKA, "Contoso Academy", f"Credential URL: {B2}",
            "Issued Jan 2023 · Expires Jan 2026", PMP, "Issued Feb 2021", [("Show credential", B3)]]
LINKEDIN_LINES = [f"{AWS} | Amazon Web Services (AWS) | Mar 2025 - Mar 2028 | {B1}",
                  f"{CKA} | Contoso Academy | Jan 2023 - Jan 2026 | {B2}", f"{PMP} | Feb 2021 | {B3}"]


def test_a_link_under_linkedins_lines_is_that_certifications_and_the_dates_stay():
    """LinkedIn's lines under a name (its issuer, 'Issued ... · Expires ...', 'Credential ID ...') and then the link,
    or the link between the issuer and the dates, or LinkedIn's clickable 'Show credential': each certification keeps
    its own issuer and dates, and gets its link."""
    assert lines_of(word(*LINKEDIN), "linkedin.docx") == LINKEDIN_LINES


def test_a_second_link_or_a_link_with_no_certification_above_is_left_out():
    text = f"{B5}\n{CKAD} | The Linux Foundation | 2024\n{B1}\nVerify: {B2}\n{CSM} | Scrum Alliance | Feb 2020\n"
    assert lines_of(text.encode(), "list.txt") == [f"{CKAD} | The Linux Foundation | 2024 | {B1}",
                                                   f"{CSM} | Scrum Alliance | Feb 2020"]


def test_links_written_above_each_name_are_left_out():
    """A list that writes each link over its certification: whose each link is cannot be told, so no certification
    gets the one under it (the next one's badge)."""
    text = f"{B1}\n{CKAD} | The Linux Foundation | 2024\n{B2}\n{CSM} | Scrum Alliance | 2020\n"
    assert lines_of(text.encode(), "list.txt") == [f"{CKAD} | The Linux Foundation | 2024",
                                                   f"{CSM} | Scrum Alliance | 2020"]


def test_linkedins_skills_line_under_a_certification_ends_nothing():
    """LinkedIn's 'Skills: ...' line under a certification is no Skills heading: the certifications after it are
    read, and a long one is no certification of its own, with or without LinkedIn's heading. A resume's own 'Skills:
    Python, Go' line (its skills parted by commas) still ends its Certifications section."""
    skills = "Skills: Amazon Web Services (AWS) · Cloud Computing · Kubernetes"  # longer than a heading
    entries = [AWS, "Amazon Web Services (AWS)", "Issued Mar 2025 · Expires Mar 2028", [("Show credential", B1)],
               "Skills: Kubernetes", CKAD, "The Linux Foundation", "Issued Jan 2025 · Expires Jan 2027", skills, CSM,
               "Scrum Alliance", "Issued Feb 2020", [("Show credential", B3)], "Skills: Scrum"]
    expected = [f"{AWS} | Amazon Web Services (AWS) | Mar 2025 - Mar 2028 | {B1}",
                f"{CKAD} | The Linux Foundation | Jan 2025 - Jan 2027", f"{CSM} | Scrum Alliance | Feb 2020 | {B3}"]
    assert lines_of(word("Licenses & certifications", *entries), "linkedin.docx") == expected
    assert lines_of(word(*entries), "linkedin.docx") == expected
    resume = word("Taylor Quinn", "Austin, TX | taylor@example.com | (555) 010-2030", "EXPERIENCE",
                  "Northwind Labs | Senior Backend Engineer   Mar 2022 – Present", "• Built the payment API in Go.",
                  "CERTIFICATIONS", AWS, "Issued Mar 2025 · Expires Mar 2028", "Skills: Python, Go, SQL",
                  "Cloud: AWS, GCP")
    assert lines_of(resume, "resume.docx") == [f"{AWS} | Mar 2025 - Mar 2028"]


# ------------------------------------------------------------------ clickable text in a Word file
NAMES = [[(CKAD, B1), " | The Linux Foundation | 2024"],
         [(CSM, B2), ", Scrum Alliance, Feb 2020"],
         ["• ", (AWS, B3), " · Amazon Web Services\tMar 2025 – Mar 2028"],
         [(CKA, B4), " | Contoso Academy | 2023", "\n", (ANALYST, B5), " | Contoso | 2022"]]
NAMES_LINES = [f"{CKAD} | The Linux Foundation | 2024 | {B1}", f"{CSM} | Scrum Alliance | Feb 2020 | {B2}",
               f"{AWS} | Amazon Web Services | Mar 2025 - Mar 2028 | {B3}", f"{CKA} | Contoso Academy | 2023 | {B4}",
               f"{ANALYST} | Contoso | 2022 | {B5}"]


def test_a_clickable_name_keeps_its_words_and_gives_its_link():
    """The name is the clickable link: the name stays as written, and its address is added at the end of its line
    (' | ' and the address), also after dates on a tab stop, and for each line of a paragraph broken with
    Shift+Enter."""
    data = word("My certifications", *NAMES)
    assert certificate_text(data, "list.docx").splitlines()[1:3] == [
        f"{CKAD} | The Linux Foundation | 2024 | {B1}", f"{CSM}, Scrum Alliance, Feb 2020 | {B2}"]
    assert lines_of(data, "list.docx") == NAMES_LINES


@pytest.mark.parametrize("label", ["Link", "View", "Show credential", "show credential:", "See credential",
                                   "View credential", "Credential URL", "Credential link", "here", "Certificate",
                                   "View certificate", "Verify certificate", "Credly", "Badge link", "LINK:"])
def test_a_clickable_label_word_is_read_as_its_address(label):
    data = word([f"{CKAD} | The Linux Foundation | 2024 | ", (label, B1)], [f"{CSM}, Scrum Alliance, Feb 2020, ",
                                                                           (label, B2)])
    assert certificate_text(data, "list.docx").splitlines() == [f"{CKAD} | The Linux Foundation | 2024 | {B1}",
                                                                f"{CSM}, Scrum Alliance, Feb 2020, {B2}"]
    assert lines_of(data, "list.docx") == [f"{CKAD} | The Linux Foundation | 2024 | {B1}",
                                           f"{CSM} | Scrum Alliance | Feb 2020 | {B2}"]


@pytest.mark.parametrize("label", ["View badge", "Verify credential", "Verify badge", "Badge URL", "Verification link",
                                   "Certificate link", "Show credential ↗", "Verify here", "Click here"])
def test_more_clickable_label_phrases_are_read_as_their_address(label):
    """Other phrases lists print for the link, clickable as a whole, alone under the certification or at the end of its
    line: the link of that certification, never a certification of its own ('View badge')."""
    data = word("My certifications", f"{CKAD} | The Linux Foundation | 2024", [(label, B1)],
                [f"{CSM} | Scrum Alliance | Feb 2020 | ", (label, B2)])
    assert lines_of(data, "list.docx") == [f"{CKAD} | The Linux Foundation | 2024 | {B1}",
                                           f"{CSM} | Scrum Alliance | Feb 2020 | {B2}"]


def test_a_link_changes_nothing_else_on_its_line():
    """A clickable name, or a clickable label at the end of its line, gives its link, and the line's issuer and dates
    read as the same line without links, wherever its date is."""
    lines = [[(AWS, B1), " | 2024 | Amazon Web Services"],
             [(CKAD, B2), " | The Linux Foundation | Mar 2024 | No Expiration"],
             [f"{CSM} | Scrum Alliance | Feb 2020 | ", ("View badge", B3)],
             [(CKA, B4), " | The Linux Foundation | 2023 (expired)"]]
    plain = [f"{AWS} | 2024 | Amazon Web Services", f"{CKAD} | The Linux Foundation | Mar 2024 | No Expiration",
             f"{CSM} | Scrum Alliance | Feb 2020", f"{CKA} | The Linux Foundation | 2023 (expired)"]
    without = lines_of(word("My certifications", *plain), "plain.docx")
    assert all(any(part.strip()[-4:].isdigit() for part in line.split(" | ")[1:]) for line in without)  # its date
    assert lines_of(word("My certifications", *lines), "list.docx") == [
        f"{line} | {link}" for line, link in zip(without, (B1, B2, B3, B4))]


def linkedin_pasted() -> bytes:
    """LinkedIn's Licenses & certifications pasted into Word: each entry's text links to its issuer's company page on
    LinkedIn, and its 'Show credential' to the badge."""
    return word("Licenses & certifications", [(CKAD, LF_PAGE)], [("The Linux Foundation", LF_PAGE)],
                [("Issued Jan 2024 · Expires Jan 2027", LF_PAGE)], [("Show credential", B1)],
                [(CSM, SA_PAGE)], [("Scrum Alliance", SA_PAGE)], [("Issued Feb 2020", SA_PAGE)],
                [("Show credential", B2)])


LINKEDIN_PASTED_LINES = [f"{CKAD} | The Linux Foundation | Jan 2024 - Jan 2027 | {B1}",
                         f"{CSM} | Scrum Alliance | Feb 2020 | {B2}"]


def test_an_issuers_own_page_is_no_certifications_link_and_a_clickable_issuer_stays_its_issuer():
    """LinkedIn's section pasted into Word links each entry's text to the issuer's company page, and a list may link
    an issuer to its home page: neither is a certification's link, and the issuer and dates read as without links,
    also in a table under its header row. A card whose name and issuer are one link to the badge keeps it."""
    assert lines_of(linkedin_pasted(), "linkedin.docx") == LINKEDIN_PASTED_LINES
    stacked = word("Licenses & certifications", CKAD, [("The Linux Foundation", LF_HOME)],
                   "Issued Jan 2024 · Expires Jan 2027", [("Show credential", B1)])
    assert lines_of(stacked, "stacked.docx") == [f"{CKAD} | The Linux Foundation | Jan 2024 - Jan 2027 | {B1}"]
    inline = word("My certifications", [f"{CKAD}, ", ("The Linux Foundation", LF_HOME), ", 2024"])
    assert lines_of(inline, "inline.docx") == [f"{CKAD} | The Linux Foundation | 2024"]
    table = word_table([["Certification", "Issuer", "Year"], [CKAD, [("The Linux Foundation", LF_HOME)], "2024"],
                        [CSM, [("Scrum Alliance", SA_PAGE)], "2020"]])
    assert lines_of(table, "table.docx") == [f"{CKAD} | The Linux Foundation | 2024", f"{CSM} | Scrum Alliance | 2020"]
    card = word("Badges", [(CKAD, B2)], [("The Linux Foundation", B2)], "Issued Jan 2025 · Expires Jan 2027")
    assert lines_of(card, "cards.docx") == [f"{CKAD} | The Linux Foundation | Jan 2025 - Jan 2027 | {B2}"]


def test_an_address_cut_short_on_the_page_gives_its_whole_link():
    """A clickable address that the page shows cut short ('https://www.credly.com/badges/00000000-…'): its whole
    address is the link, never the cut one, in a Word file and a PDF."""
    cut = "https://www.credly.com/badges/00000000-…"
    expected = [f"{AWS} | Amazon Web Services | 2025 | {B1}", f"{CKAD} | The Linux Foundation | 2024 | {B2}"]
    data = word("My certifications", f"{AWS} | Amazon Web Services | 2025", [(cut, B1)],
                [f"{CKAD} | The Linux Foundation | 2024 | ", (cut, B2)])
    assert lines_of(data, "list.docx") == expected
    pdf = pdf_list((f"{AWS} | Amazon Web Services | 2025", ""), ([(cut, B1)], ""),
                   ([f"{CKAD} | The Linux Foundation | 2024 | ", (cut, B2)], ""))
    assert lines_of(pdf, "list.pdf") == expected


def test_a_field_code_link_is_read_and_its_text_kept():
    """Word may keep a link as a HYPERLINK field code: w:fldSimple (whose text python-docx leaves out), or w:fldChar
    runs with the instruction in w:instrText pieces ('HYPERLINK "url" \\o "tip"'). Its text is never lost; a label
    word is its address, other text gets its address at the end of its line. A link that only jumps to a place in the
    file ('\\l') is no web link: its text stays as written."""
    tip, frame = f' HYPERLINK "{B1}" \\o "Open the badge" ', f' HYPERLINK  "{B4}" \\t "_blank" '
    data = word([f"{CSM} | Scrum Alliance | 2020 | ", Field("Verify", f' HYPERLINK "{B2}" ')],
                [Field(CKAD, tip, simple=False), " | The Linux Foundation | 2024"],
                [Field(AWS, f'HYPERLINK "{B3}"'), " | Amazon Web Services | Mar 2025"],
                [f"{CKA} | Contoso Academy | 2023 | ", Field("View", frame, simple=False)],
                [Field(PMP, ' HYPERLINK \\l "_Toc1" '), " | Project Management Institute | 2021"])
    assert certificate_text(data, "list.docx").splitlines() == [
        f"{CSM} | Scrum Alliance | 2020 | {B2}", f"{CKAD} | The Linux Foundation | 2024 | {B1}",
        f"{AWS} | Amazon Web Services | Mar 2025 | {B3}", f"{CKA} | Contoso Academy | 2023 | {B4}",
        f"{PMP} | Project Management Institute | 2021"]
    assert lines_of(data, "list.docx") == [
        f"{CSM} | Scrum Alliance | 2020 | {B2}", f"{CKAD} | The Linux Foundation | 2024 | {B1}",
        f"{AWS} | Amazon Web Services | Mar 2025 | {B3}", f"{CKA} | Contoso Academy | 2023 | {B4}",
        f"{PMP} | Project Management Institute | 2021"]


TABLE_ROWS = [[[(CKAD, B1)], "The Linux Foundation", "2024", ""],
              [[(AWS, B2)], "Amazon Web Services", "Mar 15, 2025", "Mar 15, 2028"],
              [CSM, "Scrum Alliance", "Feb 2020", ""]]
TABLE_LINES = [f"{CKAD} | The Linux Foundation | 2024 | {B1}",
               f"{AWS} | Amazon Web Services | Mar 2025 - Mar 2028 | {B2}", f"{CSM} | Scrum Alliance | Feb 2020"]


@pytest.mark.parametrize("header", [["Certification", "Issuer", "Issued", "Expires"], None])
def test_a_word_table_with_a_clickable_name_cell_gives_each_rows_link(header):
    rows = [header, *TABLE_ROWS] if header else TABLE_ROWS
    assert lines_of(word_table(rows), "table.docx") == TABLE_LINES


def test_a_word_tables_link_column_of_clickable_words_gives_each_rows_link():
    rows = [["Certification", "Issuer", "Date", "Link"], [CKAD, "The Linux Foundation", "2024", [("Link", B1)]],
            [AWS, "Amazon Web Services", "Mar 2025", [("View", B2)]], [CSM, "Scrum Alliance", "Feb 2020", ""]]
    assert lines_of(word_table(rows), "table.docx") == [f"{CKAD} | The Linux Foundation | 2024 | {B1}",
                                                       f"{AWS} | Amazon Web Services | Mar 2025 | {B2}",
                                                       f"{CSM} | Scrum Alliance | Feb 2020"]


def test_a_clickable_name_in_a_word_text_box_gives_the_certificates_link():
    """A certificate made in Word, its lines in a text box, its credential's name clickable: the certificate is read
    as before (its name, issuer and date), with that link."""
    data = text_box_word("CERTIFICATE OF ACHIEVEMENT", "This is to certify that", "Taylor Quinn",
                         "has successfully completed", [("Contoso Cloud Security Fundamentals", B1)],
                         "Date of issue: 15/03/2024", "Fabrikam Training Institute")
    assert certificate_text(data, "certificate.docx").splitlines()[4] == f"Contoso Cloud Security Fundamentals | {B1}"
    assert lines_of(data, "certificate.docx") == [
        f"Contoso Cloud Security Fundamentals | Fabrikam Training Institute | Mar 2024 | {B1}"]
    listed = text_box_word("My certifications", [f"{CKAD} | The Linux Foundation | 2024 | ", ("View", B2)])
    assert lines_of(listed, "list.docx") == [f"{CKAD} | The Linux Foundation | 2024 | {B2}"]


def test_a_text_box_line_with_a_field_link_keeps_its_content_control_and_date_field():
    """A Word certificate's text box line whose link is a HYPERLINK field code: its text in a content control (a
    template's name) and a date field's text are kept, as every text of a text box's line was read before."""
    sdt = f"<w:sdt><w:sdtContent><w:r><w:t>{CERTIFICATE[4]}</w:t></w:r></w:sdtContent></w:sdt>"
    link = f'<w:fldSimple w:instr=" HYPERLINK &quot;{B1}&quot; "><w:r><w:t> (view)</w:t></w:r></w:fldSimple>'
    date = ('<w:fldSimple w:instr=" DATE \\@ &quot;dd/MM/yyyy&quot; "><w:r><w:t>15/03/2024</w:t></w:r>'
            '</w:fldSimple>')
    lines = [f"<w:r><w:t>{text}</w:t></w:r>" for text in CERTIFICATE[:4]] + [
        sdt + link, f'<w:r><w:t xml:space="preserve">Date of issue: </w:t></w:r>{date}' + link.replace(B1, B2),
        f"<w:r><w:t>{CERTIFICATE[6]}</w:t></w:r>"]
    box = "<w:txbxContent>" + "".join(f"<w:p>{line}</w:p>" for line in lines) + "</w:txbxContent>"
    doc = Document()
    doc.add_paragraph()._p.append(parse_xml(
        f'<w:r xmlns:w="{W}" xmlns:r="{R}" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">'
        f'<mc:AlternateContent><mc:Choice Requires="wps"><w:drawing>{box}</w:drawing></mc:Choice>'
        f"<mc:Fallback><w:pict>{box}</w:pict></mc:Fallback></mc:AlternateContent></w:r>"))
    assert certificate_text(word_bytes(doc), "certificate.docx").splitlines()[4:6] == [
        f"{CERTIFICATE[4]} (view) | {B1}", f"Date of issue: 15/03/2024 (view) | {B2}"]


def test_a_certificates_clickable_verify_alone_on_its_line_is_its_link():
    """One certificate whose link is a clickable 'Verify' or 'View certificate' alone on its line (in the file's
    body, a text box or a PDF): that is its link, as a printed 'Verify at: ...' is."""
    expected = [f"{CERTIFICATE_LINE} | {B1}"]
    assert lines_of(word(*CERTIFICATE, [("Verify", B1)]), "certificate.docx") == expected
    assert lines_of(text_box_word(*CERTIFICATE, [("View certificate", B1)]), "certificate.docx") == expected
    pdf = pdf_list(*[(line, "") for line in CERTIFICATE], ([("View certificate", B1)], ""))
    assert lines_of(pdf, "certificate.pdf") == expected


# ------------------------------------------------------------------ clickable text in a PDF
def test_a_pdf_lists_clickable_names_with_their_dates_on_the_right_give_their_links():
    pdf = pdf_list(([(CKAD, B1), " | The Linux Foundation"], "2024"),
                   ([(AWS, B2), " | Amazon Web Services"], "Mar 2025 – Mar 2028"),
                   ([CSM, " | Scrum Alliance"], "Feb 2020"))
    assert lines_of(pdf, "list.pdf") == [f"{CKAD} | The Linux Foundation | 2024 | {B1}",
                                         f"{AWS} | Amazon Web Services | Mar 2025 - Mar 2028 | {B2}",
                                         f"{CSM} | Scrum Alliance | Feb 2020"]


def test_a_pdf_tables_clickable_names_give_each_rows_link_also_a_name_that_wraps_in_its_cell():
    """A table saved as PDF (lines around its cells), its names clickable; a long name goes on to a second line in its
    cell, with a link annotation on each line: each row keeps its whole name, its issuer and dates, and its link
    once."""
    pdf = FPDF()
    pdf.add_font("Inter", "", str(FONTS / "Inter-Regular.ttf"))
    pdf.add_page()
    pdf.set_font("Inter", "", 10)
    pdf.cell(0, 9, "My certifications", new_x="LMARGIN", new_y="NEXT")
    with pdf.table(col_widths=(5, 4, 2, 2), first_row_as_headings=False) as table:
        for cells in (("Certification", "Issuer", "Issue Date", "Expiration Date"),
                      ((CKAD, B1), "The Linux Foundation", "Jan 10, 2025", "Jan 10, 2028"),
                      ((AWS, B2), "Amazon Web Services", "Mar 15, 2025", ""),
                      (CSM, "Scrum Alliance", "Feb 1, 2020", "")):
            row = table.row()
            for cell in cells:
                text, address = cell if isinstance(cell, tuple) else (cell, None)
                row.cell(text, link=address)
    data = bytes(pdf.output())
    assert certificate_text(data, "table.pdf").count(B1) == 1
    assert lines_of(data, "table.pdf") == [f"{CKAD} | The Linux Foundation | Jan 2025 - Jan 2028 | {B1}",
                                           f"{AWS} | Amazon Web Services | Mar 2025 | {B2}",
                                           f"{CSM} | Scrum Alliance | Feb 2020"]


def test_a_pdfs_clickable_label_word_is_read_as_its_address():
    pdf = pdf_list(([f"{CKAD} | The Linux Foundation | 2024 | ", ("Link", B1)], ""),
                   ([f"{CSM} | Scrum Alliance | ", ("Show credential", B2)], "Feb 2020"))
    assert lines_of(pdf, "list.pdf") == [f"{CKAD} | The Linux Foundation | 2024 | {B1}",
                                         f"{CSM} | Scrum Alliance | Feb 2020 | {B2}"]


def test_a_pdfs_issuer_page_is_no_link_and_a_cards_one_link_over_its_lines_is_its_link():
    """In a PDF, an issuer linked to its home page or its LinkedIn page (in a table under its header row) gives no
    link. A badge's card with one link over its name and issuer, or over its dates too, has the address after the
    issuer's line or the dates' line: it is still that certification's link, and its issuer and dates stay."""
    table = pdf_table(("Certification", "Issuer", "Year"), (CKAD, ("The Linux Foundation", LF_HOME), "2024"),
                      (CSM, ("Scrum Alliance", SA_PAGE), "2020"))
    assert lines_of(table, "table.pdf") == [f"{CKAD} | The Linux Foundation | 2024", f"{CSM} | Scrum Alliance | 2020"]
    card = [CKAD, "The Linux Foundation", "Issued Jan 2025 · Expires Jan 2027"]
    expected = [f"{CKAD} | The Linux Foundation | Jan 2025 - Jan 2027 | {B2}"]
    two = pdf_list(("Badges", ""), ([(card[0], B2)], ""), ([(card[1], B2)], ""), (card[2], ""))
    assert lines_of(two, "cards.pdf") == expected
    three = pdf_list(("Badges", ""), ([(card[0], B2)], ""), ([(card[1], B2)], ""), ([(card[2], B2)], ""))
    assert lines_of(three, "cards.pdf") == expected


def test_a_long_pdf_rows_printed_link_stays_its_link_far_after_a_clickable_name():
    """A long row whose clickable name opens a course's page prints its badge's link more than 64 letters after the
    name: the printed link is its link, as a row that shows its link keeps it."""
    course = "https://learn.contoso.example/courses/az-305"
    name = "Microsoft Certified: Azure Solutions Architect Expert"
    rest = " | Microsoft Corporation Worldwide Learning and Certification Programs | Mar 2024 - Mar 2026 | "
    assert lines_of(pdf_list(([(name, course), rest, B2], ""), width=1200), "list.pdf") == [f"{name}{rest}{B2}"]


def test_a_certificates_name_linked_to_a_course_page_gives_no_link():
    """One certificate whose clickable name opens the course's page, not this certificate's: no link, as a printed
    general page is none."""
    course = "https://www.fabrikam.example/courses/cloud-security"
    pdf = pdf_list(*[([(line, course)] if line == CERTIFICATE[4] else line, "") for line in CERTIFICATE])
    assert lines_of(pdf, "certificate.pdf") == [CERTIFICATE_LINE]


# ------------------------------------------------------------------ through the app
def test_the_upload_adds_each_line_with_its_link_save_keeps_it_and_a_new_resume_prints_credential(client):
    """Upload certificates with a Word file of clickable names: each line the box gets ends with its link; Save
    certifications keeps each link; a new resume prints an underlined Credential that opens it."""
    resume_id = taylor(client)
    data = answer(client, resume_id, [("certifications.docx", word("My certifications", *NAMES[:2]))])
    assert data["lines"] == NAMES_LINES[:2] and data["notes"] == []
    saved = client.put(f"/api/resumes/{resume_id}/certifications", json={"text": "\n".join(data["lines"])})
    assert saved.status_code == 200, saved.text
    assert [(c["name"], c["url"]) for c in stored(client, resume_id)] == [(CKAD, B1), (CSM, B2)]
    run = tailor(client, profile_id=resume_id).json()
    assert [(c["name"], c["url"]) for c in run["resume"]["certifications"]][:2] == [(CKAD, B1), (CSM, B2)]
    pdf = client.get(f"/api/runs/{run['run_id']}/resume.pdf").content
    # the new design: a link over each name on the Certifications line
    linked = [("".join(text.split()), uri) for text, uri, *_edges in verify_links(pdf)][:2]
    assert linked == [("".join(CKAD.split()), B1), ("".join(CSM.split()), B2)]


def test_a_pdf_upload_through_the_app_adds_each_line_with_its_link(client):
    pdf = pdf_list(([(CKAD, B1), " | The Linux Foundation"], "2024"), ([CSM, " | Scrum Alliance | ", ("Link", B2)], ""))
    data = answer(client, taylor(client), [("list.pdf", pdf)])
    assert data["lines"] == [f"{CKAD} | The Linux Foundation | 2024 | {B1}", f"{CSM} | Scrum Alliance | {B2}"]


@pytest.fixture
def model_reader(client):
    client.app.state.db.set_settings({"parser_model": DEMO})
    return client


def rows(*certs: tuple[str, str, str, str, str]) -> list[dict]:
    return [dict(zip(("name", "issuer", "year", "expires", "url"), cert)) for cert in certs]


def test_the_model_reader_keeps_a_link_the_file_shows_and_the_rules_add_the_ones_it_leaves_out(model_reader):
    """With a model reading the files: a link it gives that the file shows on the row's own line (a clickable name's
    address) or alone under it is kept; a link it leaves out, or one the file does not show there (under LinkedIn's
    lines), is the one the rules read for that certification."""
    client = model_reader
    resume_id = taylor(client)
    names = word("My certifications", *NAMES[:2])
    ckad, csm = (CKAD, "The Linux Foundation", "2024", ""), (CSM, "Scrum Alliance", "Feb 2020", "")
    Answer(client, rows=rows((*ckad, B1), (*csm, "")))
    assert answer(client, resume_id, [("names.docx", names)])["lines"] == NAMES_LINES[:2]
    Answer(client, rows=rows((*ckad, B2), (*csm, B2)))
    assert answer(client, resume_id, [("names.docx", names)])["lines"] == NAMES_LINES[:2]  # never another row's
    Answer(client, rows=rows((*ckad, B1), (*csm, B2), (AWS, "Amazon Web Services", "Mar 2025", "Mar 2028", ""),
                             (PMP, "Project Management Institute", "2021", "", "")))
    data = answer(client, resume_id, [("under.docx", word(*UNDER))])
    assert data["lines"] == UNDER_LINES and data["method"] == f"model:{DEMO}"
    Answer(client, rows=rows((AWS, "Amazon Web Services (AWS)", "Mar 2025", "Mar 2028", B1),
                             (CKA, "Contoso Academy", "Jan 2023", "Jan 2026", ""), (PMP, "", "Feb 2021", "", B6)))
    assert answer(client, resume_id, [("linkedin.docx", word(*LINKEDIN))])["lines"] == LINKEDIN_LINES


def test_the_model_readers_shown_keeps_a_link_the_file_shows_and_drops_one_it_does_not():
    """_shown itself (the test above cannot tell it from the rules' links, which _with_links puts back): the model's
    link that the file shows on the row's own line is kept, one the file does not show there is left out."""
    text = certificate_text(word("My certifications", *NAMES[:2]), "names.docx")
    answered = [Certification(name=CKAD, issuer="The Linux Foundation", year="2024", url=B1),
                Certification(name=CSM, issuer="Scrum Alliance", year="Feb 2020", url=B3)]
    assert [row.url for row in _shown(answered, text, "Taylor Quinn")] == [B1, ""]


def test_the_model_reader_keeps_only_a_link_a_certificate_prints_not_another_clickable_texts(model_reader):
    """One certificate: a footer's clickable 'Visit our site' (its address added at the end of its line) is never the
    certificate's link, even when the model gives it; a link the certificate prints alone on a line, which the rules
    do not read, is kept."""
    client = model_reader
    resume_id = taylor(client)
    site = "https://fabrikam.example.com/courses"
    footer = pdf_list(*[(line, "") for line in CERTIFICATE], ([("Visit our site", site)], ""))
    Answer(client, rows=rows((CERTIFICATE[4], "Fabrikam Training Institute", "15/03/2024", "", site)))
    assert answer(client, resume_id, [("certificate.pdf", footer)])["lines"] == [CERTIFICATE_LINE]
    printed = pdf_list(*[(line, "") for line in CERTIFICATE], (B1, ""))
    Answer(client, rows=rows((CERTIFICATE[4], "Fabrikam Training Institute", "15/03/2024", "", B1)))
    assert answer(client, resume_id, [("certificate.pdf", printed)])["lines"] == [f"{CERTIFICATE_LINE} | {B1}"]


def test_the_model_reader_never_gives_an_issuers_page_as_a_link(model_reader):
    """LinkedIn's section pasted into Word, read by a model that leaves the links out, or that gives the company pages
    it finds: each row gets its badge, as the rules read it."""
    client = model_reader
    resume_id = taylor(client)
    ckad, csm = (CKAD, "The Linux Foundation", "Jan 2024", "Jan 2027"), (CSM, "Scrum Alliance", "Feb 2020", "")
    for ckad_url, csm_url in (("", ""), (LF_PAGE, SA_PAGE)):
        Answer(client, rows=rows((*ckad, ckad_url), (*csm, csm_url)))
        assert answer(client, resume_id, [("linkedin.docx", linkedin_pasted())])["lines"] == LINKEDIN_PASTED_LINES


def test_an_upload_adds_the_files_links_to_lines_already_in_the_box(client):
    """The owner's case: the box holds the certifications without their links (saved after an upload that did not
    read them). The same Word file uploaded again adds no line; each box line without a link gets the file's link (the
    page adds it at the end of that line), and Save keeps it. A line with its own link, or a link on the line under
    it, keeps that one."""
    resume_id = taylor(client)
    box = (f"{CKAD} | The Linux Foundation | 2024\n{CSM} | Scrum Alliance | Feb 2020 | {B6}\n"
           f"{AWS} | Amazon Web Services | Mar 2025 - Mar 2028\n{B5}")
    data = answer(client, resume_id, [("names.docx", word("My certifications", *NAMES[:3]))], text=box)
    assert data["lines"] == [] and data["notes"] == []
    assert data["links"] == [{"line": f"{CKAD} | The Linux Foundation | 2024", "url": B1}]
    assert data["summary"] == ("Read 3 certifications from 1 file. 2 were already in the box. Added 1 link to a line "
                               "already in the box. Check them, then click Save certifications.")
    filled = box.replace(data["links"][0]["line"], f"{data['links'][0]['line']} | {B1}")
    saved = client.put(f"/api/resumes/{resume_id}/certifications", json={"text": filled})
    assert saved.status_code == 200, saved.text
    assert [(cert["name"], cert["url"]) for cert in stored(client, resume_id)] == [(CKAD, B1), (CSM, B6), (AWS, B5)]
    again = answer(client, resume_id, [("names.docx", word("My certifications", *NAMES[:3]))], text=filled)
    assert again["links"] == [] and again["notes"] == ["names.docx: already in the box."]


# ------------------------------------------------------------------ guards
def test_mailto_and_javascript_links_are_never_read():
    mail = "mailto:taylor@example.com"
    data = word([(CKAD, "javascript:alert(1)"), " | The Linux Foundation | 2024 | ", ("Verify", mail)],
                [(CSM, mail), " | Scrum Alliance | 2020"],
                [Field(AWS, ' HYPERLINK "javascript:alert(1)" '), " | Amazon Web Services | 2025"])
    text = certificate_text(data, "list.docx")
    assert "javascript" not in text and "mailto" not in text
    assert text.splitlines() == [f"{CKAD} | The Linux Foundation | 2024 | Verify", f"{CSM} | Scrum Alliance | 2020",
                                 f"{AWS} | Amazon Web Services | 2025"]
    assert [cert.url for cert in read_certificate_text(text, "Taylor Quinn")] == ["", "", ""]
    pdf = pdf_list(([(CKAD, "javascript:alert(1)"), " | The Linux Foundation"], "2024"),
                   ([(CSM, mail), " | Scrum Alliance"], "2020"))
    assert lines_of(pdf, "list.pdf") == [f"{CKAD} | The Linux Foundation | 2024", f"{CSM} | Scrum Alliance | 2020"]


@pytest.mark.parametrize("address", ['https://www.credly.com/badges/"onmouseover', "https://localhost/badge/1",
                                     "data:text/html,<b>x</b>", f"{B1} copy", "file:///C:/badges/ckad.pdf",
                                     "https://www.credly.com/badges/1/" + "x" * 300])
def test_an_address_the_files_could_not_open_or_save_is_never_kept(address):
    """Another scheme, a quote, a space, no host name a browser opens, or longer than a saved link can be (300
    characters): no link, and the line reads as without one."""
    data = word([(CKAD, address), " | The Linux Foundation | 2024"],
                [f"{CSM} | Scrum Alliance | 2020 | ", ("Link", address)],
                [Field(AWS, f' HYPERLINK "{address}" '), " | Amazon Web Services | 2025"])
    found = read_certificate_text(certificate_text(data, "list.docx"), "Taylor Quinn")
    assert [(cert.name, cert.year, cert.url) for cert in found] == [(CKAD, "2024", ""), (CSM, "2020", ""),
                                                                    (AWS, "2025", "")]
    pdf = pdf_list(([(CKAD, address), " | The Linux Foundation"], "2024"))
    assert lines_of(pdf, "list.pdf") == [f"{CKAD} | The Linux Foundation | 2024"]


def test_one_link_per_certification_and_a_shared_link_as_the_box_keeps_it():
    """A line with a clickable name and a clickable 'Verify' keeps the Verify one; a line that shows its link keeps it
    (a clickable name adds no second one); two names linked to the same address both keep it, as the box keeps a link
    typed on two lines; a clickable issuer merged down a table's column gives its link to its first row only."""
    data = word([(CKAD, B5), " | The Linux Foundation | 2024 | ", ("Verify", B1)],
                [(CSM, B6), f" | Scrum Alliance | 2020 | {B2}"],
                [(AWS, B3), " | Amazon Web Services | 2025"],
                [(PMP, B3), " | Project Management Institute | 2021"])
    assert lines_of(data, "list.docx") == [f"{CKAD} | The Linux Foundation | 2024 | {B1}",
                                           f"{CSM} | Scrum Alliance | 2020 | {B2}",
                                           f"{AWS} | Amazon Web Services | 2025 | {B3}",
                                           f"{PMP} | Project Management Institute | 2021 | {B3}"]
    doc = Document()
    table = doc.add_table(rows=3, cols=3)
    for cells, row in zip([["Certification", "Issuer", "Year"], [CKAD, "", "2024"], [CKA, "", "2023"]], table.rows):
        for text, cell in zip(cells, row.cells):
            cell.text = text
    issuer = table.cell(1, 1).merge(table.cell(2, 1))
    issuer.text = ""
    hyperlink(issuer.paragraphs[0], "The Linux Foundation", B4)
    assert lines_of(word_bytes(doc), "table.docx") == [f"{CKAD} | The Linux Foundation | 2024 | {B4}",
                                                       f"{CKA} | The Linux Foundation | 2023"]


def test_a_shared_link_is_kept_across_files_and_the_box_as_the_box_keeps_it(client):
    """A link on two lines (the person's own Credly page, typed at the end of each line, or two names linked to it)
    stays on each line, across files and next to a box line that has it, as the box and Save keep it."""
    resume_id = taylor(client)
    first, second = word([(CKAD, B1), " | The Linux Foundation | 2024"]), word([(CSM, B1), " | Scrum Alliance | 2020"])
    data = answer(client, resume_id, [("first.docx", first), ("second.docx", second)])
    assert data["lines"] == [f"{CKAD} | The Linux Foundation | 2024 | {B1}", f"{CSM} | Scrum Alliance | 2020 | {B1}"]
    boxed = answer(client, resume_id, [("second.docx", second)], text=f"{AWS} | Amazon Web Services | 2025 | {B1}")
    assert boxed["lines"] == [f"{CSM} | Scrum Alliance | 2020 | {B1}"]
    text = f"{CKAD} | The Linux Foundation | 2024 | {SHARED}\n{CSM} | Scrum Alliance | 2020 | {SHARED}"
    assert answer(client, resume_id, [("list.txt", text.encode())])["lines"] == text.splitlines()
    assert client.put(f"/api/resumes/{resume_id}/certifications", json={"text": text}).status_code == 200


RESUME_WORD_TEXT = ("Taylor Quinn\nAustin, TX | taylor@example.com | https://linkedin.com/in/taylorquinn | "
                    "https://taylorquinn.dev\nEXPERIENCE\nSoftware Engineer, Northwind Labs, 2020 - 2024\n"
                    "- Open-sourced the deploy CLI on GitHub, now used by 12 teams.\nCERTIFICATIONS\n"
                    f"{CSM} | Scrum Alliance | 2020 | Link\n{CKA} | 2023 |")
RESUME_PDF_TEXT = ("Taylor Quinn\nAustin, TX | taylor@example.com | https://linkedin.com/in/taylorquinn | "
                   "https://taylorquinn.dev\n- Open-sourced the deploy CLI on GitHub, now used by 12 teams.\n"
                   f"{CSM} | Scrum Alliance | 2020 | Link")


def resume_word() -> bytes:
    doc = Document()
    contact = ["Austin, TX | taylor@example.com | ", ("LinkedIn", "https://linkedin.com/in/taylorquinn"), " | ",
               ("Portfolio", "https://taylorquinn.dev")]
    for pieces in ("Taylor Quinn", contact,
                   "EXPERIENCE", "Software Engineer, Northwind Labs, 2020 - 2024",
                   ["- Open-sourced the deploy CLI on ", ("GitHub", "https://github.com/northwind/deploy-cli"),
                    ", now used by 12 teams."], "CERTIFICATIONS",
                   [(CSM, B1), " | Scrum Alliance | 2020 | ", ("Link", B2)],
                   [f"{CKA} | 2023 | ", Field("Verify", f' HYPERLINK "{B3}" ')]):
        add_pieces(doc.add_paragraph(), pieces)
    return word_bytes(doc)


def resume_pdf() -> bytes:
    pdf = FPDF(unit="pt")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    y = 60.0
    for pieces in ([("Taylor Quinn", "")],
                   [("Austin, TX | taylor@example.com | ", ""), ("LinkedIn", "https://linkedin.com/in/taylorquinn"),
                    (" | ", ""), ("Portfolio", "https://taylorquinn.dev")],
                   [("- Open-sourced the deploy CLI on ", ""), ("GitHub", "https://github.com/northwind/deploy-cli"),
                    (", now used by 12 teams.", "")],
                   [(CSM, B1), (" | Scrum Alliance | 2020 | ", ""), ("Link", B2)]):
        x = 50.0
        for text, url in pieces:
            pdf.text(x, y, text)
            if url:
                pdf.link(x, y - 9, pdf.get_string_width(text), 12, url)
            x += pdf.get_string_width(text)
        y += 16
    return bytes(pdf.output())


def test_a_resume_upload_reads_exactly_as_before():
    """The resume upload reader (extract_text) is unchanged: a clickable name, a clickable 'Link' and a field code
    read as at d35e0f1, in a Word file and a PDF."""
    assert extract_text(resume_word(), "resume.docx") == RESUME_WORD_TEXT
    assert extract_text(resume_pdf(), "resume.pdf") == RESUME_PDF_TEXT


def test_linkedin_and_portfolio_words_read_as_before_in_a_certificate_upload():
    """A whole resume uploaded as a certificate file: its contact line's LinkedIn and Portfolio words are their
    addresses and a sentence's linked word stays a word with nothing added, as before; only its certifications' links
    are new."""
    assert certificate_text(resume_word(), "resume.docx").splitlines() == [
        *RESUME_WORD_TEXT.splitlines()[:-2], f"{CSM} | Scrum Alliance | 2020 | {B2}", f"{CKA} | 2023 | {B3}"]
    assert certificate_text(resume_pdf(), "resume.pdf").splitlines() == [
        *RESUME_PDF_TEXT.splitlines()[:-1], f"{CSM} | Scrum Alliance | 2020 | {B2}"]


def test_a_word_field_that_is_no_link_reads_as_before():
    """A Word field that is no HYPERLINK (a date, a page number): in a text box its text is read, in the file's body
    python-docx leaves it out, with or without a link on its line, as before."""
    date = Field("15/03/2024", ' DATE \\@ "dd/MM/yyyy" ')
    boxed = text_box_word("This is to certify that", "Taylor Quinn", "has successfully completed",
                          "Contoso Cloud Security Fundamentals", ["Date of issue: ", date],
                          "Fabrikam Training Institute")
    assert certificate_text(boxed, "certificate.docx").splitlines()[4] == "Date of issue: 15/03/2024"
    body = word([f"{CSM} | Scrum Alliance | ", date, " | ", ("Verify", B1)], [f"{CKA} | ", date])
    assert certificate_text(body, "list.docx").splitlines() == [f"{CSM} | Scrum Alliance |  | {B1}", f"{CKA} |"]


def test_the_box_reads_typed_text_as_before():
    text = "\n".join(UNDER)
    assert [box_line(cert) for cert in read_certification_list(text)] == UNDER_LINES


# ------------------------------------------------------------------ quick on crafted files
def test_a_crafted_word_file_with_many_links_is_read_quickly():
    """Thousands of links on one line and on many lines, field codes opened and never closed, and a long field code:
    each link is looked at once, and only so many in one file, so the file reads in about the time of its text."""
    doc = Document()
    many = doc.add_paragraph(f"{CKAD} | The Linux Foundation | 2024 ")
    rid = many.part.relate_to(B1, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)

    def append(paragraph, inner: str) -> None:
        for child in list(parse_xml(f'<w:p xmlns:w="{W}" xmlns:r="{R}">{inner}</w:p>')):
            paragraph._p.append(child)

    append(many, f'<w:hyperlink r:id="{rid}"><w:r><w:t>View</w:t></w:r></w:hyperlink>' * 12_000)
    append(many, f'<w:hyperlink r:id="{rid}"><w:r><w:t>Contoso Analyst</w:t></w:r></w:hyperlink>' * 12_000)
    append(doc.add_paragraph(), (f'<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText> HYPERLINK "{B2}" '
                                 '</w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r>'
                                 "<w:r><w:t>x</w:t></w:r>") * 6_000)
    add_field(doc.add_paragraph(), Field(CSM, ' HYPERLINK "' + "x" * 2_000_000 + '" ', simple=False))
    for _ in range(2_000):
        add_pieces(doc.add_paragraph(), [(AWS, B3), " | Amazon Web Services | 2025"])
    data = word_bytes(doc)
    started = time.perf_counter()
    text = certificate_text(data, "crafted.docx")
    read_certificate_text(text, "Taylor Quinn")
    assert time.perf_counter() - started < SECONDS * 2


def test_a_crafted_word_paragraph_of_many_texts_is_read_quickly():
    """One paragraph with a link and 80,000 texts in one run (65 KB zipped, under every limit): each piece's texts are
    joined once, so it reads in about the time of its text."""
    doc = Document()
    paragraph = doc.add_paragraph()
    hyperlink(paragraph, "Verify", B1)
    for child in parse_xml(f'<w:p xmlns:w="{W}"><w:r>' + f"<w:t>{'x' * 100}</w:t>" * 80_000 + "</w:r></w:p>"):
        paragraph._p.append(child)
    data = word_bytes(doc)
    started = time.perf_counter()
    certificate_text(data, "crafted.docx")
    assert time.perf_counter() - started < SECONDS * 2


def test_a_crafted_pdf_page_with_many_links_is_read_quickly():
    """200 links over names of 150 letters on one line that also holds 80,000 letters drawn over one another: each
    looks only at the letters next to it and at its line's end, as a link word does (tests/test_link_speed.py)."""
    chars = [_letter("x", 170_000 + (index % 4_000) * 0.01) for index in range(80_000)]  # after the links
    links = []
    for index in range(200):
        x = 20.0 + index * 800.0
        chars += [_letter("a", x + offset * 5.0) for offset in range(150)]
        links.append({"uri": f"{BADGE}{index}", "x0": x, "x1": x + 750.0, "top": 100.0, "bottom": 110.0})
    started = time.perf_counter()
    page = linked_page(_Page(chars, links), certificate=True)
    assert time.perf_counter() - started < SECONDS * 1.5
    assert sum("https://" in char["text"] for char in page.chars) == 1  # one address at the line's end
    pdf = FPDF(unit="pt")
    pdf.add_page()
    pdf.set_font("Helvetica", size=6)
    for row in range(60):
        for column in range(5):
            pdf.set_xy(20 + column * 110, 20 + row * 12)
            pdf.cell(w=100, h=10, text=f"Contoso Certified Analyst {row}-{column}")
            pdf.link(20 + column * 110, 20 + row * 12, 100, 10, f"{BADGE}{row}{column}")
    started = time.perf_counter()
    text = certificate_text(bytes(pdf.output()), "crafted.pdf")
    read_certificate_text(text, "Taylor Quinn")
    assert time.perf_counter() - started < SECONDS * 1.5


def test_an_empty_page_or_a_page_whose_links_cannot_be_read_is_read_as_text():
    class Broken:
        chars = ()

        @property
        def hyperlinks(self):
            raise ValueError("an annotation that cannot be read")

    page = Broken()
    assert linked_page(page, certificate=True) is page
    empty = _Page([], [{"uri": B1, "x0": 0.0, "x1": 10.0, "top": 100.0, "bottom": 110.0}])
    assert linked_page(empty, certificate=True).chars == []


# ------------------------------------------------------------------ the second review
CKAD_ROW = f"{CKAD} | The Linux Foundation | 2024"
CSM_ROW = f"{CSM} | Scrum Alliance | 2020"
AWS_ROW = f"{AWS} | Amazon Web Services | 2025"


@pytest.mark.parametrize("row", [f"Earned Value Professional (EVP) | AACE International | 2024 | {B2}",
                                 f"Issued Mar 2024 | AWS Certified Cloud Practitioner | Amazon Web Services | {B2}",
                                 f"Earned Jan 2024: {ANALYST} | {B2}",
                                 f"Obtained Mar 2023 – Fabrikam Certified Network Associate | {B2}"])
@pytest.mark.parametrize("kind", ["txt", "docx"])
def test_a_row_that_starts_as_linkedins_dates_line_never_gives_its_link_to_the_row_above(row, kind):
    """Only LinkedIn's dates line itself ('Issued Jan 2025 · Expires Jan 2027') ending with a link gives that link to
    the certification above it. A row whose name starts as that line does, or whose dates come first, keeps its link
    with it (or loses it with itself), never on the row above."""
    data = (f"My certifications\n{CSM_ROW}\n{row}".encode() if kind == "txt"
            else word("My certifications", CSM_ROW, row))
    got = lines_of(data, f"list.{kind}")
    assert got[0] == CSM_ROW, got


@pytest.mark.parametrize("dates", ["Issued Jan 2025 · Expires Jan 2027", "Issued Jan 2025 · No Expiration Date"])
def test_linkedins_dates_line_ending_with_a_link_still_gives_it_to_the_name_above(dates):
    data = "\n".join(["My certifications", CKAD, "The Linux Foundation", f"{dates} | {B1}"]).encode()
    [line] = lines_of(data, "list.txt")
    assert line.startswith(f"{CKAD} | The Linux Foundation | Jan 2025") and line.endswith(f" | {B1}")


@pytest.mark.parametrize("heading", ["My certifications", "Taylor Quinn – Certifications", "Badges", "Taylor Quinn",
                                     "Certificate List", "Achievements", "Training & Certification",
                                     "Taylor Quinn | Certifications", "Taylor Quinn, PMP"])
def test_links_written_above_each_name_under_a_heading_go_to_no_other_certification(client, heading):
    """A list that writes each link over its certification, under a heading or the person's name: whose each link is
    cannot be told, so no certification gets the next one's badge. The same list with each link under its
    certification keeps them."""
    resume_id = taylor(client)
    above = answer(client, resume_id, [("list.docx", word(heading, B1, CKAD_ROW, B2, CSM_ROW, B3, AWS_ROW))])
    assert above["lines"] == [CKAD_ROW, CSM_ROW, AWS_ROW]
    under = answer(client, resume_id, [("list.docx", word(heading, CKAD_ROW, B1, CSM_ROW, B2, AWS_ROW))])
    assert under["lines"] == [f"{CKAD_ROW} | {B1}", f"{CSM_ROW} | {B2}", AWS_ROW]


def test_a_list_of_names_with_each_link_under_it_keeps_them_when_its_last_has_none():
    assert lines_of(word(CKAD, B1, CSM, B2, AWS), "list.docx") == [f"{CKAD} | {B1}", f"{CSM} | {B2}", AWS]


@pytest.mark.parametrize("skills", ["Skills: Python · Go · SQL · Docker", "Skills: Python | Go | SQL",
                                    "Skills: Python / Go / SQL", "Skills: Python"])
def test_a_resumes_own_skills_line_still_ends_its_certifications(client, skills):
    """A resume's 'Skills:' line under its last certification's dates ends the Certifications section, whatever parts
    its skills, so the lines after it are never read as certifications. LinkedIn's skills line in a list of
    certifications is left out (test_linkedins_skills_line_under_a_certification_ends_nothing)."""
    resume = word("Taylor Quinn", "Austin, TX | taylor@example.com | (555) 010-2030", "EXPERIENCE",
                  "Northwind Labs | Senior Backend Engineer   Mar 2022 – Present", "• Built the payment API in Go.",
                  "CERTIFICATIONS", AWS, "Issued Mar 2025 · Expires Mar 2028", skills,
                  "Languages: English (native) · Spanish (fluent)", "Tools: Docker · Terraform · Kubernetes")
    data = answer(client, taylor(client), [("resume.docx", resume)])
    assert data["lines"] == [f"{AWS} | Mar 2025 - Mar 2028"]


@pytest.mark.parametrize("cut", ["https://www.credly.com/badges/00000000-...", "www.credly.com/badges/00000000...",
                                 "credly.com/badges/0000...", "https://www.credly.com/badges/00000000-…"])
def test_a_clickable_address_cut_short_gives_its_whole_link(cut):
    """The clickable text is the address shown cut short ('...' or '…'): its whole target is the link, alone under a
    row or at its end, never the cut text."""
    data = word("My certifications", AWS_ROW, [(cut, B1)], [f"{CKAD_ROW} | ", (cut, B2)])
    assert lines_of(data, "list.docx") == [f"{AWS_ROW} | {B1}", f"{CKAD_ROW} | {B2}"]


def test_a_box_line_whose_link_save_refuses_gets_no_second_link(client):
    """The box line ends with a link Save refuses (a space in it): the upload gives that line no link of its own, so
    the refused address is never kept as the line's issuer. The person fixes or removes it, as Save's note says."""
    box = f"{CKAD} | 2024 | https://www.credly.com/badges/ckad copy\n{CSM} | Scrum Alliance | Feb 2020"
    data = answer(client, taylor(client), [("names.docx", word("My certifications", *NAMES[:2]))], text=box)
    assert data["links"] == [{"line": f"{CSM} | Scrum Alliance | Feb 2020", "url": B2}]


def test_a_link_longer_than_save_takes_is_never_given(client):
    """A file that prints a link of more than 300 characters: the line comes without it, as Save would refuse it."""
    long = f"{B1}/" + "a" * 280
    file = f"{CKAD_ROW} | {long}".encode()
    resume_id = taylor(client)
    assert answer(client, resume_id, [("list.txt", file)])["lines"] == [CKAD_ROW]
    assert answer(client, resume_id, [("list.txt", file)], text=CKAD_ROW)["links"] == []


def test_an_abbreviation_alone_in_the_box_gets_its_files_link(client):
    """'CKAD', 'PMP' or 'CKA' alone in the box gets the link of its full name in the file, also when the issuer is
    written another way ('PMI' for Project Management Institute, 'CNCF' where the badge says The Linux Foundation)."""
    resume_id = taylor(client)
    box = "CKAD | The Linux Foundation | 2024\nPMP | PMI | 2021\nCKA | CNCF | 2023"
    file = word("My certifications", [(CKAD, B1), " | Linux Foundation | 2024"],
                [(PMP, B4), " | Project Management Institute | 2021"], [(CKA, B5), " | The Linux Foundation | 2023"])
    assert answer(client, resume_id, [("list.docx", file)], text=box)["links"] == [
        {"line": "CKAD | The Linux Foundation | 2024", "url": B1}, {"line": "PMP | PMI | 2021", "url": B4},
        {"line": "CKA | CNCF | 2023", "url": B5}]


def test_a_link_goes_only_to_its_own_certifications_line(client):
    """The Safety certification's line has a link Save refuses, so it gets no other; its badge never goes to another
    line that only shares its abbreviation ('CSP | Scrum Alliance')."""
    safety = "Certified Safety Professional (CSP)"
    refused = "https://www.credly.com/badges/csp copy"
    box = f"{safety} | Fabrikam Safety Board | 2023 | {refused}\nCSP | Scrum Alliance | 2022"
    file = word("My certifications", [(safety, B2), " | Fabrikam Safety Board | 2023"])
    assert answer(client, taylor(client), [("safety.docx", file)], text=box)["links"] == []


def test_a_name_before_a_cut_address_in_one_clickable_text_never_gives_its_link_to_the_row_above():
    data = word("My certifications", AWS_ROW, [(f"{ANALYST} – https://www.credly.com/badges/00000000-…", B2)])
    assert not any(line.startswith(AWS) and B2 in line for line in lines_of(data, "list.docx"))


@pytest.mark.parametrize("target", ["mailto:taylor@example.com", "javascript:alert(1)", LF_PAGE,
                                    "https://www.credly.com/", f"{B1}/" + "a" * 300])
def test_a_cut_address_whose_target_is_no_certifications_link_gives_no_link(target):
    """A cut address that opens an email, a script, a LinkedIn page, a site's home page or a link longer than Save
    takes: no link at all, never the cut text."""
    cut = "https://www.credly.com/badges/00000000-..."
    data = word("My certifications", AWS_ROW, [(cut, target)], [f"{CKAD_ROW} | ", (cut, target)])
    assert lines_of(data, "list.docx") == [AWS_ROW, CKAD_ROW]


def test_a_list_whose_first_name_holds_a_list_word_keeps_the_links_under_its_names():
    first = "Google Career Certificates – Data Analytics"
    assert lines_of(word(first, B1, CKAD, B2, CSM), "list.docx") == [f"{first} | {B1}", f"{CKAD} | {B2}", CSM]


def test_a_linkedin_profiles_skills_lines_end_nothing(client):
    """A LinkedIn profile saved as a file has Experience and Education, as a resume does, and a 'Skills: ...' line
    under each certification: every certification is read, with its link, and no skills line is one."""
    profile = ["Taylor Quinn", "Senior Backend Engineer at Northwind Labs", "Austin, Texas, United States",
               "Experience", "Senior Backend Engineer", "Northwind Labs · Full-time",
               "Mar 2022 - Present · 2 yrs 10 mos",
               "Education", "Tailspin University", "Bachelor of Science - BS, Computer Science", "2012 - 2016",
               "Licenses & certifications",
               AWS, "Amazon Web Services (AWS)", "Issued Mar 2025 · Expires Mar 2028", "Credential ID 9QX7B2KLD1E4",
               [("Show credential", B1)], "Skills: Amazon Web Services (AWS) · Cloud Computing",
               CKAD, "The Linux Foundation", "Issued Jan 2025 · Expires Jan 2027", [("Show credential", B2)],
               "Skills: Kubernetes", CSM, "Scrum Alliance", "Issued Feb 2020", [("Show credential", B3)],
               "Skills: Scrum",
               PMP, "Project Management Institute", "Issued Feb 2021"]
    data = answer(client, taylor(client), [("linkedin-profile.docx", word(*profile))])
    assert data["lines"] == [f"{AWS} | Amazon Web Services (AWS) | Mar 2025 - Mar 2028 | {B1}",
                             f"{CKAD} | The Linux Foundation | Jan 2025 - Jan 2027 | {B2}",
                             f"{CSM} | Scrum Alliance | Feb 2020 | {B3}",
                             f"{PMP} | Project Management Institute | Feb 2021"]


@pytest.mark.parametrize("dates", ["Issued Jan 2025 • Expires Jan 2027", "Issued Jan 2025 / Expires Jan 2027",
                                   "Issued Jan 2025 to Jan 2027", "Issued Jan 2025 (No Expiration)",
                                   "Issued Jan 2025 · Does not expire", "Issued Jan 2025 · Expires: Never",
                                   "Issued Jan 2025 · Expires Jan 2027 (Active)",
                                   "Issued Jan 2025 · Credential ID LF-abc123", "Issued Jan 2025 · Lifetime",
                                   "Issued Jan 2025 · Valid for 3 years", "Issued Jan 2025 · ID LF-abc123",
                                   "Issued Jan 2025 · Credential: LF-abc123", "Issued Jan 2025 · Show credential",
                                   "Issued Jan 2025 by The Linux Foundation", "Issued Jan 2025 · The Linux Foundation"])
def test_linkedins_dates_line_with_other_marks_or_words_still_gives_its_link_to_the_name_above(dates):
    data = "\n".join(["My certifications", CKAD, "The Linux Foundation", f"{dates} | {B1}"]).encode()
    [line] = lines_of(data, "list.txt")
    assert line.startswith(f"{CKAD} | The Linux Foundation | Jan 2025") and line.endswith(f" | {B1}")


def test_a_certification_named_as_a_skill_group_after_linkedins_skills_line_is_read():
    """LinkedIn's 'Skills:' line over a certification whose name starts as a resume's group of skills does
    ('Databases: Relational Databases and SQL', a course): left out, so that one and the ones after it are read."""
    course = "Databases: Relational Databases and SQL"
    entries = ["Licenses & certifications", CKAD, "The Linux Foundation", "Issued Jan 2025 · Expires Jan 2027",
               [("Show credential", B1)], "Skills: Kubernetes", course, "Contoso Academy", "Issued Jan 2024",
               [("Show credential", B2)], "Skills: SQL", CSM, "Scrum Alliance", "Issued Feb 2020",
               [("Show credential", B3)], "Skills: Scrum"]
    assert lines_of(word(*entries), "certs.docx") == [
        f"{CKAD} | The Linux Foundation | Jan 2025 - Jan 2027 | {B1}", f"{course} | Contoso Academy | Jan 2024 | {B2}",
        f"{CSM} | Scrum Alliance | Feb 2020 | {B3}"]


@pytest.mark.parametrize("top", [["Taylor Quinn", "https://www.credly.com/users/taylor-quinn"],
                                 ["My certifications", "https://www.linkedin.com/in/taylorquinn"]])
def test_the_persons_own_page_over_a_list_keeps_the_links_under_its_names(top):
    """The person's own Credly or LinkedIn page alone over a list is no certification's link: the links under each
    name stay theirs."""
    data = word(*top, CKAD_ROW, B1, CSM_ROW, B2, AWS_ROW)
    assert lines_of(data, "list.docx") == [f"{CKAD_ROW} | {B1}", f"{CSM_ROW} | {B2}", AWS_ROW]


def test_links_over_each_name_without_a_number_go_to_no_other_certification():
    pages = [f"https://www.freecodecamp.org/certification/taylorquinn/{name}" for name in ("one", "two", "three")]
    data = word(pages[0], CKAD_ROW, pages[1], CSM_ROW, pages[2], AWS_ROW)
    assert lines_of(data, "list.docx") == [CKAD_ROW, CSM_ROW, AWS_ROW]
