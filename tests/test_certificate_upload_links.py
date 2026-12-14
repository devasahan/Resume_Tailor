"""Certificate uploads keep each certification's link (Profile page > Upload certificates): a link on the line under a
certification, also under the lines LinkedIn puts under a name; a clickable name; a clickable word such as 'Link',
'View' or 'Show credential'; in a Word file (a hyperlink, or a HYPERLINK field code) or a PDF (a link annotation), in a
list, a table or a text box. Only a safe web address is read, one link goes to one certification, and the resume
upload reader, the Certifications box, the files and the prompts read as before. Taylor Quinn, every company, date
and link here are invented."""
from __future__ import annotations

import time
from dataclasses import dataclass
from xml.sax.saxutils import escape, quoteattr

import pytest
from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import parse_xml
from fpdf import FPDF

from app.parsing.certificates import box_line, certificate_text, read_certificate_text
from app.parsing.heuristic import read_certification_list
from app.parsing.resume_parser import extract_text, linked_page

from .test_api import tailor
from .test_certificate_upload import DEMO, FONTS, Answer, answer, taylor
from .test_certification_link_fixes import hyperlink, word_bytes
from .test_certification_links import certifications_on, stored, verify_links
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


def pdf_list(*rows) -> bytes:
    """A list saved as PDF: each row (pieces, dates) has its pieces left to right, a piece a text or (text, address)
    with a link annotation over its letters, and its dates on the right."""
    pdf = FPDF(unit="pt")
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
            pdf.text(555 - pdf.get_string_width(dates), y, dates)
        y += 18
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


# ------------------------------------------------------------------ through the app
def test_the_upload_adds_each_line_with_its_link_save_keeps_it_and_a_new_resume_prints_verify(client):
    """Upload certificates with a Word file of clickable names: each line the box gets ends with its link; Save
    certifications keeps each link; a new resume (Certifications section on) prints an underlined Verify that opens
    it."""
    certifications_on(client)
    resume_id = taylor(client)
    data = answer(client, resume_id, [("certifications.docx", word("My certifications", *NAMES[:2]))])
    assert data["lines"] == NAMES_LINES[:2] and data["notes"] == []
    saved = client.put(f"/api/resumes/{resume_id}/certifications", json={"text": "\n".join(data["lines"])})
    assert saved.status_code == 200, saved.text
    assert [(c["name"], c["url"]) for c in stored(client, resume_id)] == [(CKAD, B1), (CSM, B2)]
    run = tailor(client, profile_id=resume_id).json()
    assert [(c["name"], c["url"]) for c in run["resume"]["certifications"]][:2] == [(CKAD, B1), (CSM, B2)]
    pdf = client.get(f"/api/runs/{run['run_id']}/resume.pdf").content
    assert [(text, uri) for text, uri, *_edges in verify_links(pdf)][:2] == [("Verify", B1), ("Verify", B2)]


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


def test_one_link_per_certification_and_one_certification_per_link():
    """A line with a clickable name and a clickable 'Verify' keeps the Verify one; a line that shows its link keeps it
    (a clickable name adds no second one); two names linked to the same address: the first keeps it; a clickable
    issuer merged down a table's column gives its link to its first row only."""
    data = word([(CKAD, B5), " | The Linux Foundation | 2024 | ", ("Verify", B1)],
                [(CSM, B6), f" | Scrum Alliance | 2020 | {B2}"],
                [(AWS, B3), " | Amazon Web Services | 2025"],
                [(PMP, B3), " | Project Management Institute | 2021"])
    assert lines_of(data, "list.docx") == [f"{CKAD} | The Linux Foundation | 2024 | {B1}",
                                           f"{CSM} | Scrum Alliance | 2020 | {B2}",
                                           f"{AWS} | Amazon Web Services | 2025 | {B3}",
                                           f"{PMP} | Project Management Institute | 2021"]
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


def test_a_link_goes_to_one_certification_across_files_and_the_box(client):
    resume_id = taylor(client)
    first, second = word([(CKAD, B1), " | The Linux Foundation | 2024"]), word([(CSM, B1), " | Scrum Alliance | 2020"])
    data = answer(client, resume_id, [("first.docx", first), ("second.docx", second)])
    assert data["lines"] == [f"{CKAD} | The Linux Foundation | 2024 | {B1}", f"{CSM} | Scrum Alliance | 2020"]
    boxed = answer(client, resume_id, [("second.docx", second)], text=f"{AWS} | Amazon Web Services | 2025 | {B1}")
    assert boxed["lines"] == [f"{CSM} | Scrum Alliance | 2020"]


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
