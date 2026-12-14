"""Certificates uploaded on the Profile page fill the Certifications box, so the person does not type them.

Upload certificates (PDF or Word) sends up to 10 files with the box's text. Each file is read on its own: a certificate
(one certification or one course, in the layouts of AWS, Microsoft, Scrum Alliance, PMI, CompTIA, Cisco, Google Cloud,
Oracle, Salesforce, Coursera, edX, LinkedIn Learning, Udemy and Scrum.org), a list (lines or a table, in Word, PDF or
TXT) or a whole resume (only its Certifications section). What is read comes back as lines in the box's own format
('Name | Issuer | Mar 2024 - Mar 2027') for the page to add to the box; nothing is saved until Save certifications. The
reader is Settings > Base-resume reader: a model, or the built-in rules (also when the model fails or the daily cost cap
is reached). Taylor Quinn and every certificate number and date here are invented.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import shutil
import subprocess
import threading
import time
import zipfile
from pathlib import Path

import pytest
from docx import Document
from docx.oxml import parse_xml
from fpdf import FPDF
from PIL import Image, ImageDraw

from app.llm.base import InvalidOutputError, LLMClient, LLMResult, Usage
from app.llm.fake_client import FakeClient
from app.llm.registry import Registry
from app.parsing.heuristic import read_certification_list
from app.render.docx import resume_docx
from app.render.pdf import render_resume_pdf
from app.schemas import (
    Certification,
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

from .test_api import docx_bytes, save_profile
from .test_link_choice import DOM

FONTS = Path(__file__).resolve().parents[1] / "app" / "render" / "fonts"
RESUME = """Taylor Quinn
Denver, CO | taylor@example.com | (555) 010-4477
EXPERIENCE
Northwind Labs | Senior Data Engineer | Remote   Jan 2022 – Present
• Built the order data platform on AWS.
Bluefin Commerce | Data Engineer | Dallas, TX   Jun 2018 – Dec 2021
• Ran the nightly reports.
EDUCATION
Tailspin University | B.S. in Computer Science   2014 – 2018
"""
# The models these tests ask, found by what they are, so no model is named here: the offline demo model, which
# reads a file as the rules do, and a model with a price, in a region the default Settings allow
SPECS = Registry.load().all()
DEMO = next(spec.id for spec in SPECS if spec.provider == "fake" and spec.settings.get("style") == "concise")
PRICED = next(spec for spec in SPECS if spec.provider != "fake" and spec.price_in > 0 and spec.key_env
              and spec.data_region in ("US", "EU", "SG"))


def certificate_pdf(*lines, heading: str = "", landscape: bool = True) -> bytes:
    """A certificate as issuers lay it out: landscape, a big letter-spaced heading, centred lines, in the app's own
    font (Inter, so '–' and '®' print). Two texts in a tuple are two cells side by side on one line, as a certificate
    puts its 'Issue Date' on the left and its 'Expiration Date' on the right."""
    pdf = FPDF(orientation="L" if landscape else "P")
    pdf.add_font("Inter", "", str(FONTS / "Inter-Regular.ttf"))
    pdf.add_font("Inter", "B", str(FONTS / "Inter-Bold.ttf"))
    pdf.add_page()
    if heading:
        pdf.set_font("Inter", "B", 26)
        pdf.set_char_spacing(6)
        pdf.cell(0, 18, heading, align="C", new_x="LMARGIN", new_y="NEXT")
        pdf.set_char_spacing(0)
    pdf.set_font("Inter", "", 13)
    half = (pdf.w - pdf.l_margin - pdf.r_margin) / 2
    for line in lines:
        if isinstance(line, tuple):
            pdf.cell(half, 9, line[0], align="L")
            pdf.cell(half, 9, line[1], align="R", new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.cell(0, 9, line, align="C", new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def picture_pdf() -> bytes:
    """A scan: a PDF holding only a picture of a certificate, with no text in it."""
    image = Image.new("RGB", (600, 420), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, 580, 400), outline="navy", width=6)
    for top in range(90, 330, 40):
        draw.line((80, top, 520, top), fill="gray", width=8)
    pdf = FPDF(orientation="L")
    pdf.add_page()
    pdf.image(image, x=20, y=20, w=250)
    return bytes(pdf.output())


def table_docx(rows: list[tuple[str, ...]], heading: str = "") -> bytes:
    """A Word file holding a table, its first row naming the columns."""
    doc = Document()
    if heading:
        doc.add_paragraph(heading)
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            table.cell(r, c).text = text
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def table_pdf(rows: list[tuple[str, ...]], widths: tuple[int, ...]) -> bytes:
    """A list kept as a table in Word and saved as PDF: lines around each cell, a long name on two lines in its cell.
    `widths`: the columns' widths, in parts of the page's width."""
    pdf = FPDF()
    pdf.add_font("Inter", "", str(FONTS / "Inter-Regular.ttf"))
    pdf.add_page()
    pdf.set_font("Inter", "", 10)
    pdf.cell(0, 9, "My certifications", new_x="LMARGIN", new_y="NEXT")
    with pdf.table(col_widths=widths, first_row_as_headings=False) as table:
        for row in rows:
            cells = table.row()
            for text in row:
                cells.cell(text)
    return bytes(pdf.output())


W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"


def text_box_docx(*lines: str) -> bytes:
    """A certificate made in Word: its lines sit in a text box. Word writes a text box twice, the second copy for old
    readers (mc:Fallback)."""
    def box(lines):
        return "<w:txbxContent>" + "".join(f"<w:p><w:r><w:t>{line}</w:t></w:r></w:p>" for line in lines) + \
            "</w:txbxContent>"

    doc = Document()
    paragraph = doc.add_paragraph()
    paragraph._p.append(parse_xml(
        f'<w:r xmlns:w="{W}" xmlns:mc="{MC}"><mc:AlternateContent><mc:Choice Requires="wps"><w:drawing>'
        f"{box(lines)}</w:drawing></mc:Choice><mc:Fallback><w:pict>{box(lines)}</w:pict></mc:Fallback>"
        "</mc:AlternateContent></w:r>"))
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


# One certificate per issuer's layout, and the line it adds to the box (invented people, numbers and dates)
LAYOUTS = {
    "aws": (certificate_pdf(
        "Taylor Quinn",
        "has successfully completed the AWS Certification requirements and has achieved their:",
        "AWS Certified Solutions Architect – Associate",
        ("Issue Date: Mar 15, 2024", "Expiration Date: Mar 15, 2027"),
        "Validation Number: 9QX7B2KLD1E4",
        "Validate at: http://aws.amazon.com/verification",
        "Jordan Rivera, Vice President, Training and Certification"),
        "AWS Certified Solutions Architect – Associate | Amazon Web Services | Mar 2024 - Mar 2027"),
    "microsoft": (certificate_pdf(
        "Taylor Quinn",
        "has successfully completed the requirements to be recognized as a",
        "Microsoft Certified: Azure Developer Associate",
        "Date of achievement: 03/15/2024",
        "Valid until: 03/15/2025",
        "Certification number: 7E4F2A-1B9C3D",
        heading="CERTIFICATION", landscape=False),
        "Microsoft Certified: Azure Developer Associate | Microsoft | Mar 2024 - Mar 2025"),
    "scrum alliance": (certificate_pdf(
        "Scrum Alliance",
        "This certifies that",
        "Taylor Quinn",
        "has fulfilled the requirements and is hereby designated a",
        "Certified ScrumMaster® (CSM®)",
        ("Certified: 15 March 2024", "Expires: 15 March 2026"),
        "Certificant ID: 001234567",
        heading="CERTIFIED"),
        "Certified ScrumMaster (CSM) | Scrum Alliance | Mar 2024 - Mar 2026"),
    "pmi": (certificate_pdf(
        "Project Management Institute",
        "hereby bestows upon",
        "Taylor Quinn",
        "the title of",
        "Project Management Professional (PMP)®",
        "PMP Number: 3456789",
        "PMP Original Grant Date: 15 March 2024",
        "PMP Expiration Date: 14 March 2027", landscape=False),
        "Project Management Professional (PMP) | Project Management Institute | Mar 2024 - Mar 2027"),
    "comptia": (certificate_pdf(
        "CompTIA",
        "Taylor Quinn",
        "has successfully completed the requirements to be certified as",
        "CompTIA Security+ ce",
        "Certification Date: March 15, 2024",
        "Expiration Date: March 15, 2027",
        "Verification Code: ABCD1234EFGH"),
        "CompTIA Security+ ce | CompTIA | Mar 2024 - Mar 2027"),
    "cisco": (certificate_pdf(
        "Taylor Quinn",
        "has successfully completed the Cisco certification requirements and is recognized as a",
        "Cisco Certified Network Associate",
        "CCNA",
        ("Date of certification", "Valid through"),
        ("Mar 15, 2024", "Mar 15, 2027"),
        "Cisco ID No. CSCO12345678"),
        "Cisco Certified Network Associate | Cisco | Mar 2024 - Mar 2027"),
    "google cloud": (certificate_pdf(
        "Google Cloud Certified",
        "Professional Cloud Architect",
        "Taylor Quinn",
        ("Certified since: 2024-03-15", "Expires: 2026-03-15"),
        "Certification ID: 8841-2207"),
        "Google Cloud Certified Professional Cloud Architect | Google Cloud | Mar 2024 - Mar 2026"),
    "oracle": (certificate_pdf(
        "Taylor Quinn",
        "has earned the Oracle Certified Professional: Java SE 17 Developer certification",
        "Date: 2024-03-15",
        "Oracle University", landscape=False),
        "Oracle Certified Professional: Java SE 17 Developer | Oracle | Mar 2024"),
    "salesforce": (certificate_pdf(
        "Salesforce Certified Platform Developer I",
        "Taylor Quinn",
        "Certification Date: March 15, 2024",
        "Credential ID: 4412093"),
        "Salesforce Certified Platform Developer I | Salesforce | Mar 2024"),
    "coursera": (certificate_pdf(
        "Mar 15, 2024",
        "Taylor Quinn",
        "has successfully completed",
        "Machine Learning Foundations",
        "an online non-credit course authorized by Tailspin University and offered through Coursera",
        "Verify at: https://coursera.org/verify/ABCDE12345",
        "Coursera has confirmed the identity of this individual and their participation in the course."),
        "Machine Learning Foundations | Tailspin University | Mar 2024 | https://coursera.org/verify/ABCDE12345"),
    "edx": (certificate_pdf(
        "This is to certify that",
        "Taylor Quinn",
        "successfully completed and received a passing grade in",
        "TU101x: Introduction to Data Science",
        "a course of study offered by TailspinX, an online learning initiative of Tailspin University through edX.",
        "Issued March 15, 2024",
        "Valid Certificate ID 1a2b3c4d5e6f7a8b9c0d",
        heading="VERIFIED CERTIFICATE"),
        "TU101x: Introduction to Data Science | TailspinX | Mar 2024"),
    "course completion": (certificate_pdf(
        "This is to certify that",
        "Taylor Quinn",
        "has successfully completed the course",
        "Introduction to Data Engineering",
        "on March 15, 2024",
        "Tailspin University",
        "Certificate ID: TSU-2024-0315-7781",
        heading="CERTIFICATE OF COMPLETION"),
        "Introduction to Data Engineering | Tailspin University | Mar 2024"),
    "linkedin learning": (certificate_pdf(  # the course's name is over its 'Course completed on ...' line
        "Certificate of Completion",
        "Congratulations, Taylor Quinn",
        "Learning Python",
        "Course completed on Mar 15, 2024 at 10:15AM UTC • 2 hours 30 min",
        "By continuing to learn, you have expanded your perspective, sharpened your skills,",
        "and made yourself even more in demand.",
        "Head of Content Strategy, Learning",
        "LinkedIn Learning",
        "Certificate Id: AbCdEf123456"),
        "Learning Python | LinkedIn Learning | Mar 2024"),
    "udemy": (certificate_pdf(
        ("Certificate no: UC-1a2b3c4d-5e6f-7a8b-9c0d-1e2f3a4b5c6d", ""),
        ("Certificate url: ude.my/UC-1a2b3c4d-5e6f-7a8b-9c0d-1e2f3a4b5c6d", ""),
        ("Reference Number: 0004", ""),
        "CERTIFICATE OF COMPLETION",
        "Python Developer Bootcamp: Zero to Job Ready",
        "Instructors Jordan Rivera, Casey Morgan",
        "Taylor Quinn",
        "Date Mar. 15, 2024",
        "Length 30.5 total hours"),
        "Python Developer Bootcamp: Zero to Job Ready | Mar 2024 | ude.my/UC-1a2b3c4d-5e6f-7a8b-9c0d-1e2f3a4b5c6d"),
    "scrum.org": (certificate_pdf(
        "Taylor Quinn",
        "has demonstrated a fundamental level of Scrum mastery by successfully passing the",
        "Professional Scrum Master I (PSM I) assessment",
        "Mar 15, 2024",
        "Scrum.org",
        "Jordan Rivera, Founder",
        heading="PROFESSIONAL SCRUM MASTER I"),
        "Professional Scrum Master I (PSM I) | Scrum.org | Mar 2024"),
}
AWS_PDF, AWS_LINE = LAYOUTS["aws"]
SCRUM_PDF, SCRUM_LINE = LAYOUTS["scrum alliance"]
READ_ONE = "Read 1 certification from 1 file. Check them, then click Save certifications."


def taylor(client) -> int:
    """Taylor Quinn's base resume, uploaded as the Profile page does; its id."""
    return save_profile(client, name="taylor.docx", text=RESUME)["id"]


def read(client, resume_id: int, files: list[tuple[str, bytes]], text: str = ""):
    """What the Upload certificates button sends: the chosen files and the box's text as it is now."""
    return client.post(f"/api/resumes/{resume_id}/certifications/read",
                       files=[("files", (name, data)) for name, data in files], data={"text": text})


def answer(client, resume_id: int, files: list[tuple[str, bytes]], text: str = "") -> dict:
    response = read(client, resume_id, files, text)
    assert response.status_code == 200, response.text
    return response.json()


def stored(client, resume_id: int) -> list[dict]:
    entry = next(r for r in client.get("/api/resumes").json()["resumes"] if r["id"] == resume_id)
    return entry["profile"]["certifications"]


# ------------------------------------------------------------------ certificate PDFs, lists and resumes (the rules)
@pytest.mark.parametrize("issuer", list(LAYOUTS))
def test_each_issuers_certificate_pdf_is_read(client, issuer):
    """Landscape pages, centred lines, a letter-spaced heading, 'Issue Date' / 'Expiration Date' labels (side by side,
    or over their dates), a validation number, a link, a signature: the box gets the credential's name, its issuer
    and its two dates (month and year, as the box writes them), and the link to check this certificate when it prints
    one ('Verify at: coursera.org/verify/...', 'Certificate url: ude.my/...'; never a general page such as AWS's,
    where an employer types the validation number), and nothing else."""
    pdf, line = LAYOUTS[issuer]
    data = answer(client, taylor(client), [(f"{issuer}.pdf", pdf)])
    assert data["lines"] == [line], data
    assert data["notes"] == [] and data["summary"] == READ_ONE and data["method"] == "rules"
    assert [Certification(**row) for row in data["certifications"]] == read_certification_list(line)


# A long credential name printed in a big font goes on to the next lines of the certificate (invented dates)
SENTENCE = "has successfully completed the requirements to be recognized as a"
AWS_SENTENCE = "has successfully completed the AWS Certification requirements and has achieved their:"
AWS_DATES = ("Issue Date: Mar 15, 2024", "Expiration Date: Mar 15, 2027")
AZURE_DATES = ("Date of achievement: 03/15/2024", "Valid until: 03/15/2025")
GOOGLE_DATES = ("Certified since: 2024-03-15", "Expires: 2026-03-15")
AZURE_EXPERT = "Microsoft Certified: Azure Solutions Architect Expert | Microsoft | Mar 2024 - Mar 2025"
AWS_ASSOCIATE = "AWS Certified Solutions Architect Associate | Amazon Web Services | Mar 2024 - Mar 2027"
GOOGLE_ML = "Google Cloud Certified Professional Machine Learning Engineer | Google Cloud | Mar 2024 - Mar 2026"
WRAPPED = {
    "azure, its level under it": (("Taylor Quinn", SENTENCE, "Microsoft Certified: Azure Solutions", "Architect Expert",
                                   *AZURE_DATES), AZURE_EXPERT),
    "azure, its role under it": (("Taylor Quinn", SENTENCE, "Microsoft Certified: Azure", "Solutions Architect Expert",
                                  *AZURE_DATES), AZURE_EXPERT),
    "azure, after the sentence": (("Taylor Quinn is recognized as a Microsoft Certified: Azure Solutions",
                                   "Architect Expert", *AZURE_DATES), AZURE_EXPERT),
    "aws, on three lines": (("Taylor Quinn", AWS_SENTENCE, "AWS Certified", "Solutions Architect", "Associate",
                             AWS_DATES), AWS_ASSOCIATE),
    "aws, the dash under it": (("Taylor Quinn", AWS_SENTENCE, "AWS Certified Solutions Architect", "– Associate",
                                AWS_DATES), AWS_ASSOCIATE.replace("Architect Associate", "Architect – Associate")),
    "aws, no sentence": (("Taylor Quinn", "AWS Certified", "Solutions Architect", "Associate", AWS_DATES,
                          "Validation Number: 9QX7B2KLD1E4"), AWS_ASSOCIATE),
    "google cloud, its role under it": (("Google Cloud Certified", "Professional Machine Learning", "Engineer",
                                         "Taylor Quinn", GOOGLE_DATES), GOOGLE_ML),
    "google cloud, on three lines": (("Google Cloud Certified", "Professional Machine", "Learning Engineer",
                                      "Taylor Quinn", GOOGLE_DATES), GOOGLE_ML),
    "google cloud, the full width": (("Google Cloud Certified Professional Machine", "Learning Engineer",
                                      "Taylor Quinn", GOOGLE_DATES), GOOGLE_ML),
    "google cloud, its track under it": (("Google Cloud Certified Professional", "Machine Learning Engineer",
                                          "Taylor Quinn", GOOGLE_DATES), GOOGLE_ML),
    "oracle, its track under it": (("Taylor Quinn", "has been recognized as an", "Oracle Certified Professional",
                                    "Java SE 17 Developer", "Date: 2024-03-15"),
                                   "Oracle Certified Professional Java SE 17 Developer | Oracle | Mar 2024"),
}


@pytest.mark.parametrize("layout", list(WRAPPED))
def test_a_long_name_on_two_or_three_lines_is_read_whole(client, layout):
    """A long name in a big font goes on to the next lines ('Microsoft Certified: Azure Solutions' over 'Architect
    Expert'). By the rules and by the demo model, the box gets the whole name once, with its issuer and dates: never a
    name cut short, without its level ('Associate'), or one row for each line."""
    lines, line = WRAPPED[layout]
    resume_id = taylor(client)
    for reader in ("rules", DEMO):
        client.app.state.db.set_settings({"parser_model": reader})
        data = answer(client, resume_id, [("certificate.pdf", certificate_pdf(*lines))])
        assert data["lines"] == [line] and data["notes"] == [], (reader, data)
        assert [Certification(**row) for row in data["certifications"]] == read_certification_list(line)


CSM = "Certified ScrumMaster (CSM)"
WHOLE = {
    "a badge's level again": (("Taylor Quinn", SENTENCE, "Microsoft Certified: Azure Developer Associate", "Associate",
                               *AZURE_DATES), ["Microsoft Certified: Azure Developer Associate"]),
    "a badge's words again": (("Taylor Quinn", AWS_SENTENCE, "AWS Certified Solutions Architect – Associate",
                               "Solutions Architect", "Associate", *AWS_DATES),
                              ["AWS Certified Solutions Architect – Associate"]),
    "a list, after a level": (("Certified Kubernetes Administrator", "Kubernetes and Cloud Native Associate (KCNA)",
                               "Issue Date: Jan 15, 2023"),
                              ["Certified Kubernetes Administrator", "Kubernetes and Cloud Native Associate (KCNA)"]),
    "a list, a level first": ((CSM, "Professional Scrum Master I", "Issue Date: Jan 15, 2023"),
                              [CSM, "Professional Scrum Master I"]),
    "a list, a certified one": ((CSM, "Certified Kubernetes Administrator", "Issue Date: Jan 15, 2023"),
                                [CSM, "Certified Kubernetes Administrator"]),
    "a list, an issuer's one": ((CSM, "Salesforce Platform Developer I", "Issue Date: Jan 15, 2023"),
                                [CSM, "Salesforce Platform Developer I"]),
    "a label's line": (("This is to certify that", "Taylor Quinn", "has successfully completed", CSM,
                        "Level: Foundational", "Date: 2024-03-15"), [CSM]),
    "a signer's line": (("This is to certify that", "Taylor Quinn", "has successfully completed", CSM,
                         "Jordan Rivera, Lead Architect", "Date: 2024-03-15"), [CSM]),
    "the person's line": (("This is to certify that", "Taylor Quinn", "has successfully completed", CSM,
                           "Taylor Quinn Data Engineer", "Date: 2024-03-15"), [CSM]),
    "a sentence's line": (("This is to certify that", "Taylor Quinn", "is hereby designated a", CSM,
                           "as an agile practitioner", "Date: 2024-03-15"), [CSM]),
    "level words alone": (("Taylor Quinn", "AWS", "Certified", "Solutions", "Architect", "Associate", *AWS_DATES), []),
}


@pytest.mark.parametrize("layout", list(WHOLE))
def test_a_line_under_a_whole_name_is_not_taken_as_its_end(layout):
    """Under a name that is whole, the next line is not joined to it: a badge's level or words again ('Associate'
    under '... Developer Associate'), the next certification of a list, a label's, a signer's, the person's or a
    sentence's line. A line of level words alone ('Architect', 'Associate') is never a certification of its own."""
    from app.parsing.certificates import read_certificate_text

    lines, names = WHOLE[layout]
    assert [cert.name for cert in read_certificate_text("\n".join(lines), "Taylor Quinn")] == names


def test_a_word_list_and_a_word_table_are_read(client):
    resume_id = taylor(client)
    listed = docx_bytes("My certifications\n"
                        "AWS Certified Developer – Associate, Amazon Web Services, March 2024\n"
                        "Certified Kubernetes Administrator (CKA) | The Linux Foundation | Jan 2023 - Jan 2026\n"
                        "• PMP, Project Management Institute, 2021\n")
    assert answer(client, resume_id, [("list.docx", listed)])["lines"] == [
        "AWS Certified Developer – Associate | Amazon Web Services | March 2024",
        "Certified Kubernetes Administrator (CKA) | The Linux Foundation | Jan 2023 - Jan 2026",
        "PMP | Project Management Institute | 2021"]
    table = table_docx([("Certification", "Issuer", "Date earned", "Expires"),
                        ("AWS Certified Solutions Architect – Associate", "Amazon Web Services", "March 15, 2024",
                         "March 15, 2027"),
                        ("Certified ScrumMaster (CSM)", "Scrum Alliance", "2022", "")],
                       heading="Certifications")
    data = answer(client, resume_id, [("table.docx", table)])
    assert data["lines"] == [
        "AWS Certified Solutions Architect – Associate | Amazon Web Services | Mar 2024 - Mar 2027",
        "Certified ScrumMaster (CSM) | Scrum Alliance | 2022"], data
    assert data["summary"] == "Read 2 certifications from 1 file. Check them, then click Save certifications."


TABLE_ROWS = [("AWS Certified Solutions Architect – Associate", "SAA-C03", "Amazon Web Services", "Mar 15, 2024",
               "Mar 15, 2027"),
              ("Certified Kubernetes Administrator (CKA)", "CKA", "The Linux Foundation", "Jan 10, 2023",
               "Jan 10, 2026")]
TABLE_LINES = ["AWS Certified Solutions Architect – Associate | Amazon Web Services | Mar 2024 - Mar 2027",
               "Certified Kubernetes Administrator (CKA) | The Linux Foundation | Jan 2023 - Jan 2026"]


@pytest.mark.parametrize("header", [("Certification", "Exam code", "Issuer", "Issue Date", "Expiration Date"),
                                    ("Certification Name", "Exam Code", "Issuing Organization", "Date Issued",
                                     "Expiry Date"),
                                    ("Name of Certification", "Credential ID", "Issued By", "Earned on", "Valid until"),
                                    ("Certificate", "Code", "Awarding Body", "Date (MM/YYYY)", "Exp. Date"),
                                    ("Certification Name", "Exam Code", "Issuer", "Issue Date", "Expire Date"),
                                    None])
def test_a_table_in_a_pdf_or_a_word_file_gives_one_line_for_each_row(client, header):
    """A list kept as a table, in Word or saved as PDF: each row is one certification with its issuer and its two
    dates, whatever the header row calls the columns, and with no header row (a number first, the dates in cells of
    their own, an exam's code never taken for the issuer). The header row is never a certification."""
    resume_id = taylor(client)
    rows = [header, *TABLE_ROWS] if header else [(str(number), *row) for number, row in enumerate(TABLE_ROWS, 1)]
    widths = (5, 2, 4, 2, 2) if header else (1, 5, 2, 4, 2, 2)
    for name, data in (("list.pdf", table_pdf(rows, widths)), ("list.docx", table_docx(rows))):
        assert answer(client, resume_id, [(name, data)])["lines"] == TABLE_LINES, name


def test_a_models_rows_for_a_table_in_a_pdf_are_kept(model_reader):
    """A model reads a table saved as PDF right: each cell is in the file's text whole (a name on two lines in its cell
    is one name), so the check that the file shows what the model named keeps every row."""
    client = model_reader
    Answer(client, rows=[{"name": name, "issuer": issuer, "year": year, "expires": expires}
                         for name, _code, issuer, year, expires in TABLE_ROWS])
    pdf = table_pdf([("Certification", "Exam code", "Issuer", "Issue Date", "Expiration Date"), *TABLE_ROWS],
                    (5, 2, 4, 2, 2))
    data = answer(client, taylor(client), [("list.pdf", pdf)])
    assert data["lines"] == TABLE_LINES and data["notes"] == [] and data["method"] == f"model:{DEMO}"


def test_a_table_on_a_page_whose_box_is_not_at_the_corner_is_read(client):
    """Some PDF makers put the page's box away from the corner ('/MediaBox [9 9 ...]'): its table is read all the
    same, and the file is never refused for it."""
    pdf = table_pdf([("Certification", "Exam code", "Issuer", "Issue Date", "Expiration Date"), *TABLE_ROWS],
                    (5, 2, 4, 2, 2))
    assert b"/MediaBox [0 0 595.28 841.89]" in pdf
    moved = pdf.replace(b"/MediaBox [0 0 595.28 841.89]", b"/MediaBox [9 9 604.28 850.89]")
    data = answer(client, taylor(client), [("list.pdf", moved)])
    assert data["lines"] == TABLE_LINES and data["notes"] == []


def test_a_word_certificate_in_text_boxes_is_read_once(client):
    """Word writes each text box twice: the second copy is for old readers (mc:Fallback). The file's text has the
    box's lines once, in order. The rules would drop a second copy as the same certification, so only the text shows
    it. A model would be sent every line twice."""
    from app.parsing.certificates import certificate_text

    lines = ("CERTIFICATE OF ACHIEVEMENT", "This is to certify that", "Taylor Quinn", "has successfully completed",
             "Contoso Cloud Security Fundamentals", "Date of issue: 15/03/2024", "Fabrikam Training Institute")
    word = text_box_docx(*lines)
    assert certificate_text(word, "contoso.docx").splitlines() == list(lines)
    assert answer(client, taylor(client), [("contoso.docx", word)])["lines"] == [
        "Contoso Cloud Security Fundamentals | Fabrikam Training Institute | Mar 2024"]


def test_a_txt_list_and_a_pdf_list_are_read(client):
    resume_id = taylor(client)
    text = ("Google Data Analytics Professional Certificate, Google, Jan 2023\n"
            "CompTIA Security+ | CompTIA | Feb 2022 - Feb 2025\n"
            "Microsoft Certified: Azure Fundamentals (2021)\n")
    expected = ["Google Data Analytics Professional Certificate | Google | Jan 2023",
                "CompTIA Security+ | CompTIA | Feb 2022 - Feb 2025",
                "Microsoft Certified: Azure Fundamentals | 2021"]
    assert answer(client, resume_id, [("list.txt", text.encode())])["lines"] == expected
    pdf_list = certificate_pdf(*text.splitlines(), landscape=False)
    assert answer(client, resume_id, [("list.pdf", pdf_list)])["lines"] == expected


def test_an_issuer_named_like_a_web_address_is_kept_but_a_link_is_not(client):
    """An issuer whose own name is written like a web address ('Scrum.org', 'freeCodeCamp.org') or holds a slash
    ('Google / Coursera') is kept, as Save certifications keeps it when typed; a link or an email in its place is
    left out."""
    resume_id = taylor(client)
    text = ("Professional Scrum Master I (PSM I) | Scrum.org | Mar 2024\n"
            "Responsive Web Design | freeCodeCamp.org | 2023\n"
            "Google Data Analytics Professional Certificate | Google / Coursera | Jan 2023\n"
            "IBM Data Science Professional Certificate | IBM/Coursera | 2023\n"
            "Machine Learning Foundations | credly.com/badges/1a2b3c4d | 2022\n"
            "Contoso Certified Data Analyst | support@contoso.com | 2021\n")
    data = answer(client, resume_id, [("list.txt", text.encode())])
    assert data["lines"] == ["Professional Scrum Master I (PSM I) | Scrum.org | Mar 2024",
                             "Responsive Web Design | freeCodeCamp.org | 2023",
                             "Google Data Analytics Professional Certificate | Google / Coursera | Jan 2023",
                             "IBM Data Science Professional Certificate | IBM/Coursera | 2023",
                             "Machine Learning Foundations | 2022",
                             "Contoso Certified Data Analyst | 2021"], data
    pspo = certificate_pdf("Scrum.org", "Taylor Quinn", "has successfully passed the",
                           "Professional Scrum Product Owner I (PSPO I)", "Date of certification: March 15, 2024")
    assert answer(client, resume_id, [("pspo.pdf", pspo)])["lines"] == [
        "Professional Scrum Product Owner I (PSPO I) | Scrum.org | Mar 2024"]
    saved = client.put(f"/api/resumes/{resume_id}/certifications",
                       json={"text": "\n".join(data["lines"]), "loaded": []})
    assert saved.status_code == 200, saved.text
    assert [row["issuer"] for row in saved.json()["resume"]["profile"]["certifications"]] == [
        "Scrum.org", "freeCodeCamp.org", "Google / Coursera", "IBM/Coursera", "", ""]


def test_a_whole_resume_gives_only_its_certifications_section(client):
    resume = RESUME.replace("• Built the order data platform on AWS.",
                            "• Built the order data platform on AWS; earned the team's first AWS certification.") + (
        "CERTIFICATIONS\n"
        "AWS Certified Data Engineer – Associate, Amazon Web Services, 2024\n"
        "Certified Kubernetes Application Developer (CKAD), The Linux Foundation, 2023\n"
        "SKILLS\n"
        "Python, SQL, Spark, Airflow, Certified Kubernetes tooling\n")
    data = answer(client, taylor(client), [("resume.docx", docx_bytes(resume))])
    assert data["lines"] == ["AWS Certified Data Engineer – Associate | Amazon Web Services | 2024",
                             "Certified Kubernetes Application Developer (CKAD) | The Linux Foundation | 2023"], data
    no_section = answer(client, taylor(client), [("resume.docx", docx_bytes(RESUME))])
    assert no_section["lines"] == [] and no_section["notes"] == [
        "resume.docx: no certification found: type it in the box."]


def test_a_resume_with_its_dates_on_the_right_gives_each_rows_name_issuer_and_dates(client):
    """Certification rows with their dates on the right: on a tab stop (the app's own Word resume writes 'Name ·
    Issuer<TAB>Mar 2024 – Mar 2027'; a hand-made one 'Name, Issuer<TAB>...'), or after real spaces (the app's own PDF
    resume). Each row gives its name, its issuer and its dates, as Save certifications reads them. A row of three cells
    keeps its dates. A Word table's two cells without a header row are never glued into one name: 'Name | SAA-C03'
    gives the name alone (an exam's code is no issuer), 'Name | Scrum Alliance' the name and its issuer."""
    certifications = [
        Certification(name="AWS Certified Solutions Architect – Associate", issuer="Amazon Web Services",
                      year="Mar 2024", expires="Mar 2027"),
        Certification(name="Certified Kubernetes Administrator (CKA)", year="2023"),
        Certification(name="Project Management Professional (PMP)", issuer="Project Management Institute",
                      year="2021")]
    profile = Profile(name="Taylor Quinn", contact=Contact(email="taylor@example.com", phone="(555) 010-4477"),
                      companies=[Company(name="Northwind Labs", start="Jan 2022", end="Present")],
                      education=[Education(school="Tailspin University", degree="B.S.", end="2018")],
                      certifications=certifications)
    resume = Resume(profile=profile, headline="Senior Data Engineer", summary="Builds data platforms.",
                    skills=[SkillGroup(category="Languages", skills=["Python", "SQL"])],
                    experience=[ResumeExperience(company_index=0, job_title="Senior Data Engineer",
                                                 bullets=["Built the order data platform."])],
                    certifications=certifications)
    resume_id = taylor(client)
    for name, data in (("resume.docx", resume_docx(resume, FitStyle())),
                       ("resume.pdf", render_resume_pdf(resume, FitStyle())[0])):
        assert answer(client, resume_id, [(name, data)])["lines"] == [
            "AWS Certified Solutions Architect – Associate | Amazon Web Services | Mar 2024 - Mar 2027",
            "Certified Kubernetes Administrator (CKA) | 2023",
            "Project Management Professional (PMP) | Project Management Institute | 2021"], name
    hand = docx_bytes(RESUME + "CERTIFICATIONS\n"
                      "AWS Certified Developer – Associate, Amazon Web Services\tMar 2024 – Mar 2027\n"
                      "Certified ScrumMaster (CSM), Scrum Alliance\tExpires Mar 2026\n")
    assert answer(client, resume_id, [("hand.docx", hand)])["lines"] == [
        "AWS Certified Developer – Associate | Amazon Web Services | Mar 2024 - Mar 2027",
        "Certified ScrumMaster (CSM) | Scrum Alliance | Expires Mar 2026"]
    three_cells = docx_bytes(RESUME + "CERTIFICATIONS\n"
                             "Certified Kubernetes Administrator (CKA)\tThe Linux Foundation\tJan 2023 – Jan 2026\n")
    assert answer(client, resume_id, [("three.docx", three_cells)])["lines"] == [
        "Certified Kubernetes Administrator (CKA) | Jan 2023 - Jan 2026"]
    two_cells = table_docx([("AWS Certified Solutions Architect – Associate", "SAA-C03"),
                            ("Certified ScrumMaster (CSM)", "Scrum Alliance")], heading="Certifications")
    assert answer(client, resume_id, [("table.docx", two_cells)])["lines"] == [
        "AWS Certified Solutions Architect – Associate", "Certified ScrumMaster (CSM) | Scrum Alliance"]


def test_a_resume_with_education_and_an_email_is_still_a_resume():
    """A resume with no Experience section is known by its Education section and its email address: only its
    Certifications section is read, never its Education lines or a sentence in another section."""
    from app.parsing.certificates import read_certificate_text

    no_section = ("Taylor Quinn\ntaylor@example.com\nEDUCATION\n"
                  "Tailspin University | B.S. in Computer Science | 2014 – 2018\nSKILLS\nPython, SQL\n")
    assert read_certificate_text(no_section, "Taylor Quinn") == []
    with_sentence = ("Taylor Quinn\ntaylor.quinn+jobs@example.com\nEDUCATION\nTailspin University\n"
                     "B.S. in Computer Science, 2018\nCERTIFICATIONS\n"
                     "Certified Kubernetes Administrator (CKA) | The Linux Foundation | Jan 2023\nPROJECTS\n"
                     "Has successfully completed the Contoso Certified Data Analyst program for the team\n")
    assert [(c.name, c.issuer, c.year) for c in read_certificate_text(with_sentence, "Taylor Quinn")] == [
        ("Certified Kubernetes Administrator (CKA)", "The Linux Foundation", "Jan 2023")]


def test_the_rules_never_take_the_persons_name_a_number_a_link_or_a_sentence(client):
    """A certificate whose name line is missing, and a list of everything else a certificate holds: nothing is added.
    Next to a real certification, only that one is."""
    resume_id = taylor(client)
    no_name = certificate_pdf("This is to certify that", "Taylor Quinn", "has successfully completed",
                              ("Issue Date: Mar 15, 2024", "Expiration Date: Mar 15, 2027"),
                              "Validation Number: 9QX7B2KLD1E4",
                              "Validate at: https://verify.example.com/9QX7B2KLD1E4",
                              heading="CERTIFICATE")
    others = ("Taylor Quinn\nhas successfully completed\nValidation Number: 9QX7B2KLD1E4\n"
              "https://verify.example.com/9QX7B2KLD1E4\nCertificate ID: TSU-2024-0315-7781\n"
              "This certificate is awarded in recognition of successfully completing the requirements.\n")
    data = answer(client, resume_id, [("no name.pdf", no_name), ("others.txt", others.encode())])
    assert data["lines"] == [] and data["notes"] == ["no name.pdf: no certification found: type it in the box.",
                                                     "others.txt: no certification found: type it in the box."]
    mixed = answer(client, resume_id, [("mixed.txt", (others + "Certified Kubernetes Administrator (CKA)\n").encode())])
    assert mixed["lines"] == ["Certified Kubernetes Administrator (CKA)"]


def test_a_link_or_its_label_is_never_a_name_and_a_name_like_one_still_is(client):
    """A short link with no .com ('ude.my/UC-...', 'aka.ms/...') and a link's label ('Certificate url:') are never a
    certification's name: not on a certificate, not in a list. Names with '.js/' or the word 'Link' still are. In a
    list, the first link alone under a name (maybe after its label) is that one's link; a second one is left out."""
    from app.parsing.certificates import _name_ok

    for text in ("Certificate url: ude.my/UC-1a2b3c4d-5e6f", "ude.my/UC-1a2b3c4d-5e6f", "aka.ms/learn-share",
                 "bit.ly/3xYzAbC", "Certificate URL", "Certificate link:", "Badge link: badges.contoso.example/b/77",
                 "Reference Number: 0004"):
        assert not _name_ok(text, ["Taylor Quinn"]), text
    for text in ("Node.js/Express Developer", "Vue.js/Nuxt Certified Developer", "ASP.NET/C# Developer Certificate",
                 "Oracle PL/SQL Developer Certified Associate", "High-Speed Serial Link Design",
                 "Record Linkage and Entity Resolution", "Reference Architecture for Cloud Security"):
        assert _name_ok(text, ["Taylor Quinn"]), text
    pasted = (b"Python Developer Bootcamp: Zero to Job Ready | Udemy | Mar 2024\n"
              b"Certificate url: ude.my/UC-1a2b3c4d\nude.my/UC-1a2b3c4d-5e6f\n"
              b"Certified Kubernetes Administrator (CKA) | Jan 2023\n")
    listed = answer(client, taylor(client), [("list.txt", pasted)])
    assert listed["lines"] == ["Python Developer Bootcamp: Zero to Job Ready | Udemy | Mar 2024 | ude.my/UC-1a2b3c4d",
                               "Certified Kubernetes Administrator (CKA) | Jan 2023"]


def test_a_transcript_or_a_list_with_a_number_under_each_name_keeps_each_ones_dates(client):
    """Microsoft Learn's transcript, and many lists, put a credential's number between its name and its dates
    ('Certification number: ...' over 'Earned on: ...'): the dates are the name's, so one that has expired keeps its
    expiry date and is never printed. The transcript's own headings ('Microsoft Learn transcript', 'Active
    certifications') are no certifications."""
    resume_id = taylor(client)
    transcript = ("Microsoft Learn transcript\nTaylor Quinn\nCertifications\nActive certifications\n"
                  "Microsoft Certified: Azure Administrator Associate\nCertification number: 7E4F2A-1B9C3D\n"
                  "Earned on: March 15, 2024\nExpires on: March 15, 2025\n"
                  "Microsoft Certified: Azure Fundamentals\nCertification number: 7E4F2A-1B9C3E\n"
                  "Earned on: May 1, 2023\n")
    for name, data in (("transcript.txt", transcript.encode()), ("transcript.docx", docx_bytes(transcript)),
                       ("transcript.pdf", certificate_pdf(*transcript.splitlines(), landscape=False))):
        assert answer(client, resume_id, [(name, data)])["lines"] == [
            "Microsoft Certified: Azure Administrator Associate | Mar 2024 - Mar 2025",
            "Microsoft Certified: Azure Fundamentals | May 2023"], name
    listed = ("My certifications\nAWS Certified Solutions Architect – Associate\nIssued: Mar 2024\nExpires: Mar 2027\n"
              "Certified Kubernetes Administrator (CKA)\nCertificate ID: LF-abc123xyz9\nIssued: Jan 2023\n")
    assert answer(client, resume_id, [("list.txt", listed.encode())])["lines"] == [
        "AWS Certified Solutions Architect – Associate | Mar 2024 - Mar 2027",
        "Certified Kubernetes Administrator (CKA) | Jan 2023"]


@pytest.mark.parametrize("number", [
    "Certification number: 7E4F2A-1B9C3D", "Certificate No.: 1234567", "License number: RN-123456",
    "Certificant ID: 001234567", "Validation Number: 9QX7B2KLD1E4", "Verification code: ABCD1234EFGH",
    "https://www.credly.com/badges/1a2b3c4d", "9QX7B2KLD1E4", "Certificate ID: 1234567 · Issued Jan 2023",
    pytest.param("", id="no number line")])
def test_a_number_or_link_under_a_name_never_takes_its_dates(number):
    """A list's line that only gives a credential's number is left out, as LinkedIn's 'Credential ID' line is, and
    one that only gives a link is the link of the name above: the dates under it are the name's above. A short name
    without a credential word under the dates of the one before it ('PMP') is a certification of its own, never that
    one's issuer."""
    from app.parsing.certificates import box_line, read_certificate_text

    link = f" | {number}" if number.startswith("https://") else ""  # the link alone under the name: that one's
    text = ("AWS Certified Developer – Associate\nIssued: Mar 2024\n"
            f"PMP\n{number}\nIssued: Jan 2023\nExpires: Jan 2026\n"
            "Certified Kubernetes Administrator (CKA)\nCertificate ID: LF-abc123xyz9\nIssued: Feb 2022\n")
    assert [box_line(cert) for cert in read_certificate_text(text, "Taylor Quinn")] == [
        "AWS Certified Developer – Associate | Mar 2024", f"PMP | Jan 2023 - Jan 2026{link}",
        "Certified Kubernetes Administrator (CKA) | Feb 2022"]
    # an issuer's line between the name and the number is the name's issuer, never a certification with the dates
    issuer = (f"Certified Kubernetes Administrator (CKA)\nContoso Academy\n{number}\nIssued: Jan 2023\n"
              "Fabrikam Certified Data Analyst\nIssued: Mar 2024\n")
    assert [box_line(cert) for cert in read_certificate_text(issuer, "Taylor Quinn")] == [
        f"Certified Kubernetes Administrator (CKA) | Contoso Academy | Jan 2023{link}",
        "Fabrikam Certified Data Analyst | Mar 2024"]


def test_a_short_name_under_the_dates_of_the_one_above_keeps_its_own_dates_line():
    """LinkedIn's dates line under 'PMP' stays a dates line ('No Expiration Date' is never an issuer), and 'PMP' is
    never the issuer of the one above."""
    from app.parsing.certificates import box_line, read_certificate_text

    text = ("AWS Certified Developer – Associate\nIssued Mar 2024 · Expires Mar 2027\n"
            "PMP\nIssued Jan 2023 · No Expiration Date\nCertified Kubernetes Administrator (CKA)\nIssued: Feb 2022\n")
    assert [box_line(cert) for cert in read_certificate_text(text, "Taylor Quinn")] == [
        "AWS Certified Developer – Associate | Mar 2024 - Mar 2027", "PMP | Jan 2023",
        "Certified Kubernetes Administrator (CKA) | Feb 2022"]


def test_a_transcripts_or_a_lists_headings_are_no_certifications():
    """'Microsoft Learn transcript', 'Active certifications', 'ACTIVE', 'CURRENT' are headings, never added; a name
    that only shares a word with one is ('Active Directory ...', a course whose name starts with 'Transcript')."""
    from app.parsing.certificates import box_line, read_certificate_text

    text = ("Microsoft Learn transcript\nActive certifications\nACTIVE\n"
            "Active Directory Certified Administrator, Contoso, 2024\nCURRENT\n"
            "Transcript Editing Specialist, Fabrikam, 2023\nExpired certifications\n")
    assert [box_line(cert) for cert in read_certificate_text(text, "Taylor Quinn")] == [
        "Active Directory Certified Administrator | Contoso | 2024", "Transcript Editing Specialist | Fabrikam | 2023"]


def test_the_resumes_name_with_letters_after_it_and_an_issuer_over_the_sentence():
    """The resume's name with letters after it ('Taylor Quinn, PMP') is still the person's, so the person's line under
    'has awarded' is never the certification; an issuer's line over that sentence is no person, and is the issuer even
    when the credential's name holds it."""
    from app.parsing.certificates import _people, read_certificate_text

    text = ("Contoso Academy\nhas awarded\nTaylor Quinn\nthe Contoso Academy Certified Analyst credential\n"
            "Date: 2024-03-15\n")
    expected = [("Contoso Academy Certified Analyst", "Contoso Academy", "Mar 2024")]
    assert [(c.name, c.issuer, c.year) for c in read_certificate_text(text, "Taylor Quinn, PMP")] == expected
    # the resume spells the name another way: the line that names a credential still comes first
    assert [(c.name, c.issuer, c.year) for c in read_certificate_text(text, "Tay Quinn")] == expected
    assert _people(["This certificate is presented to Taylor Quinn for completing the course."], "") == [
        "Taylor Quinn"]


def test_a_course_is_never_the_certification_of_a_vendor_it_teaches():
    """A course's certificate names the vendors it teaches: in the course's name ('Ultimate AWS Certified Solutions
    Architect' on Udemy, also when the name goes on on the next line) or in a course site's 'Top skills covered'. None
    of them is its issuer: it gets the organization on a line of its own, the vendor that developed it, its course
    site, or nothing. A course that the vendor gave keeps the vendor."""
    from app.parsing.certificates import read_certificate_text

    def rows(text):
        return [(c.name, c.issuer, c.year) for c in read_certificate_text(text, "Taylor Quinn")]

    udemy = "CERTIFICATE OF COMPLETION\n{}\nInstructors Jordan Rivera\nTaylor Quinn\nDate Mar. 15, 2024\n"
    assert rows(udemy.format("Ultimate AWS Certified Solutions Architect Associate SAA-C03")) == [
        ("Ultimate AWS Certified Solutions Architect Associate SAA-C03", "", "Mar 2024")]
    assert rows(udemy.format("AZ-900: Microsoft Azure Fundamentals Exam Prep 2024")) == [
        ("AZ-900: Microsoft Azure Fundamentals Exam Prep", "", "Mar 2024")]
    assert rows(udemy.format("AWS Certified Cloud Practitioner -\nComplete Exam Prep")) == [
        ("AWS Certified Cloud Practitioner - Complete Exam Prep", "", "Mar 2024")]
    linkedin = ("Certificate of Completion\nCongratulations, Taylor Quinn\n{}\nCourse completed on Mar 15, 2024 at "
                "10:15AM UTC • 2 hours 30 min\nHead of Content Strategy, Learning\nLinkedIn Learning\n"
                "Top skills covered\n{}\n")
    for title, skill in (("Preparing for the Google Cloud Professional Data Engineer Exam", "Google Cloud Platform"),
                         ("AWS Certified Cloud Practitioner (CLF-C02) Cert Prep", "Amazon Web Services (AWS)")):
        assert [issuer for _name, issuer, _year in rows(linkedin.format(title, skill))] == ["LinkedIn Learning"]
    course = ("CERTIFICATE OF COMPLETION\nThis is to certify that\nTaylor Quinn\n"
              "has successfully completed the course\n{}\non March 15, 2024\n{}\n")
    assert rows(course.format("AWS Solutions Architect Bootcamp", "Fabrikam Training Institute")) == [
        ("AWS Solutions Architect Bootcamp", "Fabrikam Training Institute", "Mar 2024")]
    assert rows(course.format("PMP Exam Prep Bootcamp", "Contoso Academy\nPMI Authorized Training Partner")) == [
        ("PMP Exam Prep Bootcamp", "Contoso Academy", "Mar 2024")]
    # a course the vendor gave, or developed for a course site, keeps the vendor
    assert rows("CERTIFICATE OF COMPLETION\nTaylor Quinn\nhas successfully completed\nAWS Cloud Practitioner "
                "Essentials\nDate: March 15, 2024\nAmazon Web Services Training and Certification\n") == [
        ("AWS Cloud Practitioner Essentials", "Amazon Web Services", "Mar 2024")]
    coursera = ("Mar 15, 2024\nTaylor Quinn\nhas successfully completed the online, non-credit Professional "
                "Certificate\nGoogle Data Analytics\nThose who earn it have completed eight courses, developed by "
                "Google, with hands-on labs.\nVerify at: https://coursera.org/verify/professional-cert/ABCDE12345\n")
    assert rows(coursera) == [("Google Data Analytics", "Google", "Mar 2024")]


def test_a_txt_file_with_a_byte_order_mark_or_in_utf_16_and_a_ligature_are_read(client):
    """A TXT file as Windows editors save one (UTF-8 with a byte order mark, or UTF-16), and text whose 'fi' is one
    character ('Certiﬁed', as some PDFs give it): each is read as plain text, by the rules and by the demo model."""
    resume_id = taylor(client)
    line = "Certified Kubernetes Administrator (CKA) | The Linux Foundation | 2023"
    for reader in ("rules", DEMO):
        client.app.state.db.set_settings({"parser_model": reader})
        for data in (b"\xef\xbb\xbf" + line.encode(), line.encode("utf-16"), line.replace("fi", "ﬁ").encode()):
            assert answer(client, resume_id, [("list.txt", data)])["lines"] == [line], (reader, data[:12])


def test_the_rules_alone_never_take_a_certificates_person_or_signer():
    """Without the resume's name, the certificate's own words say who the person is ('This certifies that ...'), and a
    signer's line ('..., Vice President, Training and Certification') is no certification."""
    from app.parsing.certificates import read_certificate_text

    text = ("This certifies that\nTaylor Quinn\nhas successfully completed\nValidation Number: 9QX7B2KLD1E4\n"
            "Jordan Rivera, Vice President, Training and Certification\n")
    assert read_certificate_text(text) == []
    named = read_certificate_text(text.replace("has successfully completed\n",
                                               "has successfully completed\nFabrikam Certified Data Analyst\n"))
    assert [(c.name, c.issuer) for c in named] == [("Fabrikam Certified Data Analyst", "")]


def test_a_dates_line_is_never_the_name_and_a_linkedin_learning_course_is_over_it():
    """A date's line after a lead-in word ('Course completed on Mar 15, 2024 at 10:15AM UTC • 2 hours 30 min', 'Awarded
    on March 15, 2024 in Denver, Colorado', 'Date completed: ... at 10:15 AM') is never a certification's name, and
    the line under it is no name either. LinkedIn Learning puts the course's name over that line, on one line or two.
    A list's line that starts with a date is still read as written (the person fixes it), never dropped."""
    from app.parsing.certificates import read_certificate_text

    def rows(text: str, person: str = "Taylor Quinn") -> list[tuple[str, str, str]]:
        return [(c.name, c.issuer, c.year) for c in read_certificate_text(text, person)]

    head = "Certificate of Completion\nCongratulations, Taylor Quinn\n"
    done = "Course completed on Mar 15, 2024 at 10:15AM UTC • 2 hours 30 min\n"
    tail = ("By continuing to learn, you have expanded your perspective, sharpened your skills, and made yourself even "
            "more in demand.\nHead of Content Strategy, Learning\nLinkedIn Learning\nCertificate Id: AbCdEf123456\n")
    course = [("Learning Python", "LinkedIn Learning", "Mar 2024")]
    assert rows(head + "Learning Python\n" + done + tail) == course
    assert rows(head + "Learning Python\n" + done + tail, "Tay Quinn") == course  # the resume spells it another way
    assert rows(head + "Learning Python\nCourse completed on\nMar 15, 2024 at 10:15AM UTC • 2 hours 30 min\n"
                + tail) == course  # the date on a line of its own
    assert rows(head + "Contoso Data Pipelines: Streaming, Batch Jobs and\nQuality Checks\n" + done + tail) == [
        ("Contoso Data Pipelines: Streaming, Batch Jobs and Quality Checks", "LinkedIn Learning", "Mar 2024")]
    assert rows(head + done + tail, "") == []  # no course line: 'Congratulations, ...' is the person's, never the name
    awarded = ("CERTIFICATE OF ACHIEVEMENT\nContoso Certified Data Analyst\n"
               "Awarded on March 15, 2024 in Denver, Colorado\nContoso Academy\n")
    assert rows(awarded) == [("Contoso Certified Data Analyst", "Contoso Academy", "Mar 2024")]
    completed = ("CERTIFICATE OF COMPLETION\nTaylor Quinn\nFabrikam Data Fundamentals\n"
                 "Date completed: March 15, 2024 at 10:15 AM\nFabrikam Training Institute\n")
    assert rows(completed) == [("Fabrikam Data Fundamentals", "Fabrikam Training Institute", "Mar 2024")]
    under = ("CERTIFICATE OF COMPLETION\nTaylor Quinn\nIntroduction to Data Engineering\nCompleted on March 15, 2024\n"
             "Tailspin University\n")
    assert "Tailspin University" not in [name for name, _issuer, _year in rows(under)]
    listed = rows("Mar 2024 AWS Certified Solutions Architect – Associate\n"
                  "03/2024 Certified Kubernetes Administrator (CKA)\n")
    assert len(listed) == 2 and listed[0][0].endswith("AWS Certified Solutions Architect – Associate") \
        and listed[1][0].endswith("Certified Kubernetes Administrator (CKA)")


@pytest.mark.parametrize("dates, earned, expires", [
    ("Exp. Date: 03/15/2027\nCertification Date: 03/15/2024", "Mar 2024", "Mar 2027"),
    ("Certification Date: 03/15/2024   Exp. Date: 03/15/2027", "Mar 2024", "Mar 2027"),
    ("Exp Date: 03/15/2027", "", "Mar 2027"),
    ("EXP.DATE 03/15/2027", "", "Mar 2027"),
    ("Expire Date: March 15, 2027\nIssue Date: March 15, 2024", "Mar 2024", "Mar 2027"),
    ("Expired Date: 15/03/2027\nDate of issue: 15/03/2024", "Mar 2024", "Mar 2027"),
    ("Renewal Due Date: March 15, 2027\nCertified: March 15, 2024", "Mar 2024", "Mar 2027"),
    ("Valid Until Date: March 15, 2027", "", "Mar 2027"),
    ("Issue Date   Exp. Date\nMarch 15, 2024   March 15, 2027", "Mar 2024", "Mar 2027"),
])
def test_an_expiry_label_that_ends_in_date_gives_the_date_it_expires(dates, earned, expires):
    """'Exp. Date', 'Expire Date', 'Renewal Due Date': the 'Date' at the end is part of the expiry's label, so the date
    it expires is never read as the date it was earned. An earned date the file does not show stays empty."""
    from app.parsing.certificates import read_certificate_text

    text = ("This is to certify that\nTaylor Quinn\nhas successfully completed the requirements for\n"
            f"Fabrikam Certified Network Technician\n{dates}\nFabrikam Institute\n")
    assert [(c.name, c.issuer, c.year, c.expires) for c in read_certificate_text(text, "Taylor Quinn")] == [
        ("Fabrikam Certified Network Technician", "Fabrikam Institute", earned, expires)]


def test_exp_date_in_a_certificate_pdf_and_in_a_list(client):
    """A certificate PDF with 'Exp. Date' on the left and 'Certification Date' on the right, and a list whose entries
    have an 'Exp. Date' line: each gets the date it was earned first, then the date it expires."""
    resume_id = taylor(client)
    pdf = certificate_pdf("Fabrikam Institute", "This is to certify that", "Taylor Quinn",
                          "has successfully completed the requirements for", "Fabrikam Certified Network Technician",
                          ("Exp. Date: 03/15/2027", "Certification Date: 03/15/2024"))
    assert answer(client, resume_id, [("fabrikam.pdf", pdf)])["lines"] == [
        "Fabrikam Certified Network Technician | Fabrikam Institute | Mar 2024 - Mar 2027"]
    listed = ("Contoso Certified Data Analyst\nIssue Date: 03/15/2024   Exp. Date: 03/15/2027\n"
              "Fabrikam Certified Network Technician\nIssue Date: 11/20/2023   Exp Date: 11/20/2026\n")
    assert answer(client, resume_id, [("list.txt", listed.encode())])["lines"] == [
        "Contoso Certified Data Analyst | Mar 2024 - Mar 2027",
        "Fabrikam Certified Network Technician | Nov 2023 - Nov 2026"]


def test_a_list_line_with_an_expiry_word_in_its_name_is_never_dropped():
    """'(Exp 2027)' or '(Expired 2023)' after a name stays in the name (the box's own reader leaves it there): the row
    is kept for the person to fix, never dropped."""
    from app.parsing.certificates import read_certificate_text

    text = ("My certifications\nProject Management Professional (PMP) (Exp 2027)\n"
            "AWS Certified Developer – Associate (Expired 2023)\n")
    assert len(read_certificate_text(text, "Taylor Quinn")) == 2


def test_a_passing_grade_in_never_starts_the_name():
    """edX writes 'received a passing grade in' before the course's name: the name never starts with 'grade in'. So
    it is with 'passing grades in the' and 'a passing score on the', on the name's line or over it. A name that starts
    with 'Grade' stays whole, and 'passing the ... exam' still gives the name after it."""
    from app.parsing.certificates import read_certificate_text

    def rows(*lines: str) -> list[tuple[str, str, str]]:
        return [(c.name, c.issuer, c.year) for c in read_certificate_text("\n".join(lines), "Taylor Quinn")]

    assert rows("This is to certify that Taylor Quinn successfully completed and received a passing grade in TU101x: "
                "Introduction to Data Science", "a course of study offered by TailspinX", "Issued March 15, 2024") == [
        ("TU101x: Introduction to Data Science", "TailspinX", "Mar 2024")]
    assert rows("This is to certify that", "Taylor Quinn", "successfully completed and received passing grades in the",
                "Professional Certificate Program in Data Engineering", "a program of study offered by TailspinX",
                "Issued March 15, 2024") == [
        ("Professional Certificate Program in Data Engineering", "TailspinX", "Mar 2024")]
    assert rows("This certifies that", "Taylor Quinn", "has achieved a passing score on the",
                "Contoso Certified Data Analyst exam", "Date: March 15, 2024") == [
        ("Contoso Certified Data Analyst", "", "Mar 2024")]
    assert rows("This is to certify that", "Taylor Quinn", "has been recognized for passing Grade 10 Mathematics",
                "Awarded March 15, 2024") == [("Grade 10 Mathematics", "", "Mar 2024")]
    assert rows("Presented to Taylor Quinn", "in recognition of passing the AWS Certified Developer – Associate exam",
                "Issued: March 15, 2024") == [
        ("AWS Certified Developer – Associate", "Amazon Web Services", "Mar 2024")]


def test_a_badge_pages_issued_by_line_gives_the_issuer(client):
    """A badge page saved as PDF (the badge's name, 'Issued by <issuer>', then its dates, with or without a colon): the
    issuer is the one after 'Issued by', also when its name holds 'Certification', and Save reads the line back."""
    microsoft = certificate_pdf("Microsoft Certified: Azure Fundamentals", "Issued by Microsoft",
                                "Issued on Mar 15, 2024", "Expires on Mar 15, 2027", landscape=False)
    aws = certificate_pdf("AWS Certified Cloud Practitioner",
                          "Issued by Amazon Web Services Training and Certification",
                          "Issued on: Mar 15, 2024", "Expires on: Mar 15, 2027", landscape=False)
    data = answer(client, taylor(client), [("azure.pdf", microsoft), ("aws.pdf", aws)])
    assert data["lines"] == [
        "Microsoft Certified: Azure Fundamentals | Microsoft | Mar 2024 - Mar 2027",
        "AWS Certified Cloud Practitioner | Amazon Web Services Training and Certification | Mar 2024 - Mar 2027"]
    assert [Certification(**row) for row in data["certifications"]] == read_certification_list(
        "\n".join(data["lines"]))


def test_an_issued_by_line_in_a_list_is_the_issuer_of_the_one_above():
    """'Issued by <issuer>' ('Offered by', 'Certified by' ...) under a name, or under its dates, is that one's issuer,
    and a date after it is its date; a name that has its own issuer keeps it, and a name's own date stays its date.
    The line is never a certification of its own, nor a certificate's name."""
    from app.parsing.certificates import read_certificate_text

    text = ("Certified Kubernetes Administrator (CKA)\nIssued by The Linux Foundation\nIssued on January 10, 2023\n"
            "Contoso Certified Data Analyst\nIssued on March 2, 2022\nIssued by Contoso Academy\n"
            "Microsoft Certified: Azure Fundamentals\nIssued by Microsoft on March 15, 2024\n"
            "AWS Certified Cloud Practitioner Mar 2024\nOffered by Amazon Web Services\n"
            "Lean Six Sigma Green Belt | Fabrikam Quality Institute\nCertified by Contoso\n"
            "Data Visualization Fundamentals, issued by Contoso Academy, 2021\n")
    assert [(c.name, c.issuer, c.year) for c in read_certificate_text(text, "Taylor Quinn")] == [
        ("Certified Kubernetes Administrator (CKA)", "The Linux Foundation", "Jan 2023"),
        ("Contoso Certified Data Analyst", "Contoso Academy", "Mar 2022"),
        ("Microsoft Certified: Azure Fundamentals", "Microsoft", "Mar 2024"),
        ("AWS Certified Cloud Practitioner", "Amazon Web Services", "Mar 2024"),
        ("Lean Six Sigma Green Belt", "Fabrikam Quality Institute", ""),
        ("Data Visualization Fundamentals", "Contoso Academy", "2021")]
    # one certificate: a badge whose name has no credential word, or no name over the 'Issued by' line
    no_credential_word = ("AWS Knowledge: Cloud Essentials\n"
                          "Issued by Amazon Web Services Training and Certification\nIssued on: Mar 15, 2024")
    no_name = "Taylor Quinn\nhas earned the badge\nIssued by Contoso Academy\nIssued on: Mar 15, 2024"
    assert read_certificate_text(no_credential_word, "Taylor Quinn") == []
    assert read_certificate_text(no_name, "Taylor Quinn") == []


def test_a_list_that_says_how_one_was_earned_stays_a_list():
    """A person's own note under a line ('Obtained by successfully passing the CLF-C02 exam') is no certificate's
    sentence: the list keeps each certification, with its issuer and dates."""
    from app.parsing.certificates import read_certificate_text

    text = ("Licenses & certifications\nAWS Certified Cloud Practitioner\nAmazon Web Services (AWS)\n"
            "Issued Mar 2024 · Expires Mar 2027\nObtained by successfully passing the CLF-C02 exam\n"
            "CompTIA Security+\nCompTIA\nIssued Feb 2022 · Expires Feb 2025\n")
    assert [(c.name, c.issuer, c.year, c.expires) for c in read_certificate_text(text, "Taylor Quinn")] == [
        ("AWS Certified Cloud Practitioner", "Amazon Web Services (AWS)", "Mar 2024", "Mar 2027"),
        ("CompTIA Security+", "CompTIA", "Feb 2022", "Feb 2025")]


# A certificate's date lines and the dates they give (earned, expires): labels over the dates or, as over a signature
# line, under them, an ID between them; read as before: an undated line over the next date's label, dates with no label
DATE_ROWS = [
    ("Issue Date   Credential ID   Expiration Date\nMar 15, 2024   CT-99812   Mar 15, 2027", ("Mar 2024", "Mar 2027")),
    ("Mar 15, 2024   Mar 15, 2027\nIssue Date   Expiration Date", ("Mar 2024", "Mar 2027")),
    ("Issue Date   Certificate No.   Expiration Date\nMar 15, 2024   TSU-2024-0315-7781   Mar 15, 2027",
     ("Mar 2024", "Mar 2027")),
    ("Credential ID   Issue Date   Expiration Date\nCT-2024-99812   Mar 15, 2024   Mar 15, 2027",
     ("Mar 2024", "Mar 2027")),
    ("Mar 15, 2024   CT-2024-99812   Mar 15, 2027\nIssue Date   Credential ID   Expiration Date",
     ("Mar 2024", "Mar 2027")),
    ("Mar 15, 2024\nIssue Date\nMar 15, 2027\nExpiration Date", ("Mar 2024", "Mar 2027")),
    ("Date of certification   Valid through\nMar 15, 2024   Mar 15, 2027", ("Mar 2024", "Mar 2027")),
    ("Issue Date\nMar 15, 2024\nExpiration Date\nMar 15, 2027", ("Mar 2024", "Mar 2027")),
    ("Mar 15, 2024\nExpiration Date\nMar 15, 2027", ("Mar 2024", "Mar 2027")),
    ("Mar 15, 2024   TSU-2024-0315-7781   Mar 15, 2027", ("", "")),
]


@pytest.mark.parametrize("dates,expected", DATE_ROWS, ids=[
    "ID column", "labels under", "ID with a year", "ID first", "ID, labels under", "stacked, labels under",
    "labels over", "stacked, labels over", "undated, then a label over a date", "no labels"])
def test_dates_by_their_labels_over_or_under_them_with_an_id_between(dates, expected):
    """A date's label is on the line over it, or under it when the dates are printed over their labels (as over a
    signature line), and an ID may stand between the dates ('Credential ID' over 'CT-99812'). A year inside the ID
    ('TSU-2024-0315-7781') is never a date, and a date never takes the label of the date under it."""
    from app.parsing.certificates import read_certificate_text

    text = ("This is to certify that\nTaylor Quinn\nhas successfully completed the requirements to be recognized as a\n"
            f"Contoso Certified Cloud Architect – Associate\n{dates}\nContoso Academy\n")
    assert [(c.name, c.year, c.expires) for c in read_certificate_text(text, "Taylor Quinn")] == [
        ("Contoso Certified Cloud Architect – Associate", *expected)]


def test_dates_printed_over_their_labels_in_a_pdf(client):
    pdf = certificate_pdf("Taylor Quinn", "has successfully completed the requirements to be recognized as a",
                          "Contoso Certified Cloud Architect – Associate", ("Mar 15, 2024", "Mar 15, 2027"),
                          ("Issue Date", "Expiration Date"), "Credential ID: TSU-2024-0315-7781")
    assert answer(client, taylor(client), [("contoso.pdf", pdf)])["lines"] == [
        "Contoso Certified Cloud Architect – Associate | Mar 2024 - Mar 2027"]


# ------------------------------------------------------------------ files the rules cannot read
def test_each_file_that_cannot_be_read_gets_its_note_and_the_others_are_read(client):
    resume_id = taylor(client)
    png = io.BytesIO()
    Image.new("RGB", (40, 20), "white").save(png, format="PNG")
    files = [("aws.pdf", AWS_PDF), ("badge.png", png.getvalue()), ("big.pdf", b"%PDF-1.4\n" + b"0" * (5 * 1024 * 1024)),
             ("scan.pdf", picture_pdf()), ("notes.docx", docx_bytes("Buy milk\nCall Contoso about the invoice")),
             ("broken.pdf", b"%PDF-1.4\nthis is not a PDF at all"), ("old.doc", b"\xd0\xcf\x11\xe0 old Word file"),
             ("scrum.pdf", SCRUM_PDF)]
    data = answer(client, resume_id, files)
    assert data["lines"] == [AWS_LINE, SCRUM_LINE]
    assert data["notes"] == [
        "badge.png: upload a PDF, Word (.docx) or TXT file.",
        "big.pdf: larger than 5 MB.",
        "scan.pdf: no text found (it is a picture or a scan), so type this one in the box.",
        "notes.docx: no certification found: type it in the box.",
        "broken.pdf: this file could not be read. Save it again as a PDF or Word file, then upload it.",
        "old.doc: upload a PDF, Word (.docx) or TXT file."]
    assert data["summary"] == "Read 2 certifications from 2 files. Check them, then click Save certifications."
    scan = answer(client, resume_id, [("scan.pdf", picture_pdf())])
    assert scan["lines"] == [] and scan["summary"] == "No certification was read. The notes below say why."


def test_a_file_is_read_as_what_it_holds_never_as_junk_lines(client):
    """A file named as text, or with no extension, is read as what it holds: a PDF saved as 'certificate' or 'Download'
    as a PDF, a Word file renamed 'list.txt' as Word. A picture renamed 'badge.txt' gets the type note and is never
    sent to the model: its bytes never become lines. A TXT saved in Windows' 'ANSI' (a dash, '®') or with zeros after
    its text is still read. By the rules and by the demo model."""
    resume_id = taylor(client)
    png, jpg = io.BytesIO(), io.BytesIO()
    Image.new("RGB", (40, 20), "white").save(png, format="PNG")
    Image.new("RGB", (40, 20), "white").save(jpg, format="JPEG")
    for reader in ("rules", DEMO):
        client.app.state.db.set_settings({"parser_model": reader})
        model = Answer(client, rows=None)
        for name in ("certificate", "Download", "aws.txt"):
            assert answer(client, resume_id, [(name, AWS_PDF)])["lines"] == [AWS_LINE], (reader, name)
        word = answer(client, resume_id, [("list.txt", docx_bytes("Project Management Professional (PMP)"))])
        assert word["lines"] == ["Project Management Professional (PMP)"], reader
        calls = model.calls
        junk = answer(client, resume_id, [("badge.txt", png.getvalue()), ("badge", png.getvalue()),
                                          ("photo.txt", jpg.getvalue())])
        assert junk["lines"] == [] and model.calls == calls, reader
        assert junk["notes"] == [f"{name}: upload a PDF, Word (.docx) or TXT file."
                                 for name in ("badge.txt", "badge", "photo.txt")]
        ansi = answer(client, resume_id, [
            ("dash.txt", "AWS Certified Developer – Associate".encode("cp1252")),
            ("scrum.txt", "Certified ScrumMaster® | Scrum Alliance | 2023".encode("cp1252")),
            ("padded.txt", b"Certified Kubernetes Administrator (CKA) | The Linux Foundation | 2023\n" + b"\0" * 300)])
        assert ansi["notes"] == [] and len(ansi["lines"]) == 3, (reader, ansi)
        assert ansi["lines"][0].startswith("AWS Certified Developer ") and ansi["lines"][0].endswith(" Associate")
        assert ansi["lines"][1].startswith("Certified ScrumMaster") and ansi["lines"][1].endswith(
            " | Scrum Alliance | 2023")
        assert ansi["lines"][2] == "Certified Kubernetes Administrator (CKA) | The Linux Foundation | 2023"


def test_at_most_10_files_are_read_in_one_upload(client):
    names = ["Certified Kubernetes Administrator (CKA)", "Certified Kubernetes Application Developer (CKAD)",
             "Certified ScrumMaster (CSM)", "Project Management Professional (PMP)", "CompTIA Security+",
             "CompTIA Network+", "Cisco Certified Network Associate", "Salesforce Certified Administrator",
             "Microsoft Certified: Azure Fundamentals", "Google Cloud Certified Associate Cloud Engineer",
             "Oracle Certified Associate, Java SE 8 Programmer"]
    files = [(f"cert{index}.txt", f"{name} | Contoso | 2023".encode()) for index, name in enumerate(names, 1)]
    data = answer(client, taylor(client), files)
    assert data["lines"] == [f"{name} | Contoso | 2023" for name in names[:10]]
    assert data["notes"] == ["cert11.txt: not read. Upload at most 10 files at once."]
    assert data["summary"] == "Read 10 certifications from 10 files. Check them, then click Save certifications."


def crafted_docx(body: str) -> bytes:
    """A Word file whose body starts with `body` (XML), before one credential's line: what a crafted upload can hold."""
    doc = Document()
    doc.add_paragraph("Certified Kubernetes Administrator (CKA)")
    buffer = io.BytesIO()
    doc.save(buffer)
    source, out = zipfile.ZipFile(io.BytesIO(buffer.getvalue())), io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename == "word/document.xml":
                data = data.replace(b"<w:body>", b"<w:body>" + body.encode(), 1)
            target.writestr(info, data)
    return out.getvalue()


def test_crafted_word_files_are_read_or_refused_quickly():
    """Small uploads that unzip to a huge or tangled Word file. Each took from 2 seconds to minutes (every line read,
    every run read, the cell above found again for each merged cell, a cell repeated for each column it spans); now
    each is read, or refused with the 'could not be read' note, in under a second."""
    from app.parsing.certificates import BROKEN_NOTE, certificate_text

    def cell(text: str) -> str:
        return f"<w:tc><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:tc>"

    line = "<w:p><w:r><w:t>Certified Kubernetes Administrator (CKA)</w:t></w:r></w:p>"
    top = '<w:tc><w:tcPr><w:vMerge w:val="restart"/></w:tcPr><w:p/></w:tc>' * 63
    below = "<w:tc><w:tcPr><w:vMerge/></w:tcPr><w:p/></w:tc>" * 63
    crafted = {  # what the file holds: (its body, what reading it gives: the CKA line, some text, or the note)
        "11 MB of lines": (line * 150_000, "note"),
        "a line of 400,000 empty runs": ("<w:p>" + "<w:r/>" * 400_000 + "</w:p>", "note"),
        "190,000 empty lines": (line + "<w:p/>" * 190_000, "line"),
        "a row of 20,000 cells": ("<w:tbl><w:tblGrid/><w:tr>" + "<w:tc><w:p/></w:tc>" * 20_000 + "</w:tr></w:tbl>",
                                  "line"),
        "40 rows merged down": (f"<w:tbl><w:tblGrid/><w:tr>{top}</w:tr>" + f"<w:tr>{below}</w:tr>" * 40 + "</w:tbl>",
                                "line"),
        "a span of 20 million columns": (('<w:tbl><w:tblGrid/><w:tr><w:tc><w:tcPr><w:gridSpan w:val="20000000"/>'
                                          "</w:tcPr><w:p/></w:tc></w:tr></w:tbl>"), "line"),
        "a cell of 3 MB": (f"<w:tbl><w:tblGrid/><w:tr>{cell('Certification')}{cell('A-' * 1_500_000)}</w:tr></w:tbl>",
                           "text"),
        "200 tables of dates": (f"<w:tbl><w:tblGrid/><w:tr>{cell('Mar 15, 2024 - ' * 3_000)}</w:tr></w:tbl>" * 200,
                                "text")}
    for name, (body, gives) in crafted.items():
        data = crafted_docx(body)
        started = time.perf_counter()
        if gives == "note":
            with pytest.raises(ValueError) as refused:
                certificate_text(data, "crafted.docx")
            assert str(refused.value) == BROKEN_NOTE, name
        else:
            text = certificate_text(data, "crafted.docx")
            assert text and (gives == "text" or "Certified Kubernetes Administrator (CKA)" in text), name
        assert time.perf_counter() - started < 1.0, name


def test_a_word_file_that_unzips_to_more_than_10_mb_is_refused_before_it_is_read(monkeypatch):
    """python-docx never reads it: reading 50 MB of Word XML took 16 seconds and 500 MB, as the resume upload's limit
    allows."""
    from app.parsing import certificates

    parsed, read_docx = [], certificates.open_docx
    monkeypatch.setattr(certificates, "open_docx", lambda data: parsed.append(len(data)) or read_docx(data))
    line = "<w:p><w:r><w:t>Certified Kubernetes Administrator (CKA)</w:t></w:r></w:p>"
    with pytest.raises(ValueError) as refused:
        certificates.certificate_text(crafted_docx(line * 150_000), "big.docx")
    assert str(refused.value) == certificates.BROKEN_NOTE and parsed == []
    assert "Certified Kubernetes Administrator (CKA)" in certificates.certificate_text(crafted_docx(line), "cka.docx")
    assert len(parsed) == 1


def test_merged_cells_of_a_word_table_are_read_as_before():
    """A heading across two columns comes once; an issuer merged down over two rows is read on both rows, so each
    row keeps its issuer (as python-docx's row.cells gives them)."""
    from app.parsing.certificates import _table_rows

    doc = Document()
    table = doc.add_table(rows=4, cols=3)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "Certification and issuer"
    table.cell(1, 1).merge(table.cell(2, 1)).text = "Amazon Web Services"
    cells = {(0, 2): "Date earned", (1, 0): "AWS Certified Solutions Architect – Associate", (1, 2): "Mar 2024",
             (2, 0): "AWS Certified Developer – Associate", (2, 2): "Jun 2023", (3, 0): "Certified ScrumMaster (CSM)",
             (3, 1): "Scrum Alliance", (3, 2): "2022"}
    for (row, column), text in cells.items():
        table.cell(row, column).text = text
    buffer = io.BytesIO()
    doc.save(buffer)
    read = Document(io.BytesIO(buffer.getvalue())).tables[0]
    assert list(_table_rows(read)) == [
        ["Certification and issuer", "Date earned"],
        ["AWS Certified Solutions Architect – Associate", "Amazon Web Services", "Mar 2024"],
        ["AWS Certified Developer – Associate", "Amazon Web Services", "Jun 2023"],
        ["Certified ScrumMaster (CSM)", "Scrum Alliance", "2022"]]
    assert list(_table_rows(read)) == [[cell.text for cell in unique(row.cells)] for row in read.rows]


def unique(cells) -> list:
    """python-docx's cells of a row, a merged cell once (as the upload's reading used to read them)."""
    kept: list = []
    for cell in cells:
        if not any(cell._tc is other._tc for other in kept):
            kept.append(cell)
    return kept


def test_a_long_word_file_gives_the_same_first_24000_characters():
    """A Word file is read only until there is more text than is kept: what is kept does not change."""
    from app.parsing.certificates import MAX_CHARS, certificate_text

    text = "\n".join("" if n % 3 == 2 else f"Fabrikam Certified Data Analyst {n} | Contoso | 2021" for n in range(3000))
    assert certificate_text(docx_bytes(text), "long.docx") == text.strip()[:MAX_CHARS]


def test_an_uploads_files_are_read_one_at_a_time(client, monkeypatch):
    """Each file's text is read after the one before, as a resume upload reads one file: a crafted Word file can hold
    hundreds of MB while it is read. The model calls still go together (see
    test_each_files_reading_is_recorded_as_a_cost)."""
    from app.parsing import certificates

    read_text, guard, flying, most = certificates.certificate_text, threading.Lock(), [0], [0]

    def counted(data: bytes, filename: str) -> str:
        with guard:
            flying[0] += 1
            most[0] = max(most[0], flying[0])
        try:
            time.sleep(0.05)
            return read_text(data, filename)
        finally:
            with guard:
                flying[0] -= 1

    monkeypatch.setattr(certificates, "certificate_text", counted)
    names = ["CompTIA Security+", "CompTIA Network+", "Certified ScrumMaster (CSM)"]
    files = [(f"cert{number}.txt", f"{name} | Contoso | 2023".encode()) for number, name in enumerate(names, 1)]
    assert answer(client, taylor(client), files)["lines"] == [f"{name} | Contoso | 2023" for name in names]
    assert most[0] == 1


def test_an_upload_needs_a_file(client):
    response = client.post(f"/api/resumes/{taylor(client)}/certifications/read", data={"text": ""})
    assert response.status_code == 422 and response.json()["detail"] == "Choose at least one file."


# ------------------------------------------------------------------ the box: added once, saved only by Save
def test_one_already_in_the_box_or_in_two_files_is_added_once(client):
    resume_id = taylor(client)
    box = "AWS Certified Solutions Architect - Associate, Amazon Web Services, 2024\nPMP"
    typed = b"Certified ScrumMaster (CSM), Scrum Alliance, Mar 2024"
    data = answer(client, resume_id, [("aws.pdf", AWS_PDF), ("scrum.pdf", SCRUM_PDF), ("scrum.txt", typed)], box)
    assert data["lines"] == [SCRUM_LINE]
    assert data["notes"] == ["aws.pdf: already in the box.", "scrum.txt: already in the box."]
    assert data["summary"] == ("Read 2 certifications from 3 files. 1 was already in the box. Check them, then click "
                               "Save certifications.")
    every = answer(client, resume_id, [("aws.pdf", AWS_PDF)], box + "\n" + SCRUM_LINE)
    assert every["lines"] == [] and every["summary"] == "Read 1 certification from 1 file. It is already in the box."


def test_nothing_is_saved_until_save_certifications(client):
    resume_id = taylor(client)
    db = client.app.state.db
    before = (client.get("/api/resumes").json(), db.list_runs())
    data = answer(client, resume_id, [(f"{issuer}.pdf", pdf) for issuer, (pdf, _line) in list(LAYOUTS.items())[:10]])
    assert len(data["lines"]) == 10
    assert (client.get("/api/resumes").json(), db.list_runs()) == before  # the box is filled on the page only
    saved = client.put(f"/api/resumes/{resume_id}/certifications",
                       json={"text": "\n".join(data["lines"]), "loaded": []})
    assert saved.status_code == 200, saved.text
    assert saved.json()["resume"]["profile"]["certifications"] == data["certifications"]


def test_the_added_lines_read_back_as_the_same_rows(client):
    """Each line is written as the page's asText writes a saved one, so Save certifications reads it back as the very
    row that was read (read_certification_list), whatever the file was."""
    resume_id = taylor(client)
    box = "Certified Information Systems Security Professional (CISSP) | ISC2 | 2019"
    files = [(f"{issuer}.pdf", pdf) for issuer, (pdf, _line) in LAYOUTS.items()][:9] + [
        ("table.docx", table_docx([("Certification", "Issued by", "Issue date", "Expiry date"),
                                   ("Databricks Certified Data Engineer Associate", "Databricks", "2023-11-02",
                                    "2025-11-02")]))]
    data = answer(client, resume_id, files, box)
    rows = [Certification(**row) for row in data["certifications"]]
    assert len(rows) == 10 and read_certification_list("\n".join(data["lines"])) == rows
    saved = client.put(f"/api/resumes/{resume_id}/certifications",
                       json={"text": box + "\n" + "\n".join(data["lines"]), "loaded": []}).json()
    assert [Certification(**row) for row in saved["resume"]["profile"]["certifications"]] == [
        *read_certification_list(box), *rows]


# A certificate for a credential whose name starts with a word of LinkedIn's dates line ('Issued Mar 2024 · Expires
# Mar 2027'), which Save certifications leaves out
EVP_PDF = certificate_pdf("Fabrikam Cost Engineering Association", "This certifies that", "Taylor Quinn",
                          "has met the requirements and has earned the title of", "Earned Value Professional (EVP)",
                          "Certification Date: March 15, 2024", "Expiration Date: March 15, 2027")


def test_a_name_save_would_leave_out_is_never_added(client):
    """Save certifications leaves out a line that starts with 'Issued', 'Earned' or 'Obtained' (it reads it as
    LinkedIn's dates line) and a line whose name has no Latin letters. Such a name is never added: the file gets its
    note, and in a list it never gives its dates to the one above. LinkedIn's own dates lines still do."""
    resume_id = taylor(client)
    data = answer(client, resume_id, [("evp.pdf", EVP_PDF)])
    assert data["lines"] == [] and data["notes"] == ["evp.pdf: no certification found: type it in the box."]
    other_letters = ("Contoso Information Security Board\nThis is to certify that\nTaylor Quinn\n"
                     "has passed the examination and is hereby recognized as a\n情報処理安全確保支援士\n"
                     "Issue Date: April 1, 2024\n")
    assert answer(client, resume_id, [("board.txt", other_letters.encode())])["lines"] == []
    listed = ("PMP | Project Management Institute\n"
              "Earned Value Professional (EVP) | Fabrikam Cost Engineering Association | Mar 2022 - Mar 2025\n"
              "Certified Kubernetes Administrator (CKA)\nThe Linux Foundation\nIssued Mar 2024 · Expires Mar 2027\n")
    assert answer(client, resume_id, [("list.txt", listed.encode())])["lines"] == [
        "PMP | Project Management Institute",
        "Certified Kubernetes Administrator (CKA) | The Linux Foundation | Mar 2024 - Mar 2027"]


def test_each_row_kept_is_one_save_reads_back_as_itself():
    """Whatever the reader found, a row it keeps is written so that Save certifications reads its line back as that
    very row; a name Save would leave out is never kept."""
    from app.parsing.certificates import _tidy, box_line

    left_out = ["Earned Value Professional (EVP)", "Issued Certification Program", "Obtained Skills Badge Program",
                "No Expiration Certificate Program", "情報処理安全確保支援士"]
    kept_names = ["Certified Analyst - 2023", "Oracle Certified Professional, Java SE 11 Developer",
                  "Windows Server 2016 Specialist"]
    for name in left_out + kept_names:
        for issuer in ("", "Fabrikam (Global)", "Contoso, Inc."):
            for year, expires in (("", ""), ("Mar 2024", "Mar 2027"), ("", "Mar 2027"), ("03/2024", "")):
                row = _tidy(Certification(name=name, issuer=issuer, year=year, expires=expires), ["Taylor Quinn"])
                assert (row is None) == (name in left_out), (name, issuer, year, expires)
                assert row is None or read_certification_list(box_line(row)) == [row], row


def test_only_the_owner_can_read_certificates_into_a_resumes_box(client, user_client):
    resume_id = taylor(client)  # the admin's
    db = client.app.state.db
    db.set_settings({"parser_model": DEMO})
    model = Answer(client, rows=None)
    refused = read(user_client, resume_id, [("aws.pdf", AWS_PDF)])
    assert refused.status_code == 404 and refused.json()["detail"] == "Resume not found."
    assert model.calls == 0 and db.list_runs() == []  # nothing read, nothing spent
    other_site = client.post(f"/api/resumes/{resume_id}/certifications/read", files=[("files", ("aws.pdf", AWS_PDF))],
                             headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"})
    assert other_site.status_code == 403 and model.calls == 0
    own = answer(user_client, taylor(user_client), [("aws.pdf", AWS_PDF)])
    assert own["lines"] == [AWS_LINE] and own["method"] == ""  # a user is never told which model read it


def test_the_profile_page_has_the_upload_button(client):
    page = client.get("/profile").text
    assert "text: 'Upload certificates (PDF or Word)'" in page
    assert "accept: '.pdf,.docx,.txt', multiple: true" in page and "/certifications/read" in page
    assert ("'Or upload your certificates (PDF or Word files with text): what is read is '\n"
            "      + 'added here for you to check and save.'") in page
    # the help text that was there, with the link each line may end with
    assert ("'Paste the certifications this person has passed, one per line: name | issuer | date earned - date it '\n"
            "      + 'expires | link (rows copied from a table work too).") in page


PROFILE_PAGE = Path(__file__).parents[1] / "app/web/templates/profile.html"
# Runs the Profile page's whole script with the stand-ins of test_link_choice.py: chooses a file in the box, draws the
# list again while the file is read (another resume upload finished), then answers the read. Prints what the box shows
# at each step, and each time the Upload button is given the focus back.
READ_HARNESS = DOM + r"""
(async () => {
  const [path, where] = process.argv.slice(2);
  const page = fs.readFileSync(path, 'utf8');
  const code = page.slice(page.indexOf('<script>') + '<script>'.length, page.lastIndexOf('</script>'))
    .replace('{{ certifications_on | tojson }}', 'false');
  const { $, $$ } = documentOf();
  const resume = { id: 7, created_at: '2026-11-20T10:00:00+00:00', filename: 'taylor.docx', read_with: '',
    warnings: [], expired: [],
    profile: { name: 'Taylor Quinn', contact: {}, certifications: [], education: [], companies: [] } };
  let answerRead;
  const api = async (path, options = {}) => {
    if (path === '/api/resumes' && !options.method) return { resumes: [resume] };
    if (path === '/api/resumes/7/certifications/read') return new Promise(resolve => { answerRead = resolve; });
    throw new Error(`No stand-in for ${path}`);
  };
  const doc = { addEventListener() {}, body: node('body') };
  doc.activeElement = doc.body;  // the Upload button was turned off, so the browser moved the focus to the page
  const profile = new Function('$', '$$', 'el', 'api', 'notice', 'ME', 'window', 'document', 'confirm', 'alert',
    'FormData', code + '\nreturn { load };')($, $$, el, api, notice, { id: '1', admin: false },
    { addEventListener() {} }, doc, () => false, () => {}, class { append() {} });
  await settle();
  const box = () => $$('.cert-list')[0];
  const seen = () => ({ status: $('.cert-status', box()).textContent,
    role: $('.cert-status', box()).attributes.role || '', off: $('.cert-upload', box()).disabled,
    open: box().open || 'open' in box().attributes, text: $('textarea', box()).value });
  const out = {};
  const pick = $$('input', box()).find(input => input.attributes.type === 'file');
  pick.files = [{ name: 'aws.pdf' }];
  await fire(pick, 'change');
  out.reading = seen();
  await profile.load();
  out.drawnAgain = seen();
  const focused = [];
  $('.cert-upload', box()).focus = options => focused.push(options || null);
  if (where === 'elsewhere') doc.activeElement = $('textarea', box());  // the person is typing in the box meanwhile
  answerRead({ lines: ['AWS Certified Cloud Practitioner | Amazon Web Services | Mar 2024 - Mar 2027'], notes: [],
    summary: 'Read 1 certification from 1 file. Check them, then click Save certifications.' });
  await settle();
  out.read = { ...seen(), focused };
  await profile.load();  // drawn again after the read: the button is on, no 'Reading…'
  out.drawnAfter = { status: seen().status, off: seen().off };
  console.log(JSON.stringify(out));
})().catch(err => { console.error(err); process.exit(1); });
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="runs the Profile page's own script with Node.js")
@pytest.mark.parametrize("where", ["page", "elsewhere"])
def test_the_box_says_reading_until_the_files_are_read(tmp_path, where):
    """'Reading…' and the Upload button turned off stay until the answer comes, also when the list is drawn again
    meanwhile (another resume upload finished), so the same files cannot be sent twice. A screen reader reads the
    status out (role=status). Then the button gets the keyboard's place back, without moving the page, unless the
    person is in another box."""
    (tmp_path / "read.js").write_text(READ_HARNESS, encoding="utf-8")
    run = subprocess.run(["node", str(tmp_path / "read.js"), str(PROFILE_PAGE), where],
                         capture_output=True, text=True, timeout=60, check=False)
    assert run.returncode == 0, run.stderr
    seen = json.loads(run.stdout)
    reading = {"status": "Reading…", "role": "status", "off": True, "text": ""}
    assert {key: seen["reading"][key] for key in reading} == reading
    assert seen["drawnAgain"] == {**reading, "open": True}
    assert seen["read"] == {"status": "Read 1 certification from 1 file. Check them, then click Save certifications.",
                            "role": "status", "off": False, "open": True,
                            "text": "AWS Certified Cloud Practitioner | Amazon Web Services | Mar 2024 - Mar 2027",
                            "focused": [{"preventScroll": True}] if where == "page" else []}
    assert seen["drawnAfter"] == {"status": "", "off": False}


@pytest.mark.skipif(shutil.which("node") is None, reason="runs the Profile page's own script with Node.js")
@pytest.mark.parametrize("edited", [False, True])
def test_the_box_adds_a_files_link_to_a_line_it_holds_without_one(tmp_path, edited):
    """The box holds two saved certifications without links; the read gives the link of each (and maybe a new line):
    the box then shows each line with its link at its end, as the box writes one, and the new line under them. A line
    the person changed while the files were read gets none."""
    edit = "$('textarea', box()).value = $('textarea', box()).value.replace('| 2020', '| Feb 2020');\n  "
    aws = "AWS Certified Cloud Practitioner | Amazon Web Services | Mar 2024 - Mar 2027"
    new = f"'{aws}'"
    harness = READ_HARNESS.replace(
        "certifications: [], education", "certifications: [{ name: 'CKAD', issuer: 'The Linux Foundation', "
        "year: '2024', expires: '', url: '' }, { name: 'CSM', issuer: 'Scrum Alliance', year: '2020', expires: '', "
        "url: '' }], education").replace(
        f"answerRead({{ lines: [{new}], notes: [],",
        (edit if edited else "") + f"answerRead({{ lines: [{new if edited else ''}], links: [{{ line: "
        "'CKAD | The Linux Foundation | 2024', url: 'https://b.example/1' }, { line: 'CSM | Scrum Alliance | 2020', "
        "url: 'https://b.example/2' }], notes: [],")
    assert harness.count("links: [{ line") == 1 and harness.count("url: '' }], education") == 1
    (tmp_path / "read.js").write_text(harness, encoding="utf-8")
    run = subprocess.run(["node", str(tmp_path / "read.js"), str(PROFILE_PAGE), "page"],
                         capture_output=True, text=True, timeout=60, check=False)
    assert run.returncode == 0, run.stderr
    ckad, csm = "CKAD | The Linux Foundation | 2024 | https://b.example/1", "CSM | Scrum Alliance | 2020"
    assert json.loads(run.stdout)["read"]["text"] == "\n".join(
        [ckad, "CSM | Scrum Alliance | Feb 2020", aws] if edited else [ckad, f"{csm} | https://b.example/2"])


# ------------------------------------------------------------------ the model reader
class Answer(LLMClient):
    """The Base-resume reader's model in these tests (Settings: the demo model): each certificate file is answered with
    `rows`, or as the demo model answers when `rows` is None (the rules); `error` is raised instead. Counts the calls
    and the most calls in flight at once."""

    def __init__(self, client, rows: list[dict] | None, error: Exception | None = None, pause: float = 0.0,
                 together: int = 0):
        self.inner = FakeClient(client.app.state.registry.get(DEMO))
        self.rows, self.error, self.pause = rows, error, pause
        self.together = together  # each call waits (up to 5 s) until this many are in flight: no race on a busy machine
        self.calls = self.flying = self.most = 0
        self.all_in = asyncio.Event()
        client.app.state.router.overrides[DEMO] = self

    async def generate_structured(self, **kwargs) -> LLMResult:
        self.calls += 1
        self.flying += 1
        self.most = max(self.most, self.flying)
        try:
            if self.together:
                if self.flying >= self.together:
                    self.all_in.set()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.all_in.wait(), 5)
            await asyncio.sleep(self.pause)
            if self.error is not None:
                raise self.error
            if self.rows is None:
                return await self.inner.generate_structured(**kwargs)
            return LLMResult(data={"certifications": self.rows}, usage=Usage(120, 40), served_model=DEMO)
        finally:
            self.flying -= 1


@pytest.fixture
def model_reader(client):
    client.app.state.db.set_settings({"parser_model": DEMO})
    return client


def test_the_demo_model_reads_them_as_the_rules_do(model_reader):
    client = model_reader
    files = [(f"{issuer}.pdf", pdf) for issuer, (pdf, _line) in LAYOUTS.items()][:10]
    data = answer(client, taylor(client), files)
    assert data["method"] == f"model:{DEMO}" and data["notes"] == []
    assert data["lines"] == [line for _pdf, line in list(LAYOUTS.values())[:10]]


def test_a_models_rows_are_added_as_written_in_the_boxs_format(model_reader):
    client = model_reader
    Answer(client, rows=[{"name": "AWS Certified Solutions Architect – Associate", "issuer": "AWS",
                          "year": "Mar 15, 2024", "expires": "Mar 15, 2027"}])
    data = answer(client, taylor(client), [("aws.pdf", AWS_PDF)])
    assert data["lines"] == ["AWS Certified Solutions Architect – Associate | AWS | Mar 2024 - Mar 2027"]
    assert data["method"] == f"model:{DEMO}" and data["notes"] == []


def test_a_models_issuer_named_like_a_web_address_is_kept_but_a_link_is_not(model_reader):
    """The model copies the issuer as the file writes it: 'Scrum.org' is kept; a link it gives in its place (the
    certificate's 'Verify at' address) is left out."""
    client = model_reader
    resume_id = taylor(client)
    pspo = certificate_pdf("Scrum.org", "Taylor Quinn", "has successfully passed the",
                           "Professional Scrum Product Owner I (PSPO I)", "Date of certification: March 15, 2024")
    Answer(client, rows=[{"name": "Professional Scrum Product Owner I (PSPO I)", "issuer": "Scrum.org",
                          "year": "March 15, 2024", "expires": ""}])
    assert answer(client, resume_id, [("pspo.pdf", pspo)])["lines"] == [
        "Professional Scrum Product Owner I (PSPO I) | Scrum.org | Mar 2024"]
    Answer(client, rows=[{"name": "Machine Learning Foundations", "issuer": "coursera.org/verify/ABCDE12345",
                          "year": "Mar 15, 2024", "expires": ""}])
    assert answer(client, resume_id, [("coursera.pdf", LAYOUTS["coursera"][0])])["lines"] == [
        "Machine Learning Foundations | Mar 2024 | https://coursera.org/verify/ABCDE12345"]  # the rules add the link


def test_a_model_never_adds_what_the_file_does_not_show(model_reader):
    """A name the file does not show is left out, and so are an issuer and dates it does not show. When nothing the
    model named is in the file, the rules read it, and the admin is told why."""
    client = model_reader
    resume_id = taylor(client)
    Answer(client, rows=[{"name": "AWS Certified Solutions Architect – Associate", "issuer": "Contoso",
                          "year": "Jan 2020", "expires": "Mar 15, 2027"},
                         {"name": "AWS Certified Cloud Wizard – Expert", "issuer": "Amazon Web Services",
                          "year": "", "expires": ""}])
    data = answer(client, resume_id, [("aws.pdf", AWS_PDF)])
    assert data["lines"] == ["AWS Certified Solutions Architect – Associate | Expires Mar 2027"]
    Answer(client, rows=[{"name": "Certified Cloud Wizard", "issuer": "Fabrikam", "year": "2020", "expires": ""}])
    invented = answer(client, resume_id, [("aws.pdf", AWS_PDF)])
    assert invented["lines"] == [AWS_LINE]
    assert invented["notes"] == [("aws.pdf: the model named certifications the file does not show, so the built-in "
                                  "rules read it instead.")]
    Answer(client, rows=[])
    nothing = answer(client, resume_id, [("aws.pdf", AWS_PDF)])
    assert nothing["lines"] == [] and nothing["notes"] == ["aws.pdf: no certification found: type it in the box."]
    # the file's 'Issued by' line is no certification, though the file shows it
    Answer(client, rows=[{"name": "Issued by Amazon Web Services Training and Certification", "issuer": "",
                          "year": "", "expires": ""},
                         {"name": "AWS Certified Cloud Practitioner",
                          "issuer": "Amazon Web Services Training and Certification", "year": "Mar 15, 2024",
                          "expires": ""}])
    badge = certificate_pdf("AWS Certified Cloud Practitioner",
                            "Issued by Amazon Web Services Training and Certification", "Issued on Mar 15, 2024")
    assert answer(client, resume_id, [("badge.pdf", badge)])["lines"] == [
        "AWS Certified Cloud Practitioner | Amazon Web Services Training and Certification | Mar 2024"]


def test_a_models_link_is_never_added(model_reader):
    """A model that gives Udemy's certificate link as a certification: that row is left out; when it gave only that,
    the rules read the file (and keep that link as the certification's own, tests/test_certification_links.py)."""
    client = model_reader
    resume_id = taylor(client)
    pdf, line = LAYOUTS["udemy"]
    link = {"name": "Certificate url: ude.my/UC-1a2b3c4d-5e6f-7a8b-9c0d-1e2f3a4b5c6d", "issuer": "Udemy",
            "year": "Mar 15, 2024", "expires": ""}
    Answer(client, rows=[link, {"name": "Python Developer Bootcamp: Zero to Job Ready", "issuer": "",
                                "year": "Mar. 15, 2024", "expires": ""}])
    assert answer(client, resume_id, [("udemy.pdf", pdf)])["lines"] == [line]  # its link, as the rules read it
    Answer(client, rows=[link])
    only = answer(client, resume_id, [("udemy.pdf", pdf)])
    assert only["lines"] == [line]
    assert only["notes"] == [("udemy.pdf: the model named certifications the file does not show, so the built-in "
                              "rules read it instead.")]


def test_a_models_name_save_would_leave_out_is_never_added(model_reader):
    """A model may read a name that Save certifications would leave out ('Earned Value Professional (EVP)'), or name
    one without Latin letters, which the file may not even show: neither is added."""
    client = model_reader
    resume_id = taylor(client)
    Answer(client, rows=[{"name": "Earned Value Professional (EVP)", "issuer": "Fabrikam Cost Engineering Association",
                          "year": "March 15, 2024", "expires": "March 15, 2027"}])
    assert answer(client, resume_id, [("evp.pdf", EVP_PDF)])["lines"] == []
    Answer(client, rows=[{"name": "情報処理安全確保支援士", "issuer": "", "year": "", "expires": ""}])
    assert answer(client, resume_id, [("aws.pdf", AWS_PDF)])["lines"] == [AWS_LINE]  # the rules read it instead


def test_a_failing_model_leaves_it_to_the_rules_with_a_note(model_reader, user_client):
    client = model_reader
    resume_id, users_resume_id = taylor(client), taylor(user_client)
    model = Answer(client, rows=None, error=InvalidOutputError("the answer was empty"))
    data = answer(client, resume_id, [("aws.pdf", AWS_PDF), ("scan.pdf", picture_pdf())])
    assert data["lines"] == [AWS_LINE] and data["method"] == f"model:{DEMO}"
    assert data["notes"] == [
        (f"aws.pdf: the model could not read it ({DEMO}: the answer was empty; {DEMO}: the answer was empty). The "
         "built-in rules read it instead."),
        "scan.pdf: no text found (it is a picture or a scan), so type this one in the box."]
    assert model.calls == 2  # asked once more, told what was wrong; a picture is never sent
    mine = answer(user_client, users_resume_id, [("aws.pdf", AWS_PDF)])
    assert mine["lines"] == [AWS_LINE] and mine["notes"] == [
        "aws.pdf: the AI reader could not be used, so the built-in rules read this file."]


def test_the_daily_cost_cap_leaves_it_to_the_rules(model_reader):
    client = model_reader
    db = client.app.state.db
    db.set_settings({"daily_cost_cap_usd": 0.5})
    db.save_run(TailorResult(requested_model="m", cost_usd=0.6), None, "")
    model = Answer(client, rows=None)
    data = answer(client, taylor(client), [("aws.pdf", AWS_PDF)])
    assert data["lines"] == [AWS_LINE] and model.calls == 0
    assert data["notes"] == [("aws.pdf: Daily cost cap of $0.50 reached. Raise it in Settings to continue. The "
                              "built-in rules read it instead.")]


def test_each_files_reading_is_recorded_as_a_cost(client, monkeypatch):
    """Each file is one model call, recorded as the resume reader's are (its own task name), so the daily cost cap
    counts it; the files are read together."""
    resume_id = taylor(client)  # read with the rules
    monkeypatch.setenv(PRICED.key_env, "placeholder-not-a-key")
    db = client.app.state.db
    db.set_settings({"parser_model": PRICED.id})
    model = Answer(client, rows=None, pause=0.2, together=3)
    client.app.state.router.overrides[PRICED.id] = model
    data = answer(client, resume_id, [("aws.pdf", AWS_PDF), ("scrum.pdf", SCRUM_PDF), ("pmi.pdf", LAYOUTS["pmi"][0])])
    assert data["method"] == f"model:{PRICED.id}" and len(data["lines"]) == 3
    assert model.calls == 3 and model.most == 3  # all three files at once
    rows = db.list_runs()
    assert [run["task"] for run in rows] == ["certificates"] * 3
    assert all(run["status"] == "ok" and run["input_tokens"] > 0 and run["cost_usd"] > 0 for run in rows)
    assert db.cost_today() == pytest.approx(sum(run["cost_usd"] for run in rows))


# ------------------------------------------------------------------ quick on crafted text
def test_a_crafted_pdf_page_of_ruled_lines_is_read_quickly():
    """The search for a ruled table slows down with the square of the lines' crossings: a page of 200 x 150 lines
    would take it 19 s. Such a page is read as text, and quickly."""
    from app.parsing.certificates import certificate_text

    pdf = FPDF(orientation="L")
    pdf.add_font("Inter", "", str(FONTS / "Inter-Regular.ttf"))
    pdf.add_page()
    pdf.set_font("Inter", "", 10)
    pdf.cell(0, 9, "Certified Kubernetes Administrator (CKA), The Linux Foundation, 2023")
    for step in range(200):
        pdf.line(5 + step * 1.4, 5, 5 + step * 1.4, 205)
    for step in range(150):
        pdf.line(5, 5 + step * 1.35, 285, 5 + step * 1.35)
    started = time.perf_counter()
    text = certificate_text(bytes(pdf.output()), "crafted.pdf")
    assert time.perf_counter() - started < 1.5 and "Certified Kubernetes Administrator (CKA)" in text


def test_crafted_texts_are_read_quickly():
    """Each pattern of the certificate reader on 20,000+ characters, in long lines and in many short ones."""
    from app.parsing.certificates import read_certificate_text

    crafted = ["C " * 12000, "C E R T I F I C A T E   " * 1000, "15/03/" * 4000, "March 15, " * 2500,
               "Issue Date: " * 2000, "Issue Date Expiration Date\n" * 900, "has successfully completed " * 900,
               "authorized by Tailspin " * 1000, "Certified " * 2500, "Validation Number: 9QX7 " * 1000,
               "https://verify.example.com/" * 800, "a\tb\t" * 6000, "-" * 24000, "Mar 2024 " * 3000,
               "x" + "\t" * 20000 + "Mar 2024 – Mar 2027", "Certified" + " " * 20000 + "2023",
               "a\t" * 10000 + "Mar 2024 – Mar 2027",
               "This is to certify that\n" * 1000, "Taylor Quinn\n" * 2000,
               "Contoso Certified Analyst\nIssued on Mar 2024\nIssued by Contoso Academy\n" * 300,
               "Contoso Certified Analyst\nIssued by " + "Contoso on " * 2000,
               # a long organization-like line in a certificate (_org_line) and a long word under Education (the
               # resume's email check), each twice what one file gives, so a slow pattern shows on any computer
               "This is to certify that\nTaylor Quinn\nhas successfully completed\nContoso Certified Analyst\n"
               + "A-" * 23900 + "University", "EDUCATION\nTailspin University\n" + "a-" * 23900]
    for text in crafted:
        assert len(text) >= 20000
        started = time.perf_counter()
        read_certificate_text(text, "Taylor Quinn")
        assert time.perf_counter() - started < 1.0, text[:40]


def test_a_line_longer_than_an_issuer_is_never_the_issuer():
    """An organization's line is short: a longer line that looks like one ('Fabrikam-Fabrikam-...-Fabrikam
    University') is never the issuer, and is not searched (that was slow on a long line); the one under it is."""
    from app.parsing.certificates import MAX_ISSUER_CHARS, read_certificate_text

    long_line = "-".join(["Fabrikam"] * 15) + " University"
    assert len(long_line) > MAX_ISSUER_CHARS
    text = ("This is to certify that\nTaylor Quinn\nhas successfully completed\nContoso Certified Analyst\n"
            f"{long_line}\nTailspin University\n")
    assert [(c.name, c.issuer) for c in read_certificate_text(text, "Taylor Quinn")] == [
        ("Contoso Certified Analyst", "Tailspin University")]
