"""Certificates uploaded on the Profile page fill the Certifications box, so the person does not type them.

Upload certificates (PDF or Word) sends up to 10 files with the box's text. Each file is read on its own: a certificate
(one certification or one course, in the layouts of AWS, Microsoft, Scrum Alliance, PMI, CompTIA, Cisco, Google Cloud,
Oracle, Salesforce and Coursera), a list (lines or a table, in Word, PDF or TXT) or a whole resume (only its
Certifications section). What is read comes back as lines in the box's own format ('Name | Issuer | Mar 2024 - Mar
2027') for the page to add to the box; nothing is saved until Save certifications. The reader is Settings >
Base-resume reader: a model, or the built-in rules (also when the model fails or the daily cost cap is reached).
Taylor Quinn and every certificate number and date here are invented.
"""
from __future__ import annotations

import asyncio
import io
import time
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
from app.schemas import Certification, TailorResult

from .test_api import docx_bytes, save_profile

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
        "Machine Learning Foundations | Tailspin University | Mar 2024"),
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
    and its two dates (month and year, as the box writes them), and nothing else."""
    pdf, line = LAYOUTS[issuer]
    data = answer(client, taylor(client), [(f"{issuer}.pdf", pdf)])
    assert data["lines"] == [line], data
    assert data["notes"] == [] and data["summary"] == READ_ONE and data["method"] == "rules"
    assert [Certification(**row) for row in data["certifications"]] == read_certification_list(line)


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


def test_a_word_certificate_in_text_boxes_is_read_once(client):
    word = text_box_docx("CERTIFICATE OF ACHIEVEMENT", "This is to certify that", "Taylor Quinn",
                         "has successfully completed", "Contoso Cloud Security Fundamentals",
                         "Date of issue: 15/03/2024", "Fabrikam Training Institute")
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
    # the help text that was there stays as it was
    assert ("'Paste the certifications this person has passed, one per line: name | issuer | date earned - date it "
            "expires (rows copied from a table work too). '") in page


# ------------------------------------------------------------------ the model reader
class Answer(LLMClient):
    """The Base-resume reader's model in these tests (Settings: the demo model): each certificate file is answered with
    `rows`, or as the demo model answers when `rows` is None (the rules); `error` is raised instead. Counts the calls
    and the most calls in flight at once."""

    def __init__(self, client, rows: list[dict] | None, error: Exception | None = None, pause: float = 0.0):
        self.inner = FakeClient(client.app.state.registry.get(DEMO))
        self.rows, self.error, self.pause = rows, error, pause
        self.calls = self.flying = self.most = 0
        client.app.state.router.overrides[DEMO] = self

    async def generate_structured(self, **kwargs) -> LLMResult:
        self.calls += 1
        self.flying += 1
        self.most = max(self.most, self.flying)
        try:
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
    model = Answer(client, rows=None, pause=0.2)
    client.app.state.router.overrides[PRICED.id] = model
    data = answer(client, resume_id, [("aws.pdf", AWS_PDF), ("scrum.pdf", SCRUM_PDF), ("pmi.pdf", LAYOUTS["pmi"][0])])
    assert data["method"] == f"model:{PRICED.id}" and len(data["lines"]) == 3
    assert model.calls == 3 and model.most == 3  # all three files at once
    rows = db.list_runs()
    assert [run["task"] for run in rows] == ["certificates"] * 3
    assert all(run["status"] == "ok" and run["input_tokens"] > 0 and run["cost_usd"] > 0 for run in rows)
    assert db.cost_today() == pytest.approx(sum(run["cost_usd"] for run in rows))


# ------------------------------------------------------------------ quick on crafted text
def test_crafted_texts_are_read_quickly():
    """Each pattern of the certificate reader on 20,000+ characters, in long lines and in many short ones."""
    from app.parsing.certificates import read_certificate_text

    crafted = ["C " * 12000, "C E R T I F I C A T E   " * 1000, "15/03/" * 4000, "March 15, " * 2500,
               "Issue Date: " * 2000, "Issue Date Expiration Date\n" * 900, "has successfully completed " * 900,
               "authorized by Tailspin " * 1000, "Certified " * 2500, "Validation Number: 9QX7 " * 1000,
               "https://verify.example.com/" * 800, "a\tb\t" * 6000, "-" * 24000, "Mar 2024 " * 3000,
               "This is to certify that\n" * 1000, "Taylor Quinn\n" * 2000]
    for text in crafted:
        assert len(text) >= 20000
        started = time.perf_counter()
        read_certificate_text(text, "Taylor Quinn")
        assert time.perf_counter() - started < 1.0, text[:40]
