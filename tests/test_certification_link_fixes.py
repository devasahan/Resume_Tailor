"""Review fixes for the certification links: text that is no link stays text, a label before a link is no field, a
tick on any run made before keeps the link the base resume has, its 'Verify' never leaves a lone middle dot at a
line's end (before_style: the look of a run made before layout 3), a linked word
of a sentence keeps its word, the AI readers keep only a link the file shows for that certification (and add the one
it shows when the model gives none), a link a page wraps is read whole, a broken link is refused, and a Word table's
'Verify' is read as its link. Taylor Quinn, every company and every link here are invented."""
import asyncio
import io

import pdfplumber
import pytest
from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from fpdf import FPDF

from app import main
from app.parsing.certificates import certificate_text, read_certificate_text
from app.parsing.heuristic import parse_resume_text, read_certification_list
from app.parsing.resume_parser import (
    MAX_WORD_LETTERS,
    checked_links,
    extract_text,
    pdf_text,
    read_resume,
    word_link,
)
from app.render.docx import resume_docx
from app.render.pdf import render_resume_pdf
from app.schemas import Certification, Profile

from .conftest import SAMPLE_RESUME_TEXT
from .test_api import save_profile, tailor
from .test_certificate_upload import DEMO, Answer, answer, taylor
from .test_certification_links import (
    BADGE,
    CSM,
    LINKED_RESUME,
    PRO,
    ProfileAnswer,
    before_style,
    linked_resume,
    stored,
    ticks,
)
from .test_certifications import made_before

NOT_LINKS = [  # names and issuers people write: none is a link, and each reads as at 492fd18
    ("JavaScript: The Advanced Concepts | Zero To Mastery | 2023",
     ("JavaScript: The Advanced Concepts", "Zero To Mastery", "2023")),
    ("JavaScript: Understanding the Weird Parts, Udemy, 2021",
     ("JavaScript: Understanding the Weird Parts", "Udemy", "2021")),
    ("Big Data: Hadoop and Spark Developer, Simplilearn, 2022",
     ("Big Data: Hadoop and Spark Developer", "Simplilearn", "2022")),
    ("Real-time Web with Socket.io/Redis, Udemy, 2020", ("Real-time Web with Socket.io/Redis", "Udemy", "2020")),
    ("Socket.io/WebSockets Fundamentals, Contoso, 2022", ("Socket.io/WebSockets Fundamentals", "Contoso", "2022")),
    ("AWS Certified Cloud Practitioner (aws.amazon.com/certification), Amazon Web Services, 2023",
     ("AWS Certified Cloud Practitioner (aws.amazon.com/certification)", "Amazon Web Services", "2023")),
    ("AWS Certified Cloud Practitioner (aws.amazon.com/certification) | Amazon Web Services | 2023",
     ("AWS Certified Cloud Practitioner (aws.amazon.com/certification)", "Amazon Web Services", "2023")),
    ("Professional Scrum Master I (PSM I), www.scrum.org, 2021",
     ("Professional Scrum Master I (PSM I)", "www.scrum.org", "2021")),
    ("HTTP/2 Fundamentals | Contoso | 2022", ("HTTP/2 Fundamentals", "Contoso", "2022")),
]


@pytest.mark.parametrize("line,expected", NOT_LINKS)
def test_text_that_is_no_link_stays_text(line, expected):
    refused: list[str] = []
    (cert,) = read_certification_list(line, refused)
    assert (cert.name, cert.issuer, cert.year, cert.url) == (*expected, "") and refused == []
    resume = SAMPLE_RESUME_TEXT + f"\nCERTIFICATIONS\n{line}\n"
    assert [(c.name, c.issuer, c.url) for c in parse_resume_text(resume).certifications] == [(*expected[:2], "")]
    assert next(iter(read_certificate_text(line + "\n" + CSM.name, "Taylor Quinn"))).url == ""


def test_the_box_saves_such_names_and_saving_again_keeps_them(client):
    resume_id = save_profile(client)["id"]
    url = f"/api/resumes/{resume_id}/certifications"
    saved = client.put(url, json={"text": "\n".join(line for line, _expected in NOT_LINKS[:6])})
    assert saved.status_code == 200, saved.text
    certs = saved.json()["resume"]["profile"]["certifications"]
    assert [c["name"] for c in certs] == [expected[0] for _line, expected in NOT_LINKS[:6]]
    shown = "\n".join(" | ".join(v for v in (c["name"], c["issuer"], c["year"], c["url"]) if v) for c in certs)
    assert client.put(url, json={"text": shown, "loaded": certs}).status_code == 200


@pytest.mark.parametrize("link", ["javascript:alert(1)", "JavaScript:alert(1)", "data:text/html,<b>x</b>"])
def test_another_scheme_is_still_refused(link):
    refused: list[str] = []
    (cert,) = read_certification_list(f"{CSM.name}, Scrum Alliance, 2020, {link}", refused)
    assert cert.url == "" and refused == [link]


AWS = "AWS Certified Solutions Architect – Associate"


@pytest.mark.parametrize("text", [
    f"{AWS}, Amazon Web Services, 2024\nCredential URL: {BADGE}1",
    f"{AWS}, Amazon Web Services, 2024\nVerify: {BADGE}1",
    f"{AWS}, Amazon Web Services, 2024\nCredly: {BADGE}1",
    f"{AWS} | Amazon Web Services | 2024 | Verify: {BADGE}1",
    f"{AWS}, Amazon Web Services, 2024 (Credly: {BADGE}1)",
    f"{AWS}, Amazon Web Services, 2024 [Verify: {BADGE}1]",
])
def test_a_label_before_a_link_is_no_field(text):
    expected = [(AWS, "Amazon Web Services", "2024", BADGE + "1")]
    assert [(c.name, c.issuer, c.year, c.url) for c in read_certification_list(text)] == expected
    resume = SAMPLE_RESUME_TEXT + f"\nCERTIFICATIONS\n{text}\n"
    assert [(c.name, c.issuer, c.url) for c in parse_resume_text(resume).certifications] == [expected[0][:2] + (
        BADGE + "1",)]


def test_an_uploaded_lists_line_that_ends_with_a_label_and_a_link_keeps_the_link():
    ckad = "Certified Kubernetes Application Developer (CKAD)"
    text = (f"{ckad} | The Linux Foundation | 2024 | Verify: {BADGE}1\n"
            f"{AWS} | Amazon Web Services | 2025 | Credential URL: {BADGE}2\n")
    assert [(c.name, c.issuer, c.year, c.url) for c in read_certificate_text(text, "Taylor Quinn")] == [
        (ckad, "The Linux Foundation", "2024", BADGE + "1"), (AWS, "Amazon Web Services", "2025", BADGE + "2")]


def test_a_name_and_its_link_in_two_cells_keep_the_link():
    (cert,) = read_certification_list(f"{CSM.name}\t{BADGE}1")
    assert (cert.name, cert.url) == (CSM.name, BADGE + "1")
    (cert,) = read_certification_list(f"{CSM.name}\tScrum Alliance\t2020\tVerify: {BADGE}1")  # a label in its cell
    assert (cert.name, cert.year, cert.url) == (CSM.name, "2020", BADGE + "1")
    refused: list[str] = []
    read_certification_list(f"•\t{CSM.name}, Scrum Alliance, 2020, javascript:alert(1)", refused)
    assert refused == ["javascript:alert(1)"]


# ------------------------------------------------------------------ the Tailor page's ticks
NO_LINK_RESUME = SAMPLE_RESUME_TEXT + (
    f"\nCERTIFICATIONS\n{PRO}, Amazon Web Services, 2023\nCertified ScrumMaster (CSM), Scrum Alliance, 2020\n")


@pytest.mark.parametrize("before,after", [("", BADGE + "6"), (BADGE + "6", BADGE + "7")])
def test_untick_and_tick_again_on_an_older_run_keeps_the_saved_link(client, before, after):
    """A run made before the link was saved, or before it was changed: ticked again, the certification comes back with
    the link the base resume had, never with none or the run's older one."""
    text = NO_LINK_RESUME.replace("Amazon Web Services, 2023", f"Amazon Web Services, 2023, {before}" if before else
                                  "Amazon Web Services, 2023")
    resume_id = save_profile(client, text=text)["id"]
    run = made_before(client, tailor(client, profile_id=resume_id).json()["run_id"])
    box = f"{PRO} | Amazon Web Services | 2023 | {after}\n{CSM.name} | Scrum Alliance | 2020"
    assert client.put(f"/api/resumes/{resume_id}/certifications", json={"text": box}).status_code == 200
    have = [row["have"] for row in run["certifications"]]
    ticks(client, run["run_id"], [False, *have[1:]])
    back = ticks(client, run["run_id"], have)
    assert {c["name"]: c["url"] for c in stored(client, resume_id)}[PRO] == after
    assert [c["url"] for c in back["resume"]["certifications"] if c["name"] == PRO] == [after]


# ------------------------------------------------------------------ 'Verify' at a line's end
CKA = Certification(name="Certified Kubernetes Administrator (CKA)", issuer="Cloud Native Computing Foundation",
                    year="Jan 2025", expires="Jan 2027", url=BADGE + "1")
GCP = Certification(name="Google Cloud Certified Professional Cloud DevOps Engineer", issuer="Google Cloud",
                    year="Feb 2024", expires="Feb 2026", url=BADGE + "2")


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_verify_that_does_not_fit_goes_under_its_line_with_no_lone_dot(profile, paper):
    style = before_style(paper)
    resume = linked_resume(profile, [CKA, GCP])
    with pdfplumber.open(io.BytesIO(render_resume_pdf(resume, style)[0])) as document:
        lines = document.pages[0].extract_text().splitlines()
    start = lines.index("CERTIFICATIONS")
    rows = lines[start + 1:lines.index("EDUCATION")]
    assert not any(line.split(" Jan 2025")[0].split(" Feb 2024")[0].endswith("·") for line in rows), rows
    assert f"{CKA.name} · Cloud Native Computing Foundation Jan 2025 – Jan 2027" in rows
    assert rows[rows.index(f"{CKA.name} · Cloud Native Computing Foundation Jan 2025 – Jan 2027") + 1] == "Verify"
    doc = Document(io.BytesIO(resume_docx(resume, style)))
    word = {p.text: p for p in doc.paragraphs if p.text.startswith(CKA.name)}
    (row,) = word  # the Word copy breaks where the PDF does: the dates on the first line, 'Verify' under them
    assert row == f"{CKA.name} · Cloud Native Computing Foundation\tJan 2025 – Jan 2027\nVerify"
    assert [(link.text, link.address) for link in word[row].hyperlinks] == [("Verify", CKA.url)]


def test_a_line_that_fits_is_as_before(profile):
    style = before_style("Letter")
    pdf = render_resume_pdf(linked_resume(profile, [GCP]), style)[0]
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        assert f"{GCP.name} · Google Cloud · Verify Feb 2024 – Feb 2026" in document.pages[0].extract_text()


@pytest.mark.parametrize("kind", ["pdf", "docx"])
def test_an_upload_of_the_apps_own_file_reads_a_verify_under_its_line_as_that_ones_link(profile, kind):
    resume, style = linked_resume(profile, [CKA, GCP, CSM]), before_style("A4")
    data = render_resume_pdf(resume, style)[0] if kind == "pdf" else resume_docx(resume, style)
    read = parse_resume_text(extract_text(data, f"resume.{kind}")).certifications
    assert [(c.name, c.issuer, c.year, c.expires, c.url) for c in read] == [
        (c.name, c.issuer, c.year, c.expires, c.url) for c in (CKA, GCP, CSM)]


# ------------------------------------------------------------------ a linked word of a sentence
def hyperlink(paragraph, text: str, url: str) -> None:
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    run, words = OxmlElement("w:r"), OxmlElement("w:t")
    words.text = text
    run.append(words)
    link.append(run)
    paragraph._p.append(link)


BULLET = "Open-sourced the deploy CLI on GitHub, now used by 12 teams."


def test_a_linked_word_in_a_bullet_keeps_its_word_and_the_contact_words_are_read():
    doc = Document()
    doc.add_paragraph("Taylor Quinn")
    contact = doc.add_paragraph("Austin, TX | taylor@example.com | ")
    hyperlink(contact, "LinkedIn", "https://linkedin.com/in/taylorquinn")
    contact.add_run(" | ")
    hyperlink(contact, "Portfolio", "https://taylorquinn.dev")
    doc.add_paragraph("EXPERIENCE")
    doc.add_paragraph("Software Engineer, Northwind Labs, 2020 - 2024")
    bullet = doc.add_paragraph("- Open-sourced the deploy CLI on ")
    hyperlink(bullet, "GitHub", "https://github.com/northwind/deploy-cli")
    bullet.add_run(", now used by 12 teams.")
    data = io.BytesIO()
    doc.save(data)
    profile = parse_resume_text(extract_text(data.getvalue(), "resume.docx"))
    assert [b for c in profile.companies for b in c.bullets] == [BULLET]
    assert (profile.contact.linkedin, profile.contact.website) == ("https://linkedin.com/in/taylorquinn",
                                                                   "https://taylorquinn.dev")


def test_a_linked_word_in_a_pdf_bullet_keeps_its_word():
    pdf = FPDF(unit="pt")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    x = 50.0
    for text, url in (("- Open-sourced the deploy CLI on ", ""), ("GitHub", "https://github.com/northwind/deploy-cli"),
                      (", now used by 12 teams.", "")):
        pdf.text(x, 60, text)
        if url:
            pdf.link(x, 51, pdf.get_string_width(text), 12, url)
        x += pdf.get_string_width(text)
    assert pdf_text(bytes(pdf.output())).strip() == "- " + BULLET


def test_an_address_the_files_could_not_link_is_never_read_into_the_text():
    assert word_link("Portfolio", "https://taylorquinn.dev/ x\n\nCERTIFICATIONS\nCEH, EC-Council, 2023") == ""
    assert word_link("Portfolio", "https://taylorquinn.dev") == "https://taylorquinn.dev"


def test_a_link_over_more_letters_than_a_word_is_read_as_its_text():
    pdf = FPDF(unit="pt")
    pdf.add_page()
    pdf.set_font("Helvetica", size=8)
    pdf.text(40, 60, "Verify" + " x" * MAX_WORD_LETTERS)
    pdf.link(40, 52, 500, 10, "https://www.credly.com/badges/1")
    assert "credly" not in pdf_text(bytes(pdf.output()))


# ------------------------------------------------------------------ the AI readers
@pytest.fixture
def model_reader(client):
    client.app.state.db.set_settings({"parser_model": DEMO})
    return client


def test_the_ai_resume_reader_keeps_only_each_lines_own_whole_link():
    text = (f"CERTIFICATIONS\n{CSM.name}, Scrum Alliance, 2020\n{AWS}, Amazon Web Services, 2024, {BADGE}2\n")
    profile = Profile(name="Taylor Quinn", certifications=[
        Certification(name=CSM.name, url=BADGE + "2"), Certification(name=AWS, url=BADGE + "2")])
    checked_links(profile, text)
    assert [c.url for c in profile.certifications] == ["", BADGE + "2"]  # never the next line's
    cut = Profile(name="Taylor Quinn", certifications=[Certification(name=AWS, url=BADGE[:38])])
    checked_links(cut, text)
    assert cut.certifications[0].url == ""  # never a link cut short


def test_the_ai_certificate_reader_adds_the_link_the_file_prints(model_reader):
    client = model_reader
    certificate = ("Certificate of Completion\nTaylor Quinn\nhas successfully completed\nMachine Learning Foundations\n"
                   "Tailspin University\nIssued Mar 15, 2024\nVerify at: coursera.org/verify/ABCDE12345\n")
    Answer(client, rows=[{"name": "Machine Learning Foundations", "issuer": "Tailspin University",
                          "year": "March 15, 2024", "expires": "", "url": ""}])  # as its prompt asks: no link
    assert answer(client, taylor(client), [("certificate.txt", certificate.encode())])["lines"] == [
        "Machine Learning Foundations | Tailspin University | Mar 2024 | coursera.org/verify/ABCDE12345"]


def test_the_ai_certificate_reader_never_swaps_two_links(model_reader):
    client = model_reader
    ckad = "Certified Kubernetes Application Developer (CKAD)"
    text = f"{ckad} | The Linux Foundation | 2024 | {BADGE}1\n{AWS} | Amazon Web Services | 2025 | {BADGE}2\n"
    Answer(client, rows=[{"name": ckad, "issuer": "The Linux Foundation", "year": "2024", "expires": "",
                          "url": BADGE + "2"},
                         {"name": AWS, "issuer": "Amazon Web Services", "year": "2025", "expires": "",
                          "url": BADGE + "1"}])
    lines = answer(client, taylor(client), [("list.txt", text.encode())])["lines"]
    assert lines == [f"{ckad} | The Linux Foundation | 2024 | {BADGE}1",
                     f"{AWS} | Amazon Web Services | 2025 | {BADGE}2"]  # each its own, as the rules read them


def test_the_ai_resume_reader_adds_the_link_the_resume_shows_when_the_model_gives_none(router, db):
    """A model that leaves the links out (its prompt never asks for them) or gives one the resume does not show: each
    certification gets the link the rules read on its own line, as the certificate reader does."""
    for given in ("", BADGE + "9"):
        router.overrides[DEMO] = ProfileAnswer([given, ""])
        profile, method, _notes = asyncio.run(read_resume(router, db, LINKED_RESUME, DEMO))
        assert method == f"model:{DEMO}" and [c.url for c in profile.certifications] == [BADGE + "6", ""]


# ------------------------------------------------------------------ a link a page wraps, a broken link
FULL = BADGE + "1"  # https://www.credly.com/badges/00000000-0000-4000-8000-000000000001


@pytest.mark.parametrize("cut", [len("https://www.credly.com/badges/"), len("https://www.credly.com/badges/00000000-"),
                                 len("https://www.credly.com/badges"), len("https://www.credly.com/badges/00000000")])
def test_a_link_that_wraps_onto_the_next_line_is_read_whole(cut):
    """A resume that prints the whole address, cut by a narrow page at a '/' or a '-' (after it or before it): the two
    parts are one link, and the second part is no certification of its own."""
    text = f"{AWS}, Amazon Web Services, 2024, {FULL[:cut]}\n{FULL[cut:]}\n{CSM.name}, Scrum Alliance, 2020"
    expected = [(AWS, "Amazon Web Services", FULL), (CSM.name, "Scrum Alliance", "")]
    assert [(c.name, c.issuer, c.url) for c in read_certification_list(text)] == expected
    resume = SAMPLE_RESUME_TEXT + f"\nCERTIFICATIONS\n{text}\n"
    assert [(c.name, c.issuer, c.url) for c in parse_resume_text(resume).certifications] == expected
    alone = f"{AWS}, Amazon Web Services, 2024\n{FULL[:cut]}\n{FULL[cut:]}"  # alone under its line, and wrapped
    assert [(c.name, c.url) for c in read_certification_list(alone)] == [(AWS, FULL)]


@pytest.mark.parametrize("given", ["", FULL[:30], FULL])
def test_the_ai_resume_reader_reads_a_wrapped_link_whole(router, db, given):
    """A model that gives no link, the part on the certification's line, or the whole link: the whole link."""
    text = SAMPLE_RESUME_TEXT + (f"\nCERTIFICATIONS\n{PRO}, Amazon Web Services, 2023, {FULL[:30]}\n{FULL[30:]}\n"
                                 f"{CSM.name}, Scrum Alliance, 2020\n")
    router.overrides[DEMO] = ProfileAnswer([given, ""])
    profile, _method, _notes = asyncio.run(read_resume(router, db, text, DEMO))
    assert [(c.name, c.url) for c in profile.certifications] == [(PRO, FULL), (CSM.name, "")]


def test_a_sites_address_and_a_certification_under_it_stay_apart():
    text = f"{AWS} | Amazon Web Services | 2024 | https://taylorquinn.dev/\nISO27001"
    assert [(c.name, c.url) for c in read_certification_list(text)] == [
        (AWS, "https://taylorquinn.dev/"), ("ISO27001", "")]
    dates = f"{AWS} | Amazon Web Services | https://www.credly.com/badges/\n2024-2027"  # dates are no rest of a link
    assert [c.url for c in read_certification_list(dates)] == ["https://www.credly.com/badges/"]


@pytest.mark.parametrize("link", ["https//www.credly.com/badges/1", "http//credly.com/badges/1",
                                  "//www.credly.com/badges/1"])
def test_a_broken_link_is_refused_never_dropped_silently(client, link):
    line = f"{CSM.name}, Scrum Alliance, 2020, {link}"
    refused: list[str] = []
    (cert,) = read_certification_list(line, refused)
    assert (cert.name, cert.issuer, cert.year, cert.url, refused) == (CSM.name, "Scrum Alliance", "2020", "", [link])
    response = client.put(f"/api/resumes/{save_profile(client)['id']}/certifications", json={"text": line})
    assert response.status_code == 422 and response.json()["detail"] == main.CERT_LINK_RULE.format(link=link)


# ------------------------------------------------------------------ a Word file's table and text box
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def word_bytes(doc) -> bytes:
    data = io.BytesIO()
    doc.save(data)
    return data.getvalue()


def test_a_verify_link_in_a_word_tables_cell_is_read_as_its_address(client):
    doc = Document()
    doc.add_paragraph("My certifications")
    table = doc.add_table(rows=2, cols=4)
    for cell, text in zip(table.rows[0].cells, ("Certification", "Issuer", "Issued", "Link")):
        cell.text = text
    for cell, text in zip(table.rows[1].cells, (AWS, "Amazon Web Services", "Mar 2024")):
        cell.text = text
    hyperlink(table.rows[1].cells[3].paragraphs[0], "Verify", FULL)
    assert answer(client, taylor(client), [("list.docx", word_bytes(doc))])["lines"] == [
        f"{AWS} | Amazon Web Services | Mar 2024 | {FULL}"]


def test_a_verify_link_in_a_word_text_box_is_read_as_its_address():
    doc = Document()
    paragraph = doc.add_paragraph()
    rid = paragraph.part.relate_to(FULL, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    lines = "".join(f"<w:p><w:r><w:t>{line}</w:t></w:r></w:p>" for line in (
        "Certificate of Completion", "Taylor Quinn", "has successfully completed", "Machine Learning Foundations",
        "Tailspin University", "Issued Mar 15, 2024"))
    link = (f'<w:p><w:r><w:t xml:space="preserve">Verify at: </w:t></w:r><w:hyperlink r:id="{rid}"><w:r><w:t>Verify'
            "</w:t></w:r></w:hyperlink></w:p>")
    paragraph._p.append(parse_xml(f'<w:r xmlns:w="{W}" xmlns:r="{R}"><w:drawing><w:txbxContent>{lines}{link}'
                                  "</w:txbxContent></w:drawing></w:r>"))
    (cert,) = read_certificate_text(certificate_text(word_bytes(doc), "certificate.docx"), "Taylor Quinn")
    assert (cert.name, cert.url) == ("Machine Learning Foundations", FULL)
