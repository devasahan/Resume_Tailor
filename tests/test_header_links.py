"""The contact line prints LinkedIn, GitHub and the website as short underlined words ('LinkedIn', 'GitHub',
'Portfolio'), each opening its full address when clicked, as the owner's own resume does: on the resume PDF, its Word
copy and the cover letter's header. The email, the place and the phone print as before, and a value that is no safe
web address stays as its text. Plain-text uses keep the addresses, and an upload of a file the app made reads each
word as its address. Every person, address and company here is invented."""
import dataclasses
import hashlib
import io
import json
import zipfile

import pdfplumber
import pytest
from docx import Document
from docx.oxml.ns import qn
from docx.shared import RGBColor
from fpdf import FPDF
from pypdf import PdfReader

from app.parsing.heuristic import parse_resume_text
from app.parsing.resume_parser import MAX_PAGE_LINKS, extract_text, pdf_text
from app.pipeline import old_layout, validate
from app.pipeline.fit import styles
from app.render import pdf as pdf_module
from app.render.docx import cover_docx, resume_docx
from app.render.pdf import (
    CONTACT_SIZE,
    DESIGN_SIZE,
    LINE,
    MUTED,
    REGULAR,
    RULE_WIDTH,
    ContactItem,
    contact_items,
    contact_line,
    contact_lines,
    contact_parts,
    contact_runs,
    render_cover_pdf,
    render_resume_pdf,
    resume_sheet,
    web_link,
)
from app.schemas import (
    Certification,
    Company,
    Contact,
    CoverLetter,
    Education,
    FitStyle,
    Profile,
    Resume,
    ResumeExperience,
    SkillGroup,
    TailorResult,
)

from .test_contact_links import drawn, page_links
from .test_validate import make_output

LINKEDIN, GITHUB, WEBSITE = "linkedin.com/in/taylorquinn", "github.com/taylorquinn", "taylorquinn.dev"
CONTACT = Contact(email="taylor@example.com", phone="(555) 010-2030", location="Austin, TX", linkedin=LINKEDIN,
                  github=GITHUB, website=WEBSITE)
MAIL = "mailto:taylor@example.com"
OPENS = {"LinkedIn": f"https://{LINKEDIN}", "GitHub": f"https://{GITHUB}", "Portfolio": f"https://{WEBSITE}"}
PRINTED = "Austin, TX · (555) 010-2030 · taylor@example.com · LinkedIn · GitHub · Portfolio"
ADDRESSES = f"Austin, TX · (555) 010-2030 · taylor@example.com · {LINKEDIN} · {GITHUB} · {WEBSITE}"
LETTER = CoverLetter(greeting="Dear Hiring Manager,", paragraphs=["I build data pipelines at Northwind Labs."],
                     closing="Sincerely,")


def taylor(profile, contact: Contact = CONTACT) -> Resume:
    person = profile.model_copy(deep=True, update={"name": "Taylor Quinn", "contact": contact})
    return validate.build_resume(person, make_output())


def assert_links_on_their_text(pdf: bytes, links: dict[str, str]) -> None:
    """Exactly one link per clickable item, in reading order, each over its own text: the same left and right edges,
    and its line's height around the letters. None on the place or the phone (tests/test_contact_links.py's check,
    for these items)."""
    found = page_links(pdf)
    assert [target for target, _rect in found] == list(links.values())
    places = drawn(pdf, [*links, "Austin, TX", "(555) 010-2030"])
    for (target, (x0, y0, x1, y1)), text in zip(found, links):
        left, baseline, right, size = places[text]
        assert x0 == pytest.approx(left, abs=0.02) and x1 == pytest.approx(right, abs=0.02), (text, target)
        assert y0 < baseline and y1 - y0 == pytest.approx(LINE * size, abs=0.02), (text, target)
    for text in ("Austin, TX", "(555) 010-2030"):
        left, _baseline, right, _size = places[text]
        assert all(right <= x0 or x1 <= left for _target, (x0, _y0, x1, _y1) in found), text


def underlines(pdf: bytes) -> list[tuple[float, float, float, float]]:
    """(left, right, height, width) of each line drawn in the contact line's gray on page 1: the underlines, from the
    bottom left as a link's rectangle is. The rules beside the headings are another gray."""
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        sheet = document.pages[0]
        found = [(line["x0"], line["x1"], sheet.height - line["top"], line["linewidth"]) for line in sheet.lines
                 if all(abs(value - int(MUTED[i:i + 2], 16) / 255) < 0.002
                        for value, i in zip(line["stroking_color"], (1, 3, 5)))]
    return found


def assert_words_underlined(pdf: bytes, words: list[str]) -> None:
    """Each word on page 1 has one thin line under it in its own gray, from its left to its right edge as drawn, a
    little under its baseline and inside its line (above the next one); nothing else is underlined."""
    lines = underlines(pdf)
    assert len(lines) == len(words), lines
    places = drawn(pdf, words)
    for (left, right, height, width), word in zip(lines, words):
        x0, baseline, x1, size = places[word]
        assert left == pytest.approx(x0, abs=0.02) and right == pytest.approx(x1, abs=0.02), word
        assert width == pytest.approx(RULE_WIDTH)  # the design's 1 px rule
        drop = baseline - height
        assert 0.1 * size < drop < 0.3 * size, (word, drop)  # under the letters, above the line below
        assert drop + width / 2 < (LINE / 2 - 0.3) * size, word  # inside its own line: under the baseline is 0.41 em


# ------------------------------------------------------------------ the items and runs
def test_linkedin_github_and_the_website_are_words_that_open_their_addresses():
    assert contact_items(CONTACT) == [
        ContactItem("Austin, TX", "", False), ContactItem("(555) 010-2030", "", False),
        ContactItem("taylor@example.com", MAIL, False),  # the email as before: its text, a mail link, no underline
        ContactItem("LinkedIn", OPENS["LinkedIn"], True), ContactItem("GitHub", OPENS["GitHub"], True),
        ContactItem("Portfolio", OPENS["Portfolio"], True)]
    assert contact_line(CONTACT) == PRINTED and contact_parts(CONTACT) == PRINTED.split(" · ")
    # written with https:// and www., each opens the address as written (web_link), as the links did before
    written = CONTACT.model_copy(update={"linkedin": f"https://www.{LINKEDIN}/", "website": f"http://{WEBSITE}"})
    assert [(item.text, item.link) for item in contact_items(written)[3:]] == [
        ("LinkedIn", f"https://www.{LINKEDIN}/"), ("GitHub", OPENS["GitHub"]), ("Portfolio", f"http://{WEBSITE}")]


def test_the_runs_underline_only_the_words_in_the_lines_gray():
    size = CONTACT_SIZE * DESIGN_SIZE
    (line,) = contact_runs(CONTACT, size, 612 - 2 * 72)
    assert [(run.text, run.link, run.underline) for run in line] == [
        ("Austin, TX · (555) 010-2030 · ", "", False), ("taylor@example.com", MAIL, False), (" · ", "", False),
        ("LinkedIn", OPENS["LinkedIn"], True), (" · ", "", False), ("GitHub", OPENS["GitHub"], True),
        (" · ", "", False), ("Portfolio", OPENS["Portfolio"], True)]
    assert all(run.color == MUTED and run.weight == REGULAR for run in line)


def test_a_gitlab_address_is_the_word_gitlab():
    contact = CONTACT.model_copy(update={"github": "https://gitlab.com/tquinn"})
    assert contact_items(contact)[4] == ContactItem("GitLab", "https://gitlab.com/tquinn", True)


@pytest.mark.parametrize("kind,value", [
    ("linkedin", "linkedin.com/in/<taylor>"), ("linkedin", "N/A"), ("github", "github.com/taylor quinn"),
    ("website", "javascript:alert(1)"), ("website", "www.localhost"), ("website", "taylorquinn\u200b.dev"),
])
def test_a_value_that_is_no_safe_web_address_stays_as_its_text(kind, value):
    """Never a word that opens nothing: the value prints as before (display_url), with no link and no underline."""
    contact = CONTACT.model_copy(update={kind: value})
    item = contact_items(contact)[3 + ("linkedin", "github", "website").index(kind)]
    assert item == ContactItem(pdf_module.display_url(value), "", False)


@pytest.mark.parametrize("kind,value", [("linkedin", "taylorquinn.dev/cv"), ("github", "bitbucket.org/tquinn")])
def test_an_address_of_another_site_keeps_its_text_and_its_link(kind, value):
    """'LinkedIn' and 'GitHub' only name an address on their own site: another one prints as before, linked."""
    contact = CONTACT.model_copy(update={kind: value})
    item = contact_items(contact)[3 + ("linkedin", "github").index(kind)]
    assert item == ContactItem(value, f"https://{value}", False)


@pytest.mark.parametrize("value,word", [("github.com/taylorquinn", "GitHub"), ("uk.linkedin.com/in/tquinn", "LinkedIn"),
                                        ("taylorquinn.github.io/cv", "Portfolio")])
def test_the_word_names_the_site_a_link_opens(value, word):
    """A GitHub address held as the website (a run saved before GitHub had its own field, as made in memory) prints
    'GitHub', as it does in its own field; a GitHub Pages site is a portfolio."""
    contact = Contact.model_construct(**{**CONTACT.model_dump(), "github": "", "website": value})
    assert contact_items(contact)[-1] == ContactItem(word, f"https://{value}", True)


def test_plain_text_keeps_the_web_addresses():
    """Where a word could not be clicked, the addresses stay: contact_line(words=False), and the layout from before
    the restyle that the page plans are measured on (old_layout), which never printed the words."""
    assert contact_line(CONTACT, words=False) == ADDRESSES
    assert contact_parts(CONTACT, words=False) == ADDRESSES.split(" · ")
    assert [item.link for item in contact_items(CONTACT, words=False)] == [
        item.link for item in contact_items(CONTACT)]  # still linked where the files print them
    assert old_layout.contact_line(CONTACT) == ADDRESSES.replace(" · ", " | ")


def test_the_line_breaks_between_items_and_the_underline_never_changes_its_height(profile, monkeypatch):
    long = Contact(email="taylor.quinn.data.engineering@example.com", phone="+1 (555) 010-2030",
                   location="Austin, TX", linkedin="linkedin.com/in/taylor-quinn-data-engineer",
                   github=GITHUB, website="taylorquinn-data-engineering-portfolio.dev")
    size, width = CONTACT_SIZE * DESIGN_SIZE, 612 - 2 * 72 * styles("Letter")[0].margin_in
    assert contact_lines(long, size, width) == [
        "Austin, TX · +1 (555) 010-2030 · taylor.quinn.data.engineering@example.com · LinkedIn · GitHub · Portfolio"]
    assert pdf_module.text_width(contact_line(long, words=False), REGULAR, size) > width  # the addresses took two
    wide = long.model_copy(update={"location": "San Francisco Bay Area, CA"})
    assert contact_lines(wide, size, width) == [  # too wide for one line: it breaks between two items
        ("San Francisco Bay Area, CA · +1 (555) 010-2030 · taylor.quinn.data.engineering@example.com · LinkedIn · "
         "GitHub"), "Portfolio"]
    resume = taylor(profile)
    with_lines = resume_sheet(resume, styles("Letter")[0])
    original = pdf_module.contact_runs
    monkeypatch.setattr(pdf_module, "contact_runs", lambda *args: [
        [dataclasses.replace(run, underline=False) for run in runs] for runs in original(*args)])
    without = resume_sheet(resume, styles("Letter")[0])
    assert with_lines.y == without.y and with_lines.pdf.page == without.pdf.page
    assert [note for note in with_lines._notes if note[0] != "underline"] == without._notes
    assert [note[0] for note in with_lines._notes].count("underline") == 3


# ------------------------------------------------------------------ the PDF: resume and cover letter
@pytest.mark.parametrize("kind", ["resume", "cover letter"])
def test_the_pdf_links_each_word_over_its_text_and_underlines_it(profile, kind):
    resume = taylor(profile)
    pdf = render_resume_pdf(resume, styles("Letter")[0])[0] if kind == "resume" else render_cover_pdf(resume, LETTER)[0]
    links = {"taylor@example.com": MAIL, **OPENS}
    assert_links_on_their_text(pdf, links)  # one link each, over exactly its text, as tall as its line
    assert_words_underlined(pdf, ["LinkedIn", "GitHub", "Portfolio"])  # the email is not
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        assert document.pages[0].extract_text().splitlines()[2] == PRINTED


@pytest.mark.parametrize("step", [0, 6])
@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_the_words_are_underlined_at_every_size(profile, paper, step):
    pdf = render_resume_pdf(taylor(profile), styles(paper)[step])[0]
    assert_words_underlined(pdf, ["LinkedIn", "GitHub", "Portfolio"])


def test_only_the_annotations_are_added_to_what_is_drawn(profile, monkeypatch):
    """The links themselves change nothing drawn: each page's drawing is byte for byte the one it gets with no link
    annotations at all. The underlines are part of the drawing."""
    resume = taylor(profile)

    def files():
        return [render_resume_pdf(resume, styles("Letter")[0])[0], render_cover_pdf(resume, LETTER)[0]]

    linked = files()
    original = pdf_module._link_notes
    monkeypatch.setattr(pdf_module, "_link_notes", lambda *args: [
        note for note in original(*args) if note[0] != "link"])
    plain = files()
    for with_links, without in zip(linked, plain):
        assert len(page_links(with_links)) == 4 and page_links(without) == []
        assert contents(with_links) == contents(without)


def contents(pdf: bytes) -> list[bytes]:
    return [page.get_contents().get_data() for page in PdfReader(io.BytesIO(pdf)).pages]


# ------------------------------------------------------------------ the Word copy
def contact_paragraph(data: bytes):
    doc = Document(io.BytesIO(data))
    return doc, next(paragraph for paragraph in doc.paragraphs if "taylor@example.com" in paragraph.text)


@pytest.mark.parametrize("kind", ["resume", "cover letter"])
def test_word_has_the_words_as_underlined_hyperlinks(profile, kind):
    resume = taylor(profile)
    data = resume_docx(resume, FitStyle()) if kind == "resume" else cover_docx(resume, LETTER)
    _doc, paragraph = contact_paragraph(data)
    assert paragraph.text == PRINTED
    links = paragraph.hyperlinks
    assert [(link.text, link.address) for link in links] == [("taylor@example.com", MAIL), *OPENS.items()]
    for link in links:
        (run,) = link.runs
        assert run.font.color.rgb == RGBColor.from_string(MUTED[1:]) and not run.bold
        assert run._r.find(f"{qn('w:rPr')}/{qn('w:rStyle')}") is None  # never Word's blue Hyperlink style
        underline = run._r.find(f"{qn('w:rPr')}/{qn('w:u')}")
        assert underline.get(qn("w:val")) == ("none" if link.text == "taylor@example.com" else "single")
        assert underline.get(qn("w:color")) is None  # in the text's own colour


# ------------------------------------------------------------------ uploads of the app's own files
@pytest.mark.parametrize("kind", ["pdf", "docx"])
def test_an_upload_of_the_apps_own_file_reads_each_word_as_its_address(profile, kind):
    """The words print no address, so an upload reads the address each one links to: the contact comes back with
    every link (written with https://, which opens the same page)."""
    resume = taylor(profile)
    data = render_resume_pdf(resume, FitStyle())[0] if kind == "pdf" else resume_docx(resume, FitStyle())
    text = extract_text(data, f"resume.{kind}")
    assert "https://linkedin.com/in/taylorquinn" in text and "LinkedIn" not in text.split("SUMMARY")[0]
    contact = parse_resume_text(text).contact
    assert [web_link(getattr(contact, kind)) for kind in ("linkedin", "github", "website")] == list(OPENS.values())
    assert (contact.email, contact.phone, contact.location) == ("taylor@example.com", "(555) 010-2030", "Austin, TX")


# ------------------------------------------------------------------ a saved run
SAVED_PROFILE = Profile(
    name="Taylor Quinn", contact=Contact(email="taylor@example.com", phone="(555) 010-2030", location="Austin, TX"),
    companies=[Company(name="Northwind Labs", start="Mar 2022", end="Present", mode="Remote", location="Austin, TX"),
               Company(name="Bluefin Commerce", start="Jun 2019", end="Feb 2022", mode="Onsite")],
    education=[Education(school="Tailspin University", degree="B.S.", field="Computer Science", location="Austin, TX",
                         end="2012")],
    certifications=[Certification(name="AWS Certified Solutions Architect – Associate", issuer="Amazon Web Services",
                                  year="Mar 2025", expires="Mar 2028"),
                    Certification(name="Certified Kubernetes Application Developer (CKAD)",
                                  issuer="The Linux Foundation", year="Jan 2024", expires="Jan 2026")])
SAVED_RESUME = Resume(
    profile=SAVED_PROFILE, headline="Senior Backend Engineer", specialties=["APIs", "Microservices"],
    summary="Senior backend engineer with 9 years of experience building payment APIs in Go and PostgreSQL.",
    skills=[SkillGroup(category="Languages", skills=["Go", "Python", "SQL"])],
    experience=[ResumeExperience(company_index=0, job_title="Senior Backend Engineer",
                                 bullets=["Built the payment API in Go, cutting failed payments from 41 to 6 a week."]),
                ResumeExperience(company_index=1, job_title="Backend Engineer",
                                 bullets=["Moved 120 reports to PostgreSQL and retired the old warehouse."])],
    certifications=list(SAVED_PROFILE.certifications))
SAVED_STYLE = FitStyle(font_pt=DESIGN_SIZE, margin_in=0.667, layout=2)
# What 492fd18 (before the words and the certification links) made of this run, without the header's links and with
# them (printed then as their addresses): the PDF's pages and the digest of what each page draws and links, and the
# digest of its Word copy's text (document.xml). The same on Python 3.11 and 3.13.
FILES_BEFORE = {"no links": (1, "ab4cc6e39a813d09", "84a025e7b15d38c6"),
                "links": (1, "4b763f5f7f99d27b", "638d511c50524628")}


def saved_run(links: bool) -> Resume:
    """The run as saved before: its JSON has no certification links."""
    resume = SAVED_RESUME.model_copy(deep=True)
    if links:
        resume.profile.contact = CONTACT.model_copy()
    saved = json.loads(TailorResult(requested_model="m", resume=resume, pages=1, fits=True).model_dump_json())
    for cert in saved["resume"]["certifications"] + saved["resume"]["profile"]["certifications"]:
        cert.pop("url", None)
    return TailorResult.model_validate(saved).resume


def files_of(resume: Resume) -> tuple[int, str, str]:
    """(pages, digest of each page's drawing and link annotations, digest of the Word copy's document.xml)."""
    reader = PdfReader(io.BytesIO(render_resume_pdf(resume, SAVED_STYLE)[0]))
    parts = []
    for page in reader.pages:
        parts.append(page.get_contents().get_data())
        for ref in page.get("/Annots") or []:
            annot = ref.get_object()
            parts.append(repr((str(annot["/A"]["/URI"]), [str(edge) for edge in annot["/Rect"]])).encode())
    with zipfile.ZipFile(io.BytesIO(resume_docx(resume, SAVED_STYLE))) as archive:
        word = hashlib.sha256(archive.read("word/document.xml")).hexdigest()[:16]
    return len(reader.pages), hashlib.sha256(b"\n".join(parts)).hexdigest()[:16], word


def test_a_saved_run_without_links_draws_exactly_as_before():
    """No certification of a saved run has a link, so nothing is added to its rows: with no LinkedIn, GitHub or
    website either, its PDF and its Word copy are exactly what they were."""
    resume = saved_run(links=False)
    assert all(cert.url == "" for cert in resume.certifications + resume.profile.certifications)
    assert files_of(resume) == FILES_BEFORE["no links"]


def header_and_body(notes: list[tuple]) -> tuple[list[tuple], list[tuple]]:
    """A sheet's notes in two: the header's (the name, the title line and the contact line, with their links and
    underlines) and the rest, from the first section heading (bold navy) on."""
    first = next(index for index, note in enumerate(notes)
                 if note[0] == "text" and note[1][0][1][:2] == (pdf_module.BOLD, pdf_module.ACCENT))
    return notes[:first], notes[first:]


def assert_moved(after: list[tuple], before: list[tuple], shift: float) -> None:
    """The same notes, `shift` points higher on the page: every text, link and rule."""
    assert [note[0] for note in after] == [note[0] for note in before]
    for new, old in zip(after, before):
        heights = {"text": (3,), "link": (3,), "rule": (3, 5)}.get(old[0], ())
        expected = [value - shift if index in heights else value for index, value in enumerate(old)]
        assert [value for index, value in enumerate(new) if index not in heights] == [
            value for index, value in enumerate(expected) if index not in heights]
        assert [new[index] for index in heights] == pytest.approx([expected[index] for index in heights], abs=1e-6)


@pytest.mark.parametrize("links,shift", [
    (("linkedin", "github"), 0.0),  # its addresses fit on one line: nothing below moves
    (("linkedin", "github", "website"), LINE * CONTACT_SIZE * DESIGN_SIZE),  # they took two lines: one line higher
])
def test_a_saved_run_with_links_changes_only_its_header(monkeypatch, links, shift):
    """The words are a new look for every resume and letter drawn from now on, saved runs too, and the rest is drawn
    as before. Printed as addresses again (no words), the run's files are exactly what they were; with the words,
    the contact line prints them, underlined and linked to the same addresses, and the rest of the page is the same,
    one line higher where the addresses took two lines and the words one."""
    resume = saved_run(links=True)
    left_out = {"linkedin", "github", "website"} - set(links)
    resume.profile.contact = CONTACT.model_copy(update=dict.fromkeys(left_out, ""))
    words = resume_sheet(resume, SAVED_STYLE)
    monkeypatch.setattr(pdf_module, "link_word", lambda kind, link: "")
    if len(links) == 3:
        assert files_of(resume) == FILES_BEFORE["links"]
    before = resume_sheet(resume, SAVED_STYLE)
    (head, body), (old_head, old_body) = header_and_body(words._notes), header_and_body(before._notes)
    assert_moved(body, old_body, shift)
    printed = [note for note in head if note[0] == "text" and note[1][0][1][1] == MUTED]
    assert ["".join(text for text, _style, _width in note[1]) for note in printed] == [
        "Austin, TX · (555) 010-2030 · taylor@example.com · " + " · ".join(
            {"linkedin": "LinkedIn", "github": "GitHub", "website": "Portfolio"}[kind] for kind in links)]
    assert [note[1] for note in head if note[0] == "link"] == [note[1] for note in old_head if note[0] == "link"]
    assert len([note for note in head if note[0] == "underline"]) == len(links)
    assert [note for note in head if note[0] == "text"][:2] == [note for note in old_head if note[0] == "text"][:2]


def test_only_a_words_link_is_read_and_at_most_200_on_a_page():
    """A link taller than a line is over more than a word: its words are read as they are. A page holds a few links:
    of a crafted page's thousands, only the first 200 are read (and none over more letters than a link word has:
    tests/test_certification_link_fixes.py), so a crafted page reads in little more than its text's time."""
    pdf = FPDF(unit="pt")
    pdf.add_page()
    pdf.c_margin = 0
    pdf.set_font("Helvetica", size=8)
    width = pdf.get_string_width("Verify")
    for row in range(60):  # 60 lines of 5 links: 300
        for column in range(5):
            pdf.set_xy(40 + column * 60, 40 + row * 12)
            pdf.cell(w=width, h=10, text="Verify")
            pdf.link(40 + column * 60, 40 + row * 12, width, 10, f"https://www.credly.com/badges/{row}-{column}")
    pdf.set_xy(400, 40)
    pdf.cell(w=pdf.get_string_width("LinkedIn"), h=10, text="LinkedIn")
    pdf.link(400, 0, pdf.get_string_width("LinkedIn"), 100, "https://linkedin.com/in/taylorquinn")  # a tall link
    text = pdf_text(bytes(pdf.output()))
    assert text.count("https://www.credly.com/badges/") == MAX_PAGE_LINKS == 200
    assert text.count("Verify") == 300 - MAX_PAGE_LINKS and "LinkedIn" in text and "linkedin.com" not in text
