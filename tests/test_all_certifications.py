"""Every certification saved on the Profile page that has not expired is printed on every new resume (Item 17, the
owner's choice: only verified certifications are uploaded, so no setting is needed), in the Profile page's order, each
exactly as saved. Each line reads 'Name \u00b7 Issuer' on the left and, where the dates were, an underlined 'Credential'
that opens the certification's own link (FitStyle.layout 3): no dates and no 'Verify'. The issuer shows only the
issuing company: 'LinkedIn Learning' prints as 'LinkedIn', and 'Microsoft and LinkedIn' as 'Microsoft'; the text saved
on the Profile page never changes. Settings has no Certifications switch any more, the Tailor page no "Certifications
for this job" box, and the model is never asked to pick. Runs saved before keep exactly what they printed. Taylor
Quinn, every company, certification and link here are invented.

New names are read from their modules inside the tests (pdf_module.printed_issuer, page_fit.LAYOUT), so on the code
before this change each test fails for its own reason."""
import asyncio
import io
import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

import pdfplumber
import pytest
from docx import Document
from docx.enum.text import WD_TAB_ALIGNMENT
from docx.oxml.ns import qn

from app import config
from app.llm.base import LLMClient
from app.llm.fake_client import FakeClient
from app.parsing.heuristic import parse_resume_text
from app.parsing.resume_parser import extract_text
from app.pipeline import page_fit
from app.pipeline.fit import styles
from app.pipeline.tailor import run_tailor
from app.prompts import RETRY_MARKER, tailor_system
from app.render import pdf as pdf_module
from app.render.docx import resume_docx
from app.render.pdf import MUTED, RULE_WIDTH, render_resume_pdf, resume_sheet
from app.schemas import (
    Certification,
    CertificationChoice,
    Company,
    Contact,
    Education,
    FitStyle,
    JDAnalysis,
    Profile,
    Resume,
    ResumeExperience,
    SkillGroup,
    TailorResult,
)

from .conftest import SAMPLE_JD
from .test_api import save_profile, tailor
from .test_link_choice import DOM, TAILOR_PAGE, node_run
from .test_two_pages import drawing

LINK = "https://www.example.com/credentials/"
AZURE = Certification(name="Azure AI Engineer Associate", issuer="Microsoft and LinkedIn", year="Mar 2025",
                      expires="Mar 2029", url=LINK + "azure-ai-engineer")
PROMPTING = Certification(name="Prompt Engineering Foundations", issuer="LinkedIn Learning", year="Nov 2024",
                          url=LINK + "prompt-engineering")
CKAD = Certification(name="Certified Kubernetes Application Developer (CKAD)", issuer="The Linux Foundation",
                     year="Jan 2024", expires="Jan 2030", url=LINK + "ckad")
EXPIRED = Certification(name="Fabrikam Certified Data Analyst", issuer="Fabrikam", year="Jun 2022",
                        expires="Jun 2025", url=LINK + "fabrikam-data-analyst")
NO_LINK = Certification(name="Contoso Certified Cloud Practitioner", issuer="Contoso", year="2023")
UNSAFE = Certification(name="Tailspin Certified Scrum Product Owner", issuer="LinkedIn & Tailspin Toys", year="2022",
                       url="javascript:alert(1)")
SAVED = [AZURE, PROMPTING, CKAD, EXPIRED, NO_LINK, UNSAFE]  # 6 saved, 1 of them expired
PRINTED = [AZURE, PROMPTING, CKAD, NO_LINK, UNSAFE]  # 5 printed, in the Profile page's order
# each printed line as the PDF's text reads it: the name, ' \u00b7 ' and the issuer as printed, then 'Credential' on the
# right for a safe link (the filler spaces before it read as one)
PRINTED_LINES = [
    "Azure AI Engineer Associate \u00b7 Microsoft Credential",
    "Prompt Engineering Foundations \u00b7 LinkedIn Credential",
    "Certified Kubernetes Application Developer (CKAD) \u00b7 The Linux Foundation Credential",
    "Contoso Certified Cloud Practitioner \u00b7 Contoso",  # no link: nothing on the right
    "Tailspin Certified Scrum Product Owner \u00b7 Tailspin Toys",  # a link no browser should open: nothing either
]
WORD_ROWS = [
    "Azure AI Engineer Associate \u00b7 Microsoft\tCredential",
    "Prompt Engineering Foundations \u00b7 LinkedIn\tCredential",
    "Certified Kubernetes Application Developer (CKAD) \u00b7 The Linux Foundation\tCredential",
    "Contoso Certified Cloud Practitioner \u00b7 Contoso",
    "Tailspin Certified Scrum Product Owner \u00b7 Tailspin Toys",
]
JOBS = [("Northwind Labs", "Jan 2025", "Present"), ("Bluefin Commerce", "Jun 2022", "Dec 2024"),
        ("Contoso", "Jan 2020", "May 2022"), ("Fabrikam", "Jan 2018", "Dec 2019"),
        ("Tailspin Toys", "Jan 2016", "Dec 2017"), ("Tailspin Sports", "Jan 2014", "Dec 2015")]
BULLETS = [
    "Rebuilt the order sync service behind the partner REST API in Go, adding retries and rate limits for partners.",
    "Moved nightly billing reports to dbt models with tests, cutting month-end fixes from 14 to 3 a quarter.",
    "Led the checkout redesign in TypeScript and React for 4.6K merchant stores, lifting completed orders by 6%.",
]
DEMO = "demo-concise"


def person(jobs: int, certifications: list[Certification]) -> Profile:
    """Taylor Quinn with the first `jobs` of JOBS, a degree and a copy of `certifications`, as saved."""
    return Profile(
        name="Taylor Quinn",
        contact=Contact(email="taylor@example.com", phone="(555) 010-2030", location="Austin, TX"),
        companies=[Company(name=name, start=start, end=end, mode="Remote") for name, start, end in JOBS[:jobs]],
        education=[Education(school="Tailspin University", degree="B.S.", field="Computer Science",
                             location="Austin, TX", start="Aug 2011", end="May 2015")],
        certifications=[cert.model_copy() for cert in certifications])


def written(certifications: list[Certification], jobs: int = 3) -> Resume:
    """A resume of Taylor Quinn with 2 bullets a job, printing `certifications` (each also saved on the profile)."""
    profile = person(jobs, certifications)
    return Resume(profile=profile, headline="Senior Full-Stack Engineer", specialties=["Payments", "Checkout"],
                  summary=("Senior Full-Stack Engineer with 9+ years of experience building checkout flows and partner "
                           "integrations for online stores."),
                  skills=[SkillGroup(category="Languages", skills=["TypeScript", "Python", "Go", "SQL"])],
                  experience=[ResumeExperience(company_index=i, job_title="Senior Full-Stack Engineer",
                                               bullets=[BULLETS[(i + j) % 3] for j in range(2)])
                              for i in range(jobs)],
                  certifications=[cert.model_copy() for cert in certifications])


def credential_style(paper: str) -> FitStyle:
    """The design's own sizes in layout 3 (Item 17), whose lines print 'Name \u00b7 Issuer' and 'Credential': a run
    saved in it still prints so. Every new run is in the new design (layout 4, tests/test_new_design.py), which prints
    every name on one 'Certifications:' line (new_design_names)."""
    return styles(paper, 3)[0]


def new_design_names(pdf: bytes) -> str:
    """The new design's Certifications line, its wrapped lines joined: 'Certifications: Name, Name, ...'."""
    lines = [line for _page, line in page_lines(pdf)]
    start = next(i for i, line in enumerate(lines) if line.startswith("Certifications:"))
    end = lines.index("SKILLS", start) if "SKILLS" in lines[start:] else len(lines)
    return " ".join(lines[start:end])


def tailored(router, db, profile: Profile, model: str = DEMO):
    return asyncio.run(run_tailor(router, db, profile=profile, profile_id=None, jd=SAMPLE_JD, model_id=model,
                                  save=False))


def page_lines(pdf: bytes) -> list[tuple[int, str]]:
    """(page, line) of every line of text the PDF holds, in order."""
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        return [(number, line) for number, page in enumerate(document.pages, 1)
                for line in (page.extract_text() or "").splitlines()]


def section(pdf: bytes) -> list[str]:
    """The lines between the CERTIFICATIONS heading and the next heading (Education), or the end."""
    lines = [line for _page, line in page_lines(pdf)]
    start = lines.index("CERTIFICATIONS")
    return lines[start + 1:next((i for i in range(start + 1, len(lines)) if lines[i] == "EDUCATION"), len(lines))]


def links_below_the_header(pdf: bytes) -> list[tuple[int, str, str, float, float, float]]:
    """(page, the text under the link, its address, its left, right and bottom edge) of every link but the contact
    line's, in order. A letter is under a link when its middle is."""
    found = []
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        for number, page in enumerate(document.pages, 1):
            for link in page.hyperlinks:
                if number == 1 and link["top"] < 120:  # the contact line's
                    continue
                under = "".join(char["text"] for char in page.chars
                                if link["x0"] < (char["x0"] + char["x1"]) / 2 < link["x1"]
                                and link["top"] < (char["top"] + char["bottom"]) / 2 < link["bottom"])
                found.append((number, under, link["uri"], link["x0"], link["x1"], link["bottom"]))
    return found


def gray_lines(pdf: bytes) -> list[tuple[int, dict]]:
    """(page, line) of every line drawn in the dates' gray (MUTED): an underline, as under the contact line's words."""
    found = []
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        for number, page in enumerate(document.pages, 1):
            found += [(number, line) for line in page.lines if all(
                abs(value - int(MUTED[i:i + 2], 16) / 255) < 0.002
                for value, i in zip(line["stroking_color"], (1, 3, 5)))]
    return found


def word_rows(data: bytes) -> list:
    """The Word file's paragraphs between its CERTIFICATIONS heading and the next heading (Education), or the end."""
    paragraphs = Document(io.BytesIO(data)).paragraphs
    start = next(i for i, p in enumerate(paragraphs) if p.text.startswith("CERTIFICATIONS"))
    end = next((i for i in range(start + 1, len(paragraphs)) if paragraphs[i].text.startswith("EDUCATION")),
               len(paragraphs))
    return paragraphs[start + 1:end]


class Recording(LLMClient):
    """Keeps every call (its prompts) with the answer."""

    def __init__(self, inner):
        self.inner, self.calls = inner, []

    async def generate_structured(self, **kwargs):
        result = await self.inner.generate_structured(**kwargs)
        self.calls.append({**kwargs, "answer": result.data})
        return result


def store_old_switch(db, value) -> None:
    """Settings > Certifications section as a database saved before keeps it: its own row in the settings table."""
    with db._conn() as conn:
        conn.execute("INSERT INTO settings(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = "
                     "excluded.value", ("certifications_section", json.dumps(value)))


# ------------------------------------------------------------------ a new run prints every one
@pytest.mark.parametrize("paper", ["Letter", "A4"])
@pytest.mark.parametrize("jobs", [3, 6])
def test_a_new_run_prints_every_saved_certification_that_has_not_expired(router, db, paper, jobs):
    """6 saved, 1 expired: the 5 others, in the Profile page's order, exactly as saved; on one page for 1-4 jobs, on
    page 2 before Education for 5 or more. Nothing else certified is printed, and no row is left to tick."""
    db.set_settings({"paper_size": paper})
    profile = person(jobs, SAVED)
    before = profile.model_copy(deep=True)
    result = tailored(router, db, profile)
    assert result.status == "ok" and result.fits, result.error
    assert result.resume.certifications == PRINTED and result.certifications == []
    assert result.style.layout == page_fit.LAYOUT == 4 and result.style.paper == paper
    assert result.pages == result.page_target == (1 if jobs < 5 else 2)
    assert profile == before and result.resume.profile == before  # the saved text never changes, the issuer too
    pdf = render_resume_pdf(result.resume, result.style)[0]
    assert new_design_names(pdf) == "Certifications: " + ", ".join(cert.name for cert in PRINTED)
    lines = page_lines(pdf)
    headings = [(page, line) for page, line in lines if line in ("EDUCATION AND CERTIFICATIONS", "SKILLS")]
    on = 1 if jobs < 5 else 2
    assert headings == [(on, "EDUCATION AND CERTIFICATIONS"), (on, "SKILLS")]  # on page 2 for 6 jobs
    text = "\n".join(line for _page, line in lines)
    assert EXPIRED.name not in text and "Fabrikam Certified" not in text  # the expired one is never printed
    for other in ("Databricks", "Solutions Architect", "ScrumMaster", "Verify", "Microsoft and LinkedIn",
                  "LinkedIn Learning"):
        assert other not in text, other


def test_each_line_is_name_and_issuer_with_an_underlined_credential_link_on_the_right():
    """'Credential' sits where the dates were: right-aligned, in the dates' gray, underlined, a link to the
    certification's own link. No dates and no 'Verify'. A certification without a link, or with one no browser
    should open ('javascript:...'), has nothing on the right."""
    style = credential_style("Letter")
    pdf = render_resume_pdf(written(PRINTED), style)[0]
    assert section(pdf) == PRINTED_LINES
    for date_part in ("2024", "2025", "2029", "2030", "2023", "2022", "Expires", "\u2013"):
        assert not any(date_part in line for line in section(pdf)), date_part
    links = links_below_the_header(pdf)
    assert [(page, text, uri) for page, text, uri, *_edges in links] == [
        (1, "Credential", AZURE.url), (1, "Credential", PROMPTING.url), (1, "Credential", CKAD.url)]
    sheet = resume_sheet(written(PRINTED), style)
    underlines = [line for _page, line in gray_lines(pdf) if line["top"] > 120]
    assert len(underlines) == 3
    for line, (_page, _text, _uri, x0, x1, bottom) in zip(underlines, links):
        assert line["x0"] == pytest.approx(x0, abs=0.02) and line["x1"] == pytest.approx(x1, abs=0.02)
        assert line["linewidth"] == pytest.approx(RULE_WIDTH) and line["top"] < bottom  # inside its line
        assert x1 == pytest.approx(sheet.margin + sheet.width, abs=0.05)  # on the right, as the dates were
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        words = [w for w in document.pages[0].extract_words(extra_attrs=["size"]) if w["text"] == "Credential"]
    assert len(words) == 3 and all(w["size"] == pytest.approx(pdf_module.DATE_SIZE * style.font_pt, abs=0.01)
                                   for w in words)


@pytest.mark.parametrize("saved,printed", [
    ("LinkedIn Learning", "LinkedIn"),
    ("linkedin   learning", "LinkedIn"),
    ("  LINKEDIN LEARNING ", "LinkedIn"),
    ("Microsoft and LinkedIn", "Microsoft"),
    ("Microsoft & LinkedIn", "Microsoft"),
    ("LinkedIn and Microsoft", "Microsoft"),
    ("Microsoft  AND  linkedin", "Microsoft"),
    ("Microsoft and LinkedIn Learning", "Microsoft"),
    ("LinkedIn & Tailspin Toys", "Tailspin Toys"),
    ("Microsoft&LinkedIn", "Microsoft"),  # '&' with or without spaces around it
    ("Microsoft &LinkedIn", "Microsoft"),
    ("Microsoft& LinkedIn", "Microsoft"),
    ("LinkedIn Learning&Microsoft", "Microsoft"),
    ("Northwind & Contoso and LinkedIn", "Northwind & Contoso"),  # an '&' inside the other company's name stays
    ("LinkedIn", "LinkedIn"),
    ("The Linux Foundation", "The Linux Foundation"),
    ("Northwind and Contoso", "Northwind and Contoso"),  # no LinkedIn: as written
    ("Contoso&Fabrikam", "Contoso&Fabrikam"),
    ("Contoso", "Contoso"),
    ("", ""),
])
def test_the_printed_issuer_is_only_the_issuing_company(saved, printed):
    assert pdf_module.printed_issuer(saved) == printed


def test_the_issuer_changes_only_where_it_is_printed():
    """The resume's own data and its profile keep the issuer as saved; only the line shows the issuing company."""
    resume = written([AZURE, PROMPTING])
    pdf = render_resume_pdf(resume, credential_style("Letter"))[0]
    assert section(pdf)[:2] == PRINTED_LINES[:2]
    assert [c.issuer for c in resume.certifications] == ["Microsoft and LinkedIn", "LinkedIn Learning"]
    assert [c.issuer for c in resume.profile.certifications] == ["Microsoft and LinkedIn", "LinkedIn Learning"]


def test_a_long_name_and_issuer_wrap_on_the_left_beside_credential():
    """A line too long for the room left of 'Credential' wraps by words there, as a job line wraps beside its dates:
    two lines, measured the same way where the page is fitted (Sheet.row_height)."""
    long = Certification(name=("Contoso Certified Machine Learning and Generative AI Solutions Engineer \u2013 "
                               "Professional"), issuer="Contoso Academy of Applied Cloud Engineering",
                         url=LINK + "contoso-long")
    style = credential_style("Letter")
    one, two = resume_sheet(written([NO_LINK]), style), resume_sheet(written([NO_LINK, long]), style)
    line = one.size * one.line
    assert two.y == pytest.approx(one.y + 2 * line + pdf_module.ENTRY_GAP * one.gap_unit)
    pdf = render_resume_pdf(written([long]), style)[0]
    rows = section(pdf)
    assert len(rows) == 2 and rows[0].endswith(" Credential") and "Credential" not in rows[1], rows
    assert " ".join(rows).replace(" Credential", "") == f"{long.name} \u00b7 {long.issuer}"
    (link,) = links_below_the_header(pdf)
    assert link[1:3] == ("Credential", long.url)


def test_the_word_file_prints_the_same_lines_with_credential_as_a_hyperlink():
    doc = resume_docx(written(PRINTED), credential_style("Letter"))
    rows = word_rows(doc)
    assert [p.text for p in rows] == WORD_ROWS
    for row, cert in zip(rows, PRINTED):
        if cert in (NO_LINK, UNSAFE):
            assert row.hyperlinks == [] and "Credential" not in row.text
            continue
        (link,) = row.hyperlinks
        assert (link.text, link.address) == ("Credential", cert.url)
        (run,) = link.runs
        assert run._r.find(f"{qn('w:rPr')}/{qn('w:u')}").get(qn("w:val")) == "single"  # underlined
        assert str(run.font.color.rgb) == MUTED[1:]  # in the line's own gray, never Word's blue
    texts = "\n".join(p.text for p in Document(io.BytesIO(doc)).paragraphs)
    for gone in ("Verify", "Mar 2025", "Nov 2024", "Jan 2024", "Microsoft and LinkedIn", "LinkedIn Learning"):
        assert gone not in texts, gone


# a 'Name \u00b7 Issuer' longer than the room left of 'Credential', on Letter and A4: two lines on the PDF
LONG_LINE = Certification(name="Contoso Certified Machine Learning and Generative AI Solutions Engineer",
                          issuer="Contoso Academy of Data", url=LINK + "contoso-ml-engineer")


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_the_word_file_keeps_the_room_of_credential_free_as_the_pdf_does(paper):
    """A long line wraps in the room left of 'Credential' in the Word file too, never into the word or past the
    margin: the paragraph's right indent is the word's width and the gap before it (the room the PDF keeps, Sheet.row),
    and the word's right tab stop stays at the margin, past the indent. The text is as before, so the file reads back
    the same. A line with nothing on the right keeps the whole width."""
    style = credential_style(paper)
    body = style.font_pt
    resume = written([LONG_LINE, NO_LINK])
    assert len(section(render_resume_pdf(resume, style)[0])) == 3  # the long one on 2 lines on the PDF
    data = resume_docx(resume, style)
    margins = Document(io.BytesIO(data)).sections[0]
    wrapped, plain = word_rows(data)
    assert wrapped.text == f"{LONG_LINE.name} \u00b7 {LONG_LINE.issuer}\tCredential"
    fmt = wrapped.paragraph_format
    keep = (pdf_module.text_width("Credential", pdf_module.REGULAR, pdf_module.DATE_SIZE * body)
            + pdf_module.DATE_GAP * body)
    assert fmt.right_indent is not None and fmt.right_indent.pt == pytest.approx(keep, abs=0.05)
    (stop,) = fmt.tab_stops
    assert stop.alignment == WD_TAB_ALIGNMENT.RIGHT
    width = margins.page_width.pt - margins.left_margin.pt - margins.right_margin.pt
    assert stop.position.pt == pytest.approx(width, abs=0.1)  # at the margin (each part in whole twips)
    assert plain.text == WORD_ROWS[3] and plain.paragraph_format.right_indent is None


@pytest.mark.skipif(shutil.which("soffice") is None or shutil.which("fc-match") is None,
                    reason="lays the Word file out with LibreOffice, in the Inter font")
def test_a_word_processor_puts_credential_beside_the_wrapped_text_inside_the_margin(tmp_path):
    """The Word file of a long line laid out by a word processor (LibreOffice), on Letter and A4: every letter stays
    inside the right margin, and 'Credential' is a word of its own at the margin, on the line of the text's end. Before,
    it was drawn glued to the text and past the margin on A4 ('...Academy of DataCredential'), and alone on a line of
    its own on Letter."""
    font = subprocess.run(["fc-match", "Inter"], capture_output=True, text=True, check=False).stdout
    if not font.startswith("Inter"):
        pytest.skip("the Inter font is not installed: the word processor would lay the file out in another font")
    papers = {paper: credential_style(paper) for paper in ("Letter", "A4")}
    for paper, style in papers.items():
        (tmp_path / f"{paper}.docx").write_bytes(resume_docx(written([LONG_LINE]), style))
    subprocess.run(["soffice", f"-env:UserInstallation={(tmp_path / 'profile').as_uri()}", "--headless",
                    "--convert-to", "pdf", "--outdir", str(tmp_path),
                    *(str(tmp_path / f"{paper}.docx") for paper in papers)],
                   check=True, capture_output=True, timeout=300)
    problems = []
    for paper, style in papers.items():
        with pdfplumber.open(tmp_path / f"{paper}.pdf") as document:
            page = document.pages[0]
            edge = page.width - style.margin_in * 72  # the right margin
            past = max(char["x1"] for char in page.chars) - edge
            words = page.extract_words()
        if past > 1.0:
            problems.append(f"{paper}: text {past:.1f} pt past the right margin")
        found = [word["text"] for word in words if "Credential" in word["text"]]
        if found != ["Credential"]:
            problems.append(f"{paper}: {found}, not the word 'Credential' alone")
            continue
        (credential,) = (word for word in words if word["text"] == "Credential")
        if abs(credential["x1"] - edge) > 1.0:
            problems.append(f"{paper}: 'Credential' ends {credential['x1'] - edge:.1f} pt from the margin")
        beside = [word for word in words if word is not credential and abs(word["bottom"] - credential["bottom"]) < 2]
        if not beside or max(word["x1"] for word in beside) > credential["x0"] - 3:
            problems.append(f"{paper}: 'Credential' is not beside the end of the text: {[w['text'] for w in beside]}")
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("kind", ["pdf", "docx"])
def test_an_upload_of_a_new_resume_reads_credential_as_its_link(kind):
    """The Base-resume reader takes the address behind 'Credential', as behind 'Verify': a new resume uploaded again
    keeps each certification's link, with its issuer as printed (it prints no dates)."""
    resume, style = written(PRINTED), credential_style("Letter")
    data = render_resume_pdf(resume, style)[0] if kind == "pdf" else resume_docx(resume, style)
    read = parse_resume_text(extract_text(data, f"resume.{kind}")).certifications
    assert [(c.name, c.issuer, c.year, c.expires, c.url) for c in read] == [
        (AZURE.name, "Microsoft", "", "", AZURE.url), (PROMPTING.name, "LinkedIn", "", "", PROMPTING.url),
        (CKAD.name, "The Linux Foundation", "", "", CKAD.url), (NO_LINK.name, "Contoso", "", "", ""),
        (UNSAFE.name, "Tailspin Toys", "", "", "")]


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_the_word_file_of_a_long_line_reads_back_as_one_certification(paper):
    """The Word file keeps a wrapped line in one paragraph, so an upload of it reads one certification, as saved."""
    resume, style = written([LONG_LINE, NO_LINK]), credential_style(paper)
    read = parse_resume_text(extract_text(resume_docx(resume, style), "resume.docx")).certifications
    assert [(c.name, c.issuer, c.url) for c in read] == [(LONG_LINE.name, LONG_LINE.issuer, LONG_LINE.url),
                                                         (NO_LINK.name, NO_LINK.issuer, "")]


def test_the_readme_says_a_wrapped_pdf_line_may_read_as_two():
    """The rules reader reads the PDF's text line by line, so the second line of a wrapped certification may read as
    one more certification (it has no way to tell). The README's Known limits say so, and what to do."""
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert ("On a resume made here, a very long certification (its name and issuer) can take two lines on the PDF. If "
            "you upload that PDF again with **Rules only**, the second line may be read as one more certification. So "
            "check the **Certifications you have passed** box after the upload. The Word file is read correctly."
            ) in readme


# ------------------------------------------------------------------ no switch, and the model never picks
def test_settings_has_no_certifications_switch(client):
    page = client.get("/settings").text
    for gone in ("certifications_section", "Certifications section", "Print a Certifications section",
                 "certifications-help"):
        assert gone not in page, gone
    assert "certifications_section" not in config.DEFAULT_SETTINGS
    assert "certifications_section" not in client.get("/api/settings").json()["settings"]


@pytest.mark.parametrize("value", [True, False, "true", 1, None])
def test_a_save_that_still_sends_the_switch_is_accepted_and_the_key_ignored(client, value):
    """A Settings page opened before still sends it: the save works, and the key is ignored."""
    saved = client.put("/api/settings", json={"paper_size": "A4", "certifications_section": value})
    assert saved.status_code == 200, saved.text
    settings = saved.json()["settings"]
    assert settings["paper_size"] == "A4" and "certifications_section" not in settings
    assert "certifications_section" not in client.app.state.db.get_settings()


@pytest.mark.parametrize("stored", [False, True])
def test_a_stored_switch_changes_nothing(router, db, registry, stored):
    """With a stored Settings > Certifications section, off or on, a new run prints the same full section, and every
    prompt is the one the switch's "off" sent: no <candidate_certifications> block, no certification of the person's,
    and the one-line rule that lists only the job post's own."""
    store_old_switch(db, stored)
    assert "certifications_section" not in db.get_settings()
    recording = Recording(FakeClient(registry.get(DEMO)))
    router.overrides[DEMO] = recording
    result = tailored(router, db, person(3, SAVED))
    assert result.status == "ok", result.error
    assert result.resume.certifications == PRINTED and result.certifications == []
    off = tailor_system("estimate", "us", certifications_section=False)
    drafts = [call for call in recording.calls if call["schema_name"] in ("tailor_output", "tailor_revision")]
    assert drafts
    for call in drafts:
        assert call["system"] == off and "<candidate_certifications>" not in call["user"]
        if RETRY_MARKER not in call["user"]:
            assert not any(cert.name in call["user"] for cert in SAVED)
        assert call["context"].get("certifications_section", False) is False
        if call["schema_name"] == "tailor_output":
            assert call["answer"]["certifications"] == []  # the job post names none, so the demo lists none
    assert new_design_names(render_resume_pdf(result.resume, result.style)[0]) == "Certifications: " + ", ".join(
        cert.name for cert in PRINTED)


def test_the_persons_certifications_stay_out_of_the_text(router, db):
    """They are printed only in their own section: never in the headline, the summary, the skills or a bullet."""
    result = tailored(router, db, person(3, SAVED))
    resume = result.resume
    text = " ".join([resume.headline, *resume.specialties, resume.summary,
                     *(skill for group in resume.skills for skill in group.skills),
                     *(bullet for exp in resume.experience for bullet in exp.bullets)])
    for cert in SAVED:
        assert cert.name not in text, cert.name


def test_a_new_run_through_the_app_prints_every_one_and_has_no_rows(client):
    resume_id = save_profile(client)["id"]
    box = "\n".join(f"{c.name} | {c.issuer} | {c.year}{' - ' + c.expires if c.expires else ''}"
                    f"{' | ' + c.url if c.url.startswith('https') else ''}" for c in SAVED if c is not UNSAFE)
    saved = client.put(f"/api/resumes/{resume_id}/certifications", json={"text": box})
    assert saved.status_code == 200, saved.text
    run = tailor(client, profile_id=resume_id).json()
    assert run["status"] == "ok" and run["certifications"] == []
    assert [c["name"] for c in run["resume"]["certifications"]] == [c.name for c in PRINTED if c is not UNSAFE]
    pdf = client.get(f"/api/runs/{run['run_id']}/resume.pdf").content
    names = ", ".join(cert.name for cert in PRINTED[:4])
    assert new_design_names(pdf) == "Certifications: " + names  # the new design's one line
    docx = client.get(f"/api/runs/{run['run_id']}/resume.docx").content
    assert "Certifications: " + names in [p.text for p in Document(io.BytesIO(docx)).paragraphs]
    assert client.put(f"/api/runs/{run['run_id']}/certifications", json={"have": []}).status_code == 409
    profile = client.get("/api/resumes").json()["resumes"][0]["profile"]
    assert [c["issuer"] for c in profile["certifications"]][:2] == ["Microsoft and LinkedIn", "LinkedIn Learning"]


# ------------------------------------------------------------------ the Tailor page
def test_the_tailor_page_has_no_certifications_box():
    page = TAILOR_PAGE.read_text(encoding="utf-8")
    for gone in ("Certifications for this job", "I have it", 'id="certs"', "cert-rows", "showCertifications",
                 "tickCertification", "cert-note", "/certifications`"):
        assert gone not in page, gone


TAILOR_HARNESS = DOM + r"""
// Runs the Tailor page's whole script, then shows a result whose run still holds rows (a run made before, with
// Settings > Certifications section on), and prints every text and checkbox the page then shows.
async function show(c) {
  const page = fs.readFileSync(process.argv[2], 'utf8');
  const code = page.slice(page.indexOf('<script>') + '<script>'.length, page.lastIndexOf('</script>'));
  const { $, $$ } = documentOf();
  ['#result', '#toggles', '#timing', '#steps', '#links', '#check'].forEach(id => $(id).classList.add('hidden'));
  const api = async path => {
    if (path === '/api/resumes') return { resumes: [] };
    if (path === '/api/settings') return { resolved: { resume: 'model-a', cover_letter: 'model-a' } };
    if (path === '/api/models') return { models: [{ id: 'model-a', label: 'Model A', demo: false }] };
    throw new Error(`No stand-in for ${path}`);
  };
  const history = { state: null, replaceState(state) { this.state = state; } };
  const shown = new Function('$', '$$', 'el', 'api', 'finished', 'notice', 'chip', 'money', 'ME', 'recallValue',
    'rememberValue', 'location', 'history', 'window', 'document', code + '\nreturn { showResult };')(
    $, $$, el, api, async data => data, notice, words => el('span', { text: words }), String,
    { id: '1', admin: true }, () => null, () => {}, { search: '' }, history,
    { matchMedia: () => ({ matches: false }), addEventListener() {} }, { addEventListener() {} });
  await settle();
  shown.showResult({ run_id: 7, status: 'ok', pages: 1, fits: true, coverage: { score: 0.9 }, cover_letter: null,
    spelling: 'us', plan: 'A', certifications: c.rows });
  const tags = ['label', 'input', 'span', 'strong', 'h3', 'p', 'div', 'button', 'a'];
  const texts = [...new Set(tags.flatMap(tag => $$(tag)))].map(text);
  return { ticks: texts.filter(words => words.includes('I have it')).length,
    boxes: $$('input').filter(n => n.attributes.type === 'checkbox').length,
    names: texts.filter(words => c.rows.some(row => words.includes(row.name))).length };
}
(async () => {
  const cases = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
  const out = {};
  for (const [name, c] of Object.entries(cases)) out[name] = await show(c);
  console.log(JSON.stringify(out));
})().catch(err => { console.error(err); process.exit(1); });
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="runs the Tailor page's own script with Node.js")
def test_the_tailor_page_shows_no_ticks_even_for_a_run_made_before(tmp_path):
    rows = [{"name": CKAD.name, "issuer": CKAD.issuer, "year": CKAD.year, "expires": CKAD.expires, "have": True,
             "url": CKAD.url},
            {"name": "Contoso Certified Data Engineer", "issuer": "Contoso", "year": "", "expires": "", "have": False,
             "url": ""}]
    seen = node_run(tmp_path, TAILOR_HARNESS, TAILOR_PAGE, {"old": {"rows": rows}, "new": {"rows": []}})
    assert seen["old"] == seen["new"] == {"ticks": 0, "boxes": 0, "names": 0}


# ------------------------------------------------------------------ the Profile page
def test_a_stale_save_on_the_profile_page_names_only_another_tab(client):
    """Two Profile tabs: the second one's save is refused, since the list changed after that tab was opened. The
    message names only the other tab: the Tailor page has no ticks to look for any more."""
    resume_id = save_profile(client)["id"]
    url = f"/api/resumes/{resume_id}/certifications"
    first = client.put(url, json={"text": f"{CKAD.name} | {CKAD.issuer} | 2024", "loaded": []})
    assert first.status_code == 200, first.text
    stale = client.put(url, json={"text": f"{NO_LINK.name} | {NO_LINK.issuer} | 2023", "loaded": []})
    assert stale.status_code == 409
    assert stale.json()["detail"] == "This list was changed in another tab. Reload this page and save again."
    kept = client.get("/api/resumes").json()["resumes"][0]["profile"]["certifications"]
    assert [cert["name"] for cert in kept] == [CKAD.name]  # the stale save changed nothing


# ------------------------------------------------------------------ the page fit
EIGHT = [Certification(name=f"Contoso Certified Cloud Engineer, level {i + 1}", issuer="Contoso", year="2024",
                       url=LINK + f"contoso-cloud-{i + 1}") for i in range(8)]


@pytest.mark.parametrize("jobs", [3, 6])
def test_many_certifications_still_fit_and_none_is_dropped(router, db, jobs):
    """8 certifications: the resume keeps its pages and prints all 8. The plan makes room for every line as printed,
    so a one-page resume gets fewer bullets (two pages keep page 2's fixed counts); bullets are removed only as the
    page needs, and the notes say so."""
    profile, plain = person(jobs, EIGHT), person(jobs, [])
    today = date.today()
    pages, plan = page_fit.plan_pages(profile, "Letter", today, page_fit.job_relevance(profile, SAMPLE_JD))
    _pages, without = page_fit.plan_pages(plain, "Letter", today, page_fit.job_relevance(plain, SAMPLE_JD))
    assert pages == (1 if jobs < 5 else 2)
    if jobs < 5:
        assert sum(plan) < sum(without), (plan, without)
    result = tailored(router, db, profile)
    assert result.status == "ok" and result.fits and result.pages == result.page_target == pages, result.notes
    assert result.resume.certifications == EIGHT  # none is ever dropped to fit
    kept = sum(len(exp.bullets) for exp in result.resume.experience)
    removed = [note for note in result.notes if note.startswith("Removed ") and "bullet(s) to fit" in note]
    if kept < sum(plan):
        assert removed and int(removed[0].split()[1]) == sum(plan) - kept, result.notes
    else:
        assert removed == [], result.notes
    pdf = render_resume_pdf(result.resume, result.style)[0]
    assert new_design_names(pdf) == "Certifications: " + ", ".join(cert.name for cert in EIGHT)
    lines = page_lines(pdf)
    assert max(page for page, _line in lines) == pages
    # on page 2 for 6 jobs, with Education
    assert [page for page, line in lines if line == "EDUCATION AND CERTIFICATIONS"] == [pages]


def test_the_plan_keeps_room_for_every_unexpired_certification():
    """The plan copies each certification a new resume prints, with its link (its line as printed), and no expired
    one: 8 take more room than 3 ([3, 2, 1] bullets, not [5, 2, 2]), and an expired one none."""
    profile = person(3, EIGHT)
    planned = page_fit._plan_resume(profile, [2, 1, 1])
    assert planned.certifications == EIGHT
    assert page_fit._plan_resume(person(3, SAVED), [2, 1, 1]).certifications == PRINTED
    three = page_fit.plan_pages(person(3, EIGHT[:3]), "Letter", date(2026, 12, 15))
    eight = page_fit.plan_pages(profile, "Letter", date(2026, 12, 15))
    assert three[0] == eight[0] == 1 and sum(eight[1]) < sum(three[1])


# ------------------------------------------------------------------ runs saved before
def saved_before(layout: int, jobs: int = 3) -> Resume:
    """A run saved before this change: at layout 2 its 3 printed picks (their dates, and an underlined 'Verify' for the
    ones with a link; the issuer as written), at layouts 0 and 1 up to 4, saved before the links (none)."""
    if layout == 2:
        printed = [CKAD, AZURE, NO_LINK]
    else:
        printed = [cert.model_copy(update={"url": ""}) for cert in (CKAD, AZURE, NO_LINK, PROMPTING)]
    return written(printed, jobs)


OLD_STYLES = {
    "layout 0": (FitStyle(), 3),
    "layout 1": (styles("Letter", 1)[0], 3),
    "layout 2": (styles("Letter", 2)[0], 3),
    "layout 2, two pages": (styles("Letter", 2, 2)[0], 5),
}
# (pages, the digest of everything the PDF draws (test_two_pages.drawing), the PDF's certification lines, the Word
# file's certification rows), recorded on the code before this change (10bddda), the same on Python 3.11 and 3.13
DATED_LINES = [  # layouts 0 and 1: up to 4, after Education, the dates on the right, the issuer as written
    "Certified Kubernetes Application Developer (CKAD) \u00b7 The Linux Foundation Jan 2024 \u2013 Jan 2030",
    "Azure AI Engineer Associate \u00b7 Microsoft and LinkedIn Mar 2025 \u2013 Mar 2029",
    "Contoso Certified Cloud Practitioner \u00b7 Contoso 2023",
    "Prompt Engineering Foundations \u00b7 LinkedIn Learning Nov 2024",
]
DATED_ROWS = [
    "Certified Kubernetes Application Developer (CKAD) \u00b7 The Linux Foundation\tJan 2024 \u2013 Jan 2030",
    "Azure AI Engineer Associate \u00b7 Microsoft and LinkedIn\tMar 2025 \u2013 Mar 2029",
    "Contoso Certified Cloud Practitioner \u00b7 Contoso\t2023",
    "Prompt Engineering Foundations \u00b7 LinkedIn Learning\tNov 2024",
]
VERIFY_LINES = [  # layout 2: 3 at most, before Education, an underlined 'Verify' for a link, the dates on the right
    ("Certified Kubernetes Application Developer (CKAD) \u00b7 The Linux Foundation \u00b7 Verify Jan 2024 \u2013 "
     "Jan 2030"),
    "Azure AI Engineer Associate \u00b7 Microsoft and LinkedIn \u00b7 Verify Mar 2025 \u2013 Mar 2029",
    "Contoso Certified Cloud Practitioner \u00b7 Contoso 2023",
]
VERIFY_ROWS = [
    ("Certified Kubernetes Application Developer (CKAD) \u00b7 The Linux Foundation \u00b7 Verify\tJan 2024 \u2013 "
     "Jan 2030"),
    "Azure AI Engineer Associate \u00b7 Microsoft and LinkedIn \u00b7 Verify\tMar 2025 \u2013 Mar 2029",
    "Contoso Certified Cloud Practitioner \u00b7 Contoso\t2023",
]
OLD_FILES = {
    "layout 0": (1, "0b258b6fb3311b1d", DATED_LINES, DATED_ROWS),
    "layout 1": (1, "0818890b62bec0d8", DATED_LINES, DATED_ROWS),
    "layout 2": (1, "ee433eb7ea3e4e83", VERIFY_LINES, VERIFY_ROWS),
    "layout 2, two pages": (2, "412f50e93f7022a2", VERIFY_LINES, VERIFY_ROWS),
}


@pytest.mark.parametrize("case", list(OLD_STYLES))
def test_a_run_saved_before_prints_exactly_what_it_printed(case):
    style, jobs = OLD_STYLES[case]
    layout = style.layout
    resume = saved_before(layout, jobs)
    sheet = resume_sheet(resume, style)
    pages, digest, lines, rows = OLD_FILES[case]
    assert (sheet.pdf.page, drawing(sheet)) == (pages, digest)
    pdf = render_resume_pdf(resume, style)[0]
    assert section(pdf) == lines
    word = word_rows(resume_docx(resume, style))
    assert [p.text for p in word] == rows
    assert all(p.paragraph_format.right_indent is None for p in word)  # the whole width, as before
    if layout == 2:  # its dates, its 'Verify', 3 at most
        assert len(lines) == 3 and "Verify" in " ".join(lines) and "Jan 2024 \u2013 Jan 2030" in " ".join(lines)
        assert "Credential" not in " ".join(lines)


def test_a_run_saved_before_downloads_as_it_was_and_its_ticks_still_work(client):
    """Through the app: a layout-2 run saved before (its rows, 3 printed) keeps its PDF and its Word copy, and the
    "I have it" ticks of such a run are still taken (PUT /api/runs/{id}/certifications), in its own layout."""
    db = client.app.state.db
    resume = saved_before(2)
    rows = [CertificationChoice(name=c.name, issuer=c.issuer, year=c.year, expires=c.expires, have=True, url=c.url)
            for c in resume.certifications]
    rows.append(CertificationChoice(name="Contoso Certified Data Engineer", issuer="Contoso"))
    analysis = JDAnalysis(target_role="Senior Full-Stack Engineer", seniority="Senior", domain="E-commerce",
                          must_have_skills=["TypeScript"], nice_to_have_skills=[], keywords=["React"])
    style = styles("Letter", 2)[0]
    run_id = db.save_run(TailorResult(requested_model=DEMO, status="ok", resume=resume, analysis=analysis,
                                      jd=SAMPLE_JD, page_target=1, style=style, pages=1, fits=True,
                                      certifications=rows, prompt_version="v54"), None, "")
    _pages, _digest, lines, word = OLD_FILES["layout 2"]
    assert section(client.get(f"/api/runs/{run_id}/resume.pdf").content) == lines
    assert [p.text for p in word_rows(client.get(f"/api/runs/{run_id}/resume.docx").content)] == word
    ticked = client.put(f"/api/runs/{run_id}/certifications", json={"have": [True, False, True, False]})
    assert ticked.status_code == 200, ticked.text
    run = db.get_run(run_id)
    assert [c.name for c in run.resume.certifications] == [CKAD.name, NO_LINK.name] and run.style.layout == 2
    text = " ".join(section(client.get(f"/api/runs/{run_id}/resume.pdf").content))
    assert "Verify" in text and "Jan 2024 \u2013 Jan 2030" in text and "Credential" not in text
