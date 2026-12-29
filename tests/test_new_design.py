"""Item 18: every new resume, in both plans, uses the owner's one-page design (FitStyle.layout 4). EB Garamond in
black only; a centred header (the name in bold small capitals, the title line, the contact line joined by bullets);
bold capital headings with a black rule under them; SUMMARY, PROFESSIONAL EXPERIENCE, EDUCATION AND CERTIFICATIONS
and SKILLS last. Each job reads 'Company | company line' with its dates on the right, then 'Title, Town (Mode)' and
its bullets. The company line (Company.about) is read from the uploaded resume by both readers, kept on a new upload,
saved in the Jobs box and printed exactly as written, never sent to the AI. The link boxes on the Tailor page start
unticked. Runs saved before keep exactly what they printed. Taylor Quinn and every company, school and link here are
invented.

New names are read from their modules inside the tests (page_fit.LAYOUT, pdf_module.CLASSIC_SIZE, main.carry_jobs
with Company.about), so on the code before this change each test fails for its own reason."""
import asyncio
import hashlib
import io
import shutil
from datetime import date

import pdfplumber
import pytest
from docx import Document
from docx.enum.text import WD_TAB_ALIGNMENT
from docx.oxml.ns import qn

from app import main, prompts
from app.llm.base import LLMClient
from app.llm.fake_client import FakeClient
from app.llm.schema import strict_json_schema
from app.parsing.heuristic import parse_resume_text
from app.parsing.resume_parser import extract_text
from app.pipeline import page_fit, rules
from app.pipeline.fit import styles
from app.pipeline.tailor import run_tailor
from app.render import pdf as pdf_module
from app.render.docx import resume_docx
from app.render.pdf import render_resume_pdf, resume_layout, resume_sheet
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
)

from .conftest import SAMPLE_JD
from .test_api import save_profile
from .test_link_choice import (
    GITHUB,
    LINK_JD,
    LINK_JOB,
    LINKEDIN,
    SAVED,
    TAILOR_HARNESS,
    TAILOR_PAGE,
    WEBSITE,
    entry_of,
    node_run,
)
from .test_two_pages import drawing

TODAY = date(2026, 12, 20)
LINK = "https://www.example.com/credentials/"
CERTS = [
    Certification(name="Contoso Certified Data Engineer", issuer="Contoso", year="2024", url=LINK + "data-engineer"),
    Certification(name="Fabrikam Spark Developer", issuer="Fabrikam", year="2023", url=LINK + "spark"),
    Certification(name="Northwind Cloud Practitioner", issuer="Northwind Labs", year="2022"),  # no link: plain text
    Certification(name="Tailspin Scrum Master", issuer="Tailspin Toys", year="2021", url="javascript:alert(1)"),
]
ABOUT = "Patient intake software \u00b7 300 clinics"
JOBS = [
    Company(name="Northwind Labs", about=ABOUT, start="Jan 2024", end="Present", mode="Remote",
            location="Austin, TX"),
    Company(name="Bluefin Commerce", about="Online checkout for 4.6K stores", start="Jun 2021", end="Dec 2023",
            location="Dallas, TX"),
    Company(name="Contoso", start="Jan 2019", end="May 2021", mode="Hybrid"),  # no company line, no town
    Company(name="Fabrikam", about="Retail analytics", start="Jan 2017", end="Dec 2018"),
    Company(name="Tailspin Toys", about="Toy maker", start="Jan 2015", end="Dec 2016", location="Austin, TX"),
    Company(name="Tailspin Sports", start="Jan 2013", end="Dec 2014"),
]
BULLETS = [
    "Rebuilt the claims pipeline in Spark and Python on AWS, cutting nightly run time from 6 hours to 95 minutes.",
    "Moved 40 reporting jobs to dbt models with tests, cutting month-end data fixes from 14 to 3 a quarter.",
    "Led the move of patient intake events to Kafka streams, so 300 clinics see new records within 2 minutes.",
]
SUMMARY = ("Senior Data Engineer with 9+ years of experience building data platforms for healthcare and retail "
           "companies. Built Spark and Python pipelines on AWS, cutting nightly run time from 6 hours to 95 minutes.")
SKILLS = [SkillGroup(category="Languages", skills=["Python", "SQL", "Scala", "Go"]),
          SkillGroup(category="Data and Cloud", skills=["Spark", "Kafka", "dbt", "Airflow", "AWS", "Snowflake"])]


def person(jobs: int = 3, certifications: list[Certification] = CERTS, contact: Contact | None = None) -> Profile:
    return Profile(
        name="Taylor Quinn",
        contact=contact or Contact(email="taylor@example.com", phone="(555) 010-2030", location="Austin, TX"),
        companies=[job.model_copy() for job in JOBS[:jobs]],
        education=[Education(school="Tailspin University", degree="B.S.", field="Computer Science",
                             location="Austin, TX", start="Aug 2011", end="May 2015")],
        certifications=[cert.model_copy() for cert in certifications])


def written(jobs: int = 3, counts: list[int] | None = None, certifications: list[Certification] = CERTS,
            profile: Profile | None = None) -> Resume:
    profile = profile or person(jobs, certifications)
    counts = counts or [3, 2, 2, 2, 2, 2][:jobs]
    return Resume(profile=profile, headline="Senior Data Engineer", specialties=["Data Platforms", "Spark", "AWS"],
                  summary=SUMMARY, skills=SKILLS,
                  experience=[ResumeExperience(company_index=i, job_title="Senior Data Engineer",
                                               bullets=[BULLETS[(i + j) % 3] for j in range(n)])
                              for i, n in enumerate(counts)],
                  certifications=[cert.model_copy() for cert in certifications])


def new_style(paper: str = "Letter", jobs: int = 3, pages: int = 1) -> FitStyle:
    return page_fit.plan_style(paper, pages, jobs)


def lines_of(pdf: bytes) -> list[tuple[int, str]]:
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        return [(number, line) for number, page in enumerate(document.pages, 1)
                for line in (page.extract_text() or "").splitlines()]


def text_lines(pdf: bytes) -> list[str]:
    return [line for _page, line in lines_of(pdf)]


def chars_of(pdf: bytes, page: int = 0) -> list[dict]:
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        return list(document.pages[page].chars)


def fonts_of(chars: list[dict], text: str) -> set[str]:
    """The fonts (without their subset tag) of the first run of `text` (spaces left out) among the page's
    characters."""
    letters = [char for char in chars if char["text"].strip()]
    text = "".join(text.split())
    start = "".join(char["text"] for char in letters).index(text)
    return {char["fontname"].split("+")[-1] for char in letters[start:start + len(text)]}


def black(color) -> bool:
    """A colour as pdfplumber gives it (a number, or a tuple of gray or RGB parts) is black."""
    parts = color if isinstance(color, (tuple, list)) else (color,)
    return all(abs(part) < 1e-6 for part in parts)


# ------------------------------------------------------------------ the gate
def test_every_new_run_is_laid_out_in_the_new_design_at_its_own_sizes():
    assert page_fit.LAYOUT == 4
    design = page_fit.design_style("Letter")
    assert design.layout == 4 and (design.font_pt, design.margin_in) == (pdf_module.CLASSIC_SIZE, 0.7) == (10.5, 0.7)
    assert FitStyle(layout=4).layout == 4
    with pytest.raises(ValueError):  # layout 5 is the person's own design (Item 20, tests/test_own_design.py)
        FitStyle(layout=6)
    ladder = styles("A4", 4, 2)
    assert all(step.layout == 4 and step.break_before_job == 2 for step in ladder)
    assert [step.font_pt for step in ladder] == sorted((step.font_pt for step in ladder), reverse=True)
    assert ladder[0].font_pt == 10.5 and ladder[-1].inline_skills and ladder[-2].spacing < 1
    sheet = pdf_module._resume_page(design)
    assert round(sheet.top / 72, 3) == 0.55 and round(sheet.margin / 72, 3) == 0.7  # top 0.55 in, sides 0.7 in
    assert round(sheet.text_x / 72, 3) == 0.25  # a bullet's hanging indent


# ------------------------------------------------------------------ the PDF's lines and fonts
def test_the_pdf_prints_the_owners_design_in_order_with_its_fonts():
    pdf, pages = render_resume_pdf(written(), new_style())
    assert pages == 1
    lines = text_lines(pdf)
    assert lines[:3] == ["Taylor Quinn", "Senior Data Engineer | Data Platforms | Spark | AWS",
                         "Austin, TX \u2022 (555) 010-2030 \u2022 taylor@example.com"]
    headings = [line for line in lines if line in ("SUMMARY", "PROFESSIONAL EXPERIENCE",
                                                   "EDUCATION AND CERTIFICATIONS", "SKILLS")]
    assert headings == ["SUMMARY", "PROFESSIONAL EXPERIENCE", "EDUCATION AND CERTIFICATIONS", "SKILLS"]
    at = lines.index("PROFESSIONAL EXPERIENCE")
    assert lines[at + 1] == f"Northwind Labs | {ABOUT} Jan 2024 \u2013 Present"
    assert lines[at + 2] == "Senior Data Engineer, Austin, TX (Remote)"
    assert lines[at + 3].startswith("\u2022 Rebuilt the claims pipeline")
    assert "Bluefin Commerce | Online checkout for 4.6K stores Jun 2021 \u2013 Dec 2023" in lines
    assert "Senior Data Engineer, Dallas, TX" in lines  # no work mode known
    assert "Contoso Jan 2019 \u2013 May 2021" in lines  # no company line: the company alone
    assert "Senior Data Engineer (Hybrid)" in lines  # no town
    education = lines.index("EDUCATION AND CERTIFICATIONS")
    assert lines[education + 1] == "Tailspin University, B.S. in Computer Science May 2015"
    certifications = " ".join(lines[education + 2:lines.index("SKILLS")])
    assert certifications == ("Certifications: Contoso Certified Data Engineer, Fabrikam Spark Developer, Northwind "
                              "Cloud Practitioner, Tailspin Scrum Master")
    assert "Credential" not in " ".join(lines) and "Contoso Certified Data Engineer \u00b7" not in " ".join(lines)
    assert lines[-2:] == ["Languages: Python, SQL, Scala, Go",
                          "Data and Cloud: Spark, Kafka, dbt, Airflow, AWS, Snowflake"]

    chars = chars_of(pdf)
    # the name in EB Garamond Bold small capitals, 22 pt: its small letters are the font's own small capitals, and its
    # text still reads 'Taylor Quinn'
    assert fonts_of(chars, "TaylorQuinn") == {"EBGaramondSCBold"}
    assert {round(char["size"], 1) for char in chars if char["top"] < 60} == {22.0}
    assert fonts_of(chars, "Senior Data Engineer | Data Platforms".replace(" ", "")) == {"EBGaramond"}
    assert fonts_of(chars, "PROFESSIONALEXPERIENCE") == {"EBGaramondBold"}
    assert fonts_of(chars, "NorthwindLabs") == {"EBGaramondBold"}
    assert fonts_of(chars, ABOUT.replace(" ", "")) == {"EBGaramondItalic"}
    assert fonts_of(chars, "Jan2024\u2013Present") == {"EBGaramond"}
    assert fonts_of(chars, "SeniorDataEngineer,Austin") == {"EBGaramondBold", "EBGaramond"}
    assert fonts_of(chars, "Certifications:") == {"EBGaramondBold"}
    assert fonts_of(chars, "Languages:") == {"EBGaramondBold"}
    assert fonts_of(chars, "Python,SQL") == {"EBGaramond"}
    # black text only, no colour anywhere
    assert all(black(char["non_stroking_color"] or 0) for char in chars)
    # the dates end at the right margin, the name and contact line are centred
    page_width = 612
    dates = [char for char in chars if char["text"] == "t" and abs(char["x1"] - (page_width - 0.7 * 72)) < 1.5]
    assert dates  # 'Present' ends at the margin


def test_superscripts_print_as_written_and_a_missing_symbol_leaves_no_gap():
    """The italic file lacks superscript digits, but only the company line is italic: the upright text keeps 'm\u00b2'
    and 'O(n\u00b2)' as written. A symbol no EB Garamond file has (a star, a check mark) is left out of the text and
    its width, so the line shows no empty gap."""
    resume = written(1, counts=[2])
    resume.experience[0].bullets[0] = "Planned a 12,000 m\u00b2 warehouse and cut O(n\u00b2) matching to linear time."
    data, _pages = resume_sheet(resume, new_style()).finish()
    with pdfplumber.open(io.BytesIO(data)) as document:
        text = document.pages[0].extract_text()
    assert "12,000 m\u00b2 warehouse" in text and "O(n\u00b2)" in text
    for weight in (pdf_module.G_REGULAR, pdf_module.G_SEMIBOLD, pdf_module.G_BOLD, pdf_module.G_SMALL_CAPS):
        assert pdf_module.drawable("m\u00b2", weight) == "m\u00b2"
    assert pdf_module.drawable("m\u00b2", pdf_module.G_ITALIC) == "m2"  # the italic's own table
    assert pdf_module.drawable("rated \u2605 by 3 teams \u2713", pdf_module.G_REGULAR) == "rated  by 3 teams "
    assert pdf_module.drawable("\u2605", pdf_module.REGULAR) == "\u2605"  # Inter's table, for older runs, is as before


def test_each_heading_has_a_black_rule_across_the_text_width_under_it():
    pdf = render_resume_pdf(written(), new_style())[0]
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        page = document.pages[0]
        rules_drawn = [line for line in page.lines if abs(line["top"] - line["bottom"]) < 0.01]
        headings = [word for word in page.extract_words() if word["text"] in ("SUMMARY", "PROFESSIONAL",
                                                                                "EDUCATION", "SKILLS")]
    assert len(rules_drawn) == 4  # one under each heading, and no underline anywhere
    for rule, heading in zip(sorted(rules_drawn, key=lambda r: r["top"]), sorted(headings, key=lambda w: w["top"])):
        assert heading["bottom"] < rule["top"] < heading["bottom"] + 6
        assert abs(rule["x0"] - 0.7 * 72) < 0.5 and abs(rule["x1"] - (612 - 0.7 * 72)) < 0.5
        assert abs(rule["linewidth"] - 0.8) < 0.05
        assert black(rule["stroking_color"])


def test_certification_names_are_links_without_an_underline_and_plain_without_a_link():
    pdf = render_resume_pdf(written(), new_style())[0]
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        page = document.pages[0]
        found = []
        for link in page.hyperlinks:
            under = "".join(char["text"] for char in page.chars
                            if link["x0"] < (char["x0"] + char["x1"]) / 2 < link["x1"]
                            and link["top"] < (char["top"] + char["bottom"]) / 2 < link["bottom"])
            found.append(("".join(under.split()), link["uri"]))
    assert found == [("taylor@example.com", "mailto:taylor@example.com"),
                     ("ContosoCertifiedDataEngineer", LINK + "data-engineer"),
                     ("FabrikamSparkDeveloper", LINK + "spark")]  # no link for a plain name or an unsafe link


# ------------------------------------------------------------------ links only when ticked
def test_a_ticked_link_prints_as_its_word_after_the_email_and_none_without_a_tick():
    contact = Contact(email="taylor@example.com", phone="(555) 010-2030", location="Austin, TX",
                      linkedin="linkedin.com/in/taylorquinn", github="github.com/taylorquinn")
    resume = written(profile=person(contact=contact))
    lines = text_lines(render_resume_pdf(resume, new_style())[0])
    assert lines[2] == ("Austin, TX \u2022 (555) 010-2030 \u2022 taylor@example.com \u2022 LinkedIn \u2022 GitHub")
    chosen = main.chosen_links(resume.profile, [])
    lines = text_lines(render_resume_pdf(resume.model_copy(update={"profile": chosen}), new_style())[0])
    assert lines[2] == "Austin, TX \u2022 (555) 010-2030 \u2022 taylor@example.com"


@pytest.mark.skipif(shutil.which("node") is None, reason="runs the Tailor page's own script with Node.js")
def test_the_link_boxes_start_unticked_and_an_untouched_page_sends_no_link(tmp_path):
    every = entry_of(5, SAVED)
    cases = {
        "untouched": {"admin": False, "resumes": [every], "steps": [{"name": "made", "create": [True]}]},
        "ticked": {"admin": False, "resumes": [every], "steps": [
            {"name": "linkedin on", "tick": ["linkedin", True]}, {"name": "made", "create": [True]}]},
        "remembered": {"admin": False, "resumes": [every],
                       "store": {"tickedLinks": '["github github.com/taylorquinn"]'}, "steps": []},
    }
    seen = node_run(tmp_path, TAILOR_HARNESS, TAILOR_PAGE, cases)
    assert [box[2] for box in seen["untouched"]["start"]["boxes"]] == [False, False, False]
    assert seen["untouched"]["made"]["calls"][-1] == ["/api/tailor", {**LINK_JOB, "links": []}]
    assert seen["ticked"]["made"]["calls"][-1] == ["/api/tailor", {**LINK_JOB, "links": ["linkedin"]}]
    assert [box[2] for box in seen["remembered"]["start"]["boxes"]] == [False, True, False]


@pytest.mark.skipif(shutil.which("node") is None, reason="runs the Tailor page's own script with Node.js")
def test_a_run_shown_again_ticks_its_own_links_so_add_cover_letter_writes_only_the_letter(tmp_path):
    """A run opened again from its address (a reload or Back) draws the boxes as that run was made, not as this
    browser last ticked them: a run made before the boxes started unticked had every link, so Add cover letter
    writes only the letter for the resume on screen. An entry with no links kept (null) leaves the boxes as they
    were remembered."""
    every = entry_of(5, SAVED)
    before = {"run": 3, "view": "resume", "jd": LINK_JD, "profileId": 5, "spelling": "us", "company": "Fabrikam",
              "links": ["linkedin", "github", "website"], "linkBoxes": True}
    letter = {"name": "letter", "create": [True, True]}
    cases = {
        "every link": {"state": before, "steps": [letter]},
        "github only": {"state": {**before, "links": ["github"]}, "steps": [letter]},
        "then unticked": {"state": before, "steps": [{"name": "off", "tick": ["website", False]}, letter]},
    }
    cases = {name: {"admin": False, "search": "?run=3", "resumes": [every], **case} for name, case in cases.items()}
    seen = node_run(tmp_path, TAILOR_HARNESS, TAILOR_PAGE, cases)
    letter_only = [["/api/runs/3/cover-letter", {"job_link": "https://jobs.example.com/data-engineer"}]]
    assert seen["every link"]["start"]["boxes"] == [["LinkedIn", LINKEDIN, True, False],
                                                   ["GitHub", GITHUB, True, False], ["Website", WEBSITE, True, False]]
    assert seen["every link"]["letter"]["calls"] == letter_only
    assert [box[2] for box in seen["github only"]["start"]["boxes"]] == [False, True, False]
    assert seen["github only"]["letter"]["calls"] == letter_only
    assert seen["then unticked"]["letter"]["calls"] == [
        ["/api/resumes", None], ["/api/tailor", {**LINK_JOB, "links": ["linkedin", "github"]}]]


def test_the_readme_says_the_links_start_unticked_and_describes_the_new_look():
    from pathlib import Path

    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    assert "The link boxes start unticked" in readme
    assert "EB Garamond" in readme and "Certifications:" in readme and "Jobs box" in readme
    # the AI resume reader (Settings > Base-resume reader: Automatic) reads the company line; tailoring never does
    assert "Tailoring and the cover letter never see it, and the AI never changes it." in readme
    assert "The AI never sees it" not in readme


# ------------------------------------------------------------------ the company line
def test_the_company_line_is_a_field_the_ai_reader_reads():
    assert Company(name="Northwind Labs").about == ""
    schema = strict_json_schema(Profile)
    company = schema["properties"]["companies"]["items"]["properties"]
    assert "about" in company and "printed after its name" in company["about"]["description"]


@pytest.mark.parametrize("separator", [" | ", " \u2013 ", " - "])
def test_the_rules_reader_reads_the_company_line_exactly_as_written(separator):
    text = (f"Taylor Quinn\nAustin, TX | taylor@example.com | (555) 010-2030\n\nEXPERIENCE\n"
            f"Northwind Labs{separator}Patient intake software \u00b7 300 clinics    Jan 2024 \u2013 Present\n"
            "Senior Data Engineer, Austin, TX (Remote)\n"
            f"\u2022 {BULLETS[0]}\n"
            "Bluefin Commerce    Jun 2021 \u2013 Dec 2023\nData Engineer, Dallas, TX\n"
            f"\u2022 {BULLETS[1]}\n\nEDUCATION\nTailspin University, B.S. in Computer Science    May 2015\n")
    profile = parse_resume_text(text)
    first, second = profile.companies
    assert (first.name, first.about, first.job_title) == ("Northwind Labs", ABOUT, "Senior Data Engineer")
    assert (first.location, first.mode) == ("Austin, TX", "Remote")
    assert (second.name, second.about, second.job_title) == ("Bluefin Commerce", "", "Data Engineer")


@pytest.mark.parametrize(("line", "want"), [
    ("Northwind Labs | Patient intake software | Austin, TX",
     ("Northwind Labs", "Patient intake software", "Senior Data Engineer", "Austin, TX", "")),
    ("Northwind Labs | Patient intake software \u00b7 Austin, TX",
     ("Northwind Labs", "Patient intake software", "Senior Data Engineer", "Austin, TX", "")),
    ("Northwind Labs | Patient intake software | Remote",
     ("Northwind Labs", "Patient intake software", "Senior Data Engineer", "", "Remote")),
    ("Northwind Labs | Patient intake software | Austin, TX | Hybrid",
     ("Northwind Labs", "Patient intake software", "Senior Data Engineer", "Austin, TX", "Hybrid")),
    ("Contoso | Remote patient monitoring", ("Contoso", "Remote patient monitoring", "Senior Data Engineer", "", "")),
    ("Northwind Labs | Hybrid cloud storage for hospitals",
     ("Northwind Labs", "Hybrid cloud storage for hospitals", "Senior Data Engineer", "", "")),
    ("Northwind Labs | Austin, TX", ("Northwind Labs", "", "Senior Data Engineer", "Austin, TX", "")),
    ("Contoso - Remote", ("Contoso", "", "Senior Data Engineer", "", "Remote")),
])
def test_a_company_line_beside_a_place_or_a_work_mode_is_read(line, want):
    """A place or a work mode after the company line stays the job's own, and a company line that only uses the
    word Remote, Hybrid or Onsite is still a company line: the title is read from the line under it."""
    text = ("Taylor Quinn\nAustin, TX | taylor@example.com | (555) 010-2030\n\nEXPERIENCE\n"
            f"{line}    Jan 2024 \u2013 Present\nSenior Data Engineer\n\u2022 {BULLETS[0]}\n"
            f"Bluefin Commerce    Jun 2021 \u2013 Dec 2023\nData Engineer, Dallas, TX\n\u2022 {BULLETS[1]}\n\n"
            "EDUCATION\nTailspin University, B.S. in Computer Science    May 2015\n")
    first = parse_resume_text(text).companies[0]
    assert (first.name, first.about, first.job_title, first.location, first.mode) == want


def test_the_apps_own_new_pdf_reads_back_with_its_company_lines():
    profile = parse_resume_text(extract_text(render_resume_pdf(written(), new_style())[0], "taylor.pdf"))
    assert [(c.name, c.about) for c in profile.companies] == [
        ("Northwind Labs", ABOUT), ("Bluefin Commerce", "Online checkout for 4.6K stores"), ("Contoso", "")]
    assert [c.job_title for c in profile.companies] == ["Senior Data Engineer"] * 3


def test_a_new_upload_keeps_a_typed_company_line_as_it_keeps_a_typed_title():
    earlier = person(2)
    for company in earlier.companies:
        company.read_about = company.about
    earlier.companies[0].about = "Typed: intake software for clinics"  # typed in the Jobs box
    again = person(2)  # the same file again: it reads what it read before
    main.carry_jobs(again, [earlier])
    assert again.companies[0].about == "Typed: intake software for clinics"
    assert again.companies[1].about == "Online checkout for 4.6K stores"
    blank = person(2)
    for company in blank.companies:
        company.about = ""
    main.carry_jobs(blank, [earlier])  # a file without company lines keeps the earlier ones
    assert blank.companies[0].about == "Typed: intake software for clinics"


def test_the_jobs_box_shows_and_saves_the_company_line(client):
    entry = save_profile(client)
    names = [c["name"] for c in entry["profile"]["companies"]]
    body = {"titles": [""] * len(names), "bullets": [""] * len(names), "names": names,
            "abouts": ["  Patient intake   software \u00b7 300 clinics "] + [""] * (len(names) - 1)}
    saved = client.put(f"/api/resumes/{entry['id']}/jobs", json=body)
    assert saved.status_code == 200, saved.text
    assert saved.json()["resume"]["profile"]["companies"][0]["about"] == ABOUT
    too_long = client.put(f"/api/resumes/{entry['id']}/jobs", json={**body, "abouts": ["x" * 121] * len(names)})
    assert too_long.status_code == 422 and "the company line has 121 characters" in too_long.text
    without = client.put(f"/api/resumes/{entry['id']}/jobs", json={k: v for k, v in body.items() if k != "abouts"})
    assert without.json()["resume"]["profile"]["companies"][0]["about"] == ABOUT  # an older page keeps it
    page = client.get("/profile").text
    assert "MAX_JOB_ABOUT = 120" in page and "abouts: rows.map(row => row.about.value.trim())" in page


class Recording(LLMClient):
    def __init__(self, inner):
        self.inner, self.calls = inner, []

    async def generate_structured(self, **kwargs):
        result = await self.inner.generate_structured(**kwargs)
        self.calls.append(kwargs)
        return result


@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_company_line_is_never_sent_to_the_ai_nor_in_the_letter(router, db, registry, plan):
    profile = person(3)
    for company in profile.companies:
        company.job_title, company.bullets = "Senior Data Engineer", BULLETS[:2]
    recording = Recording(FakeClient(registry.get("demo-concise")))
    router.overrides["demo-concise"] = recording
    result = asyncio.run(run_tailor(router, db, profile=profile, profile_id=None, jd=SAMPLE_JD,
                                    model_id="demo-concise", save=False, cover_letter=True, plan=plan))
    assert result.status == "ok", result.error
    assert recording.calls
    for call in recording.calls:
        assert "Patient intake software" not in call["system"] + call["user"]
    letter = result.cover_letter
    assert letter and "Patient intake software" not in " ".join([letter.greeting, *letter.paragraphs])
    assert result.style.layout == 4
    assert prompts.describe_companies(profile.companies).count("Patient intake") == 0


# ------------------------------------------------------------------ pages
@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_three_jobs_and_fifteen_bullets_fit_one_page(paper):
    resume = written(counts=[6, 5, 4])
    assert resume_layout(resume, new_style(paper))[0] == 1
    pages, counts = page_fit.plan_pages(person(3), paper, TODAY)
    assert pages == 1 and sum(counts) >= 13


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_five_or_more_jobs_take_two_pages_education_and_skills_after_the_older_jobs(paper):
    pages, counts = page_fit.plan_pages(person(6), paper, TODAY)
    assert pages == 2
    resume = written(6, counts)
    style = new_style(paper, 6, 2)
    sheet = resume_sheet(resume, style)
    assert sheet.pdf.page == 2 and sheet.job_pages == [1, 1, 2, 2, 2, 2]
    found = lines_of(sheet.finish()[0])
    second = [line for page, line in found if page == 2]
    assert second[0].startswith("Contoso ") and "EDUCATION AND CERTIFICATIONS" in second
    assert second.index("EDUCATION AND CERTIFICATIONS") < second.index("SKILLS")
    assert "PROFESSIONAL EXPERIENCE" not in second


def test_part_threes_line_measures_follow_the_new_font_and_widths():
    sheet = pdf_module._resume_page(page_fit.design_style("Letter"))
    assert sheet.body_weight == pdf_module.G_REGULAR
    bullet, summary = rules.line_chars("Letter")
    assert (bullet, summary) == (118, 122)
    assert prompts.line_targets("Letter")["bullet_line"] == str(bullet)
    resume = written()
    endings = rules.text_endings(resume, "Letter")
    width = sheet.width - sheet.text_x
    assert endings[1].lines == tuple("".join(p.text for p in line)
                                     for line in pdf_module.wrap_runs([pdf_module.Run(
                                         resume.experience[0].bullets[0], weight=pdf_module.G_REGULAR)],
                                         width, sheet.size))


# ------------------------------------------------------------------ the Word file
def test_the_word_file_mirrors_the_new_design():
    data = resume_docx(written(), new_style())
    document = Document(io.BytesIO(data))
    texts = [p.text for p in document.paragraphs if p.text.strip()]
    assert texts[:3] == ["Taylor Quinn", "Senior Data Engineer | Data Platforms | Spark | AWS",
                         "Austin, TX \u2022 (555) 010-2030 \u2022 taylor@example.com"]
    name = document.paragraphs[0].runs[0]
    assert name.font.small_caps and name.font.bold and round(name.font.size.pt) == 22
    headings = [t for t in texts if t in ("SUMMARY", "PROFESSIONAL EXPERIENCE", "EDUCATION AND CERTIFICATIONS",
                                         "SKILLS")]
    assert headings == ["SUMMARY", "PROFESSIONAL EXPERIENCE", "EDUCATION AND CERTIFICATIONS", "SKILLS"]
    assert f"Northwind Labs | {ABOUT}\tJan 2024 \u2013 Present" in texts
    assert "Senior Data Engineer, Austin, TX (Remote)" in texts
    assert "Tailspin University, B.S. in Computer Science\tMay 2015" in texts
    assert ("Certifications: Contoso Certified Data Engineer, Fabrikam Spark Developer, Northwind Cloud Practitioner, "
            "Tailspin Scrum Master") in texts
    assert texts[-2:] == ["Languages:\tPython, SQL, Scala, Go",
                          "Data and Cloud:\tSpark, Kafka, dbt, Airflow, AWS, Snowflake"]
    assert document.styles["Normal"].font.name == "EB Garamond"
    for paragraph in document.paragraphs:
        if paragraph.text in headings:
            bottom = paragraph._p.find(f"{qn('w:pPr')}/{qn('w:pBdr')}/{qn('w:bottom')}")
            assert bottom is not None and bottom.get(qn("w:color")) == "000000"
    job = next(p for p in document.paragraphs if p.text.startswith("Northwind Labs |"))
    assert [stop.alignment for stop in job.paragraph_format.tab_stops] == [WD_TAB_ALIGNMENT.RIGHT]
    line = next(p for p in document.paragraphs if p.text.startswith("Certifications:"))
    links = line._p.findall(qn("w:hyperlink"))
    assert len(links) == 2
    for link in links:
        run = link.find(qn("w:r"))
        props = run.find(qn("w:rPr"))
        assert props.find(qn("w:u")).get(qn("w:val")) == "none"
        assert props.find(qn("w:color")).get(qn("w:val")) == "000000"
    colours = {r.font.color.rgb for p in document.paragraphs for r in p.runs if r.font.color and r.font.color.rgb}
    assert {str(c) for c in colours} <= {"000000"}


# ------------------------------------------------------------------ runs saved before
def _old_resume(jobs: int) -> Resume:
    resume = written(jobs, certifications=CERTS[:2])
    for company in resume.profile.companies:
        company.about = ""  # saved before the company line
    return resume


# (pages, the digest of everything the PDF draws, the digest of the Word file's text), recorded on 7c10a4e
OLD = {
    "layout 0": (FitStyle(), 3),
    "layout 1": (styles("Letter", 1)[0], 3),
    "layout 2": (styles("Letter", 2)[0], 3),
    "layout 3": (styles("Letter", 3)[0], 3),
    "layout 3, A4": (styles("A4", 3)[0], 3),
    "layout 3, two pages": (styles("Letter", 3, 2)[0], 6),
    "layout 3, compact": (styles("Letter", 3)[-1], 3),
}
OLD_DRAWN = {
    "layout 0": (1, "750d21164215fb08", "8928ab1955248183"),
    "layout 1": (1, "96bdddb782f31120", "17ae1522a5ac7b02"),
    "layout 2": (1, "da53ab476af48cd0", "bc5cac6fcd3f889f"),
    "layout 3": (1, "2315887cab1e47bb", "6ae47ba4d473d93d"),
    "layout 3, A4": (1, "2419508eae1851d4", "6ae47ba4d473d93d"),
    "layout 3, two pages": (2, "6827329b159b46d0", "4fb220f921e1c141"),
    "layout 3, compact": (1, "8be3fec3f227fd23", "56083e032f22da2d"),
}


def word_text(data: bytes) -> str:
    return hashlib.sha256("\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs).encode()).hexdigest()[:16]


@pytest.mark.parametrize("case", list(OLD))
def test_a_run_saved_before_renders_exactly_as_before(case):
    style, jobs = OLD[case]
    resume = _old_resume(jobs)
    sheet = resume_sheet(resume, style)
    assert (sheet.pdf.page, drawing(sheet), word_text(resume_docx(resume, style))) == OLD_DRAWN[case]
    assert b"EBGaramond" not in sheet.finish()[0]
