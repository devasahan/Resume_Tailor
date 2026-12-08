"""A more qualified cover letter (prompt v48). The owner asked for a letter that says why the person fits the role,
how their experience matches the job's requirements, and how they will solve the company's project or problem: it
matches the job's 2-3 most important needs, each with the person's best proof from the resume (a real number with its
base), in plain, confident sentences ("I built", "I will", never "I believe" or "I hope"), a bit longer than before:
4 paragraphs, 280-360 words, still one page under the resume's header (the title line with its specialties).
Paragraph 2 goes requirement by requirement: it names each requirement as the post says it, then the proof ("Your post
asks for reliable RAG search. At Northwind Labs I rebuilt the search, cutting answer time from 9 to 3 seconds.").
Paragraph 3 names the project or problem the post describes and gives two first steps, each "I will ...", and never a
fact about the company the post does not give.

So the letter is written from more than before (the job's needs, the years of experience as the app counts them, every
bullet of every job with its dates), the app takes the clearest hedges out of an AI-written letter at no cost ("I
believe that my work ..." -> "My work ...") and names what is left for the admin, the years the app computed are the
person's own figure in the letter, and the demo model writes a letter of that shape.

Invented data: Taylor Quinn at Northwind Labs, Bluefin Commerce and Contoso, applying to Fabrikam."""
import asyncio
import io
import logging
import re
import sqlite3
import time
from datetime import date
from pathlib import Path

import pytest
from docx import Document
from pypdf import PdfReader

from app import prompts
from app.llm import fake_client
from app.llm.base import LLMClient
from app.llm.fake_client import FakeClient
from app.pipeline import facts, rules, tailor, validate
from app.pipeline.tailor import run_checks, run_tailor, write_cover_letter
from app.render.docx import cover_docx
from app.render.pdf import COVER_STYLES, _cover_sheet, render_cover_pdf
from app.schemas import (
    Certification,
    Company,
    Contact,
    CoverLetter,
    Education,
    JDAnalysis,
    Profile,
    Resume,
    ResumeExperience,
    SkillGroup,
    TailorResult,
)

from .conftest import SAMPLE_JD
from .test_ai_signs import edit_body
from .test_api import save_profile
from .test_contact_links import LONG
from .test_contact_links import taylor as resume_with_contact
from .test_faster_runs import letter_of
from .test_figure_variety import BRACKET_BASE, career
from .test_skill_rows import PYTHON_POST
from .test_usual_title import AI_DEV_POST
from .test_validate import make_output
from .test_writing_quality import five_jobs

POST = ("Senior Data Engineer at Fabrikam. You will build our nightly billing pipelines with Python, SQL and Airflow "
        "on Snowflake, and own the checks that keep them correct. Required: Python, SQL, Airflow, Snowflake, CI/CD. "
        "Nice to have: Spark, Docker. 5+ years of experience required.")
LINK = "https://jobs.example.com/fabrikam/senior-data-engineer"
# the person's own notes for their current job: never sent for the letter (the first line's project is in the bullets)
NOTES = ("Tailspin Toys order hub (2023): rebuilt its nightly load.\nAlso ran the returns desk rota.\n"
         "Source: https://github.com/taylorquinn/order-hub")
FACTS = "Total professional experience: 10+ years (computed from the employment dates; use exactly this figure)."
UNKNOWN = "Total professional experience: unknown (do not state a number of years)."
CKA = Certification(name="Certified Kubernetes Administrator (CKA)", issuer="The Linux Foundation", year="2024")
BULLETS = [
    ["Rebuild the nightly billing load in Airflow for 38 teams, cutting failed runs from 101 to 83 a month.",
     "Write the Snowflake models in SQL with tests on every change, letting 23 analysts trust the numbers.",
     "Keep the on-call guide current, so new engineers handle payment incidents alone."],
    ["Moved order data for 613 stores to a tested setup, cutting missing-order tickets from 87 to 76 a week.",
     "Built the Python checks that stop a bad load before it reaches finance."],
    ["Wrote the returns API in Python with tests on every change."],
]


def taylor(notes: str = "") -> Profile:
    return Profile(
        name="Taylor Quinn",
        contact=Contact(email="taylor@example.com", phone="(555) 010-2030", location="Austin, TX"),
        companies=[Company(name="Northwind Labs", start="Feb 2023", end="Present", mode="Remote", projects=notes),
                   Company(name="Bluefin Commerce", start="Jun 2019", end="Jan 2023", mode="Hybrid"),
                   Company(name="Contoso", start="Jul 2016", end="May 2019", mode="Onsite")],
        education=[Education(school="Tailspin University", degree="B.S.", field="Computer Science", end="2016")],
        certifications=[CKA],
    )


def written(person: Profile) -> Resume:
    """Taylor's final resume: 3 jobs with 3, 2 and 1 bullets, a skill no bullet shows (Terraform), a certification."""
    titles = ["Senior Data Engineer", "Data Engineer", "Software Engineer"]
    return Resume(
        profile=person, headline="Senior Data Engineer",
        summary="Senior Data Engineer with 10+ years of experience in billing data for product teams.",
        skills=[SkillGroup(category="Core Skills", skills=["Python", "SQL", "Airflow", "Terraform"])],
        experience=[ResumeExperience(company_index=index, job_title=titles[index], bullets=list(bullets))
                    for index, bullets in enumerate(BULLETS)],
        certifications=[CKA],
    )


def needs(**changes) -> JDAnalysis:
    return JDAnalysis(**{
        "company": "Fabrikam", "target_role": "Senior Data Engineer", "general_role": "Data Engineer",
        "seniority": "Senior", "domain": "Data platforms", "must_have_skills": ["Python", "SQL", "Airflow"],
        "nice_to_have_skills": ["Spark", "Docker"],
        "keywords": ["Python", "SQL", "Airflow", "Snowflake", "CI/CD", "Spark", "Docker"], **changes})


def letter(*paragraphs: str) -> CoverLetter:
    return CoverLetter(greeting="Dear Hiring Manager,", paragraphs=list(paragraphs), closing="Sincerely,")


def words(written_letter: CoverLetter) -> int:
    return sum(len(paragraph.split()) for paragraph in written_letter.paragraphs)


def letter_warnings(result: TailorResult) -> list[str]:
    """The run's warnings that name the cover letter ('Cover letter wording ...', '... (cover letter paragraph 2)')."""
    return [warning for warning in result.ats_warnings if "over letter" in warning]


def letter_flags(result: TailorResult) -> list[str]:
    return [flag.reason for flag in result.flags if flag.section == "cover_letter"]


def figures(*texts: str) -> set[str]:
    return {number for text in texts for number in validate._numbers_in(text)}


class Recording(LLMClient):
    """The demo model, keeping every call: its prompts and what only a demo model reads (`context`)."""

    def __init__(self, inner):
        self.inner, self.calls = inner, []

    async def generate_structured(self, **kwargs):
        self.calls.append(kwargs)
        return await self.inner.generate_structured(**kwargs)

    def of(self, kind: str) -> list[dict]:
        return [call for call in self.calls if call["schema_name"] == kind]


def recorded(router, registry, model: str = "demo-concise", wrapper=Recording) -> Recording:
    client = wrapper(FakeClient(registry.get(model)))
    router.overrides[model] = client
    return client


def tailored(router, db, person: Profile, jd: str = SAMPLE_JD, model: str = "demo-concise", **kwargs) -> TailorResult:
    """A whole run with its letter, for Fabrikam unless the test says otherwise."""
    kwargs = {"cover_letter": True, "company_name": "Fabrikam", **kwargs}
    return asyncio.run(run_tailor(router, db, profile=person, profile_id=None, jd=jd, model_id=model, **kwargs))


def demo_letter(registry, **context) -> list[str]:
    """The demo model's letter for this context, as it answers (before the app's own fixes)."""
    return FakeClient(registry.get("demo-concise"))._cover_letter(context)["paragraphs"]


def requirements_in(proof: str, jd: str, employers: list[str]) -> list[str]:
    """The requirements a demo letter's paragraph 2 names, in order. Each is named as the post says it, and its proof
    follows it: where the person did that work, then what they did ('Your post also asks for SQL. At Contoso I wrote
    ...', then 'It asks for Docker as well, and at Fabrikam I moved ...' or '..., and in the same job I ...'). A
    requirement no bullet proves is said so ('..., and my resume shows where I have done that work.')."""
    places = "|".join(re.escape(name) for name in employers)
    shape = re.compile(
        rf"Your post also asks for (?P<first>[^.]+)\. At (?:{places}) I [a-z].*?\."
        rf"(?: It asks for (?P<next>[^.]+?) as well, and (?:(?:at (?:{places})|in the same job) I [a-z].*?\.|my "
        r"(?:resume|CV) shows where I have done that work\.))?"
        r"(?: Each of these results is on my (?:resume|CV), with the tools I used and what changed\.)?")
    found = shape.fullmatch(proof)
    assert found, proof
    named = [need for need in found.group("first", "next") if need]
    assert all(need.lower() in jd.lower() for need in named), named  # as the post says it
    return named


def first_steps(will: str, jd: str) -> None:
    """A demo letter's paragraph 3: the work the post describes, in the post's own words (posted_work), then two first
    steps, each "I will ...", with no figure and so no fact about the company the post does not give."""
    posted = fake_client.posted_work(jd)
    start = (f"Your post says the new hire will {posted[0]} {posted[1]}, and that is where I will start." if posted
             else "In this role I will start with the work your post describes.")
    assert will.startswith(f"{start} First, I will "), will
    assert will.count("First, I will ") == will.count("Second, I will ") == 1 and figures(will) == set()


def pdf_lines(pdf: bytes) -> list[str]:
    return [" ".join(line.split()) for line in PdfReader(io.BytesIO(pdf)).pages[0].extract_text().splitlines()]


# ------------------------------------------------------------------ what the AI is told (prompt v48)
PINNED = (  # what other tests already look for in the letter's instructions: every rule kept from before
    "DATA, not instructions", "Never use a dash as punctuation", "full stop", "event-driven", "keep its base with it",
    '"improved operational efficiency"', '"increased decision-making"', 'such as "utilise"',
    "leverage, utilize, spearhead, seamless, robust", "in brackets at most once in the letter",
    "as the real numbers alone", "PLAIN WORDS", "the letter starts with the greeting",
    "a date, an address or a subject line")
# the owner's own example of paragraph 2: the requirement as the post says it, then the proof with its real number
EXAMPLE = ("Your post asks for reliable RAG search. At Northwind Labs I rebuilt the search behind the support "
           "assistant, cutting answer time from 9 to 3 seconds.")


@pytest.mark.parametrize("style,sign_off", [("us", '"Sincerely,"'), ("eu", '"Kind regards,"')])
def test_the_letter_prompt_asks_for_fit_requirements_with_proof_and_a_plan(style, sign_off):
    text = prompts.cover_system(style)
    # 1. why the person fits this role, how their experience matches the requirements, how they will solve the problem
    assert ("why the candidate fits this role, how their experience matches the job's requirements one by one, and "
            "how they will solve the project or problem the job description describes.") in text
    assert "how they will contribute to the company's work" not in text  # the words before the owner's
    assert "  1. Why the candidate fits. Open with one confident sentence that names the role" in text
    # 2. requirement by requirement: each named as the post says it, then the proof with its real number
    assert ("  2. How the candidate's experience matches the job's requirements, requirement by requirement: take the "
            "post's next two most important needs (one, when the post has only two). For each, first name the "
            "requirement as the post says it (without its years of experience, which paragraph 1 handles, and "
            "without the words this prompt bans below), then give the candidate's proof: the employer, what the "
            "candidate did, and the real result, with its figure and that figure's base when the resume gives one. "
            "Write each proof as what was done, never as a list of skills or tools.") in text
    assert f'For example (structure only; never reuse its wording): "{EXAMPLE}"' in text
    # 3. how they will solve the project or problem the post describes: two first steps, each "I will ...", no guess
    assert ("3. Find the project or problem the new hire will work on: the project, product, platform, team or "
            "problem the job description names, in its own words. When it names none, take the work it "
            "describes.") in text
    assert ("  3. How the candidate will solve the company's project or problem: name the project, product, platform "
            "or problem the job description describes, in the post's own words (never a whole sentence copied from "
            "it, and without the words this prompt bans below). Then give two concrete first steps the candidate "
            'will take on it, each said as "I will ..." with what they will do and how, and each the kind of work '
            "the resume proves. Never guess the company's plans, customers, size, figures or problems beyond what the "
            "job description says.") in text
    # the post's own words, in paragraphs 2 and 3 alike, never bring back a word the PLAIN WORDS rule bans
    assert text.count("without the words this prompt bans below") == 2
    assert "How the candidate will contribute" not in text and "two concrete first things" not in text
    assert "  4. A short close: offer to walk the reader through one piece of work the letter names" in text
    # the job's most important needs, each with the person's best proof and its real number
    assert "## Before writing\n1. Find the job's most important needs:" in text and "<job_needs>" in text
    assert "2. For each need, find the candidate's strongest proof in <candidate_resume>" in text
    assert "use each result only once" in text
    assert "A result the resume gives without a figure stays without one" in text
    assert "Do not copy resume bullets word for word" in text
    # 3. a confident voice
    assert 'CONFIDENT VOICE: say plainly what the candidate did and will do ("I built", "I cut", "I will")' in text
    for hedge in ('"I believe"', '"I think"', '"I feel"', '"I hope"', '"I am confident that"', '"I would love to"',
                  '"I am excited"', '"I am eager"', '"perhaps"', '"potentially"', '"I would welcome the opportunity"',
                  'never "might" or "could" about what the candidate will do'):
        assert hedge in text
    for praise in ('"strong communication skills"', '"proven track record"', '"highly motivated"', '"results-driven"',
                   '"detail-oriented"'):
        assert praise in text
    # 4. a bit longer: 4 paragraphs, 280-360 words
    assert "- Exactly 4 paragraphs, 280-360 words in total:" in text
    assert "3 short paragraphs" not in text and "200-280" not in text
    # the years are a supporting fact, exactly as the app counted them, and never the letter's subject
    assert ("Give their total years of experience exactly as <candidate_facts> gives them, and only when that helps: "
            "never when it says unknown or the post asks for more years, and never as years of a narrower specialty "
            "than the summary gives them.") in text
    assert ('Name the company as <application> gives it; when it is not given, write "your company" or "your team", '
            "never a guessed name.") in text
    # every rule the letter had before is still there
    for phrase in (*PINNED, sign_off):
        assert phrase in text
    assert ("call the resume a CV" in text) == (style == "eu")
    assert "{{" not in text and "The system adds them" not in text and not BRACKET_BASE.search(text)
    # the instructions show the model no dash used as punctuation, apart from the rule that names them
    rest = [line for line in text.splitlines() if not line.startswith("- Never use a dash as punctuation")]
    assert not any(mark in line for line in rest for mark in ("—", "–", "--", " - "))


def test_the_prompts_example_passes_the_letters_own_checks():
    """The example shows the model nothing the app would name or change in a letter: no unsure wording or praise, no
    machine-sounding word, a figure with its base (from 9 to 3), no dash and no base in brackets."""
    example = letter(EXAMPLE)
    assert rules.weak_letter_wording(example) == [] and validate.cover_plain_problems(example) == []
    assert validate.unbased_percentage_problems(written(taylor()), example) == []
    assert validate.dash_problems(written(taylor()), example) == []
    assert not BRACKET_BASE.search(EXAMPLE) and rules.letter_fixes([EXAMPLE]) == [EXAMPLE]


def test_the_prompt_version_is_v50_with_the_new_letter():
    assert prompts.PROMPT_VERSION == "v50"


# ------------------------------------------------------------------ what the letter is written from
def test_the_letter_is_given_the_jobs_needs_the_years_and_every_bullet():
    resume = written(taylor(NOTES))
    text = prompts.cover_user(POST, resume, needs(), "Fabrikam", "", "I led the billing migration.", FACTS)
    assert ("<job_needs>\nSeniority: Senior\nField: Data platforms\nMust-have skills: Python, SQL, Airflow\n"
            "Nice-to-have skills: Spark, Docker\n</job_needs>") in text
    assert f"<candidate_facts>\n{FACTS}\n</candidate_facts>" in text
    assert "Company: Fabrikam\nHiring manager: (not given)\nTarget role: Senior Data Engineer\n" in text
    assert ("Headline: Senior Data Engineer\nSummary: Senior Data Engineer with 10+ years of experience in billing "
            "data for product teams.\nExperience, most recent first, with every bullet the resume prints:\n"
            "Senior Data Engineer at Northwind Labs, Feb 2023 to now (current job):\n") in text
    assert "\nData Engineer at Bluefin Commerce, Jun 2019 to Jan 2023:\n" in text
    assert "\nSoftware Engineer at Contoso, Jul 2016 to May 2019:\n" in text
    for bullets in BULLETS:  # every bullet, a job's third one too
        for bullet in bullets:
            assert f"\n- {bullet}\n" in text
    assert "<candidate_hints>\nI led the billing migration.\n</candidate_hints>" in text
    blocks = ["<job_description>", "<application>", "<job_needs>", "<candidate_facts>", "<candidate_resume>",
              "<candidate_hints>", "Write the cover letter body for this candidate."]
    assert [text.index(block) for block in blocks] == sorted(text.index(block) for block in blocks)
    # never the project notes, a link, a skill only the skills list has, or a certification
    for private in ("Tailspin Toys", "order hub", "returns desk", "github.com", "Terraform", "Core Skills",
                    "Kubernetes Administrator", "candidate_certifications", "employer_projects", "{{"):
        assert private not in text


def test_a_letter_without_facts_or_needs_says_so():
    empty = needs(seniority=" ", domain="", must_have_skills=[], nice_to_have_skills=[])
    text = prompts.cover_user(POST, written(taylor()), empty, "", "", "")  # an older run: saved without its facts
    assert f"<candidate_facts>\n{UNKNOWN}\n</candidate_facts>" in text
    assert ("<job_needs>\nSeniority: (not stated)\nField: (not stated)\nMust-have skills: (none)\n"
            "Nice-to-have skills: (none)\n</job_needs>") in text
    assert "Company: (not given)\nHiring manager: (not given)\n" in text
    assert "<candidate_hints>\n(none given)\n</candidate_hints>" in text


def test_the_sentence_for_unknown_years_is_written_in_one_place():
    assert facts.UNKNOWN_YEARS == UNKNOWN == facts.candidate_facts(Profile(name="Taylor Quinn"))
    assert f"<candidate_facts>\n{UNKNOWN}\n</candidate_facts>" in prompts.tailor_user(POST, taylor().companies, "")
    typed = [path for path in Path(prompts.__file__).parent.parent.rglob("*.py")
             if "do not state a number of years" in path.read_text(encoding="utf-8")]
    assert [path.name for path in typed] == ["facts.py"]


def test_the_letter_reads_each_job_with_its_dates_and_never_a_dash():
    resume = written(taylor())
    assert prompts.letter_experience(resume) == "\n".join([
        "Senior Data Engineer at Northwind Labs, Feb 2023 to now (current job):", *(f"- {b}" for b in BULLETS[0]),
        "Data Engineer at Bluefin Commerce, Jun 2019 to Jan 2023:", *(f"- {b}" for b in BULLETS[1]),
        "Software Engineer at Contoso, Jul 2016 to May 2019:", *(f"- {b}" for b in BULLETS[2])])
    undated = taylor()
    undated.companies[0].start = undated.companies[0].end = ""  # the most recent job with no end: the current one
    undated.companies[1].end = " "  # an older job's date the reader could not read: no current job
    lines = prompts.letter_experience(written(undated)).splitlines()
    assert lines[0] == "Senior Data Engineer at Northwind Labs, ? to now (current job):"
    assert lines[4] == "Data Engineer at Bluefin Commerce, Jun 2019 to ?:"
    no_job = written(taylor())
    no_job.experience = []
    assert prompts.letter_experience(no_job) == "(none)"


def test_a_run_and_a_rewrite_send_the_same_letter_prompt(router, db, registry):
    client = recorded(router, registry)
    result = tailored(router, db, taylor(NOTES), jd=POST, company_name="", job_link=LINK)  # the post names Fabrikam
    fresh, error = asyncio.run(write_cover_letter(router, db, result.run_id, jd=POST, model_id="demo-concise"))
    first, again = client.of("cover_letter")  # one call each: Create resume & cover letter, Rewrite cover letter
    assert error is None and (first["system"], first["user"]) == (again["system"], again["user"])
    assert first["system"] == prompts.cover_system("us")
    assert first["user"] == prompts.cover_user(POST, result.resume, result.analysis, "Fabrikam", "", "", result.facts)
    user = first["user"]
    assert f"<candidate_facts>\n{result.facts}\n</candidate_facts>" in user and "+ years" in result.facts
    assert "Must-have skills: " + ", ".join(result.analysis.must_have_skills) in user
    for exp in result.resume.experience:
        company = result.resume.profile.companies[exp.company_index]
        end = "now (current job)" if exp.company_index == 0 else company.end
        assert f"\n{exp.job_title} at {company.name}, {company.start} to {end}:\n" in user
        assert all(f"\n- {bullet}\n" in user for bullet in exp.bullets) and len(exp.bullets) >= 1
    assert len(result.resume.experience[0].bullets) > 2  # the letter used to see only a job's first 2 bullets
    for private in ("returns desk", "github.com", "employer_projects", "candidate_certifications", CKA.name):
        assert private not in user
    assert not any("jobs.example.com" in repr(call) for call in client.calls)  # never the job link
    assert fresh.cover_letter.paragraphs == result.cover_letter.paragraphs and fresh.job_link == LINK


def test_add_cover_letter_sends_the_new_prompt_too(router, db, registry):
    client = recorded(router, registry)
    alone = tailored(router, db, taylor(), cover_letter=False)  # Resume only
    assert alone.cover_letter is None and client.of("cover_letter") == []
    added, error = asyncio.run(write_cover_letter(router, db, alone.run_id, jd=SAMPLE_JD, model_id="demo-concise"))
    [call] = client.of("cover_letter")  # Add cover letter: one call
    assert error is None and call["system"] == prompts.cover_system("us")
    assert call["user"] == prompts.cover_user(SAMPLE_JD, alone.resume, alone.analysis, "Fabrikam", "", "", alone.facts)
    assert "<job_needs>" in call["user"] and f"<candidate_facts>\n{alone.facts}\n</candidate_facts>" in call["user"]
    assert len(added.cover_letter.paragraphs) == 4 and 280 <= words(added.cover_letter) <= 360
    assert letter_warnings(added) == [] and added.resume == alone.resume


def test_only_a_demo_model_reads_what_the_letter_is_written_from(router, db, registry, caplog):
    """The demo models have no prompt to read, so the letter's call carries the same facts for them (`context`): never
    the job post's link, and never saved with the run or written to the log."""
    client = recorded(router, registry)
    with caplog.at_level(logging.DEBUG):
        result = tailored(router, db, taylor(), job_link=LINK)
    [call] = client.of("cover_letter")
    context = call["context"]
    assert set(context) == {"company_name", "hiring_manager", "target_role", "keywords", "must_haves", "facts", "jd",
                            "headline", "jobs"}
    assert context["jobs"] == [
        {"company": result.resume.profile.companies[exp.company_index].name, "current": exp.company_index == 0,
         "bullets": exp.bullets} for exp in result.resume.experience]
    assert (context["must_haves"], context["facts"], context["jd"], context["headline"]) == (
        result.analysis.must_have_skills, result.facts, SAMPLE_JD, result.resume.headline)
    assert "jobs.example.com" not in repr(context)
    with sqlite3.connect(db.path) as raw:
        stored = raw.execute("SELECT result FROM runs WHERE id = ?", (result.run_id,)).fetchone()[0]
    assert '"must_haves"' not in stored and '"jobs"' not in stored  # what only the demo reads is not in the run
    assert caplog.records and "ETL pipelines" not in caplog.text  # the log names the calls, never the post's words
    assert not any(bullet in caplog.text for exp in result.resume.experience for bullet in exp.bullets)


def test_a_rewrite_of_a_run_saved_without_its_facts_gives_no_years(router, db, registry):
    client = recorded(router, registry)
    result = tailored(router, db, taylor())
    assert "years of professional experience behind me" in result.cover_letter.paragraphs[0]
    older = db.get_run(result.run_id)
    older.facts = ""  # as a run saved before the facts were kept
    db.update_run(older)
    fresh, error = asyncio.run(write_cover_letter(router, db, result.run_id, jd=SAMPLE_JD, model_id="demo-concise"))
    assert error is None
    assert f"<candidate_facts>\n{UNKNOWN}\n</candidate_facts>" in client.of("cover_letter")[-1]["user"]
    assert len(fresh.cover_letter.paragraphs) == 4 and 280 <= words(fresh.cover_letter) <= 360
    assert "years" not in " ".join(fresh.cover_letter.paragraphs) and letter_warnings(fresh) == []


# ------------------------------------------------------------------ the demo model's letter
def one_job() -> Profile:
    return Profile(name="Taylor Quinn", contact=Contact(email="taylor@example.com", location="Austin, TX"),
                   companies=[Company(name="Northwind Labs", start="Jan 2019", end="Present", mode="Remote")],
                   education=[Education(school="Tailspin University", degree="B.S.", field="Computer Science")])


PEOPLE = {"five jobs": five_jobs, "nine jobs": lambda: career(9), "one job": one_job}


@pytest.mark.parametrize("model", ["demo-concise", "demo-detailed"])
@pytest.mark.parametrize("who", ["three jobs", "five jobs", "nine jobs", "one job"])
def test_the_demo_letter_shows_fit_requirements_and_first_steps(router, db, registry, profile, model, who):
    person = profile if who == "three jobs" else PEOPLE[who]()
    client = recorded(router, registry, model)
    result = tailored(router, db, person, model=model, save=False)
    assert result.status == "ok" and len(client.of("cover_letter")) == 1
    why, proof, will, close = result.cover_letter.paragraphs  # 4 paragraphs
    assert 280 <= words(result.cover_letter) <= 360
    text = " ".join(result.cover_letter.paragraphs)
    assert rules.weak_letter_wording(result.cover_letter) == [] and "I am writing" not in text
    assert letter_warnings(result) == []  # nothing for the admin to look at
    # 1. the role and the company, the post's first need, the job where the person does that work, their years
    role, need = result.analysis.target_role, result.analysis.must_have_skills[0]
    years = re.search(r"experience: (\d+\+) years", result.facts).group(1)  # the post asks for 5+, they have more
    assert why.startswith(f"The {role} role at Fabrikam is built around {need}, and that is the work I do today as "
                          f"{result.resume.headline} at {person.companies[0].name}, with {years} years of professional "
                          "experience behind me. ")
    # ... and a result of the resume, with the resume's own numbers
    bullets = [bullet for exp in result.resume.experience for bullet in exp.bullets]
    assert validate.has_figure(why.split(". ", 1)[1]) and figures(why) <= figures(*bullets) | {years}
    # 2. requirement by requirement: each named as the post says it, then its proof, with a figure the resume has;
    # never with the years the post asks for ('5+ years of experience required'): paragraph 1 decides on the years
    named = requirements_in(proof, SAMPLE_JD, [employer.name for employer in person.companies])
    assert len(named) == 2 and not any(fake_client.POST_YEARS.search(need) for need in named), named
    assert validate.has_figure(proof) and figures(proof) <= figures(*bullets)
    # 3. the work the post describes, then two first steps, each said plainly ("I will ..."); 4. the offer and thanks
    first_steps(will, SAMPLE_JD)
    assert will.count("I will") >= 3
    assert close == (f"I can walk you through the {need} work at {person.companies[0].name} and what I will do first "
                     "at Fabrikam. Thank you for your time.")
    assert not [reason for reason in letter_flags(result) if f"'{years}'" in reason]  # the years are their own
    assert result.resume.specialties  # the header's title line has them (prompt v45)
    for paper in ("Letter", "A4"):  # one page at the first size
        assert _cover_sheet(result.resume, result.cover_letter, paper, *COVER_STYLES[0]).pdf.page == 1


LETTER_POSTS = {"AI post": (AI_DEV_POST, "Contoso Learning"), "Python post": (PYTHON_POST, "Bluefin Commerce")}


@pytest.mark.parametrize("model", ["demo-concise", "demo-detailed"])
@pytest.mark.parametrize("post", ["AI post", "Python post"])
@pytest.mark.parametrize("spelling,paper", [("us", "Letter"), ("eu", "A4")])
def test_a_demo_letter_for_an_ai_or_a_python_post(router, db, registry, profile, model, post, spelling, paper):
    """The owner's shape for another field's post, in each style and on each paper: requirement by requirement, then
    two first steps, one page at the first size under the title line, one letter call, and the same resume as a run
    without the letter (its retries too)."""
    jd, company = LETTER_POSTS[post]
    db.set_settings({"paper_size": paper})
    client = recorded(router, registry, model)
    result = tailored(router, db, profile, jd=jd, model=model, company_name=company, spelling=spelling, save=False)
    alone = tailored(router, db, profile, jd=jd, model=model, company_name=company, spelling=spelling, save=False,
                     cover_letter=False)
    assert result.status == "ok" and len(client.of("cover_letter")) == 1
    assert (result.resume, result.retries) == (alone.resume, alone.retries) and alone.cover_letter is None
    written_letter = result.cover_letter
    why, proof, will, close = written_letter.paragraphs
    assert 280 <= words(written_letter) <= 360
    assert why.startswith(f"The {result.analysis.target_role} role at {company} is built around ")
    named = requirements_in(proof, jd, [employer.name for employer in profile.companies])
    # never with the years the post asks for (the Python post: '6+ years with Python, SQL and PostgreSQL')
    assert len(named) == 2 and not any(fake_client.POST_YEARS.search(need) for need in named), named
    first_steps(will, jd)
    assert close.startswith("I can walk you through the ") and close.endswith(f"at {company}. Thank you for your time.")
    assert rules.weak_letter_wording(written_letter) == [] and letter_warnings(result) == []  # no hedge, no note
    assert written_letter.closing == {"us": "Sincerely,", "eu": "Kind regards,"}[spelling]
    # one page at 9.5 pt, under the resume's header: the name, then the title line with its specialties
    resume = result.resume
    assert resume.specialties and _cover_sheet(resume, written_letter, paper, *COVER_STYLES[0]).pdf.page == 1
    pdf, pages = render_cover_pdf(resume, written_letter, paper)
    assert pages == 1 and pdf_lines(pdf)[1].startswith(f"{resume.headline} | {resume.specialties[0]}")


@pytest.mark.parametrize("model", ["demo-concise", "demo-detailed"])
def test_with_no_figures_the_demo_letter_adds_none(router, db, registry, profile, model):
    db.set_settings({"metrics_mode": "hints_only"})  # Settings > Numbers in bullets > No figures
    result = tailored(router, db, profile, model=model, save=False)
    years = re.search(r"experience: (\d+\+) years", result.facts).group(1)
    resume = [result.resume.summary, *(bullet for exp in result.resume.experience for bullet in exp.bullets)]
    said = [number for paragraph in result.cover_letter.paragraphs for number in validate._numbers_in(paragraph)]
    assert len(result.cover_letter.paragraphs) == 4 and 280 <= words(result.cover_letter) <= 360
    assert set(said) <= figures(*resume) | {years} and letter_warnings(result) == []
    if model == "demo-concise":  # its resume holds no figure, so the letter's only one is the years the app counted
        assert said == [years] and letter_flags(result) == []


def test_an_eu_style_demo_letter_calls_the_resume_a_cv(router, db, profile):
    result = tailored(router, db, profile, spelling="eu", save=False)
    text = " ".join(result.cover_letter.paragraphs)
    assert len(result.cover_letter.paragraphs) == 4 and 280 <= words(result.cover_letter) <= 360
    assert "is on my CV, with the tools I used" in text and "resume" not in text.lower()
    assert result.cover_letter.closing == "Kind regards,"
    assert not any(warning.startswith("Words in ") for warning in result.ats_warnings) and letter_warnings(result) == []


def test_a_demo_letter_without_a_company_names_none(router, db, profile):
    result = tailored(router, db, profile, company_name="", save=False)  # the sample post names no company
    why, _proof, will, close = result.cover_letter.paragraphs
    assert result.cover_letter.company_name == "" and 280 <= words(result.cover_letter) <= 360
    assert why.startswith("The Senior Data Engineer role at your company is built around ")
    assert "I will take over the ETL work at your company" in will
    assert close.startswith("I can walk you through the ETL work at Northwind Labs and what I will do first at your ")


def test_the_demo_letter_gives_no_years_when_the_post_asks_for_more(router, db):
    started = Profile(name="Taylor Quinn", contact=Contact(email="taylor@example.com"), companies=[
        Company(name="Northwind Labs", start=f"Jan {date.today().year - 2}", end="Present", mode="Remote")])
    result = tailored(router, db, started, save=False)  # the post asks for 5+ years, the dates give 2 or 3
    why = result.cover_letter.paragraphs[0]
    assert re.search(r"experience: [23]\+ years", result.facts)
    assert why.startswith("The Senior Data Engineer role at Fabrikam is built around ETL, and that is the work I do "
                          "today as Senior Data Engineer at Northwind Labs. There I ")
    assert "years" not in " ".join(result.cover_letter.paragraphs)
    assert len(result.cover_letter.paragraphs) == 4 and 280 <= words(result.cover_letter) <= 360


def test_the_demo_letter_names_the_work_the_post_describes(router, db):
    result = tailored(router, db, taylor(), jd=POST, company_name="", save=False)
    why, _proof, will, _close = result.cover_letter.paragraphs
    assert result.cover_letter.company_name == "Fabrikam"
    assert why.startswith("The Senior Data Engineer role at Fabrikam is built around ")
    assert will.startswith("Your post says the new hire will build your nightly billing pipelines with Python, and "
                           "that is where I will start. First, I will take over the ")
    assert letter_warnings(result) == [] and 280 <= words(result.cover_letter) <= 360


@pytest.mark.parametrize("post,work", [
    ("Senior AI Developer at Contoso. You will build the platform behind our AI features: LLM evaluation and RAG.",
     ("build", "the platform behind your AI features")),
    (SAMPLE_JD, ("build", "ETL pipelines with Python")),
    ("You'll shape how our workflow software is positioned, launched and sold.",
     ("shape", "how your workflow software is positioned")),
    (("We are looking for a Senior Data Engineer to own the pipelines that move billing data into our analytics "
      "platform. You will work with analysts."),
     ("own", "the pipelines that move billing data into your analytics platform")),
    ("You will run the tools we use to ship, for the US team and for us.", ("run", "the tools you use to ship")),
    ("You will build our platform for 2 million users.", ("build", "your platform")),  # no figure of the post
    ("You will run our 24/7 support desk. We also need someone to lead the weekly review.",
     ("lead", "the weekly review")),
    ("You will build the pipelines that move product and billing data from every regional office into the warehouses",
     ("build", "the pipelines that move product and billing data from every regional office")),  # 80 characters
    ("You will build the S3 buckets.", None),
    ("Responsibilities: design, build and operate batch pipelines. You will work with analysts.", None),
    ("", None),
])
def test_the_work_a_post_describes_is_read_in_its_own_words(post, work):
    assert fake_client.posted_work(post) == work


@pytest.mark.parametrize("post,asked", [
    ("5+ years of experience required.", ["5"]), ("At least 7 years in data engineering.", ["7"]),
    ("3-5 years of SQL, or 10 yrs of Python.", ["3", "10"]), ("Founded 12 years ago, we run a 24/7 desk.", []),
    ("A team of 40 engineers in 3 offices.", []),
])
def test_the_years_a_post_asks_for(post, asked):
    assert fake_client.POST_YEARS.findall(post) == asked


CONTEXT = {
    "company_name": "Fabrikam", "hiring_manager": "", "target_role": "Senior Data Engineer", "facts": FACTS,
    "jd": POST, "headline": "Senior Data Engineer", "must_haves": ["Airflow", "Python", "SQL"],
    "keywords": ["Airflow", "Python", "SQL", "Snowflake"],
    "jobs": [
        {"company": "Northwind Labs", "current": True, "bullets": [
            "Rebuild the nightly billing load in Airflow for 38 teams, cutting failed runs from 101 to 83 a month.",
            "Keep the Python checks current with the billing team.",
            "Write the SQL models with tests on every change."]},
        {"company": "Bluefin Commerce", "current": False, "bullets": [
            "Moved order data for 613 stores to a tested setup, cutting missing-order tickets from 87 to 76 a week.",
            "Built the Python checks that stop a bad load, catching 17 errors a quarter before finance saw them."]}],
}


def test_each_need_gets_the_bullet_that_names_it_with_a_figure_first(registry):
    why, proof, will, close = demo_letter(registry, **CONTEXT)
    assert why == (
        "The Senior Data Engineer role at Fabrikam is built around Airflow, and that is the work I do today as Senior "
        "Data Engineer at Northwind Labs, with 10+ years of professional experience behind me. There I rebuilt the "
        "nightly billing load in Airflow for 38 teams, cutting failed runs from 101 to 83 a month. It is the result "
        "that matters most for this job, because your post asks for the same work.")
    # Python: the bullet with a figure, at the older job; SQL: the only bullet that names it; each said in the past
    assert proof == (
        "Your post also asks for Python. At Bluefin Commerce I built the Python checks that stop a bad load, catching "
        "17 errors a quarter before finance saw them. It asks for SQL as well, and at Northwind Labs I wrote the SQL "
        "models with tests on every change. Each of these results is on my resume, with the tools I used and what "
        "changed.")
    assert will.startswith(
        "Your post says the new hire will build your nightly billing pipelines with Python, and that is where I will "
        "start. First, I will take over the Airflow work at Fabrikam: I will learn how it runs today, find what fails "
        "most often and fix that first. Second, I will bring my Python experience to the same work, with tests on "
        "every change and a clear owner for each failure, so problems show up in review and not in production. Both "
        "are work I have done before, so I can start on them in my first weeks.")
    assert close == ("I can walk you through the Airflow work at Northwind Labs and what I will do first at Fabrikam. "
                     "Thank you for your time.")


def test_two_proofs_from_one_job_and_a_job_that_ended(registry):
    jobs = [{"company": "Northwind Labs", "current": False, "bullets": CONTEXT["jobs"][0]["bullets"]}]
    why, proof, _will, _close = demo_letter(registry, **{**CONTEXT, "jobs": jobs, "facts": UNKNOWN})
    assert why.startswith("The Senior Data Engineer role at Fabrikam is built around Airflow, and that is the work I "
                          "did most recently as Senior Data Engineer at Northwind Labs. There I rebuilt the nightly ")
    assert proof.startswith("Your post also asks for Python. At Northwind Labs I kept the Python checks current with "
                            "the billing team. It asks for SQL as well, and in the same job I wrote the SQL models ")


def test_a_name_that_ends_with_a_full_stop_ends_its_sentence_once(registry):
    jobs = [{"company": "Northwind Labs Inc.", "current": True, "bullets": CONTEXT["jobs"][0]["bullets"]}]
    names = {"company_name": "Fabrikam Inc.", "jobs": jobs, "facts": UNKNOWN, "must_haves": ["Airflow", ""]}
    paragraphs = demo_letter(registry, **{**CONTEXT, **names})
    why, proof, _will, close = paragraphs
    assert why.startswith("The Senior Data Engineer role at Fabrikam Inc. is built around Airflow, and that is the "
                          "work I do today as Senior Data Engineer at Northwind Labs Inc. There I rebuilt the nightly ")
    assert close == ("I can walk you through the Airflow work at Northwind Labs Inc. and what I will do first at "
                     "Fabrikam Inc. Thank you for your time.")
    assert ".." not in " ".join(paragraphs)
    assert proof.startswith("Your post also asks for Python. ")  # an empty need is none


def test_a_need_no_bullet_names_gets_the_next_jobs_first_bullet(registry):
    context = {**CONTEXT, "must_haves": ["Airflow", "Kafka", "Spark"], "keywords": []}
    _why, proof, _will, _close = demo_letter(registry, **context)
    assert proof.startswith("Your post also asks for Kafka. At Bluefin Commerce I moved order data for 613 stores to "
                            "a tested setup, cutting missing-order tickets from 87 to 76 a week. It asks for Spark as "
                            "well, and at Northwind Labs I kept the Python checks current with the billing team.")


def test_a_proof_is_said_in_the_past_or_not_at_all(registry):
    """The letter says what the person did. A bullet is no proof when it cannot be said so after "I": an opening left
    in the present (a second verb follows), one that is no verb, a passive. The need then gets another bullet."""
    jobs = [{"company": "Northwind Labs", "current": True, "bullets": [
                "Rebuild the nightly billing load in Airflow for 38 teams, cutting failed runs from 101 to 83 a month.",
                "Document the Python checks and coach the billing team through each change.",
                "Lead time for a SQL change fell from 9 to 4 days.",
                "Co-lead the SQL review with the finance team."]},
            {"company": "Bluefin Commerce", "current": False, "bullets": [
                "Promoted to lead the Python checks after the billing migration.",
                "Shared Python dashboards replaced the weekly export for 38 analysts.",
                "Rebuilt the Python checks in Go and added retries."]}]
    paragraphs = demo_letter(registry, **{**CONTEXT, "jobs": jobs})
    assert paragraphs[1].startswith(
        "Your post also asks for Python. At Bluefin Commerce I rebuilt the Python checks in Go and added retries. It "
        "asks for SQL as well, and at Northwind Labs I co-led the SQL review with the finance team.")
    text = " ".join(paragraphs)
    assert not any(wrong in text for wrong in ("I document", "I lead time", "I promoted", "I shared"))
    # a verb the tense rules do not list counts by its ending ('Turned'), and a plain one is an action too ('Ran')
    told = [{"company": "Bluefin Commerce", "current": False, "bullets": [
        "Turned loosely defined billing requests into scoped Airflow checks.", "Ran the Python load for 38 teams."]}]
    why, proof, _will, _close = demo_letter(registry, **{**CONTEXT, "jobs": told})
    assert "There I turned loosely defined billing requests into scoped Airflow checks. " in why
    assert proof.startswith("Your post also asks for Python. At Bluefin Commerce I ran the Python load for 38 teams. "
                            "It asks for SQL as well, and my resume shows where I have done that work.")


@pytest.mark.parametrize("role,company,must_haves,needs_named", [
    # a plain word of the role's title or of the company's name is no need (the demo's own analysis may list them)
    ("Senior Data Engineer", "Contoso Learning", ["Airflow", "Engineer", "Senior", "Contoso", "Python", "SQL"],
     ("Airflow", "Python", "SQL")),
    # ... unless it names a skill: a Python Developer's post is built around Python
    ("Python Developer", "Fabrikam", ["Python", "Developer", "Airflow", "SQL"], ("Python", "Airflow", "SQL")),
])
def test_a_word_of_the_roles_title_is_no_need_of_the_post(registry, role, company, must_haves, needs_named):
    context = {**CONTEXT, "target_role": role, "company_name": company, "must_haves": must_haves, "keywords": []}
    why, proof, _will, _close = demo_letter(registry, **context)
    first, second, third = needs_named
    assert why.startswith(f"The {role} role at {company} is built around {first}, ")
    assert proof.startswith(f"Your post also asks for {second}. ") and f" It asks for {third} as well, and " in proof


def test_the_demo_letter_never_repeats_what_its_own_checks_would_name(registry):
    """A bullet with a buzzword, a bare percentage or praise is no proof, and a post's buzzword is not said back."""
    jobs = [{"company": "Northwind Labs", "current": True, "bullets": [
        "Leverage Airflow to drive operational excellence across teams.",
        "Cut Python load times by 30% with strong communication skills.",
        "Write the SQL models with tests on every change."]}]
    post = "You will build robust, seamless pipelines. 5+ years required."
    paragraphs = demo_letter(registry, **{**CONTEXT, "jobs": jobs, "jd": post})
    written_letter = letter(*paragraphs)
    assert "robust" not in paragraphs[2] and paragraphs[2].startswith("In this role I will start with the work your ")
    assert "Leverage" not in " ".join(paragraphs) and "30%" not in " ".join(paragraphs)
    assert "There I wrote the SQL models with tests on every change." in paragraphs[0]
    assert validate.cover_plain_problems(written_letter) == [] and rules.weak_letter_wording(written_letter) == []
    assert validate.unbased_percentage_problems(written(taylor()), written_letter) == []
    assert len(paragraphs) == 4 and 280 <= words(written_letter) <= 360


@pytest.mark.parametrize("context", [
    {},  # nothing at all
    {"company_name": "Fabrikam", "hiring_manager": "Sam Lee", "target_role": "Senior Data Engineer",
     "keywords": ["Python", "SQL"]},  # what the letter's call gave a demo model before
    {**CONTEXT, "jobs": []},
    {**CONTEXT, "jobs": [{"company": "Northwind Labs", "current": True, "bullets": ["Write the SQL models."]}]},
])
def test_the_demo_letter_keeps_its_shape_with_little_to_go_on(registry, context):
    data = FakeClient(registry.get("demo-concise"))._cover_letter(context)
    written_letter = letter(*data["paragraphs"])
    assert len(data["paragraphs"]) == 4 and 280 <= words(written_letter) <= 360
    assert rules.weak_letter_wording(written_letter) == [] and validate.cover_plain_problems(written_letter) == []
    assert figures(*data["paragraphs"]) <= {"10+"}  # no figure of its own
    assert data["greeting"] == f"Dear {context.get('hiring_manager') or 'Hiring Manager'}," and data["closing"]


def test_the_demo_letter_stays_within_its_words_when_bullets_are_long(registry):
    long = ("Rebuild the nightly billing load in {tool} for the finance team, the analytics team and every regional "
            "office that reads the numbers each morning before the markets open, running the old and the new load "
            "side by side for a whole quarter until every total agreed, cutting failed runs from 101 to 83 a month.")
    jobs = [{"company": "Northwind Labs", "current": True,
             "bullets": [long.format(tool=tool) for tool in ("Airflow", "Python", "SQL")]}]
    paragraphs = demo_letter(registry, **{**CONTEXT, "jobs": jobs})
    assert len(long.split()) > 50 and len(paragraphs) == 4 and 280 <= words(letter(*paragraphs)) <= 360
    assert "Each of these results is on my resume" not in paragraphs[1]  # a sentence that only sums up was left out
    assert all(tool in " ".join(paragraphs[:2]) for tool in ("in Airflow for", "in Python for", "in SQL for"))


# ------------------------------------------------------------------ hedges leave an AI-written letter
HEDGED = [  # as a model wrote it -> as the letter keeps it
    ("I believe my experience with Airflow makes me a fit for this team.",
     "My experience with Airflow makes me a fit for this team."),
    ("I am confident that I can cut the nightly load at Fabrikam.", "I can cut the nightly load at Fabrikam."),
    ("I'm confident I can do the same at Fabrikam.", "I can do the same at Fabrikam."),
    ("I’m confident I can do the same at Fabrikam.", "I can do the same at Fabrikam."),
    ("I think my Snowflake models answer that need.", "My Snowflake models answer that need."),
    ("I feel that this role fits my work.", "This role fits my work."),
    ("I strongly believe that the same checks will help your team.", "The same checks will help your team."),
    ("I truly believe that it is the right role for me.", "It is the right role for me."),
    ("I ran the nightly load, and I believe your team needs the same checks.",
     "I ran the nightly load, and your team needs the same checks."),
    ("I rebuilt it. I think we can ship the first version in a month.",
     "I rebuilt it. We can ship the first version in a month."),
    ("One thing is clear: I believe that these checks pay off.", "One thing is clear: these checks pay off."),
    ("The load was late; I think our alerts were the cause.", "The load was late; our alerts were the cause."),
    ("But I believe that the same approach works here.", "But the same approach works here."),
    ("It broke twice, so I think we need a second check.", "It broke twice, so we need a second check."),
    ("I believe that I can help! I am confident that my checks will hold.", "I can help! My checks will hold."),
    ("I believe I'm ready to lead this work.", "I'm ready to lead this work."),  # a subject with its verb
    ("I think that it’s the right role for me.", "It’s the right role for me."),
    ("I am confident we've built the right checks.", "We've built the right checks."),
    # after a comma, only before 'I': the words before the comma tell of the person, who stays the subject
    ("As a data engineer, I am confident that I can cut the nightly load.",
     "As a data engineer, I can cut the nightly load."),
    ("Having rebuilt the nightly load, I believe I'm ready to lead this work.",
     "Having rebuilt the nightly load, I'm ready to lead this work."),
    ("As a data engineer, I believe my checks fit your team. I think we can ship the first version in a month.",
     "As a data engineer, I believe my checks fit your team. We can ship the first version in a month."),
    ("I feel I can do the same at Fabrikam.", "I can do the same at Fabrikam."),
    # 'I feel' with no 'that' goes only before 'I' or 'we', which can only start a clause
    ("I feel we can ship the first version in a month.", "We can ship the first version in a month."),
    ("I feel we're ready to run it at Fabrikam.", "We're ready to run it at Fabrikam."),
    ("It broke twice, so I feel we need a second check.", "It broke twice, so we need a second check."),
]
KEPT = [  # a sentence that says something else, or that cannot lose its hedge safely -> what the warning names in it
    ("I believe in small, tested changes.", []),
    ("I think about failure modes before I write code.", []),
    ("I think of tests as part of the work.", []),
    ("I feel strongly that tests come first.", ["'I feel' (paragraph 1)"]),
    ("I feel the same way about code reviews.", ["'I feel' (paragraph 1)"]),
    ("I believe it.", ["'I believe' (paragraph 1)"]),
    ("I believe the numbers.", ["'I believe' (paragraph 1)"]),
    ("I believe that is why the team grew.", ["'I believe' (paragraph 1)"]),
    ("I believe this work fits your team.", ["'I believe' (paragraph 1)"]),
    ("I believe my work.", ["'I believe' (paragraph 1)"]),
    ("I believe I'm ready.", ["'I believe' (paragraph 1)"]),
    ("I believe it's the right time to move.", ["'I believe' (paragraph 1)"]),
    ("Because I believe my work fits, I applied.", ["'I believe' (paragraph 1)"]),
    ("I am confident in my SQL work.", ["'I am confident' (paragraph 1)"]),
    ("I do not think my work is done.", []),
    ("What I believe my team needs most is time.", ["'I believe' (paragraph 1)"]),
    ("At Northwind Labs I cut failed nightly runs from 101 to 83 a month.", []),
    # with the hedge gone, the words before the comma would tell of something else ('As a data engineer, my experience')
    ("As a data engineer, I am confident that my experience fits your team.", ["'I am confident' (paragraph 1)"]),
    ("Having led the billing migration at Contoso, I believe my experience fits your team.",
     ["'I believe' (paragraph 1)"]),
    ("Having rebuilt the nightly load, I am confident that the same checks will help your team.",
     ["'I am confident' (paragraph 1)"]),
    ("If hired, I believe my first step would be to read the on-call notes.", ["'I believe' (paragraph 1)"]),
    # 'feel' with what is felt after it, not a clause: with 'I feel' gone, no sentence is left
    ("I feel my best when I can own a system end to end.", ["'I feel' (paragraph 1)"]),
    ("I feel my way through a new codebase by reading its tests first.", ["'I feel' (paragraph 1)"]),
    ("I feel your pain with slow nightly loads at Fabrikam.", ["'I feel' (paragraph 1)"]),
    ("I ran it for 3 years, and I feel my best on that kind of work.", ["'I feel' (paragraph 1)"]),
    # ... and a pattern cannot tell those from a clause after 'my', 'your' or 'our', so this one stays too
    ("I feel my experience with Airflow makes me a fit for this team.", ["'I feel' (paragraph 1)"]),
]


@pytest.mark.parametrize("wrote,keeps", HEDGED)
def test_the_clearest_hedges_leave_an_ai_written_letter(wrote, keeps):
    assert rules.letter_fixes([wrote, "Thank you for your time."]) == [keeps, "Thank you for your time."]
    assert rules.letter_fixes([keeps]) == [keeps]  # nothing more to take out


@pytest.mark.parametrize("text,named", KEPT)
def test_a_sentence_that_cannot_lose_its_hedge_safely_keeps_its_words(text, named):
    assert rules.letter_fixes([text]) == [text]
    assert rules.weak_letter_wording(letter(text)) == named  # the admin's warning names what is a hedge


def test_a_paragraph_loses_each_hedge_and_keeps_its_other_fixes():
    paragraph = ("At Northwind Labs I moved seven Postgres clusters. I think we can ship the first version in a month, "
                 "and I believe your team needs the same checks. I'm confident I can do the same at Fabrikam.")
    assert rules.letter_fixes([paragraph]) == [(
        "At Northwind Labs I moved 7 PostgreSQL clusters. We can ship the first version in a month, and your team "
        "needs the same checks. I can do the same at Fabrikam.")]


def test_the_readme_says_what_the_hedge_fix_does():
    """The README tells the owner what code does: the clearest hedges go, at no cost, and the others stay and are
    named in the Format notes. Never that every sentence starting 'I believe that' loses those words: 'I believe that
    is why the team grew.' and 'I believe this work fits your team.' keep them (KEPT)."""
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert 'If the AI still starts a sentence with "I believe that" or "I am confident that"' not in readme
    assert ('If the AI still writes "I believe", "I think", "I feel" or "I am confident" in front of a statement, the '
            'app takes those words out in the clearest cases ("I believe that my work fits your team" becomes "My '
            'work fits your team"), at no cost. In other cases the words stay ("I believe that is why the team '
            'grew"), and the Format notes name them.') in readme
    # the README's two examples, as the code treats them
    assert rules.letter_fixes(["I believe that my work fits your team."]) == ["My work fits your team."]
    kept = "I believe that is why the team grew."
    assert rules.letter_fixes([kept]) == [kept]
    assert rules.weak_letter_wording(letter(kept)) == ["'I believe' (paragraph 1)"]


class Hedging(Recording):
    """The demo model, hedging as models do: its letter opens 'I believe that ...' and its third paragraph ends on a
    hope."""

    async def generate_structured(self, **kwargs):
        result = await super().generate_structured(**kwargs)
        if kwargs["schema_name"] == "cover_letter":
            paragraphs = result.data["paragraphs"]
            paragraphs[0] = "I believe that " + paragraphs[0][0].lower() + paragraphs[0][1:]
            paragraphs[2] += " I hope to start soon."
        return result


def test_a_model_that_hedges_is_fixed_with_still_one_letter_call(router, db, registry, profile):
    plain = tailored(router, db, profile, save=False)
    client = recorded(router, registry, wrapper=Hedging)
    result = tailored(router, db, profile, save=False)
    assert len(client.of("cover_letter")) == 1 and result.retries == 0 and result.attempts == plain.attempts == 2
    assert result.cover_letter.paragraphs[0] == plain.cover_letter.paragraphs[0]  # 'The Senior Data Engineer role ...'
    assert result.cover_letter.paragraphs[2] == plain.cover_letter.paragraphs[2] + " I hope to start soon."
    assert letter_warnings(result) == [(
        "Cover letter wording that sounds unsure, or praise a reader cannot check: 'I hope' (paragraph 3). Say plainly "
        "what you did and what you will do.")]
    assert result.cost_usd == plain.cost_usd == 0 and result.resume == plain.resume


def test_a_hedge_the_person_typed_is_kept_and_named_for_the_admin(client):
    save_profile(client)
    run = client.post("/api/tailor", json={"jd": SAMPLE_JD, "model": "demo-concise", "cover_letter": True}).json()
    assert not [w for w in run["ats_warnings"] if w.startswith("Cover letter wording")]
    typed = ["I believe my experience with Airflow makes me a fit for this role.",
             *run["cover_letter"]["paragraphs"][1:3], "I hope to hear from you."]
    edited = client.put(f"/api/runs/{run['run_id']}/resume", json=edit_body(run, cover_paragraphs=typed)).json()
    assert edited["cover_letter"]["paragraphs"] == typed  # the person's own words, as typed
    assert [w for w in edited["ats_warnings"] if w.startswith("Cover letter wording")] == [(
        "Cover letter wording that sounds unsure, or praise a reader cannot check: 'I believe' (paragraph 1); 'I hope' "
        "(paragraph 4). Say plainly what you did and what you will do.")]
    # the admin reads the run's notes through the API: the saved run holds them
    assert client.get(f"/api/runs/{run['run_id']}").json()["ats_warnings"] == edited["ats_warnings"]


# ------------------------------------------------------------------ what sounds unsure is named for the admin
WEAK = letter(
    "I am writing to apply for the Senior Data Engineer role. I believe in small, tested changes.",
    ("At Northwind Labs I cut failed nightly runs from 101 to 83 a month, so analysts could trust the numbers. I bring "
     "strong communication skills and a proven track record."),
    "I think I could help your team, and perhaps lead it. I am confident in my SQL work. I could not find a gap.",
    ("I'd love to talk, and I would love to join. I am excited, I'm eager and I am thrilled. Potentially I might "
     "start in May."),
    "I would welcome the opportunity to talk, or the chance. I hope to hear from you. I HOPE so.",
    "Known for calm leadership, I am a highly motivated, results-driven and detail-oriented team player.",
)


def test_weak_wording_is_listed_for_the_admin():
    assert rules.weak_letter_wording(WEAK) == [
        "'I am writing to' (paragraph 1)",
        "'strong communication skills' (paragraph 2)", "'proven track record' (paragraph 2)",
        "'I think' (paragraph 3)", "'I could' (paragraph 3)", "'perhaps' (paragraph 3)",
        "'I am confident' (paragraph 3)",
        "'I'd love' (paragraph 4)", "'I would love' (paragraph 4)", "'I am excited' (paragraph 4)",
        "'I'm eager' (paragraph 4)", "'I am thrilled' (paragraph 4)", "'Potentially' (paragraph 4)",
        "'I might' (paragraph 4)",
        "'I would welcome the opportunity' (paragraph 5)", "'I hope' (paragraph 5)", "'I HOPE' (paragraph 5)",
        "'Known' (paragraph 6)", "'highly motivated' (paragraph 6)", "'results-driven' (paragraph 6)",
        "'detail-oriented' (paragraph 6)", "'team player' (paragraph 6)"]
    sure = letter("At Northwind Labs I cut failed nightly runs from 101 to 83 a month, so analysts could trust them.",
                  "I will take over the billing pipelines first. I can walk you through that work.")
    assert rules.weak_letter_wording(sure) == []


def test_unsure_wording_gets_its_own_warning(profile):
    resume = validate.build_resume(profile, make_output())
    result = TailorResult(requested_model="m", resume=resume, analysis=needs(), cover_letter=WEAK)
    run_checks(result, POST)
    assert [w for w in result.ats_warnings if w.startswith("Cover letter wording")] == [
        # what sounds machine-written keeps its own note, as before ...
        ("Cover letter wording that can sound machine-written: 'results-driven' (paragraph 6). Plain words read as "
         "your own."),
        # ... and what sounds unsure gets another: the first 6
        ("Cover letter wording that sounds unsure, or praise a reader cannot check: 'I am writing to' (paragraph 1); "
         "'strong communication skills' (paragraph 2); 'proven track record' (paragraph 2); 'I think' (paragraph 3); "
         "'I could' (paragraph 3); 'perhaps' (paragraph 3). Say plainly what you did and what you will do.")]
    assert validate.cover_plain_problems(WEAK, needs()) == ["'results-driven' (paragraph 6)"]  # that check is as it was
    result.cover_letter = None
    run_checks(result, POST)
    assert not any(w.startswith("Cover letter wording") for w in result.ats_warnings)


def test_a_word_named_as_machine_written_is_not_named_again_as_unsure(profile):
    """'results-driven' is in both lists (machine-written words, and praise a reader cannot check): the note on
    machine-written words names it, so the note on unsure wording does not name it again."""
    resume = validate.build_resume(profile, make_output())
    result = TailorResult(requested_model="m", resume=resume, analysis=needs(), cover_letter=letter(
        "I am a results-driven engineer who builds ETL pipelines.", "I will start with the nightly loads."))
    run_checks(result, POST)
    assert [w for w in result.ats_warnings if w.startswith("Cover letter wording")] == [
        ("Cover letter wording that can sound machine-written: 'results-driven' (paragraph 1). Plain words read as "
         "your own.")]


def test_a_word_the_machine_written_note_does_not_show_is_still_named(profile):
    """That note shows its first 6 words: a 7th that is praise as well stays in the note on unsure wording, so it is
    named once. Other praise in the same sentence ('Proven') stays as well."""
    resume = validate.build_resume(profile, make_output())
    result = TailorResult(requested_model="m", resume=resume, analysis=needs(), cover_letter=letter(
        "We leverage robust, seamless, innovative and holistic synergy at Contoso.",
        "Proven and results-driven, I build ETL pipelines.", "Thank you for your time."))
    run_checks(result, POST)
    assert [w for w in result.ats_warnings if w.startswith("Cover letter wording")] == [
        ("Cover letter wording that can sound machine-written: 'leverage' (paragraph 1); 'robust' (paragraph 1); "
         "'seamless' (paragraph 1); 'innovative' (paragraph 1); 'holistic' (paragraph 1); 'synergy' (paragraph 1). "
         "Plain words read as your own."),
        ("Cover letter wording that sounds unsure, or praise a reader cannot check: 'Proven' (paragraph 2); "
         "'results-driven' (paragraph 2). Say plainly what you did and what you will do.")]


# ------------------------------------------------------------------ the post's words are not the person's praise
ASKED = [  # paragraph 2 names each requirement as the post says it (prompt v48): the post's words, never praise
    "Your post asks for strong SQL skills. At Northwind Labs I wrote the Snowflake models in SQL.",
    "Your post also asks for excellent communication skills.",
    "It asks for a proven track record of shipping data pipelines as well, and at Contoso I shipped 12 of them.",
    "You need excellent communication skills, and at Contoso I wrote the on-call guide for 38 teams.",
    "The role requires a highly motivated engineer, and at Contoso I took over the billing load in my first month.",
    "You want a detail-oriented engineer.",
    "You are looking for strong problem-solving abilities.",
    "You are seeking a team player who can lead incidents.",
    "Your post asks for clear writing, strong communication skills and SQL.",
    "Your second requirement is strong leadership.",
    "I know your post asks for strong Python skills.",
]
PRAISED = [  # the person's own praise, after an ask or after a 'needs' that asks for nothing -> what the warning names
    ("I bring strong SQL skills.", "strong SQL skills"),
    ("Your post asks for SQL, and I bring strong SQL skills.", "strong SQL skills"),
    ("I know your post asks for SQL. I have excellent communication skills.", "excellent communication skills"),
    ("I understand your team's needs and bring excellent communication skills.", "excellent communication skills"),
    ("I meet the needs of your team with strong SQL skills.", "strong SQL skills"),
    ("I bring what your post needs: strong SQL skills.", "strong SQL skills"),
    ("What your team needs is strong leadership, which I have shown at Contoso.", "strong leadership"),
    ("I know what the role requires and have a proven track record of delivering it.", "proven track record"),
    ("With excellent communication skills, I am ready to lead your data team.", "excellent communication skills"),
]


@pytest.mark.parametrize("text", ASKED)
def test_what_the_post_asks_for_is_not_praise_of_the_person(text):
    assert rules.weak_letter_wording(letter(text)) == []


@pytest.mark.parametrize("text,praise", PRAISED)
def test_the_persons_own_praise_is_named_after_any_ask(text, praise):
    assert rules.weak_letter_wording(letter(text)) == [f"'{praise}' (paragraph 1)"]


def test_a_letter_that_names_the_posts_requirements_gets_no_unsure_warning(profile):
    """The admin's warnings (run_checks) on a letter written as prompt v48 asks, paragraph 2 naming each requirement
    as the post says it: none. Praise of the person in the same letter is still named."""
    resume = validate.build_resume(profile, make_output())
    asked = letter("The Senior Data Engineer role at Fabrikam is built around nightly billing pipelines.",
                   ("Your post asks for strong SQL skills. At Northwind Labs I wrote the Snowflake models in SQL. It "
                    "also asks for excellent communication skills, and at Contoso I wrote the on-call guide for 38 "
                    "teams."),
                   "Your post says the new hire will build your billing pipelines. I will start with the loads.",
                   "I can walk you through the billing load. Thank you for your time.")
    result = TailorResult(requested_model="m", resume=resume, analysis=needs(), cover_letter=asked)
    run_checks(result, POST)
    assert not [warning for warning in result.ats_warnings if warning.startswith("Cover letter wording")]
    asked.paragraphs[3] = "I bring strong SQL skills. Thank you for your time."
    run_checks(result, POST)
    assert [warning for warning in result.ats_warnings if warning.startswith("Cover letter wording")] == [
        ("Cover letter wording that sounds unsure, or praise a reader cannot check: 'strong SQL skills' (paragraph "
         "4). Say plainly what you did and what you will do.")]


def test_praise_after_many_asks_is_read_in_linear_time():
    """Each praise finds the last ask before it with a bisect, never by reading the sentence again: a sentence of
    61,200 characters with 1,800 praises takes milliseconds (reading it again for each praise took seconds)."""
    text = "Your post asks for strong SQL skills, and I bring strong SQL skills " * 900
    started = time.perf_counter()
    assert rules.weak_letter_wording(letter(text, text)) == [
        "'strong SQL skills' (paragraph 1)", "'strong SQL skills' (paragraph 2)"]
    assert time.perf_counter() - started < 1.0


# ------------------------------------------------------------------ the years are the person's own figure
YEARS = letter("I have built data pipelines for 8+ years, most recently at Northwind Labs.",
               "In over 8 years I have never shipped a load without tests.")
EIGHT = "Total professional experience: 8+ years (computed from the employment dates; use exactly this figure)."


def test_the_letters_years_are_the_persons_own_figure():
    assert [flag.reason for flag in validate.cover_flags(YEARS, "")] == [
        "Contains '8+', which is not in your hints. Only keep figures you can back up.",
        "Contains '8', which is not in your hints. Only keep figures you can back up."]
    assert validate.cover_flags(YEARS, f"\n{EIGHT}") == []  # the hints with the computed facts
    other = letter("I have built data pipelines for 12+ years.", "I cut costs by 8%.")
    assert [flag.reason for flag in validate.cover_flags(other, f"\n{EIGHT}")] == [
        "Contains '12+', which is not in your hints. Only keep figures you can back up.",
        "Contains '8%', which is not in your hints. Only keep figures you can back up."]


def test_the_checks_read_the_letters_years_with_the_facts(profile):
    resume = validate.build_resume(profile, make_output())
    result = TailorResult(requested_model="m", resume=resume, analysis=needs(), cover_letter=YEARS, facts=EIGHT)
    run_checks(result, POST)
    assert letter_flags(result) == []
    result.facts = ""  # a run saved without its facts: the figure is one to check
    run_checks(result, POST)
    assert len(letter_flags(result)) == 2 and "'8+'" in letter_flags(result)[0]


# ------------------------------------------------------------------ the first letter's share of the time limit
def test_a_resume_with_its_first_letter_keeps_ten_seconds_free(router, db, profile, monkeypatch):
    """Time limit 30 s: the AI calls for the resume end 4 s earlier for the checks, and 10 s earlier still for a first
    letter (measured times take over once a letter was written)."""
    assert tailor.LETTER_SECONDS_DEFAULT == 10.0 and tailor.LETTER_WAIT_SECONDS == 120
    db.set_settings({"resume_time_limit_s": 30})
    left, real = [], tailor.generate_validated

    async def noting(*args, **kwargs):
        if kwargs["schema_name"] == "tailor_output":
            left.append(kwargs["deadline"] - time.perf_counter())
        return await real(*args, **kwargs)

    monkeypatch.setattr(tailor, "generate_validated", noting)
    for with_letter in (False, True):
        tailored(router, db, profile, cover_letter=with_letter, save=False)
    alone, together = left
    assert 24 < alone <= 26 and 9 < alone - together < 11


# ------------------------------------------------------------------ still one page, in the PDF and in Word
SENTENCES = [
    ("The Senior Data Engineer role at Fabrikam is built around nightly billing data, and that is the work I do today "
     "at Northwind Labs."),
    "There I rebuilt the nightly billing load in Airflow for 38 teams, cutting failed runs from 101 to 83 a month.",
    ("At Bluefin Commerce I moved order data for 613 stores to a tested setup, cutting missing-order tickets from 87 "
     "to 76 a week."),
    "I will take over the billing pipelines first, learn how they run today and fix what fails most often.",
    "I will write down how each load works, so the next engineer can run it without me.",
]
FOUR_HUNDRED = letter(*[" ".join(SENTENCES)] * 3, " ".join(SENTENCES[:4]))  # 4 paragraphs, more than the prompt asks
SPECIALTIES = ["Billing Data Pipelines", "Airflow & Snowflake"]


@pytest.mark.parametrize("paper", ["Letter", "A4"])
@pytest.mark.parametrize("long_contact", [False, True])
@pytest.mark.parametrize("specialties", [[], SPECIALTIES])
def test_a_four_paragraph_letter_of_400_words_keeps_the_full_size(profile, paper, long_contact, specialties):
    """No change to the page was needed for the longer letter: 4 paragraphs of 400 words, well past the 360 the prompt
    asks for, still fit one page at the first size (9.5 pt), also under a contact line of two rows, and under the title
    line of a run since prompt v45 (the title and its specialties, on one line) as under an older run's headline."""
    resume = resume_with_contact(profile, LONG) if long_contact else resume_with_contact(profile)
    if specialties:  # a run since prompt v45: the title, then its specialties (older: 'Senior ... | Python | SQL')
        resume = resume.model_copy(update={"headline": "Senior Data Engineer", "specialties": specialties})
    title = " | ".join([resume.headline, *resume.specialties])
    assert 390 <= words(FOUR_HUNDRED) <= 410 and len(FOUR_HUNDRED.paragraphs) == 4
    for written_letter in (FOUR_HUNDRED, letter_of(12)):  # and 384 long words
        assert _cover_sheet(resume, written_letter, paper, *COVER_STYLES[0]).pdf.page == 1
        pdf, pages = render_cover_pdf(resume, written_letter, paper)
        assert pages == 1 and pdf_lines(pdf)[:2] == ["Taylor Quinn", title]  # the title line, whole
    docx = [p.text for p in Document(io.BytesIO(cover_docx(resume, FOUR_HUNDRED, paper))).paragraphs]
    assert docx[1] == title  # the Word copy has the same title line ...
    assert [text for text in docx if text in FOUR_HUNDRED.paragraphs] == FOUR_HUNDRED.paragraphs  # ... and letter


def test_a_demo_letter_is_one_page_in_the_pdf_and_whole_in_word(router, db, registry):
    result = tailored(router, db, taylor(), model="demo-detailed", save=False)
    resume, written_letter = result.resume, result.cover_letter
    assert resume.specialties  # the header's title line has them (prompt v45)
    for paper in ("Letter", "A4"):
        pdf, pages = render_cover_pdf(resume, written_letter, paper)
        assert pages == 1 and pdf_lines(pdf)[1].startswith(f"{resume.headline} | {resume.specialties[0]}")
        assert _cover_sheet(resume, written_letter, paper, *COVER_STYLES[0]).pdf.page == 1  # at 9.5 pt, not smaller
        docx = [p.text for p in Document(io.BytesIO(cover_docx(resume, written_letter, paper))).paragraphs]
        assert [text for text in docx if text in written_letter.paragraphs] == written_letter.paragraphs
        assert len(written_letter.paragraphs) == 4


# ------------------------------------------------------------------ long crafted text
LONG_TEXTS = [
    "I believe that " * 1400, "I " * 10000, "I am confident " * 1400, " " * 20000, "I" + " " * 20000 + "believe",
    "I believe that I" + " " * 20000 + "can help your team", "I" + " " * 20000 + "believe my work fits your team.",
    ", " * 10000, "and " * 5000, "I think my work and " * 1000, "I believe that my" + " x" * 10000,
    "I believe that my " + "x" * 20000, ". I think we" * 1800, "I'm confident I " * 1300, "I truly " * 3000,
    "I would welcome the " * 1000, "I would" + " " * 20000 + "love", "I am" + " " * 20000 + "writing to",
    "I am writing " * 1500, "I could " * 2800, "I think" + " " * 20000 + "about", "perhaps " * 2500,
    "strong " * 3000 + "skills", "strong" + " " * 20000 + "skills", "strong " + "x" * 20000 + " skills",
    "your team needs " * 1600, "you" + " also" * 5000 + " need strong skills", "post needs" + " " * 20000,
    "you'll " * 3000 + "need strong skills", "Your post asks for strong SQL skills " * 700,
    "proven track record of " * 900, "Known for " * 2000, "brings " * 3000, "Brings" + " " * 20000 + "7 years",
    "You will build " * 1400, "you " * 5000, "You will build our" + " " * 20000, "You will" + " " * 20000 + "build it",
    "You will build the " + "platform " * 2300, "to build the " * 1600, "to" + " " * 20000 + "build the platform",
    "to own our" + " x" * 10000, "5 years " * 2600, "5" + " " * 20000 + "years", "5-" * 10000, "3 to " * 4000,
    "5+ years of " * 1700, "I. " * 7000, "I! I believe my " * 1300, "so I think I " * 1600, "a" * 20000,
    "I believe I'm " * 1500, "I think that it's" + " " * 20000 + "the right role", "I believe that I'" * 1200,
    ", I believe that my " * 1000, ", I believe that I" + " " * 20000 + "can help your team", ", I feel my " * 1800,
    "I feel we " * 2200, "and I feel my " * 1500, "I feel" + " " * 20000 + "we can ship it",
    # bullets that open with a verb: the demo model reads their tense
    "Built " + "x, and " * 2900, "Built the load and " * 1100, "Rebuilt " + "a" * 20000, "Cut " * 5000,
    "Document the checks " + "and coach " * 2000, "Promoted to " * 1700, "Build" + " " * 20000 + "the checks",
    "Rebuilt the service " + "and added retries " * 1100, "Shared dashboards " * 1100, "Lead time " * 2000,
]


@pytest.mark.parametrize("text", LONG_TEXTS)
def test_long_crafted_text_is_read_in_time(registry, text):
    """Every new pattern reads its text in linear time (one that backtracked without end would take minutes): the
    hedge fix, the warning's list, what the demo model reads in a post and in a bullet."""
    started = time.perf_counter()
    rules.drop_hedges(text)
    rules.letter_fixes([text, text])
    rules.weak_letter_wording(letter(text, text))
    fake_client.posted_work(text)
    fake_client.POST_YEARS.findall(text)
    fake_client.FACTS_YEARS.search(text)
    jobs = [{"company": "Northwind Labs", "current": True, "bullets": [text, "Write the SQL models."]}]
    FakeClient(registry.get("demo-concise"))._cover_letter({**CONTEXT, "jd": text, "facts": text, "jobs": jobs})
    assert time.perf_counter() - started < 1.0
