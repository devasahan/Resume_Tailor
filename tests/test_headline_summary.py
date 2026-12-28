"""The line under the name and the summary, held to prompt v45 (the owner's choices): the line under the name is the
title, then short specialties from the post that the summary or a bullet shows ("AI Engineer | LLM Agents & RAG |
Healthcare"; 2-3 then, 4 since prompt v52: tests/test_stronger_summary.py), always on one line, on the resume and on its
cover letter; the summary is 3 sentences of 45-60 words in at most 4 lines, its results in the past tense ("At Northwind
Labs, built ..."), never a bare verb that reads like an instruction. Runs saved before keep their own limits and print
as they did. Every person, employer and product here is invented."""
import asyncio
import io
import re
from pathlib import Path

import pytest
from docx import Document
from pypdf import PdfReader

from app.llm.base import LLMClient
from app.llm.fake_client import FakeClient
from app.pipeline import page_fit, rules, tailor, tense, validate
from app.pipeline.facts import candidate_facts
from app.pipeline.page_fit import design_style
from app.prompts import PROMPT_VERSION, SHORTEN_NOTE, revise_user, tailor_system
from app.render import docx as docx_module
from app.render import pdf as pdf_module
from app.render.docx import cover_docx, resume_docx
from app.render.pdf import (
    ACCENT,
    BOLD,
    CONTACT_SIZE,
    HEADER_GAP,
    INK,
    LINE,
    MEDIUM,
    NAME_LINE,
    NAME_SIZE,
    NAME_TRACKING,
    TITLE_LINE,
    Run,
    contact_runs,
    cover_pdf,
    fit_size,
    render_cover_pdf,
    render_resume_pdf,
    text_width,
)
from app.schemas import (
    Company,
    Contact,
    CoverLetter,
    Education,
    ExperienceOut,
    JDAnalysis,
    Profile,
    Resume,
    ResumeExperience,
    SkillGroup,
    TailoredSections,
    TailorOutput,
    TailorResult,
    TailorRevision,
)

from .conftest import SAMPLE_JD
from .test_ai_signs import edit_body
from .test_api import save_profile
from .test_api import tailor as tailor_request
from .test_checks_v38 import Rewrites, Stubborn
from .test_posting_voice import CopiesThePosting

# These tests lay new runs out in layout 3 (the layout_three fixture): their texts and careers were written to fill, or
# overflow, the lines and pages of that design. The rules they check are the same in the new design (layout 4), whose
# own measures are checked in tests/test_new_design.py.
pytestmark = pytest.mark.usefixtures("layout_three")


def person() -> Profile:
    return Profile(
        name="Taylor Quinn",
        contact=Contact(email="taylor@example.com", phone="(555) 010-4477", location="St. Louis, MO"),
        companies=[Company(name="Northwind Labs", start="Mar 2023", end="Present", mode="Remote"),
                   Company(name="Bluefin Commerce", start="Jun 2020", end="Feb 2023", mode="Hybrid"),
                   Company(name="Contoso", start="Jul 2018", end="May 2020", mode="Onsite")],
        education=[Education(school="Tailspin University", degree="B.S.", field="Computer Science",
                             location="St. Louis, MO", end="2018")])


SUMMARY = ("AI Engineer with 8+ years of experience building LLM agents and RAG systems for healthcare and insurance "
           "platforms. At Northwind Labs, built the claims triage agent in Python with LangGraph, cutting review "
           "time from 46 to 19 minutes. At Bluefin Commerce, built the order search service on Elasticsearch, cutting "
           "lookup time from 41 to 6 seconds.")
BULLETS = [
    [("Build the claims triage agent in Python with LangGraph and RAG over 2,140 policy documents, cutting review "
      "time from 46 to 19 minutes."),
     "Design the evaluation suite for the triage agent with pytest, replaying 3,117 real claims before every release."],
    [("Built the order search service on Elasticsearch with hybrid ranking, cutting lookup time from 41 to 6 seconds "
      "for 380 agents.")],
    ["Implemented the order export jobs in Python and SQL, so finance closed each month without manual fixes."],
]
ANALYSIS = JDAnalysis(target_role="Senior AI Engineer", general_role="AI Engineer", seniority="Senior",
                      domain="Healthcare", must_have_skills=["Python", "LLM agents", "RAG"],
                      nice_to_have_skills=["LangGraph"], keywords=["Python", "LLM agents", "RAG", "healthcare"])


def ai_resume(specialties=(), summary: str = SUMMARY, headline: str = "AI Engineer") -> Resume:
    titles = [headline, "Machine Learning Engineer", "Software Engineer"]
    return Resume(profile=person(), headline=headline, specialties=list(specialties), summary=summary,
                  skills=[SkillGroup(category="Languages", skills=["Python", "SQL", "LangGraph", "pytest"]),
                          SkillGroup(category="Platforms", skills=["Elasticsearch", "AWS", "Docker"])],
                  experience=[ResumeExperience(company_index=i, job_title=title, bullets=list(bullets))
                              for i, (title, bullets) in enumerate(zip(titles, BULLETS))])


def pdf_lines(pdf: bytes) -> list[str]:
    return [" ".join(line.split()) for line in PdfReader(io.BytesIO(pdf)).pages[0].extract_text().splitlines()]


def word_lines(docx: bytes) -> list[str]:
    return [p.text for p in Document(io.BytesIO(docx)).paragraphs]


CONTACT = "St. Louis, MO · (555) 010-4477 · taylor@example.com"
LETTER = CoverLetter(greeting="Dear Hiring Manager,", paragraphs=["One.", "Two."], closing="Sincerely,")


# ------------------------------------------------------------------ the prompt (v45, as v52 keeps it)
def test_the_prompt_asks_for_specialties_and_a_fuller_summary():
    """The specialties and the fuller summary of v45, as prompts v52 to v54 word them (their own new rules are pinned
    in tests/test_stronger_summary.py, tests/test_summary_opening.py and tests/test_job_match.py): the line's areas,
    the 45-60 words in at most 4 lines, the past tense, no size alone, no praise or fragments, and a special title's
    specialty kept out of both."""
    text = tailor_system("estimate")
    assert PROMPT_VERSION == "v57"
    assert ('SPECIALTIES: `specialties` holds 6 short areas, the most important first: the app prints the first 4 '
            "that pass its checks after the headline on the line under the name, as many as fit on one line "
            '("Senior Data Engineer | Data Platforms | Streaming Pipelines | Snowflake | Healthcare"). They are the '
            "areas this JD asks for most that the bullets show, in the JD's words, each one to three words") in text
    # 6 areas since prompt v56 (tests/test_full_lines.py)
    assert ('Never the title or its level, a special title\'s specialty (see COMMON TITLE), a quality ("Leadership"), '
            'a certification, or a tool no bullet shows.') in text
    # a special title's specialty ('Voice' for a 'Voice AI Engineer' post) stays in the bullets: never asked for
    # in the specialties or the summary (the COMMON TITLE rule, older than v45)
    assert "never appears in the headline, its specialties, the summary or the job titles" in text
    assert "The summary never names a special title's specialty (see COMMON TITLE)." in text
    assert text.index("\nHEADLINE: ") < text.index("\nSPECIALTIES: ") < text.index("\nSUMMARY: ")
    assert 'no " | "' in text  # the headline field itself stays the title alone
    assert "SUMMARY: 3 sentences, 45-60 words (four lines at most), specific to this JD" in text
    assert ('Write the work in the past tense ("Built ...", "Rolled out ..."), never as a bare verb ("Build ...") that '
            "reads like an instruction.") in text
    assert ('Never a size alone ("for 4,812 patients a month"): say what got better. Never end on a phrase copied '
            "from the JD (a short list of its keywords ended by your own noun is fine).") in text
    assert "Rewrite the summary if it is over 3 sentences or 60 words" in text
    assert "Never praise the candidate" in text and "Never write a string of short fragments" in text  # they stay
    # the skills the summary may name: since v52 the post's must-have tools inside the work, 5 at most in a sentence
    assert ("Name the JD's must-have tools inside what was built or done, at most 5 tools in one sentence and 10 in "
            "all, never as a bare list") in text
    assert "besides the two areas, name only the one or two tools each result needs" not in text
    assert "the two or three the result needs" not in text
    assert "30-40 words" not in text and "three lines at most" not in text
    assert "45-60 words" in SHORTEN_NOTE and "30-40" not in SHORTEN_NOTE


def test_the_prompt_and_the_readme_say_the_title_starts_the_line():
    """The line under the name is the title and its specialties, so the prompt and the README say that the title on
    it, the summary's first words and the current job read the same; the README's '|' example is a post's title, and
    a specialty the line has no room for gets no note."""
    text = tailor_system("estimate")
    assert ("so the title on the line under the name, the summary's first words and the current job read the same."
            in text)
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert ("so the title on the line under your name, the summary's first words and your current job read the same"
            in readme)
    assert "it is the title on the line under your name." in readme
    assert "so the line under your name" not in readme and "it is the line under your name" not in readme
    assert 'a post titled "Senior Data Engineer | Python | SQL" gives the title "Senior Data Engineer"' in readme
    assert 'becomes "Senior Data Engineer"' not in readme
    assert "a specialty that does not fit is left off, the last one first, and no note names it." in readme
    assert "(a little narrower, so on a long line it may show fewer specialties)" in readme
    assert "one specialty fewer" not in readme  # on A4 a letter may show 2 fewer than its resume


def test_the_rewrite_pass_sees_the_specialties_and_may_replace_them():
    resume = ai_resume(["LLM Agents & RAG", "Healthcare"])
    text = tailor.draft_text(resume)
    assert text.splitlines()[:3] == ["Headline: AI Engineer", "Specialties: LLM Agents & RAG | Healthcare",
                                     f"Summary: {SUMMARY}"]
    asked = revise_user(SAMPLE_JD, resume.profile.companies, "", "facts", analysis=ANALYSIS, plan=[], draft=text,
                        problems="(none)")
    assert ("- specialties: the complete new list (6 short areas, the most important first), or [] to keep the "
            "draft's.") in asked  # 6 since prompt v56
    out = TailorOutput(jd_analysis=ANALYSIS, sections=TailoredSections(
        headline=resume.headline, specialties=resume.specialties, summary=resume.summary, skills=resume.skills,
        experience=[ExperienceOut(company_index=e.company_index, job_title=e.job_title, bullets=e.bullets)
                    for e in resume.experience]))
    kept = validate.apply_revision(out, resume, TailorRevision())
    assert kept.sections.specialties == ["LLM Agents & RAG", "Healthcare"]  # [] keeps the draft's
    new = validate.apply_revision(out, resume, TailorRevision(specialties=["Specialties: RAG Systems", "Fintech"]))
    assert new.sections.specialties == ["RAG Systems", "Fintech"]  # a label copied from the draft goes


def sections_of(resume: Resume, specialties) -> TailorOutput:
    return TailorOutput(jd_analysis=ANALYSIS, sections=TailoredSections(
        headline=resume.headline, specialties=list(specialties), summary=resume.summary, skills=resume.skills,
        experience=[ExperienceOut(company_index=e.company_index, job_title=e.job_title, bullets=e.bullets)
                    for e in resume.experience]))


@pytest.mark.parametrize("answer", [["LLM Agents & RAG | Healthcare"], ["Specialties: LLM Agents & RAG | Healthcare"],
                                    ["LLM Agents & RAG", "Healthcare"]])
def test_a_fix_given_back_as_the_draft_shows_it_keeps_each_specialty(answer):
    """The rewrite pass is shown 'Specialties: Healthcare | LLM Agents & RAG': an answer in that shape (one string,
    with or without its label) is read as the list it shows, never left out for its bars."""
    resume = ai_resume(["Healthcare", "LLM Agents & RAG"])
    fixed = validate.apply_revision(sections_of(resume, resume.specialties), resume, TailorRevision(specialties=answer))
    assert fixed.sections.specialties == ["LLM Agents & RAG", "Healthcare"]  # in the answer's order: it was read
    built = validate.build_resume(person(), fixed)
    assert rules.clean_specialties(built) == [] and built.specialties == ["LLM Agents & RAG", "Healthcare"]


@pytest.mark.parametrize("draft,answer", [(["LLM Agents & RAG", "Healthcare"], [" | "]), ([], ["(none)"]),
                                          ([], ["Specialties: (none)"])])
def test_a_fix_that_gives_back_no_specialty_keeps_the_drafts(draft, answer):
    resume = ai_resume(draft)
    fixed = validate.apply_revision(sections_of(resume, draft), resume, TailorRevision(specialties=answer))
    assert fixed.sections.specialties == draft
    built = validate.build_resume(person(), fixed)
    assert rules.clean_specialties(built) == [] and built.specialties == draft  # no note about '(none)'


def test_a_specialty_written_as_the_whole_line_is_read_part_by_part():
    """The SPECIALTIES rule shows the printed line ('AI Engineer | LLM Agents & RAG | Healthcare'): a draft that writes
    it as one specialty keeps its specialties, and the title goes with a note. A hand edit stays as typed."""
    resume = ai_resume()
    line = ["AI Engineer | LLM Agents & RAG | Healthcare"]
    built = validate.build_resume(person(), sections_of(resume, line))
    assert built.specialties == ["AI Engineer", "LLM Agents & RAG", "Healthcare"]
    assert rules.clean_specialties(built) == ["Specialties: left out 'AI Engineer' (a title or a level)."]
    assert built.specialties == ["LLM Agents & RAG", "Healthcare"]
    assert validate.build_resume(person(), sections_of(resume, line), from_model=False).specialties == line


class GivesTheLineBack(LLMClient):
    """The demo model, whose fix answer gives the specialties back as the draft line shows them: one string, with its
    label and bars."""

    def __init__(self, inner):
        self.inner, self.answers = inner, []

    async def generate_structured(self, **kwargs):
        result = await self.inner.generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_revision":
            self.answers = [line for line in kwargs["user"].splitlines() if line.startswith("Specialties: ")]
            result.data["specialties"] = self.answers
        return result


def test_a_whole_run_keeps_the_specialties_a_fix_gives_back_as_one_line(router, db, registry):
    client = GivesTheLineBack(CopiesThePosting(FakeClient(registry.get("demo-concise"))))
    router.overrides["demo-concise"] = client
    result = asyncio.run(tailor.run_tailor(router, db, profile=person(), profile_id=None, jd=SAMPLE_JD,
                                           model_id="demo-concise", save=False))
    assert result.status == "ok" and result.retries == 1, result.error
    assert len(client.answers) == 1 and " | " in client.answers[0]  # 'Specialties: ETL & Python | SQL & Airflow'
    assert client.answers == [f"Specialties: {' | '.join(result.resume.specialties)}"]
    assert not any(note.startswith("Specialties:") for note in result.notes)


# ------------------------------------------------------------------ the specialties: what code keeps
def test_specialties_the_summary_or_a_bullet_shows_stay():
    resume = ai_resume(["LLM Agents & RAG", "Healthcare"])
    assert rules.clean_specialties(resume) == []
    assert resume.specialties == ["LLM Agents & RAG", "Healthcare"]  # each part of 'LLM Agents & RAG' is shown


@pytest.mark.parametrize("item,reason", [
    ("Senior", "a title or a level"), ("AI Engineer", "a title or a level"),
    ("Senior AI Engineer", "a title or a level"), ("Machine Learning Engineer", "a title or a level"),
    ("8+ Years", "a title or a level"), ("Tech Lead", "a title or a level"), ("Python & Senior", "a title or a level"),
    ("AI Engineering", "a title or a level"), ("AI", "a title or a level"),  # only words the title already shows
    ("Leadership", "a quality, soft skill, field or certification"),
    ("Stakeholder Management", "a quality, soft skill, field or certification"),
    ("Reliable Systems", "a quality, soft skill, field or certification"),
    ("AWS Certified Solutions Architect", "a quality, soft skill, field or certification"),
    ("CKA", "a quality, soft skill, field or certification"),
    ("Python | SQL", "holds a bar"),
    ("LLM Agents RAG Systems Healthcare Platforms", "over 4 words or 32 characters"),
    ("Retrieval-Augmented Generation Systems", "over 4 words or 32 characters"),
    ("Kubernetes", "not in the summary or a bullet"),
    ("Voice Agents & RAG", "not in the summary or a bullet"),  # every part must be shown
])
def test_a_specialty_that_breaks_the_rule_goes_with_a_note(item, reason):
    resume = ai_resume(["LLM Agents & RAG", item, "Healthcare"])
    notes = rules.clean_specialties(resume)
    assert resume.specialties == ["LLM Agents & RAG", "Healthcare"]
    assert notes == [f"Specialties: left out '{item}' ({reason})."]


PLATFORMS = ("Moved the GA4 and Google Tag Manager setup, the Meta Ads Manager reports and the AWS Secrets Manager "
             "keys to Kubernetes on AWS and GCP, and trained 12 Salesforce administrators and 3 product managers.")


@pytest.mark.parametrize("item,reason", [
    ("GA4 & Google Tag Manager", None), ("Meta Ads Manager", None), ("AWS Secrets Manager", None),
    ("AWS/GCP", None), ("AWS/GCP & Kubernetes", None), ("AWS/Azure", "not in the summary or a bullet"),
    ("Product Manager", "a title or a level"), ("Salesforce Administrator", "a title or a level"),
])
def test_a_makers_platform_and_a_bare_slash_pair_are_areas(item, reason):
    """'Manager' after its maker's name ends a platform, not a job title, and a bare slash pair is shown by each of
    its names ('AWS/GCP': 'AWS' and 'GCP'); a job title stays one though a bullet names it, and so does a maker's
    other role noun ('Salesforce Administrator')."""
    resume = ai_resume([item])
    resume.experience[1].bullets.append(PLATFORMS)
    notes = rules.clean_specialties(resume)
    assert resume.specialties == ([] if reason else [item])
    assert notes == ([f"Specialties: left out '{item}' ({reason})."] if reason else [])


def test_a_long_specialty_is_never_read_against_the_title(monkeypatch):
    """A broken answer's one long specialty costs no more than before: only one within the length limit is read
    against the title, so no long pattern is built from it (_names_a_role)."""
    resume = ai_resume(["Kubernetes " * 4_000 + "Engineering"])
    read, shown = [], rules._shown
    monkeypatch.setattr(rules, "_shown", lambda evidence, item: read.append(len(item)) or shown(evidence, item))
    notes = rules.clean_specialties(resume)
    assert resume.specialties == [] and "over 4 words or 32 characters" in notes[0]
    assert read == []  # dropped for its length, never read against the title or the text


SPECIAL = JDAnalysis(target_role="Senior Voice AI Engineer", general_role="AI Engineer", seniority="Senior",
                     domain="Healthcare", must_have_skills=["Python", "voice agents", "RAG"], nice_to_have_skills=[],
                     keywords=["Python", "voice agents", "RAG"])


@pytest.mark.parametrize("item,reason", [
    ("Voice Agents", "the specialty of the post's special title, shown only in the bullets"),
    ("Voice Agents & RAG", "the specialty of the post's special title, shown only in the bullets"),
    ("voice agents", "the specialty of the post's special title, shown only in the bullets"),
    ("Voice AI Engineer", "a title or a level"),  # the title check comes first
])
@pytest.mark.parametrize("title", ["Senior Voice AI Engineer", "Senior Voice and Conversational AI Engineer"])
def test_the_specialty_of_a_special_posting_title_goes(item, reason, title):
    """A 'Senior Voice AI Engineer' post: its specialty ('Voice', validate.specialty) shows only in the bullets (the
    COMMON TITLE rule), so a specialty that names it, or a part of it ('Voice' of 'Voice and Conversational'), goes,
    even when a bullet shows it. With no special title it stays, as before."""
    def made() -> Resume:
        resume = ai_resume(["LLM Agents & RAG", item, "Healthcare"])
        resume.experience[0].bullets[1] = ("Design the evaluation suite for the voice agents with pytest, replaying "
                                           "3,117 real calls before every release.")
        return resume

    special = SPECIAL.model_copy(update={"target_role": title})
    assert validate.specialty(special) in ("Voice", "Voice and Conversational") and not validate.specialty(ANALYSIS)
    resume = made()
    notes = rules.clean_specialties(resume, (), validate.specialty(special))
    assert resume.specialties == ["LLM Agents & RAG", "Healthcare"]
    assert notes == [f"Specialties: left out '{item}' ({reason})."]
    if "Engineer" not in item:  # a plain post (no special title): the area the bullets show stays
        plain = made()
        assert rules.clean_specialties(plain, (), validate.specialty(ANALYSIS)) == []
        assert plain.specialties == ["LLM Agents & RAG", item, "Healthcare"]


def test_a_long_specialty_is_never_searched_for_the_posts_specialty(monkeypatch):
    """A broken answer's long specialty goes for its length: the special title's words are looked for only in one of
    at most 32 characters, so a long specialty is never searched for them, however many parts the title has."""
    searched, real = [], rules._specialty_pattern

    class Pattern:
        def __init__(self, words: str):
            self.pattern = real(words)

        def search(self, text: str):
            searched.append(len(text))
            return self.pattern.search(text)

    monkeypatch.setattr(rules, "_specialty_pattern", Pattern)
    resume = ai_resume(["Voice Agents " * 4_000, "LLM Agents & RAG"])
    notes = rules.clean_specialties(resume, (), "Voice and Conversational")
    assert resume.specialties == ["LLM Agents & RAG"] and "(over 4 words or 32 characters)" in notes[0]
    assert searched == [len("LLM Agents & RAG")] * 2  # 'Voice', then 'Conversational': the short one only


class VoicePost(Stubborn):
    """The demo for a 'Senior Voice AI Engineer' post (a special title): its analysis names the post's title and its
    common one, and its rewrite pass changes nothing."""

    async def generate_structured(self, **kwargs):
        result = await super().generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output":
            result.data["jd_analysis"].update(target_role="Senior Voice AI Engineer", general_role="AI Engineer")
        return result


def test_a_special_title_run_keeps_its_specialty_off_the_title_line(router, db, registry):
    """A whole run, at no cost: the first draft names the specialty after the title ('Voice Agents') and in a
    bullet; the bullet keeps it, the line under the name does not, and the Format notes say why."""
    def change(sections):
        sections["experience"][0]["bullets"][0] = (  # two full lines (prompt v56): nothing else asks for a rewrite
            "Build voice agents in Python with RAG over 2,147 call scripts, cutting average handle time from 7.4 to "
            "3.2 minutes for 43 agents on the claims line without new hires or longer weekend shifts.")
        sections["specialties"] = ["Voice Agents", *sections["specialties"]]

    router.overrides["demo-concise"] = VoicePost(FakeClient(registry.get("demo-concise")), change)
    result = asyncio.run(tailor.run_tailor(router, db, profile=person(), profile_id=None, jd=AI_POST,
                                           model_id="demo-concise", save=False, time_limit=0))
    resume = result.resume
    assert result.status == "ok" and result.retries == 0, result.error  # no paid call for it
    assert "voice agents" in resume.experience[0].bullets[0] and resume.specialties
    assert not any("voice" in item.lower() for item in resume.specialties)
    assert ("Specialties: left out 'Voice Agents' (the specialty of the post's special title, shown only in the "
            "bullets).") in result.notes
    line = pdf_lines(render_resume_pdf(resume, result.style)[0])[1]
    assert line == " | ".join([resume.headline, *resume.specialties]) and "Voice" not in line


@pytest.mark.parametrize("version,kept,over", [
    (None, ["Healthcare", "LLM Agents & RAG", "Insurance", "Python"], "'Elasticsearch' (only 4 are kept)"),  # v52
    ("v51", ["Healthcare", "LLM Agents & RAG", "Insurance"],
     "'Python' (only 3 are kept), 'Elasticsearch' (only 3 are kept)"),  # a run made with v45-v51
])
def test_a_repeat_a_certification_of_the_run_and_one_over_the_limit_go(version, kept, over):
    names = ["Contoso Clinical Data Manager Certificate (CCDMC)"]  # one of the run's certification names
    resume = ai_resume(["Healthcare", "LLM Agents & RAG", "healthcare", "CCDMC", "Insurance", "Python",
                        "Elasticsearch"])
    resume.summary += " Also set up the CCDMC audit trail."  # shown, so only its name tells it apart
    unnamed = resume.model_copy(deep=True)
    rules.clean_specialties(unnamed, (), "", version)
    assert "CCDMC" in unnamed.specialties
    notes = rules.clean_specialties(resume, names, "", version)
    assert resume.specialties == kept  # at most 4 (3 before v52), in the model's order
    assert notes == [("Specialties: left out 'healthcare' (a repeat), 'CCDMC' (a quality, soft skill, field or "
                      f"certification), {over}.")]
    assert rules.clean_specialties(resume, names, "", version) == []  # nothing more


def test_only_the_first_12_specialties_are_read():
    """A broken answer with many specialties costs no more than 12 checks: the rest go unread, counted in the note."""
    resume = ai_resume(["Healthcare", *(f"Area {i} Kubernetes" for i in range(11)), *["LLM Agents & RAG"] * 3])
    notes = rules.clean_specialties(resume)
    assert resume.specialties == ["Healthcare"]  # 'LLM Agents & RAG' comes after the first 12: never read
    assert notes[0].startswith("Specialties: left out 'Area 0 Kubernetes' (not in the summary or a bullet), ")
    assert notes[0].endswith(" and 6 more.")  # 3 more of the 11 read, and the 3 unread


def test_build_cleans_the_specialties_after_the_summary_and_the_spelling(router, db, registry):
    """A whole run: the model's specialties pass the spelling style and the official names first (so 'Postgres' is
    shown as the bullets write it, 'PostgreSQL'), then clean_specialties."""
    def change(sections):
        sections["specialties"] = ["Postgres Tuning", "Senior", sections["specialties"][0]]

    client = Rewrites(FakeClient(registry.get("demo-concise")), change)
    router.overrides["demo-concise"] = client
    result = asyncio.run(tailor.run_tailor(router, db, profile=person(), profile_id=None, jd=SAMPLE_JD,
                                           model_id="demo-concise", save=False, time_limit=0))
    assert result.status == "ok" and result.retries == 0, result.error
    assert "PostgreSQL Tuning" not in result.resume.specialties  # no bullet shows it
    assert ("Specialties: left out 'PostgreSQL Tuning' (not in the summary or a bullet), 'Senior' (a title or a "
            "level).") in result.notes
    # since prompt v56 the line is filled to 4 from the post's terms that pass the same checks, after the one kept
    # (tests/test_full_lines.py)
    assert len(result.resume.specialties) == 4
    assert any(note.startswith(rules.SPECIALTIES_ADDED_NOTE) for note in result.notes)


def test_the_specialties_are_listed_for_the_keyword_scan_but_show_no_skill():
    resume = ai_resume(["Vector Search"])
    assert "Vector Search" in validate.resume_text(resume)  # a job site's keyword scan reads the whole line
    assert "Vector Search" not in validate.evidence_text(resume)  # but a skill counts as shown only in sentences
    analysis = ANALYSIS.model_copy(update={"must_have_skills": ["Vector Search"]})
    assert validate.keyword_coverage(resume, analysis).found[0] == "Vector Search"
    assert validate.unshown_must_haves(resume, analysis) == ([], ["Vector Search"])


def test_the_specialties_follow_the_official_names_and_the_spelling_style():
    resume = ai_resume(["Postgres Tuning", "Data Modeling"])
    rules.official_names(resume)
    assert resume.specialties == ["PostgreSQL Tuning", "Data Modeling"]
    assert validate.spelling_problems(resume, None, "eu") == ["Modeling"]  # a hand edit's other spelling is named
    validate.spell_resume(resume, "eu")
    assert resume.specialties == ["PostgreSQL Tuning", "Data Modelling"]


def test_a_certification_typed_into_the_specialties_is_flagged():
    resume = ai_resume(["Healthcare", "Certified Kubernetes Administrator"])  # a hand edit keeps what is typed
    assert ("headline", "Certified Kubernetes Administrator") in validate.certification_mentions(resume, [])


# ------------------------------------------------------------------ the summary's results in the past tense
FIRST = SUMMARY.split(". ")[0] + "."  # the role, its years and its areas


@pytest.mark.parametrize("sentence,expected,verbs", [
    ("At Northwind Labs, build the claims triage agent in Python, cutting review time from 46 to 19 minutes.",
     "At Northwind Labs, built the claims triage agent in Python, cutting review time from 46 to 19 minutes.",
     "'build' as 'built'"),
    ("At Northwind Labs, lead the claims team of 4, cutting review time from 46 to 19 minutes.",
     "At Northwind Labs, led the claims team of 4, cutting review time from 46 to 19 minutes.", "'lead' as 'led'"),
    ("At Bluefin Commerce, design and ship the order search service, cutting lookup time from 41 to 6 seconds.",
     ("At Bluefin Commerce, designed and shipped the order search service, cutting lookup time from 41 to 6 "
      "seconds."), "'design' as 'designed', 'ship' as 'shipped'"),
    ("Rebuild the order search service on Elasticsearch, cutting lookup time from 41 to 6 seconds.",
     "Rebuilt the order search service on Elasticsearch, cutting lookup time from 41 to 6 seconds.",
     "'Rebuild' as 'Rebuilt'"),
    # other openings that name the employer: a word of time, the role, what the employer is
    ("Most recently at Northwind Labs, build the claims triage agent, cutting review time from 46 to 19 minutes.",
     "Most recently at Northwind Labs, built the claims triage agent, cutting review time from 46 to 19 minutes.",
     "'build' as 'built'"),
    ("Earlier, at Bluefin Commerce, ship the order search service, cutting lookup time from 41 to 6 seconds.",
     "Earlier, at Bluefin Commerce, shipped the order search service, cutting lookup time from 41 to 6 seconds.",
     "'ship' as 'shipped'"),
    ("As AI Engineer at Northwind Labs, own the claims triage agent, cutting review time from 46 to 19 minutes.",
     "As AI Engineer at Northwind Labs, owned the claims triage agent, cutting review time from 46 to 19 minutes.",
     "'own' as 'owned'"),
    ("At Northwind Labs, a health insurer, lead the claims team of 4, cutting review time from 46 to 19 minutes.",
     "At Northwind Labs, a health insurer, led the claims team of 4, cutting review time from 46 to 19 minutes.",
     "'lead' as 'led'"),
    # a verb in capitals before its object is still a verb; so is one whose object's clause has a verb of its own
    ("At Northwind Labs, Build the claims triage agent, cutting review time from 46 to 19 minutes.",
     "At Northwind Labs, Built the claims triage agent, cutting review time from 46 to 19 minutes.",
     "'Build' as 'Built'"),
    ("At Northwind Labs, build the claims agent that cut review time from 46 to 19 minutes.",
     "At Northwind Labs, built the claims agent that cut review time from 46 to 19 minutes.",
     "'build' as 'built'"),
])
def test_a_bare_verb_in_the_summary_becomes_the_past_tense(sentence, expected, verbs):
    resume = ai_resume(summary=f"{FIRST} {sentence} {sentence}")
    notes = rules.summary_tense(resume)
    assert resume.summary == f"{FIRST} {expected} {expected}"
    assert notes == [f"Summary: wrote {verbs} in the past tense, so it reads as a result, not an instruction."]


@pytest.mark.parametrize("summary,headline", [
    (SUMMARY, "AI Engineer"),  # in the past tense already
    (SUMMARY.replace("At Northwind Labs, built", "At Northwind Labs, the team cut"), "AI Engineer"),  # no verb there
    (("Lead Platform Infrastructure Security Engineer with 9+ years of experience building zero-trust access for "
      "healthcare platforms. At Northwind Labs, built the access gateway in Go, cutting incident triage from 41 to 6 "
      "minutes."), "Lead Platform Infrastructure Security Engineer"),  # the title is no verb
])
def test_a_summary_in_the_past_tense_or_without_a_bare_verb_stays(summary, headline):
    resume = ai_resume(summary=summary, headline=headline)
    if headline.startswith("Lead"):  # the title alone would be read as a verb: the sentence that opens with it stays
        assert tense.past_opening(summary.split(". ")[0]) != summary.split(". ")[0]
    assert rules.summary_tense(resume) == [] and resume.summary == summary


@pytest.mark.parametrize("sentence", [
    # a name after the opening, never a verb
    "At Northwind Labs, Go services cut failed nightly runs from 101 to 83 a month.",
    "At Northwind Labs, Step Functions workflows cut review time from 46 to 19 minutes.",
    "At Northwind Labs, Process Street checklists cut review time from 46 to 19 minutes.",
    "Most recently at Northwind Labs, Spot instances cut compute costs from $41K to $9K a month.",
    # a result whose subject opens with a verb's form
    "At Northwind Labs, review tooling cut triage time from 46 to 19 minutes.",
    "At Northwind Labs, deploy frequency doubled.",
    "Most recently at Northwind Labs, review time halved.",
    "Merge queues cut wait time from 40 to 9 minutes.",
    # a clause with its own verb after the employer, then a list
    "At Northwind Labs, the claims agent cut handle time, review backlog and churn.",
    # an opening that does not name the employer: a noun is as likely as a verb after it
    "In Go and Python, review tooling cut triage time from 46 to 19 minutes.",
    "As a result, deploy frequency doubled.",
])
def test_a_name_or_a_noun_after_the_opening_stays(sentence):
    summary = f"{FIRST} {sentence}"
    resume = ai_resume(summary=summary)
    assert rules.summary_tense(resume) == [] and resume.summary == summary


def test_the_demo_runs_summary_needs_no_tense_fix(router, db):
    result = asyncio.run(tailor.run_tailor(router, db, profile=person(), profile_id=None, jd=SAMPLE_JD,
                                           model_id="demo-concise", save=False))
    assert not any(note.startswith("Summary: wrote") for note in result.notes)
    assert rules.summary_tense(result.resume.model_copy(deep=True)) == []


# ------------------------------------------------------------------ the skills the summary names
AI_ROWS = [SkillGroup(category="Languages", skills=["Python", "SQL", "LangGraph", "pytest"]),
           SkillGroup(category="AI and Data", skills=["LLM Agents", "RAG", "Elasticsearch", "pgvector"]),
           SkillGroup(category="Cloud", skills=["AWS", "Kubernetes", "Docker", "Terraform"])]
LISTED = ("AI Engineer with 8+ years of experience in Python, RAG, AWS and Kubernetes for healthcare and insurance "
          "platforms. At Northwind Labs, built the claims triage agent, cutting review time from 46 to 19 minutes. At "
          "Bluefin Commerce, built the order search service, cutting lookup time from 41 to 6 seconds.")


@pytest.mark.parametrize("summary,count,listed", [
    (SUMMARY, 5, []),  # the shape v45 asks for: the post's two areas, then one or two tools for each result
    (SUMMARY.replace("on Elasticsearch", "on Elasticsearch and AWS"), 6, []),  # over 3 sentences: within the rule
    (LISTED, 4, ["Python", "RAG", "AWS", "Kubernetes"]),  # in one sentence: a list
    (SUMMARY.replace("on Elasticsearch", "on Elasticsearch with Docker and Terraform"), 7,  # over 6 in all
     ["Python", "LangGraph", "LLM Agents", "RAG", "Elasticsearch", "Docker", "Terraform"]),
])
def test_a_v45_summary_lists_the_skills_again_only_in_a_list_or_over_six(summary, count, listed):
    """The rule of a run made with prompts v45-v51 (since v52: 5 in a sentence and 10 in all, see
    tests/test_stronger_summary.py)."""
    resume = ai_resume(summary=summary)
    resume.skills = AI_ROWS
    assert len(rules.summary_skill_items(resume)) == count
    assert rules.summary_skill_list(resume, "v51") == rules.summary_skill_list(resume, "v45") == listed


DATA_V45 = ("Senior Data Engineer with 8+ years of experience building ETL pipelines and Airflow workflows for product "
            "and operations organizations. At Northwind Labs, rebuilt the ETL pipeline in Python for 38 internal "
            "teams, cutting failed nightly runs from 101 to 83 a month. At Bluefin Commerce, moved self-service "
            "reporting to Snowflake on AWS, cutting answer times from 62 to 49 hours.")
DATA_LISTED = ("Senior Data Engineer with 8+ years of experience in Python, SQL, ETL, Airflow, Spark and Snowflake for "
               "product and operations organizations. At Northwind Labs, rebuilt the nightly pipeline for 38 internal "
               "teams, cutting failed nightly runs from 101 to 83 a month. At Bluefin Commerce, launched self-service "
               "reporting for 12.4K active users, cutting answer times from 62 to 49 hours.")


@pytest.mark.parametrize("summary,named", [
    (DATA_V45, None),  # 5 skills, in a shape the prompt asks for: never named
    (DATA_LISTED, "Python, SQL, ETL, Airflow, Spark, Snowflake"),  # 6 in one sentence, a list (since v52): named
])
def test_the_rewrite_pass_names_a_skills_list_not_the_summary_the_prompt_asks_for(router, db, registry, summary,
                                                                                    named):
    """The skills line is asked only along with other fixes: here two weak openings."""
    def change(sections):
        sections["summary"] = summary
        jobs = sections["experience"]
        jobs[1]["bullets"][1] = ("Used Airflow and SQL to load the nightly finance reports, giving product teams "
                                 "fresh numbers before each stand-up.")
        jobs[2]["bullets"][1] = ("Supported the analysts with Spark jobs that refreshed the shared dashboards, "
                                 "cutting manual exports for finance.")

    client = Rewrites(FakeClient(registry.get("demo-concise")), change)
    router.overrides["demo-concise"] = client
    result = asyncio.run(tailor.run_tailor(router, db, profile=person(), profile_id=None, jd=SAMPLE_JD,
                                           model_id="demo-concise", save=False, time_limit=0))
    # prompt v57: the short endings alone ask first for the quick line fix, which sends the two weak bullets too; the
    # demo cannot rewrite their weak openings, so no version passes and the full rewrite runs (the second follow-up)
    assert result.status == "ok" and result.retries == 2, result.error
    assert [call.kind for call in result.timing.calls] == ["tailor_output", "fill_lines", "tailor_revision"]
    asked = client.fix_round()
    assert "open with a weak verb" in asked
    line = re.search(r"The summary lists the skills again \(([^)]*)\)\. Name the post's must-have tools only inside "
                     r"what was built or done, at most 5 in one sentence and 10 in all, never as a bare list "
                     r"\(SUMMARY rule\); the SKILLS section lists the rest\.", asked)
    assert (line and line.group(1)) == named and asked.count("lists the skills again") == (named is not None)


# ------------------------------------------------------------------ four lines and 45-60 words, by prompt version
FOUR_LINES = ("AI Engineer with 8+ years of experience building LLM agents and RAG systems for healthcare and "
              "insurance platforms. At Northwind Labs, built the claims triage agent in Python, cutting review time "
              "from 46 to 19 minutes. At Bluefin Commerce, built the order search service on Elasticsearch, cutting "
              "lookup time from 41 to 6 seconds for 380 agents.")
FIVE_LINES = FOUR_LINES[:-1] + (" and moved the nightly claims exports to tested dbt models with alerts, so finance "
                                "closed each month without manual fixes.")


def test_a_v45_summary_may_take_four_lines_a_saved_one_three():
    assert rules.MAX_SUMMARY_LINES == 4 and tailor.STRONG_SUMMARY_LINES == 5
    assert rules.summary_line_limit(None) == rules.summary_line_limit(PROMPT_VERSION) == 4
    assert rules.summary_line_limit("v44") == rules.summary_line_limit("v38") == rules.summary_line_limit("") == 3
    resume, longer = ai_resume(summary=FOUR_LINES), ai_resume(summary=FIVE_LINES)
    assert rules.text_lines(resume)[0] == 4 and rules.text_lines(longer)[0] == 5
    assert rules.long_text(resume)[1] == 0 and rules.long_text(resume, prompt_version="v44")[1] == 4
    assert not any(w.startswith("The summary takes") for w in tailor.reviewer_warnings(resume))
    words, more = validate.word_count(FOUR_LINES), validate.word_count(FIVE_LINES)
    assert (f"The summary takes 4 lines ({words} words): aim for 2-3 lines, 30-40 words (experience, current focus, "
            "one result).") in tailor.reviewer_warnings(resume, prompt_version="v44")  # a saved run: as before
    assert (f"The summary takes 5 lines ({more} words): aim for at most 4 lines, 45-60 words (the role and its years, "
            "the post's must-haves as hands-on work, the strongest figure).") in tailor.reviewer_warnings(longer)
    assert (f"The summary takes 5 lines ({more} words): aim for at most 4 lines, 45-60 words (the role, the current "
            "job's result, one more result).") in tailor.reviewer_warnings(longer, prompt_version="v51")  # v45-v51


def test_the_summary_aims_by_prompt_version():
    assert (validate.SUMMARY_WORDS, validate.SUMMARY_AIM, validate.MIN_SUMMARY_WORDS) == ((45, 60), "45-60", 40)
    assert validate.fuller_summary(None) and validate.fuller_summary("v45") and validate.fuller_summary("v46")
    assert not validate.fuller_summary("v44") and not validate.fuller_summary("") and not validate.fuller_summary("x")
    short, long = ai_resume(summary=" ".join(["word"] * 35)), ai_resume(summary=" ".join(["word"] * 65))
    assert "Summary is short (35 words; aim for 45-60)." in validate.ats_lint(short)
    assert "Summary is long (65 words; aim for 45-60, at most 4 lines)." in validate.ats_lint(long, 1, "v45")
    assert not any(w.startswith("Summary is") for w in validate.ats_lint(short, 1, "v44"))  # 35 was fine then
    assert "Summary is long (65 words; aim for 30-40, 2-3 lines)." in validate.ats_lint(long, 1, "v44")
    assert validate.thin_text_problems(short)[0] == "the summary has only 35 words"  # a new run asks for more


def saved_run(summary: str, version: str) -> TailorResult:
    resume = ai_resume(summary=summary)
    return TailorResult(requested_model="demo-concise", resume=resume, analysis=ANALYSIS, jd=SAMPLE_JD,
                        prompt_version=version, metrics_mode="estimate", spelling="us", page_target=1,
                        style=design_style("Letter"))


def test_a_saved_run_is_checked_by_its_own_limits():
    old, new = saved_run(FOUR_LINES, "v44"), saved_run(FOUR_LINES, "v45")
    tailor.run_checks(old, SAMPLE_JD)
    tailor.run_checks(new, SAMPLE_JD)
    words = validate.word_count(FOUR_LINES)
    assert words == 57  # within the old word limit (60), not within its lines
    assert [w for w in old.ats_warnings if "ummary" in w] == [
        (f"The summary takes 4 lines ({words} words): aim for 2-3 lines, 30-40 words (experience, current focus, one "
         "result).")]
    assert not [w for w in new.ats_warnings if "ummary" in w]


def test_the_rewrite_pass_names_a_five_line_summary_on_its_own(router, db, registry):
    def five_lines(sections):
        sections["summary"] = FIVE_LINES.replace("AI Engineer", sections["headline"], 1)

    client = Rewrites(FakeClient(registry.get("demo-concise")), five_lines)
    router.overrides["demo-concise"] = client
    result = asyncio.run(tailor.run_tailor(router, db, profile=person(), profile_id=None, jd=SAMPLE_JD,
                                           model_id="demo-concise", save=False, time_limit=0))
    assert result.status == "ok" and result.retries == 1
    found = re.search(r"The summary takes (\d) lines: it has (\d+) words; cut it to about (\d+) words on three full "
                      r"lines \(about \d+-\d+ characters\), in 3 sentences: "
                      r"the role with its years and what the candidate builds \(an industry only when it is the "
                      r"job's own or the JD asks for it\), the post's must-haves "
                      r"as hands-on work, and the strongest figure with the post's other areas \(SUMMARY rule\)\.",
                      client.fix_round())
    assert found and found.group(1) == "5" and validate.SUMMARY_WORDS[0] <= int(found.group(3)) < int(found.group(2))


def test_the_page_plan_leaves_room_for_a_four_line_summary():
    plan = page_fit._plan_resume(person(), [2, 1, 1])
    for paper in ("Letter", "A4"):
        assert rules.text_lines(plan, paper)[0] == rules.MAX_SUMMARY_LINES == 4
    assert validate.word_count(plan.summary) == validate.SUMMARY_WORDS[1]  # the longest the prompt asks for
    assert rules.summary_tense(plan.model_copy(deep=True)) == []  # in the shape the prompt asks for


def test_trimming_keeps_the_last_bullet_left_that_names_a_must_have():
    """A summary of 4 lines leaves less room, so trimming reaches further: a must-have that two bullets name keeps the
    second once the first has gone, while another job can still give one (page_fit.removal_order; before, only a
    must-have named once was held, so both could go)."""
    resume = ai_resume()
    resume.experience[0].bullets = [
        f"Ship the {name} for the claims team, cutting manual checks from {was} to {now} a week."
        for name, was, now in (("intake queue", 41, 6), ("review board", 38, 9), ("audit log", 27, 5),
                               ("export jobs", 33, 8), ("alert rules", 22, 4))]
    resume.experience[1].bullets = [
        "Built the order search service on Elasticsearch, cutting lookup time from 41 to 6 seconds.",
        "Rebuilt the refund flow with idempotent retries, cutting duplicate refunds from 23 to 4 a week."]
    resume.experience[2].bullets = [
        "Moved the nightly reports to scheduled jobs, so finance closed each month on time.",
        "Ran the batch workers on Kubernetes with autoscaling, cutting queue waits from 14 to 3 minutes.",
        "Moved the API services to Kubernetes with health checks, cutting failed deploys from 9 to 2 a month."]
    analysis = JDAnalysis(target_role="Platform Engineer", seniority="", domain="", must_have_skills=["Kubernetes"],
                          nice_to_have_skills=[], keywords=[])
    order = page_fit.removal_order(resume, analysis, relevance=[0.0, 0.0, 0.0])
    # Contoso's last bullet goes first; its other one naming Kubernetes then waits until no other bullet can go
    assert order == [(2, 2), (0, 4), (1, 1), (0, 3), (2, 1), (0, 2), (0, 1)], order
    kept = page_fit._without(resume, order, 4)
    assert any(validate.mentions(bullet, "Kubernetes") for exp in kept.experience for bullet in exp.bullets)


# ------------------------------------------------------------------ the title line, PDF and Word
def test_the_title_line_holds_the_title_and_its_specialties():
    resume = ai_resume(["LLM Agents & RAG", "Healthcare"])
    style = design_style("Letter")
    assert pdf_lines(render_resume_pdf(resume, style)[0])[:3] == [
        "Taylor Quinn", "AI Engineer | LLM Agents & RAG | Healthcare", CONTACT]
    doc = Document(io.BytesIO(resume_docx(resume, style)))
    assert [p.text for p in doc.paragraphs][:3] == ["Taylor Quinn", "AI Engineer | LLM Agents & RAG | Healthcare",
                                                    CONTACT]
    runs = doc.paragraphs[1].runs
    assert [run.text for run in runs] == ["AI Engineer", " | ", "LLM Agents & RAG", " | ", "Healthcare"]
    navy = [str(run.font.color.rgb) for run in runs[0::2]]
    assert navy == [ACCENT[1:]] * 3 and not any(run.bold for run in runs)  # Medium: not bold in Word
    assert {str(run.font.color.rgb) for run in runs[1::2]} == {pdf_module.BAR[1:]} != {ACCENT[1:]}  # lighter bars
    assert len({run.font.size.pt for run in runs}) == 1
    sheet = pdf_module._resume_page(style)
    title_runs, size = pdf_module.title_line(resume.headline, resume.specialties, sheet.size, sheet.width)
    assert size == pdf_module.TITLE_SIZE * sheet.size  # the design's size: it fits as it is
    assert [(run.text, run.weight, run.color) for run in title_runs] == [
        ("AI Engineer", MEDIUM, ACCENT), (" | ", MEDIUM, pdf_module.BAR), ("LLM Agents & RAG", MEDIUM, ACCENT),
        (" | ", MEDIUM, pdf_module.BAR), ("Healthcare", MEDIUM, ACCENT)]


WIDE = ["Retrieval & Ranking Systems", "Google Cloud & Vertex AI", "Revenue Cycle Healthcare"]


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_the_last_specialty_goes_when_the_line_would_wrap(paper):
    resume = ai_resume(WIDE, headline="Senior AI Platform Engineer")
    style = design_style(paper)
    sheet = pdf_module._resume_page(style)
    full, kept = " | ".join([resume.headline, *WIDE]), " | ".join([resume.headline, *WIDE[:2]])
    assert text_width(kept, MEDIUM, sheet.size) <= sheet.width < text_width(full, MEDIUM, sheet.size)
    assert pdf_lines(render_resume_pdf(resume, style)[0])[1:3] == [kept, CONTACT]  # one line, the contact line next
    assert word_lines(resume_docx(resume, style))[1:3] == [kept, CONTACT]
    assert pdf_lines(render_cover_pdf(resume, LETTER, paper)[0])[1:3] == [kept, CONTACT]
    assert word_lines(cover_docx(resume, LETTER, paper))[1:3] == [kept, CONTACT]
    resume.headline = "Senior AI Platform Engineer for Clinical and Revenue Cycle Healthcare Platforms at Scale Today"
    lines = pdf_lines(render_resume_pdf(resume, style)[0])
    assert resume.headline.split()[-1] in lines[1] and "Retrieval" not in " ".join(lines)  # no room: the title alone


def test_a_specialty_the_line_has_no_room_for_gets_no_note():
    """Each of the 3 is short and shown, so clean_specialties keeps them with no note; the line leaves the last off as
    it is drawn (its room depends on the paper, the size step and the letter), and no note names it, as the README
    says."""
    summary = ("Senior AI Platform Engineer with 8+ years of experience building retrieval and ranking systems on "
               "Google Cloud and Vertex AI for revenue cycle healthcare platforms. " + SUMMARY.split(". ", 1)[1])
    resume = ai_resume(WIDE, summary=summary, headline="Senior AI Platform Engineer")
    assert rules.clean_specialties(resume) == [] and resume.specialties == WIDE
    line = pdf_lines(render_resume_pdf(resume, design_style("Letter"))[0])[1]
    assert line == " | ".join([resume.headline, *WIDE[:2]])


def test_the_cover_letter_has_the_same_title_line_and_its_kept_file_follows_it():
    resume = ai_resume(["LLM Agents & RAG", "Healthcare"])
    first = cover_pdf(resume, LETTER)
    assert pdf_lines(first)[:3] == ["Taylor Quinn", "AI Engineer | LLM Agents & RAG | Healthcare", CONTACT]
    assert pdf_lines(first)[3] == "Dear Hiring Manager,"
    assert word_lines(cover_docx(resume, LETTER))[:4] == ["Taylor Quinn", "AI Engineer | LLM Agents & RAG | Healthcare",
                                                          CONTACT, "Dear Hiring Manager,"]
    resume.specialties = ["Healthcare"]
    assert pdf_lines(cover_pdf(resume, LETTER))[1] == "AI Engineer | Healthcare"  # not the file kept for the first


def old_draw_header(sheet, name: str, headline: str, contact: Contact, body: float) -> None:
    """draw_header as it was before prompt v45 (bfe74f6), line for line."""
    name_size = fit_size(name, BOLD, NAME_SIZE * body, sheet.width, tracking=NAME_TRACKING)
    sheet.para([Run(name, weight=BOLD, color=INK, tracking=NAME_TRACKING)], size=name_size, align="C",
               line=NAME_LINE)
    if headline:
        sheet.space(HEADER_GAP * body)
        sheet.para([Run(headline, weight=MEDIUM, color=ACCENT)], size=sheet.headline_size(headline, body),
                   align="C", line=TITLE_LINE)
    lines = contact_runs(contact, CONTACT_SIZE * body, sheet.width)
    if lines:
        sheet.space(HEADER_GAP * body)
    for runs in lines:
        sheet.para(runs, size=CONTACT_SIZE * body, align="C", line=LINE)


SAVED = {"profile": person().model_dump(), "headline": "Senior AI Platform Engineer",
         "summary": SUMMARY.replace("AI Engineer", "Senior AI Platform Engineer", 1),
         "skills": [{"category": "Languages", "skills": ["Python", "SQL"]}],
         "experience": [{"company_index": i, "job_title": "Engineer", "bullets": bullets}
                        for i, bullets in enumerate(BULLETS)]}  # a run saved before prompt v45: no specialties


def test_a_saved_run_without_specialties_prints_as_before():
    resume = Resume.model_validate(SAVED)
    assert resume.specialties == []
    for style in (design_style("Letter"), design_style("A4")):
        new, old = pdf_module._resume_page(style), pdf_module._resume_page(style)
        pdf_module.draw_header(new, resume.profile.name, resume.headline, resume.profile.contact, new.size,
                               specialties=resume.specialties)
        old_draw_header(old, resume.profile.name, resume.headline, resume.profile.contact, old.size)
        assert new._notes == old._notes and new.y == old.y
    letter = pdf_module._cover_sheet(resume, LETTER, "Letter", *pdf_module.COVER_STYLES[0])
    old = pdf_module.Sheet("Letter", pdf_module.COVER_MARGIN, pdf_module.COVER_STYLES[0][0], LINE, "", "")
    old_draw_header(old, resume.profile.name, resume.headline, resume.profile.contact, pdf_module.DESIGN_SIZE)
    assert letter._notes[:len(old._notes)] == old._notes
    doc = Document(io.BytesIO(resume_docx(resume, design_style("Letter"))))
    title = doc.paragraphs[1]
    assert [run.text for run in title.runs] == ["Senior AI Platform Engineer"]
    assert title.runs[0].font.size.pt == int(2 * pdf_module.headline_size(
        resume.headline, design_style("Letter").font_pt, docx_module._text_width(design_style("Letter"), 0.667))) / 2


# ------------------------------------------------------------------ the admin's edit
def test_an_edit_keeps_or_replaces_the_specialties(client):
    save_profile(client)
    run = tailor_request(client).json()
    assert run["status"] == "ok" and run["resume"]["specialties"]
    path = f"/api/runs/{run['run_id']}/resume"
    edited = client.put(path, json=edit_body(run)).json()  # no specialties sent: kept
    assert edited["resume"]["specialties"] == run["resume"]["specialties"]
    edited = client.put(path, json=edit_body(run, specialties=["Data Pipelines", "  "])).json()
    assert edited["resume"]["specialties"] == ["Data Pipelines"]  # kept as typed, empty ones dropped
    assert pdf_lines(client.get(f"/api/runs/{run['run_id']}/resume.pdf").content)[1] == (
        f"{run['resume']['headline']} | Data Pipelines")
    assert client.put(path, json=edit_body(run, specialties=[])).json()["resume"]["specialties"] == []


# ------------------------------------------------------------------ whole demo runs
AI_POST = ("Senior AI Engineer at Tailspin Toys. You will build LLM agents and retrieval pipelines in Python for our "
           "healthcare products, ship Machine Learning features on AWS with Docker and Kubernetes, write tests and set "
           "up CI/CD. Requirements: Python, Machine Learning, AWS, Kubernetes. 5+ years of experience.")


@pytest.mark.parametrize("jd", [SAMPLE_JD, AI_POST])
def test_a_demo_run_has_specialties_and_a_three_sentence_summary(router, db, jd):
    profile = person()
    result = asyncio.run(tailor.run_tailor(router, db, profile=profile, profile_id=None, jd=jd,
                                           model_id="demo-concise", save=False))
    resume = result.resume
    assert result.status == "ok" and result.pages == 1 and result.retries == 0, result.notes
    assert len(resume.specialties) == 4 and not any(n.startswith("Specialties:") for n in result.notes)  # v52
    sentences = ["".join(parts).strip() for parts in rules._summary_parts(resume.summary)]
    assert len(sentences) == 3 and 45 <= validate.word_count(resume.summary) <= 60, resume.summary
    assert rules.text_lines(resume, "Letter", result.style)[0] <= 4
    years = re.search(r"\d+\+ years", candidate_facts(profile)).group(0)
    assert sentences[0].startswith(f"{resume.headline} with {years} of experience building ")
    # since v52: the current job's lead result with the post's must-haves, then the job before's, with its reach
    assert sentences[1].startswith("Rebuilt the ") and sentences[2].startswith("Launched ")
    assert all(re.search(r"\bcutting\b.* from [\d.]+ to [\d.]+", sentence) for sentence in sentences[1:])  # results
    assert validate.ats_lint(resume, result.page_target, result.prompt_version) == []
    line = " | ".join([resume.headline, *resume.specialties])
    assert pdf_lines(render_resume_pdf(resume, result.style)[0])[1] == line
    if jd == AI_POST:
        assert resume.specialties[-1] == "Healthcare" and "healthcare" in sentences[0]  # the post's industry last
