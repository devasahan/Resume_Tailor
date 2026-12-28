"""A stronger summary and a fuller line under the name (prompt v52, the owner's choices), in Plan A and Plan B alike.

The summary stays 3 sentences of 45-60 words in at most 4 lines, in the past tense and with no pronouns, and follows
the owner's model in structure only: (1) the title and the total years, then, only when the post's main area started
later in the career, the years in that area (the facts' new "Years since" line), and the settings with the post's
standards in brackets; (2) the post's must-haves as hands-on work; (3) the strongest figure, then the post's other
areas as a short list. The line under the name holds the title and 4 short areas. Runs saved before keep their own
rules and print as they did. Every person, employer and figure here is invented."""
import asyncio
import io
import re
from datetime import date
from pathlib import Path

import pytest
from docx import Document
from pypdf import PdfReader

from app import prompts, schemas
from app.llm import fake_client
from app.llm.fake_client import FakeClient
from app.pipeline import facts, languages, page_fit, rules, tailor, validate
from app.pipeline.page_fit import design_style
from app.render import pdf as pdf_module
from app.render.docx import resume_docx
from app.render.pdf import MEDIUM, render_resume_pdf, resume_sheet, text_width
from app.schemas import (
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
from .test_checks_v38 import Rewrites

# These tests lay new runs out in layout 3 (the layout_three fixture): their texts and careers were written to fill, or
# overflow, the lines and pages of that design. The rules they check are the same in the new design (layout 4), whose
# own measures are checked in tests/test_new_design.py.
pytestmark = pytest.mark.usefixtures("layout_three")

TODAY = date(2026, 12, 13)
PRONOUNS = re.compile(r"\b(?:I|me|my|mine|we|us|our|you|your)\b", re.IGNORECASE)
# the invented career of the demo runs, most recent first: (employer, start, end, own title, own bullets)
CAREER = [
    ("Northwind Labs", "Mar 2022", "Present", "Senior Data Engineer",
     ["Built streaming pipelines in Python and Kafka for the finance team.",
      "Moved 120 reports to Snowflake and retired the old warehouse.",
      "Rebuilt the nightly billing jobs so finance closed the books two days sooner."]),
    ("Bluefin Commerce", "Jun 2019", "Feb 2022", "Data Engineer",
     ["Cut checkout errors from 52 to 9 a week.", "Wrote the order data services in Python for 300 stores."]),
    ("Contoso", "Jul 2016", "May 2019", "Data Analyst",
     ["Cleaned the sales data in SQL every week.", "Built weekly sales dashboards for the regional managers."]),
    ("Fabrikam", "Jan 2014", "Jun 2016", "Junior Analyst", ["Prepared monthly inventory reports for the stores."]),
    ("Tailspin Toys", "Jun 2012", "Dec 2013", "Analyst",
     ["Entered supplier orders and checked them against invoices."]),
    ("Tailspin University", "Sep 2010", "May 2012", "Research Assistant", ["Cleaned survey data for the lab."]),
]
DATA_POST = ("Senior Data Engineer at Fabrikam. You will build ETL pipelines with Python, SQL, Airflow and Spark on "
             "AWS and Snowflake for our healthcare and logistics clients, mentor engineers, and work with "
             "stakeholders. We use Agile, CI/CD and Docker. 5+ years of experience required.")


def taylor(jobs: int = 6) -> Profile:
    return Profile(
        name="Taylor Quinn",
        contact=Contact(email="taylor@example.com", phone="(555) 010-2030", location="Austin, TX"),
        companies=[Company(name=name, start=start, end=end, mode="Remote", job_title=title, bullets=list(bullets))
                   for name, start, end, title, bullets in CAREER[:jobs]],
        education=[Education(school="Tailspin University", degree="B.S.", field="Computer Science", end="2012")])


def jobs_of(spans: list[tuple[str, str, str]]) -> Profile:
    """A profile of (employer, start, end) jobs, most recent first."""
    return Profile(name="Taylor Quinn", companies=[Company(name=name, start=start, end=end)
                                                   for name, start, end in spans])


def section(text: str, name: str) -> str:
    """The rule of the system prompt that starts with 'NAME: ' on its own line, up to the blank line after it."""
    start = text.index(f"\n{name}: ") + 1
    return text[start:text.index("\n\n", start)]


def sentences_of(summary: str) -> list[str]:
    return ["".join(parts).strip() for parts in rules._summary_parts(summary)]


# ------------------------------------------------------------------ the prompt (v52, as v54 keeps it)
@pytest.mark.parametrize("metrics", ["estimate", "hints_only"])
@pytest.mark.parametrize("spelling", ["us", "eu"])
def test_the_prompt_is_v54_and_both_plans_share_the_new_summary_and_specialties(metrics, spelling):
    """v52's summary and specialties, as v54 keeps them (v53's own first sentence is pinned in
    tests/test_summary_opening.py; v54 names an industry after the title only when it is the job's own, pinned
    in tests/test_job_match.py)."""
    assert prompts.PROMPT_VERSION == "v57"
    plan_a, plan_b = (prompts.tailor_system(metrics, spelling, plan=plan) for plan in ("A", "B"))
    for name in ("SUMMARY", "SPECIALTIES"):
        assert section(plan_a, name) == section(plan_b, name)  # one text for both plans
    summary, specialties = section(plan_a, "SUMMARY"), section(plan_a, "SPECIALTIES")
    assert summary.startswith("SUMMARY: 3 sentences, 45-60 words (four lines at most), specific to this JD")
    for phrase in (
        # (1) the title, the total years, the years in the title's field only when it started later (prompt v56:
        # tests/test_full_lines.py), the settings
        "(1) the headline's title, word for word and in the same capitals (never a special title)",
        "the total years of experience EXACTLY as given in <candidate_facts>",
        "when the title's field (AI, Data, Backend and so on) started later in the career, the years in that field",
        'the figure of the "Years since" line of <candidate_facts> for the job where it started, exactly as written',
        ("when that job did the field's work from its start (its title or its bullets show it), as did every later "
         "job, and the figure is at least the years the JD asks for"),
        "(LLM work only from 2023)",
        ("the settings that match the JD and the job's own industry, when the candidate worked in them (never "
         "another industry), with the JD's standards or regulations that the candidate's work met in brackets where "
         "the bullets show them, never a certification name"),
        "if the facts say the years are unknown, do not state a number of years",
        # (2) the post's must-haves as hands-on work
        ("(2) the JD's core must-haves (for a special title, never its specialty: see COMMON TITLE) as hands-on "
         "work: the JD's main tools, platforms or methods that the candidate used (every day, or in production, when "
         "the bullets show it) and what was built with them"),
        "with the must-have phrases word for word inside the sentence",
        "a figure a bullet gives where it fits (repeat it exactly; never a new figure)",
        # (3) scale and reach, then the other areas
        ("(3) scale and reach: the strongest figure the bullets give for this JD (teams, users, releases or "
         "adoption), repeated exactly, with what changed"),
        "leading or mentoring when a bullet shows it and the JD asks for it",
        ("then the JD's other areas that the bullets show (never a special title's specialty), as a short list of 2-4 "
         "of their keywords in your own order, joined by your own words and ended by your own noun, never the JD's "
         "list as it stands"),
        # kept from v45-v51
        'never as a bare verb ("Build ...") that reads like an instruction',
        'Never a size alone ("for 4,812 patients a month"): say what got better.',
        "Never end on a phrase copied from the JD (a short list of its keywords ended by your own noun is fine).",
        "The summary never names a special title's specialty (see COMMON TITLE).",
        "Never praise the candidate or name qualities",
        'Never write a string of short fragments ("Builds X. Improves Y.")',
        "the PLAIN WORDS rule below applies to the summary too", "never reuse their wording",
        # replaced: the must-have tools inside the work, 5 at most in a sentence, never a bare list
        ("Name the JD's must-have tools inside what was built or done, at most 5 tools in one sentence and 10 in all, "
         'never as a bare list ("Skilled in Python, SQL, Airflow and Spark."): the SKILLS section lists the rest.'),
        'Use the usual resume voice with no pronouns (never "I", "my" or "we")',
    ):
        assert phrase in summary, phrase
    assert specialties == (  # 6 areas since prompt v56, the first 4 that pass printed (tests/test_full_lines.py)
        "SPECIALTIES: `specialties` holds 6 short areas, the most important first: the app prints the first 4 that "
        "pass its checks after the headline on the line under the name, as many as fit on one line (\"Senior Data "
        'Engineer | Data Platforms | Streaming Pipelines | Snowflake | Healthcare"). They are the areas this JD asks '
        "for most that the bullets show, in the JD's words, each one to three words: a skill area (\"Data Quality\"), "
        'a platform ("Google Cloud") or the job\'s own industry, only when it is the JD\'s domain and the candidate '
        'worked in it ("Healthcare" for a healthcare post), never another industry the candidate worked in. Never the '
        "title or its level, a special title's specialty (see COMMON TITLE), a quality (\"Leadership\"), a "
        "certification, or a tool no bullet shows.")
    # step 4 checks the summary by the new rule
    assert ("Rewrite the summary if it is over 3 sentences or 60 words, ends on a short last line, has a part after "
            "the title that does not back the title (see SUMMARY), praises the candidate, does not show the JD's "
            "core must-haves (never a special title's specialty) as hands-on work and the strongest figure the "
            "bullets give, lists tools as a bare list, more than 5 in one sentence or more than 10 in all, or reads "
            "as a string of short fragments.") in plan_a  # the short last line and the title, since prompt v56
    assert plan_a.index("\nHEADLINE: ") < plan_a.index("\nSPECIALTIES: ") < plan_a.index("\nSUMMARY: ")
    assert "{{" not in plan_a and "{{" not in plan_b


@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_v51_summary_and_specialties_texts_are_gone(plan):
    text = prompts.tailor_system("estimate", plan=plan)
    for old in ("2 or 3 short specialties", "each one to four words", "the JD's two most important areas",
                "besides the two areas, name only the one or two tools each result needs",
                "the current job's strongest result for this JD",
                "one more requirement of the JD that the bullets show",
                "praises the candidate, lists the skills, or reads as", "The results never name a special title's",
                '("At Northwind, built ..., cutting ...")', "LLM Agents & RAG | Healthcare"):
        assert old not in text, old
    revise = prompts.revise_user(SAMPLE_JD, taylor(3).companies, "", "", analysis=ANALYSIS, plan=[], draft="",
                                 problems="(none)", plan_mode=plan)
    assert ("- specialties: the complete new list (6 short areas, the most important first), or [] to keep the "
            "draft's.") in revise  # 6 since prompt v56
    assert "(2 or 3)" not in revise


def test_the_schema_asks_for_6_short_areas_in_the_draft_and_the_fix():
    """6 since prompt v56, the first 4 that pass printed (tests/test_full_lines.py)."""
    draft = schemas.TailoredSections.model_fields["specialties"].description
    fix = schemas.TailorRevision.model_fields["specialties"].description
    assert draft == ('6 short areas, the most important first; the first 4 that pass are printed after the headline '
                     '("Data Platforms", "Healthcare"), each one to three words')
    assert fix == "the complete new specialties (6 short areas, the most important first), or [] to keep the draft's"


EXAMPLE_ANALYSIS = JDAnalysis(target_role="Senior Data Engineer", general_role="Data Engineer", seniority="Senior",
                              domain="Logistics", must_have_skills=["Python", "SQL", "Airflow", "Snowflake", "dbt"],
                              nice_to_have_skills=[], keywords=["Python", "SQL", "Airflow", "Snowflake", "dbt"])


def example_resume(summary: str, specialties: list[str] | None = None) -> Resume:
    """Taylor's resume around the prompt's own examples: bullets that show every tool and figure they name."""
    return Resume(
        profile=taylor(3), headline="Senior Data Engineer", specialties=specialties or [], summary=summary,
        skills=[SkillGroup(category="Languages", skills=["Python", "SQL", "dbt"]),
                SkillGroup(category="Data", skills=["Airflow", "Snowflake", "Kafka", "Spark"])],
        experience=[
            ResumeExperience(company_index=0, job_title="Senior Data Engineer", bullets=[
                ("Built the claims pipelines in Python and SQL on Airflow for logistics and healthcare clients, "
                 "cutting failed nightly loads from 41 to 6 a week."),
                "Added dbt tests to every Snowflake load, catching 23 broken billing feeds before finance saw them.",
                "Rolled out shared pipelines to 14 product teams, ending manual setup for new streaming pipelines."]),
            ResumeExperience(company_index=1, job_title="Data Engineer", bullets=[
                "Moved the order data platforms to Snowflake, so reports stayed correct through the holiday peak."]),
            ResumeExperience(company_index=2, job_title="Data Analyst", bullets=[
                "Cleaned the sales data in SQL every week for the regional managers."])])


def test_the_summary_example_keeps_its_own_rule():
    """The three example sentences make one summary that the rule allows: 45-60 words in 3 sentences and at most 4
    lines, in the past tense with no pronouns, 5 tools at most in a sentence, the post's must-haves and a figure; and
    the app's own checks find nothing in it."""
    rule = section(prompts.tailor_system("estimate"), "SUMMARY")
    examples = re.findall(r'\(for example: "([^"]+)"\)', rule)
    assert len(examples) == 3
    summary = " ".join(examples)
    assert examples[0] == ("Senior Data Engineer with 9+ years of experience and 5+ years building data platforms for "
                           "healthcare companies (HIPAA).")  # one industry, the job's own (prompt v54)
    # what changed is said in plain words, never as a round result with no base ('halving setup time') that no figure
    # check can see
    assert examples[2] == ("Rolled out shared pipelines to 14 product teams, ending manual setup, and troubleshot "
                           "failures across ingestion, billing and reporting jobs.")
    assert "halving" not in rule
    assert 45 <= validate.word_count(summary) <= 60 and len(sentences_of(summary)) == 3
    assert not PRONOUNS.search(summary) and rules.self_praise(summary) == []
    assert all(rules._past_verb_opens(sentence) for sentence in examples[1:])  # 'Built ...', 'Rolled out ...'
    resume = example_resume(summary)
    assert rules.summary_tense(resume.model_copy(deep=True)) == []  # nothing to put in the past tense
    assert rules.summary_skill_list(resume) == [] and rules.summary_strength(resume, EXAMPLE_ANALYSIS) is None
    assert validate.has_figure(examples[2])  # the strongest figure, with what changed
    for paper in ("Letter", "A4"):
        assert rules.text_lines(resume, paper)[0] <= rules.MAX_SUMMARY_LINES == 4
    assert validate.dash_problems(resume, None) == [] and validate.plain_word_problems(resume) == []


def test_the_specialties_example_keeps_its_own_rule():
    """The line the rule shows: the title and 4 areas of one to three words, which the app keeps when the summary or a
    bullet shows them, and which fit on one line on Letter and on A4."""
    rule = section(prompts.tailor_system("estimate"), "SPECIALTIES")
    line = re.search(r'\("([^"|]+(?: \| [^"|]+)+)"\)', rule).group(1)
    title, *areas = line.split(" | ")
    assert title == "Senior Data Engineer" and len(areas) == rules.MAX_SPECIALTIES == 4
    assert all(1 <= sum(1 for word in area.split() if rules._SPECIALTY_WORD.search(word)) <= 3 for area in areas)
    summary = ("Senior Data Engineer with 9+ years of experience and 5+ years building data platforms for logistics "
               "and healthcare companies. Built Python and SQL pipelines on Airflow and Snowflake in production, "
               "cutting failed nightly loads from 41 to 6 a week. Rolled out shared pipelines to 14 product teams, "
               "halving setup time.")
    resume = example_resume(summary, areas)
    assert rules.clean_specialties(resume) == [] and resume.specialties == areas
    for paper in ("Letter", "A4"):
        sheet = pdf_module._resume_page(design_style(paper))
        runs, _size = pdf_module.title_line(title, areas, sheet.size, sheet.width)
        assert "".join(run.text for run in runs) == line  # all 4 fit


# ------------------------------------------------------------------ the facts: the years since each job started
THREE = [("Northwind Labs", "Mar 2023", "Present"), ("Bluefin Commerce", "Jun 2020", "Feb 2023"),
         ("Contoso", "Jul 2018", "May 2020")]
TOTAL = "Total professional experience: {} (computed from the employment dates; use exactly this figure)."


def since(*items: str) -> str:
    return f"{facts.SINCE_HEAD}: {', '.join(items)}. {facts.SINCE_USE}"


def test_the_facts_keep_their_first_line_and_add_the_years_since_each_job():
    """The first line stays exactly as it was (the demo letter and other readers parse it); the second gives the years
    since each job started, counting that job and every later one: 8+ years in all, 3+ since Northwind Labs and 6+
    since Bluefin Commerce (since Contoso is the total, so it is not listed)."""
    text = facts.candidate_facts(jobs_of(THREE), TODAY)
    first, second = text.split("\n")
    assert first == TOTAL.format("8+ years")
    assert second == since("3+ years since Northwind Labs (Mar 2023)", "6+ years since Bluefin Commerce (Jun 2020)")
    assert facts.SINCE_HEAD == "Years since a job started, counting that job and every later one"
    assert facts.SINCE_USE == (  # the years in the field of the headline's title since prompt v56
        "Use one only as the years in the field of the headline's title (such as AI or Data), exactly as written, and "
        "only when that field started later in the career, that job did the field's work from its start and every "
        "later job did too, and the figure is at least the years the job post asks for; otherwise state no years in "
        "that field.")
    assert facts.since_years(jobs_of(THREE).companies, TODAY) == [(0, "3+ years"), (1, "6+ years")]
    assert [facts.years_since(jobs_of(THREE).companies, index, TODAY) for index in range(3)] == [
        "3+ years", "6+ years", "8+ years"]
    assert fake_client.FACTS_YEARS.search(text).group(1) == "8"  # the demo letter reads the total, as before


def test_overlapping_jobs_count_once_and_a_gap_never_counts():
    """Months worked at two jobs at once count once (Bluefin Commerce, then Northwind Labs from Jan 2022: 6+ years
    since Bluefin Commerce, never 7+), and a year without a job never counts (9+ years since Bluefin Commerce, though
    Jan 2017 was 10 years ago)."""
    overlap = jobs_of([("Northwind Labs", "Jan 2022", "Present"), ("Bluefin Commerce", "Jun 2020", "Jun 2022"),
                       ("Contoso", "Jan 2015", "Dec 2019")])
    assert facts.candidate_facts(overlap, TODAY).split("\n") == [
        TOTAL.format("11+ years"),
        since("5+ years since Northwind Labs (Jan 2022)", "6+ years since Bluefin Commerce (Jun 2020)")]
    gap = jobs_of([("Northwind Labs", "Jan 2021", "Present"), ("Bluefin Commerce", "Jan 2017", "Dec 2019"),
                   ("Contoso", "Jan 2012", "Dec 2016")])
    assert facts.candidate_facts(gap, TODAY).split("\n") == [
        TOTAL.format("14+ years"),
        since("6+ years since Northwind Labs (Jan 2021)", "9+ years since Bluefin Commerce (Jan 2017)")]


def test_an_older_job_that_ends_later_never_counts_after_a_later_job_started():
    """A contract at Bluefin Commerce inside a long analyst job at Contoso: the years since Bluefin Commerce count
    Bluefin Commerce and Northwind Labs only (5+), never Contoso's months after Jan 2019 (8+), as the line says."""
    inside = jobs_of([("Northwind Labs", "Jan 2023", "Present"), ("Bluefin Commerce", "Jan 2019", "Dec 2019"),
                      ("Contoso", "Jan 2015", "Dec 2022")])
    assert facts.candidate_facts(inside, TODAY).split("\n") == [
        TOTAL.format("12+ years"),
        since("4+ years since Northwind Labs (Jan 2023)", "5+ years since Bluefin Commerce (Jan 2019)")]


@pytest.mark.parametrize("spans,total,listed", [
    # a job whose start cannot be read gives no figure; the others still do
    ([("Northwind Labs", "Mar 2023", "Present"), ("Bluefin Commerce", "", "Feb 2023"),
      ("Contoso", "Jul 2018", "May 2020")], "5+ years", ["3+ years since Northwind Labs (Mar 2023)"]),
    # no date can be read, or under a year in all: the total is unknown, and nothing is listed
    ([("Northwind Labs", "", ""), ("Bluefin Commerce", "soon", "")], None, []),
    ([("Northwind Labs", "Jun 2026", "Present")], None, []),
    # a single job, or only the current job's dates read: its years are the total
    ([("Northwind Labs", "Jul 2018", "Present")], "8+ years", []),
    ([("Northwind Labs", "Mar 2023", "Present"), ("Bluefin Commerce", "", ""), ("Contoso", "2019?", "")],
     "3+ years", []),
    # under a year since the newest job started: never listed
    ([("Northwind Labs", "Sep 2026", "Present"), ("Bluefin Commerce", "Jan 2020", "Aug 2026")], "7+ years", []),
])
def test_unknown_dates_a_single_job_and_a_current_job_alone(spans, total, listed):
    expected = [TOTAL.format(total) if total else facts.UNKNOWN_YEARS] + ([since(*listed)] if listed else [])
    assert facts.candidate_facts(jobs_of(spans), TODAY).split("\n") == expected


def test_two_jobs_that_start_the_same_month_or_give_the_same_years_are_listed_once():
    """Each figure is listed once: for two jobs that started the same month, the one listed first; for two that give
    the same years, the one that started later (it asks the fewest jobs to have done the area's work)."""
    same_month = jobs_of([("Northwind Labs", "Mar 2021", "Present"), ("Fabrikam", "Mar 2021", "Dec 2022"),
                          ("Contoso", "Jan 2015", "Dec 2020")])
    assert facts.candidate_facts(same_month, TODAY).split("\n")[1] == since("5+ years since Northwind Labs (Mar 2021)")
    same_years = jobs_of([("Northwind Labs", "Jan 2021", "Present"), ("Bluefin Commerce", "Jul 2020", "Dec 2020"),
                          ("Contoso", "Jan 2014", "Jun 2020")])
    assert facts.candidate_facts(same_years, TODAY).split("\n") == [
        TOTAL.format("13+ years"), since("6+ years since Northwind Labs (Jan 2021)")]


def test_an_employers_angle_brackets_never_open_a_block():
    text = facts.candidate_facts(jobs_of([("Northwind <Labs>", "Mar 2023", "Present"), *THREE[1:]]), TODAY)
    assert "3+ years since Northwind ‹Labs› (Mar 2023)" in text and "<" not in text


# ------------------------------------------------------------------ the facts' readers
FACTS = facts.candidate_facts(jobs_of(THREE), TODAY)  # 8+ years; 3+ since Northwind Labs, 6+ since Bluefin Commerce
LISTED = ("Senior Data Engineer with 8+ years of experience and 6+ years building data platforms for logistics and "
          "healthcare companies. Built Python and SQL pipelines on Airflow and Snowflake in production for the "
          "billing and claims teams.")


def three_jobs_resume(summary: str) -> Resume:
    resume = example_resume(summary)
    resume.profile = jobs_of(THREE)
    resume.experience = [ResumeExperience(company_index=i, job_title=title, bullets=[
        "Built Python and SQL pipelines on Airflow and Snowflake for the billing and claims teams."])
        for i, title in enumerate(["Senior Data Engineer", "Data Engineer", "Data Analyst"])]
    return resume


def summary_estimates(resume: Resume, allowed: str) -> list[str]:
    return [flag.reason for flag in validate.claim_flags(resume, DATA_POST, allowed)
            if flag.section == "summary" and flag.level == "verify"]


def test_a_listed_area_years_figure_is_accepted_and_an_unlisted_one_is_flagged():
    """The facts are what the checks accept figures from: '6+ years' building data platforms is listed (since
    Bluefin Commerce), so it is the person's own; '7+ years' is not, so it is marked as an estimate. A run saved
    before v52 kept only the first line: there the same '6+ years' is marked."""
    assert summary_estimates(three_jobs_resume(LISTED), f"\n{FACTS}") == []
    wrong = LISTED.replace("6+ years", "7+ years")
    assert summary_estimates(three_jobs_resume(wrong), f"\n{FACTS}") == [
        "'7+' is an estimate, not a number you gave. Replace it with your real figure or remove it."]
    first_line = FACTS.split("\n")[0]
    assert summary_estimates(three_jobs_resume(LISTED), f"\n{first_line}") == [
        "'6+' is an estimate, not a number you gave. Replace it with your real figure or remove it."]


def test_the_years_in_the_area_are_marked_for_the_person_to_confirm():
    """The facts give '6+ years since Bluefin Commerce', but only the person knows whether that work began there, at
    that job's start, and went on in every later job: the summary that gives it is marked for them (never as an
    estimate); a summary with the total years alone is not."""
    def notes(summary: str) -> list[tuple[str, str]]:
        return [(f.level, f.reason) for f in validate.claim_flags(three_jobs_resume(summary), DATA_POST, f"\n{FACTS}")
                if f.section == "summary"]

    assert notes(LISTED) == [("info", ("'6+ years' counts your time at Bluefin Commerce (Jun 2020) and every job "
                                       "after it. Keep it only if you did this work there from the start and in every "
                                       'job since. If not, remove it and write "now" before what you build.'))]
    assert notes(LISTED.replace(" and 6+ years", "")) == []
    assert validate.listed_years(f"\n{FACTS}") == {"3": "Northwind Labs (Mar 2023)", "6": "Bluefin Commerce (Jun 2020)"}
    braces = facts.candidate_facts(jobs_of([("Northwind Labs", "Mar 2023", "Present"),
                                            ("Bluefin (Europe)", "Jun 2020", "Feb 2023"), THREE[2]]), TODAY)
    assert validate.listed_years(braces) == {"3": "Northwind Labs (Mar 2023)", "6": "Bluefin (Europe) (Jun 2020)"}


def test_a_listed_figure_is_the_persons_own_only_as_the_years_it_names():
    """'6+ years' and '3+ years' are listed, but a bullet's '6' and '3', a letter's '6 teams' and a round '10' are still
    estimates: the 'Years since' line backs only the years it names, never a bullet's count, its start years or the
    digits of an employer's name."""
    resume = three_jobs_resume(LISTED)
    resume.experience[0].bullets = [("Cut the release checklist from 6 to 3 steps for 10 squads with Airflow checks "
                                     "on every Snowflake load.")]
    flags = [(f.section, f.reason) for f in validate.claim_flags(resume, DATA_POST, f"\n{FACTS}")
             if f.level == "verify"]
    assert flags == [("experience:0", ("'6', '3' and '10' are estimates, not numbers you gave. Replace them with "
                                       "your real figures or remove them."))]
    assert validate.figure_style_problems(resume, f"\n{FACTS}") == ["10"]
    letter = CoverLetter(greeting="Dear Hiring Manager,", closing="Sincerely,", paragraphs=[
        "I have built data platforms for 6+ years.", "At Northwind Labs I led 6 teams."])
    assert [flag.text for flag in validate.cover_flags(letter, f"\n{FACTS}")] == ["At Northwind Labs I led 6 teams."]
    named = facts.candidate_facts(jobs_of([("Northwind 360", "Mar 2023", "Present"), *THREE[1:]]), TODAY)
    assert "3+ years since Northwind 360 (Mar 2023)" in named
    assert validate.figure_style_problems(three_jobs_resume("Built 360 dashboards."), f"\n{named}") == ["360"]
    # a listed round '10+' is theirs only as the years: a bullet's round '10' is still a guess and an estimate
    long = facts.candidate_facts(jobs_of([("Northwind Labs", "Jun 2016", "Present"),
                                          ("Contoso", "Jan 2010", "May 2016")]), TODAY)
    assert "10+ years since Northwind Labs (Jun 2016)" in long
    resume = three_jobs_resume("Senior Data Engineer with 17+ years of experience and 10+ years building data "
                               "platforms for logistics companies.")
    resume.experience[0].bullets = ["Rolled out the Airflow checks to 10 squads, cutting failed loads from 41 to 7."]
    assert validate.figure_style_problems(resume, f"\n{long}") == ["10"]
    assert [(f.section, f.reason) for f in validate.claim_flags(resume, DATA_POST, f"\n{long}")
            if f.level == "verify"] == [("experience:0", ("'10', '41' and '7' are estimates, not numbers you "
                                                          "gave. Replace them with your real figures or remove them."))]


def test_an_employers_name_in_the_years_since_line_never_backs_a_skill():
    """The 'Years since' line names each employer: a related skill that is also in an employer's name ('Spark' of
    'Northwind Spark') is still marked as added, as it is with the facts' first line alone."""
    named = facts.candidate_facts(jobs_of([("Northwind Spark", "Mar 2023", "Present"), *THREE[1:]]), TODAY)
    assert "3+ years since Northwind Spark (Mar 2023)" in named
    resume = three_jobs_resume(LISTED)
    resume.skills = [SkillGroup(category="Data", skills=["Airflow", "Spark", "Tableau"])]

    def added(allowed: str) -> list[str]:
        return [f.text for f in validate.claim_flags(resume, "Senior Data Engineer with Airflow.", allowed)
                if f.section == "skills"]

    assert added(f"\n{named}") == added(f"\n{named.splitlines()[0]}") == ["Spark", "Tableau"]


def test_a_round_area_figure_the_facts_list_is_never_a_round_guess():
    """'10+ years' is round, so a figure of that shape the person never gave is named as a round guess; listed in the
    facts, it is theirs."""
    long = jobs_of([("Northwind Labs", "Jun 2016", "Present"), ("Contoso", "Jan 2010", "May 2016")])
    text = facts.candidate_facts(long, TODAY)
    assert text.split("\n")[1] == since("10+ years since Northwind Labs (Jun 2016)")
    resume = three_jobs_resume("Senior Data Engineer with 16+ years of experience and 10+ years building data "
                               "platforms for logistics companies.")
    assert validate.figure_style_problems(resume, f"\n{text}") == []
    assert validate.figure_style_problems(resume, "") == ["10+"]


def test_a_saved_run_is_checked_by_its_own_facts():
    """run_checks reads the run's saved facts: a v52 run's 'Years since' line makes the area figure the person's own;
    a v51 run saved only the first line, so the same figure is marked there, as it would have been then."""
    def checked(version: str, saved: str) -> list[str]:
        result = TailorResult(requested_model="demo-concise", resume=three_jobs_resume(LISTED), analysis=ANALYSIS,
                              jd=DATA_POST, prompt_version=version, facts=saved, metrics_mode="estimate",
                              spelling="us", page_target=1, style=design_style("Letter"))
        tailor.run_checks(result, DATA_POST)
        return [flag.reason for flag in result.flags if flag.section == "summary" and flag.level == "verify"]

    assert checked("v52", FACTS) == []
    assert checked("v51", FACTS.split("\n")[0]) == [
        "'6+' is an estimate, not a number you gave. Replace it with your real figure or remove it."]


def test_the_letter_reads_the_same_facts_and_its_figures_accept_the_listed_years():
    """The cover letter is written from the same facts (both lines, so a letter that repeats the summary's '6+ years
    building data platforms' says it as the person's own); the demo letter gives the total, as before."""
    resume = three_jobs_resume(LISTED)
    text = prompts.cover_user(DATA_POST, resume, ANALYSIS, "Fabrikam", "", "", FACTS)
    assert f"<candidate_facts>\n{FACTS}\n</candidate_facts>" in text and facts.SINCE_HEAD in text
    said = CoverLetter(greeting="Dear Hiring Manager,", closing="Sincerely,", paragraphs=[
        "Your Senior Data Engineer role is about reliable pipelines, and I have built data platforms for 6+ years."])
    assert validate.cover_flags(said, f"\n{FACTS}") == []
    said.paragraphs[0] = said.paragraphs[0].replace("6+", "7+")
    assert [flag.reason for flag in validate.cover_flags(said, f"\n{FACTS}")] == [
        "Contains '7+', which is not in your hints. Only keep figures you can back up."]


# ------------------------------------------------------------------ the specialties: 4 since v52
FOUR = ["Data Platforms", "Streaming Pipelines", "Snowflake", "Healthcare"]
FOUR_SUMMARY = ("Senior Data Engineer with 8+ years of experience building data platforms and streaming pipelines for "
                "healthcare and logistics companies. Built Python and SQL pipelines on Airflow and Snowflake in "
                "production, cutting failed nightly loads from 41 to 6 a week. Rolled out shared pipelines to 14 "
                "product teams, halving setup time.")


@pytest.mark.parametrize("version", [None, "v52", "v53"])
def test_four_specialties_stay_for_a_new_run(version):
    resume = example_resume(FOUR_SUMMARY, [*FOUR, "Airflow"])  # a fifth, shown too
    notes = rules.clean_specialties(resume, (), "", version)
    assert resume.specialties == FOUR
    assert notes == ["Specialties: left out 'Airflow' (only 4 are kept)."]
    assert pdf_module.MAX_SPECIALTIES == rules.MAX_SPECIALTIES == 4 and rules.SPECIALTIES_V45 == 3


@pytest.mark.parametrize("version", ["v51", "v45", ""])
def test_a_run_made_before_v52_keeps_three(version):
    resume = example_resume(FOUR_SUMMARY, FOUR)
    assert rules.clean_specialties(resume, (), "", version) == ["Specialties: left out 'Healthcare' (only 3 are kept)."]
    assert resume.specialties == FOUR[:3]


def lines_of(pdf: bytes) -> list[str]:
    return [" ".join(line.split()) for line in PdfReader(io.BytesIO(pdf)).pages[0].extract_text().splitlines()]


WIDE = ["Retrieval & Ranking", "Vertex AI Pipelines", "Revenue Cycle Data", "Healthcare Insurance"]


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_the_title_line_shows_four_when_they_fit_and_drops_the_last_when_not(paper):
    style = design_style(paper)
    sheet = pdf_module._resume_page(style)
    resume = example_resume(FOUR_SUMMARY, FOUR)
    full = " | ".join([resume.headline, *FOUR])
    assert lines_of(render_resume_pdf(resume, style)[0])[1] == full  # all 4
    assert [p.text for p in Document(io.BytesIO(resume_docx(resume, style))).paragraphs][1] == full
    resume = example_resume(FOUR_SUMMARY, WIDE)
    resume.headline = "Senior AI Platform Engineer"
    full, kept = " | ".join([resume.headline, *WIDE]), " | ".join([resume.headline, *WIDE[:3]])
    assert text_width(kept, MEDIUM, sheet.size) <= sheet.width < text_width(full, MEDIUM, sheet.size)
    assert lines_of(render_resume_pdf(resume, style)[0])[1] == kept  # the 4th goes: one line, never two
    assert [p.text for p in Document(io.BytesIO(resume_docx(resume, style))).paragraphs][1] == kept


@pytest.mark.parametrize("paper", ["Letter", "A4"])
@pytest.mark.parametrize("specialties", [[], ["Healthcare"], ["LLM Agents & RAG", "Healthcare"],
                                         ["Retrieval & Ranking Systems", "Google Cloud & Vertex AI",
                                          "Revenue Cycle Healthcare"], FOUR[:3]])
def test_three_or_fewer_specialties_print_exactly_as_before(monkeypatch, paper, specialties):
    """A run made before v52 has at most 3 specialties (clean_specialties kept 3), so the title line, the page and the
    Word file are drawn exactly as with the old limit of 3."""
    style = design_style(paper)
    resume = example_resume(FOUR_SUMMARY, specialties)
    resume.headline = "Senior AI Platform Engineer"

    def drawn() -> tuple:
        sheet = resume_sheet(resume, style)
        doc = Document(io.BytesIO(resume_docx(resume, style)))
        title = [(run.text, run.font.size.pt) for run in doc.paragraphs[1].runs]
        line = pdf_module.title_line(resume.headline, specialties, sheet.size, sheet.width)
        return sheet._notes, title, [(run.text, run.weight, run.color) for run in line[0]], line[1]

    new = drawn()
    monkeypatch.setattr(pdf_module, "MAX_SPECIALTIES", 3)  # the limit before v52
    assert drawn() == new


# ------------------------------------------------------------------ the summary's tools: 10 in all, 5 a sentence
TOOL_ROWS = [SkillGroup(category="Languages", skills=["Python", "SQL", "dbt"]),
             SkillGroup(category="Data", skills=["Airflow", "Snowflake", "Kafka", "Spark", "AWS", "Docker", "Terraform",
                                                 "Kubernetes", "Tableau"])]
OPENING = "Senior Data Engineer with 8+ years of experience building data platforms for logistics companies."
FIVE = OPENING + (" Built Python, SQL and Airflow pipelines on Snowflake with dbt tests, cutting failed nightly loads "
                  "from 41 to 6 a week. Rolled out shared pipelines to 14 product teams, halving setup time.")
SIX = FIVE.replace("Python, SQL and Airflow", "Python, SQL, Spark and Airflow")
TEN = FIVE.replace("halving setup time.", "halving setup time, and troubleshot Kafka, AWS, Docker, Terraform and "
                   "Kubernetes jobs.")
ELEVEN = TEN.replace("Kubernetes jobs", "Kubernetes and Tableau jobs")


TEN_NAMED = ["Python", "SQL", "dbt", "Airflow", "Snowflake", "Kafka", "AWS", "Docker", "Terraform", "Kubernetes"]


@pytest.mark.parametrize("summary,new,old", [
    (FIVE, [], ["Python", "SQL", "dbt", "Airflow", "Snowflake"]),  # 5 in a sentence: allowed since v52, a list before
    (SIX, ["Python", "SQL", "dbt", "Airflow", "Snowflake", "Spark"],  # 6 in a sentence: a list for both
     ["Python", "SQL", "dbt", "Airflow", "Snowflake", "Spark"]),
    (TEN, [], TEN_NAMED),  # 5 and 5: 10 in all is allowed since v52; over 6 was a list before
    (ELEVEN, [*TEN_NAMED, "Tableau"], [*TEN_NAMED, "Tableau"]),  # over 10 in all: a list for both
])
def test_the_summary_may_name_5_tools_in_a_sentence_and_10_in_all_since_v52(summary, new, old):
    resume = example_resume(summary)
    resume.skills = TOOL_ROWS
    assert rules.summary_skill_list(resume) == rules.summary_skill_list(resume, "v52") == new
    assert rules.summary_skill_list(resume, "v51") == rules.summary_skill_list(resume, "v45") == old
    assert (rules.MAX_SUMMARY_SKILLS, rules.MAX_SENTENCE_SKILLS) == (10, 5)
    assert (rules.SUMMARY_SKILLS_V45, rules.SENTENCE_SKILLS_V45) == (6, 3)


# ------------------------------------------------------------------ the new soft check: must-haves and a figure
ANALYSIS = JDAnalysis(target_role="Senior Data Engineer", general_role="Data Engineer", seniority="Senior",
                      domain="Logistics",
                      must_have_skills=["Python", "SQL", "Airflow", "Snowflake", "dbt", "Kubernetes"],
                      nice_to_have_skills=[], keywords=["Python", "SQL", "Airflow", "Snowflake", "dbt"])
STRONG = FOUR_SUMMARY  # Python, SQL, Airflow and Snowflake as hands-on work, and two figures
TWO = (OPENING + " Built Python and SQL reports in production, cutting failed nightly loads from 41 to 6 a week. "
       "Rolled out shared pipelines to 14 product teams, halving setup time.")
NO_FIGURE = (OPENING + " Built Python, SQL and Airflow pipelines on Snowflake in production with dbt tests. Rolled out "
             "shared pipelines to every product team, so new feeds no longer waited on the data team.")


def test_the_soft_check_asks_for_3_must_haves_and_a_figure_since_v52():
    """Since v52 the summary names at least 3 of the post's must-haves that the bullets show (Kubernetes is not shown,
    so it is never asked for), and a figure when the bullets give some; the years of experience are no such figure.
    A run made before keeps its own rule."""
    assert rules.MIN_SUMMARY_MUST_HAVES == 3
    assert rules.summary_strength(example_resume(STRONG), ANALYSIS) is None
    assert rules.summary_strength(example_resume(TWO), ANALYSIS) == (["Python", "SQL"], ["Airflow", "Snowflake", "dbt"],
                                                                     False)
    assert rules.summary_strength(example_resume(NO_FIGURE), ANALYSIS) == (
        ["Python", "SQL", "Airflow", "Snowflake", "dbt"], [], True)
    assert validate.has_figure(OPENING)  # '8+ years': a figure, but not a result
    for version in ("v51", "v45"):
        assert rules.summary_strength(example_resume(TWO), ANALYSIS, version) is None
        assert rules.summary_strength(example_resume(NO_FIGURE), ANALYSIS, version) is None
    assert rules.summary_strength(example_resume(TWO), ANALYSIS, "v52") is not None


def test_a_result_counted_in_years_is_a_figure():
    """Only the years the facts give ('8+ years') are no result: a bullet's '15 years of billing records', repeated in
    the summary, is the figure the soft check asks for."""
    resume = example_resume(OPENING + " Built Python, SQL and Airflow checks on every Snowflake load in production. "
                                      "Moved 15 years of billing records to Snowflake without a lost row.")
    resume.experience[0].bullets[0] = ("Moved 15 years of billing records to Snowflake with Python, SQL and Airflow "
                                       "checks, so finance kept every invoice.")
    resume.experience[0].bullets[1:] = []
    assert rules.summary_strength(resume, ANALYSIS) is None


def test_the_soft_check_asks_for_every_must_have_the_bullets_show_when_fewer_than_3():
    resume = example_resume(TWO)
    for exp in resume.experience:  # the bullets show only Python and SQL of the must-haves, and no figure
        exp.bullets = ["Built Python and SQL reports for the billing team, so finance closed each month on time."]
    assert rules.summary_strength(resume, ANALYSIS) is None  # it names both; and no bullet gives a figure to repeat
    resume.summary = OPENING + (" Built Python reports in production for the billing team. Rolled out shared "
                                "pipelines to every product team, so new feeds no longer waited.")
    assert rules.summary_strength(resume, ANALYSIS) == (["Python"], ["SQL"], False)


def test_the_soft_check_never_asks_for_a_special_titles_specialty():
    """For a 'Senior Voice AI Engineer' post, voice work belongs only in the bullets (COMMON TITLE): a summary that
    names the other must-haves the bullets show is strong enough."""
    special = JDAnalysis(target_role="Senior Voice AI Engineer", general_role="AI Engineer", seniority="Senior",
                         domain="Healthcare", must_have_skills=["Python", "voice agents", "RAG"],
                         nice_to_have_skills=[], keywords=["Python", "voice agents", "RAG"])
    resume = example_resume("Senior AI Engineer with 8+ years of experience building LLM systems for healthcare "
                            "companies. Built Python and RAG services in production, cutting wrong answers from 41 to "
                            "6 a week. Rolled out the assistant to 14 clinics, halving call wait times.")
    resume.headline = "Senior AI Engineer"
    resume.experience[0].bullets = [
        "Built voice agents in Python with RAG over 2,140 call scripts, cutting wrong answers from 41 to 6 a week."]
    assert rules.summary_strength(resume, special) is None


class WeakSummary(Rewrites):
    """The demo with its summary rewritten to name none of the post's must-haves and no figure (and, with `weak`, two
    bullets that open with a weak verb, so a fix round is asked anyway)."""

    def __init__(self, inner, weak: bool):
        def change(sections):
            sections["summary"] = (
                f"{sections['headline']} with 10+ years of experience building data systems for product and operations "
                "teams. Built the reporting jobs behind the finance group's month end, so managers stopped waiting "
                "on weekly exports. Rolled out shared reporting to every regional office, so new teams could start "
                "without help.")
            if weak:
                jobs = sections["experience"]
                jobs[1]["bullets"][1] = ("Used Airflow and SQL to load the nightly finance reports, giving product "
                                         "teams fresh numbers before each stand-up.")
                jobs[2]["bullets"][1] = ("Supported the analysts with Spark jobs that refreshed the shared dashboards, "
                                         "cutting manual exports for finance.")
        super().__init__(inner, change)


@pytest.mark.parametrize("weak", [False, True])
def test_the_soft_check_joins_the_rewrite_pass_only_with_other_fixes(router, db, registry, weak):
    client = WeakSummary(FakeClient(registry.get("demo-concise")), weak)
    router.overrides["demo-concise"] = client
    result = asyncio.run(tailor.run_tailor(router, db, profile=taylor(3), profile_id=None, jd=SAMPLE_JD,
                                           model_id="demo-concise", save=False, time_limit=0))
    assert result.status == "ok", result.error
    asked = client.fix_round()
    if not weak:  # on its own it asks for no paid call
        assert result.retries == 0 and asked == ""
        return
    found = re.search(r"The summary names none of the job post's must-haves that the bullets show and gives no figure, "
                      r"though the bullets give some\. Rewrite it as the SUMMARY rule asks, in 3 sentences of 45-60 "
                      r"words \(4 lines at most\): the second shows the post's must-haves word for word as hands-on "
                      r"work \(for example ([^)]*)\); the third repeats the strongest figure a bullet gives, exactly, "
                      r"with what changed\.", asked)
    assert found and all(term in result.analysis.must_have_skills for term in found.group(1).split(", ")), asked
    assert result.retries == 1 and "open with a weak verb" in asked


def test_the_soft_checks_words_for_a_summary_with_one_must_have():
    named, more = ["Python"], ["SQL", "Airflow", "Snowflake"]
    assert tailor.summary_strength_fix(named, more, False) == (
        "The summary names only 1 of the job post's must-haves that the bullets show (Python). Rewrite it as the "
        "SUMMARY rule asks, in 3 sentences of 45-60 words (4 lines at most): the second shows the post's must-haves "
        "word for word as hands-on work (for example SQL, Airflow, Snowflake); the third repeats the strongest figure "
        "a bullet gives, exactly, with what changed.")
    assert tailor.summary_strength_fix(["Python", "SQL", "Airflow"], [], True) == (
        "The summary gives no figure, though the bullets give some. Rewrite it as the SUMMARY rule asks, in 3 "
        "sentences of 45-60 words (4 lines at most): the second shows the post's must-haves word for word as hands-on "
        "work; the third repeats the strongest figure a bullet gives, exactly, with what changed.")


FIVE_LINES = ("Senior Data Engineer with 10+ years of experience building ETL pipelines and Airflow workflows for "
              "product and operations organizations in logistics, retail and healthcare. Built ETL pipelines in Python "
              "with SQL and Spark for 38 internal teams, cutting failed nightly runs from 101 to 83 a month. Launched "
              "self-service reporting for 12.4K active users, cutting answer times from 62 to 49 hours, and fixed "
              "failures across AWS, Snowflake and Docker systems for the finance and claims teams.")


def test_the_rewrite_pass_texts_describe_the_new_summary(router, db, registry):
    """A summary over its 4 lines is asked back in the new 3 sentences, and one that lists the skills is told the new
    limit (here 6 in one sentence, with two weak openings so a fix round is asked anyway)."""
    def change(sections):
        sections["summary"] = FIVE_LINES.replace("ETL pipelines in Python with SQL and Spark",
                                                 "ETL pipelines in Python with SQL, Spark, Airflow, Docker and AWS")
        jobs = sections["experience"]
        jobs[1]["bullets"][1] = ("Used Airflow and SQL to load the nightly finance reports, giving product teams fresh "
                                 "numbers before each stand-up.")
        jobs[2]["bullets"][1] = ("Supported the analysts with Spark jobs that refreshed the shared dashboards, cutting "
                                 "manual exports for finance.")

    client = Rewrites(FakeClient(registry.get("demo-concise")), change)
    router.overrides["demo-concise"] = client
    result = asyncio.run(tailor.run_tailor(router, db, profile=taylor(3), profile_id=None, jd=SAMPLE_JD,
                                           model_id="demo-concise", save=False, time_limit=0))
    assert result.status == "ok" and result.retries == 1, result.error
    asked = client.fix_round()
    assert re.search(r"The summary takes \d lines: it has \d+ words; cut it to about \d+ words on three full lines "
                     r"\(about \d+-\d+ characters\), in 3 sentences: the role "
                     r"with its years and what the candidate builds \(an industry only when it is the job's own or "
                     r"the JD asks for it\), the post's must-haves as hands-on work, and the strongest figure with the "
                     r"post's other areas \(SUMMARY rule\)\.", asked), asked
    assert re.search(r"The summary lists the skills again \([^)]*\)\. Name the post's must-have tools only inside what "
                     r"was built or done, at most 5 in one sentence and 10 in all, never as a bare list \(SUMMARY "
                     r"rule\); the SKILLS section lists the rest\.", asked), asked
    for old in ("the current job's strongest result and one more result", "Besides the JD's two areas"):
        assert old not in asked


def test_the_admins_note_describes_each_runs_own_summary():
    resume = example_resume(FIVE_LINES)
    words = validate.word_count(FIVE_LINES)
    assert rules.text_lines(resume)[0] == 5
    new = [w for w in tailor.reviewer_warnings(resume) if w.startswith("The summary takes")]
    assert new == [(f"The summary takes 5 lines ({words} words): aim for at most 4 lines, 45-60 words (the role and "
                    "its years, the post's must-haves as hands-on work, the strongest figure).")]
    old = [w for w in tailor.reviewer_warnings(resume, prompt_version="v51") if w.startswith("The summary takes")]
    assert old == [(f"The summary takes 5 lines ({words} words): aim for at most 4 lines, 45-60 words (the role, "
                    "the current job's result, one more result).")]


# ------------------------------------------------------------------ the demo writes the new shape
def demo_run(router, db, plan: str = "A", jobs: int = 6, paper: str = "Letter", jd: str = DATA_POST) -> TailorResult:
    db.set_settings({"paper_size": paper})
    result = asyncio.run(tailor.run_tailor(router, db, profile=taylor(jobs), profile_id=None, jd=jd,
                                           model_id="demo-concise", save=False, plan=plan))
    assert result.status == "ok", result.error
    return result


@pytest.mark.parametrize("paper", ["Letter", "A4"])
@pytest.mark.parametrize("jobs", [3, 6])
@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_demo_writes_the_new_summary_and_four_areas(router, db, plan, jobs, paper):
    result = demo_run(router, db, plan, jobs, paper)
    resume = result.resume
    sentences = sentences_of(resume.summary)
    assert len(sentences) == 3 and 45 <= validate.word_count(resume.summary) <= 60, resume.summary
    assert rules.text_lines(resume, paper, result.style)[0] <= 4
    assert sentences[0].startswith(f"{resume.headline} with ")
    assert all(rules._past_verb_opens(sentence) for sentence in sentences[1:]), sentences  # 'Rebuilt ...', 'Cut ...'
    assert not PRONOUNS.search(resume.summary) and rules.self_praise(resume.summary) == []
    assert rules.summary_tense(resume.model_copy(deep=True)) == []
    assert rules.summary_strength(resume, result.analysis) is None  # 3+ must-haves the bullets show, and a figure
    assert rules.summary_skill_list(resume) == []
    assert validate.has_figure(" ".join(sentences[1:]))
    assert not any(note.startswith(("Summary:", "Specialties:")) for note in result.notes), result.notes
    assert len(resume.specialties) == 4
    assert lines_of(render_resume_pdf(resume, result.style)[0])[1] == " | ".join([resume.headline, *resume.specialties])
    assert validate.copied_posting_spans(resume, DATA_POST, result.analysis) == []


@pytest.mark.parametrize("jobs", [3, 6])
def test_the_plan_b_demo_gives_the_years_in_the_area_its_own_titles_show(router, db, jobs):
    """Taylor's own titles: Senior Data Engineer and Data Engineer since Jun 2019, an analyst before. The Plan B demo
    gives the years since Bluefin Commerce as the years in the area, a figure the facts list, so it is never marked as
    an estimate (the person is asked to confirm it); Plan A's titles climb in the post's field from the oldest job, so
    it gives the total alone."""
    plan_b = demo_run(router, db, "B", jobs)
    area = facts.years_since(plan_b.resume.profile.companies, 1)
    total = facts.years_phrase(facts.experience_months(plan_b.resume.profile.companies))
    assert area and area != total and f"{area} since Bluefin Commerce" in plan_b.facts
    assert plan_b.resume.summary.startswith(f"Senior Data Engineer with {total} of experience and {area} building ")
    reasons = [f.reason for f in plan_b.flags if f.section == "summary" and f.level == "verify"]
    assert not any(f"'{area[:-6]}'" in reason or f"'{total[:-6]}'" in reason for reason in reasons), reasons
    assert [f.reason for f in plan_b.flags if f.section == "summary" and f.level == "info"] == [(
        f"'{area}' counts your time at Bluefin Commerce (Jun 2019) and every job after it. Keep it only if you did "
        'this work there from the start and in every job since. If not, remove it and write "now" before what you '
        "build.")]
    plan_a = demo_run(router, db, "A", jobs)
    assert plan_a.resume.summary.startswith(f"Senior Data Engineer with {total} of experience building ")
    assert not [f for f in plan_a.flags if f.section == "summary" and f.level == "info"]


def test_the_plan_b_demo_gives_no_years_in_the_area_below_the_posts_ask(router, db):
    """A post that asks for 8+ years: the 7+ years since Bluefin Commerce would point at a shortfall, so the demo gives
    the total years alone, as the SUMMARY rule asks."""
    asks = DATA_POST.replace("5+ years of experience required", "8+ years of experience building data platforms "
                             "required")
    result = demo_run(router, db, "B", 6, jd=asks)
    total = facts.years_phrase(facts.experience_months(result.resume.profile.companies))
    assert "7+ years since Bluefin Commerce" in result.facts
    assert result.resume.summary.startswith(f"Senior Data Engineer with {total} of experience building ")


@pytest.mark.parametrize("jobs", [3, 6])
@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_demo_names_areas_and_claims_only_what_its_bullets_show(router, db, plan, jobs):
    """The line under the name holds areas, platforms and an industry, never a programming language (the Languages
    row lists those), and the summary's closing list says only that the work used the post's other terms, as the
    bullets do, never work no bullet shows ('fixed failures across ...')."""
    result = demo_run(router, db, plan, jobs)
    resume = result.resume
    # the post's areas and platforms its bullets show, then its industry: which two follow 'ETL' depends on the
    # summary the demo picks so its last line is full (prompt v56)
    assert resume.specialties[0] == "ETL" and resume.specialties[-1] == "Healthcare" and len(resume.specialties) == 4
    assert set(resume.specialties[1:3]) <= {"Airflow", "Spark", "AWS"}
    assert all(term in result.analysis.must_have_skills for term in resume.specialties[:3])
    assert not any(languages.only_language(term) for term in resume.specialties)
    assert "fixed failures" not in resume.summary and "worked across" in resume.summary, resume.summary


# ------------------------------------------------------------------ the pages stay as planned
@pytest.mark.parametrize("plan", ["A", "B"])
@pytest.mark.parametrize(("paper", "second"), [("Letter", 5), ("A4", 6)])
def test_six_jobs_keep_8_and_5_on_letter_and_8_and_6_on_a4(router, db, plan, paper, second):
    assert page_fit.plan_pages(taylor(6), paper)[1][:2] == [8, second]  # the plan, before the model writes
    result = demo_run(router, db, plan, 6, paper)
    assert result.pages == 2 and [len(exp.bullets) for exp in result.resume.experience][:2] == [8, second]


@pytest.mark.parametrize("plan", ["A", "B"])
@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_three_jobs_keep_one_page(router, db, plan, paper):
    result = demo_run(router, db, plan, 3, paper)
    assert result.pages == result.page_target == 1


def test_the_page_plans_placeholder_has_the_new_shape_in_four_lines():
    """The plan measures a summary as long as the prompt allows: 60 words in 4 lines on Letter and on A4, in the new 3
    sentences (the title and the years, the must-haves as hands-on work, the strongest figure and other areas)."""
    plan = page_fit._plan_resume(taylor(3), [2, 1, 1])
    for paper in ("Letter", "A4"):
        assert rules.text_lines(plan, paper)[0] == 4
    summary = plan.summary
    assert validate.word_count(summary) == validate.SUMMARY_WORDS[1] == 60 and len(sentences_of(summary)) == 3
    assert summary.startswith("Senior Full-Stack Engineer with 9+ years of experience and 6+ years building ")
    assert not PRONOUNS.search(summary) and rules.summary_tense(plan.model_copy(deep=True)) == []
    assert all(rules._past_verb_opens(sentence) for sentence in sentences_of(summary)[1:])
    assert "At the current job" not in summary and "Earlier, " not in summary  # the v45 shape is gone


# ------------------------------------------------------------------ the README, in plain words
def test_the_readme_says_the_new_summary_and_title_line():
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    for phrase in (
        "4 short areas from the post follow the title on that line",
        ('After the title come 4 short areas from the post that your summary or bullets show, often your industry '
         'last: "Senior Data Engineer | Data Platforms | Streaming Pipelines | Snowflake | Healthcare".'),
        "The app keeps only short areas (one to four words) that your summary or a bullet shows, at most 4",
        "The summary is 3 sentences of 45-60 words (four lines at most), written for this post, with no \"I\".",
        "It also gives the years since each job started.",
        ("It uses the second number only when you did that field's work from the start of that job and in every job "
         "since, and when it is at least the years the post asks for. Check it before you send"),  # v56
        "The second shows the post's most important skills as work you did with your own hands",
        "The third gives your biggest number",
        "it names at most 5 tools in one sentence and 10 in all, always inside what you did.",
        # the soft check on the summary joins the rewrite only with other fixes, and no Format note names it
        ("A summary that names fewer than 3 of the post's required skills that your bullets show, or no number from "
         "them, is also named in that rewrite, but only along with other fixes, and the Format notes do not name it."),
    ):
        assert phrase in readme, phrase
    for old in ("2-3 specialties", "at most 3: never a title", "The second gives your current job's strongest result",
                "a single bullet in the present tense, or a summary that names fewer than 3",
                "It uses the second number only when every job since then did that work."):
        assert old not in readme, old


# ------------------------------------------------------------------ the demo on a long post and under 'No figures'
ML_POST = ("Senior Machine Learning Platform Engineer at Contoso Health. Build retrieval augmented generation "
           "services, large language model evaluation pipelines and feature stores with Python, PyTorch, Kubernetes, "
           "Terraform, Databricks, MLflow and Kafka for our healthcare and insurance clients. Experience with HIPAA, "
           "model monitoring, distributed training and infrastructure as code required.")


@pytest.mark.parametrize("jobs", [1, 3])
def test_the_plan_b_demo_keeps_whole_sentences_and_its_figure_on_a_long_post(router, db, jobs):
    """Long post terms make the Plan B demo's sentences long: it shortens its third sentence, never cuts a sentence in
    the middle ('..., cutting manual.') nor drops the figure of its second."""
    profile = taylor(jobs)
    for company in profile.companies:
        company.bullets = [f"Built models in Python for the {company.name} team."]
    result = asyncio.run(tailor.run_tailor(router, db, profile=profile, profile_id=None, jd=ML_POST,
                                           model_id="demo-concise", save=False, plan="B"))
    assert result.status == "ok", result.error
    summary = result.resume.summary
    first, second = result.resume.experience[0].bullets[0], sentences_of(summary)[1].rstrip(".")
    # sentence 2: the first bullet, whole as written (since prompt v56 the bullet may end with a few more words that
    # fill its line: tests/test_full_lines.py)
    assert first.startswith(second) and validate.has_figure(second), summary
    assert len(sentences_of(summary)) == 3 and 45 <= validate.word_count(summary) <= 60, summary
    assert rules.summary_strength(result.resume, result.analysis) is None


@pytest.mark.parametrize("paper", ["Letter", "A4"])
@pytest.mark.parametrize("jobs", [2, 3, 6])
@pytest.mark.parametrize("jd", [DATA_POST, SAMPLE_JD])
def test_the_demo_under_no_figures_writes_the_new_summary_too(router, db, jd, jobs, paper):
    """Under 'No figures' the demo's summary has the same shape, in words: the post's must-haves as hands-on work and
    the post's other areas, with no figure."""
    db.set_settings({"metrics_mode": "hints_only"})
    result = demo_run(router, db, "A", jobs, paper, jd)
    resume = result.resume
    assert len(sentences_of(resume.summary)) == 3 and 45 <= validate.word_count(resume.summary) <= 60, resume.summary
    assert rules.text_lines(resume, paper, result.style)[0] <= 4
    assert rules.summary_strength(resume, result.analysis) is None, resume.summary
    assert not validate.has_figure(" ".join(sentences_of(resume.summary)[1:]))


@pytest.mark.parametrize("paper", ["Letter", "A4"])
@pytest.mark.parametrize("jobs", [2, 3, 6])
def test_the_demo_under_no_figures_shortens_its_third_sentence_on_a_long_post(router, db, jobs, paper):
    """Long post terms leave no room for the job before's whole lead bullet: with no size to leave out under 'No
    figures', its later clauses go, so the summary keeps 3 sentences in 4 lines with the post's must-haves."""
    db.set_settings({"metrics_mode": "hints_only"})
    result = demo_run(router, db, "A", jobs, paper, ML_POST)
    resume = result.resume
    assert len(sentences_of(resume.summary)) == 3 and 45 <= validate.word_count(resume.summary) <= 60, resume.summary
    assert rules.text_lines(resume, paper, result.style)[0] <= 4, resume.summary
    assert rules.summary_strength(resume, result.analysis) is None, resume.summary


@pytest.mark.parametrize("model", ["demo-concise", "demo-detailed"])
def test_the_demo_under_no_figures_quotes_a_whole_clause_of_its_lead_bullet(router, db, model):
    """The second sentence is the lead bullet's first clause with the post's must-haves: the clause ends where the
    bullet's next clause starts ('..., running ...'), never inside a list ('to a versioned, documented setup')."""
    db.set_settings({"metrics_mode": "hints_only"})
    result = asyncio.run(tailor.run_tailor(router, db, profile=taylor(3), profile_id=None, jd=DATA_POST,
                                           model_id=model, save=False))
    assert result.status == "ok", result.error
    second, lead = sentences_of(result.resume.summary)[1], result.resume.experience[0].bullets[0]
    clause = second.split(" in Python with ")[0]
    assert clause != second and lead.startswith(clause), (second, lead)
    assert re.match(r", (?:[a-z]+ing|so|and|by)\b", lead[len(clause):]), (second, lead)
