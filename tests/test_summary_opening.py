"""The summary's first sentence always says what the candidate builds, and a comma title keeps its field (prompt v53,
the owner's choices), in Plan A and Plan B alike.

After the title and the total years, sentence 1 always says, in one short phrase, what the candidate builds in the
post's main area, as the bullets show it: only backend work for a backend post, both sides for a full-stack post when
the bullets show both, and for a plain title the kind of work the post asks for most. The years in that area go before
the phrase only when the area started later in the career; when it did but no figure fits, "now" goes there, so the
total years never read as years in that area. A generic "Software Engineer" or "Software Developer" written with a
software field after its comma reads as that field's title ("Software Engineer, Backend" -> "Backend Engineer") on the
line under the name and at the start of the summary, whatever form the opening takes (also in a fix round); a team or
another field after the comma reads as before, and Plan B still prints the person's own titles word for word. Every
person, employer, post and figure here is invented."""
import asyncio
import io
import re
from pathlib import Path

import pytest
from pypdf import PdfReader

from app import prompts
from app.llm import fake_client
from app.llm.base import LLMClient
from app.llm.fake_client import FakeClient
from app.pipeline import facts, rules, tailor, validate
from app.pipeline.page_fit import design_style
from app.prompts import RETRY_MARKER
from app.render.pdf import render_resume_pdf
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
)

from .test_checks_v38 import Rewrites
from .test_stronger_summary import (
    DATA_POST,
    LISTED,
    TODAY,
    jobs_of,
    section,
    sentences_of,
    three_jobs_resume,
)
from .test_stronger_summary import FACTS as DATA_FACTS

# ------------------------------------------------------------------ the prompt (v53, as v54 keeps it)
NEW_RULE_1 = [
    # in every career, the build phrase right after the title and the total years (work not built in code too: what
    # the candidate does)
    ("then, in every career, what the candidate builds or does in the JD's main area as the bullets show it (never a "
     "special title's specialty), in one short phrase of your own that names the kind of system or work, not its "
     "tools: "),
    # ... following the post: backend, full-stack, a plain title
    ('only backend work for a backend post ("Senior Backend Engineer with 9+ years of experience building order and '
     'billing APIs")'),
    ('both sides for a full-stack post, only when the bullets show both ("building web front ends and the APIs behind '
     'them")'),
    'and for a plain title ("Software Engineer") the kind of work the JD asks for most; ',
    # the years in the title's field only when it started later, before that phrase (prompt v56: also when the post's
    # narrower area started later still, which "now" then introduces: tests/test_full_lines.py); when it started later
    # and no figure fits, "now" before the phrase, so the total years never read as the field's
    ("when the title's field (AI, Data, Backend and so on) started later in the career, the years in that field go "
     'before that phrase: the figure of the "Years since" line of <candidate_facts> for the job where it started, '
     "exactly as written, when that job did the field's work from its start (its title or its bullets show it), as "
     "did every later job, and the figure is at least the years the JD asks for"),
    ('when the field started later but no figure fits (it began partway through a job, or the figure is under the '
     'years the JD asks for), "now" goes before that phrase ("10+ years of experience, now building LLM agents"), so '
     "the total years never read as years in that field; a figure the line does not give is never written; "),
    # ... and when the field held from the first job but the post's narrower area started later, "now" too (prompt
    # v56: tests/test_full_lines.py), before the industries
    ('so the total years never read as years in it; then the settings that match the JD and the job\'s own industry, '
     "when the candidate worked in them (never another industry)"),
]


def rule_1(text: str) -> str:
    """The SUMMARY rule's (1), on its own line."""
    return next(line for line in section(text, "SUMMARY").splitlines() if line.startswith("(1) "))


@pytest.mark.parametrize("metrics", ["estimate", "hints_only"])
@pytest.mark.parametrize("spelling", ["us", "eu"])
def test_the_prompt_is_v54_and_sentence_1_always_says_what_the_candidate_builds(metrics, spelling):
    assert prompts.PROMPT_VERSION == "v56"
    assert validate.made_since("v53", validate.STRONGER_SUMMARY) and validate.stronger_summary("v53")  # no new gate
    plan_a, plan_b = (prompts.tailor_system(metrics, spelling, plan=plan) for plan in ("A", "B"))
    assert section(plan_a, "SUMMARY") == section(plan_b, "SUMMARY")  # one text for both plans
    first = rule_1(plan_a)
    assert first.startswith("(1) the headline's title, word for word and in the same capitals (never a special "
                            "title), and the total years of experience EXACTLY as given in <candidate_facts>; then, in "
                            "every career, what the candidate builds")
    for phrase in NEW_RULE_1:
        assert phrase in first, phrase
    # in the order of the sentence: the title and the total years, the area years (only when it started later) before
    # the phrase, the industries after it
    order = ["the total years of experience EXACTLY", "in every career, what the candidate builds",
             "the years in that field go before that phrase", "then the settings that match the JD"]
    assert [first.index(part) for part in order] == sorted(first.index(part) for part in order)
    assert first.endswith("if the facts say the years are unknown, do not state a number of years;")
    # v52's 184, the study's draft 286, the "now" case for a later start, v56's years in the title's field with its
    # narrower area (406), and "now" for a narrower area when the field held from the first job (459)
    assert len(first.split()) < 470
    # step 4 checks it, in each plan's own words
    for text, check in ((plan_a, "Check that the headline is the current job's title word for word"),
                        (plan_b, "Check that the headline is the post's role (see HEADLINE)")):
        assert (f"{check}, that the summary opens with it and then says what the candidate builds in the JD's main "
                "area, and that the current job names its programming language (see BULLETS).") in text
        assert ("Rewrite the summary if it is over 3 sentences or 60 words, ends on a short last line, has a part "
                "after the title that does not back the title (see SUMMARY), praises the candidate, does not show the "
                "JD's core must-haves (never a special title's specialty) as hands-on work and the strongest figure "
                "the bullets give, lists tools as a bare list, more than 5 in one sentence or more than 10 in all, or "
                "reads as a string of short fragments.") in text  # the last line and the title since prompt v56
    assert "{{" not in plan_a and "{{" not in plan_b


@pytest.mark.parametrize("plan", ["A", "B"])
def test_v52s_opening_clause_is_gone(plan):
    """v52 asked for 'what the candidate builds' only inside 'only when the JD's main area started later', so a steady
    career could open with the title, the years and the industries alone."""
    text = prompts.tailor_system("estimate", plan=plan)
    assert "the years in that area, said as what the candidate builds" not in text
    assert "said as what the candidate builds" not in text
    assert "otherwise give the total years alone" not in facts.candidate_facts(jobs_of(THREE), TODAY)


# ------------------------------------------------------------------ the facts: no years in the area unless it started
THREE = [("Northwind Labs", "Mar 2023", "Present"), ("Bluefin Commerce", "Jun 2020", "Feb 2023"),
         ("Contoso", "Jul 2018", "May 2020")]
OLD_USE = ("Use one only as the years in the job post's main area, exactly as written, and only when that job did "
           "that area's work from its start and every later job did too, and the figure is at least the years the job "
           "post asks for in that area; otherwise give the total years alone.")


def test_the_facts_say_no_years_in_the_area_unless_it_started_later():
    assert facts.SINCE_USE == (  # the years in the field of the headline's title since prompt v56
        "Use one only as the years in the field of the headline's title (such as AI or Data), exactly as written, and "
        "only when that field started later in the career, that job did the field's work from its start and every "
        "later job did too, and the figure is at least the years the job post asks for; otherwise state no years in "
        "that field.")
    second = facts.candidate_facts(jobs_of(THREE), TODAY).split("\n")[1]
    assert second == (f"{facts.SINCE_HEAD}: 3+ years since Northwind Labs (Mar 2023), 6+ years since Bluefin Commerce "
                      f"(Jun 2020). {facts.SINCE_USE}")


SINCE_POST = ("Senior Data Engineer at Fabrikam. You will build ETL pipelines with Python, SQL, Airflow and Spark on "
              "AWS and Snowflake for our healthcare and logistics clients. 5+ years of experience required.")
SINCE_CAREERS = [
    THREE,
    [("Northwind Labs", "Jun 2016", "Present"), ("Contoso", "Jan 2010", "May 2016")],  # a round '10+'
    [("Northwind 360", "Mar 2023", "Present"), ("Bluefin (Europe)", "Jun 2020", "Feb 2023"), THREE[2]],
]


@pytest.mark.parametrize("spans", SINCE_CAREERS)
def test_the_facts_readers_read_the_new_line_exactly_as_before(spans):
    """listed_years, without_listed_years, claim_flags, cover_flags and figure_style_problems read only the line's head
    and its items, so the new ending changes nothing they find."""
    new = facts.candidate_facts(jobs_of(spans), TODAY)
    old = new.replace(facts.SINCE_USE, OLD_USE)
    assert facts.SINCE_USE in new and OLD_USE in old and new != old
    listed = validate.listed_years(new)
    assert listed and listed == validate.listed_years(old)
    years = sorted(listed, key=int)
    summary = (f"Senior Data Engineer with 16+ years of experience and {years[-1]}+ years building data platforms for "
               "logistics companies. Built Python and SQL pipelines on Airflow for 10 squads, cutting failed loads "
               f"from 41 to 7, and {years[0]}+ years of reports.")
    assert validate.without_listed_years(summary, listed) == validate.without_listed_years(
        summary, validate.listed_years(old))
    bullet = "Rolled out the Airflow checks to 10 squads, cutting failed loads from 41 to 7 with 360 tests."
    resume = Resume(profile=jobs_of(spans), headline="Senior Data Engineer", summary=summary,
                    skills=[SkillGroup(category="Data", skills=["Python", "SQL", "Airflow", "Spark", "Tableau"])],
                    experience=[ResumeExperience(company_index=i, job_title="Data Engineer", bullets=[bullet])
                                for i in range(len(spans))])

    def found(allowed: str) -> tuple:
        letter = CoverLetter(greeting="Dear Hiring Manager,", closing="Sincerely,", paragraphs=[
            f"I have built data platforms for {years[-1]}+ years.", "At Northwind Labs I led 6 teams of 10."])
        return ([flag.model_dump() for flag in validate.claim_flags(resume, SINCE_POST, allowed)],
                [flag.model_dump() for flag in validate.cover_flags(letter, allowed)],
                validate.figure_style_problems(resume, allowed))

    assert found(f"\n{new}") == found(f"\n{old}")
    assert found(f"\n{new}")[0]  # the run is checked: the bullet's estimates are marked either way


NOW_NOTE = 'If not, remove it and write "now" before what you build.'
OLD_NOTE = "If not, keep only your total years."


def test_the_area_figure_note_asks_for_now_and_a_saved_run_keeps_its_own():
    """A summary that gives an area figure the facts list is marked for the person to confirm. If it does not hold, the
    total years alone before what they build would read as years in that work: a run made since prompt v53 (or a new
    one) asks for "now" before it instead; a run made before keeps its own note."""
    resume = three_jobs_resume(LISTED)
    for version, ending in ((None, NOW_NOTE), ("v53", NOW_NOTE), ("v52", OLD_NOTE), ("", OLD_NOTE)):
        notes = [flag.reason for flag in validate.claim_flags(resume, DATA_POST, f"\n{DATA_FACTS}",
                                                              prompt_version=version)
                 if flag.section == "summary" and flag.level == "info"]
        assert notes == [("'6+ years' counts your time at Bluefin Commerce (Jun 2020) and every job after it. Keep it "
                          f"only if you did this work there from the start and in every job since. {ending}")], version


# ------------------------------------------------------------------ the rule's own examples
BACKEND_POST = ("Senior Backend Engineer at Tailspin Toys. You will design and run the order and checkout services "
                "behind our online toy store in Go, with PostgreSQL, Kafka and AWS, mentor other engineers, and ship "
                "through CI/CD with Docker and Kubernetes. Our card flows meet PCI DSS. 5+ years of backend experience "
                "required. Nice to have: e-commerce experience, gRPC and Redis.")
FULL_STACK_POST = ("Senior Full-Stack Engineer at Fabrikam. You will build the merchant dashboard in React and "
                   "TypeScript and the Node.js services behind it, with PostgreSQL on AWS, write Jest and Playwright "
                   "tests, and lead design reviews. 5+ years of experience with React and Node.js required. Nice to "
                   "have: payments or retail experience, GraphQL, Docker.")
PLAIN_POST = ("Senior Software Engineer at Tailspin Toys. You will build the inventory and order services that keep "
              "our stores in stock, in Python and Go on AWS, with PostgreSQL and Redis, and help other engineers "
              "through code reviews and on-call. Some React work on internal tools. 5+ years of software development "
              "experience required.")
JOBS = [("Northwind Labs", "Mar 2022", "Present"), ("Bluefin Commerce", "Jun 2019", "Feb 2022"),
        ("Contoso", "Jul 2017", "May 2019")]  # 9+ years on 2026-12-13, all in the post's field: a steady career

# (post, title, general role, must-haves, keywords, the career's titles, skills rows, bullets, summary)
POSTS = {
    "backend": (
        BACKEND_POST, "Senior Backend Engineer", "Backend Engineer",
        ["Go", "PostgreSQL", "Kafka", "AWS", "CI/CD", "Docker", "Kubernetes", "PCI DSS"],
        ["Go", "PostgreSQL", "Kafka", "AWS", "CI/CD", "Docker", "Kubernetes", "PCI DSS", "gRPC", "Redis",
         "e-commerce", "backend"],
        ["Senior Backend Engineer", "Backend Engineer", "Junior Backend Engineer"],
        [SkillGroup(category="Languages", skills=["Go", "SQL", "Python", "gRPC"]),
         SkillGroup(category="Cloud and Data", skills=["PostgreSQL", "Kafka", "AWS", "Redis", "Docker", "Kubernetes",
                                                       "CI/CD"])],
        [[("Rebuilt the order service in Go on PostgreSQL with idempotent retries, cutting failed checkouts from 1.9% "
           "to 0.6% for 613 stores."),
          "Moved order events to Kafka on AWS, so refunds posted within 2 minutes instead of the next morning.",
          ("Mentored 4 engineers and moved releases to CI/CD with Docker and Kubernetes, going from weekly to 14 "
           "releases a week.")],
         [("Built the billing API in Go with PostgreSQL, cutting invoice errors from 52 to 9 a week for the finance "
           "team."), "Kept the card vault within PCI DSS by moving card numbers behind tokenized AWS services."],
         ["Fixed slow order queries in PostgreSQL, bringing p95 latency from 847 to 312ms for store staff."]],
        ("Senior Backend Engineer with 9+ years of experience building checkout and payment services for e-commerce "
         "and fintech companies (PCI DSS). Rebuilt order services in Go on PostgreSQL and Kafka, cutting failed "
         "checkouts from 1.9% to 0.6% for 613 stores. Mentored 4 engineers and took releases from weekly to 14 a week "
         "through CI/CD with Docker and Kubernetes on AWS."),
    ),
    "full-stack": (
        FULL_STACK_POST, "Senior Full-Stack Engineer", "Full-Stack Engineer",
        ["React", "TypeScript", "Node.js", "PostgreSQL", "AWS", "Jest", "Playwright"],
        ["React", "TypeScript", "Node.js", "PostgreSQL", "AWS", "Jest", "Playwright", "GraphQL", "Docker",
         "design reviews", "payments", "retail"],
        ["Senior Full-Stack Engineer", "Full-Stack Engineer", "Junior Full-Stack Engineer"],
        [SkillGroup(category="Languages", skills=["TypeScript", "JavaScript", "SQL", "React", "Node.js"]),
         SkillGroup(category="Cloud and Testing", skills=["PostgreSQL", "AWS", "Jest", "Playwright", "GraphQL",
                                                          "Docker"])],
        [[("Rebuilt the merchant checkout in React and TypeScript on Node.js services, cutting failed card payments "
           "from 3.1% to 0.9% for 12,000 stores."),
          "Moved the order data to PostgreSQL on AWS, so refunds showed up for merchants within 2 minutes.",
          "Added Jest and Playwright tests to every release, blocking 52 checkout regressions in a year."],
         [("Built the storefront search page in React with a Node.js API, lifting search-to-cart conversion from 8% "
           "to 11%."), "Wrote the TypeScript order history screens and their PostgreSQL queries for 300 stores."],
         ["Fixed slow PostgreSQL queries behind the reports page, bringing load time from 3.8 to 1.2 seconds."]],
        ("Senior Full-Stack Engineer with 9+ years of experience building merchant web apps and the services behind "
         "them for retail and fintech companies. Rebuilt checkout in React and TypeScript on Node.js and PostgreSQL, "
         "cutting failed card payments from 3.1% to 0.9% for 12,000 stores. Blocked 52 checkout regressions with Jest "
         "and Playwright tests and moved order data to AWS."),
    ),
    "plain": (
        PLAIN_POST, "Senior Software Engineer", "Software Engineer",
        ["Python", "Go", "AWS", "PostgreSQL", "Redis", "code reviews"],
        ["Python", "Go", "AWS", "PostgreSQL", "Redis", "code reviews", "on-call", "React", "retail"],
        ["Senior Software Engineer", "Software Engineer", "Junior Software Engineer"],
        [SkillGroup(category="Languages", skills=["Python", "Go", "SQL", "TypeScript", "React"]),
         SkillGroup(category="Cloud and Data", skills=["AWS", "PostgreSQL", "Redis", "Docker", "Terraform"])],
        [[("Rebuilt the stock service in Python and Go on PostgreSQL and Redis, cutting out-of-stock orders from 4.2% "
           "to 1.1% across 380 stores."),
          "Led code reviews for 6 engineers and wrote the on-call guide that cut paging time from 41 to 12 minutes.",
          "Moved 38 store services to AWS with Terraform, so a new store went live in a day."],
         ["Built the order routing service in Go, sending 92% of orders to the nearest stocked store.",
          "Added Redis caching to the price lookups, bringing response time from 640 to 90ms."],
         ["Fixed nightly stock sync jobs in Python, so store counts matched the warehouse each morning."]],
        ("Senior Software Engineer with 9+ years of experience building stock and fulfillment systems for retail and "
         "e-commerce companies. Rebuilt the stock service in Python and Go on PostgreSQL and Redis, cutting "
         "out-of-stock orders from 4.2% to 1.1%. Led code reviews for 6 engineers and moved 38 store services to AWS, "
         "so a new store went live in a day."),
    ),
}


def taylor(titles: list[str]) -> Profile:
    return Profile(name="Taylor Quinn", contact=Contact(email="taylor@example.com", phone="(555) 010-2030"),
                   companies=[Company(name=name, start=start, end=end, mode="Remote", job_title=title)
                              for (name, start, end), title in zip(JOBS, titles)],
                   education=[Education(school="Tailspin University", degree="B.S.", end="2017")])


def post_resume(kind: str, summary: str | None = None) -> tuple[Resume, JDAnalysis, str]:
    """Taylor's resume for one post type, with bullets that show every tool and figure its summary names."""
    post, title, general, must, keywords, titles, skills, bullets, written = POSTS[kind]
    analysis = JDAnalysis(target_role=title, general_role=general, seniority="Senior", domain="Retail",
                          must_have_skills=must, nice_to_have_skills=[], keywords=keywords)
    resume = Resume(profile=taylor(titles), headline=title, summary=written if summary is None else summary,
                    skills=skills, experience=[ResumeExperience(company_index=i, job_title=job, bullets=list(own))
                                               for i, (job, own) in enumerate(zip(titles, bullets))])
    return resume, analysis, post


def example(pattern: str) -> str:
    return re.search(pattern, section(prompts.tailor_system("estimate"), "SUMMARY")).group(1)


def test_the_rules_backend_opening_keeps_its_own_limits():
    """The steady backend opening the rule shows: the title, the total years and what is built, 13 words on one line on
    Letter and A4, with no copied run and no tool; the title steps leave it as it is."""
    opening = example(r'\("(Senior Backend Engineer with [^"]+)"\)')
    assert opening == "Senior Backend Engineer with 9+ years of experience building order and billing APIs"
    assert validate.word_count(opening) == 13
    for paper in ("Letter", "A4"):
        assert fake_client.summary_lines(opening, paper) == 1
    resume, analysis, post = post_resume("backend", opening)
    assert validate.copied_posting_spans(resume, post, analysis) == []
    assert rules.summary_skill_items(resume) == []  # the kind of system, not its tools
    validate.same_title(resume)
    assert resume.summary == opening and resume.headline == "Senior Backend Engineer"
    # the new phrases are no '(for example: ...)' sentences: the rule still shows the three it had, the data one first
    examples = re.findall(r'\(for example: "([^"]+)"\)', section(prompts.tailor_system("estimate"), "SUMMARY"))
    assert len(examples) == 3 and examples[0].startswith("Senior Data Engineer with 9+ years of experience and 5+ ")


def test_the_rules_full_stack_phrase_keeps_its_own_limits():
    """Both sides in 9 words, with no copied run and no tool; with the title and the years it fits 2 lines on A4, as
    the rule's later-career data example does."""
    phrase = example(r'\("(building web front ends[^"]+)"\)')
    assert phrase == "building web front ends and the APIs behind them" and validate.word_count(phrase) == 9
    opening = f"Senior Full-Stack Engineer with 9+ years of experience {phrase}"
    for paper in ("Letter", "A4"):
        assert fake_client.summary_lines(opening, paper) <= 2
    resume, analysis, post = post_resume("full-stack", opening)
    assert validate.copied_posting_spans(resume, post, analysis) == [] and rules.summary_skill_items(resume) == []


# A career whose AI work began partway through its current job (LLM work, common only from 2023): the facts list 5+
# and 8+ years since a job started, and neither is the years of that work
AI_JOBS = [("Northwind Labs", "Mar 2021", "Present", "Senior AI Engineer"),
           ("Bluefin Commerce", "Jun 2018", "Feb 2021", "Machine Learning Engineer"),
           ("Contoso", "Jul 2016", "May 2018", "Data Scientist")]
AI_POST = ("Senior AI Engineer at Fabrikam. You will ship agent workflows and RAG search on AWS, using Python, "
           "LangGraph and PostgreSQL. 3+ years of experience with LLM applications required.")
NOW_SUMMARY = ("Senior AI Engineer with 10+ years of experience, now building LLM agents and retrieval pipelines for "
               "fintech and retail companies. Built LLM agents in Python with LangGraph on AWS, cutting support "
               "handling time from 9 to 4 minutes for 1,200 agents. Raised answer accuracy from 71% to 89% with RAG "
               "over 2M policy pages in PostgreSQL.")


def test_a_later_start_with_no_figure_that_fits_says_now():
    """When the post's area started later in the career but no 'Years since' figure fits, "now" goes before what the
    candidate builds, so the total years never read as years in that area ('10+ years of experience building LLM
    agents' would claim 10 years of LLM work). The app's steps leave that opening as it is, and the summary keeps its
    limits."""
    assert ('when the field started later but no figure fits (it began partway through a job, or the figure is under '
            'the years the JD asks for), "now" goes before that phrase ("10+ years of experience, now building LLM '
            'agents"), so the total years never read as years in that field;'
            ) in rule_1(prompts.tailor_system("estimate"))  # the title's field since prompt v56
    profile = Profile(name="Taylor Quinn", contact=Contact(email="taylor@example.com", phone="(555) 010-2030"),
                      companies=[Company(name=name, start=start, end=end, mode="Remote", job_title=title)
                                 for name, start, end, title in AI_JOBS],
                      education=[Education(school="Tailspin University", degree="B.S.", end="2016")])
    known = facts.candidate_facts(profile, TODAY)
    assert known.startswith("Total professional experience: 10+ years")
    assert validate.listed_years(known) == {"5": "Northwind Labs (Mar 2021)", "8": "Bluefin Commerce (Jun 2018)"}
    bullets = [[("Built LLM agents in Python with LangGraph on AWS, cutting support handling time from 9 to 4 minutes "
                 "for 1,200 agents."),
                ("Added retrieval (RAG) over 2M policy pages in PostgreSQL with pgvector, raising answer accuracy from "
                 "71% to 89%.")],
               ["Shipped fraud models in Python on AWS, cutting chargebacks from 1.4% to 0.8% across 300 stores."],
               ["Cleaned the claims data in SQL, so analysts stopped fixing reports by hand."]]
    analysis = JDAnalysis(target_role="Senior AI Engineer", general_role="AI Engineer", seniority="Senior",
                          domain="Fintech", must_have_skills=["Python", "LangGraph", "PostgreSQL", "AWS", "RAG"],
                          nice_to_have_skills=[], keywords=["Python", "LangGraph", "PostgreSQL", "AWS", "RAG", "LLM"])
    resume = Resume(profile=profile, headline="Senior AI Engineer", summary=NOW_SUMMARY,
                    skills=[SkillGroup(category="Languages", skills=["Python", "SQL"])],
                    experience=[ResumeExperience(company_index=i, job_title=title, bullets=own)
                                for i, ((_name, _start, _end, title), own) in enumerate(zip(AI_JOBS, bullets))])
    assert 45 <= validate.word_count(NOW_SUMMARY) <= 60 and len(sentences_of(NOW_SUMMARY)) == 3
    for paper in ("Letter", "A4"):
        assert rules.text_lines(resume, paper)[0] <= 4 and fake_client.summary_lines(NOW_SUMMARY, paper) <= 4
    for fix in (validate.same_title, lambda r: validate.same_headline(r, r.headline), rules.summary_tense):
        fixed = resume.model_copy(deep=True)
        fix(fixed)
        assert fixed.summary == NOW_SUMMARY and fixed.headline == "Senior AI Engineer"
    assert validate.copied_posting_spans(resume, AI_POST, analysis) == []
    assert rules.summary_skill_list(resume) == [] and rules.summary_strength(resume, analysis) is None
    flags = [flag for flag in validate.claim_flags(resume, AI_POST, f"\n{known}", plan="B")
             if flag.section == "summary"]
    assert not [flag for flag in flags if flag.level == "info"]  # no area figure to confirm: the total is the facts'
    assert not any("'10+'" in flag.reason for flag in flags)


def test_plan_b_names_only_work_the_original_bullets_show():
    """Plan B lets a bullet name the post's tools for its work: the summary's first sentence still names only the work
    the person's own bullets and notes show (a backend-only person on a full-stack post gets a backend phrase). Plan A's
    prompt does not change."""
    line = ("The summary's first sentence names only work the original bullets and notes show: both sides for a "
            "full-stack post only when they show both, never a side that only a tool added for this post shows.")
    plan_b = prompts.tailor_system("estimate", plan="B")
    assert ("- Never invent: never a new project, product, employer, client or customer for a job, and never work its "
            f"original bullets and notes do not support. {line} Use a figure from the original bullets") in plan_b
    assert line not in prompts.tailor_system("estimate", plan="A")


# ------------------------------------------------------------------ a steady career's summary for each post type
RULE_FOR = {"backend": "only backend work for a backend post",
            "full-stack": "both sides for a full-stack post, only when the bullets show both",
            "plain": 'for a plain title ("Software Engineer") the kind of work the JD asks for most'}


@pytest.mark.parametrize("kind", list(POSTS))
def test_a_steady_careers_summary_for_each_post_type_passes_every_check(kind):
    """A whole summary as the new rule asks, for a career that did the post's work in every job: the title, the total
    years and what is built (no years in the area), then the must-haves as hands-on work, then the strongest figure.
    45-60 words in at most 4 lines on Letter and A4, and the app's checks find nothing in it."""
    assert RULE_FOR[kind] in rule_1(prompts.tailor_system("estimate"))  # the rule's words for this post type
    resume, analysis, post = post_resume(kind)
    title, summary = resume.headline, resume.summary
    first = sentences_of(summary)[0]
    assert first.startswith(f"{title} with 9+ years of experience building ")  # the phrase right after the years
    phrase = first.split(" of experience ", 1)[1].split(" for ", 1)[0]
    only = resume.model_copy(deep=True)
    only.summary = phrase
    assert rules.summary_skill_items(only) == []  # the kind of system, not its tools: sentence 2 names them
    assert 45 <= validate.word_count(summary) <= 60 and len(sentences_of(summary)) == 3
    for paper in ("Letter", "A4"):
        assert rules.text_lines(resume, paper)[0] <= rules.MAX_SUMMARY_LINES == 4
        assert fake_client.summary_lines(summary, paper) <= 4
    assert rules.summary_strength(resume, analysis) is None
    assert rules.summary_skill_list(resume) == []
    assert validate.copied_posting_spans(resume, post, analysis) == []
    assert validate.repeated_phrase_problems(resume, analysis) == [] and rules.self_praise(summary) == []
    tensed = resume.model_copy(deep=True)
    assert rules.summary_tense(tensed) == [] and tensed.summary == summary
    for fix in (validate.same_title, lambda r: validate.same_headline(r, r.headline)):  # Plan A, Plan B
        fixed = resume.model_copy(deep=True)
        fix(fixed)
        assert fixed.summary == summary and fixed.headline == title


# ------------------------------------------------------------------ comma titles keep their field
@pytest.mark.parametrize("title,core,role", [
    ("Software Engineer, Backend", "Backend Engineer", "Backend Engineer"),
    ("Senior Software Engineer, Full Stack (Payments Platform)", "Senior Full-Stack Engineer", "Full-Stack Engineer"),
    ("Software Developer, iOS", "iOS Developer", "iOS Developer"),
    ("Software Engineer II, Backend", "Backend Engineer II", "Backend Engineer"),
    # any spelling of a field: one word or a hyphenated one as written, two words with a hyphen
    ("Software Engineer, Back-End", "Back-End Engineer", "Back-End Engineer"),
    ("Software Engineer, Front End", "Front-End Engineer", "Front-End Engineer"),
    ("Software Engineer, Frontend", "Frontend Engineer", "Frontend Engineer"),
    ("Software Engineer, Fullstack", "Fullstack Engineer", "Fullstack Engineer"),
    ("Software Engineer, Full-Stack", "Full-Stack Engineer", "Full-Stack Engineer"),
    ("Software Engineer, Mobile", "Mobile Engineer", "Mobile Engineer"),
    ("Software Developer, Android", "Android Developer", "Android Developer"),
    # the levels stay, whatever their form
    ("Staff Software Engineer, Backend", "Staff Backend Engineer", "Backend Engineer"),
    ("Sr. Software Engineer, Mobile (Remote)", "Sr. Mobile Engineer", "Mobile Engineer"),
    ("Software Engineer Level 2, Backend", "Backend Engineer Level 2", "Backend Engineer"),
    ("Software Engineer, Backend, Senior", "Senior Backend Engineer", "Backend Engineer"),
    ("Software Engineer, Senior, Backend", "Senior Backend Engineer", "Backend Engineer"),
    ("Software Engineer, Backend II", "Backend Engineer II", "Backend Engineer"),  # as 'Engineer, Platform II'
])
def test_a_comma_title_keeps_its_field(title, core, role):
    assert validate._title_core(title) == core
    assert validate._role_core(title) == role


@pytest.mark.parametrize("title,core,role", [
    # a field in small letters after a role in capitals takes capitals, as the line under the name writes a title
    ("Software Engineer, backend", "Backend Engineer", "Backend Engineer"),
    ("Software Engineer, back end", "Back-End Engineer", "Back-End Engineer"),
    ("Senior Software Engineer, full stack", "Senior Full-Stack Engineer", "Full-Stack Engineer"),
    ("Software Engineer, Back end", "Back-End Engineer", "Back-End Engineer"),
    ("Software Developer, ios", "iOS Developer", "iOS Developer"),
    ("Software Engineer, mobile (Remote)", "Mobile Engineer", "Mobile Engineer"),
    # a title written all in small letters or all in capitals keeps its own style
    ("software engineer, backend", "backend engineer", "backend engineer"),
    ("SOFTWARE ENGINEER, BACKEND", "BACKEND ENGINEER", "BACKEND ENGINEER"),
])
def test_a_comma_field_in_small_letters_takes_the_titles_capitals(title, core, role):
    assert validate._title_core(title) == core
    assert validate._role_core(title) == role


@pytest.mark.parametrize("plan", ["A", "B"])
def test_a_small_letter_comma_field_reads_the_same_on_the_line_and_in_the_opening(plan):
    """The model copies a post titled 'Software Engineer, backend': the line under the name and the summary's first
    words both read 'Backend Engineer'."""
    written = "Software Engineer, backend"
    resume = Resume(profile=taylor(["", "", ""]), headline=written,
                    summary="Software Engineer, backend with 9+ years of experience building order and billing APIs.",
                    skills=[SkillGroup(category="Languages", skills=["Go"])],
                    experience=[ResumeExperience(company_index=i, job_title=written if i == 0 else "Software Engineer",
                                                 bullets=["Built the order API in Go for 300 stores."])
                                for i in range(3)])
    if plan == "A":
        validate.same_title(resume)
        assert resume.experience[0].job_title == "Backend Engineer"
    else:
        validate.same_headline(resume, written)
    assert resume.headline == "Backend Engineer"
    assert resume.summary.startswith("Backend Engineer with 9+ years of experience building")


@pytest.mark.parametrize("title,core,role", [
    ("Software Engineer, Payments", "Software Engineer", "Software Engineer"),  # a team
    ("Senior Software Engineer, Payments", "Senior Software Engineer", "Software Engineer"),
    ("Software Engineer, Data", "Software Engineer", "Software Engineer"),  # other fields
    ("Software Engineer, Security", "Software Engineer", "Software Engineer"),
    ("Software Engineer, Systems", "Software Engineer", "Software Engineer"),
    ("Software Engineer, Embedded", "Software Engineer", "Software Engineer"),
    ("Senior Software Engineer, Machine Learning", "Senior Software Engineer", "Software Engineer"),
    ("Software Engineer, Web", "Software Engineer", "Software Engineer"),
    ("Software Engineer, Backend, Payments", "Software Engineer", "Software Engineer"),  # more than one part
    ("Software Engineer, Backend Systems", "Software Engineer", "Software Engineer"),
    ("Software Engineer, Backend and Infrastructure", "Software Engineer", "Software Engineer"),
    ("Data Engineer, Backend", "Data Engineer", "Data Engineer"),  # not a generic role before the comma
    ("Mobile Software Engineer, iOS", "Mobile Software Engineer", "Mobile Software Engineer"),
    ("Software Development Engineer, Backend", "Software Development Engineer", "Software Development Engineer"),
    ("Engineer II, Platform", "Platform Engineer II", "Platform Engineer"),  # a bare noun, as before
    ("Manager, Customer Success", "Customer Success Manager", "Customer Success Manager"),
    ("Software Engineer - Backend | Go", "Software Engineer", "Software Engineer"),  # no comma
    ("Software Engineer II (Backend)", "Software Engineer II", "Software Engineer"),
    ("Software Engineer II, Backend II", "Software Engineer II", "Software Engineer"),  # two level numbers
])
def test_anything_else_after_a_comma_reads_as_before(title, core, role):
    assert validate._title_core(title) == core
    assert validate._role_core(title) == role


def drafted(post: str, general: str, headline: str, summary: str, current: str, titles: list[str],
            own: list[str] | None = None) -> tuple[Resume, JDAnalysis]:
    """A first draft as the model may write it for a post titled `post`: the headline, the summary and (Plan A) the
    current job's title; `own`: Plan B's own titles, which the profile holds."""
    sections = TailoredSections(headline=headline, summary=summary, skills=[SkillGroup(category="Languages",
                                                                                       skills=["TypeScript"])],
                                experience=[ExperienceOut(company_index=i, job_title=title, bullets=[
                                    "Built the merchant dashboard in TypeScript for 300 stores."])
                                    for i, title in enumerate([current, *titles])])
    analysis = JDAnalysis(target_role=post, general_role=general, seniority="Senior", domain="Payments",
                          must_have_skills=["TypeScript"], nice_to_have_skills=[], keywords=["TypeScript"])
    profile = taylor(own or ["", "", ""])
    return validate.build_resume(profile, TailorOutput(jd_analysis=analysis, sections=sections)), analysis


def plan_a_titles(resume: Resume, analysis: JDAnalysis) -> list[str]:
    """build()'s title steps for Plan A, in tailor.py's order."""
    validate.short_role_headline(resume)
    validate.general_role_fixes(resume, analysis)
    notes = validate.fix_title_regressions(resume)
    notes += validate.era_title_fixes(resume)
    notes += validate.fix_title_regressions(resume)
    notes += validate.role_level_fixes(resume, analysis)
    validate.same_title(resume)
    return notes


def plan_b_titles(resume: Resume, analysis: JDAnalysis) -> list[str]:
    """... and for Plan B."""
    written = resume.headline
    validate.general_role_fixes(resume, analysis)
    validate.keep_titles(resume)
    notes = validate.role_level_fixes(resume, analysis, "B")
    validate.same_headline(resume, written)
    return notes


FULL_STACK = "Senior Software Engineer, Full Stack (Payments Platform)"
REST = " with 9+ years of experience building merchant web apps and the services behind them for fintech companies."
OPENINGS = ["Senior Software Engineer, Full Stack", "Senior Software Engineer, Full Stack,", "Senior Software Engineer",
            "Senior full stack engineer", "Senior Full-Stack Engineer", "A senior software engineer"]


@pytest.mark.parametrize("current,opening", [(current, opening) for current in ("Senior Software Engineer, Full Stack",
                                                                                 FULL_STACK) for opening in OPENINGS]
                         + [(FULL_STACK, FULL_STACK)])
def test_plan_a_a_comma_title_keeps_its_field_in_three_places(current, opening):
    """The model copied the post's comma title as the current job's title: the line under the name, the job's title and
    the summary's first words all say 'Senior Full-Stack Engineer', whatever form the opening took."""
    resume, analysis = drafted(FULL_STACK, "Full-Stack Engineer", current, opening + REST, current,
                               ["Full-Stack Engineer", "Junior Full-Stack Engineer"])
    assert plan_a_titles(resume, analysis) == []
    expected = "Senior Full-Stack Engineer" + ("," if opening.endswith(",") else "") + REST
    assert resume.headline == resume.experience[0].job_title == "Senior Full-Stack Engineer"
    assert resume.summary == expected
    validate.same_title(resume)  # a fix round's draft goes through it again
    assert resume.headline == resume.experience[0].job_title == "Senior Full-Stack Engineer"
    assert resume.summary == expected


@pytest.mark.parametrize("post,general,plain,title", [
    ("Software Engineer, Backend", "Backend Engineer", "Software Engineer", "Backend Engineer"),
    ("Software Engineer II, Backend", "Backend Engineer", "Software Engineer II", "Backend Engineer II"),
    ("Software Developer, iOS", "iOS Developer", "Software Developer", "iOS Developer"),
    ("Senior Software Engineer, Mobile", "Mobile Engineer", "Senior Software Engineer", "Senior Mobile Engineer"),
    # a team or another field: the title as before, and an opening written with it becomes that title, as before
    ("Software Engineer, Payments", "Software Engineer", "Software Engineer", "Software Engineer"),
    ("Senior Software Engineer, Data", "Software Engineer", "Senior Software Engineer", "Senior Software Engineer"),
])
def test_plan_a_each_field_and_a_team(post, general, plain, title):
    """The model copied the post's comma title as the current job's title, and opened the summary with that title, its
    plain role before the comma or its field's title in other capitals: the three places read the same."""
    for opening in (post, plain, title.lower()):
        resume, analysis = drafted(post, general, post, f"{opening} with 9+ years of web work.", post,
                                   [general, f"Junior {general}"])
        plan_a_titles(resume, analysis)
        assert resume.headline == resume.experience[0].job_title == title
        assert resume.summary == f"{title} with 9+ years of web work.", opening


@pytest.mark.parametrize("headline", [FULL_STACK, "Senior Software Engineer, Full Stack"])
@pytest.mark.parametrize("opening", OPENINGS)
def test_plan_b_the_headline_and_the_opening_keep_the_field_and_the_own_titles_stay(headline, opening):
    """Plan B: the line under the name and the summary's first words say the post's role, 'Senior Full-Stack Engineer',
    and every job keeps the person's own title word for word, whatever its comma; the person's own 'Senior Software
    Engineer, Full Stack' is that role, so the line is not marked for them to check."""
    own = ["Senior Software Engineer, Full Stack", "Software Engineer, Payments", "Junior Developer"]
    resume, analysis = drafted(FULL_STACK, "Full-Stack Engineer", headline, opening + REST, "Senior Engineer",
                               ["Engineer", "Engineer"], own)
    assert plan_b_titles(resume, analysis) == []
    assert resume.headline == "Senior Full-Stack Engineer"
    assert resume.summary == "Senior Full-Stack Engineer" + ("," if opening.endswith(",") else "") + REST
    assert [exp.job_title for exp in resume.experience] == own
    assert validate.headline_flag(resume) == []


@pytest.mark.parametrize("own,headline,flagged", [
    ("Senior Software Engineer, Full Stack", "Senior Full-Stack Engineer", False),  # the same role, with its field
    ("Software Engineer, Backend", "Software Engineer", False),  # the own title without its field: as before
    ("Software Engineer, Backend", "Backend Engineer", False),
    ("Software Engineer, Payments", "Software Engineer", False),
    ("Software Engineer, Payments", "Backend Engineer", True),  # another role: the person checks it
    ("Senior Data Engineer", "Senior Full-Stack Engineer", True),
])
def test_plan_b_the_headline_flag_reads_a_comma_title_with_or_without_its_field(own, headline, flagged):
    resume, _analysis = drafted("Software Engineer", "Software Engineer", headline, f"{headline} with 9+ years.",
                                own, ["Engineer", "Engineer"], [own, "Engineer", "Engineer"])
    validate.keep_titles(resume)
    assert bool(validate.headline_flag(resume)) is flagged


@pytest.mark.parametrize("headline", ["Senior Software Engineer", "Software Engineer"])
@pytest.mark.parametrize("plan", ["A", "B"])
def test_a_plain_headline_on_a_comma_post_is_never_mixed(headline, plan):
    """A model headline of the plain role on a 'Software Engineer, Backend' post stays as it is: never 'Senior Backend
    Software Engineer' or 'Backend Software Engineer' (_keep_posting_headline adds only a dropped broad field)."""
    resume, analysis = drafted("Software Engineer, Backend", "Software Engineer", headline,
                               f"{headline} with 9+ years of web work.", headline,
                               ["Software Engineer", "Junior Software Engineer"],
                               [headline, "Software Engineer", "Junior Software Engineer"] if plan == "B" else None)
    validate.general_role_fixes(resume, analysis)
    assert resume.headline == headline
    (plan_b_titles if plan == "B" else plan_a_titles)(resume, analysis)
    assert resume.headline == headline and resume.summary == f"{headline} with 9+ years of web work."
    assert validate.common_title(analysis) == ("", "") and validate.specialty(analysis) == ""


def test_the_other_title_steps_read_a_comma_title_with_its_field():
    """A level number stays with the role (role_level_fixes finds the current title's 'II' in its field's form), a
    comma post is never a special title, and the career path leads to its field's title."""
    analysis = JDAnalysis(target_role="Backend Engineer II", general_role="Backend Engineer", seniority="Mid",
                          domain="Payments", must_have_skills=[], nice_to_have_skills=[], keywords=[])
    resume, _ = drafted("Backend Engineer II", "Backend Engineer", "Backend Engineer II",
                        "Backend Engineer II with 9+ years of web work.", "Software Engineer II, Backend",
                        ["Backend Engineer", "Junior Backend Engineer"])
    assert validate.role_level_fixes(resume, analysis) == []  # the current title has the level
    resume.experience[0].job_title = "Software Engineer, Backend"
    assert validate.role_level_fixes(resume, analysis) == [
        ("Headline: wrote 'Backend Engineer' instead of the posting's level 'Backend Engineer II', which is not your "
         "title."),
        ("Summary: wrote 'Backend Engineer' instead of the posting's level 'Backend Engineer II', which is not your "
         "title.")]
    validate.same_title(resume)
    assert resume.headline == resume.experience[0].job_title == "Backend Engineer"
    assert resume.summary == "Backend Engineer with 9+ years of web work."
    for post, general in ((FULL_STACK, "Full-Stack Engineer"), ("Software Engineer, Backend", "Backend Engineer"),
                          ("Software Developer, iOS", "iOS Developer")):
        posted = JDAnalysis(target_role=post, general_role=general, seniority="Senior", domain="Payments",
                            must_have_skills=[], nice_to_have_skills=[], keywords=[])
        assert validate.common_title(posted) == ("", "") and validate.specialty(posted) == ""
        assert validate.target_titles(posted) == [general]


def test_a_level_note_quotes_the_title_a_plain_opening_becomes():
    """Plan A: an opening written as the plain role of a comma title becomes that title (same_title), so the note on a
    level taken out of it quotes the title the summary now opens with."""
    analysis = JDAnalysis(target_role="Software Engineer II", general_role="Software Engineer", seniority="Mid",
                          domain="Payments", must_have_skills=[], nice_to_have_skills=[], keywords=[])
    resume, _ = drafted("Software Engineer II", "Software Engineer", "Software Engineer II",
                        "Software Engineer II with 9+ years of web work.", "Software Engineer, Backend",
                        ["Software Engineer", "Junior Software Engineer"])
    notes = validate.role_level_fixes(resume, analysis)
    validate.same_title(resume)
    assert resume.summary == "Backend Engineer with 9+ years of web work." and resume.headline == "Backend Engineer"
    assert notes[-1] == ("Summary: wrote 'Backend Engineer' instead of the posting's level 'Software Engineer II', "
                         "which is not your title.")


def three_titles(first: str, headline: str, summary: str) -> Resume:
    """Taylor's resume whose current job's title (Plan A's suggestion, Plan B's own) is `first`, under `headline`."""
    titles = [first, "Backend Engineer", "Junior Backend Engineer"]
    return Resume(profile=taylor(titles), headline=headline, summary=summary, skills=[],
                  experience=[ResumeExperience(company_index=i, job_title=title, bullets=["Built 3 APIs."])
                              for i, title in enumerate(titles)])


@pytest.mark.parametrize("plan", ["A", "B"])
@pytest.mark.parametrize(("written", "opening"), [
    ("Software Engineer, Backend", "Senior Software Engineer, Backend"),  # a level more
    ("Senior Software Engineer, Backend", "Software Engineer, Backend"),  # a level less
    ("Sr. Software Engineer, Backend", "Senior Software Engineer, Backend"),  # the level spelled out
    ("Senior Software Engineer, Full Stack", "Senior Software Engineer, Fullstack"),  # the field written another way
    ("Senior Software Engineer, Backend", "A Senior Software Engineer, Back End"),
    ("Software Engineer 2, Backend", "Software Engineer II, Backend"),
    ("Software Engineer, Backend, Senior", "Senior Software Engineer, Backend"),
    # brackets other than the title's: they stay after it
    ("Senior Software Engineer, Full Stack (Payments Platform)", "Senior Software Engineer, Full Stack (Payments)"),
])
def test_a_comma_opening_written_a_little_differently_never_repeats_the_field(plan, written, opening):
    """The model copied the post's comma title (Plan A: as the current job's title; Plan B: as the headline) and
    opened the summary with it in a slightly different form: the opening becomes the title, never 'Backend Engineer,
    Backend with ...'."""
    title, rest = validate._title_core(written), " with 9+ years of experience building payment APIs."
    resume = three_titles(written, written, opening + rest)
    if plan == "A":
        validate.same_title(resume)
    else:
        validate.same_headline(resume, written)
    kept = re.search(r" \([^)]*\)$", opening)
    assert resume.headline == title and resume.summary == title + (kept.group(0) if kept else "") + rest


@pytest.mark.parametrize("plan", ["A", "B"])
@pytest.mark.parametrize("opening", ["Senior Software Engineer, Full Stack", "Senior Software Engineer",
                                     "Senior software engineer, full-stack", "A senior software engineer"])
def test_a_fix_rounds_comma_or_plain_opening_takes_the_field_title(plan, opening):
    """After the first draft the headline (and in Plan A the current job's title) already holds the field's title: a fix
    round's summary that opens with the post's comma title or its plain role still opens with that title. So does a
    first draft whose headline follows the HEADLINE example while its summary copies the post's comma title."""
    title, rest = "Senior Full-Stack Engineer", " with 9+ years of experience building payment apps."
    resume = three_titles(title, title, opening + rest)
    if plan == "A":
        validate.same_title(resume)
    else:
        validate.same_headline(resume, title)
    assert resume.headline == title and resume.summary == title + rest


@pytest.mark.parametrize("plan", ["A", "B"])
@pytest.mark.parametrize("opening", [
    "Software Engineer, Payments with",  # a team after the comma
    "Senior Software Engineer, backend and payments systems, with",  # more than the field after the comma
    "Software Engineer (Backend) with",  # brackets, a bar or a colon: the cleaned text keeps them
    "Senior Software Engineer | Backend with",
    "Senior Software Engineer: backend with",
    "Software Engineering lead with",  # longer words
    "Software Engineers with",
    "Senior Software Developer with",  # another noun
])
def test_a_field_title_leaves_any_other_opening_as_it_is(plan, opening):
    """A field's title takes the place of the generic role only with that field after its comma, or alone before
    'with': never 'Senior Backend Engineer, Payments with ...' or 'Senior Backend Engineer (Backend) with ...'."""
    summary = f"{opening} 9+ years of experience building payment APIs."
    resume = three_titles("Senior Backend Engineer", "Senior Backend Engineer", summary)
    if plan == "A":
        validate.same_title(resume)
    else:
        validate.same_headline(resume, "Senior Backend Engineer")
    assert resume.summary == summary


@pytest.mark.parametrize(("own", "headline", "v52", "v53"), [
    ("Software Engineer, Backend", "Backend Engineer", ["verify"], []),
    ("Senior Software Engineer, Full Stack", "Senior Full-Stack Engineer", ["verify"], []),
    ("Software Engineer", "Software Engineer, Backend", [], ["verify"]),  # a headline the person typed
    ("Software Engineer, Backend", "Software Engineer", [], []),
    ("Software Engineer, Backend – Payments", "Backend Engineer", ["verify"], []),  # an en dash is a dash
    ("Backend Engineer — Payments", "Backend Engineer", ["verify"], []),  # so is an em dash
    ("Software Engineer, Payments", "Backend Engineer", ["verify"], ["verify"]),  # another role
])
def test_a_saved_runs_headline_flag_reads_as_it_did(own, headline, v52, v53):
    """Plan B: run_checks marks the line under the name again after any edit or tick. A run made before prompt v53
    reads both titles as it did then, without a comma's field and with the person's own dashes; a run made since, or a
    new one, reads them with the field, and the person's own title as the resume's text is written (a dash is a
    dash)."""
    resume = three_titles(own, headline, f"{headline} with 9+ years.")
    for version, expected in (("v52", v52), ("", v52), ("v53", v53), (None, v53)):
        found = [f.level for f in validate.claim_flags(resume, "post", "", "", "B", version) if f.section == "headline"]
        assert found == expected, (version, found)
        assert [f.level for f in validate.headline_flag(resume, version)] == expected


@pytest.mark.parametrize(("version", "flagged"), [("v52", True), ("", True), ("v53", False)])
def test_run_checks_gives_the_headline_flag_the_runs_version(version, flagged):
    """A saved Plan B run is checked as it was: resume_checks hands claim_flags the run's own prompt version."""
    resume = three_titles("Software Engineer, Backend", "Backend Engineer",
                          "Backend Engineer with 9+ years of experience building payment APIs.")
    analysis = JDAnalysis(target_role="Backend Engineer", general_role="Backend Engineer", seniority="Mid",
                          domain="Payments", must_have_skills=["APIs"], nice_to_have_skills=[], keywords=["APIs"])
    result = TailorResult(requested_model="demo-concise", resume=resume, analysis=analysis, jd="Backend Engineer post",
                          prompt_version=version, plan="B", metrics_mode="estimate", spelling="us", page_target=1,
                          style=design_style("Letter"))
    tailor.run_checks(result, result.jd)
    assert bool([flag for flag in result.flags if flag.section == "headline"]) is flagged


def test_a_plan_b_level_note_quotes_the_headline_as_it_prints():
    """Plan B: the model wrote the post's level into a comma headline and opening ('Software Engineer II, Backend'); the
    level goes, and the note quotes the role as same_headline then prints it: 'Backend Engineer'."""
    analysis = JDAnalysis(target_role="Software Engineer II", general_role="Software Engineer", seniority="Mid",
                          domain="Payments", must_have_skills=[], nice_to_have_skills=[], keywords=[])
    resume = three_titles("Software Engineer, Backend", "Software Engineer II, Backend",
                          "Software Engineer II, Backend with 9+ years of experience building payment APIs.")
    written = resume.headline
    notes = validate.role_level_fixes(resume, analysis, "B")
    validate.same_headline(resume, written)
    assert resume.headline == "Backend Engineer" and resume.summary.startswith("Backend Engineer with ")
    assert notes == [f"{field}: wrote 'Backend Engineer' instead of the posting's level 'Software Engineer II', which "
                     "is not your title." for field in ("Headline", "Summary")]
    # a plain headline's note is as before: the role as it was held
    resume = three_titles("Software Engineer", "Software Engineer II", "Software Engineer II with 9+ years of work.")
    assert validate.role_level_fixes(resume, analysis, "B") == [
        f"{field}: wrote 'Software Engineer' instead of the posting's level 'Software Engineer II', which is not your "
        "title." for field in ("Headline", "Summary")]


# ------------------------------------------------------------------ whole runs that write the comma form
COMMA_POST = ("Senior Software Engineer, Full Stack (Payments Platform) at Fabrikam. You will build the merchant "
              "dashboard in React and TypeScript and the Node.js services behind it, with PostgreSQL, Docker and CI/CD "
              "on AWS, and write Jest tests for each release. 5+ years of experience required. Nice to have: GraphQL.")


class CommaTitle(LLMClient):
    """The demo, whose first draft copies the post's comma title: the analysis names it with its common title, the
    headline is the title without its brackets, the summary opens with it and, in Plan A, the current job's title is
    it too (the older titles in its field). A fix round keeps the draft's headline, summary and titles (the demo's own
    would be its plain 'Senior Software Engineer')."""

    def __init__(self, inner):
        self.inner = inner

    async def generate_structured(self, **kwargs):
        result = await self.inner.generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_revision":
            result.data.update(headline="", summary="", titles=[])
        if kwargs["schema_name"] == "tailor_output" and RETRY_MARKER not in kwargs["user"]:
            data, comma = result.data, "Senior Software Engineer, Full Stack"
            data["jd_analysis"].update(target_role=FULL_STACK, general_role="Full-Stack Engineer")
            sections = data["sections"]
            sections["headline"] = comma
            sections["summary"] = comma + " with " + sections["summary"].split(" with ", 1)[1]
            if (kwargs.get("context") or {}).get("plan") != "B":
                for exp, title in zip(sections["experience"], [comma, "Full-Stack Engineer",
                                                               "Junior Full-Stack Engineer"]):
                    exp["job_title"] = title
        return result


@pytest.mark.parametrize("plan", ["A", "B"])
def test_a_whole_run_that_copies_the_comma_title_keeps_its_field(router, db, registry, plan):
    profile = taylor(["Senior Software Engineer, Full Stack", "Software Engineer, Payments", "Junior Developer"])
    for company in profile.companies:
        company.bullets = [f"Built the {company.name} order screens in TypeScript for 300 stores."]
    router.overrides["demo-concise"] = CommaTitle(FakeClient(registry.get("demo-concise")))
    result = asyncio.run(tailor.run_tailor(router, db, profile=profile, profile_id=None, jd=COMMA_POST,
                                           model_id="demo-concise", save=False, plan=plan))
    assert result.status == "ok", result.error
    resume = result.resume
    assert resume.headline == "Senior Full-Stack Engineer"
    assert resume.summary.startswith("Senior Full-Stack Engineer with ")
    titles = [exp.job_title for exp in resume.experience]
    if plan == "A":
        assert titles[0] == "Senior Full-Stack Engineer"
    else:  # the person's own titles, word for word, on the page too
        assert titles == [company.job_title for company in profile.companies]
        assert not [flag for flag in result.flags if flag.section == "headline"]
        text = " ".join(PdfReader(io.BytesIO(render_resume_pdf(resume, result.style)[0])).pages[0].extract_text()
                        .split())
        assert "Senior Software Engineer, Full Stack" in text and "Software Engineer, Payments" in text


LONG_REST = (" with 9+ years of experience building merchant dashboards, payment screens and the Node.js services "
             "behind them for retail, fintech and logistics companies in many regions. Built React and TypeScript "
             "screens with Node.js and PostgreSQL for 300 stores, cutting failed card payments from 3.1% to 0.9% "
             "across every region. Added Jest tests and CI/CD with Docker on AWS for 12 teams, cutting release time "
             "from 41 to 12 minutes, and moved order data for the finance and support teams.")
FIXED_REST = (" with 9+ years of experience building merchant dashboards and the services behind them for retail and "
              "fintech companies. Built React and TypeScript screens on Node.js and PostgreSQL, cutting failed card "
              "payments from 3.1% to 0.9% for 300 stores. Added Jest tests and CI/CD with Docker on AWS, cutting "
              "release time from 41 to 12 minutes.")


class CommaFixRound(CommaTitle):
    """CommaTitle, whose first draft's summary takes 5 lines, so the fix round is asked: it keeps the draft's headline
    and titles (by then the field's title) and writes the summary again, opening with `opening`: the post's comma title
    or its plain role, as a model that reads the post again may."""

    def __init__(self, inner, opening: str):
        super().__init__(inner)
        self.opening = opening

    async def generate_structured(self, **kwargs):
        result = await super().generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output" and RETRY_MARKER not in kwargs["user"]:
            sections = result.data["sections"]
            sections["summary"] = sections["headline"] + LONG_REST
        if kwargs["schema_name"] == "tailor_revision":
            result.data.update(summary=self.opening + FIXED_REST)
        return result


@pytest.mark.parametrize("opening", ["Senior Software Engineer, Full Stack", "Senior Software Engineer"])
@pytest.mark.parametrize("plan", ["A", "B"])
def test_a_whole_run_whose_fix_round_writes_the_comma_title_again_keeps_the_field(router, db, registry, plan, opening):
    """A whole run: the first draft copies the post's comma title, and its fix round writes the summary again with the
    post's comma title or its plain role, while the headline (and in Plan A the current job's title) already holds the
    field's title. The run ends with one title on the line under the name and at the start of the summary."""
    profile = taylor(["Senior Software Engineer, Full Stack", "Software Engineer, Payments", "Junior Developer"])
    for company in profile.companies:
        company.bullets = [f"Built the {company.name} order screens in TypeScript for 300 stores."]
    router.overrides["demo-concise"] = CommaFixRound(FakeClient(registry.get("demo-concise")), opening)
    result = asyncio.run(tailor.run_tailor(router, db, profile=profile, profile_id=None, jd=COMMA_POST,
                                           model_id="demo-concise", save=False, plan=plan, time_limit=0))
    assert result.status == "ok" and result.retries == 1, result.error
    resume = result.resume
    assert resume.headline == "Senior Full-Stack Engineer"
    assert resume.summary == "Senior Full-Stack Engineer" + FIXED_REST
    titles = [exp.job_title for exp in resume.experience]
    assert titles == (["Senior Full-Stack Engineer", "Full-Stack Engineer", "Junior Full-Stack Engineer"] if plan == "A"
                      else [company.job_title for company in profile.companies])


# ------------------------------------------------------------------ the rewrite pass and the admin's note
FIVE_LINES = ("Senior Data Engineer with 10+ years of experience building ETL pipelines and Airflow workflows for "
              "product and operations organizations in logistics, retail and healthcare. Built ETL pipelines in Python "
              "with SQL and Spark for 38 internal teams, cutting failed nightly runs from 101 to 83 a month. Launched "
              "self-service reporting for 12.4K active users, cutting answer times from 62 to 49 hours, and fixed "
              "failures across AWS, Snowflake and Docker systems for the finance and claims teams.")


def test_the_rewrite_line_asks_for_what_the_candidate_builds(router, db, registry, layout_three):
    """A summary over its 4 lines is asked back in 3 sentences whose first gives the role with its years and what the
    candidate builds, and an industry only when it is the job's own or the post asks for it (prompt v54)."""
    def five_lines(sections):
        sections["summary"] = FIVE_LINES.replace("Senior Data Engineer", sections["headline"], 1)

    client = Rewrites(FakeClient(registry.get("demo-concise")), five_lines)
    router.overrides["demo-concise"] = client
    profile = taylor(["Senior Data Engineer", "Data Engineer", "Data Analyst"])
    result = asyncio.run(tailor.run_tailor(router, db, profile=profile, profile_id=None, jd=SINCE_POST,
                                           model_id="demo-concise", save=False, time_limit=0))
    assert result.status == "ok" and result.retries == 1, result.error
    found = re.search(r"The summary takes (\d) lines: it has (\d+) words; cut it to about (\d+) words on three full "
                      r"lines \(about \d+-\d+ characters\), in 3 sentences: "
                      r"the role with its years and what the candidate builds \(an industry only when it is the "
                      r"job's own or the JD asks for it\), the post's must-haves "
                      r"as hands-on work, and the strongest figure with the post's other areas \(SUMMARY rule\)\.",
                      client.fix_round())
    assert found and found.group(1) == "5", client.fix_round()
    assert "the role with its years and industries" not in client.fix_round()
    assert "what the candidate builds and the industries" not in client.fix_round()


def test_the_admins_note_stays_so_saved_runs_keep_theirs(layout_three):
    resume, _analysis, _post = post_resume("backend", FIVE_LINES)
    notes = {version: [w for w in tailor.reviewer_warnings(resume, prompt_version=version)
                       if w.startswith("The summary takes")] for version in (None, "v53", "v52")}
    assert notes[None] == notes["v53"] == notes["v52"] == [
        (f"The summary takes 5 lines ({validate.word_count(FIVE_LINES)} words): aim for at most 4 lines, 45-60 "
         "words (the role and its years, the post's must-haves as hands-on work, the strongest figure).")]


# ------------------------------------------------------------------ the README, in plain words
def test_the_readme_says_the_opening_follows_the_post_and_comma_titles_keep_their_field():
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    for phrase in (
        "The first sentence always says what you build, after your title and your years (computed from your dates).",
        "It follows the post: only backend work for a backend job;",
        "both the front end and the back end for a full-stack job, when your bullets show both;",
        'for a plain "Software Engineer" job, the kind of work the post asks for most',
        "It names the kind of system, not the tools: the second sentence names the tools.",
        "When the field of your title began later in your career, your years in that field come first",  # v56
        ('If those years cannot be given, it says "now building ..." ("10+ years of experience, now building LLM '
         'agents"), so your total years never read as years in that field.'),
        ('Check it before you send: if it does not hold, remove it and write "now" before what you build. Check any '
         "other number of years in the summary too."),
        ('On that line and in the summary, a "Software Engineer" or "Software Developer" title with a backend, '
         'front-end, full-stack, mobile, iOS or Android field after a comma keeps that field: "Software Engineer, '
         'Backend" gives "Backend Engineer", and "Senior Software Engineer, Full Stack" gives "Senior Full-Stack '
         'Engineer".'),
        ('Anything else after the comma, such as a team or another field, is left out: "Software Engineer, Payments" '
         'and "Software Engineer, Data" both give "Software Engineer".'),
        "In Plan B, your own job titles below stay exactly as your resume writes them.",
    ):
        assert phrase in readme, phrase
    for gone in (("The first says your title and your years (computed from your dates), and, when the post's main kind "
                  "of work began later in your career, your years in that work."),
                 "a title with a comma keeps its field", "A team after the comma is left out"):
        assert gone not in readme, gone
    # what the README says the app does
    for title, core in (("Software Engineer, Backend", "Backend Engineer"),
                        ("Senior Software Engineer, Full Stack", "Senior Full-Stack Engineer"),
                        ("Software Engineer, Payments", "Software Engineer"),
                        ("Software Engineer, Data", "Software Engineer")):
        assert validate._title_core(title) == core
