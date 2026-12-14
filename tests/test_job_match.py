"""The resume written for the job (prompt v54, the owner's choices) and the Tailor page's "Check before you send" list.

A review of a Plan B resume for a sports-video full-stack post found what the app did wrong itself: an industry the job
is not in on the line under the name and in the summary, a post's term ("agentic engineering") attached to other work,
an AI coding tool a bullet names missing from the skills, a job opening with its biggest figure instead of the work the
post asks for most, specialist tools the post's readers would not know, and the post's people and documentation left
out. The owner chose: the app fixes what it can, and the result lists what the job asks for that the resume does not
show and what was added to match it, for the person to check ("write and mark"). Every person, employer and figure here
is invented."""
import asyncio
import shutil
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main, prompts
from app.llm.base import LLMClient
from app.llm.fake_client import FakeClient
from app.pipeline import rules, tailor, validate
from app.pipeline.tailor import run_tailor
from app.schemas import (
    Certification,
    Company,
    Contact,
    Education,
    Flag,
    JDAnalysis,
    Profile,
    Resume,
    ResumeExperience,
    SkillGroup,
    TailorResult,
)
from app.storage.db import Database

from .conftest import ADMIN_EMAIL, ADMIN_PASSWORD, USER_PASSWORD, add_user, log_in
from .test_link_choice import DOM, TAILOR_PAGE, node_run
from .test_plan_b import resume_text, upload

SPORTS = "Sports video technology"
POST = ("Senior Software Engineer at Tailspin Sports. Tailspin Sports builds video tools for sports teams and leagues. "
        "You will build full-stack features in TypeScript, React and GraphQL on AWS, and own CI/CD for the web app. "
        "You will use AI coding tools such as Claude Code and Copilot throughout development (agentic engineering). "
        "You will work with product managers, designers and QA, review code, pair with other engineers and write "
        "documentation. Requirements: 5+ years of experience with TypeScript, React, GraphQL, AWS and CI/CD. "
        "Preferred: C#, MongoDB, React Native.")
# (employer, own title, start, end, own bullets): the most recent job's work was AI product work in healthcare
JOBS = [
    ("Northwind Labs", "Senior Software Engineer", "Mar 2022", "Present", [
        "Built the patient intake app in Next.js and React with a GraphQL API on AWS for 40 clinics.",
        "Added an AI reply assistant that routed agent steps to a smaller model, cutting LLM token cost 30%."]),
    ("Bluefin Commerce", "Software Engineer", "Jun 2019", "Feb 2022", [
        "Wrote the order services in Python and PostgreSQL for 300 stores.", "Cut API latency from 912 to 684 ms."]),
    ("Contoso", "Software Engineer", "Jul 2016", "May 2019", [
        "Built weekly sales dashboards for the regional managers.", "Cleaned the sales data in SQL every week."]),
]


def taylor(jobs: list[tuple] = JOBS) -> Profile:
    return Profile(
        name="Taylor Quinn",
        contact=Contact(email="taylor@example.com", phone="(555) 010-2030", location="Austin, TX"),
        companies=[Company(name=name, job_title=title, start=start, end=end, mode="Remote", bullets=list(bullets))
                   for name, title, start, end, bullets in jobs],
        education=[Education(school="Tailspin University", degree="B.S.", field="Computer Science", end="2012")])


SUMMARY = ("Senior Software Engineer with 10+ years of experience building web front ends and the APIs behind them "
           "for healthcare companies. Built React and GraphQL apps on AWS in production with designers, cutting "
           "intake errors from 41 to 6 a week. Rolled out the intake app to 40 clinics, and worked across TypeScript "
           "and CI/CD systems.")
BULLETS = [
    ("Built the TypeScript and React intake app with product managers, writing its documentation and cutting intake "
     "errors from 41 to 6 a week."),
    "Wrote the GraphQL API on AWS with Copilot and Claude Code, shipping 23 releases a quarter without rollbacks.",
]


def resume_of(specialties: list[str] | None = None, skills: list[SkillGroup] | None = None,
              bullets: list[str] | None = None, summary: str = SUMMARY, profile: Profile | None = None) -> Resume:
    profile = profile or taylor()
    return Resume(
        profile=profile, headline="Senior Software Engineer", specialties=specialties or [], summary=summary,
        skills=skills if skills is not None else [
            SkillGroup(category="Languages", skills=["TypeScript", "SQL", "React", "Node.js"]),
            SkillGroup(category="Tools and Platforms", skills=["GraphQL", "AWS", "Copilot", "Jest", "Docker"]),
            SkillGroup(category="Practices", skills=["CI/CD", "Code Review", "Pair Programming"])],
        experience=[ResumeExperience(company_index=0, job_title="Senior Software Engineer",
                                     bullets=list(bullets if bullets is not None else BULLETS)),
                    *(ResumeExperience(company_index=i, job_title=c.job_title, bullets=list(c.bullets))
                      for i, c in enumerate(profile.companies) if i)])


def rows(resume: Resume) -> list[list[str]]:
    return [group.skills for group in resume.skills]


# ------------------------------------------------------------------ 1. an industry only when it is the job's own
FOUR = ["React", "GraphQL", "AWS", "Healthcare"]
LEFT_OUT = "Specialties: left out 'Healthcare' (an industry this job is not in)."


def test_an_industry_the_job_is_not_in_leaves_the_line_under_the_name():
    resume = resume_of(FOUR)
    notes = rules.clean_specialties(resume, (), "", None, domain=SPORTS)
    assert resume.specialties == ["React", "GraphQL", "AWS"] and notes == [LEFT_OUT]


@pytest.mark.parametrize("domain", ["Healthcare", "healthcare technology", "Digital health", "HEALTHCARE SAAS"])
def test_the_jobs_own_industry_stays(domain):
    resume = resume_of(FOUR)
    assert rules.clean_specialties(resume, (), "", None, domain=domain) == [] and resume.specialties == FOUR


@pytest.mark.parametrize("version", ["v53", "v52", "v45", ""])
def test_a_run_made_before_v54_keeps_its_industry(version):
    resume = resume_of(FOUR)
    notes = rules.clean_specialties(resume, (), "", version, domain=SPORTS)
    assert not any("an industry this job is not in" in note for note in notes)
    if validate.stronger_summary(version):  # 4 kept since v52 (3 before: its own note leaves the 4th out)
        assert notes == [] and resume.specialties == FOUR
    made = resume_of(FOUR)
    assert rules.clean_specialties(made, (), "", "v54", domain=SPORTS) == [LEFT_OUT]


def test_an_empty_domain_drops_nothing():
    """A run saved without a domain (an older one) is never read against one."""
    for domain in ("", "   "):
        resume = resume_of(FOUR)
        assert rules.clean_specialties(resume, (), "", None, domain=domain) == [] and resume.specialties == FOUR
    resume = resume_of(FOUR)
    assert rules.clean_specialties(resume, (), "", None) == [] and resume.specialties == FOUR  # no domain given


@pytest.mark.parametrize("industry", ["Health Tech", "HealthTech", "FinTech", "Financial Services", "E-commerce",
                                      "Ecommerce", "Retail", "EdTech", "Logistics", "Real Estate",
                                      "Healthcare Industry", "Banking", "Insurance", "Supply Chain", "Oil and Gas",
                                      "Medical"])
def test_each_industry_word_or_phrase_leaves_for_another_industry(industry):
    summary = SUMMARY.replace("for healthcare companies", f"for {industry.lower()} companies")
    resume = resume_of(["React", "GraphQL", industry], summary=summary)
    assert rules.clean_specialties(resume, (), "", None, domain=SPORTS) == [
        f"Specialties: left out '{industry}' (an industry this job is not in)."]
    assert resume.specialties == ["React", "GraphQL"]


@pytest.mark.parametrize(("industry", "domain"), [
    ("Sports", SPORTS), ("Sports", "Sport"), ("Health Tech", "Healthcare"), ("FinTech", "Financial services"),
    ("E-commerce", "Ecommerce marketplace"), ("Ecommerce", "E-commerce"), ("Defence", "defense technology"),
    ("Media", "Sports media"), ("Gaming", "Video games and gaming"), ("Healthcare", "Health insurance"),
    ("Healthcare", "Medical devices"), ("Logistics", "Supply chain software"), ("Oil and Gas", "Energy"),
    ("FinTech", "Consumer finance")])
def test_the_domain_names_the_industry_in_any_of_its_forms(industry, domain):
    summary = SUMMARY.replace("for healthcare companies", f"for {industry.lower()} companies")
    resume = resume_of(["React", industry], summary=summary)
    assert rules.clean_specialties(resume, (), "", None, domain=domain) == []
    assert resume.specialties == ["React", industry]


@pytest.mark.parametrize("area", ["Video Streaming", "Media Pipelines", "Payments APIs", "Search & Retail Data",
                                  "Education Platforms", "Live Video"])
def test_an_area_that_only_holds_an_industry_word_stays(area):
    """Only a specialty that is an industry is read for one: a skill area keeps its place."""
    summary = SUMMARY + f" Also built {area.lower()}."
    resume = resume_of(["React", area], summary=summary)
    assert rules.clean_specialties(resume, (), "", None, domain=SPORTS) == [] and resume.specialties == ["React", area]


def test_a_joined_specialty_with_another_industry_leaves():
    """'AI Agents & Healthcare' would still print 'Healthcare' under the name of a sports-video applicant."""
    summary = SUMMARY + " Built AI agents too."
    resume = resume_of(["React", "AI Agents & Healthcare"], summary=summary)
    assert rules.clean_specialties(resume, (), "", None, domain=SPORTS) == [
        "Specialties: left out 'AI Agents & Healthcare' (an industry this job is not in)."]
    assert resume.specialties == ["React"]


class Wrapped(LLMClient):
    """The demo model, with what a test changes in its answers (`draft`: the first draft's data, changed in place;
    `fix`: the rewrite pass's, or None to keep the demo's own)."""

    def __init__(self, inner, draft=None, fix=None):
        self.inner, self.draft, self.fix = inner, draft, fix

    async def generate_structured(self, **kwargs):
        result = await self.inner.generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output" and self.draft:
            self.draft(result.data)
        if kwargs["schema_name"] == "tailor_revision" and self.fix is not None:
            result.data = self.fix
        return result


HEALTH_POST = ("Senior Data Engineer at Fabrikam. You will build ETL pipelines with Python, SQL, Airflow and Spark on "
               "AWS and Snowflake for our healthcare clients, mentor engineers, and work with stakeholders. We use "
               "Agile, CI/CD and Docker. 5+ years of experience required.")


def run(router, registry, model="demo-concise", jd=HEALTH_POST, profile=None, **kw):
    return asyncio.run(run_tailor(router, None, profile=profile or taylor(), profile_id=None, jd=jd, model_id=model,
                                  save=False, **kw))


@pytest.mark.parametrize("model", ["demo-concise", "demo-detailed"])
def test_a_run_reads_the_specialties_against_its_own_domain(router, registry, monkeypatch, model):
    """Both readings of the specialties in a run (after the draft, and after bullets were removed for the page) get
    the analysis's domain: a healthcare post keeps 'Healthcare', a sports one does not."""
    seen: list[str | None] = []
    original = rules.clean_specialties

    def recorded(*args, **kw):
        seen.append(kw.get("domain"))
        return original(*args, **kw)

    monkeypatch.setattr(tailor.rules, "clean_specialties", recorded)
    own = run(router, registry, model)
    assert own.status == "ok" and own.analysis.domain == "Healthcare"
    assert own.resume.specialties[-1] == "Healthcare" and not any(n == LEFT_OUT for n in own.notes)

    def sports(data):  # a model that reads the post as sports-video work but writes the healthcare line anyway
        data["jd_analysis"]["domain"] = SPORTS

    seen.clear()
    router.overrides[model] = Wrapped(FakeClient(registry.get(model)), sports)
    other = run(router, registry, model)
    assert other.status == "ok" and other.analysis.domain == SPORTS
    assert "Healthcare" not in other.resume.specialties and LEFT_OUT in other.notes
    assert seen and set(seen) == {SPORTS}
    if model == "demo-detailed":  # its draft is too long: bullets were removed, and the specialties read again
        assert len(seen) >= 2


# ------------------------------------------------------------------ 4. every AI coding tool the bullets name
def test_an_ai_coding_tool_a_bullet_names_joins_the_row_of_the_other_right_after_it():
    resume = resume_of(FOUR)
    notes = rules.add_ai_coding_tools(resume)
    assert rows(resume)[1] == ["GraphQL", "AWS", "Copilot", "Claude Code", "Jest", "Docker"]
    assert notes == ["Skills: added Claude Code after Copilot, as the bullets or the summary name it."]
    assert rules.add_ai_coding_tools(resume) == [] and rows(resume)[1].count("Claude Code") == 1  # once


def test_more_tools_follow_in_the_order_the_text_names_them():
    bullets = [BULLETS[0], "Wrote the GraphQL API with Cursor and Claude Code on AWS, shipping 23 releases a quarter."]
    resume = resume_of(bullets=bullets, summary=SUMMARY + " Reviewed AI-written code from Windsurf and Codex.")
    notes = rules.add_ai_coding_tools(resume)
    assert rows(resume)[1] == ["GraphQL", "AWS", "Copilot", "Cursor", "Claude Code", "Windsurf", "Codex", "Jest",
                               "Docker"]
    assert notes == [("Skills: added Cursor, Claude Code, Windsurf and Codex after Copilot, as the bullets or the "
                      "summary name them.")]


def test_no_row_of_ai_coding_tools_adds_nothing():
    skills = [SkillGroup(category="Languages", skills=["TypeScript", "SQL"]),
              SkillGroup(category="Tools", skills=["GraphQL", "AWS", "Jest"])]
    resume = resume_of(skills=skills)
    assert rules.add_ai_coding_tools(resume) == []
    assert rows(resume) == [["TypeScript", "SQL"], ["GraphQL", "AWS", "Jest"]]


@pytest.mark.parametrize(("listed", "named"), [
    ("Claude Code", "Claude Code"), ("GitHub Copilot", "Copilot"), ("Copilot", "GitHub Copilot"),
    ("Github Copilot", "GitHub Copilot"), ("Cursor", "Cursor")])
def test_a_tool_already_listed_is_not_added_twice(listed, named):
    """'GitHub Copilot' and 'Copilot' are one tool; a tool listed in any row counts (the row of AI tools here lists
    another one)."""
    other = "Cursor" if "copilot" in listed.lower() else "Copilot"
    skills = [SkillGroup(category="Languages", skills=["TypeScript", listed]),
              SkillGroup(category="Tools", skills=["GraphQL", other])]
    bullets = [BULLETS[0], f"Wrote the GraphQL API on AWS with {named}, shipping 23 releases a quarter."]
    resume = resume_of(skills=skills, bullets=bullets)
    before = rows(resume)
    assert rules.add_ai_coding_tools(resume) == [] and rows(resume) == before


@pytest.mark.parametrize("words", [
    "Added cursor-based pagination to the GraphQL API",
    "Added Cursor-based pagination to the GraphQL API",
    "Moved the report to a database cursor",
    "Replaced the DB cursor loop with one GraphQL query",
    "Read the old CodexDB tables into GraphQL",
    "Built the Codexes archive search",
    "Built the codex of team rules",
    "Built the claims Copilot for adjusters",
    "Added Microsoft Copilot to the help desk",
    "Built Copilot Studio agents for HR",
    "Went windsurfing with the team",
])
def test_a_word_in_another_sense_adds_nothing(words):
    bullets = [BULLETS[0], f"{words} for 40 clinics, cutting page loads from 912 to 684 ms."]
    skills = [SkillGroup(category="Tools", skills=["GraphQL", "Claude Code", "Jest"])]
    resume = resume_of(skills=skills, bullets=bullets, summary=SUMMARY)
    assert rules.add_ai_coding_tools(resume) == [] and rows(resume) == [["GraphQL", "Claude Code", "Jest"]]


def test_github_copilot_is_written_as_the_bullet_names_it():
    skills = [SkillGroup(category="Tools", skills=["GraphQL", "Claude Code", "Jest"])]
    bullets = [BULLETS[0], "Wrote the GraphQL API with GitHub Copilot on AWS, shipping 23 releases a quarter."]
    resume = resume_of(skills=skills, bullets=bullets)
    assert rules.add_ai_coding_tools(resume) == [
        "Skills: added GitHub Copilot after Claude Code, as the bullets or the summary name it."]
    assert rows(resume) == [["GraphQL", "Claude Code", "GitHub Copilot", "Jest"]]


@pytest.mark.parametrize("version", ["v53", "v45", ""])
def test_a_run_made_before_v54_keeps_its_skills(version):
    resume = resume_of(FOUR)
    assert rules.add_ai_coding_tools(resume, version) == [] and "Claude Code" not in rows(resume)[1]
    assert rules.add_ai_coding_tools(resume_of(FOUR), "v54")  # since v54


def test_the_list_holds_the_tools_the_owner_named():
    assert {"GitHub Copilot", "Copilot", "Claude Code", "Cursor", "Codex", "Windsurf", "Amazon Q Developer",
            "Gemini Code Assist", "Tabnine"} <= set(rules.AI_CODING_TOOLS)


def test_a_run_lists_the_ai_coding_tool_its_bullets_name(router, registry):
    """build() adds the tool on every draft, before the rows are kept to one line each."""
    def with_tools(data):
        current = data["sections"]["experience"][0]
        current["bullets"][1] = ("Wrote the Airflow DAGs in Python with Claude Code and Copilot, letting 23 teams ship "
                                 "weekly without rollbacks.")
        data["sections"]["skills"][-1]["skills"].insert(0, "Copilot")

    router.overrides["demo-concise"] = Wrapped(FakeClient(registry.get("demo-concise")), with_tools, fix={})
    result = run(router, registry)
    assert result.status == "ok"
    row = next(group.skills for group in result.resume.skills if "Copilot" in group.skills)
    assert "Claude Code" in row
    assert "Skills: added Claude Code after Copilot, as the bullets or the summary name it." in result.notes


# ------------------------------------------------------------------ the prompt (v54), rules 1-7
def section(text: str, name: str) -> str:
    start = text.index(f"\n{name}: ") + 1
    return text[start:text.index("\n\n", start)]


def bullet_rule(text: str, name: str) -> str:
    """One '- NAME: ...' item of the BULLETS rule."""
    start = text.index(f"\n- {name}: ") + 1
    return text[start:text.index("\n", start)]


@pytest.mark.parametrize("metrics", ["estimate", "hints_only"])
@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_prompt_is_v54_with_the_job_match_rules(metrics, plan):
    assert prompts.PROMPT_VERSION == "v54"
    assert validate.made_since("v54", validate.JOB_MATCH) and not validate.made_since("v53", validate.JOB_MATCH)
    text = prompts.tailor_system(metrics, plan=plan)
    assert "{{" not in text
    # 1. an industry after the title only when it is the job's own
    assert ('or the job\'s own industry, only when it is the JD\'s domain ("Healthcare" for a healthcare post), never '
            "another industry the candidate worked in") in section(text, "SPECIALTIES")
    assert 'or an industry the candidate worked in ("Healthcare")' not in text
    # 2. the summary's industries and rules: only the job's own
    assert ("The summary never names a special title's specialty (see COMMON TITLE). It names an industry, or a rule "
            "such as HIPAA, SOC 2 or PCI DSS, only when the job's domain is that industry or the JD asks for it, never "
            "another industry the candidate worked in or its rules.") in section(text, "SUMMARY")
    # 3. a post's term keeps the post's meaning
    ats = bullet_rule(text, "ATS WORDING")
    for phrase in (
        ('A JD term keeps the JD\'s meaning: "agentic engineering", "agentic development" and "agentic coding" mean '
         "building software with AI coding agents (Copilot, Claude Code, Cursor; agent instructions, AI-assisted code "
         "review and tests), while building AI agents into a product (multi-agent systems, RAG, model routing, LLM "
         "cost) is other work."),
        "Never attach a JD term to work it does not describe: show it in the bullet about that work.",
        ('make a modest claim inside the sentence ("with", "using", "alongside") about work it describes, rather than '
         "leaving it out"),
    ):
        assert phrase in ats, phrase
    assert ('each one only for the work it describes (see ATS WORDING: "agentic engineering" only for work built with '
            "AI coding agents)") in section(text, "SUMMARY")
    # 4. every AI coding tool the bullets name is listed
    assert ("List every AI coding tool the bullets or the summary name (GitHub Copilot, Claude Code, Cursor) next to "
            'each other in one row. Never list the people the JD asks the engineer to work with ("product managers", '
            '"designers"): the summary or a bullet shows them.') in section(text, "SKILLS")
    # 5. the first bullet is the work the post asks for most, with that project's size and result
    first = bullet_rule(text, "FIRST BULLET")
    assert ("so make it the work that shows the JD's core must-haves best (for a full-stack post, the front end and "
            "the API behind it): the specific product or system, that same project's size") in first
    assert "A bigger figure from work outside the JD's main area goes in a later bullet." in first
    assert "Check that each job's first bullet is its strongest achievement for the JD's core must-haves" in text
    # step 4 checks rules 1-3 before answering
    assert ("Check that the line under the name and the summary name an industry or a rule only when it is the job's "
            "own (see SPECIALTIES and SUMMARY), and that every JD term sits in the work it describes (see ATS "
            "WORDING).") in text
    # 6. a specialist tool the post does not ask for is said as the work it did
    specialist = ('a specialist tool the JD does not ask for and its reader would not know is said as the work it did '
                  '("keyword and vector search", not "BM25")')
    if plan == "A":
        assert f"Keep each tool believable for that job's dates and business. A{specialist[1:]}." in text
    else:
        assert (f"In the three most recent jobs, {specialist}; older jobs keep their tools as their original bullets "
                "name them.") in text
    # 7. the people the post asks the engineer to work with, and its documentation: written in, and marked
    assert ('Within the 12, add the people the JD asks the engineer to work with ("product managers", "designers", '
            '"QA") and the practices it names ("documentation"), each as the JD writes it, only when the JD names them '
            "in its required qualifications or core responsibilities.") in text
    assert ('The people and the practices step 1 adds ("product managers", "designers", "QA", "documentation") are '
            "shown once each in the same modest way, in the summary or in the one bullet about that work.") in ats
    if plan == "B":
        assert ("a bullet may name the people the JD asks the engineer to work with and the practices it names (see "
                "step 1), once each, inside the work of one of that job's own projects, never as a new project (the "
                "app marks each one)") in text


@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_fix_round_keeps_the_same_rules(plan):
    analysis = JDAnalysis(target_role="Senior Software Engineer", seniority="Senior", domain=SPORTS,
                          must_have_skills=["TypeScript"], nice_to_have_skills=[], keywords=["TypeScript"])
    text = prompts.revise_user(POST, taylor().companies, "", "", analysis=analysis, plan=[], draft="D", problems="P",
                               plan_mode=plan)
    assert ("the summary names an industry, or a rule such as HIPAA or SOC 2, only when the job's domain is that "
            "industry or the JD asks for it, and a JD term only for the work it describes; the specialties name an "
            "industry only when it is the job's own; the skills list every AI coding tool the bullets or the summary "
            "name;") in text
    assert "{{" not in text


# ------------------------------------------------------------------ 7. write and mark: the people and documentation
TEAM = JDAnalysis(target_role="Senior Software Engineer", general_role="Software Engineer", seniority="Senior",
                  domain=SPORTS,
                  must_have_skills=["TypeScript", "React", "GraphQL", "AWS", "product managers", "designers",
                                    "documentation", "Kotlin"],
                  nice_to_have_skills=["C#", "kotlin", "MongoDB", "AWS Certified Developer", "React Native",
                                       "mongodb"],
                  keywords=["TypeScript", "React", "GraphQL", "AWS", "CI/CD", "Terraform"])
HINTS = "I build TypeScript, React and GraphQL apps on AWS with Copilot and Claude Code."


def checked(plan: str = "A", hints: str = HINTS, **kw) -> TailorResult:
    result = TailorResult(requested_model="demo-concise", resume=resume_of(**kw), analysis=TEAM, hints=hints, jd=POST,
                          plan=plan, prompt_version=prompts.PROMPT_VERSION, page_target=1, spelling="us")
    tailor.run_checks(result, POST)
    return result


def marked(result: TailorResult) -> list[tuple[str, list[str]]]:
    return [(flag.section, flag.terms) for flag in result.flags if flag.terms]


def test_plan_a_marks_the_people_and_documentation_the_hints_do_not_back():
    flags = validate.posting_match_flags(resume_of(), TEAM, HINTS)
    assert [(f.section, f.terms, f.level) for f in flags] == [
        ("experience:0", ["product managers", "documentation"], "info"), ("summary", ["designers"], "info")]
    assert "(product managers, documentation)" in flags[0].reason
    assert marked(checked()) == [("experience:0", ["product managers", "documentation"]), ("summary", ["designers"])]
    backed = HINTS + " I wrote the documentation with our product managers and designers."
    assert marked(checked(hints=backed)) == []


def test_plan_b_marks_them_in_a_bullet_and_in_the_summary():
    """Plan B's notes on each bullet (added_tool_flags) read the soft terms as they read a post's tool; the summary's
    are Plan A's."""
    result = checked("B")
    assert marked(result) == [("experience:0", ["product managers", "documentation"]), ("summary", ["designers"])]
    flag = next(f for f in result.flags if f.section == "experience:0" and f.terms)
    assert flag.level == "verify" and "'product managers' and 'documentation' are not in your original" in flag.reason
    # the job's own bullets or the hints back them: no mark
    profile = taylor()
    profile.companies[0].bullets.append("Wrote the intake documentation with the product managers.")
    assert marked(checked("B", profile=profile)) == [("summary", ["designers"])]


# ------------------------------------------------------------------ Part B: the check the page shows
def test_the_check_lists_what_the_job_asks_for_and_what_was_added():
    check = main.public_run(checked())["check"]
    # the must-haves first, then the nice-to-haves; never a certification, each once (any letter case)
    assert check["missing"] == ["Kotlin", "C#", "MongoDB", "React Native"]
    assert check["added"] == [{"where": "Northwind Labs", "terms": ["product managers", "documentation"]},
                              {"where": "Summary", "terms": ["designers"]}]
    plan_b = main.public_run(checked("B"))["check"]
    assert plan_b["added"] == check["added"]


def test_a_term_the_resume_names_anywhere_is_not_missing():
    skills = [SkillGroup(category="Languages", skills=["TypeScript", "C#", "Kotlin"]),
              SkillGroup(category="Tools", skills=["GraphQL", "AWS", "MongoDB"])]
    assert main.public_run(checked(skills=skills))["check"]["missing"] == ["React Native"]


def test_the_check_holds_at_most_12_and_10():
    names = ["Northwind Labs", "Bluefin Commerce", "Contoso", "Fabrikam", "Tailspin Toys", "Tailspin Sports"]
    jobs = [(names[i % len(names)], "Software Engineer", "Jan 2010", "Dec 2011", ["Built it."]) for i in range(12)]
    result = checked(profile=taylor(jobs))
    result.analysis = result.analysis.model_copy(update={
        "nice_to_have_skills": [f"Tool{n}" for n in range(20)]})
    result.flags = [Flag(section=f"experience:{i}", text="Built it.", reason="r", level="info", terms=[f"T{i}"])
                    for i in range(12)] + [Flag(section="summary", text="s", reason="r", level="info", terms=["S"])]
    check = main.public_run(result)["check"]
    assert len(check["missing"]) == 12 and check["missing"][:2] == ["Kotlin", "Tool0"]
    assert len(check["added"]) == 10
    assert [entry["where"] for entry in check["added"][:7]] == [*names, "Northwind Labs"]  # each job its own
    assert all(set(entry) == {"where", "terms"} for entry in check["added"])


def test_the_flags_of_one_place_are_one_entry():
    result = checked()
    result.flags = [Flag(section="experience:0", text="a", reason="r", level="verify", terms=["Python", "AWS"]),
                    Flag(section="experience:1", text="b", reason="r", level="verify", terms=["Kafka"]),
                    Flag(section="experience:0", text="c", reason="r", level="verify", terms=["aws", "Docker"]),
                    Flag(section="skills", text="Jest", reason="Related skill added", level="info"),
                    Flag(section="experience:9", text="d", reason="r", level="info", terms=["Go"])]  # no such job
    assert main.public_run(result)["check"]["added"] == [
        {"where": "Northwind Labs", "terms": ["Python", "AWS", "Docker"]},
        {"where": "Bluefin Commerce", "terms": ["Kafka"]}]


def test_a_run_saved_before_its_flags_named_their_terms_reads_them_from_the_notes():
    result = checked()
    result.flags = [
        Flag(section="experience:0", text="a", level="info",
             reason=("Added to match the posting (Go, Kafka). Confirm you can speak to it in an interview, or remove "
                     "it.")),
        Flag(section="experience:1", text="b", level="verify",
             reason=("Added for this job post: 'Python', 'dbt' and 'AWS' are not in your original bullets for Bluefin "
                     "Commerce. Keep them only if you used them there.")),
        Flag(section="summary", text="c", level="info",
             reason=("Added to match the posting (designers). Confirm you can speak to it in an interview, or "
                     "remove it.")),
        Flag(section="experience:0", text="d", level="verify", reason="'41' is an estimate, not a number you gave."),
    ]
    assert main.public_run(result)["check"]["added"] == [
        {"where": "Northwind Labs", "terms": ["Go", "Kafka"]},
        {"where": "Bluefin Commerce", "terms": ["Python", "dbt", "AWS"]},
        {"where": "Summary", "terms": ["designers"]}]


def test_an_older_run_without_an_analysis_gets_an_empty_check():
    empty = {"missing": [], "added": []}
    assert main.public_run(TailorResult(requested_model="m"))["check"] == empty
    no_analysis = checked()
    no_analysis.analysis = None
    assert main.public_run(no_analysis)["check"] == empty
    failed = TailorResult(requested_model="m", status="error", error="busy")
    assert main.public_run(failed)["check"] == empty


# ------------------------------------------------------------------ the demo model
def demo_answer(registry, profile: Profile, jd: str = POST) -> dict:
    client = FakeClient(registry.get("demo-concise"))
    return asyncio.run(client.generate_structured(
        system="", user="", schema={}, schema_name="tailor_output", max_tokens=1,
        context={"profile": profile.model_dump(), "jd": jd, "bullets": [4, 3, 3], "metrics": "estimate"})).data


def test_the_demo_reads_the_posts_preferred_skills_and_its_industry(registry):
    """The demo gives the post's industry as its domain, and lists the skills the post asks for only as a plus as
    nice-to-haves; with the person's own titles and bullets to read, it leaves out of the resume each one they never
    name, as a careful model does, so the Check before you send box has something to show."""
    data = demo_answer(registry, taylor())
    analysis, written = data["jd_analysis"], str(data["sections"])
    assert analysis["domain"] == "Sports" and data["sections"]["specialties"][-1] == "Sports"
    assert analysis["nice_to_have_skills"][:3] == ["C#", "MongoDB", "React Native"]
    assert not any(term in written for term in ("C#", "MongoDB", "React Native"))
    assert {"TypeScript", "React", "GraphQL", "AWS", "CI/CD"} <= set(analysis["must_have_skills"])
    # one the person's own bullets name is written in, as before
    profile = taylor()
    profile.companies[1].bullets.append("Moved the order archive to MongoDB for 300 stores.")
    assert "MongoDB" in str(demo_answer(registry, profile)["sections"])
    # with no titles, bullets, notes or hints to read, the demo has no history to judge by: written in, as before
    bare = Profile(name="Taylor Quinn", companies=[Company(name=c.name, start=c.start, end=c.end)
                                                  for c in taylor().companies])
    assert "MongoDB" in str(demo_answer(registry, bare)["sections"])
    assert demo_answer(registry, bare, HEALTH_POST)["jd_analysis"]["domain"] == "Healthcare"


# ------------------------------------------------------------------ the check on every route that returns a run
def tailored(client, **body) -> dict:
    entry = upload(client, resume_text([(n, t, s, e, "Remote", b) for n, t, s, e, b in JOBS]))
    response = client.post("/api/tailor", json={"jd": POST, "model": "demo-concise", "profile_id": entry["id"],
                                                "company_name": "Tailspin Sports", **body})
    assert response.status_code == 200, response.text
    return response.json()


def test_the_check_is_sent_to_every_account_and_comes_back_with_the_saved_run(client, user_client):
    """The demo reads the post's preferred skills as nice-to-haves it cannot show from this career, and marks what it
    added to match the post."""
    client.put("/api/settings", json={"resume_model": "demo-concise"})  # what another account's runs are made with
    admin = tailored(client)
    mine = tailored(user_client)
    for run in (admin, mine):
        assert run["status"] == "ok"
        assert run["check"]["missing"] == ["C#", "MongoDB", "React Native"]
        assert run["check"]["added"] and all(set(e) == {"where", "terms"} for e in run["check"]["added"])
        assert {entry["where"] for entry in run["check"]["added"]} <= {"Northwind Labs", "Bluefin Commerce", "Contoso",
                                                                      "Summary"}
    assert "flags" not in mine and "notes" not in mine and "cost_usd" not in mine  # nothing else of the flags
    # a reload (or History) reads the saved run: the same check, for its owner and for the admin
    assert user_client.get(f"/api/runs/{mine['run_id']}").json()["check"] == mine["check"]
    assert client.get(f"/api/runs/{mine['run_id']}").json()["check"] == mine["check"]
    assert client.get(f"/api/runs/{admin['run_id']}").json()["check"] == admin["check"]
    saved = client.app.state.db.get_run(mine["run_id"])
    assert main.public_run(saved)["check"] == mine["check"]


def test_the_check_comes_with_a_cover_letter_a_tick_and_an_edit(client):
    client.put("/api/settings", json={"certifications_section": True})
    run = tailored(client)
    assert run["certifications"]
    letter = client.post(f"/api/runs/{run['run_id']}/cover-letter", json={})
    assert letter.status_code == 200 and letter.json()["check"] == run["check"]
    have = [not row["have"] for row in run["certifications"]]
    ticked = client.put(f"/api/runs/{run['run_id']}/certifications", json={"have": have})
    assert ticked.status_code == 200 and ticked.json()["check"]["missing"] == run["check"]["missing"]
    resume = ticked.json()["resume"]
    edit = {"headline": resume["headline"], "summary": resume["summary"], "experience": resume["experience"],
            "skills": [*resume["skills"][:-1], {**resume["skills"][-1],
                                                "skills": [*resume["skills"][-1]["skills"], "MongoDB"]}]}
    edited = client.put(f"/api/runs/{run['run_id']}/resume", json=edit)
    assert edited.status_code == 200, edited.text
    assert edited.json()["check"]["missing"] == ["C#", "React Native"]  # the edit names MongoDB now
    assert client.get(f"/api/runs/{run['run_id']}").json()["check"] == edited.json()["check"]


def test_the_check_comes_with_a_slow_runs_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "JOB_WAIT_SECONDS", 0)
    monkeypatch.setattr(main, "JOB_POLL_WAIT_SECONDS", 0)
    db = Database(tmp_path / "jobs.db")
    db.set_settings({"parser_model": "rules", "resume_model": "demo-concise"})
    with TestClient(main.create_app(db=db)) as admin:
        log_in(admin, ADMIN_EMAIL, ADMIN_PASSWORD)
        add_user(admin)
        with TestClient(admin.app) as user:
            log_in(user, "user@example.com", USER_PASSWORD)
            entry = upload(user, resume_text([(n, t, s, e, "Remote", b) for n, t, s, e, b in JOBS]))
            started = user.post("/api/tailor", json={"jd": POST, "profile_id": entry["id"],
                                                     "company_name": "Tailspin Sports"})
            assert started.status_code == 202
            response = started
            for _ in range(500):
                if response.status_code != 202:
                    break
                threading.Event().wait(0.02)
                response = user.get(f"/api/jobs/{started.json()['job']}")
            run = response.json()
            assert run["status"] == "ok" and run["check"]["missing"] == ["C#", "MongoDB", "React Native"]
            assert user.get(f"/api/runs/{run['run_id']}").json()["check"] == run["check"]


def test_an_older_saved_run_reads_back_with_an_empty_check(client):
    run_id = client.app.state.db.save_run(TailorResult(requested_model="m", status="ok"), None, "")
    assert client.get(f"/api/runs/{run_id}").json()["check"] == {"missing": [], "added": []}


def test_a_certification_the_post_names_is_never_listed_as_missing():
    result = checked()
    result.jd = POST + " AWS Certified Developer preferred. CISSP required."
    result.analysis = result.analysis.model_copy(update={"nice_to_have_skills": ["CISSP", "C#", "PMP certification"]})
    result.resume.profile.certifications = [Certification(name="Certified ScrumMaster (CSM)")]
    assert main.public_run(result)["check"]["missing"] == ["Kotlin", "C#"]


# ------------------------------------------------------------------ the page, run with Node.js
CHECK_HARNESS = DOM + r"""
// Runs the Tailor page's whole script, then shows each case's runs as a result (showResult) and prints the Check
// before you send panel: whether it is hidden, its heading, its lines and the tags of everything inside it.
async function show(c) {
  const page = fs.readFileSync(process.argv[2], 'utf8');
  const code = page.slice(page.indexOf('<script>') + '<script>'.length, page.lastIndexOf('</script>'));
  const { $, $$ } = documentOf();
  ['#result', '#toggles', '#timing', '#certs', '#steps', '#links', '#check']
    .forEach(id => $(id).classList.add('hidden'));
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
    { id: '1', admin: c.admin }, () => null, () => {}, { search: '' }, history,
    { matchMedia: () => ({ matches: false }), addEventListener() {} }, { addEventListener() {} });
  await settle();
  const out = [];
  for (const extra of c.runs) {
    shown.showResult({ run_id: 7, status: 'ok', pages: 1, fits: true, coverage: { score: 0.9 }, cover_letter: null,
      spelling: 'us', plan: 'A', certifications: [], ...extra });
    const panel = $('#check');
    out.push({ hidden: panel.classList.contains('hidden'), title: $$('.certs-title', panel).map(text),
      lines: $$('p', panel).map(text), tags: below(panel).map(n => n.tagName) });
  }
  return out;
}
(async () => {
  const cases = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
  const out = {};
  for (const [name, c] of Object.entries(cases)) out[name] = await show(c);
  console.log(JSON.stringify(out));
})().catch(err => { console.error(err); process.exit(1); });
"""
MISSING_LINE = ("This job asks for, but your resume doesn't show: C#, MongoDB, React Native. If you have done any of "
                "these, add them to that job's Projects notes on the Profile page, then tailor again.")
ADDED_LINE = ("Added to match this job. Check each is true, or edit them out: Northwind Labs: product managers, "
              "documentation; Summary: designers.")
BOTH = {"check": {"missing": ["C#", "MongoDB", "React Native"],
                  "added": [{"where": "Northwind Labs", "terms": ["product managers", "documentation"]},
                            {"where": "Summary", "terms": ["designers"]}]}}


@pytest.mark.skipif(shutil.which("node") is None, reason="runs the Tailor page's own script with Node.js")
def test_the_tailor_page_shows_the_check_before_you_send(tmp_path):
    runs = [
        BOTH,
        {"check": {"missing": ["C#", "MongoDB", "React Native"], "added": []}},
        {"check": {"missing": [], "added": BOTH["check"]["added"]}},
        {"check": {"missing": [], "added": []}},
        {},  # an answer without the check (an older page's request)
        {"check": {"missing": ["<b>x</b>"], "added": [{"where": "<i>Contoso</i>", "terms": ["<script>y</script>"]}]}},
        BOTH,  # shown again after a hidden one
    ]
    seen = node_run(tmp_path, CHECK_HARNESS, TAILOR_PAGE, {"user": {"admin": False, "runs": runs},
                                                           "admin": {"admin": True, "runs": runs[:1]}})
    user = seen["user"]
    title = ["Check before you send"]
    assert user[0] == {"hidden": False, "title": title, "lines": [MISSING_LINE, ADDED_LINE],
                       "tags": ["H3", "P", "STRONG", "P", "STRONG"]}
    assert user[1]["hidden"] is False and user[1]["lines"] == [MISSING_LINE]
    assert user[2]["hidden"] is False and user[2]["lines"] == [ADDED_LINE]
    assert user[3]["hidden"] is True and user[3]["lines"] == []
    assert user[4]["hidden"] is True and user[4]["lines"] == []
    # every word as text: a term that looks like markup stays literal, and makes no element
    assert user[5]["lines"] == [
        ("This job asks for, but your resume doesn't show: <b>x</b>. If you have done any of these, add them to that "
         "job's Projects notes on the Profile page, then tailor again."),
        "Added to match this job. Check each is true, or edit them out: <i>Contoso</i>: <script>y</script>."]
    assert set(user[5]["tags"]) == {"H3", "P", "STRONG"}
    assert user[6] == user[0]
    assert seen["admin"][0] == user[0]  # every account sees it, the admin too


def test_the_panel_sits_under_the_chips_and_is_built_with_text_only():
    page = TAILOR_PAGE.read_text(encoding="utf-8")
    assert page.index('id="chips"') < page.index('id="check"') < page.index('id="downloads"')
    assert '<div class="certs hidden" id="check"' in page  # the page's own box look, hidden until there is a list
    assert "innerHTML" not in page and "insertAdjacentHTML" not in page


# ------------------------------------------------------------------ the README, in plain words
def test_the_readme_says_the_new_rules_and_the_box():
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    for phrase in (
        "5. **Check before you send**: a box under the result's chips lists two things, for every account.",
        "If you have done any of these, add them to that job's project notes",
        "Check that each one is true, or edit it out.",
        "An industry is shown there only when it is the job's own industry",
        "It names an industry, or a rule such as HIPAA, only when the job is in that industry or the post asks for it.",
        "- **Each job opens with the work the post asks for most.**",
        "A bigger number from other work comes in a later bullet.",
        'A post\'s term keeps the post\'s meaning: "agentic engineering" means building software with AI coding tools',
        "When the post asks you to work with product managers, designers or QA, or to write documentation",
        "Every AI coding tool your bullets or summary name (GitHub Copilot, Claude Code, Cursor) is in the skills too",
        'is said as the work it did ("keyword and vector search")',
        "6. **Download resume PDF**",
    ):
        assert phrase in readme, phrase
    assert "- **Each job opens with its biggest win.**" not in readme
