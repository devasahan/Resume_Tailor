"""The first resume is already strong (prompt v55, item 17 part 1: the owner's choices after a real Plan B run for a
"Senior AI Platform Engineer" post matched 66% of its keywords and left required skills out, because the time limit
skipped the rewrite pass that adds them).

(a) "Write it in, no marks": a required skill the resume and notes never show is written in as a small, careful
mention, and the Check before you send box no longer lists what was added. (b) "Tailor more with the most recent
company": the job's skills and keywords the work does not show yet go in the most recent company's bullets, when its
dates allow them. (c) In estimate mode the most recent job (the one held now, else the first) has 2 or 3 bullets with
figures and every other job exactly 1 (its first); the person's own figures come first, exactly as given, and never
count against these limits. (d) "Don't want to tailor again": the rewrite pass that adds a missing must-have, the
post's language or its keywords always runs, also on a draft the model gave when asked again. Every person, employer
and figure here is invented."""
import shutil
from pathlib import Path

import pytest

from app import main, prompts
from app.llm.fake_client import FakeClient
from app.pipeline import generate, tailor, validate
from app.schemas import (
    Company,
    Contact,
    Education,
    JDAnalysis,
    Profile,
    Resume,
    ResumeExperience,
    SkillGroup,
    TailorResult,
)

from .test_job_match import (
    BOTH,
    CHECK_HARNESS,
    HEALTH_POST,
    MISSING_LINE,
    POST,
    Wrapped,
    run,
    tailored,
)
from .test_keyword_match import BIG_POST
from .test_link_choice import TAILOR_PAGE, node_run
from .test_plan_b import JD as DATA_POST
from .test_plan_b import career

ROOT = Path(__file__).parent.parent
SKIPPED = "rewrite pass was skipped"


class Counted(Wrapped):
    """Wrapped (the demo model, a test's changes to its first draft), keeping each call's kind and prompt."""

    def __init__(self, inner, draft=None, fix=None):
        super().__init__(inner, draft, fix)
        self.calls: list[tuple[str, str]] = []

    async def generate_structured(self, **kwargs):
        self.calls.append((kwargs["schema_name"], kwargs["user"]))
        return await super().generate_structured(**kwargs)

    def kinds(self) -> list[str]:
        return [kind for kind, _user in self.calls]

    def revision(self) -> str:
        return next(user for kind, user in self.calls if kind == "tailor_revision")


@pytest.fixture(name="short_limit")
def short_limit_setting(db, monkeypatch):
    """A time limit that leaves no time for the rewrite pass (tests/test_keyword_match.py's setup): the tests take it
    as `short_limit`."""
    monkeypatch.setattr(generate, "MIN_FOLLOW_UP_SECONDS", 60.0)
    db.set_settings({"resume_time_limit_s": 10})


def demo(router, registry, draft=None, model="demo-concise") -> Counted:
    client = Counted(FakeClient(registry.get(model)), draft)
    router.overrides[model] = client
    return client


def replaced(term: str, other: str, skills: bool = False, jobs: tuple[int, ...] | None = None, summary: bool = True):
    """A first draft that says `other` where the demo wrote `term`: in the summary (unless `summary` is False) and the
    bullets of `jobs` (every job when None), and with `skills` also out of the skills."""
    def change(data: dict) -> None:
        sections = data["sections"]
        if summary:
            sections["summary"] = sections["summary"].replace(term, other)
        for exp in sections["experience"]:
            if jobs is None or exp["company_index"] in jobs:
                exp["bullets"] = [bullet.replace(term, other) for bullet in exp["bullets"]]
        if skills:
            for group in sections["skills"]:
                group["skills"] = [item for item in group["skills"] if item != term]
    return change


# ------------------------------------------------------------------ the prompt (v55)
def bullet_rule(text: str, name: str) -> str:
    start = text.index(f"\n- {name}: ") + 1
    return text[start:text.index("\n", start)]


def test_the_version_is_v55_and_gates_the_new_checks():
    assert prompts.PROMPT_VERSION == "v57" and validate.RECENT_FIRST == 55
    assert validate.made_since("v55", validate.RECENT_FIRST) and not validate.made_since("v54", validate.RECENT_FIRST)


@pytest.mark.parametrize("metrics", ["estimate", "hints_only"])
@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_most_recent_company_comes_first(metrics, plan):
    text = prompts.tailor_system(metrics, plan=plan)
    ats = bullet_rule(text, "ATS WORDING")
    assert ('must be shown: place it in the most recent company\'s bullets (the job marked "Present (current role)" '
            "in <employers>, else the most recent) when that job's dates allow it (a tool only from the year it was "
            "in common use), or in the summary for a broad area or for one no job's dates allow, and at an older job "
            "only when that job's own work used it; when it is a stretch for that role, make a modest claim inside the "
            'sentence ("with", "using", "alongside") about work it describes, rather than leaving it out') in ats
    assert ("work each one in where the candidate's work plausibly used it, the most recent company's bullets first (a "
            "tool or method in the bullet about that work or in its SKILLS row, at an older job only when that job's "
            "own work used it), a broader area in the summary") in ats
    assert ("cover the JD's must-have skills in the most recent company's bullets first, within that job's dates (an "
            "older job only for its own work), with a modest claim rather than leaving them out") in text
    for old in ("usually the most recent role", "most plausible employer", "where it is most plausible",
                "the app marks"):
        assert old not in text, old
    # the era rule stays
    assert "a job mentions a tool, platform or practice only if it was common at work during that job's dates" in text \
        or "only tools that were in common use during that job's dates" in text


@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_metrics_rule_counts_figures_per_job(plan):
    text = prompts.tailor_system("estimate", plan=plan)
    for phrase in (
        ('The most recent job (the one marked "Present (current role)" in <employers>, else the most recent) has 2 or '
         "3 bullets with figures: its first bullet gives two figures, its size and its result (for example, instead of "
         '"Built backend services using Java, MySQL and AWS": "Built the matchmaking service for 83K concurrent '
         "players in Java on AWS, with region-aware queues and a Redis lobby cache, cutting queue-to-lobby time from "
         '41 to 32 seconds at peak"), and 1 or 2 more of its bullets give one figure each (its scale, such as users or '
         "runs per day, the tests it runs and the regressions they caught, or a cost saved)."),
        "Every other job has exactly 1 bullet with figures, its first, with its size and its result.",
        ("The candidate's own figures (from the hints, the project notes and the original bullets, when given) come "
         "first, exactly as given: a job's first bullet gives that project's own figures when it has them, else "
         "estimates, and every own figure in a bullet the resume keeps stays, even beyond these counts (when a job has "
         "room for fewer projects than it has, prefer one that gives the candidate's own figure). Other bullets get "
         "estimates only where a job has fewer bullets with figures than these counts."),
        "never use numbers ending in 0 or 5",  # the style rules stay
        ("Each estimate must be one the candidate could speak to in an interview, so keep them believable rather "
         "than impressive."),
    ):
        assert phrase in text, phrase
    for old in ("asked to confirm or replace it", "at most one more figure bullet", "up to 2 more of its bullets",
                "Every job's first bullet gives two figures", "and every one is kept, even beyond these counts"):
        assert old not in text, old
    # 'No figures' never invents one: its rule is as it was
    hints_only = prompts.tailor_system("hints_only", plan=plan)
    assert "do NOT invent numbers" in hints_only and "2 or 3 bullets" not in hints_only


def test_plan_b_tailors_the_most_recent_job_and_marks_nothing():
    text = prompts.tailor_system("estimate", plan="B")
    assert ("The most recent job shows the JD's core responsibilities and must-have skills, and each JD skill, tool or "
            "keyword the work does not show yet that one of its own projects could have used, inside that project; "
            "jobs 2 and 3 show the JD's skills only where their own work used them; older jobs show what their own "
            "bullets already show.") in text
    assert ("- Tools: a JD skill, tool or keyword the work does not show yet goes in the most recent job, inside one "
            "of its own projects where that work could have used it, never as a new project; jobs 2 and 3 name a JD "
            "tool, platform or method only for their own work, also when its original bullet does not name it; older "
            "jobs keep their projects, lightly reworded.") in text
    assert ("Every job follows the METRICS rule's counts, older jobs too: its own figures come first (those of its "
            "original bullets and notes, and the hints), exactly as written, and every one in a bullet the resume "
            "keeps is kept; where they give fewer than the count, or none in its first bullet, a bullet whose original "
            "gives no figure follows the METRICS rule.") in text
    assert "(the app marks" not in text and "for the candidate to check" not in text
    assert "In the three most recent jobs, a bullet whose original gives no figure" not in text
    assert "Older jobs keep the same projects, lightly reworded" in text  # unchanged


@pytest.mark.parametrize("metrics", ["estimate", "hints_only"])
def test_plan_b_adds_to_the_most_recent_job_only_what_its_projects_could_have_used(metrics):
    """The career plan, filled first, asks the most recent job for each missing term one of its own projects could have
    used, as the Tools line does: never every term of the post, which its 1-6 bullets could not hold honestly."""
    text = prompts.tailor_system(metrics, plan="B")
    focus = bullet_rule(text, "`focus`")
    assert ("and each JD skill, tool or keyword the work does not show yet that one of its own projects could have "
            "used, inside that project;") in focus
    assert "every JD skill, tool or keyword" not in focus
    assert "where that work could have used it" in bullet_rule(text, "Tools")


@pytest.mark.parametrize("metrics", ["estimate", "hints_only"])
@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_career_plan_puts_the_must_haves_in_the_most_recent_role_first(metrics, plan):
    """Step 2 plans where each must-have goes, before any bullet is written: the most recent role first, as the ATS
    WORDING rule places it, never spread over the two most recent roles."""
    text = prompts.tailor_system(metrics, plan=plan)
    start = text.index("2. Plan the career before writing")
    step = text[start:text.index("\n", start)]
    assert ("so that every must-have skill is shown at least once, mostly in the most recent role (an older role only "
            "for its own work), and nothing is said twice.") in step
    assert "two most recent roles" not in step


@pytest.mark.parametrize("metrics", ["estimate", "hints_only"])
@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_ats_wording_leaves_out_a_keyword_never_a_must_have(metrics, plan):
    """The ATS WORDING rule shows every must-have, in the summary when no job's dates allow it: its last sentence leaves
    out only a keyword the candidate's jobs could not have used, never a must-have, so a first draft never leaves out
    what the required rewrite then has to write in past the time limit."""
    ats = bullet_rule(prompts.tailor_system(metrics, plan=plan), "ATS WORDING")
    assert ("a broader area in the summary; leave out a keyword (never a must-have: see above) that the candidate's "
            "jobs could not have used, and never add a certification to raise the match.") in ats
    assert "leave out one the candidate's jobs could not have used" not in ats


@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_one_figure_cap_of_a_bullet_spares_the_persons_own_figures(plan):
    """The METRICS rule keeps every figure of the person's own in a bullet the resume keeps: its cap of one figure in
    any other bullet never asks to cut one of them ('for 300 stores, cutting checkout errors by 40%')."""
    text = prompts.tailor_system("estimate", plan=plan)
    assert ("never repeat the same figure, and use at most one figure in any other bullet, apart from the candidate's "
            "own. Each estimate") in text
    assert "use at most one figure in any other bullet." not in text


@pytest.mark.parametrize("metrics", ["estimate", "hints_only"])
def test_plan_b_never_drops_a_project_with_the_persons_own_figure_for_a_better_fit(metrics):
    """A job with room for fewer projects than it has keeps the ones that fit the post best, but never drops one that
    gives the person's own figure for one that does not, as the METRICS rule prefers it: the two rules never pull
    apart, so a model never estimates in place of the person's real figure."""
    text = prompts.tailor_system(metrics, plan="B")
    assert ("When <employers> gives a job fewer bullets than its original bullets, keep the projects that fit the JD "
            "best, but never drop one that gives the candidate's own figure for one that does not; when it gives more, "
            "one project can carry two bullets about different parts of its work.") in text
    if metrics == "estimate":
        assert ("(when a job has room for fewer projects than it has, prefer one that gives the candidate's own "
                "figure)") in text


# ------------------------------------------------------------------ (d) the rewrite that adds what the post requires
def test_a_missing_must_have_is_written_in_past_the_time_limit(router, registry, short_limit):
    """The owner's run: a must-have the summary and bullets never show. The rewrite runs although no time is left,
    and the resume then shows it."""
    client = demo(router, registry, replaced("Spark", "batch", skills=True))
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", "tailor_revision"]
    assert '"Spark"' in client.revision()
    assert not any(SKIPPED in note for note in result.notes)
    assert validate.mentions(validate.evidence_text(result.resume), "Spark")
    assert validate.unshown_must_haves(result.resume, result.analysis) == ([], [])


def test_a_must_have_only_in_the_skills_is_written_in_past_the_time_limit(router, registry, short_limit):
    client = demo(router, registry, replaced("Spark", "batch"))
    result = run(router, registry)
    assert client.kinds() == ["tailor_output", "tailor_revision"] and not any(SKIPPED in n for n in result.notes)
    assert "only listed" in client.revision()
    assert validate.unshown_must_haves(result.resume, result.analysis) == ([], [])


def test_the_posts_language_is_written_in_past_the_time_limit(router, registry, short_limit):
    client = demo(router, registry, replaced("in Python", "in code", jobs=(0,), summary=False))
    result = run(router, registry)
    assert client.kinds() == ["tailor_output", "tailor_revision"] and not any(SKIPPED in n for n in result.notes)
    assert "Name Python in one of Northwind Labs' bullets" in client.revision()
    assert validate.missing_language(result.resume, result.analysis, HEALTH_POST) is None


def test_a_draft_under_80_percent_of_the_keywords_gets_them_past_the_time_limit(router, registry, short_limit):
    profile = Profile(name="Taylor Quinn", companies=[
        Company(name="Northwind Labs", start="Apr 2022", end="Present", mode="Remote"),
        Company(name="Contoso", start="Jan 2019", end="Mar 2022", mode="Hybrid"),
        Company(name="Bluefin Commerce", start="Jun 2016", end="Dec 2018", mode="Onsite")])
    client = demo(router, registry)
    result = run(router, registry, jd=BIG_POST, profile=profile)
    assert client.kinds() == ["tailor_output", "tailor_revision"] and not any(SKIPPED in n for n in result.notes)
    assert "of the job post's keywords" in client.revision()
    assert result.coverage.score >= 0.85


def rounded(data: dict) -> None:
    """Two round guesses whose bases no longer agree: problems of polish only."""
    jobs = data["sections"]["experience"]
    jobs[0]["bullets"][0] = jobs[0]["bullets"][0].replace("17.8%", "30%")
    jobs[1]["bullets"][0] = jobs[1]["bullets"][0].replace("21%", "40%")


def few_figures(data: dict) -> None:
    """The most recent job keeps its first bullet's figures and says its scale and results in words."""
    current = data["sections"]["experience"][0]
    current["bullets"] = [current["bullets"][0], *(bullet.replace("23 teams", "the teams").replace(
        "catching 17 regressions a quarter", "catching regressions") for bullet in current["bullets"][1:])]


@pytest.mark.parametrize("draft", [rounded, few_figures], ids=["rounded figures", "few figures"])
def test_a_draft_with_only_polish_problems_keeps_the_time_limit(router, registry, short_limit, draft):
    """Every must-have shown, the post's language named, 80% or more of its keywords: the rewrite pass is still
    skipped at the limit, with its note. The few-figures line asks for it, but is polish too."""
    client = demo(router, registry, draft)
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output"]
    assert any(SKIPPED in note for note in result.notes)
    assert result.coverage.score >= 0.8
    assert validate.unshown_must_haves(result.resume, result.analysis) == ([], [])
    assert validate.missing_language(result.resume, result.analysis, HEALTH_POST) is None


class AskedAgain(Counted):
    """Counted, whose first draft is unusable (it leaves out every employer's entry), so the model is asked again; the
    draft it gives then is the one the run keeps."""

    def __init__(self, inner, draft=None):
        super().__init__(inner, draft)
        self.drafts = 0

    async def generate_structured(self, **kwargs):
        result = await super().generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output":
            self.drafts += 1
            if self.drafts == 1:
                result.data["sections"]["experience"] = []
        return result


@pytest.mark.parametrize("limit", [10, 0], ids=["short limit", "no limit"])
def test_a_draft_that_came_on_the_second_try_gets_the_required_rewrite(router, registry, db, monkeypatch, limit):
    """The model's first answer was unusable, and the draft it gave when asked again leaves a must-have out: the rewrite
    that writes it in runs on that draft too, past the time limit and with none."""
    monkeypatch.setattr(generate, "MIN_FOLLOW_UP_SECONDS", 60.0)
    db.set_settings({"resume_time_limit_s": limit})
    client = AskedAgain(FakeClient(registry.get("demo-concise")), replaced("Spark", "batch", skills=True))
    router.overrides["demo-concise"] = client
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", "tailor_output", "tailor_revision"]
    assert '"Spark"' in client.revision() and not any(SKIPPED in note for note in result.notes)
    assert validate.unshown_must_haves(result.resume, result.analysis) == ([], [])


def test_a_draft_that_came_on_the_second_try_with_only_polish_problems_keeps_the_time_limit(router, registry,
                                                                                             short_limit):
    client = AskedAgain(FakeClient(registry.get("demo-concise")), rounded)
    router.overrides["demo-concise"] = client
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", "tailor_output"]
    assert any(SKIPPED in note for note in result.notes)  # the pass was asked for, and the limit left it out


def test_the_few_figures_line_is_in_the_rewrite(router, registry, db):
    db.set_settings({"resume_time_limit_s": 0})  # no limit: the rewrite runs
    client = demo(router, registry, few_figures)
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", "tailor_revision"]
    assert tailor.few_figures_fix("Northwind Labs", 1) in client.revision()
    assert validate.few_figure_bullets(result.resume) is None  # the demo's rewrite gives them back


def test_ask_required_says_what_runs_past_the_limit():
    source = (ROOT / "app/pipeline/generate.py").read_text(encoding="utf-8")
    above = source[:source.index("required: bool = False")].splitlines()[-3:]  # its comment
    assert "a missing must-have, the post's language or its keywords" in " ".join(line.strip(" #") for line in above)
    assert "a required skill, the post's language or its keywords" in tailor.run_tailor.__doc__


# ------------------------------------------------------------------ (b) the most recent company first
NO_FIGURE_JOBS = [  # (employer, own title, start, end, own bullets): no figure of the person's own
    ("Northwind Labs", "Senior Data Engineer", "Mar 2022", "Present", [
        "Built streaming pipelines in Python for the finance team.",
        "Moved the clinic reports to Snowflake and retired the old warehouse.",
        "Rebuilt the nightly billing jobs so finance closed the books sooner."]),
    ("Bluefin Commerce", "Data Engineer", "Jun 2019", "Feb 2022", [
        "Wrote the first batch loads from the order database into the warehouse.",
        "Added data quality checks that caught broken loads before the morning reports."]),
    ("Contoso", "Data Analyst", "Jul 2016", "May 2019", [
        "Built weekly sales dashboards for the regional managers.", "Cleaned the sales data in SQL every week."]),
]
ANALYSIS = JDAnalysis(target_role="Senior Data Engineer", general_role="Data Engineer", seniority="Senior",
                      domain="Healthcare", must_have_skills=["Python", "Airflow", "dbt"], nice_to_have_skills=[],
                      keywords=["Python", "Airflow", "dbt", "Kafka", "Terraform"])


def quinn(jobs: list[tuple] = NO_FIGURE_JOBS) -> Profile:
    return Profile(
        name="Taylor Quinn", contact=Contact(email="taylor@example.com", phone="(555) 010-2030"),
        companies=[Company(name=name, job_title=title, start=start, end=end, mode="Remote", bullets=list(bullets))
                   for name, title, start, end, bullets in jobs],
        education=[Education(school="Tailspin University", degree="B.S.", field="Computer Science", end="2012")])


def hand_built(bullets: list[list[str]], profile: Profile | None = None) -> Resume:
    profile = profile or quinn()
    return Resume(
        profile=profile, headline="Senior Data Engineer",
        summary=("Senior Data Engineer with 10+ years of experience building data platforms. Built Python pipelines "
                 "for 38 internal teams."),
        skills=[SkillGroup(category="Languages", skills=["Python", "SQL"])],
        experience=[ResumeExperience(company_index=i, job_title=profile.companies[i].job_title, bullets=list(b))
                    for i, b in enumerate(bullets)])


def test_the_rewrite_puts_a_missing_must_have_in_the_most_recent_company_first():
    resume = hand_built([["Built Python pipelines for 38 internal teams, cutting failed runs from 101 to 83."],
                         ["Wrote the batch loads in SQL."], ["Built the sales dashboards."]])
    text = tailor.coverage_feedback(resume, ANALYSIS)
    assert text is not None and '"Airflow", "dbt"' in text
    assert ("Put each one in word for word, in one existing bullet of Northwind Labs, the most recent job, when its "
            "dates allow it (a tool only from the year it was in common use), as part of the work that bullet "
            "describes, or in the summary for a broad area or for one no job's dates allow; at an older job only when "
            "that job's own work used it") in text
    assert "usually the most recent role" not in text and "employer where it fits best" not in text


def test_the_rewrite_puts_a_missing_keyword_in_the_most_recent_company_first():
    resume = hand_built([["Built Python pipelines for 38 internal teams, cutting failed runs from 101 to 83."],
                         ["Wrote the batch loads in SQL."], ["Built the sales dashboards."]])
    text = tailor.keyword_feedback(resume, ANALYSIS, [])
    assert text is not None and '"Kafka"' in text
    assert ("Work in each one that the candidate's work plausibly used, once, where it fits naturally: a tool or "
            "method in a bullet of Northwind Labs, the most recent job, about the work that used it (at an older job "
            "only when that job's own work used it), or in its skills row in place of a less related item") in text


AI_ANALYSIS = JDAnalysis(target_role="Senior AI Engineer", general_role="AI Engineer", seniority="Senior",
                         domain="SaaS", must_have_skills=["Python", "LLM", "agentic development"],
                         nice_to_have_skills=[], keywords=["Python", "LLM", "agentic development"])


def test_the_most_recent_company_first_keeps_the_era_rule():
    """A person between jobs: the most recent job ended in Dec 2022, before LLMs (2023) and agentic development (2025)
    were in common use. The rewrite that adds a missing must-have runs past the time limit since v55 and names that
    job, so it keeps the era rule: a must-have goes in that job's bullets only when its dates allow it, else in the
    summary; written into the job as told before, it was a tool that job could not have used."""
    profile = Profile(name="Taylor Quinn", companies=[
        Company(name="Northwind Labs", start="Mar 2019", end="Dec 2022", mode="Remote"),
        Company(name="Contoso", start="Jan 2016", end="Feb 2019", mode="Remote")])
    resume = Resume(
        profile=profile, headline="Senior AI Engineer",
        summary="Senior AI Engineer with 6+ years of experience building model training pipelines in Python.",
        skills=[SkillGroup(category="Languages", skills=["Python", "SQL"])],
        experience=[ResumeExperience(company_index=0, job_title="Senior Machine Learning Engineer", bullets=[
            "Built model training pipelines in Python for 38 internal teams, cutting failed runs from 101 to 83."]),
            ResumeExperience(company_index=1, job_title="Machine Learning Engineer", bullets=[
                "Trained churn models in Python on the order data."])])
    text = tailor.coverage_feedback(resume, AI_ANALYSIS)
    assert text is not None and '"LLM", "agentic development"' in text
    assert ("in one existing bullet of Northwind Labs, the most recent job, when its dates allow it (a tool only from "
            "the year it was in common use), as part of the work that bullet describes, or in the summary for a broad "
            "area or for one no job's dates allow;") in text
    resume.experience[0].bullets[0] = ("Built LLM evaluation and model training pipelines in Python for 38 internal "
                                       "teams, cutting failed runs from 101 to 83.")
    assert validate.era_problems(resume) == [
        "Northwind Labs (Mar 2019 - Dec 2022) mentions LLM, which only became common in 2023."]
    # the prompt places a must-have the same way, in both plans
    for plan in ("A", "B"):
        system = prompts.tailor_system("estimate", plan=plan)
        assert ("place it in the most recent company's bullets (the job marked \"Present (current role)\" in "
                "<employers>, else the most recent) when that job's dates allow it (a tool only from the year it was "
                "in common use), or in the summary for a broad area or for one no job's dates allow,") in system
        assert "the most recent company's bullets first, within that job's dates" in system


def test_a_figure_that_ends_a_line_of_the_persons_own_is_theirs():
    """Plan B's own bullets are read one to a line: a figure that ends one ('from 46 to 34.') is the person's own, as
    it is inside a line."""
    assert validate.note_figures("Moved the nightly jobs, cutting rework from 46 to 34.\nData Analyst") == {"46", "34"}
    assert validate.note_figures("Served 1,200 stores\nCut costs by 12.4%\n") == {"1200", "12.4%"}


# ------------------------------------------------------------------ (c) figures per job
RECENT = ["Rebuilt the order API for 38 internal teams, cutting failed syncs from 101 to 83 a month.",
          "Wrote the billing services in Python, letting 23 teams ship weekly without rollbacks.",
          "Added contract tests to the checkout flow, catching 17 regressions a quarter before release."]
SECOND = ["Launched self-service reports for 12.4K active users, cutting answer times from 62 to 49 hours.",
          "Moved the nightly jobs to Airflow, cutting rework from 46 to 34 hours a month."]
THIRD = ["Built weekly sales dashboards for 613 stores, cutting report errors from 87 to 76 a week.",
         "Cleaned the sales data in SQL every week, so managers trusted the numbers."]


def test_every_job_but_the_most_recent_has_one_figure_bullet_since_v55():
    resume = hand_built([RECENT, SECOND, THIRD])
    assert validate.metric_density_problems(resume, "", "v55") == ["Bluefin Commerce: 2 of 2 bullets have figures"]
    assert validate.metric_density_problems(resume) == validate.metric_density_problems(resume, "", "v55")
    assert validate.metric_density_problems(resume, "", "v54") == []  # an older run: 2 in every other job
    resume.experience[0].bullets.append("Cut cloud spend by $41,300 a year with smaller nightly clusters.")
    assert validate.metric_density_problems(resume, "", "v55")[0] == "Northwind Labs: 4 of 4 bullets have figures"


def test_the_persons_own_figures_never_count_toward_the_density():
    resume = hand_built([RECENT, SECOND, THIRD])
    hints = "At Bluefin Commerce I cut rework from 46 to 34 hours a month."
    assert validate.metric_density_problems(resume, hints, "v55") == []
    # in a run, in estimate mode too: the hints, the project notes and (Plan B) the job's own bullets
    for plan, given, notes, own in (("A", hints, "", ""), ("A", "", "Nightly jobs: cut rework from 46 to 34 hours", ""),
                                    ("B", "", "", "Moved the nightly jobs to Airflow, cutting rework from 46 to 34.")):
        profile = quinn()
        profile.companies[1].projects = notes
        if own:
            profile.companies[1].bullets = [own]
        result = TailorResult(requested_model="demo-concise", resume=hand_built([RECENT, SECOND, THIRD], profile),
                              analysis=ANALYSIS, hints=given, jd=HEALTH_POST, plan=plan, metrics_mode="estimate",
                              prompt_version="v55", page_target=1, spelling="us")
        assert tailor.resume_checks(result, HEALTH_POST)["dense"] == [], plan
    # an older run keeps its own rules: in estimate mode it counted every figure
    older = TailorResult(requested_model="demo-concise", resume=hand_built([RECENT, SECOND + [THIRD[0]], THIRD]),
                         analysis=ANALYSIS, hints=hints, jd=HEALTH_POST, metrics_mode="estimate",
                         prompt_version="v54", page_target=1, spelling="us")
    assert tailor.resume_checks(older, HEALTH_POST)["dense"] == ["Bluefin Commerce: 3 of 3 bullets have figures"]


def test_the_rule_the_notes_ask_for_follows_the_run():
    assert validate.figure_bullets_rule("v55") == validate.FIGURE_BULLETS_RULE == (
        "at most 3 bullets with figures in the most recent job and 1 in every other job, each job's first bullet "
        "among them")
    assert validate.figure_bullets_rule("v54") == ("at most 3 bullets with figures in the current job and 2 in every "
                                                   "other job, each job's first bullet among them")
    result = TailorResult(requested_model="demo-concise", resume=hand_built([RECENT, SECOND, THIRD]),
                          analysis=ANALYSIS, hints="", jd=HEALTH_POST, metrics_mode="estimate", prompt_version="v55",
                          page_target=1, spelling="us")
    tailor.run_checks(result, HEALTH_POST)
    assert any(f"consider keeping {validate.FIGURE_BULLETS_RULE}." in w for w in result.ats_warnings)


def test_plan_b_reads_every_jobs_first_bullet_since_v55():
    jobs = [*NO_FIGURE_JOBS, ("Fabrikam", "Junior Analyst", "Jan 2014", "Jun 2016", [
        "Prepared monthly inventory reports for the stores."])]
    resume = hand_built([RECENT, SECOND, THIRD, ["Prepared monthly inventory reports for the stores."]], quinn(jobs))
    assert validate.first_bullet_problems(resume, "B", "v55") == ["Fabrikam"]
    assert validate.first_bullet_problems(resume, "B") == ["Fabrikam"]
    assert validate.first_bullet_problems(resume, "B", "v54") == []  # an older run: the 3 most recent jobs only
    assert validate.first_bullet_problems(resume, "A", "v54") == ["Fabrikam"]


def test_a_most_recent_job_with_one_figure_bullet_is_named():
    resume = hand_built([[RECENT[0], "Wrote the billing services in Python, letting the teams ship weekly.",
                          "Added contract tests to the checkout flow, catching regressions before release."],
                         SECOND[:1], THIRD[:1]])
    assert validate.few_figure_bullets(resume, "v55") == ("Northwind Labs", 1)
    assert validate.few_figure_bullets(resume) == ("Northwind Labs", 1)
    assert validate.few_figure_bullets(resume, "v54") is None  # an older run: no such check
    line = tailor.few_figures_fix("Northwind Labs", 1)
    assert line.startswith("Northwind Labs, the most recent job, has only 1 bullet with a figure: it needs 2 or 3")
    resume.experience[0].bullets[1] = RECENT[1]
    assert validate.few_figure_bullets(resume) is None
    one = hand_built([[RECENT[1]], SECOND[:1], THIRD[:1]])  # one bullet: its one figure is enough
    assert validate.few_figure_bullets(one) is None


@pytest.mark.parametrize("plan", ["A", "B"])
def test_a_demo_run_has_2_or_3_figure_bullets_at_the_most_recent_job_and_1_at_every_other(router, registry, plan):
    result = run(router, registry, profile=quinn(), plan=plan)
    assert result.status == "ok" and result.metrics_mode == "estimate"
    counts = [sum(validate.has_figure(bullet) for bullet in exp.bullets) for exp in result.resume.experience]
    assert counts[0] in (2, 3) and counts[1:] == [1] * (len(counts) - 1), counts
    assert all(validate.has_figure(exp.bullets[0]) for exp in result.resume.experience)
    assert validate.metric_density_problems(result.resume) == []
    assert validate.first_bullet_problems(result.resume, plan) == []
    assert validate.few_figure_bullets(result.resume) is None


CONTRACT_FIRST = [  # a contract that ended this autumn is listed first, before the job held now
    ("Bluefin Commerce", "Data Engineer (Contract)", "Mar 2026", "Oct 2026", [
        "Built the order sync jobs in Python for the store team.", "Moved the store reports to Snowflake.",
        "Rebuilt the nightly exports so finance closed sooner."]),
    ("Northwind Labs", "Senior Data Engineer", "Jan 2021", "Present", [
        "Built streaming pipelines in Python for the finance team.", "Moved the clinic reports to Snowflake.",
        "Rebuilt the nightly billing jobs so finance closed the books sooner."]),
    ("Contoso", "Data Analyst", "Jun 2017", "Dec 2020", [
        "Built weekly sales dashboards for the regional managers.", "Cleaned the sales data in SQL every week."]),
]


@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_job_held_now_is_the_most_recent_job_for_the_figures(router, registry, db, plan):
    """The METRICS rule, the demo and the checks read 'the most recent job' as one job: the one held now (marked
    'Present (current role)' in <employers>, validate.current_job), also when a contract that ended is listed before
    it. A demo run passes its own checks, and its rewrite never asks one job to cut figures and another to add
    some."""
    db.set_settings({"resume_time_limit_s": 0})  # no limit: a rewrite asked for runs
    client = demo(router, registry)
    result = run(router, registry, profile=quinn(CONTRACT_FIRST), plan=plan)
    assert result.status == "ok" and result.metrics_mode == "estimate"
    counts = {result.resume.profile.companies[exp.company_index].name: sum(map(validate.has_figure, exp.bullets))
              for exp in result.resume.experience}
    assert counts["Northwind Labs"] in (2, 3) and counts["Bluefin Commerce"] == counts["Contoso"] == 1, counts
    assert validate.metric_density_problems(result.resume) == []
    assert validate.few_figure_bullets(result.resume) is None
    assert not [warning for warning in result.ats_warnings if warning.startswith("Many bullets carry figures")]
    asked = " ".join(user for kind, user in client.calls if kind == "tailor_revision")
    assert "Too many bullets carry numbers" not in asked and "the most recent job, has" not in asked


BETWEEN_JOBS = [(name, title, start, end if index else "Oct 2026", bullets)  # the most recent job ended this autumn
                for index, (name, title, start, end, bullets) in enumerate(NO_FIGURE_JOBS)]


@pytest.mark.parametrize("model", ["demo-concise", "demo-detailed"])
@pytest.mark.parametrize("plan", ["A", "B"])
def test_between_jobs_the_job_that_ended_last_is_the_most_recent_job_for_the_figures(router, registry, db, plan,
                                                                                      model):
    """No job is held now: the most recent job is the one listed first, which ended in Oct 2026 (the METRICS rule and
    validate.current_job). A demo run gives it 2 or 3 bullets with figures in both plans, so the run never asks for a
    rewrite that the demo cannot do."""
    db.set_settings({"resume_time_limit_s": 0})  # no limit: a rewrite asked for runs
    client = demo(router, registry, model=model)
    result = run(router, registry, model=model, profile=quinn(BETWEEN_JOBS), plan=plan)
    assert result.status == "ok" and result.metrics_mode == "estimate"
    counts = [sum(map(validate.has_figure, exp.bullets)) for exp in result.resume.experience]
    assert counts[0] in (2, 3) and counts[1:] == [1] * (len(counts) - 1), counts
    assert validate.few_figure_bullets(result.resume) is None
    asked = " ".join(user for kind, user in client.calls if kind == "tailor_revision")
    assert "the most recent job, has" not in asked


LATER_FIGURES = [  # the person's own figures, each in a later bullet of an older job
    NO_FIGURE_JOBS[0],
    ("Bluefin Commerce", "Data Engineer", "Jun 2019", "Feb 2022", [
        "Wrote the first batch loads from the order database into the warehouse.",
        "Added data quality checks that caught 37 broken loads before the morning reports."]),
    ("Contoso", "Data Analyst", "Jul 2016", "May 2019", [
        "Built weekly sales dashboards for the regional managers.",
        "Cleaned the sales data for 274 stores in SQL every week."]),
    ("Fabrikam", "Junior Analyst", "Jan 2014", "Jun 2016", [
        "Prepared monthly inventory reports for the stores.", "Checked 4,812 invoices a month against orders."]),
]


def test_a_job_with_room_for_fewer_projects_keeps_the_persons_own_figure(router, registry, layout_three):
    """Fabrikam's own second bullet gives a figure ('4,812 invoices'), and the page has room for 1 of its 2 projects:
    the demo keeps that one, as written, rather than inventing a size and a result for the other (prompt v55: a job
    with room for fewer projects prefers one that gives the person's own figure)."""
    result = run(router, registry, profile=quinn(LATER_FIGURES), plan="B")
    assert result.status == "ok" and result.metrics_mode == "estimate"
    fabrikam = next(exp for exp in result.resume.experience if exp.company_index == 3)
    # as written, with a few more words since prompt v56 when it ends short, so it fills its line
    assert len(fabrikam.bullets) == 1
    assert fabrikam.bullets[0].startswith("Checked 4,812 invoices a month against orders")


def test_every_job_opens_with_a_figure_when_its_own_is_in_a_later_bullet(router, registry):
    """Older jobs whose own figure is in a later bullet still open with a figure (prompt v55: every job's first bullet
    gives its size and its result, that project's own figures first), and every figure of the person's own is kept."""
    result = run(router, registry, profile=quinn(LATER_FIGURES), plan="B")
    assert result.status == "ok"
    assert validate.first_bullet_problems(result.resume, "B") == []
    assert not [warning for warning in result.ats_warnings
                if warning.startswith("These jobs do not open with a measured result")]
    text = " ".join(bullet for exp in result.resume.experience for bullet in exp.bullets)
    assert "37 broken loads" in text and "274 stores" in text and "4,812 invoices" in text
    own = validate.project_notes(result.resume.profile, "B")
    assert validate.metric_density_problems(result.resume, own) == []


AFTER_A_COMMA = [  # the person's own figures after a bullet's first comma, the most common shape
    ("Northwind Labs", "Senior Data Engineer", "Mar 2022", "Present", [
        "Built streaming pipelines in Python for the finance team.",
        "Moved the clinic reports to Snowflake, cutting report runs from 46 to 34 minutes.",
        "Rebuilt the nightly billing jobs so finance closed the books sooner."]),
    ("Bluefin Commerce", "Data Engineer", "Jun 2019", "Feb 2022", [
        "Wrote the first batch loads from the order database into the warehouse.",
        "Rebuilt the nightly exports, cutting the month-end close from 9 to 4 days."]),
    NO_FIGURE_JOBS[2],
]


def test_a_job_led_by_the_persons_own_figure_keeps_it_as_written(router, registry):
    """Plan B in estimate mode: the project that gives the person's own figure leads its job, and the figure comes after
    the bullet's first comma. The demo keeps that bullet as written, rather than cutting the figure off and giving the
    same project a made-up size and result in the first bullet, the one a recruiter reads (prompt v55: a job's first
    bullet gives that project's own figures when it has them). Since prompt v56 the demo may end it with a few words
    that fill its line (fake_client.filled): it opens with the person's own words and figure, and adds no figure."""
    result = run(router, registry, profile=quinn(AFTER_A_COMMA), plan="B")
    assert result.status == "ok" and result.metrics_mode == "estimate"
    owns = ["Moved the clinic reports to Snowflake, cutting report runs from 46 to 34 minutes",
            "Rebuilt the nightly exports, cutting the month-end close from 9 to 4 days"]
    for exp, own in zip(result.resume.experience[:2], owns):
        assert exp.bullets[0].startswith(own) and not validate.has_figure(exp.bullets[0][len(own):]), exp.bullets[0]
    assert validate.first_bullet_problems(result.resume, "B") == []


def test_a_project_carried_into_a_second_bullet_never_repeats_the_persons_own_figure(router, registry, layout_three):
    """Bluefin Commerce and Contoso have 2 projects each and room for 3 bullets, so one project carries a second
    bullet: one with no figure of the person's own. Their own figures ('37 broken loads', '274 stores') are each one
    result of one project, said once."""
    result = run(router, registry, profile=quinn(LATER_FIGURES[:3]), plan="B")
    assert result.status == "ok" and result.metrics_mode == "estimate"
    assert [len(exp.bullets) for exp in result.resume.experience[1:]] == [3, 3]  # a project carries a second bullet
    bullets = [bullet for exp in result.resume.experience for bullet in exp.bullets]
    assert [sum(own in bullet for bullet in bullets) for own in ("37 broken loads", "274 stores")] == [1, 1], bullets


def test_the_rewrite_never_asks_to_cut_the_persons_own_figures(router, registry, db):
    """Plan B in estimate mode: Bluefin Commerce's own bullets each give a figure ('for 300 stores', 'by 40%'), which
    the demo keeps, so every one of its bullets carries a figure of the person's own. The rewrite pass, asked for other
    polish, never tells the model to cut them: in a run the person's own figures never count toward the density, in
    either mode (prompt v55; tailor.run_tailor's own_figures)."""
    db.set_settings({"resume_time_limit_s": 0})  # no limit: the rewrite runs
    client = demo(router, registry)
    result = run(router, registry, jd=DATA_POST, profile=career(6), plan="B")
    assert result.status == "ok" and result.metrics_mode == "estimate"
    bluefin = next(exp for exp in result.resume.experience
                   if result.resume.profile.companies[exp.company_index].name == "Bluefin Commerce")
    assert len(bluefin.bullets) >= 2 and all(validate.has_figure(bullet) for bullet in bluefin.bullets)
    asked = client.revision().split(prompts.RETRY_MARKER)[1].split("Revise the previous draft")[0]
    assert asked.strip() and "Too many bullets carry numbers" not in asked


def own_figure_second(data: dict) -> None:
    """A first draft whose jobs 2 and 3 open with their bullet that has no figure, the person's own figure in the
    bullet after it (Bluefin Commerce: '37 broken loads', Contoso: '274 stores')."""
    for exp in data["sections"]["experience"]:
        if exp["company_index"] in (1, 2):
            exp["bullets"].sort(key=validate.has_figure)


def test_the_first_bullet_line_keeps_the_persons_own_figures(router, registry, db, layout_three):
    """Plan B in estimate mode: two older jobs open without a figure. The rewrite's line asks for each first bullet's
    size and result, keeps a bigger figure from other work in its later bullet and says the METRICS rule's counts (1
    bullet with figures in every older job): it also says the person's own figures stay, so the three never add up to
    'cut the person's figure'."""
    db.set_settings({"resume_time_limit_s": 0})  # no limit: the rewrite runs
    client = demo(router, registry, own_figure_second)
    assert run(router, registry, profile=quinn(LATER_FIGURES), plan="B").status == "ok"
    draft = client.revision().split("<previous_draft>")[1].split("</previous_draft>")[0]
    bluefin = draft.split("company_index 1 (Bluefin Commerce)")[1].split("company_index 2")[0]
    assert "[1] Added data quality checks that caught 37 broken loads" in bluefin  # its own figure, in a later bullet
    asked = client.revision().split(prompts.RETRY_MARKER)[1].split("Revise the previous draft")[0]
    assert "These jobs open without a measured result: Bluefin Commerce, Contoso." in asked
    assert ("a bigger figure from other work stays in its own later bullet. Keep "
            f"{validate.FIGURE_BULLETS_RULE}; the candidate's own figures stay, even beyond these counts.") in asked


# ------------------------------------------------------------------ (a) no marks
def test_the_box_lists_only_what_the_job_asks_for(router, registry):
    result = run(router, registry, jd=POST)
    assert result.status == "ok"
    check = tailor.check_lists(result)
    assert set(check) == {"missing"} and check["missing"] == ["C#", "MongoDB", "React Native"]
    assert main.public_run(result)["check"] == check
    assert any(flag.terms for flag in result.flags)  # the run's own notes still hold the marks, shown nowhere
    assert tailor.check_lists(TailorResult(requested_model="m")) == {"missing": []}


def test_a_saved_run_reads_back_without_an_added_list(client):
    answer = tailored(client)
    assert answer["status"] == "ok" and answer["check"] == {"missing": ["C#", "MongoDB", "React Native"]}
    assert client.get(f"/api/runs/{answer['run_id']}").json()["check"] == answer["check"]
    saved = client.app.state.db.get_run(answer["run_id"])
    assert tailor.check_lists(saved) == answer["check"]


@pytest.mark.skipif(shutil.which("node") is None, reason="runs the Tailor page's own script with Node.js")
def test_the_page_shows_only_the_missing_list(tmp_path):
    runs = [
        BOTH,  # a saved answer that still holds an added list: never shown
        {"check": {"missing": [], "added": BOTH["check"]["added"]}},
        {"check": {"missing": ["<b>x</b>"]}},
        {"check": {"missing": []}},
    ]
    seen = node_run(tmp_path, CHECK_HARNESS, TAILOR_PAGE, {"user": {"admin": False, "runs": runs}})["user"]
    assert seen[0] == {"hidden": False, "title": ["Check before you send"], "lines": [MISSING_LINE],
                       "tags": ["H3", "P", "STRONG"]}
    assert seen[1]["hidden"] is True and seen[1]["lines"] == []
    assert seen[2]["lines"] == [
        ("This job asks for, but your resume doesn't show: <b>x</b>. If you have done any of these, add them to that "
         "job's Projects notes on the Profile page, then tailor again.")] and seen[2]["tags"] == ["H3", "P", "STRONG"]
    assert seen[3]["hidden"] is True
    page = TAILOR_PAGE.read_text(encoding="utf-8")
    assert "ADDED_LEAD" not in page and "Added to match this job" not in page


# ------------------------------------------------------------------ the README and the Settings page, in plain words
def test_the_readme_and_settings_say_it_plainly():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for phrase in (
        ("5. **Check before you send**: a box under the result's chips lists what the job asks for that your resume "
         "does not show, for every account:"),
        "The box comes back when you open the run again, and it is hidden when the list is empty.",
        "The job's skills that your resume does not show yet go in your most recent job first.",
        "An older job gets one only when its own work used it.",
        "A required skill that your resume and notes never show is written in as a small, careful mention.",
        "The app does not mark it.",
        "Your most recent job gets 2 or 3 bullets with numbers.",
        "Each other job gets 1: its first bullet, with its size and its result.",
        "Your own numbers are used first and never changed.",
        ("A rewrite that adds a missing required skill, the post's language or the post's keywords (under 80%) "
         "always runs too, so such a resume takes a little longer."),
    ):
        assert phrase in readme, phrase
    for old in (
        "The app marks each one your hints and notes do not back",
        "each one your own bullets for that job do not name is marked for you to check",
        'the bullet is flagged "Added to match the posting (Python).',
        "Second, what the AI added to match the job",
        "at the most plausible employer",
        "every other job in at most 1 more",
        "Your own numbers come first and are always kept, even beyond these counts.",
    ):
        assert old not in readme, old
    settings = (ROOT / "app/web/templates/settings.html").read_text(encoding="utf-8")
    start = settings.index('<p id="time-limit-help">')
    assert ("a rewrite that adds a missing required skill, the post's language or the post's keywords (under 80%) "
            "always runs, so such a resume takes a little longer") in " ".join(
                settings[start:settings.index("</p>", start)].split())


def test_the_readme_and_settings_promise_no_marks():
    """Since v55 no page shows a person a mark: the README and the Settings page ask them, in plain words, to check the
    numbers, skills, headline and titles the AI adds, and never say the app flags those for them."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for phrase in (
        "It cannot know your real history: read every number and every skill it adds before you send it.",
        "- numbers in bullets: realistic estimates for you to check (default), or only the numbers you give",
        "- **Metrics are estimates until you check them.**",
        "- **Related skills come second.**",
        "Check them, and keep only what you really have.",
        "When it is not your own current title, check it before you send. The cover letter names your own title.",
        "Every title stays a suggestion: use a title you can honestly claim.",
    ):
        assert phrase in readme, phrase
    for old in (
        "the app flags every number and every inferred skill for you to confirm",
        "realistic estimates flagged for you to confirm",
        "Metrics are estimates until you confirm them.",
        "Related skills are marked.",
        "Each added one is flagged",
        "when it is not your own current title, it is marked for you to check",
        'flagged "Use a title you can honestly claim."',
    ):
        assert old not in readme, old
    settings = (ROOT / "app/web/templates/settings.html").read_text(encoding="utf-8")
    assert '<option value="estimate">Add realistic estimates (check each one before you send)</option>' in settings
    assert "flagged for you to confirm" not in settings


def test_the_readme_asks_the_person_to_check_the_years():
    """No page shows a run's own notes (its flags), so the README never says the app asks about a number of years or
    marks one: it asks the person to check the years in the summary, and the demo shows the checks, not flags."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for phrase in (
        ("It uses the second number only when you did that field's work from the start of that job and in every job "
         "since, and when it is at least the years the post asks for. Check it before you send: if it does not hold, "
         'remove it and write "now" before what you build. Check any other number of years in the summary too.'),
        "They exist to show the flow (fit to one page, the checks, retries)",
    ):
        assert phrase in readme, phrase
    for old in ("The app asks you to confirm it", "A number of years the app did not give is marked for you to check.",
                "flags for invented numbers"):
        assert old not in readme, old
