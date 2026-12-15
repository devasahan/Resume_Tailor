"""Plan B's checks and notes, as the review of Plan B asked: the cover letter gives the person's own current title,
every added tool is flagged at every job (also one the post does not name), the line under the name is flagged when
it is the post's role and not the person's title, a figure is the person's own only at its own job, the fix round asks
the older jobs for no new figures or results, and a kept title gets no spelling note. Plan A stays as it was. Every
person and employer here is invented."""
import asyncio

from app.llm.fake_client import FakeClient
from app.pipeline import rules, validate
from app.pipeline.tailor import run_tailor
from app.prompts import cover_user
from app.schemas import JDAnalysis, Resume, ResumeExperience

from .test_plan_b import JD, career

STAFF_JD = JD.replace("Senior Data Engineer", "Staff Data Engineer")


def tailor(router, db, profile, plan="A", jd=JD, **kw):
    return asyncio.run(run_tailor(router, db, profile=profile, profile_id=None, jd=jd, model_id="demo-concise",
                                  plan=plan, **kw))


def recorded(monkeypatch) -> list[tuple[str, str]]:
    """(schema name, user prompt) of every call the demo models get."""
    sent: list[tuple[str, str]] = []
    answer = FakeClient.generate_structured

    async def record(self, **kw):
        sent.append((kw["schema_name"], kw["user"]))
        return await answer(self, **kw)

    monkeypatch.setattr(FakeClient, "generate_structured", record)
    return sent


def built(profile, bullets: list[list[str]], headline: str = "Senior Data Engineer", skills=()) -> Resume:
    experience = [ResumeExperience(company_index=i, job_title=c.job_title, bullets=bullets[i])
                  for i, c in enumerate(profile.companies)]
    return Resume(profile=profile, headline=headline, summary="", experience=experience,
                  skills=[{"category": "Tools", "skills": list(skills)}] if skills else [])


ANALYSIS = JDAnalysis(target_role="Senior Data Engineer", general_role="Data Engineer", seniority="Senior",
                      domain="retail", must_have_skills=["Python", "SQL"], nice_to_have_skills=[],
                      keywords=["Airflow", "AWS"])


# ---------------------------------------------------------------- the cover letter
def test_the_plan_b_letter_gives_the_current_jobs_own_title(router, db, monkeypatch):
    sent = recorded(monkeypatch)
    profile = career(3)
    profile.companies[0].job_title = "Data Analyst"
    result = tailor(router, db, profile, plan="B", cover_letter=True, jd=STAFF_JD)
    assert result.resume.headline == "Staff Data Engineer"
    letter_prompt = next(user for name, user in sent if name == "cover_letter")
    assert "Headline: Data Analyst\n" in letter_prompt
    assert "as Data Analyst at Northwind Labs" in result.cover_letter.paragraphs[0]
    assert "today as Staff Data Engineer" not in " ".join(result.cover_letter.paragraphs)
    # Plan A's letter prompt is as before: the headline
    resume = result.resume
    assert cover_user(JD, resume, result.analysis, "Fabrikam", "", "") == cover_user(
        JD, resume, result.analysis, "Fabrikam", "", "", headline=resume.headline)
    assert validate.letter_title(resume) == "Staff Data Engineer"
    assert validate.letter_title(resume, "B") == "Data Analyst"


# ---------------------------------------------------------------- flags
def test_every_job_with_an_added_tool_has_a_flag():
    profile = career(6)
    bullets = [[f"Built pipeline {n} in Python and SQL on AWS with Airflow." for n in range(8)],
               [f"Moved order load {n} to Python with SQL checks on AWS." for n in range(5)],
               ["Wrote the order services in Java and Python for 300 stores."],
               ["Cleaned the sales data in Python and SQL every week."],
               ["Prepared monthly inventory reports in SQL."],
               ["Entered supplier orders in Python scripts."]]
    flags = validate.added_tool_flags(built(profile, bullets), ANALYSIS, "")
    assert len(flags) > 12  # no cap: the older jobs' are the ones that matter most
    assert {f.section for f in flags} == {f"experience:{i}" for i in range(6)}


def test_a_tool_the_post_does_not_name_is_flagged_too():
    profile = career(3)
    bullets = [list(c.bullets) for c in profile.companies]
    bullets[2] = [("Cleaned the sales data in Python and SQL, then loaded it to Kafka and dbt models on "
                   "Terraform-built AWS with GitHub Actions.")]
    tools = ["Looker", *rules.OFFICIAL_NAMES, *validate.AI_TOOLS, *validate.COMMON_YEAR, "Kafka", "Terraform"]
    flags = validate.added_tool_flags(built(profile, bullets), ANALYSIS, "", tools=tools)
    contoso = [f.reason for f in flags if f.section == "experience:2"]
    assert len(contoso) == 1
    for term in ("Python", "SQL", "AWS", "Kafka", "dbt", "Terraform", "GitHub Actions"):
        assert f"'{term}'" in contoso[0]
    assert "'GitHub'" not in contoso[0]  # inside 'GitHub Actions'
    # Northwind Labs' own bullets name Kafka: no flag for it there
    own = validate.added_tool_flags(built(profile, [["Built streaming pipelines in Kafka."], [], []]), ANALYSIS, "",
                                    tools=tools)
    assert own == []


def test_a_plan_b_run_flags_a_non_post_tool(router, db, monkeypatch):
    from app.pipeline import tailor as tailor_module

    given: list[list[str]] = []

    def with_kafka(resume, analysis, hints, language=None, tools=()):
        given.append(list(tools))
        return original(resume, analysis, hints, language, tools)

    original = validate.added_tool_flags
    monkeypatch.setattr(tailor_module.validate, "added_tool_flags", with_kafka)
    result = tailor(router, db, career(3), plan="B")
    assert given and all({"Kafka", "dbt", "GitHub Actions"} <= set(tools) for tools in given)
    skills = {skill for group in result.resume.skills for skill in group.skills}
    assert skills and skills <= set(given[-1])  # the resume's own skills too


def test_the_headline_is_flagged_when_it_is_not_the_current_title(router, db):
    profile = career(3)
    profile.companies[0].job_title = "Data Analyst"
    result = tailor(router, db, profile, plan="B", jd=STAFF_JD)
    flag = next(f for f in result.flags if f.section == "headline" and "your current title" in f.reason)
    assert flag.level == "verify" and flag.text == "Staff Data Engineer"
    assert "'Data Analyst'" in flag.reason and "Keep it only if it fairly describes you." in flag.reason
    same = tailor(router, db, career(3), plan="B")  # 'Senior Data Engineer' both
    assert not [f for f in same.flags if "your current title" in f.reason]
    plan_a = tailor(router, db, profile, plan="A", jd=STAFF_JD)
    assert not [f for f in plan_a.flags if "your current title" in f.reason]


def test_a_figure_is_the_persons_own_only_at_its_own_job():
    profile = career(3)  # Bluefin Commerce's own bullets: '300 stores', '40%'; Contoso's give no figure
    bullets = [list(c.bullets) for c in profile.companies]
    bullets[1][0] = "Wrote the order services in Java for 300 stores, cutting errors by 40%."
    bullets[2][0] = "Cut sales report errors by 40% for 300 stores with weekly checks in Excel."
    resume = built(profile, bullets)
    flags = validate.claim_flags(resume, "", "", validate.project_notes(profile, "B"), "B")
    assert [f.reason for f in flags if f.section == "experience:1"] == []
    contoso = [f.reason for f in flags if f.section == "experience:2"]
    assert contoso and "'40%'" in contoso[0] and "'300'" in contoso[0]
    # Plan A reads every note as before
    assert not [f for f in validate.claim_flags(resume, "", "", validate.project_notes(profile, "B"))
                if f.section == "experience:2" and "estimate" in f.reason]


def test_plan_b_says_a_figure_stays_at_its_own_job():
    from app.prompts import tailor_system

    system = tailor_system(plan="B")
    assert "a figure from one job's original bullets is never another job's" in system
    # prompt v55: every job follows the METRICS rule's counts, its own figures first and every one in a bullet the
    # resume keeps kept
    assert ("Every job follows the METRICS rule's counts, older jobs too: its own figures come first (those of its "
            "original bullets and notes, and the hints), exactly as written, and every one in a bullet the resume "
            "keeps is kept") in system
    assert "Older jobs use only the figures of their own original bullets" not in system


# ---------------------------------------------------------------- the fix round and the notes
def test_the_fix_round_asks_every_job_for_results_since_v55(router, db, monkeypatch):
    """Since prompt v55 every job's first bullet gives its size and its result in Plan B too (an older job's own
    figures first, else an estimate), so the check reads every job; a run made before read only the 3 most recent.
    The demo opens every job that way, so its fix round asks no job for one."""
    sent = recorded(monkeypatch)
    tailor(router, db, career(6), plan="B")
    revision = next((user for name, user in sent if name == "tailor_revision"), "")
    asked = (revision.split("Your previous answer was rejected")[1].split("Revise the previous draft")[0] if revision
             else "")
    for older in ("Contoso", "Fabrikam", "Tailspin Toys"):
        assert older not in asked
    assert "These jobs open without a measured result" not in asked
    assert "with its size and its result as figures (for example 'for 83K" not in asked
    profile = career(6)
    resume = built(profile, [["Built it."], ["Wrote it."], ["Ran it."], ["Cleaned it."], ["Made it."], ["Did it."]])
    assert validate.first_bullet_problems(resume, "B") == [company.name for company in profile.companies]
    assert validate.first_bullet_problems(resume, "B", "v54") == ["Northwind Labs", "Northwind Labs",
                                                                  "Bluefin Commerce"]
    assert len(validate.first_bullet_problems(resume)) == 6
    assert "6 bullets" in " ".join(validate.thin_text_problems(resume))
    assert "3 bullets" in " ".join(validate.thin_text_problems(resume, "B"))
    assert len(validate.weak_bullets(resume, "B")) == 3 and len(validate.weak_bullets(resume)) == 6


def test_plan_b_notes_name_no_older_job_for_its_opener(router, db):
    result = tailor(router, db, career(6), plan="B")
    openers = [w for w in result.ats_warnings if w.startswith("These jobs do not open with a measured result")]
    assert not [w for w in openers if "Contoso" in w or "Fabrikam" in w or "Tailspin Toys" in w]


def test_the_era_fix_in_plan_b_never_moves_ai_tools_to_recent_jobs(router, db, monkeypatch):
    sent = recorded(monkeypatch)
    monkeypatch.setattr(validate, "era_problems",
                        lambda resume, plan="A": [("Contoso (Jul 2016 - May 2019) mentions dbt, which only became "
                                                   "common in 2020.")])
    tailor(router, db, career(3), plan="B")
    revision = next(user for name, user in sent if name == "tailor_revision")
    assert ("Replace each one with a tool of that time, or remove it; keep the same number of bullets per employer."
            in revision)
    assert "AI tools only to the one or two most recent jobs" not in revision
    sent.clear()
    tailor(router, db, career(3), plan="A")
    revision = next(user for name, user in sent if name == "tailor_revision")
    assert (" Move each one to a later job where it was common (AI tools only to the one or two most recent jobs), or "
            "replace it with a tool of that time; keep the same number of bullets per employer." in revision)


def test_a_kept_title_gets_no_spelling_note(router, db):
    profile = career(3)
    profile.companies[2].job_title = "Data Visualization Analyst"
    result = tailor(router, db, profile, plan="B", spelling="eu")
    assert result.resume.experience[2].job_title == "Data Visualization Analyst"
    assert not [w for w in result.ats_warnings if "Visualization" in w]
    resume = result.resume
    assert "Visualization" in validate.spelling_problems(resume, None, "eu", result.analysis)
    assert "Visualization" not in validate.spelling_problems(resume, None, "eu", result.analysis, plan="B")
