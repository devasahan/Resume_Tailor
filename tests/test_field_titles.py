"""Older job titles stay in the target's field (prompt v50, the owner's choice): for a "Senior Machine Learning
Engineer" post the older jobs read "Machine Learning Engineer", "Data Scientist" and "Junior Data Scientist", not
"Software Engineer" and "Junior Software Engineer"; a plain post ("Senior Software Engineer") keeps plain titles; a
title still fits its dates, never steps down and is never the same at three employers in a row. A run made since v50
whose older job has a plain title over field work is asked to choose it again; a run saved before keeps its checks.
Every person, employer and product here is invented."""
import asyncio
import itertools

import pytest

from app.llm.fake_client import _title_ladder
from app.pipeline import validate
from app.pipeline.tailor import run_tailor
from app.prompts import PROMPT_VERSION, tailor_system
from app.schemas import Company, Contact, Education, ExperienceOut, JDAnalysis, Profile

from .test_validate import make_output

ML_POST = (
    "Senior Machine Learning Engineer at Contoso. You will train, evaluate and ship machine learning models for "
    "product search: feature engineering, model evaluation, PyTorch training jobs and model serving on Kubernetes. "
    "Required: Python, PyTorch, scikit-learn, SQL, feature engineering, model evaluation. Nice to have: Spark, MLflow."
)
AI_POST = (
    "Senior AI Engineer at Contoso. You will build LLM agents and retrieval-augmented generation (RAG) for support. "
    "Required: Python, LLM evaluation, RAG, PostgreSQL, AWS. Nice to have: LangChain, pytest."
)
PLAIN_POST = (
    "Senior Software Engineer at Contoso. You will build REST APIs and web services in Python and PostgreSQL. "
    "Required: Python, REST APIs, PostgreSQL, Docker, AWS. Nice to have: Redis, pytest."
)


def taylor(n: int = 5) -> Profile:
    """Taylor Quinn: five jobs, newest first; Bluefin Commerce ended in 2024, the three before it before 2023."""
    companies = [
        Company(name="Northwind Labs", start="Mar 2024", end="Present", mode="Remote"),
        Company(name="Bluefin Commerce", start="Jan 2022", end="Feb 2024", mode="Remote"),
        Company(name="Contoso", start="Jun 2020", end="Dec 2021", mode="Hybrid"),
        Company(name="Fabrikam", start="Jul 2018", end="May 2020", mode="Onsite", location="Austin, TX"),
        Company(name="Tailspin Toys", start="Jun 2016", end="Jun 2018", mode="Onsite", location="Austin, TX"),
    ][:n]
    return Profile(
        name="Taylor Quinn",
        contact=Contact(email="taylor@example.com", phone="(555) 010-2030", location="Austin, TX"),
        companies=companies,
        education=[Education(school="University of Texas at Austin", degree="B.S.", field="Computer Science",
                             end="2016")],
    )


def posting(target: str, general: str) -> JDAnalysis:
    return JDAnalysis(target_role=target, general_role=general, seniority="Senior", domain="AI",
                      must_have_skills=[], nice_to_have_skills=[], keywords=[])


ML = posting("Senior Machine Learning Engineer", "Machine Learning Engineer")
ML_BULLETS = ["Trained a churn model with scikit-learn on cleaned order data, cutting false alerts by a third.",
              "Built feature engineering jobs in pandas for the ranking model, so analysts stopped joining tables."]
API_BULLETS = ["Built REST APIs for the order service in Python, cutting checkout errors by a fifth.",
               "Wrote pytest suites for the billing endpoints, so releases stopped breaking invoices."]


def titled(titles: list[str], bullets: list[list[str]] | None = None):
    """Taylor Quinn's resume with these titles (newest first) and these bullets per job."""
    out = make_output(n=1)
    out.sections.experience = [
        ExperienceOut(company_index=i, job_title=title, bullets=(bullets[i] if bullets else ML_BULLETS))
        for i, title in enumerate(titles)
    ]
    return validate.build_resume(taylor(len(titles)), out)


def demo(router, db, jd: str, n: int = 5):
    result = asyncio.run(run_tailor(router, db, profile=taylor(n), profile_id=None, jd=jd, model_id="demo-concise"))
    assert result.status == "ok", result.error
    return result


def in_ml_field(title: str) -> bool:
    return validate._in_field(validate._field_words(title), {"ai"})


# ------------------------------------------------------------------ the prompt
def test_the_prompt_is_v50_and_keeps_older_titles_in_the_field():
    text = tailor_system("estimate")
    assert PROMPT_VERSION == "v51"
    assert ("the jobs before that one stay in the target's field down to the oldest, at lower levels or in the "
            "field's nearest common titles") in text
    assert ('(for a "Senior Machine Learning Engineer" post: "Machine Learning Engineer", "Data Scientist", '
            '"Junior Data Scientist"') in text
    assert 'a job gets a plain title ("Software Engineer") only when its own bullets have no work in that field' in text
    assert ('a post with a plain title ("Senior Software Engineer") keeps plain titles ("Software Engineer", '
            '"Junior Software Engineer")') in text
    assert "the oldest of them have plain titles" not in text and "step back toward a plain title" not in text
    # older jobs show earlier work of the same field
    assert ("Older jobs show earlier work of the same field, not generic engineering; for an AI post, for example: "
            "data preparation, feature work, and model training and evaluation first") in text
    assert "services, APIs and tests first" not in text
    # the rules kept
    assert ('titles named for AI ("AI Engineer", "LLM Engineer", "Generative AI Engineer") became common only in '
            "2023") in text
    assert "A title never steps down from one job to the next" in text
    assert "Never give three employers in a row the same title" in text
    assert "Use plain, common titles, never inflated or invented ones." in text
    assert ('a step closer to the target (for example "Data Scientist" then "Machine Learning Engineer")') in text


# ------------------------------------------------------------------ the demo's paths
@pytest.mark.parametrize("count,ladder", [
    (3, ["Senior Machine Learning Engineer", "Machine Learning Engineer", "Data Scientist"]),
    (4, ["Senior Machine Learning Engineer", "Machine Learning Engineer", "Data Scientist", "Junior Data Scientist"]),
    (5, ["Senior Machine Learning Engineer", "Machine Learning Engineer II", "Machine Learning Engineer",
         "Data Scientist", "Junior Data Scientist"]),
])
def test_the_demos_ml_path_stays_in_the_field(count, ladder):
    assert _title_ladder("Senior", "Machine Learning Engineer", count) == ladder
    assert all(in_ml_field(title) for title in ladder)


def test_a_plain_post_keeps_plain_titles():
    for count in (3, 5, 7):
        ladder = _title_ladder("Senior", "Software Engineer", count)
        assert all(validate._field_words(title) == set() for title in ladder), ladder
    assert _title_ladder("Senior", "Software Engineer", 5) == [
        "Senior Software Engineer", "Software Engineer", "Associate Software Engineer",
        "Junior Software Engineer", "Junior Software Engineer"]


@pytest.mark.parametrize("prefix,base", [
    ("Senior", "Machine Learning Engineer"), ("Senior", "AI Engineer"), ("Senior", "Software Engineer"),
    ("Senior", "AI Platform Engineer"), ("Lead", "Machine Learning Engineer"), ("", "Machine Learning Engineer"),
    ("Senior", "Backend Engineer"), ("Senior", "MLOps Engineer"),
])
def test_no_demo_path_steps_down_or_repeats_a_title_three_times(prefix, base):
    for count in range(2, 9):
        titles = _title_ladder(prefix, base, count)
        for newer, older in itertools.pairwise(titles):
            assert validate.title_level(newer)[1] >= validate.title_level(older)[1], titles
        assert not any(titles[i] == titles[i + 1] == titles[i + 2] for i in range(len(titles) - 2)), titles


def test_a_five_job_ml_run_stays_in_the_field(router, db):
    result = demo(router, db, ML_POST)
    titles = [exp.job_title for exp in result.resume.experience]
    assert titles == ["Senior Machine Learning Engineer", "Machine Learning Engineer II", "Machine Learning Engineer",
                      "Data Scientist", "Junior Data Scientist"]
    assert validate.title_growth_problems(result.resume) == []
    assert validate.title_path_problems(result.resume, result.analysis) == ([], False)


def test_a_three_job_ml_run_stays_in_the_field(router, db):
    result = demo(router, db, ML_POST, n=3)
    titles = [exp.job_title for exp in result.resume.experience]
    assert titles == ["Senior Machine Learning Engineer", "Machine Learning Engineer", "Data Scientist"]


def test_a_plain_post_run_keeps_plain_titles(router, db):
    result = demo(router, db, PLAIN_POST)
    titles = [exp.job_title for exp in result.resume.experience]
    assert all(validate._field_words(title) == set() for title in titles), titles
    assert titles[0] == "Senior Software Engineer"


def test_an_older_job_that_ended_before_2023_is_never_an_ai_engineer(router, db):
    result = demo(router, db, AI_POST)
    resume = result.resume
    for exp in resume.experience[1:]:
        company = resume.profile.companies[exp.company_index]
        if validate.end_year(company.end) < validate.AI_TITLE_YEAR:
            assert "AI" not in exp.job_title.split(), (company.name, exp.job_title)
    titles = [exp.job_title for exp in resume.experience]
    assert titles == ["Senior AI Engineer", "AI Engineer II", "Machine Learning Engineer", "Data Scientist",
                      "Junior Data Scientist"]


# ------------------------------------------------------------------ the checks
def test_an_associate_to_senior_ml_path_passes_the_growth_checks():
    resume = titled(["Senior Machine Learning Engineer", "Machine Learning Engineer",
                     "Associate Machine Learning Engineer"])
    assert validate.fix_title_regressions(resume) == []
    assert validate.title_growth_problems(resume) == []
    assert validate.title_path_problems(resume, ML) == ([], False)


def test_a_data_scientist_is_in_the_ml_field():
    resume = titled(["Senior Machine Learning Engineer", "Data Scientist", "Junior Data Scientist"])
    assert validate.title_path_problems(resume, ML) == ([], False)


def test_a_plain_older_title_over_ml_work_is_named_since_v50():
    resume = titled(["Senior Machine Learning Engineer", "Machine Learning Engineer", "Software Engineer"])
    problems, strong = validate.title_path_problems(resume, ML)
    assert strong and len(problems) == 1
    assert "'Software Engineer' at Contoso" in problems[0] and "'Machine Learning Engineer'" in problems[0]
    assert validate.title_path_problems(resume, ML, "v50") == (problems, strong)
    # a run saved before v50 keeps its checks: the job before the current one is in the field, so nothing to ask
    assert validate.title_path_problems(resume, ML, "v49") == ([], False)


def test_a_plain_older_title_over_other_work_stays():
    bullets = [ML_BULLETS, ML_BULLETS, API_BULLETS]
    resume = titled(["Senior Machine Learning Engineer", "Machine Learning Engineer", "Software Engineer"], bullets)
    assert validate.title_path_problems(resume, ML) == ([], False)


def test_an_older_job_in_another_role_keeps_its_title():
    # a 'Software Engineer' before a product post changed roles: a product title there would claim one never held
    bullets = [["Owned the product roadmap for checkout, lifting product adoption by a fifth."]] * 3
    resume = titled(["Senior Product Manager", "Product Manager", "Software Engineer"], bullets)
    assert validate.title_path_problems(resume, posting("Senior Product Manager", "Product Manager")) == ([], False)


def test_a_plain_post_never_asks_for_field_titles():
    resume = titled(["Senior Software Engineer", "Software Engineer", "Junior Software Engineer"])
    assert validate.title_path_problems(resume, posting("Senior Software Engineer", "Software Engineer")) == ([], False)


def test_a_fix_round_asks_for_titles_in_the_field(router, db, registry):
    from app.llm.fake_client import FakeClient

    from .test_title_and_language import Changes

    def plain_oldest(sections):
        for exp, title in zip(sections["experience"][2:], ["Software Engineer", "Software Engineer",
                                                           "Junior Software Engineer"]):
            exp["job_title"] = title

    client = Changes(FakeClient(registry.get("demo-concise")), plain_oldest)
    router.overrides["demo-concise"] = client
    result = demo(router, db, ML_POST)
    asked = client.fix_round()
    assert result.retries == 1 and "The job titles do not lead into the target's field:" in asked
    assert "stay in that field at lower levels or in its nearest common titles" in asked
    assert "step back toward a plain title" not in asked
    assert [exp.job_title for exp in result.resume.experience][2:] == [
        "Machine Learning Engineer", "Data Scientist", "Junior Data Scientist"]
