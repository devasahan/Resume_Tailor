"""The marks on what was added to match the job post (prompt v54), and the demo's reading of a plus, after a review.

The review found: the post's people and documentation in the post's own words ("technical documentation", "QA
engineers") lost their mark at every mention; a term and a longer one holding it ("designers", "UX designers") were
both listed for one place; the role the summary opens with ("Engineering Manager with 10+ years ...") was read as the
post's people ("engineering managers"); two jobs at one employer were told apart only when both were marked; and the
demo read "Kubernetes and Terraform are required, and MongoDB is a plus." as three nice-to-haves. A check of those
fixes found three more: a sentence that opens with the post's people ("Engineering managers and ...") lost its mark
under the headline "Engineering Manager"; a term a bullet names on its own beside a longer one ("React" beside "React
Native") lost its mark; and the demo cut a plus list in brackets, after a plus heading or beside "requirements
gathering" at its last ", and". A third check found two more: the demo cut a plus list that says it is not required
("... is preferred but not required.") at its last ", and", and a term a bullet names only inside a longer one
("Android" in "Android SDK") was marked in the role the summary opens with ("Android Engineer with 7+ years ...").
A fourth check found that the demo still cut such a list when "isn't required" has a curly apostrophe, as in a post
pasted from a career site, or when the post says "No degree required", "by no means required" or "not at all
required", and that it took a skill the post calls "not only required" as a plus. Every person, employer and figure
here is invented."""
import asyncio
from pathlib import Path

import pytest

from app import main, prompts
from app.llm import fake_client
from app.pipeline import tailor, validate
from app.schemas import Flag, JDAnalysis, Resume, TailorResult

from .test_job_match import JOBS, POST, SPORTS, SUMMARY, TEAM, marked, resume_of, taylor

MUST = ["TypeScript", "React", "GraphQL", "AWS"]
PLAIN_HINTS = "I build TypeScript, React and GraphQL apps on AWS."
DOCS_AND_QA = ["technical documentation", "QA engineers"]
QA_BULLET = ("Built the TypeScript and React intake app with the QA engineers, writing its technical documentation and "
             "cutting intake errors from 41 to 6 a week.")
API_BULLET = "Wrote the GraphQL API on AWS, shipping 23 releases a quarter without rollbacks."
QA_SUMMARY = SUMMARY.replace("with designers", "with the QA engineers, writing the technical documentation")


def checked_with(analysis: JDAnalysis, plan: str = "A", hints: str = PLAIN_HINTS, jd: str = POST,
                 resume: Resume | None = None, **kw) -> TailorResult:
    """A run of `plan` with this analysis, checked as a run is (tailor.run_checks, which makes posting_flags)."""
    result = TailorResult(requested_model="demo-concise", resume=resume or resume_of(**kw), analysis=analysis,
                          hints=hints, jd=jd, plan=plan, prompt_version=prompts.PROMPT_VERSION, page_target=1,
                          spelling="us")
    tailor.run_checks(result, jd)
    return result


def marked_terms(result: TailorResult) -> dict[str, list[str]]:
    """Each place's marked terms, a place's notes as one (Plan B marks a bullet in a note of its own)."""
    places: dict[str, list[str]] = {}
    for where, terms in marked(result):
        kept = places.setdefault(where, [])
        kept += [term for term in terms if term not in kept]
    return places


# ------------------------------------------------------------------ M1: the post's own words for its people and docs
@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_posts_own_words_for_its_people_and_documentation_are_marked_at_each_mention(plan):
    """Step 1 keeps the post's own words, so the must-haves may be "technical documentation" and "QA engineers", not
    the prompt's "documentation" and "QA": a bullet and the summary that both name them are both marked."""
    analysis = TEAM.model_copy(update={"must_have_skills": [*MUST, *DOCS_AND_QA], "nice_to_have_skills": [],
                                       "keywords": MUST})
    result = checked_with(analysis, plan, bullets=[QA_BULLET, API_BULLET], summary=QA_SUMMARY)
    assert marked(result) == [("experience:0", DOCS_AND_QA), ("summary", DOCS_AND_QA)]
    assert tailor.check_lists(result)["added"] == [{"where": "Northwind Labs", "terms": DOCS_AND_QA},
                                                    {"where": "Summary", "terms": DOCS_AND_QA}]


@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_posts_own_words_only_a_keyword_or_a_nice_to_have_are_marked_too(plan):
    """Only a keyword ("QA engineers") or a nice-to-have ("technical documentation"): the rewrite pass may still ask
    for them, so the bullet and the summary are marked (Plan B marks its bullets in its own notes)."""
    analysis = TEAM.model_copy(update={"must_have_skills": MUST, "nice_to_have_skills": ["technical documentation"],
                                       "keywords": [*MUST, "CI/CD", "QA engineers", "Terraform"]})
    result = checked_with(analysis, plan, bullets=[QA_BULLET, API_BULLET], summary=QA_SUMMARY)
    places = {where: set(terms) for where, terms in marked_terms(result).items()}
    assert places == {"experience:0": set(DOCS_AND_QA), "summary": set(DOCS_AND_QA)}
    if plan == "A":
        assert marked(result) == [("experience:0", ["QA engineers", "technical documentation"]),
                                  ("summary", ["QA engineers", "technical documentation"])]
    assert [entry["where"] for entry in tailor.check_lists(result)["added"]] == ["Northwind Labs", "Summary"]


def test_a_title_or_a_skill_kept_as_a_keyword_stays_unmarked():
    """A post's title kept as a keyword ("Customer Success Manager") names one person, the one the resume is for: the
    summary's role and the people the person coached stay unmarked. So does a skill ("QA automation")."""
    analysis = JDAnalysis(target_role="Customer Success Manager", general_role="Customer Success Manager",
                          seniority="Mid", domain=SPORTS,
                          must_have_skills=["customer success", "onboarding", "renewals", "Salesforce", "Gainsight"],
                          nice_to_have_skills=[], keywords=["Customer Success Manager", "customer success",
                                                            "onboarding", "renewals", "churn", "Salesforce",
                                                            "Gainsight", "QBRs"])
    resume = resume_of(
        bullets=["Ran onboarding and renewals for 48 accounts in Salesforce, cutting churn from 14% to 6%.",
                 "Coached 3 new customer success managers on Gainsight health scores for 60 accounts."],
        summary=("Customer Success Manager with 8+ years of experience running onboarding and renewals for B2B "
                 "software accounts. Coached customer success managers on Gainsight."))
    resume.headline = resume.experience[0].job_title = "Customer Success Manager"
    hints = "I run onboarding and renewals in Salesforce and Gainsight for customer success."
    assert not any("Customer Success Manager" in flag.terms for flag in
                   validate.posting_match_flags(resume, analysis, hints))
    skills = TEAM.model_copy(update={"keywords": [*TEAM.keywords, "QA automation"]})
    bullets = [QA_BULLET, "Set up QA automation for the intake app, catching 41 broken flows before each release."]
    flags = validate.posting_match_flags(resume_of(bullets=bullets), skills, PLAIN_HINTS)
    assert flags and not any("QA automation" in flag.terms for flag in flags)


@pytest.mark.parametrize(("term", "people_or_docs"), [
    *((term, True) for term in ("technical documentation", "API documentation", "documentation", "QA", "QA engineers",
                                "QA team", "quality assurance", "technical writers", "docs", "product managers",
                                "designers", "UX researchers", "stakeholders")),
    *((term, False) for term in ("product manager", "Engineering Manager", "Customer Success Manager",
                                 "QA automation", "data analysts", "data scientists", "engineers", "Docker")),
])
def test_which_terms_name_the_posts_people_or_its_documentation(term, people_or_docs):
    """The post's people in the plural and its documentation, in its own words too; never a singular title ('product
    manager', 'Engineering Manager'), a skill ('QA automation') or the people a bullet served ('data analysts')."""
    assert bool(validate._PEOPLE_OR_DOCS.search(term)) is people_or_docs


# ------------------------------------------------------------------ M3: a term and a longer one holding it
@pytest.mark.parametrize("plan", ["A", "B"])
def test_a_term_a_longer_one_holds_is_listed_as_that_one(plan):
    """'designers' inside 'UX designers' and 'product managers' inside 'technical product managers' are one mention
    each: the place lists only the longer term."""
    analysis = TEAM.model_copy(update={"keywords": [*TEAM.keywords, "UX designers", "technical product managers"]})
    bullets = [("Built the TypeScript and React intake app with UX designers and technical product managers, "
                "writing its documentation and cutting intake errors from 41 to 6 a week."), API_BULLET]
    result = checked_with(analysis, plan, bullets=bullets, summary=SUMMARY.replace("with designers",
                                                                                   "with UX designers"))
    assert tailor.check_lists(result)["added"] == [
        {"where": "Northwind Labs", "terms": ["documentation", "UX designers", "technical product managers"]},
        {"where": "Summary", "terms": ["UX designers"]}]


def test_a_singular_and_its_plural_both_stay():
    """Each of a singular and its plural holds the other: neither is dropped for the other."""
    pair = TEAM.model_copy(update={"must_have_skills": [*MUST, "product manager", "product managers"]})
    flags = validate.posting_match_flags(resume_of(), pair, PLAIN_HINTS)
    assert [(flag.section, flag.terms) for flag in flags] == [
        ("experience:0", ["product manager", "product managers"])]


def longer_marks(must: list[str], bullets: list[str], language: str | None = None) -> dict[str, list[str]]:
    """Plan A's marks by place (its text) for these must-haves alone, with hints that back none of them."""
    analysis = TEAM.model_copy(update={"must_have_skills": must, "nice_to_have_skills": [], "keywords": []})
    resume = resume_of(bullets=bullets, summary="Senior Software Engineer with 10+ years of experience.")
    return {flag.text: flag.terms for flag in validate.posting_match_flags(resume, analysis, "I build web apps.",
                                                                           language)}


@pytest.mark.parametrize(("must", "bullet", "language", "terms"), [
    # named on its own too: both are marked
    (["React", "React Native"], "Built the React web app and the React Native mobile app for 40 clinics.", None,
     ["React", "React Native"]),
    (["AWS", "AWS Lambda"], "Moved the billing jobs to AWS and rewrote 12 of them as AWS Lambda functions.", None,
     ["AWS", "AWS Lambda"]),
    (["SQL", "SQL Server"], "Wrote SQL reports in Python and moved the SQL Server tables to PostgreSQL.", None,
     ["SQL", "SQL Server"]),
    (["Go-to-market"], "Built the Go-to-market analytics service in Go for 40 clinics.", "Go", ["Go-to-market", "Go"]),
    (["designers", "UX designers"], "Built the intake app with UX designers and graphic designers for 40 clinics.",
     None, ["designers", "UX designers"]),
    # named only inside the longer term: that one alone
    (["React", "React Native"], "Built the React Native mobile app for 40 clinics, cutting crashes from 41 to 6.", None,
     ["React Native"]),
    (["CI", "CI/CD"], "Set up CI/CD for the intake app, cutting release time from 14 to 6 days.", None, ["CI/CD"]),
])
def test_a_term_a_bullet_also_names_on_its_own_keeps_its_mark(must, bullet, language, terms):
    """Only a mention inside the longer term is that term's: a bullet that also names the shorter one on its own
    ('the React web app and the React Native mobile app', the language 'in Go' beside 'Go-to-market', 'graphic
    designers' beside 'UX designers') is marked with both."""
    assert longer_marks(must, [bullet, API_BULLET], language) == {bullet: terms}


def test_a_term_named_only_inside_a_longer_one_is_marked_where_a_bullet_names_it_on_its_own():
    """React only inside 'React Native' in the first bullet and on its own in the second: the first bullet is React
    Native's, and React is marked where it is named on its own, so the box still lists it."""
    native = "Built the React Native mobile app for 40 clinics, cutting crashes from 41 to 6."
    web = "Rebuilt the React web pages for 12 leagues, cutting load time from 4 to 2 seconds."
    assert longer_marks(["React", "React Native"], [native, web]) == {native: ["React Native"], web: ["React"]}
    analysis = TEAM.model_copy(update={"must_have_skills": [*MUST, "React Native"], "nice_to_have_skills": [],
                                       "keywords": []})
    result = checked_with(analysis, hints="I build TypeScript and GraphQL apps on AWS.", bullets=[native, web],
                          summary="Senior Software Engineer with 10+ years of experience.")
    assert tailor.check_lists(result)["added"] == [{"where": "Northwind Labs", "terms": ["React", "React Native"]}]


# ------------------------------------------------------------------ M4: the role the summary opens with
EM_POST = ("Engineering Manager at Tailspin Sports. Lead two teams building our video platform. You will partner with "
           "other engineering managers and product managers, run hiring, and coach engineers. Requirements: 4+ years "
           "managing engineers, experience with AWS and TypeScript teams.")
EM_TEAM = JDAnalysis(target_role="Engineering Manager", general_role="Engineering Manager", seniority="Manager",
                     domain=SPORTS,
                     must_have_skills=["people management", "hiring", "AWS", "TypeScript", "product managers"],
                     nice_to_have_skills=[], keywords=["people management", "hiring", "coaching", "AWS",
                                                       "TypeScript", "engineering managers", "product managers"])
EM_JOBS = [("Northwind Labs", "Engineering Manager", "Mar 2022", "Present",
            ["Led the intake app team of 9 engineers on AWS and TypeScript.", "Ran hiring for 2 teams."]), *JOBS[1:]]
EM_OPENING = "Engineering Manager with 10+ years of experience building web platforms and the teams behind them."


def manager_checked(plan: str, last: str) -> TailorResult:
    """An Engineering Manager's run: the summary opens with the headline, and its last sentence is `last`."""
    resume = resume_of(profile=taylor(EM_JOBS), bullets=[
        "Led the intake app team of 9 engineers on AWS, cutting release time from 14 to 6 days.",
        "Ran hiring for 2 teams, growing the group from 5 to 9 engineers in a year."],
        summary=f"{EM_OPENING} Led the intake app team of 9 engineers on AWS and TypeScript. {last}")
    resume.headline = resume.experience[0].job_title = "Engineering Manager"
    return checked_with(EM_TEAM, plan, hints="I lead TypeScript teams on AWS and run hiring.", jd=EM_POST,
                        resume=resume)


def summary_marks(result: TailorResult) -> list[tuple[str, list[str]]]:
    return [(flag.text, flag.terms) for flag in result.flags if flag.section == "summary" and flag.terms]


@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_role_the_summary_opens_with_is_the_persons_own(plan):
    """'Engineering Manager with 10+ years ...' is the person, not the other engineering managers the post names: only
    the sentence about the post's people is marked."""
    result = manager_checked(plan, "Planned each release with product managers.")
    assert summary_marks(result) == [("Planned each release with product managers.", ["product managers"])]
    assert tailor.check_lists(result)["added"][-1] == {"where": "Summary", "terms": ["product managers"]}


def test_a_later_mention_of_the_same_people_keeps_its_mark():
    """Only the summary's opening role is the person's own: a later sentence that names the post's engineering
    managers is marked with both terms."""
    last = "Planned each release with engineering managers and product managers."
    result = manager_checked("A", last)
    assert summary_marks(result) == [(last, ["product managers", "engineering managers"])]
    assert tailor.check_lists(result)["added"][-1] == {"where": "Summary",
                                                       "terms": ["product managers", "engineering managers"]}


def test_a_sentence_that_opens_with_the_posts_people_keeps_its_mark():
    """Only the whole headline is the person's own role: a later sentence that opens with the post's people in the
    plural ('Engineering managers and ...' under the headline 'Engineering Manager') is marked with both terms, and the
    opening stays unmarked (Plan A: in Plan B the person's own job title backs 'engineering managers')."""
    last = ("Engineering managers and product managers across 3 teams used its release plans, cutting slips from 9 "
            "to 2.")
    result = manager_checked("A", last)
    assert summary_marks(result) == [(last, ["product managers", "engineering managers"])]
    assert tailor.check_lists(result)["added"][-1] == {"where": "Summary",
                                                       "terms": ["product managers", "engineering managers"]}


ANDROID_BULLETS = ["Built the Android SDK in Kotlin for 40 clinics, cutting crashes from 41 to 6 a week.",
                   "Rebuilt the Kotlin sync service for 300 stores, cutting failures from 9 to 2 a day."]
ANDROID_OPENING = "Android Engineer with 7+ years of experience building mobile apps."


def opening_checked(headline: str, must: list[str], bullets: list[str], summary: str, hints: str,
                    people: list[str] | None = None) -> TailorResult:
    """A Plan A run for a post that asks for `must` (and names `people`, kept only as keywords): the headline and the
    current job's title are `headline`, which the summary opens with."""
    analysis = JDAnalysis(target_role=headline, general_role=headline, seniority="Senior", domain=SPORTS,
                          must_have_skills=must, nice_to_have_skills=[], keywords=[*must, *(people or [])])
    resume = resume_of(profile=taylor([(JOBS[0][0], headline, *JOBS[0][2:]), *JOBS[1:]]), bullets=bullets,
                       summary=summary)
    resume.headline = resume.experience[0].job_title = headline
    return checked_with(analysis, hints=hints, jd=f"{headline} at Tailspin Sports. Requirements: {', '.join(must)}.",
                        resume=resume)


@pytest.mark.parametrize(("headline", "must", "people", "bullets", "summary", "hints", "terms"), [
    ("Android Engineer", ["Android", "Android SDK", "Kotlin"], [], ANDROID_BULLETS,
     f"{ANDROID_OPENING} Led 3 releases a quarter.", "I build mobile apps in Kotlin.", ["Android SDK"]),
    ("Machine Learning Engineer", ["machine learning", "machine learning models", "Python", "PyTorch"], [],
     ["Trained machine learning models in PyTorch for 2M users, cutting churn from 9% to 6%.",
      "Wrote the Python feature jobs for 300 stores, cutting run time from 40 to 9 minutes."],
     "Machine Learning Engineer with 8+ years of experience building recommendation systems. Led 3 releases a quarter.",
     "I build recommendation models in PyTorch and Python.", ["machine learning models"]),
    ("Senior Software Engineer", [*MUST, "engineers"], ["QA engineers"], [QA_BULLET, API_BULLET],
     "Senior Software Engineer with 10+ years of experience building web apps. Led 3 releases a quarter.",
     PLAIN_HINTS, ["QA engineers"]),
], ids=["Android", "machine learning", "engineers"])
def test_a_term_a_bullet_names_only_inside_a_longer_one_is_not_the_summarys_opening_role(
        headline, must, people, bullets, summary, hints, terms):
    """'Android' only inside a bullet's 'Android SDK', 'machine learning' only inside 'machine learning models',
    'engineers' only inside 'QA engineers': the role the summary opens with (the whole headline: 'Android Engineer
    with 7+ years ...') is the person's own, so only the bullet is marked, with the longer term, and the box has no
    Summary entry."""
    result = opening_checked(headline, must, bullets, summary, hints, people)
    flags = validate.posting_match_flags(result.resume, result.analysis, hints)
    assert [(flag.section, flag.terms) for flag in flags] == [("experience:0", terms)]
    assert marked(result) == [("experience:0", terms)]
    assert tailor.check_lists(result)["added"] == [{"where": "Northwind Labs", "terms": terms}]


def test_a_term_no_bullet_names_is_still_marked_in_the_summarys_opening():
    """No bullet names 'Android' at all, not even inside a longer term: the headline the summary opens with is the
    only place that names it, so that sentence is marked, as before (Plan A writes the headline to match the post)."""
    bullets = ["Built the mobile app in Kotlin for 40 clinics, cutting crashes from 41 to 6 a week.",
               ANDROID_BULLETS[1]]
    result = opening_checked("Android Engineer", ["Android", "Android SDK", "Kotlin"], bullets,
                             f"{ANDROID_OPENING} Led 3 releases a quarter.", "I build mobile apps in Kotlin.")
    flags = validate.posting_match_flags(result.resume, result.analysis, "I build mobile apps in Kotlin.")
    assert [(flag.section, flag.text, flag.terms) for flag in flags] == [("summary", ANDROID_OPENING, ["Android"])]
    assert tailor.check_lists(result)["added"] == [{"where": "Summary", "terms": ["Android"]}]


# ------------------------------------------------------------------ M2: a promotion in the Check before you send box
PROMOTED = [JOBS[0], ("Northwind Labs", "Software Engineer", "Jun 2019", "Feb 2022",
                      ["Wrote the order services in Python and PostgreSQL for 300 stores."]), JOBS[2]]


def promoted() -> TailorResult:
    """A Plan B run for a career with two jobs at Northwind Labs (a promotion), its notes set by each test."""
    return TailorResult(requested_model="demo-concise", resume=resume_of(profile=taylor(PROMOTED)), analysis=TEAM,
                        hints="", jd=POST, plan="B", prompt_version=prompts.PROMPT_VERSION, page_target=1,
                        spelling="us")


@pytest.mark.parametrize(("sections", "names"), [
    (["experience:1"], ["Northwind Labs (Software Engineer)"]),
    (["experience:0"], ["Northwind Labs (Senior Software Engineer)"]),
    (["experience:1", "experience:2"], ["Northwind Labs (Software Engineer)", "Contoso"]),
    (["experience:0", "experience:1"], ["Northwind Labs (Senior Software Engineer)",
                                        "Northwind Labs (Software Engineer)"]),
    (["experience:2"], ["Contoso"]),
])
def test_a_promotion_names_the_marked_job_by_its_title(sections, names):
    """Two jobs at Northwind Labs: the box says which one it means, also when only one of them is marked. An employer
    the resume names once never gets a title."""
    result = promoted()
    result.flags = [Flag(section=section, text="t", reason="r", level="verify", terms=["Kafka"])
                    for section in sections]
    assert [entry["where"] for entry in tailor.check_lists(result)["added"]] == names


def test_a_job_the_resume_leaves_out_does_not_count():
    """Only the jobs the resume prints count: with the older Northwind Labs job left out, the employer is named once."""
    result = promoted()
    result.resume.experience = [exp for exp in result.resume.experience if exp.company_index != 1]
    result.flags = [Flag(section="experience:0", text="t", reason="r", level="verify", terms=["Kafka"])]
    assert tailor.check_lists(result)["added"] == [{"where": "Northwind Labs", "terms": ["Kafka"]}]


# ------------------------------------------------------------------ P2: the demo's required and plus parts
KEYWORDS = ["Kubernetes", "Terraform", "MongoDB", "Go", "Kafka", "Python", "SQL", "dbt", "Airflow", "AWS", "GCP",
            "Azure", "Docker", "TypeScript", "React", "Redis", "Spark", "Flink", "Django", "Flask", "FastAPI", "Helm",
            "requirements gathering", "Jira", "Confluence", "Tableau", "Looker", "Power BI"]


@pytest.mark.parametrize(("jd", "optional"), [
    ("Kubernetes and Terraform are required, and MongoDB is a plus.", ["MongoDB"]),
    ("Kubernetes and Terraform are required; MongoDB is a plus.", ["MongoDB"]),
    ("You must know Go and Kubernetes, and Kafka experience is a bonus.", ["Kafka"]),
    ("Required skills include Python and SQL, with dbt or Airflow a plus.", ["dbt", "Airflow"]),
    ("Python and SQL are required, while Kafka is nice to have.", ["Kafka"]),
    ("Experience with AWS is preferred, and Docker and Kubernetes are required.", ["AWS"]),
    ("Experience with AWS, GCP, and Azure is a plus.", ["AWS", "GCP", "Azure"]),
    ("Familiarity with Docker, Kubernetes, and Terraform is preferred.", ["Kubernetes", "Terraform", "Docker"]),
    # a plus heading or a bracket keeps its whole list, its last ', and' too
    ("Must have: TypeScript, React, nice to have: MongoDB, Redis, and Kafka", ["MongoDB", "Kafka", "Redis"]),
    ("Required: Python, SQL, preferred: Kafka, Spark, and Flink.", ["Kafka", "Spark", "Flink"]),
    ("Requirements: 5+ years of Python (Django, Flask, and FastAPI a plus).", ["Django", "Flask", "FastAPI"]),
    ("Requirements: AWS (Kubernetes, Helm, and Docker preferred).", ["Kubernetes", "Docker", "Helm"]),
    # the work's own requirements are not what the post requires: the plus list stays whole
    ("Experience with requirements gathering, Jira, and Confluence is a plus.",
     ["requirements gathering", "Jira", "Confluence"]),
    ("Experience turning business requirements into dashboards with Tableau, Looker, and Power BI is a plus.",
     ["Tableau", "Looker", "Power BI"]),
    ("Experience with Jira, Confluence, and writing requirements is a plus.", ["Jira", "Confluence"]),
    # the post's own requirements still are
    ("Requirements: Python and SQL, with Kafka a plus.", ["Kafka"]),
    ("Key requirements include Python and SQL, with dbt a plus.", ["dbt"]),
    ("The requirements are Python and SQL, with dbt a plus.", ["dbt"]),
    ("The main requirement is Python, with Go a plus.", ["Go"]),
    ("Python is a requirement, and Go is a plus.", ["Go"]),
    # a 'required' the sentence negates asks for nothing: the plus list stays whole
    ("Familiarity with Docker, Kubernetes, and Terraform is preferred but not required.",
     ["Kubernetes", "Terraform", "Docker"]),
    ("Experience with AWS, GCP, and Azure is a plus, but not required.", ["AWS", "GCP", "Azure"]),
    ("Bonus points for experience with Kafka, Spark, and Flink (not required).", ["Kafka", "Spark", "Flink"]),
    # a curly apostrophe too, as in a post pasted from a career site, and 'no' or 'not at all'
    ("Experience with AWS, GCP, and Azure is a plus, but isn\u2019t required.", ["AWS", "GCP", "Azure"]),
    ("Experience with Kafka, Spark, and Flink is a plus but won\u2019t be required.", ["Kafka", "Spark", "Flink"]),
    ("No degree required, but experience with AWS, GCP, and Azure is a plus.", ["AWS", "GCP", "Azure"]),
    ("Experience with Kafka, Spark, and Flink is a bonus, but by no means required.", ["Kafka", "Spark", "Flink"]),
    ("Experience with Kafka, Spark, and Flink is a plus, but not at all required.", ["Kafka", "Spark", "Flink"]),
    # one that asks for something still does, and so does 'not only required' or 'no doubt a must'
    ("Kubernetes and Terraform are required, and MongoDB is a plus but not required.", ["MongoDB"]),
    ("Python is not only required but central to the role, and Kafka is a plus.", ["Kafka"]),
    ("SQL is not simply a must, and dbt is a plus.", ["dbt"]),
    ("Python is no doubt a must, and Kafka is a plus.", ["Kafka"]),
])
def test_the_demo_reads_the_required_and_the_plus_part_of_one_sentence(jd, optional):
    """A sentence that asks for some skills and takes others as a plus: only the plus part is optional. A list in a
    plus sentence stays whole, its last ', and' too, and so does one after a plus heading or in brackets; a sentence
    about the work's requirements ('requirements gathering') asks for nothing outright, and nor does one that negates
    its 'required' ('preferred but not required', 'isn't required' with a straight or a curly apostrophe, 'No degree
    required'), though 'not only required' still asks for it (demo model)."""
    assert fake_client.preferred_only(f"Senior Software Engineer at Tailspin Sports. {jd}", KEYWORDS) == optional


DEMO_POST = ("Senior Software Engineer at Tailspin Sports. Tailspin Sports builds video tools for sports teams and "
             "leagues. You will build full-stack features in TypeScript and React on AWS and own CI/CD for the web "
             "app. ")


def demo_run(router, jd: str) -> TailorResult:
    return asyncio.run(tailor.run_tailor(router, None, profile=taylor(), profile_id=None, jd=jd,
                                         model_id="demo-concise", save=False))


def test_the_demo_writes_in_the_required_skills_of_a_mixed_sentence(router):
    """A demo run: Kubernetes and Terraform, which the sentence requires, are written in; only MongoDB, the plus, is
    left out (the person's own work never names it), and the Check before you send box lists only it."""
    result = demo_run(router, DEMO_POST + "Kubernetes and Terraform are required, and MongoDB is a plus.")
    written = str(result.resume.model_dump(exclude={"profile"}))
    assert "Kubernetes" in written and "Terraform" in written and "MongoDB" not in written
    assert result.analysis.nice_to_have_skills[0] == "MongoDB" and "Kubernetes" in result.analysis.must_have_skills
    assert main.public_run(result)["check"]["missing"] == ["MongoDB"]


@pytest.mark.parametrize("plus", [
    "Requirements: TypeScript and React (Kubernetes, Terraform, and MongoDB preferred).",
    "Must have: TypeScript, React, nice to have: Kubernetes, Terraform, and MongoDB",
    "Familiarity with Kubernetes, Terraform, and MongoDB is preferred but not required.",
    "Familiarity with Kubernetes, Terraform, and MongoDB is a plus, but isn\u2019t required.",
])
def test_the_demo_leaves_out_a_whole_plus_list(router, plus):
    """A demo run: a plus list in brackets, after a plus heading or in a sentence that says it is not required (also
    with the curly apostrophe of a post pasted from a career site: 'isn't required') is a plus to its last item, so
    none of it is written in (the person's own work never names it), and the box lists all three."""
    result = demo_run(router, DEMO_POST + plus)
    written = str(result.resume.model_dump(exclude={"profile"}))
    assert not any(term in written for term in ("Kubernetes", "Terraform", "MongoDB"))
    assert result.analysis.nice_to_have_skills == ["Kubernetes", "Terraform", "MongoDB"]
    assert main.public_run(result)["check"]["missing"] == ["Kubernetes", "Terraform", "MongoDB"]


# ------------------------------------------------------------------ the README, in plain words
def test_the_readme_says_the_posts_own_words_count_too():
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert 'The post\'s own words for them count too, such as "technical documentation" or "QA engineers".' in readme
