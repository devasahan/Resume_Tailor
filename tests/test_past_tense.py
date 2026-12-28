"""Every bullet in the past tense, the current job's too (prompt v46): "Built", "Led", never "Build" or "Builds". A
bullet states work done and its result, as the summary does ("At Northwind Labs, built ..."), so the two agree. The
prompt asks for it, an opening the AI writes in the present is put in the past by the app at no cost
(validate.tense_bullets), and a bullet it cannot change safely is named for the rewrite pass and the admin
(validate.tense_slips). A run saved before prompt v46 wrote its current job in the present tense ("Build", "Lead"):
checked again after an edit or a certification tick, it is held to its own rule, so its text and its notes stay as
they were. Every person, employer and product here is invented."""
import asyncio
import time
from pathlib import Path

import pytest

from app.llm.base import LLMClient
from app.llm.fake_client import FakeClient
from app.pipeline import rules, tailor, tense, validate
from app.prompts import PROMPT_VERSION, RETRY_MARKER, tailor_system
from app.schemas import (
    Company,
    Contact,
    Education,
    ExperienceOut,
    JDAnalysis,
    Profile,
    Resume,
    SkillGroup,
    TailoredSections,
    TailorOutput,
)

from .test_api import save_profile
from .test_api import tailor as tailor_request
from .test_certifications import made_before

AI_POST = (
    "Senior AI Engineer\nContoso Health is hiring a Senior AI Engineer to build LLM agents and RAG systems for our "
    "healthcare products. You will design evaluation pipelines in Python, deploy models on AWS with Docker and "
    "Kubernetes, and help clinical teams trust each answer. Requirements: 6+ years of experience with Python, SQL, "
    "Machine Learning, PyTorch, AWS, Docker, Kubernetes and CI/CD. Remote."
)
TAYLOR_RESUME = """Taylor Quinn
Austin, TX | taylor@example.com | (555) 010-4477

EXPERIENCE
Northwind Labs | Remote
Mar 2022 - Present
Contoso - Dallas, TX | Onsite  Jun 2019 - Feb 2022
Fabrikam (Hybrid)  Jul 2016 - May 2019

EDUCATION
Tailspin University
B.S. in Computer Science, 2016

CERTIFICATIONS
AWS Certified Solutions Architect – Professional, Amazon Web Services, 2023
Certified ScrumMaster (CSM), Scrum Alliance, 2020
"""

# the app cannot change these openings safely: a second verb in the opening's own tense follows ('... and add ...')
LEFT_IN_THE_PRESENT = "Rebuild the order sync service in Go and add retries, cutting failed syncs from 41 to 6 a week."
LEFT_IN_THE_PAST = "Rebuilt the order sync service in Go and added retries, cutting failed syncs from 41 to 6 a week."
OLDER_LEFT = "Track cloud costs in Datadog and flag waste weekly, cutting idle compute spend for the platform team."
OLDER_PAST = "Built the ledger API in Go for 450 partner stores, cutting sync errors from 41 to 6 a week."


def taylor_quinn(jobs: int = 3) -> Profile:
    companies = [Company(name="Northwind Labs", start="Mar 2022", end="Present", mode="Remote"),
                 Company(name="Contoso", start="Jun 2019", end="Feb 2022", mode="Onsite", location="Dallas, TX"),
                 Company(name="Fabrikam", start="Jul 2016", end="May 2019", mode="Hybrid")][:jobs]
    return Profile(name="Taylor Quinn", contact=Contact(email="taylor@example.com", location="Austin, TX"),
                   companies=companies,
                   education=[Education(school="Tailspin University", degree="B.S.", field="Computer Science",
                                        end="2016")])


def two_jobs(current: list[str], older: list[str]) -> Resume:
    """Taylor Quinn's draft: the current job at Northwind Labs, then Contoso, with these bullets."""
    analysis = JDAnalysis(target_role="Senior AI Engineer", seniority="Senior", domain="Healthcare",
                          must_have_skills=["Python"], nice_to_have_skills=[], keywords=["Python", "Go"])
    out = TailorOutput(jd_analysis=analysis, sections=TailoredSections(
        headline="Senior AI Engineer", summary="Senior AI Engineer with 9+ years of experience.",
        skills=[SkillGroup(category="Languages", skills=["Python", "Go", "SQL"])],
        experience=[ExperienceOut(company_index=0, job_title="Senior AI Engineer", bullets=list(current)),
                    ExperienceOut(company_index=1, job_title="AI Engineer", bullets=list(older))]))
    return validate.build_resume(taylor_quinn(2), out)


def tense_warning(warnings: list[str]) -> str:
    return next((w for w in warnings if w.startswith(("Bullets not in the past tense",
                                                      "Bullets not in their job's tense"))), "")


# ------------------------------------------------------------------ the prompt (v46)
@pytest.mark.parametrize("mode", ["estimate", "hints_only"])
def test_the_prompt_asks_for_the_past_tense_at_every_job(mode):
    text = tailor_system(mode)
    assert PROMPT_VERSION == "v57"
    assert ('- Start with a strong, specific verb that says what the candidate did (for example Built, Designed, Led, '
            'Moved, Automated, Launched, Rebuilt, Added, Fixed, Cut, Set up, Wrote): in the past tense for every job, '
            'the current one too ("Built", "Led", "Designed", never "Build" or "Builds"): each bullet states work '
            'done and its result. Never open with a weak verb:') in text
    # the self-check before answering
    assert "ends by saying who the work was done with, is not in the past tense, opens with a weak verb" in text
    assert "PRESENT" not in text and "its job's tense" not in text and "present for the current job" not in text
    # the current job's example is in the past tense too
    assert ('Strong (the current job): "Planned and launched multi-channel product campaigns in HubSpot, testing '
            "messages by segment and channel each week and turning the winning ones into the team's shared "
            'playbook."') in text
    assert '"Plan and launch' not in text


def test_the_readme_says_every_bullet_is_in_the_past_tense():
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert 'Every bullet is in the past tense ("Built", "Led"), the current job\'s too' in readme
    assert "Bullets of the current job are in the present tense" not in readme


# ------------------------------------------------------------------ the app puts an opening in the past, at no cost
def test_the_current_jobs_present_openings_are_put_in_the_past():
    resume = two_jobs([
        "Build the claims triage agent in Python with LangGraph, cutting review time from 46 to 19 minutes.",
        "Lead a team of 4 engineers through the move to Kubernetes, cutting deploy time from 40 to 12 minutes.",
        "Design and ship the billing API in Go with idempotent retries, cutting failed charges from 41 to 6 a week.",
        "Leads the platform guild that set Terraform standards for 12 services, cutting setup from 3 days to 1.",
        # a noun opening and a past one stay as written
        "Lead time fell from 9 to 4 days after the team moved releases to trunk-based development in GitHub Actions.",
        "Added RAG over past tickets with a PostgreSQL vector index, so suggested answers cite the right help article.",
    ], [OLDER_PAST])
    notes = validate.tense_bullets(resume)
    assert resume.experience[0].bullets == [
        "Built the claims triage agent in Python with LangGraph, cutting review time from 46 to 19 minutes.",
        "Led a team of 4 engineers through the move to Kubernetes, cutting deploy time from 40 to 12 minutes.",
        ("Designed and shipped the billing API in Go with idempotent retries, cutting failed charges from 41 to 6 a "
         "week."),
        "Led the platform guild that set Terraform standards for 12 services, cutting setup from 3 days to 1.",
        "Lead time fell from 9 to 4 days after the team moved releases to trunk-based development in GitHub Actions.",
        "Added RAG over past tickets with a PostgreSQL vector index, so suggested answers cite the right help article.",
    ]
    assert resume.experience[1].bullets == [OLDER_PAST]
    assert notes == ["Northwind Labs: wrote 4 bullet(s) in the past tense, as every job is written."]


def test_every_jobs_note_says_the_past_tense():
    resume = two_jobs(["Build the claims triage agent in Python with LangGraph, cutting review time to 19 minutes."],
                      ["Lead the move of 60 services to Kubernetes with Helm, cutting deploy time to 12 minutes."])
    assert validate.tense_bullets(resume) == [
        "Northwind Labs: wrote 1 bullet(s) in the past tense, as every job is written.",
        "Contoso: wrote 1 bullet(s) in the past tense, as every job is written."]
    assert [exp.bullets[0].split()[0] for exp in resume.experience] == ["Built", "Led"]


# ------------------------------------------------------------------ a bullet left whole is named by the run's own rule
def test_a_bullet_left_in_the_present_is_named_and_a_saved_run_keeps_its_rule():
    resume = two_jobs([LEFT_IN_THE_PRESENT, LEFT_IN_THE_PAST], [OLDER_LEFT])
    assert validate.tense_bullets(resume) == []  # left whole: changing the opening alone would leave two tenses
    new = [("Northwind Labs", LEFT_IN_THE_PRESENT, True), ("Contoso", OLDER_LEFT, False)]
    assert validate.tense_slips(resume) == validate.tense_slips(resume, "v46") == new
    assert validate.tense_slips(resume, "v47") == new
    # a run saved before prompt v46 wrote its current job in the present: there the bullet left in the past is a slip
    saved = [("Northwind Labs", LEFT_IN_THE_PAST, True), ("Contoso", OLDER_LEFT, False)]
    for version in ("v45", "v38", "v36", ""):
        assert validate.tense_slips(resume, version) == saved


def test_the_admin_is_told_by_the_runs_own_rule():
    resume = two_jobs([LEFT_IN_THE_PRESENT, LEFT_IN_THE_PAST], [OLDER_LEFT])
    assert tense_warning(tailor.reviewer_warnings(resume)) == (
        f"Bullets not in the past tense: '{LEFT_IN_THE_PRESENT[:60]}...' (Northwind Labs); '{OLDER_LEFT[:60]}...' "
        "(Contoso). Write every bullet in the past tense (\"Built\", \"Led\"), the current job's too.")
    assert tense_warning(tailor.reviewer_warnings(resume, prompt_version="v45")) == (  # as a saved run was told
        f"Bullets not in their job's tense: '{LEFT_IN_THE_PAST[:60]}...' (Northwind Labs); '{OLDER_LEFT[:60]}...' "
        "(Contoso). Write the current job's bullets in the present tense (\"Build\", \"Lead\") and the others in the "
        "past (\"Built\", \"Led\").")


class SlipKept(LLMClient):
    """The demo, whose draft has `bullet` as the current job's third bullet and whose rewrite pass changes nothing."""

    def __init__(self, inner, bullet: str):
        self.inner, self.bullet, self.prompts = inner, bullet, []

    async def generate_structured(self, **kwargs):
        self.prompts.append(kwargs["user"])
        result = await self.inner.generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output" and RETRY_MARKER not in kwargs["user"]:
            result.data["sections"]["experience"][0]["bullets"][2] = self.bullet
        if kwargs["schema_name"] == "tailor_revision":
            result.data = {"headline": "", "summary": "", "titles": [], "bullets": [], "skill_changes": []}
        return result


def test_a_new_run_names_a_current_job_bullet_left_in_the_present(router, db, registry):
    client = SlipKept(FakeClient(registry.get("demo-concise")), LEFT_IN_THE_PRESENT)
    router.overrides["demo-concise"] = client
    result = asyncio.run(tailor.run_tailor(router, db, profile=taylor_quinn(), profile_id=None, jd=AI_POST,
                                           model_id="demo-concise", save=False))
    assert result.status == "ok" and result.prompt_version == "v57"
    assert result.resume.experience[0].bullets[2] == LEFT_IN_THE_PRESENT  # never half in one tense, half in another
    assert tense_warning(result.ats_warnings) == (
        f"Bullets not in the past tense: '{LEFT_IN_THE_PRESENT[:60]}...' (Northwind Labs). Write every bullet in the "
        "past tense (\"Built\", \"Led\"), the current job's too.")


# ------------------------------------------------------------------ a saved run, checked again after an edit or a tick
def edit_body(resume: Resume) -> dict:
    return {"headline": resume.headline, "summary": resume.summary,
            "skills": [group.model_dump() for group in resume.skills],
            "experience": [{"company_index": exp.company_index, "job_title": exp.job_title, "bullets": exp.bullets}
                           for exp in resume.experience]}


SAVED_CURRENT = [  # a v45 run's current job, in the present tense, with one bullet the app left in the past
    "Build the claims triage agent in Python with LangGraph, cutting review time from 46 to 19 minutes.",
    LEFT_IN_THE_PAST,
    "Design the evaluation suite for the triage agent with pytest, replaying 3,117 real claims before every release.",
]
NEW_CURRENT = [  # a v46 run's, in the past tense, with one bullet the app left in the present
    "Built the claims triage agent in Python with LangGraph, cutting review time from 46 to 19 minutes.",
    LEFT_IN_THE_PRESENT,
    "Designed the evaluation suite for the triage agent with pytest, replaying 3,117 real claims before every release.",
]


@pytest.mark.parametrize("version,current,named", [("v45", SAVED_CURRENT, LEFT_IN_THE_PAST),
                                                   ("v46", NEW_CURRENT, LEFT_IN_THE_PRESENT)])
def test_a_run_is_checked_by_its_own_rule_after_an_edit_and_a_tick(client, version, current, named, layout_three):
    """The admin's edit and a certification tick (a run made before layout 3) check the run again (run_checks): its
    text stays as it was, and so do its notes, by the rule of the prompt it was made with."""
    db = client.app.state.db
    resume_id = save_profile(client, text=TAYLOR_RESUME)["id"]
    run_id = made_before(client, tailor_request(client, jd=AI_POST, profile_id=resume_id).json()["run_id"])["run_id"]
    saved = db.get_run(run_id)
    saved.prompt_version = version
    saved.resume.experience[0].bullets = list(current)
    tailor.run_checks(saved, saved.jd)  # the notes it was saved with
    db.update_run(saved)
    before = db.get_run(run_id)
    assert f"'{named[:60]}...' (Northwind Labs)" in tense_warning(before.ats_warnings)

    edited = client.put(f"/api/runs/{run_id}/resume", json=edit_body(before.resume))
    assert edited.status_code == 200, edited.text
    assert edited.json()["resume"]["experience"][0]["bullets"] == current
    assert edited.json()["ats_warnings"] == before.ats_warnings

    rows = [row["have"] for row in edited.json()["certifications"]]
    assert rows[:2] == [True, True]  # the person's own two
    ticked = client.put(f"/api/runs/{run_id}/certifications", json={"have": [True, False, *rows[2:]]})
    assert ticked.status_code == 200, ticked.text
    after = db.get_run(run_id)
    assert [exp.bullets for exp in after.resume.experience] == [exp.bullets for exp in before.resume.experience]
    assert after.ats_warnings == before.ats_warnings and after.prompt_version == version


# ------------------------------------------------------------------ the demo writes the past tense at every job
@pytest.mark.parametrize("model", ["demo-concise", "demo-detailed"])
@pytest.mark.parametrize("spelling", ["us", "eu"])
@pytest.mark.parametrize("jobs", [3, 1])
def test_a_whole_demo_run_is_in_the_past_tense_at_every_job(router, db, model, spelling, jobs):
    result = asyncio.run(tailor.run_tailor(router, db, profile=taylor_quinn(jobs), profile_id=None, jd=AI_POST,
                                           model_id=model, spelling=spelling, save=False))
    assert result.status == "ok" and result.prompt_version == "v57"
    bullets = [b for exp in result.resume.experience for b in exp.bullets]
    assert bullets and [b for b in bullets if tense.past_opening(b) != b or tense.other_tense(b, current=False)] == []
    assert not any("bullet(s) in the" in note for note in result.notes)  # nothing for the app to put right
    assert validate.tense_slips(result.resume) == [] and tense_warning(result.ats_warnings) == ""
    # the summary and the bullets agree: the current job's result is said with its lead bullet's own verb, as the
    # summary's second sentence (prompt v52: the post's must-haves as hands-on work)
    current = result.resume.experience[0]
    lead = " ".join(current.bullets[0].split()[:3])  # 'Rebuilt the Python'
    assert f". {lead}" in result.resume.summary
    assert rules.summary_tense(result.resume.model_copy(deep=True)) == []
    if jobs == 1:  # one job: the summary's last result is its second bullet, said the same way
        second = " ".join(current.bullets[1].split()[:4])  # 'Wrote the Kubernetes services'
        assert f". {second}" in result.resume.summary
    assert validate.few_figure_bullets(result.resume) is None  # its scale and results as figures, as before


# ------------------------------------------------------------------ a noun or a name opening stays, at every job
@pytest.mark.parametrize("text", [
    "Partner integrations replaced weekly CSV uploads for 41 merchants after the order API launch.",
    "Go microservices replaced the PHP monolith for 41 partner stores, cutting failed orders from 87 to 31 a month.",
    "Market research across 3 regions shaped the 2026 pricing for 41 enterprise accounts.",
    "Market research shaped the 2026 pricing for 41 enterprise accounts.",
    "Pilot clinics adopted the triage agent within one quarter, cutting review time from 46 to 19 minutes.",
    "Pilot clinics in Texas adopted the triage agent within one quarter.",
    "Survey responses showed a 41-point rise in merchant satisfaction after the onboarding rebuild.",
    "Step Functions workflows replaced the cron jobs on AWS, cutting missed nightly runs from 23 to 4 a month.",
    "Merge queues cut wait time from 40 to 9 minutes for 38 engineers.",
    "Lead UX researcher for the merchant app, running 23 interviews that reshaped the onboarding flow.",
])
def test_a_noun_or_a_name_opening_stays_and_is_not_named(text):
    resume = two_jobs([text], [text])
    assert validate.tense_bullets(resume) == []
    assert [exp.bullets for exp in resume.experience] == [[text], [text]]
    assert validate.tense_slips(resume) == [] and validate.tense_slips(resume, "v45") == []


# ------------------------------------------------------------------ a past form in the object is no verb of its own
@pytest.mark.parametrize("text,done", [
    ("Automate retries of failed syncs in Go, cutting manual fixes from 41 to 6 a week.",
     "Automated retries of failed syncs in Go, cutting manual fixes from 41 to 6 a week."),
    ("Build Grafana dashboards tracking failed payments, cutting time to detect from 40 to 9 minutes.",
     "Built Grafana dashboards tracking failed payments, cutting time to detect from 40 to 9 minutes."),
    ("Write integration tests covering shared libraries, cutting escaped defects from 23 to 4 a quarter.",
     "Wrote integration tests covering shared libraries, cutting escaped defects from 23 to 4 a quarter."),
    ("Add monitoring of delayed orders in Datadog, cutting late shipments from 87 to 31 a month.",
     "Added monitoring of delayed orders in Datadog, cutting late shipments from 87 to 31 a month."),
    ("Standardize logging across containerized services, cutting time to debug from 40 to 12 minutes.",
     "Standardized logging across containerized services, cutting time to debug from 40 to 12 minutes."),
    ("Deploy Kubernetes based services on AWS, cutting deploy time from 40 to 12 minutes.",
     "Deployed Kubernetes based services on AWS, cutting deploy time from 40 to 12 minutes."),
    ("Optimize PostgreSQL indexed queries for 38 dashboards, cutting load time from 9 to 2 seconds.",
     "Optimized PostgreSQL indexed queries for 38 dashboards, cutting load time from 9 to 2 seconds."),
    ("Fix bugs QA reported each sprint, cutting escaped defects from 41 to 6 a month.",
     "Fixed bugs QA reported each sprint, cutting escaped defects from 41 to 6 a month."),
    ("Rebuild reports finance needed each Monday, saving analysts 6 hours a week.",
     "Rebuilt reports finance needed each Monday, saving analysts 6 hours a week."),
    ("Ship features merchants requested most, lifting weekly active stores from 410 to 560.",
     "Shipped features merchants requested most, lifting weekly active stores from 410 to 560."),
    ("Keep runbooks updated, cutting time to recover from 95 to 31 minutes.",
     "Kept runbooks updated, cutting time to recover from 95 to 31 minutes."),
    ("Lead SREs across 3 regions through the move to Kubernetes, cutting pages from 41 to 6 a week.",
     "Led SREs across 3 regions through the move to Kubernetes, cutting pages from 41 to 6 a week."),
    # a participle before a time: as before this check, the verb is put in the past
    ("Mentor junior engineers hired last year through pairing sessions, cutting review rounds from 16 to 9.",
     "Mentored junior engineers hired last year through pairing sessions, cutting review rounds from 16 to 9."),
    ("Onboard contractors hired this quarter onto the claims API in Go, cutting setup time from 5 days to 1.",
     "Onboarded contractors hired this quarter onto the claims API in Go, cutting setup time from 5 days to 1."),
    ("Fix flaky tests introduced last quarter in the Go services, cutting failed builds from 41 to 6 a week.",
     "Fixed flaky tests introduced last quarter in the Go services, cutting failed builds from 41 to 6 a week."),
    ("Retire old services deployed years ago on bare metal, saving $41,000 a year in hosting.",
     "Retired old services deployed years ago on bare metal, saving $41,000 a year in hosting."),
    ("Migrate services launched last year to Kubernetes, cutting deploy time from 40 to 12 minutes.",
     "Migrated services launched last year to Kubernetes, cutting deploy time from 40 to 12 minutes."),
])
def test_a_present_opening_with_a_past_form_in_its_object_is_put_in_the_past(text, done):
    resume = two_jobs([text], [OLDER_PAST])
    assert validate.tense_bullets(resume) == [
        "Northwind Labs: wrote 1 bullet(s) in the past tense, as every job is written."]
    assert resume.experience[0].bullets == [done] and validate.tense_slips(resume) == []
    assert tense.past_opening(done) == done


# ------------------------------------------------------------------ a bullet still in the present is named (since v46)
# the app leaves these whole, as it cannot tell the verb from a noun or reads a phrase about the object as a subject's
# verb; a new run names them for the rewrite pass and the admin, and a saved run's notes stay as they were
LEFT_WHOLE = [
    "Build data pipelines in Airflow for 38 analysts, cutting failed nightly loads from 23 to 4 a month.",
    "Lead incident response for the payments platform, cutting time to recover from 95 to 30 minutes.",
    "Design scalable REST APIs in Go for 41 merchants, cutting integration tickets from 87 to 31 a month.",
    "Track cloud costs across 40 AWS accounts in Datadog, cutting idle compute spend by $18K a month.",
    "Report to the VP of Engineering on platform reliability through a monthly SLO review.",
    "Consolidate dashboards built by 6 teams into one Looker workspace, cutting report requests by half.",
    "Build automated tooling for release checks in Python, cutting failed deploys from 23 to 4 a month.",
    "Review pull requests opened overnight by 40 engineers, cutting merge time from 2 days to 6 hours.",
    "Leads incident response for the payments platform, cutting time to recover from 95 to 30 minutes.",
    "Work with 4 product teams on the order API, cutting missed launch dates from 9 to 2 a quarter.",
]


@pytest.mark.parametrize("text", LEFT_WHOLE)
def test_a_bullet_the_app_leaves_in_the_present_is_named(text):
    resume = two_jobs([text], [text])
    assert validate.tense_bullets(resume) == []  # never half in one tense, half in another
    assert [exp.bullets for exp in resume.experience] == [[text], [text]]
    assert validate.tense_slips(resume) == [("Northwind Labs", text, True), ("Contoso", text, False)]
    assert validate.tense_slips(resume, "v45") == []  # a saved run: the current job in the present, as before


def test_a_bullet_kept_for_a_posting_term_or_typed_in_the_present_is_named():
    kept = "Design the merchant onboarding API in Go with idempotent retries, cutting setup tickets by half."
    resume = two_jobs([kept], [OLDER_PAST])
    analysis = JDAnalysis(target_role="Senior Backend Engineer", seniority="Senior", domain="Commerce",
                          must_have_skills=["Go"], nice_to_have_skills=[], keywords=["Go", "Design"])
    assert validate.tense_bullets(resume, analysis) == [] and resume.experience[0].bullets == [kept]
    assert validate.tense_slips(resume) == [("Northwind Labs", kept, True)]
    # a hand edit keeps its words: the admin is told by the run's own rule
    typed = "Build the claims triage agent in Python with LangGraph, cutting review time from 46 to 19 minutes."
    resume = two_jobs([typed], [OLDER_PAST])
    assert tense_warning(tailor.reviewer_warnings(resume)) == (
        f"Bullets not in the past tense: '{typed[:60]}...' (Northwind Labs). Write every bullet in the past tense "
        "(\"Built\", \"Led\"), the current job's too.")
    assert tense_warning(tailor.reviewer_warnings(resume, prompt_version="v45")) == ""  # its own tense then


@pytest.mark.parametrize("text", [
    "Lead time fell from 9 to 4 days after the team moved releases to trunk-based development.",
    "Lead data engineer on the order platform, owning 12 PostgreSQL pipelines for 38 analysts.",
    "Self-service analytics for 40 clinics in Looker, cutting report requests by 60%.",
    "Reports for 40 clinics in Power BI, refreshed nightly from PostgreSQL.",
    "Review time halved after the switch to trunk-based development in GitHub Actions.",
    "Cut cloud spend by 31% across 40 AWS accounts with rightsizing in Cost Explorer.",
    "Set up the CI pipeline in GitHub Actions for 23 repos, cutting build time to 12 minutes.",
    "Work orders fell from 41 to 6 a week after the new triage flow went live.",
])
def test_a_noun_opening_or_a_verb_of_both_tenses_is_not_named(text):
    resume = two_jobs([text], [OLDER_PAST])
    assert validate.tense_bullets(resume) == [] and resume.experience[0].bullets == [text]
    assert validate.tense_slips(resume) == []


@pytest.mark.parametrize("text", [  # a title, or a noun or a name with its own verb: never a present verb to name
    "Lead SRE for the payments platform on AWS, cutting time to recover from 95 to 31 minutes.",
    "Go microservices replaced the PHP monolith for 41 merchants, cutting p95 latency to 312ms.",
    "Partner integrations replaced weekly CSV uploads for 41 merchants after the API launch.",
    "Market research across 3 regions shaped the 2026 pricing for 41 enterprise accounts.",
    "Pilot programs launched in 6 clinics cut wait times by half for 3,117 patients.",
    "Models trained on 3,117 support chats cut wrong answers by half.",
])
def test_a_subject_with_its_own_verb_is_not_named(text):
    assert not tense.still_present(text)


class PresentDraft(LLMClient):
    """The demo, whose draft has `bullets` as the current job's second and third and whose rewrite pass changes
    nothing; it keeps what each request asked."""

    def __init__(self, inner, bullets: list[str]):
        self.inner, self.bullets, self.asked = inner, bullets, {}

    async def generate_structured(self, **kwargs):
        self.asked.setdefault(kwargs["schema_name"], kwargs["user"])
        result = await self.inner.generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output" and RETRY_MARKER not in kwargs["user"]:
            result.data["sections"]["experience"][0]["bullets"][1:3] = self.bullets
        if kwargs["schema_name"] == "tailor_revision":
            result.data = {"headline": "", "summary": "", "titles": [], "bullets": [], "skill_changes": []}
        return result


def test_a_new_run_asks_the_rewrite_pass_and_tells_the_admin(router, db, registry):
    client = PresentDraft(FakeClient(registry.get("demo-concise")), LEFT_WHOLE[:2])
    router.overrides["demo-concise"] = client
    result = asyncio.run(tailor.run_tailor(router, db, profile=taylor_quinn(), profile_id=None, jd=AI_POST,
                                           model_id="demo-concise", save=False, time_limit=0))
    assert result.status == "ok" and result.resume.experience[0].bullets[1:3] == LEFT_WHOLE[:2]
    assert (f"These bullets are not in the past tense: '{LEFT_WHOLE[0]}' (Northwind Labs, the current job); "
            f"'{LEFT_WHOLE[1]}' (Northwind Labs, the current job).") in client.asked["tailor_revision"]
    assert tense_warning(result.ats_warnings) == (
        f"Bullets not in the past tense: '{LEFT_WHOLE[0][:60]}...' (Northwind Labs); '{LEFT_WHOLE[1][:60]}...' "
        "(Northwind Labs). Write every bullet in the past tense (\"Built\", \"Led\"), the current job's too.")


# ------------------------------------------------------------------ a verb that fits both tenses ('Set up', 'Cut')
@pytest.mark.parametrize("text,done", [
    ("Set up and maintain the Kubernetes cluster on AWS for 38 services, cutting failed deploys from 23 to 4.",
     "Set up and maintained the Kubernetes cluster on AWS for 38 services, cutting failed deploys from 23 to 4."),
    ("Set up and run the on-call rotation in PagerDuty, cutting time to recover from 95 to 31 minutes.",
     "Set up and ran the on-call rotation in PagerDuty, cutting time to recover from 95 to 31 minutes."),
    ("Cut and rework the onboarding emails in HubSpot, lifting activation from 41% to 58%.",
     "Cut and reworked the onboarding emails in HubSpot, lifting activation from 41% to 58%."),
    ("Shut down and decommission 23 legacy EC2 servers with Terraform, saving $41,000 a year.",
     "Shut down and decommissioned 23 legacy EC2 servers with Terraform, saving $41,000 a year."),
    ("Set up, configure and monitor Kafka clusters for 41 merchants, cutting lost events to zero.",
     "Set up, configured and monitored Kafka clusters for 41 merchants, cutting lost events to zero."),
])
def test_the_verbs_joined_to_a_verb_that_fits_both_tenses_are_put_in_the_past(text, done):
    resume = two_jobs([text], [OLDER_PAST])
    assert validate.tense_bullets(resume) == [
        "Northwind Labs: wrote 1 bullet(s) in the past tense, as every job is written."]
    assert resume.experience[0].bullets == [done] and validate.tense_slips(resume) == []


@pytest.mark.parametrize("text", [
    "Set up Grafana dashboards for 12 services and add PagerDuty alerts, cutting missed incidents by half.",
    "Cut cloud spend by 23% and keep p95 latency under 312ms for the payments API.",
    "Set up Terraform modules for 12 teams and migrate 38 services to AWS, cutting setup from 3 days to 1.",
    "Set up and maintain the Airflow cluster, add 3 alerts in PagerDuty and cut failed loads by half.",
])
def test_a_present_verb_after_a_verb_that_fits_both_tenses_is_named(text):
    resume = two_jobs([text], [OLDER_PAST])
    assert validate.tense_bullets(resume) == [] and resume.experience[0].bullets == [text]
    assert validate.tense_slips(resume) == [("Northwind Labs", text, True)]
    assert validate.tense_slips(resume, "v45") == []  # a saved run keeps its own checks


def test_a_verb_joined_to_one_that_fits_both_tenses_typed_in_the_present_is_named():
    typed = "Set up and maintain the Kubernetes cluster on AWS for 38 services, cutting failed deploys from 23 to 4."
    resume = two_jobs([typed], [OLDER_PAST])  # an edit keeps its words: only the checks run
    assert validate.tense_slips(resume) == [("Northwind Labs", typed, True)]
    assert validate.tense_slips(resume, "v45") == []


@pytest.mark.parametrize("text", [
    "Set up the CI pipeline in GitHub Actions, cutting failed deploys from 23 to 4 a month.",
    "Set up Airflow sensors to detect and report late loads for 38 analysts, cutting missed reports by half.",
    "Set up a Slack bot in Python to triage and route 300 support requests a week.",
    "Set up dbt tests that catch and report schema changes before the nightly loads run.",
    "Set up Grafana alerts that page on-call and open Jira tickets, cutting time to recover from 95 to 31 minutes.",
    "Set up the build and deploy pipeline in GitHub Actions for 12 Go services, cutting release time by half.",
    "Set up Terraform modules and deploy scripts for 38 services, cutting setup from 3 days to 1.",
    "Set up the Kubernetes cluster and added Helm charts for 38 services, cutting setup from 3 days to 1.",
    "Read and write latency fell from 840 to 312ms after the move to Aurora for 41 merchants.",
    "Split and merge rules in the dedup service handle 2M customer records a day.",
])
def test_a_verb_that_fits_both_tenses_in_a_right_bullet_or_a_noun_stays_unnamed(text):
    resume = two_jobs([text], [OLDER_PAST])  # right in the past tense as written, or a noun opening
    assert validate.tense_bullets(resume) == [] and resume.experience[0].bullets == [text]
    assert validate.tense_slips(resume) == []


@pytest.mark.parametrize("given,printed,named", [
    ("Set up and run the on-call rotation in PagerDuty, cutting time to recover from 95 to 31 minutes.",
     "Set up and ran the on-call rotation in PagerDuty, cutting time to recover from 95 to 31 minutes.", False),
    ("Set up Grafana dashboards for 12 services and add PagerDuty alerts, cutting missed incidents by half.",
     "Set up Grafana dashboards for 12 services and add PagerDuty alerts, cutting missed incidents by half.", True),
    ("Set up Airflow sensors to detect and report late loads for 38 analysts, cutting missed reports by half.",
     "Set up Airflow sensors to detect and report late loads for 38 analysts, cutting missed reports by half.", False),
])
def test_a_new_run_with_a_verb_that_fits_both_tenses(router, db, registry, given, printed, named):
    client = SlipKept(FakeClient(registry.get("demo-concise")), given)
    router.overrides["demo-concise"] = client
    result = asyncio.run(tailor.run_tailor(router, db, profile=taylor_quinn(), profile_id=None, jd=AI_POST,
                                           model_id="demo-concise", save=False))
    assert result.status == "ok" and result.resume.experience[0].bullets[2] == printed
    assert (f"'{printed[:60]}...' (Northwind Labs)" in tense_warning(result.ats_warnings)) is named
    if not named:  # a right bullet is never sent to the rewrite pass as one to put in the past
        assert not any(printed in prompt for prompt in client.prompts if "not in the past tense" in prompt)


def test_long_crafted_bullets_take_linear_time():
    """A run of spaces is scanned from its start only (_PHRASE_START), and the naming step after a verb that fits
    both tenses reads one word ahead at a time (_own_clause_end): crafted bullets of 20,000 spaces or tabs, or of a
    million characters, take well under a second. With every space tried as a start, other_tense took about 2 s on
    'Build' and 20,000 spaces."""
    texts = ["Build" + " " * 20000 + "x", "Set" + " " * 20000 + "x",
             "Set up and" + "\t" * 20000 + "maintain the cluster", "Set up and maintain " + "a " * 500_000,
             "Mentor junior " + "engineers hired last year " * 20000]
    started = time.perf_counter()
    for text in texts:
        tense.past_opening(text)
        tense.other_tense(text, False)
    assert time.perf_counter() - started < 1.0
    started = time.perf_counter()
    for text in texts:
        tense.still_present(text)
        tense.present_after_same(text)
    assert time.perf_counter() - started < 1.0
