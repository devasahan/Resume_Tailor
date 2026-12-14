"""The skills and the line under the name for the job (prompt v54), as a review of the job match rules found them: the
AI coding tools a full row keeps together and the tool an added one follows, an area the job post itself names (never
only in its benefits), the post's people, the AI coding tools a skills item or a bullet names, and the example of a
specialist tool said as the work it did. Every person, employer and figure here is invented."""
import time
from pathlib import Path

import pytest

from app import prompts
from app.llm.fake_client import FakeClient
from app.pipeline import rules, tailor
from app.schemas import JDAnalysis, Resume, ResumeExperience, SkillGroup

from .test_job_match import (
    BULLETS,
    HEALTH_POST,
    POST,
    SPORTS,
    SUMMARY,
    TEAM,
    Revisions,
    Wrapped,
    resume_of,
    rows,
    run,
    taylor,
)

README = Path(__file__).parent.parent / "README.md"


def one_job(title: str = "Senior Software Engineer", specialties: list[str] | None = None,
            skills: list[SkillGroup] | None = None, bullets: list[str] | None = None, summary: str = "") -> Resume:
    """A resume of one current job at Contoso, its title under the name."""
    profile = taylor([("Contoso", title, "Mar 2019", "Present", ["Did the work."])])
    return Resume(profile=profile, headline=title, specialties=list(specialties or []),
                  summary=summary or f"{title} with 7+ years of experience.",
                  skills=skills or [SkillGroup(category="Tools", skills=["Excel"])],
                  experience=[ResumeExperience(company_index=0, job_title=title, bullets=list(bullets or []))])


def listed(resume: Resume) -> list[str]:
    return [item for row in rows(resume) for item in row]


# ------------------------------------------------------------------ K1. the AI coding tools a full row keeps together
CLOUD_POST = JDAnalysis(
    target_role="Senior Software Engineer", general_role="Software Engineer", seniority="Senior", domain=SPORTS,
    must_have_skills=["TypeScript", "React", "GraphQL", "AWS", "CI/CD", "Copilot", "Docker", "Kubernetes", "Terraform",
                      "product managers", "designers", "documentation"],
    nice_to_have_skills=["C#", "MongoDB", "React Native"],
    keywords=["TypeScript", "React", "GraphQL", "AWS", "CI/CD", "Copilot", "Node.js", "Jest", "Playwright", "Docker",
              "Kubernetes", "Terraform", "GitHub Actions", "PostgreSQL", "Apollo", "Next.js", "code review",
              "pair programming", "Storybook", "Webpack", "Vite"])
CLOUD_SUMMARY = ("Senior Software Engineer with 10+ years of experience building web front ends and the APIs behind "
                 "them. Built TypeScript, React and GraphQL apps on AWS with product managers and designers.")
CLOUD_BULLETS = [
    "Built the TypeScript and React video review app with a GraphQL API on AWS for 40 teams, cutting load time 30%.",
    "Shipped 23 releases a quarter through CI/CD in GitHub Actions, writing the tests with Copilot.",
    "Ran the Node.js upload service on Docker and Kubernetes with Terraform, cutting failed uploads from 41 to 6."]
UNNAMED_TOOLS = ["Cursor", "Claude Code", "Windsurf"]  # neither the summary nor a bullet names them


def full_rows() -> list[SkillGroup]:
    return [SkillGroup(category="Languages", skills=["TypeScript", "JavaScript", "SQL", "C#", "React", "Node.js",
                                                     "Next.js", "Apollo"]),
            SkillGroup(category="Cloud and Tools", skills=["GraphQL", "AWS", "Copilot", *UNNAMED_TOOLS, "Docker",
                                                           "Kubernetes", "Terraform"]),
            SkillGroup(category="Practices", skills=["CI/CD", "GitHub Actions", "Code Review", "Pair Programming",
                                                     "Jest", "Playwright", "Storybook", "MongoDB", "React Native"])]


@pytest.mark.parametrize("more", [[], ["Claude Code"]])
def test_a_full_row_cuts_the_ai_tools_nothing_names_before_a_must_have(more):
    """Only the AI coding tools the posting asks for or the summary or a bullet shows move up together: one neither
    the summary nor a bullet names stays a related tool, so a row too long for its line cuts it, never a must-have a
    bullet names (Terraform), also when the post asks for another AI tool of the row (Claude Code)."""
    analysis = CLOUD_POST.model_copy(update={"must_have_skills": [*CLOUD_POST.must_have_skills, *more]})
    resume = one_job(skills=full_rows(), bullets=CLOUD_BULLETS, summary=CLOUD_SUMMARY)
    notes = rules.add_ai_coding_tools(resume) + rules.shape_skills(resume, analysis)
    assert "Terraform" in listed(resume), (rows(resume), notes)
    assert all(term in listed(resume) for term in analysis.must_have_skills if term[0].isupper()), notes
    assert not any("Terraform" in note for note in notes)
    tools = next(row for row in rows(resume) if "Copilot" in row)
    assert all(tools.index(tool) > tools.index("Terraform") for tool in UNNAMED_TOOLS
               if tool in tools and tool not in more), tools
    if more:  # the post's own AI tools stay next to each other
        assert tools[tools.index("Copilot") + 1] == "Claude Code", tools


def test_only_the_tools_the_post_asks_for_or_the_resume_shows_move_together():
    shown, related = rules.SHOWN, rules.RELATED
    pairs = [(shown, "GraphQL"), (0, "Copilot"), (related, "Cursor"), (shown, "Claude Code"), (related, "Windsurf"),
             (0, "Terraform"), (None, "Teamwork")]
    assert rules._ai_tools_together(pairs) == [
        (shown, "GraphQL"), (0, "Copilot"), (related, "Cursor"), (0, "Claude Code"), (related, "Windsurf"),
        (0, "Terraform"), (None, "Teamwork")]
    alone = [(0, "Copilot"), (related, "Cursor"), (related, "Windsurf")]  # one such tool: nothing moves
    assert rules._ai_tools_together(alone) == alone
    named = [(shown, "GraphQL"), (related, "GitHub Copilot"), (related, "Cursor")]  # a bullet names 'Copilot'
    assert rules._ai_tools_together(named, {"copilot"}) == named  # alone, it keeps its place: SHOWN only together


# ------------------------------------------------------------------ K1. the tool an added AI coding tool follows
CLAUDE_BULLETS = [BULLETS[0], "Wrote the GraphQL API tests with Claude Code, shipping 23 releases a quarter."]
ADDED_NOTE = "Skills: added Claude Code, as the bullets or the summary name it."  # what was added, never where


def added_and_shaped(tools: list[str], bullets: list[str]) -> tuple[list[str], list[str]]:
    """(the notes of add_ai_coding_tools and then shape_skills, the Tools row they leave) for a resume whose Tools row
    lists `tools`."""
    resume = resume_of(skills=[SkillGroup(category="Languages", skills=["TypeScript", "SQL"]),
                               SkillGroup(category="Tools", skills=list(tools))], bullets=bullets)
    notes = rules.add_ai_coding_tools(resume) + rules.shape_skills(resume, TEAM)
    return notes, next(group.skills for group in resume.skills if group.category == "Tools")


@pytest.mark.parametrize(("tools", "anchor"), [
    (["GraphQL", "AWS", "Copilot", "Cursor", "Docker", "Jest"], "Copilot"),
    (["GraphQL", "AWS", "Cursor", "Copilot", "Docker", "Jest"], "Copilot"),
    (["GraphQL", "AWS", "GitHub Copilot", "Cursor", "Docker", "Jest"], "GitHub Copilot")])
def test_an_added_tool_goes_right_after_a_listed_tool_the_text_names(tools, anchor):
    """The bullets name Copilot and Claude Code, and nothing names the row's Cursor, a related tool the layout may
    move or cut: Claude Code goes right after Copilot, also when the row writes it 'GitHub Copilot'. The note names
    what was added, never where: the rows are shaped again after the page fit and the rewrite pass, which may remove
    or rewrite the bullet that names Copilot."""
    notes, row = added_and_shaped(tools, BULLETS)
    assert notes[0] == ADDED_NOTE, row
    assert row[row.index(anchor) + 1] == "Claude Code", row


@pytest.mark.parametrize("tools", [["GraphQL", "AWS", "Cursor", "Docker", "Jest"],
                                   ["GraphQL", "AWS", "Docker", "Jest", "Cursor"]])
def test_an_added_tool_names_no_place_when_the_text_names_no_listed_tool(tools):
    """Nothing names the row's Cursor: the layout puts the Claude Code a bullet names before it, with what the bullets
    show. The note names no tool it went after, as it never does."""
    notes, row = added_and_shaped(tools, CLAUDE_BULLETS)
    assert notes[0] == ADDED_NOTE, row
    assert row.index("Claude Code") < row.index("Cursor"), row


COPILOT_BULLET = "Wrote the Airflow DAGs in Python with Copilot, letting 23 teams ship weekly without rollbacks."
CLAUDE_BULLET = "Moved the Spark jobs to Docker with Claude Code, cutting nightly run time from 40 to 9 minutes."


def tool_notes(result) -> list[str]:
    """The run's notes of the AI coding tools added to the skills."""
    return [note for note in result.notes if note.startswith(rules.AI_TOOLS_NOTE)]


def test_the_note_of_an_added_tool_stays_true_when_the_page_fit_removes_the_other_tools_bullet(router, registry):
    """demo-detailed's draft is too long: the page fit removes the bullet that names Copilot, and the skills are shaped
    again, so the Claude Code a kept bullet names may now come before the Copilot nothing names. The note named no
    place, so it is still true, and Claude Code is still in the skills."""
    def draft(data):
        job = data["sections"]["experience"][0]
        job["bullets"][1], job["bullets"][-1] = CLAUDE_BULLET, COPILOT_BULLET
        data["sections"]["skills"][-1]["skills"].insert(0, "Copilot")

    router.overrides["demo-detailed"] = Wrapped(FakeClient(registry.get("demo-detailed")), draft, fix={})
    result = run(router, registry, "demo-detailed")
    assert result.status == "ok"
    assert not any("with Copilot" in bullet for exp in result.resume.experience for bullet in exp.bullets)
    assert "Claude Code" in listed(result.resume), rows(result.resume)
    assert tool_notes(result) == [ADDED_NOTE], rows(result.resume)


def test_the_note_of_an_added_tool_stays_true_when_the_rewrite_takes_the_other_tool_out(router, registry):
    """The rewrite pass takes 'with Copilot' out of its bullet and changes no skill: the first draft's note stays
    (first_draft_notes), and it names no place the rewritten bullets could make untrue."""
    def draft(data):
        job = data["sections"]["experience"][0]
        job["bullets"][0] = ("Built the ETL pipelines in Python and SQL with Airflow and Spark on AWS, so analysts "
                             "read fresh data.")  # no figure: the run asks for the rewrite pass
        job["bullets"][1], job["bullets"][-1] = COPILOT_BULLET, CLAUDE_BULLET
        data["sections"]["skills"][-1]["skills"].insert(0, "Copilot")

    fix = {"bullets": [{"company_index": 0, "bullet_index": 1, "text": COPILOT_BULLET.replace(" with Copilot", "")}]}
    client = Revisions(FakeClient(registry.get("demo-concise")), draft, fix)
    router.overrides["demo-concise"] = client
    result = run(router, registry)
    assert result.status == "ok" and client.asked
    assert "Copilot" not in " ".join(result.resume.experience[0].bullets)
    assert "Claude Code" in listed(result.resume), rows(result.resume)
    assert tool_notes(result) == [ADDED_NOTE], rows(result.resume)


def test_the_readme_says_where_an_added_ai_tool_goes():
    """The row, never a place in it: the layout may move the tool."""
    readme = README.read_text(encoding="utf-8")
    assert ("is in the skills too: when one is missing, the app adds it to the row that lists another AI tool, with a "
            "note (with no such row, it adds nothing). It never takes another word") in readme
    assert "the new one goes right after it" not in readme
    assert "right after the other AI tool in its row" not in readme


# ------------------------------------------------------------------ K2. an area the job post itself names stays
BILLING_POST = ("Medical Billing Specialist at Fabrikam, a 400-bed hospital. You will submit insurance claims, run "
                "insurance verification and prior authorization, and code visits with ICD-10 and CPT in Epic. 3+ years "
                "of medical billing experience required.")
# (title, the job's domain, the job post, its areas that hold a word of an industry, a bullet that shows them)
OWN_AREAS = [
    ("Medical Billing Specialist", "Healthcare", BILLING_POST, ["Insurance Verification", "Insurance Claims"],
     "Ran insurance verification in Epic for 90 patients a day, cutting denied insurance claims from 14% to 6%."),
    ("Medical Laboratory Scientist", "Healthcare",
     "Medical Laboratory Scientist at Fabrikam. Run blood banking and crossmatching for our 400-bed hospital.",
     ["Blood Banking"], "Ran blood banking for a 400-bed hospital, cutting release time from 50 to 35 minutes."),
    ("Medical Science Liaison", "Pharmaceuticals",
     "Medical Science Liaison at Contoso. Join our Medical Affairs team in oncology.", ["Medical Affairs"],
     "Led medical affairs plans for 2 oncology launches, meeting 60 oncologists a year."),
    ("Medical Writer", "Biotechnology", "Medical Writer at Contoso. Lead medical writing for our oncology trials.",
     ["Medical Writing"], "Led medical writing for 14 oncology trial reports, all accepted the first time."),
    ("Workplace Manager", "Technology",
     "Workplace Manager at Northwind Labs. Own corporate real estate for our 12 offices.", ["Corporate Real Estate"],
     "Ran corporate real estate for 12 offices, cutting rent 18% with new floor plans."),
    ("E-commerce Manager", "Consumer packaged goods",
     "E-commerce Manager at Tailspin Toys. Own e-commerce marketing for our toy brands on Shopify.",
     ["E-commerce Marketing"], "Grew e-commerce marketing revenue 40% on Shopify for 3 toy brands."),
    ("Compliance Manager", "Pharmaceuticals",
     "Compliance Manager at Contoso. Lead healthcare compliance for our drug launches.", ["Healthcare Compliance"],
     "Ran healthcare compliance reviews for 2,000 payments a year to doctors."),
]


@pytest.mark.parametrize(("title", "domain", "post", "areas", "bullet"), OWN_AREAS,
                         ids=[title for title, *_case in OWN_AREAS])
def test_an_area_the_post_itself_names_stays(title, domain, post, areas, bullet):
    """A word that names an industry ('insurance', 'medical', 'real estate') is also a skill area of the job's own: one
    the post names is the job's own, so it stays. Without the post it still reads as an industry."""
    resume = one_job(title, areas, bullets=[bullet])
    assert rules.clean_specialties(resume, (), "", None, domain=domain, post=post) == []
    assert resume.specialties == areas
    without = one_job(title, areas, bullets=[bullet])
    assert rules.clean_specialties(without, (), "", None, domain=domain) == [
        "Specialties: left out " + ", ".join(f"'{area}' (an industry this job is not in)" for area in areas) + "."]


def test_an_area_of_another_industry_still_leaves_when_the_post_does_not_name_it():
    summary = SUMMARY + " Also built healthcare AI and insurance claims work."
    resume = resume_of(["React", "Healthcare AI", "Insurance Claims"], summary=summary)
    assert rules.clean_specialties(resume, (), "", None, domain=SPORTS, post=POST) == [
        ("Specialties: left out 'Healthcare AI' (an industry this job is not in), 'Insurance Claims' (an industry this "
         "job is not in).")]
    assert resume.specialties == ["React"]


def test_a_whole_industry_leaves_even_when_the_post_names_it():
    """Only an area holding an industry's word is read against the post: the industry itself, or a joined part that is
    one, is the job's own only when its domain names it."""
    post = POST.replace("for sports teams and leagues", "for sports teams, leagues and healthcare clinics")
    summary = SUMMARY + " Also built AI agents."
    resume = resume_of(["React", "Healthcare", "AI Agents & Healthcare"], summary=summary)
    assert rules.clean_specialties(resume, (), "", None, domain=SPORTS, post=post) == [
        ("Specialties: left out 'Healthcare' (an industry this job is not in), 'AI Agents & Healthcare' (an industry "
         "this job is not in).")]


def test_a_hospital_billing_run_keeps_the_posts_own_areas(router, registry):
    def billing(data):
        data["jd_analysis"]["domain"] = "Healthcare"
        data["sections"]["specialties"] = ["Insurance Verification", "Insurance Claims", "Epic"]
        job = data["sections"]["experience"][0]
        job["bullets"][0] = ("Ran insurance verification and prior authorization in Epic for 90 patients a day, "
                             "cutting denied insurance claims from 14% to 6%.")
        job["bullets"][1] = "Coded 1,100 visits a month with ICD-10 and CPT, passing 3 payer audits without findings."

    router.overrides["demo-concise"] = Wrapped(FakeClient(registry.get("demo-concise")), billing, fix={})
    jobs = [("Contoso", "Medical Billing Specialist", "Mar 2019", "Present",
             ["Filed insurance claims in Epic.", "Coded visits with ICD-10."])]
    result = run(router, registry, jd=BILLING_POST, profile=taylor(jobs))
    assert result.status == "ok" and result.analysis.domain == "Healthcare"
    assert result.resume.specialties == ["Insurance Verification", "Insurance Claims", "Epic"], result.notes
    assert not any("an industry this job is not in" in note for note in result.notes)


@pytest.mark.parametrize("model", ["demo-concise", "demo-detailed"])
def test_both_readings_of_the_specialties_get_the_job_post(router, registry, monkeypatch, model):
    """After the draft, and again after bullets were removed for the page (demo-detailed's draft is too long)."""
    seen: list[str | None] = []
    original = rules.clean_specialties

    def recorded(*args, **kw):
        seen.append(kw.get("post"))
        return original(*args, **kw)

    monkeypatch.setattr(tailor.rules, "clean_specialties", recorded)
    assert run(router, registry, model, jd=HEALTH_POST).status == "ok"
    assert seen and set(seen) == {HEALTH_POST}
    if model == "demo-detailed":
        assert len(seen) >= 2


# the sports-video post with its benefits, which name insurance: what the job gives, never its work
SPORTS_BENEFITS = [
    POST + " Benefits: health insurance, dental and vision insurance, life insurance and a 401(k) match.",
    POST + "\n\nBenefits\n- Health insurance for you and your family\n- Life insurance\n- Paid time off",
    POST + "\n\n**Perks & Benefits**\n- Health insurance from your first day\n- Life insurance",
    POST + "\n\nWhat we offer:\n- Health insurance from your first day\n- Life insurance",
    POST + " We offer health insurance and life insurance from your first day.",
    # a heading's words alone on their line, or ending in ':', in a post pasted with a typographic apostrophe too
    *(POST + f"\n\n{heading}\n- Health insurance from your first day\n- Life insurance" for heading in (
        "Salary & Benefits", "Pay and benefits:", "We offer:", "What you'll get:", "What you\u2019ll get:",
        "Our benefits include:")),
    # ... joined with 'Compensation' or a '/', with one more word ('Benefits Overview', 'What We Offer You'), or 'at'
    # and the company's name
    *(POST + f"\n\n{heading}\n- Health insurance from your first day\n- Life insurance" for heading in (
        "Benefits & Compensation", "Benefits and Compensation", "Benefits Overview", "Benefits Package",
        "Benefits Summary", "Benefits Offered", "Benefits/Perks", "Total Rewards Package", "What We Offer You",
        "Benefits at Tailspin", "Perks at Tailspin Sports", "Benefits at a Glance",
        "Perks at Fabrikam\u2019s Sports Lab")),
    # "What you'll get" alone on its line, then a line that starts with 'To': the heading ends with its line
    POST + "\n\nWhat you'll get\nTo support your health:\n- Health insurance from your first day\n- Life insurance",
]


@pytest.mark.parametrize("post", SPORTS_BENEFITS)
def test_an_area_only_the_posts_benefits_name_still_leaves(post):
    """Health insurance in the post's benefits is what the job gives, not its work: an area only they name still reads
    as an industry the job is not in, in a sentence that names a benefit or after a benefits heading."""
    summary = SUMMARY + " Built React apps for health insurance and life insurance carriers."
    resume = resume_of(["React", "Health Insurance", "Life Insurance"], summary=summary)
    assert rules.clean_specialties(resume, (), "", None, domain=SPORTS, post=post) == [
        ("Specialties: left out 'Health Insurance' (an industry this job is not in), 'Life Insurance' (an industry "
         "this job is not in).")]
    assert resume.specialties == ["React"]


def test_the_jobs_own_area_stays_beside_the_benefits():
    """The billing post's work names insurance verification, and its benefits health insurance: only the work keeps
    its area."""
    post = BILLING_POST + "\n\nBenefits: health insurance, dental and vision insurance, and a 401(k) match."
    bullet = ("Ran insurance verification in Epic for 90 patients a day, and moved 300 staff to a new health insurance "
              "plan.")
    resume = one_job("Medical Billing Specialist", ["Insurance Verification", "Health Insurance"], bullets=[bullet])
    assert rules.clean_specialties(resume, (), "", None, domain="Healthcare", post=post) == [
        "Specialties: left out 'Health Insurance' (an industry this job is not in)."]
    assert resume.specialties == ["Insurance Verification"]


# (a post whose title or a line of its work starts with 'Benefits', the work _job_part reads in it)
CLINIC_WORK = "Fabrikam Health. You will run insurance verification and submit insurance claims in Epic."
CLINIC_BULLET = ("Ran insurance verification in Epic for 90 patients a day, cutting denied insurance claims from 14% "
                 "to 6%.")
BENEFITS_WORDS_IN_THE_WORK = [
    ("Benefits Verification Specialist\n" + CLINIC_WORK, CLINIC_WORK.replace(". ", ".\n")),
    ("Benefits Coordinator\n" + CLINIC_WORK, CLINIC_WORK.replace(". ", ".\n")),
    (("Patient Access Representative at Fabrikam Health.\nResponsibilities:\n- Benefits verification for 90 patients "
      "a day\n- Run insurance verification in Epic\n- Submit insurance claims"),
     ("Patient Access Representative at Fabrikam Health.\nResponsibilities:\n- Run insurance verification in Epic\n"
      "- Submit insurance claims")),
    # a title that starts with a heading's words and one more heading word ('Benefits Package')
    ("Benefits Package Coordinator\n" + CLINIC_WORK, CLINIC_WORK.replace(". ", ".\n")),
    ("Benefits Overview Specialist\n" + CLINIC_WORK, CLINIC_WORK.replace(". ", ".\n")),
]


@pytest.mark.parametrize(("post", "work"), BENEFITS_WORDS_IN_THE_WORK,
                         ids=["title", "another title", "work line", "package title", "overview title"])
def test_a_title_or_a_line_of_work_that_starts_with_benefits_is_no_benefits_heading(post, work):
    """'Benefits Verification Specialist' (a common title in hospital billing), 'Benefits Coordinator', 'Benefits
    Package Coordinator' or a work line '- Benefits verification ...' is no heading of the post's benefits: only that
    line goes (it names benefits), and the work after it still names the job's own areas."""
    assert rules._job_part(post) == work
    areas = ["Insurance Verification", "Insurance Claims"]
    resume = one_job("Medical Billing Specialist", areas, bullets=[CLINIC_BULLET])
    assert rules.clean_specialties(resume, (), "", None, domain="Healthcare", post=post) == []
    assert resume.specialties == areas


@pytest.mark.parametrize("heading", ["What you'll get to do:", "What you will get to work on:",
                                     "What you\u2019ll get done in 90 days:", "What you'll get up to:",
                                     "What you\u2019ll get stuck into:", "What you'll get involved in:"],
                         ids=["get to do", "get to work on", "get done", "get up to", "get stuck into",
                              "get involved in"])
def test_a_heading_of_the_work_is_no_benefits_heading(heading):
    """A heading of the job's work, "What you'll get to do:" (with either apostrophe), starts as "What you'll get:"
    starts the benefits, but it names no benefits: it stays, and the work after it still names the job's own areas."""
    post = heading + "\n" + CLINIC_WORK
    assert rules._job_part(post) == heading + "\n" + CLINIC_WORK.replace(". ", ".\n")
    areas = ["Insurance Verification", "Insurance Claims"]
    resume = one_job("Medical Billing Specialist", areas, bullets=[CLINIC_BULLET])
    assert rules.clean_specialties(resume, (), "", None, domain="Healthcare", post=post) == []
    assert resume.specialties == areas


@pytest.mark.parametrize("post", ["Our" + " " * 20000 + "x", "Salary" + "\n" * 20000 + "x",
                                  "Pay and" + " " * 20000 + "x", "Benefits" + "*" * 20000 + "x",
                                  "What you" + " " * 20000 + "x", "*" * 20000 + "x", "Our \n" * 4000,
                                  "Benefits at T" + ".&'-" * 5000 + " x", "Benefits at T" + "a" * 20000 + " x"],
                         ids=["our", "salary", "pay and", "benefits", "what you", "marks", "lines", "at marks",
                              "at letters"])
def test_the_benefits_are_found_in_linear_time(post):
    """Each line start reads only that line's marks and the few words of a heading: a post of 20,000 spaces after
    'Our' takes about a millisecond (a heading read with the spaces before and after an optional '&' or 'and' as two
    runs that may share them took about 12 s), and so does 'Benefits at T' and 20,000 marks (a name after 'at' that
    gave its last marks back one at a time to what ends the line took about 5 s)."""
    started = time.perf_counter()
    rules._job_part(post)
    assert time.perf_counter() - started < 0.5


def test_a_sports_run_leaves_out_the_insurance_its_post_offers(router, registry):
    """End to end: the post the person pastes, benefits and all, is read without its benefits."""
    def draft(data):
        data["jd_analysis"]["domain"] = SPORTS
        data["sections"]["specialties"] = ["React", "GraphQL", "Health Insurance"]
        data["sections"]["experience"][0]["bullets"][0] = (
            "Built the React and GraphQL claims app on AWS for a health insurance carrier, cutting claim errors from "
            "41 to 6 a week.")

    router.overrides["demo-concise"] = Wrapped(FakeClient(registry.get("demo-concise")), draft, fix={})
    result = run(router, registry, jd=SPORTS_BENEFITS[0])
    assert result.status == "ok" and result.analysis.domain == SPORTS
    assert "Health Insurance" not in result.resume.specialties
    assert any("'Health Insurance' (an industry this job is not in)" in note for note in result.notes), result.notes


def test_the_readme_says_an_area_the_post_names_stays():
    readme = README.read_text(encoding="utf-8")
    sentence = 'An area the job post itself names stays, such as "Insurance Verification" for a hospital billing job.'
    assert sentence in readme
    assert readme.index("An industry is shown there only when it is the job's own industry") < readme.index(sentence)
    benefits = 'The benefits the post offers ("health insurance") do not count.'
    assert readme.index(sentence) < readme.index(benefits)


# ------------------------------------------------------------------ K3. a tool's kind that ends in a role noun stays
@pytest.mark.parametrize("item", ["Password Managers", "Package Managers", "Code Owners", "Secrets Managers",
                                  "Window Managers", "Tag Managers", "Key Managers", "Certificate Managers",
                                  "Node Version Managers", "Context Managers", "Password and Secrets Managers",
                                  "Secret Managers", "Display Managers", "Boot Managers", "Download Managers",
                                  "Session Managers", "Credential Managers", "File Managers", "Task Managers",
                                  "Dependency Managers", "Device Managers", "Queue Managers", "Volume Managers",
                                  "Repository Managers", "Artifact Managers", "Workload Managers"])
def test_a_tool_kind_named_like_people_stays(item):
    assert not rules._PEOPLE_ITEM.search(item)


@pytest.mark.parametrize("item", ["Managers", "Product Managers", "Technical Product Managers", "Engineering Managers",
                                  "Hiring Managers", "Product Owners", "Key Stakeholders",
                                  "Cross-functional Stakeholders", "UX Researchers", "Designers", "Brand Managers",
                                  "Sales Managers", "Release Managers", "Nurse Managers", "Process Owners",
                                  "Service Owners", "Designers and Product Managers",
                                  "Product and Engineering Managers", "Workload Owners", "Repository Owners",
                                  "Package Owners", "Task Owners", "Artifact Owners", "Device Owners"])
def test_the_posts_people_still_leave(item):
    """Any plural role noun at the end is people, whatever team or trade comes before it ('Brand Managers', 'Nurse
    Managers'): only a kind of tool before 'Managers', or 'Code' before 'Owners' (CODEOWNERS), makes it a skill. A
    cloud post's 'workload owners' are people."""
    assert rules._PEOPLE_ITEM.search(item)


def test_a_marketing_row_leaves_out_the_brand_and_sales_managers_it_works_with():
    """Step 1 adds the post's people to the must-haves, which lead their row: they still leave, with the note."""
    post = JDAnalysis(target_role="Marketing Analyst", general_role="Marketing Analyst", seniority="Mid",
                      domain="Consumer packaged goods",
                      must_have_skills=["SQL", "Google Analytics", "Tableau", "brand managers", "sales managers"],
                      nice_to_have_skills=["Python"], keywords=["SQL", "Google Analytics", "Tableau", "A/B testing"])
    skills = [SkillGroup(category="Analytics", skills=["SQL", "Google Analytics", "Tableau", "A/B Testing"]),
              SkillGroup(category="Partners", skills=["Brand Managers", "Sales Managers", "Excel"])]
    bullets = ["Built Tableau dashboards in SQL for 12 brand managers, cutting report time from 3 days to 4 hours."]
    resume = one_job("Marketing Analyst", skills=skills, bullets=bullets)
    notes = rules.shape_skills(resume, post)
    assert not {"Brand Managers", "Sales Managers"} & set(listed(resume)), rows(resume)
    assert "Skills: left out the people the post asks you to work with: Brand Managers, Sales Managers." in notes


def test_an_it_support_row_keeps_its_password_managers():
    post = JDAnalysis(target_role="IT Support Specialist", general_role="IT Support Specialist", seniority="Mid",
                      domain="Logistics",
                      must_have_skills=["Active Directory", "Microsoft 365", "Intune", "password managers",
                                        "ServiceNow"],
                      nice_to_have_skills=["Jamf"],
                      keywords=["Active Directory", "Microsoft 365", "Intune", "ServiceNow", "password managers", "MFA",
                                "VPN", "Windows 11"])
    skills = [SkillGroup(category="Systems", skills=["Active Directory", "Microsoft 365", "Intune", "Windows 11"]),
              SkillGroup(category="Security", skills=["MFA", "Password Managers", "VPN", "BitLocker"]),
              SkillGroup(category="Tools", skills=["ServiceNow", "Jamf", "Product Managers"])]
    bullets = ["Rolled out password managers and MFA to 300 staff in Microsoft 365, cutting reset tickets 60%.",
               "Enrolled 280 laptops in Intune and Active Directory, closing ServiceNow tickets in under 4 hours."]
    resume = one_job("IT Support Specialist", skills=skills, bullets=bullets)
    notes = rules.shape_skills(resume, post)
    assert "Password Managers" in listed(resume) and "Product Managers" not in listed(resume)
    assert "Skills: left out the people the post asks you to work with: Product Managers." in notes


# ------------------------------------------------------------------ K4. the note of the post's people stays
PEOPLE_NOTE = "Skills: left out the people the post asks you to work with: Product Managers, Stakeholders."


def test_the_rewrite_pass_keeps_the_note_of_the_posts_people():
    """shape_skills takes the post's people out of every draft, and the revision starts from the first draft's skills,
    where build() finds none to name again: the first draft's note stays, whatever skills the revision changed."""
    draft = resume_of()
    fixed = draft.model_copy(deep=True)
    assert tailor.first_draft_notes([PEOPLE_NOTE], draft, fixed) == [PEOPLE_NOTE]  # no skill changed
    fixed.skills[1].skills.append("Kubernetes")  # a skill the first draft did not keep
    assert tailor.first_draft_notes([PEOPLE_NOTE], draft, fixed) == [PEOPLE_NOTE]


@pytest.mark.parametrize("fix", [None, {}])
def test_a_run_with_a_rewrite_pass_notes_the_posts_people_once(router, registry, fix):
    """The demo's own rewrite, or one that changes nothing: the people are still out, and the note says so once."""
    def people(data):
        data["sections"]["skills"][-1]["skills"][1:1] = ["Product Managers", "Stakeholders"]
        data["sections"]["experience"][0]["bullets"][0] = (  # no figure: the run asks for the rewrite pass
            "Built the ETL pipelines in Python and SQL with Airflow and Spark on AWS, so analysts read fresh data.")

    client = Revisions(FakeClient(registry.get("demo-concise")), people, fix)
    router.overrides["demo-concise"] = client
    result = run(router, registry)
    assert result.status == "ok" and client.asked
    assert not {"Product Managers", "Stakeholders"} & set(listed(result.resume))
    assert [note for note in result.notes if "the people the post" in note] == [PEOPLE_NOTE]


# ------------------------------------------------------------------ K5. a skills item that is another product
@pytest.mark.parametrize("item", ["AWS Copilot", "AWS Copilot CLI", "Einstein Copilot", "Claims Copilot",
                                  "PL/SQL Cursor", "REF CURSOR"])
def test_a_skills_item_that_is_another_product_is_no_ai_coding_tool(item):
    assert rules._coding_tools(item, False) == []


@pytest.mark.parametrize(("item", "keys"), [
    ("Copilot", ["copilot"]), ("GitHub Copilot", ["copilot"]), ("Github Copilot", ["copilot"]),
    ("Copilot Chat", ["copilot"]), ("OpenAI Codex", ["codex"]), ("Cursor AI", ["cursor"]),
    ("AI Pair Programming (Copilot)", ["copilot"]), ("Cursor, Copilot", ["cursor", "copilot"]),
    ("Copilot and Cursor", ["copilot", "cursor"]), ("Claude Code & Cursor", ["claude code", "cursor"]),
    ("Claude Code / Cursor", ["claude code", "cursor"]), ("Copilot / Cursor", ["copilot", "cursor"]),
    ("Copilot | Cursor", ["copilot", "cursor"]), ("Copilot - Cursor", ["copilot", "cursor"]),
    ("Copilot and/or Cursor", ["copilot", "cursor"]), ("Pair Programming with Copilot", ["copilot"])])
def test_a_skills_item_that_names_the_tool_still_lists_it(item, keys):
    """A mark between two tools ('/', '|', '-') or a word that joins the name to another tool or to the work ('and/or',
    'with') is no product's own name."""
    assert [key for key, _name in rules._coding_tools(item, False)] == keys


def test_a_skills_item_of_two_tools_joined_by_a_mark_lists_both():
    """The row's 'Claude Code / Cursor' lists Cursor already: a bullet that names it adds nothing."""
    bullets = [BULLETS[0], "Wrote the GraphQL API tests with Cursor, shipping 23 releases a quarter without rollbacks."]
    resume = resume_of(skills=[SkillGroup(category="Tools", skills=["GraphQL", "Claude Code / Cursor", "Jest"])],
                       bullets=bullets)
    assert rules.add_ai_coding_tools(resume) == []
    assert rows(resume) == [["GraphQL", "Claude Code / Cursor", "Jest"]]


def cloud_skills() -> list[SkillGroup]:
    return [SkillGroup(category="Languages", skills=["Python", "TypeScript"]),
            SkillGroup(category="Platforms", skills=["AWS", "ECS", "Fargate", "AWS Copilot", "Terraform"]),
            SkillGroup(category="Tools", skills=["Cursor", "Jest"])]


def test_aws_copilot_never_stands_for_github_copilot():
    """The row of AWS Copilot lists no AI coding tool: the tools the bullets name join the row that lists one, GitHub
    Copilot too."""
    bullets = ["Ran ECS services on Fargate for 40 teams with AWS Copilot, cutting deploy time from 40 to 9 minutes.",
               ("Wrote the Terraform modules with GitHub Copilot and Claude Code, cutting review time 30% for 12 "
                "engineers.")]
    resume = one_job("Senior Cloud Engineer", skills=cloud_skills(), bullets=bullets)
    assert rules.add_ai_coding_tools(resume) == [
        "Skills: added GitHub Copilot and Claude Code, as the bullets or the summary name them."]
    assert rows(resume) == [["Python", "TypeScript"], ["AWS", "ECS", "Fargate", "AWS Copilot", "Terraform"],
                            ["Cursor", "GitHub Copilot", "Claude Code", "Jest"]]
    alone = one_job("Senior Cloud Engineer", skills=cloud_skills()[:2], bullets=bullets)  # no row of AI tools
    assert rules.add_ai_coding_tools(alone) == [] and rows(alone) == rows(resume)[:2]


def test_the_readme_names_aws_copilot_as_another_product():
    assert ('It never takes another word or a product\'s own name for a tool ("cursor-based pagination", a database '
            'cursor, "Claims Copilot", "AWS Copilot").') in README.read_text(encoding="utf-8")


# ------------------------------------------------------------------ K6. a noun two words back is the work's own
def tool_row(sentence: str) -> tuple[list[str], list[list[str]]]:
    """(notes, rows) of add_ai_coding_tools for a resume whose second bullet is `sentence`, its one row listing Claude
    Code."""
    bullets = [BULLETS[0], f"{sentence} for 40 clinics, cutting page loads from 912 to 684 ms."]
    resume = resume_of(skills=[SkillGroup(category="Tools", skills=["GraphQL", "Claude Code", "Jest"])],
                       bullets=bullets)
    return rules.add_ai_coding_tools(resume), rows(resume)


@pytest.mark.parametrize(("sentence", "tool"), [
    ("Wrote the GraphQL server with Cursor", "Cursor"), ("Built the mobile client with Copilot", "Copilot"),
    ("Generated tests for each service with Copilot", "Copilot"), ("Coached 4 teams on Copilot", "Copilot"),
    ("Migrated to Azure with Copilot", "Copilot")])
def test_a_word_two_back_is_the_works_own(sentence, tool):
    """'server', 'client', 'service', 'teams' or 'Azure' two words before the tool belong to the work: only an article
    or an owner reads that far ('the claims Copilot'); a maker or a database word must come right before it."""
    notes, found = tool_row(sentence)
    assert notes == [f"Skills: added {tool}, as the bullets or the summary name it."]
    assert found == [["GraphQL", "Claude Code", tool, "Jest"]]


@pytest.mark.parametrize("sentence", [
    "Built the claims Copilot", "Microsoft Copilot drafted the replies", "Rolled out Microsoft 365 Copilot",
    "Set up Dynamics 365 Sales Copilot", "Security Copilot triaged the alerts", "Moved the report to a database Cursor",
    "Replaced the SQL Cursor loop", "Replaced each SQL Server Cursor", "Built Copilot Studio agents",
    "Added Cursor pagination to the API", "Added cursor-based pagination to the API",
    "Rolled out Copilot for Microsoft 365", "Launched Claims Copilot", "Rolled out Windows 11 Copilot",
    "Deployed Windows 10 Copilot", "Replaced each SQL Server 2019 Cursor"])
def test_another_products_copilot_or_cursor_is_still_not_the_tool(sentence):
    """A maker's word right before the name, or before its version ('Windows 11 Copilot'), makes it that maker's."""
    assert tool_row(sentence) == ([], [["GraphQL", "Claude Code", "Jest"]])


# ------------------------------------------------------------------ P3. the specialist tool's example
@pytest.mark.parametrize("metrics", ["estimate", "hints_only"])
@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_specialist_tool_is_said_as_the_work_it_does(metrics, plan):
    """BM25 ranks by keywords alone: its example never claims vector search the notes do not name."""
    text = prompts.tailor_system(metrics, plan=plan)
    assert 'is said as the work it did ("keyword search ranking", not "BM25")' in text
    assert "vector search" not in text


def test_the_readme_says_bm25_as_keyword_search_ranking():
    readme = README.read_text(encoding="utf-8")
    assert ('A specialist tool the post does not ask for, which its readers may not know (BM25), is said as the work '
            'it did ("keyword search ranking")') in readme
    assert "vector search" not in readme
