"""The usual title of a field (prompt v40): a 'Senior AI Developer' post gets 'Senior AI Engineer' under the name, at
the start of the summary and as the current job's title, because Engineer is the usual noun in AI, machine learning,
data, cloud, platform, DevOps, MLOps, site reliability and security work. Where Developer is itself the usual noun
('Software Developer', 'Full Stack Developer', 'iOS Developer', 'Business Developer') the title stays as the post writes
it, and phrases that are not titles ('AI developer tools', 'Developer Advocate') never change. The cover letter, History
and the job description file keep the post's own title. Every person, employer and product here is invented."""
import asyncio
import io

import pytest
from pypdf import PdfReader

from app.llm.base import LLMClient
from app.llm.fake_client import FakeClient
from app.pipeline import languages, tailor, validate
from app.pipeline.tailor import run_tailor
from app.prompts import PROMPT_VERSION, tailor_system
from app.schemas import (
    ExperienceOut,
    SkillGroup,
    TailoredSections,
    TailorOutput,
    TailorRevision,
)

from .test_title_and_language import BIZDEV_POST, posting
from .test_validate import make_output
from .test_writing_quality import five_jobs

AI_DEV_POST = (
    "Senior AI Developer at Contoso Learning. You will build the platform behind our AI features: LLM evaluation, "
    "retrieval-augmented generation (RAG), agent tool calling and observability. Required: Python, LLM evaluation, "
    "RAG, Kubernetes, PostgreSQL, CI/CD, AWS. Nice to have: HashiCorp Vault, pytest, Terraform."
)


@pytest.fixture
def profile(profile):
    """conftest's profile, but the job before the current one ended in February 2023 (Northwind Labs since March 2023):
    these tests are about the usual noun, the level and the three places, so the older titles they read stay as they are
    through build()'s title steps. An AI title at a job that ended before 2023 takes the title of its time
    (era_title_fixes), which tests/test_ai_career.py checks on conftest's own dates."""
    profile.companies[0].start, profile.companies[1].end = "Mar 2023", "Feb 2023"
    return profile


# ------------------------------------------------------------------ the usual title of a field
@pytest.mark.parametrize("role,usual", [
    ("Senior AI Developer", "Senior AI Engineer"),
    ("AI Developer", "AI Engineer"),
    ("AI Developer II", "AI Engineer II"),
    ("Senior AI Developer L5", "Senior AI Engineer L5"),
    ("AI Developer Level 2", "AI Engineer Level 2"),
    ("AI Developer Intern", "AI Engineer Intern"),
    ("AI Developer Apprentice", "AI Engineer Apprentice"),
    ("Lead AI/ML Developer", "Lead AI/ML Engineer"),
    ("Sr. AI Developer", "Sr. AI Engineer"),
    ("Mid-Level AI Developer", "Mid-Level AI Engineer"),
    ("Machine Learning Developer", "Machine Learning Engineer"),
    ("Machine-Learning Developer", "Machine-Learning Engineer"),
    ("Deep Learning Developer", "Deep Learning Engineer"),
    ("Computer Vision Developer", "Computer Vision Engineer"),
    ("Generative AI Developer", "Generative AI Engineer"),
    ("GenAI Developer", "GenAI Engineer"),
    ("LLM Developer", "LLM Engineer"),
    ("NLP Developer", "NLP Engineer"),
    ("AIOps Developer", "AIOps Engineer"),
    ("MLOps Developer", "MLOps Engineer"),
    ("Data Developer", "Data Engineer"),
    ("Big Data Developer", "Big Data Engineer"),
    ("AI Platform Developer", "AI Platform Engineer"),
    ("Staff Data Platform Developer", "Staff Data Platform Engineer"),
    ("Data and AI Developer", "Data and AI Engineer"),
    ("AI & Data Developer", "AI & Data Engineer"),
    ("AI-ML Developer", "AI-ML Engineer"),
    ("Cloud Developer", "Cloud Engineer"),
    ("Infrastructure Developer", "Infrastructure Engineer"),
    ("DevOps Developer", "DevOps Engineer"),
    ("Site Reliability Developer", "Site Reliability Engineer"),
    ("Cybersecurity Developer", "Cybersecurity Engineer"),
])
def test_a_developer_title_of_an_engineer_field_takes_engineer(role, usual):
    assert validate.usual_title(role) == usual


@pytest.mark.parametrize("role", [
    "Software Developer", "Web Developer", "Front End Developer", "Back-End Developer", "Full Stack Developer",
    "Mobile Developer", "iOS Developer", "Android Developer", "Game Developer", "Embedded Developer", "BI Developer",
    "ETL Developer", "SQL Developer", "Database Developer", "Salesforce Developer", "Salesforce Platform Developer",
    ".NET Developer", "Java Developer", "Python Developer", "Business Developer", "Real Estate Developer",
    "Instructional Developer", "Curriculum Developer",
    # Programmer, the usual noun at a game studio
    "AI Programmer", "Senior AI Programmer", "Platform Programmer", "Infrastructure Programmer", "Data Programmer",
    # a field Developer is usual in, or a word that is no field, before the noun
    "AI Software Developer", "Full Stack AI Developer", "Senior Voice AI Developer",
    # no field at all, more than one person, or not a title
    "Developer", "Senior Developer", "AI Developers", "AI Developer Advocate", "AI Developer-in-Residence",
    "Developer, AI Platform", "AI Developer/Engineer", "Data and Developer",
    "AI Engineer", "Senior AI Platform Engineer", "",
])
def test_a_title_where_developer_is_usual_stays(role):
    assert validate.usual_title(role) == role


def test_the_noun_keeps_the_letter_case_it_had():
    assert validate.usual_title("senior ai developer") == "senior ai engineer"
    assert validate.usual_title("SENIOR AI DEVELOPER") == "SENIOR AI ENGINEER"
    assert validate.usual_title("Senior AI developer") == "Senior AI engineer"
    assert validate.usual_title("  Senior AI Developer  ") == "Senior AI Engineer"


# ------------------------------------------------------------------ the common title of the post
@pytest.mark.parametrize("target,general,common,words", [
    # whatever the model offers, the post's own field with the usual noun
    ("Senior AI Developer", "AI Developer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer", "AI Engineer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer", "Software Engineer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer", "Software Developer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer", "", ("AI Developer", "AI Engineer"), ""),  # the post's own title when the model gave none
    # an answer too long to be a title counts as none: the post's own title
    ("Senior AI Developer", "Artificial Intelligence / Machine Learning Engineer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer", "Generative AI and LLM Engineer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer", "Machine Learning / AI Developer", ("AI Developer", "AI Engineer"), ""),
    # the post's own title counts whatever its length, also when the model's answer is none or too long
    ("Senior Machine Learning / AI Developer", "Machine Learning / AI Engineer",
     ("Machine Learning / AI Developer", "Machine Learning / AI Engineer"), ""),
    ("Senior Machine Learning / AI Developer", "",
     ("Machine Learning / AI Developer", "Machine Learning / AI Engineer"), ""),
    ("Senior AI / ML Platform Developer", "", ("AI / ML Platform Developer", "AI / ML Platform Engineer"), ""),
    ("Senior AI / ML Platform Developer", "AI / ML Platform Engineer",
     ("AI / ML Platform Developer", "AI / ML Platform Engineer"), ""),
    ("Senior Generative AI and LLM Developer", "Generative AI and LLM Engineer",
     ("Generative AI and LLM Developer", "Generative AI and LLM Engineer"), ""),
    ("Senior Developer, Machine Learning / AI Platform", "",
     ("Machine Learning / AI Platform Developer", "Machine Learning / AI Platform Engineer"), ""),
    # what the short title leaves out, or a word the post never says, sets no title apart
    ("Senior AI Developer (Python)", "AI Engineer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer | Python | SQL", "AI Developer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer - Salesforce Einstein", "AI Engineer", ("AI Developer", "AI Engineer"), ""),
    # an en or em dash as the post writes it cuts what follows, as a spaced hyphen does
    ("Senior AI Developer – Remote", "Software Developer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer — Remote", "AI Application Developer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer", "Chatbot Developer", ("AI Developer", "AI Engineer"), ""),
    ("AI Developer II", "AI Developer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI/ML Developer", "AI/ML Developer", ("AI/ML Developer", "AI/ML Engineer"), ""),
    ("Senior AI/ML Developer", "Machine Learning Engineer", ("AI/ML Developer", "AI/ML Engineer"), ""),
    ("AI Platform Developer", "AI Developer", ("AI Platform Developer", "AI Platform Engineer"), ""),
    ("Developer, AI Platform", "AI Developer", ("AI Platform Developer", "AI Platform Engineer"), ""),
    ("Data and AI Developer", "AI Developer", ("Data and AI Developer", "Data and AI Engineer"), ""),
    # 'Big' and 'Cyber' start the fields 'Big Data' and 'Cyber Security': no specialty
    ("Senior Big Data Developer", "Data Engineer", ("Big Data Developer", "Big Data Engineer"), ""),
    ("Senior Cyber Security Developer", "Security Engineer", ("Cyber Security Developer", "Cyber Security Engineer"),
     ""),
    # the model's Engineer on the post's own words, when only the noun sets them apart
    ("Senior Applied AI Developer", "Applied AI Engineer", ("Applied AI Developer", "Applied AI Engineer"), ""),
    ("Senior Applied AI Developer", "applied ai engineer", ("Applied AI Developer", "Applied AI Engineer"), ""),
    ("LLM Application Developer", "LLM Application Engineer", ("LLM Application Developer", "LLM Application Engineer"),
     ""),
    ("Senior Applied AI Platform Developer", "Applied AI Engineer",
     ("Applied AI Platform Developer", "Applied AI Platform Engineer"), ""),
    # a narrower Engineer title, or a Developer title of no product where Developer is usual, changes nothing
    ("Senior AI Developer", "LLM Engineer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer", "Generative AI Engineer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer", "LLM Developer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer", "Python Developer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer", "AI Application Developer", ("AI Developer", "AI Engineer"), ""),
    # a skill in the post's title, in brackets, after a dash or a '|', is no product where Developer is the usual noun
    ("Senior AI Developer (Python)", "Python Developer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer - Python", "Python Developer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer | Python | LLM", "Python Developer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer | Python | SQL", "Python Developer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer (Azure)", "Azure Developer", ("AI Developer", "AI Engineer"), ""),
    ("Senior AI Developer - Chatbot", "Chatbot Developer", ("AI Developer", "AI Engineer"), ""),
    ("Senior Data Developer (Python)", "Python Developer", ("Data Developer", "Data Engineer"), ""),
    ("Senior Cloud Developer (AWS)", "AWS Developer", ("Cloud Developer", "Cloud Engineer"), ""),
    # a niche specialty still goes, and the noun becomes the usual one
    ("Senior Voice AI Developer", "AI Developer", ("Voice AI Developer", "AI Engineer"), "Voice"),
    ("Senior Voice AI Developer", "AI Engineer", ("Voice AI Developer", "AI Engineer"), "Voice"),
    ("Senior Generative AI Developer", "AI Engineer", ("Generative AI Developer", "AI Engineer"), "Generative"),
])
def test_a_developer_post_of_an_engineer_field_has_the_usual_common_title(target, general, common, words):
    assert validate.common_title(posting(target, general)) == common
    assert validate.specialty(posting(target, general)) == words


@pytest.mark.parametrize("target,general", [
    ("AI Platform Engineer", "AI Developer"),  # a noun is never a specialty
    ("Senior AI Engineer", "AI Developer"),
    ("Senior Software Engineer", "Software Developer"),
    ("Senior Software Developer", "Software Developer"),
    ("Senior Software Developer", "Software Engineer"),
    ("Senior iOS Developer", "iOS Developer"),
    ("Senior iOS Developer", "iOS Engineer"),
    ("Senior Full Stack Developer", "Full Stack Developer"),
    ("Senior Full Stack Developer", "Full Stack Engineer"),
    ("Senior Full Stack Developer", "Full Stack Web and Mobile Application Developer"),  # too long: the post's own
    # a long post title where Developer or Programmer is the usual noun, or that names a specialty, stays
    ("Senior Full Stack Web and Mobile Developer", ""),
    ("Senior Full Stack Web and Mobile Developer", "Full Stack Web and Mobile Application Developer"),
    ("Senior Salesforce Data Cloud and AI Developer", ""),
    ("Senior Machine Learning / AI Programmer", "Machine Learning / AI Programmer"),
    ("Senior Voice and Conversational AI Developer", ""),
    ("Business Developer", "Business Developer"),
    ("Business Developer", ""),
    ("Senior AI Platform Engineer", "AI Platform Engineer"),
    ("Senior Big Data Engineer", "Data Engineer"),
    ("Senior Cyber Security Engineer", "Security Engineer"),
    # a game studio's title, whatever the model offers: Programmer is the usual noun there
    ("Senior AI Programmer", "Gameplay Programmer"),
    ("Senior AI Programmer", "Game AI Programmer"),
    ("Senior AI Programmer", "AI Programmer"),
    ("Senior AI Programmer", "AI Engineer"),
    ("Senior Applied AI Programmer", "Applied AI Engineer"),
    ("Senior Platform Programmer", "Platform Programmer"),
    # the product the short title leaves out, which the model's common title keeps with Developer
    ("Platform Developer (Salesforce)", "Salesforce Developer"),
    ("Platform Developer - ServiceNow", "ServiceNow Developer"),
    ("Platform Developer, Salesforce", "Salesforce Developer"),
    ("Platform Developer II (Salesforce)", "Salesforce Platform Developer"),
    ("Senior Platform Developer - Salesforce", "Salesforce Developer"),
    ("Platform Developer – Salesforce", "Salesforce Developer"),
    ("Senior Cloud Developer (Salesforce Commerce Cloud)", "Commerce Cloud Developer"),
    ("Senior Cloud Developer (Salesforce, Commerce Cloud)", "Commerce Cloud Developer"),
    ("Platform Developer - ServiceNow ITSM", "ITSM Developer"),
    ("Data Developer (Power BI)", "BI Developer"),
    # a product where Developer is the usual noun, which the model names though the post's title does not
    ("Platform Developer II", "Salesforce Platform Developer"),
    ("Senior Platform Developer", "Power Platform Developer"),
    ("Senior Data Developer", "ETL Developer"),
    # a field written apart is the same field: 'Front End' is 'Frontend', a field where Developer is usual
    ("Senior Front End Developer", "Frontend Engineer"),
    ("Senior Back End Developer", "Backend Engineer"),
    ("Senior Front End Developer", "Frontend Developer"),
    ("Senior Front End Developer", "Software Engineer"),
    ("Senior Front End Engineer", "Frontend Developer"),
    # where Developer is the usual noun, the model's Engineer changes nothing
    ("AI Software Developer", "AI Software Engineer"),
    ("Full Stack AI Developer", "Full Stack AI Engineer"),
    ("Blockchain Developer", "Blockchain Engineer"),
    ("Salesforce Data Cloud Developer", "Salesforce Data Cloud Engineer"),
    # a data title where Developer is the usual noun (the prompt's keep list): its own title, or Engineer on its words
    ("Senior ETL Developer", "ETL Developer"),
    ("Senior ETL Developer", "ETL Engineer"),
    ("Senior BI Developer", "BI Engineer"),
    ("Senior SQL Developer", "SQL Developer"),
    ("Senior Database Developer", "Database Engineer"),
    ("Senior Data Warehouse Developer", "Data Warehouse Developer"),
    ("Senior Data Warehouse Developer", "Data Warehouse Engineer"),
])
def test_a_post_whose_noun_is_already_the_usual_one_keeps_its_title(target, general):
    assert validate.common_title(posting(target, general)) == ("", "")
    assert validate.specialty(posting(target, general)) == ""


# ------------------------------------------------------------------ the draft, as build() fixes it
def drafted(profile, analysis, summary, titles, headline="AI Developer"):
    """A draft with this summary and these job titles (the current job first), after build()'s title steps, and their
    notes."""
    resume = validate.build_resume(profile, make_output(headline=headline, summary=summary))
    for exp, title in zip(resume.experience, titles):
        exp.job_title = title
    validate.short_role_headline(resume)  # build()'s order
    validate.general_role_fixes(resume, analysis)
    notes = validate.fix_title_regressions(resume)
    notes += validate.era_title_fixes(resume)
    notes += validate.fix_title_regressions(resume)
    notes += validate.role_level_fixes(resume, analysis)
    validate.same_title(resume)
    return resume, notes


def test_a_senior_ai_developer_post_reads_senior_ai_engineer_in_the_three_places(profile):
    analysis = posting("Senior AI Developer", "AI Developer")
    resume, notes = drafted(profile, analysis, (
        "Senior AI Developer with 9+ years of Python work. As a senior AI developer at Northwind Labs, built AI "
        "developer tools for 40 teams."), ["Senior AI Developer", "AI Developer", "Software Developer"],
        headline="Senior AI Developer")
    assert resume.headline == resume.experience[0].job_title == "Senior AI Engineer"
    assert resume.summary == ("Senior AI Engineer with 9+ years of Python work. As a senior AI engineer at Northwind "
                              "Labs, built AI developer tools for 40 teams.")  # 'AI developer tools' is no title
    assert [exp.job_title for exp in resume.experience] == ["Senior AI Engineer", "AI Engineer", "Software Developer"]
    assert notes == [] and validate.specialty_problems(resume, analysis) == []
    assert validate.title_path_problems(resume, analysis) == ([], False)
    validate.general_role_fixes(resume, analysis)  # build() runs again on the rewrite pass's draft: nothing moves
    validate.same_title(resume)
    assert resume.headline == "Senior AI Engineer" and resume.summary.startswith("Senior AI Engineer with 9+ years")


@pytest.mark.parametrize("target", ["Senior AI Developer (Python)", "Senior AI Developer - Python",
                                    "Senior AI Developer | Python | SQL"])
def test_a_skill_in_the_posts_title_never_keeps_developer_in_the_three_places(profile, target):
    analysis = posting(target, "Python Developer")  # the model names the post's skill as the common title
    opening = "Senior AI Engineer with 9+ years of Python work."
    resume, notes = drafted(profile, analysis, "Senior AI Developer with 9+ years of Python work.",
                            ["Senior AI Developer", "AI Developer", "Software Developer"],
                            headline="Senior AI Developer")
    assert resume.headline == resume.experience[0].job_title == "Senior AI Engineer"
    assert resume.summary == opening
    assert [exp.job_title for exp in resume.experience] == ["Senior AI Engineer", "AI Engineer", "Software Developer"]
    assert notes == []
    validate.general_role_fixes(resume, analysis)  # build() runs again on the rewrite pass's draft: nothing moves
    validate.same_title(resume)
    assert resume.headline == "Senior AI Engineer" and resume.summary == opening


# the model's answer as the prompt asks it (five words only for the spaced slash), and none (an older run's)
@pytest.mark.parametrize("general", ["Machine Learning / AI Engineer", ""])
def test_a_long_developer_post_reads_engineer_in_the_three_places(profile, general):
    analysis = posting("Senior Machine Learning / AI Developer", general)
    resume, notes = drafted(profile, analysis, (
        "Senior Machine Learning / AI Developer with 9+ years of Python work. Hired an AI developer at Contoso."),
        ["Senior Machine Learning / AI Developer", "AI Developer", "Software Developer"],
        headline="Senior Machine Learning / AI Developer")
    assert resume.headline == resume.experience[0].job_title == "Senior Machine Learning / AI Engineer"
    assert resume.summary == ("Senior Machine Learning / AI Engineer with 9+ years of Python work. Hired an AI "
                              "developer at Contoso.")  # someone else's role stays
    assert [exp.job_title for exp in resume.experience] == [
        "Senior Machine Learning / AI Engineer", "AI Engineer", "Software Developer"]
    assert notes == [] and validate.specialty_problems(resume, analysis) == []
    validate.general_role_fixes(resume, analysis)  # build() runs again on the rewrite pass's draft: nothing moves
    validate.same_title(resume)
    assert resume.headline == resume.experience[0].job_title == "Senior Machine Learning / AI Engineer"


@pytest.mark.parametrize("summary,expected", [
    ("Senior AI Developer with 9+ years of Python work.", "Senior AI Engineer with 9+ years of Python work."),
    ("A senior AI developer with 9+ years of Python work.", "Senior AI Engineer with 9+ years of Python work."),
    ("AI Developer with 9+ years of Python work.", "Senior AI Engineer with 9+ years of Python work."),
    ("Senior AI developer, 9+ years into Python work.", "Senior AI Engineer, 9+ years into Python work."),
    ("Senior AI developer who started as a data developer at Fabrikam.",  # a 'who' after the opening is the person
     "Senior AI Engineer who started as a data engineer at Fabrikam."),
    ("A senior AI developer who has been a cloud developer since 2019.",
     "Senior AI Engineer who has been a cloud engineer since 2019."),
    ("Senior AI developer and data engineer with 9+ years of Python work.",  # 'and' starts another role
     "Senior AI Engineer and data engineer with 9+ years of Python work."),
    # later in the summary, a role the person held: after 'as', 'was', 'now' or a like word and 'a' or 'an', before
    # punctuation or a small word
    ("Python work for 9+ years, the last 3 as an AI/ML developer at Northwind Labs.",
     "Python work for 9+ years, the last 3 as an AI/ML engineer at Northwind Labs."),
    ("Python work for 9+ years. Started as a data developer.", "Python work for 9+ years. Started as a data engineer."),
    ("Python work for 9+ years as a senior AI developer who ships weekly.",
     "Python work for 9+ years as a senior AI engineer who ships weekly."),
    ("Python work for 9+ years; previously a data developer at Fabrikam.",
     "Python work for 9+ years; previously a data engineer at Fabrikam."),
    ("Python work for 9+ years; has been a data developer since 2017.",
     "Python work for 9+ years; has been a data engineer since 2017."),
    ("Python work for 9+ years, now a senior AI developer at Northwind Labs.",
     "Python work for 9+ years, now a senior AI engineer at Northwind Labs."),
    ("Python work for 9+ years. Promoted to a lead AI developer in 2023.",
     "Python work for 9+ years. Promoted to a lead AI engineer in 2023."),
    # someone else's role, or a product, stays
    ("Mentored a data developer at Bluefin Commerce.", "Mentored a data developer at Bluefin Commerce."),
    ("Mentored a data developer who joined in 2024.", "Mentored a data developer who joined in 2024."),
    ("Hired an ML developer in 2024.", "Hired an ML developer in 2024."),
    ("Hired an AI developer at Contoso.", "Hired an AI developer at Contoso."),
    ("Paired with an AI developer at Contoso on the eval suite.",
     "Paired with an AI developer at Contoso on the eval suite."),
    ("Built an AI developer with LangGraph that reviews pull requests.",
     "Built an AI developer with LangGraph that reviews pull requests."),
    ("Shipped an AI developer for 40 teams.", "Shipped an AI developer for 40 teams."),
    # a cue word with a subject of its own: the role is someone else's or a product's
    ("Trained an intern who is now a data developer at Contoso.",
     "Trained an intern who is now a data developer at Contoso."),
    ("Mentored 3 interns, one of whom became a data developer at Contoso.",
     "Mentored 3 interns, one of whom became a data developer at Contoso."),
    ("Hired 4 engineers; one is now a lead AI developer at Fabrikam.",
     "Hired 4 engineers; one is now a lead AI developer at Fabrikam."),
    ("Coached Lee, who became a lead AI developer in 2024.", "Coached Lee, who became a lead AI developer in 2024."),
    ("Built an agent that works as an AI developer on small tickets.",
     "Built an agent that works as an AI developer on small tickets."),
    ("Partnered with Contoso, which is an AI developer for retailers.",
     "Partnered with Contoso, which is an AI developer for retailers."),
    # words between the subject and the cue, or 'as' with no 'works' or the like, make it the person's own work; a
    # 'who' after a sentence's first words or after 'as' is the person
    ("Python work for 9+ years, a career that began as a data developer at Fabrikam.",
     "Python work for 9+ years, a career that began as a data engineer at Fabrikam."),
    ("Python work for 9+ years, 3 of which as an AI developer at Northwind Labs.",
     "Python work for 9+ years, 3 of which as an AI engineer at Northwind Labs."),
    ("Python work for 9+ years, one of them as a data developer at Fabrikam.",
     "Python work for 9+ years, one of them as a data engineer at Fabrikam."),
    ("Known for eval work that cut regressions as a senior AI developer at Northwind Labs.",
     "Known for eval work that cut regressions as a senior AI engineer at Northwind Labs."),
    ("One of 3 engineers promoted to a lead AI developer in 2023.",
     "One of 3 engineers promoted to a lead AI engineer in 2023."),
    ("A hands-on lead who was previously a data developer at Fabrikam.",
     "A hands-on lead who was previously a data engineer at Fabrikam."),
    ("Known as a hands-on lead who was previously a data developer at Fabrikam.",
     "Known as a hands-on lead who was previously a data engineer at Fabrikam."),
    # phrases that are not a title stay
    ("AI developer tools lead with 9+ years of Python work.", "AI developer tools lead with 9+ years of Python work."),
    ("AI developer infrastructure lead for 9+ years.", "AI developer infrastructure lead for 9+ years."),
    ("AI developer enablement lead for 9+ years.", "AI developer enablement lead for 9+ years."),
    ("AI developer programme lead for 9+ years.", "AI developer programme lead for 9+ years."),  # a British draft
    ("AI Developer Advocate with 9+ years of Python work.", "AI Developer Advocate with 9+ years of Python work."),
    ("AI developer experience work for 9+ years.", "AI developer experience work for 9+ years."),
    ("Built an AI developer platform for 40 teams.", "Built an AI developer platform for 40 teams."),
    ("Leads an AI developer and data platform team.", "Leads an AI developer and data platform team."),
    ("Built AI developer tools for 40 teams.", "Built AI developer tools for 40 teams."),
    ("Mentored a software developer at Contoso.", "Mentored a software developer at Contoso."),
    ("Coached an AI developer advocate at Contoso.", "Coached an AI developer advocate at Contoso."),
    ("Hired 4 AI developers for the platform team.", "Hired 4 AI developers for the platform team."),
])
def test_the_summary_takes_the_usual_noun_only_where_it_names_a_role(profile, summary, expected):
    resume, notes = drafted(profile, posting("Senior AI Developer", "AI Developer"), summary,
                            ["Senior AI Developer", "AI Developer", "Software Developer"])
    assert resume.summary == expected and notes == []


@pytest.mark.parametrize("written,expected", [
    ("Senior AI Developer", "Senior AI Engineer"),
    ("AI Developer, Platform", "AI Engineer, Platform"),
    ("AI Developer (Remote)", "AI Engineer (Remote)"),
    ("AI Developer | LLM Apps", "AI Engineer | LLM Apps"),
    ("AI Developer - Payments", "AI Engineer - Payments"),
    ("Senior AI Developer / Tech Lead", "Senior AI Engineer / Tech Lead"),
    ("AI Developer/Team Lead", "AI Engineer/Team Lead"),
    ("AI Developer & Team Lead", "AI Engineer & Team Lead"),
    ("AI Developer and Team Lead", "AI Engineer and Team Lead"),
    ("AI Developer: LLM Apps", "AI Engineer: LLM Apps"),
    ("AI Developer [Contract]", "AI Engineer [Contract]"),
    ("AI Developer · LLM", "AI Engineer · LLM"),
    ("AI Developer Lead", "AI Engineer Lead"),
    ("AI Developer Apprentice", "AI Engineer Apprentice"),
    ("AI Developer/Engineer", "AI Developer/Engineer"),  # never 'AI Engineer/Engineer'
    ("AI Developer & Engineer", "AI Developer & Engineer"),
    ("AI Developer and Engineer", "AI Developer and Engineer"),
    ("AI Developer Leadership Program", "AI Developer Leadership Program"),
    ("AI Developer Relations Lead", "AI Developer Relations Lead"),
    ("AI Developer II", "AI Engineer II"),
    ("Data Developer", "Data Engineer"),
    ("Machine Learning Developer", "Machine Learning Engineer"),
    ("AI Developer Advocate", "AI Developer Advocate"),
    ("Developer Relations Lead", "Developer Relations Lead"),
    ("Software Developer", "Software Developer"),
    ("Front End Developer", "Front End Developer"),
    ("Developer, AI Platform", "Developer, AI Platform"),
])
def test_an_older_job_title_takes_the_usual_noun_when_it_ends_on_the_role(profile, written, expected):
    resume = validate.build_resume(profile, make_output(headline="AI Developer", summary="Built Python services."))
    resume.experience[1].job_title = written
    validate.general_role_fixes(resume, posting("Senior AI Developer", "AI Developer"))
    assert resume.experience[1].job_title == expected


def test_a_niche_developer_post_takes_the_common_title_and_the_usual_noun(profile):
    analysis = posting("Senior Voice AI Developer", "AI Developer")
    resume, notes = drafted(profile, analysis, (
        "Voice AI Developer with 9+ years of Python work. As a Voice AI Developer, built Voice AI developer tools."),
        ["Senior Voice AI Developer", "AI Developer", "Software Developer"], headline="Voice AI Developer")
    assert resume.headline == resume.experience[0].job_title == "Senior AI Engineer"
    assert resume.summary == ("Senior AI Engineer with 9+ years of Python work. As an AI Engineer, built Voice AI "
                              "developer tools.")  # a phrase that is no title stays, specialty and all
    assert [exp.job_title for exp in resume.experience] == ["Senior AI Engineer", "AI Engineer", "Software Developer"]
    assert notes == [] and validate.specialty_problems(resume, analysis) == ["summary"]


@pytest.mark.parametrize("spelled", ["program", "programme"])
def test_a_developer_programme_is_no_role_in_either_spelling(profile, spelled):
    """The title steps run before the spelling step, so a British draft's 'programme' is what they read."""
    summary = f"Senior AI Engineer with 9+ years. Ran a Voice AI developer {spelled} for 40 partners."
    resume, notes = drafted(profile, posting("Senior Voice AI Developer", "AI Engineer"), summary,
                            ["Senior AI Engineer", "AI Engineer", "Software Engineer"], headline="Senior AI Engineer")
    assert resume.summary == summary and notes == []


def test_a_niche_developer_titles_variant_takes_the_common_title_too(profile):
    analysis = posting("Senior Voice AI Developer", "AI Developer")
    resume, notes = drafted(profile, analysis, ("Senior Voice and Conversational AI Developer with 6+ years of speech "
                                                "work."),
                            ["Senior Voice and Conversational AI Developer", "AI Developer", "Software Developer"])
    assert resume.headline == resume.experience[0].job_title == "Senior AI Engineer"
    assert resume.summary == "Senior AI Engineer with 6+ years of speech work."
    assert [exp.job_title for exp in resume.experience] == ["Senior AI Engineer", "AI Engineer", "Software Developer"]
    assert notes == [] and validate.specialty_problems(resume, analysis) == []


def test_a_common_engineer_post_leaves_developer_titles_alone(profile):
    resume, notes = drafted(profile, posting("Senior AI Platform Engineer", "AI Platform Engineer"),
                            "Senior AI Platform Engineer with 9+ years of Python work.",
                            ["Senior AI Platform Engineer", "AI Developer", "Software Developer"])
    assert [exp.job_title for exp in resume.experience] == [
        "Senior AI Platform Engineer", "AI Developer", "Software Developer"]
    assert resume.headline == "Senior AI Platform Engineer" and notes == []


@pytest.mark.parametrize("general", ["AI Developer", "AI Engineer"])
@pytest.mark.parametrize("current,expected", [
    ("Senior AI Developer / Tech Lead", "Senior AI Engineer / Tech Lead"),
    ("Senior AI Developer & Team Lead", "Senior AI Engineer & Team Lead"),
    ("Senior AI Developer and Team Lead", "Senior AI Engineer and Team Lead"),
])
def test_a_current_title_with_a_second_part_takes_the_usual_noun_under_the_name(profile, general, current, expected):
    resume, notes = drafted(profile, posting("Senior AI Developer", general), "Senior AI Developer with 9+ years.",
                            [current, "AI Developer", "Software Developer"], headline="Senior AI Developer")
    assert resume.headline == resume.experience[0].job_title == expected
    assert resume.summary == "Senior AI Engineer with 9+ years." and notes == []


def built_twice(profile, analysis, current, opening):
    """build()'s title steps on a draft whose current job is `current` and whose summary opens with `opening`, then
    again on the rewrite pass's draft of that resume (apply_revision with no change)."""
    out = TailorOutput(jd_analysis=analysis, sections=TailoredSections(
        headline=current, summary=opening + " with 9+ years of Python work at Northwind Labs.",
        skills=[SkillGroup(category="Core", skills=["Python"])],
        experience=[ExperienceOut(company_index=i, job_title=title, bullets=["Built the Python service."])
                    for i, title in enumerate([current, "AI Developer", "Software Developer"])]))

    def steps(draft):
        resume = validate.build_resume(profile, draft)
        validate.short_role_headline(resume)  # build()'s order
        validate.general_role_fixes(resume, analysis)
        validate.fix_title_regressions(resume)
        validate.era_title_fixes(resume)
        validate.fix_title_regressions(resume)
        validate.role_level_fixes(resume, analysis)
        validate.same_title(resume)
        return resume

    first = steps(out)
    return first, steps(validate.apply_revision(out, first, TailorRevision()))


@pytest.mark.parametrize("current", [
    "Senior AI Developer Lead", "Senior AI Developer / Tech Lead", "Senior AI Developer and Team Lead",
    "Senior AI Developer · LLM",
    # keeps Developer as its title does
    "Senior AI Developer Consultant", "Senior AI Developer-LLM Apps",
])
def test_a_current_title_with_more_after_the_role_keeps_one_title_in_the_three_places(profile, current):
    first, again = built_twice(profile, posting("Senior AI Developer", "AI Developer"), current, current)
    for resume in (first, again):
        assert resume.headline == resume.experience[0].job_title
        assert resume.summary.startswith(resume.headline + " with ")


@pytest.mark.parametrize("post,general,current,opening,title", [
    ("Senior Developer, AI Platform", "AI Platform Developer", "Senior Developer, AI Platform",
     "Senior AI Platform Developer", "Senior AI Platform Engineer"),
    ("Senior Developer, AI Platform", "AI Platform Developer", "Senior Developer, AI Platform",
     "Senior Developer, AI Platform", "Senior AI Platform Engineer"),  # the summary opens with the title as written
    ("Senior AI Developer", "AI Developer", "Senior Developer, AI", "Senior Developer, AI", "Senior AI Engineer"),
    ("Machine Learning Developer II", "Machine Learning Developer", "Developer II, Machine Learning",
     "Developer II, Machine Learning", "Machine Learning Engineer II"),
    # a level before the comma: same_title shows 'AI Developer Lead', which the rewrite pass's draft reads as the role
    # and a trailing 'Lead', so the first draft takes Engineer too
    ("Senior AI Developer", "AI Developer", "Lead, AI Developer", "Lead, AI Developer", "AI Engineer Lead"),
    ("Senior AI Developer", "AI Engineer", "Lead, AI Developer", "AI Developer Lead", "AI Engineer Lead"),
    ("Senior AI Developer", "AI Developer", "Lead, Machine Learning Developer (Remote)",
     "Lead, Machine Learning Developer (Remote)", "Machine Learning Engineer Lead"),
    ("Senior AI Developer", "AI Developer", "Senior Lead, Data Developer", "Senior Lead, Data Developer",
     "Senior Data Engineer Lead"),
    ("Lead, AI Developer", "AI Developer", "Lead, AI Developer", "Lead, AI Developer", "AI Engineer Lead"),
])
def test_a_comma_current_title_takes_the_usual_noun_in_the_three_places_on_the_first_draft(profile, post, general,
                                                                                          current, opening, title):
    first, again = built_twice(profile, posting(post, general), current, opening)
    assert first.headline == first.experience[0].job_title == title
    assert first.summary.startswith(title + " with ")
    assert (again.headline, again.summary) == (first.headline, first.summary)  # the rewrite pass moves nothing


@pytest.mark.parametrize("current,title", [
    ("Lead, Software Developer", "Software Developer Lead"),  # Developer is the usual noun there
    ("Lead, Full Stack Developer", "Full Stack Developer Lead"),
    ("Lead, Data Warehouse Developer", "Data Warehouse Developer Lead"),
    ("Lead, Salesforce Developer", "Salesforce Developer Lead"),
    ("Lead, AI Programmer", "AI Programmer Lead"),  # a game studio's noun
    ("Lead, AI Developer Tools", "AI Developer Tools Lead"),  # names no role
    ("Lead, AI Developer Relations", "AI Developer Relations Lead"),
    ("Lead, AI Developer/Engineer", "AI Developer/Engineer Lead"),
])
def test_a_comma_current_title_of_another_noun_keeps_it_on_both_drafts(profile, current, title):
    first, again = built_twice(profile, posting("Senior AI Developer", "AI Developer"), current, current)
    for resume in (first, again):
        assert resume.headline == resume.experience[0].job_title == title
        assert resume.summary.startswith(title + " with ")


@pytest.mark.parametrize("post", ["Senior Applied AI Developer", "SENIOR APPLIED AI DEVELOPER",
                                  "senior applied ai developer", "Senior applied AI developer"])
@pytest.mark.parametrize("current", ["Senior Applied AI Engineer", "Senior Applied AI Developer"])
def test_a_common_title_with_only_another_noun_gives_engineer_in_the_three_places(profile, post, current):
    """The model's 'Applied AI Engineer' for an 'Applied AI Developer' post: the post's own words with Engineer,
    whether the draft's titles took it or kept Developer, in the draft's letter case whatever the post's (a post in
    capitals, lower case or sentence case)."""
    analysis = posting(post, "Applied AI Engineer")
    resume, notes = drafted(profile, analysis, (
        "Senior Applied AI Developer with 8+ years of Python work; built Applied AI developer tools for 40 teams."),
        [current, "AI Developer", "Software Engineer"], headline=current)
    assert resume.headline == resume.experience[0].job_title == "Senior Applied AI Engineer"
    assert resume.summary == ("Senior Applied AI Engineer with 8+ years of Python work; built Applied AI developer "
                              "tools for 40 teams.")  # a phrase that is no title stays
    assert [exp.job_title for exp in resume.experience] == [
        "Senior Applied AI Engineer", "AI Engineer", "Software Engineer"]
    assert notes == [] and validate.specialty_problems(resume, analysis) == []


@pytest.mark.parametrize("post,general,current,title", [
    # the model's title adds a word, or leaves out a broad field the post names: the post's own words still
    ("SENIOR APPLIED AI DEVELOPER", "Applied AI/ML Engineer", "Senior Applied AI Developer",
     "Senior Applied AI Engineer"),
    ("Senior applied AI platform developer", "Applied AI Engineer", "Senior Applied AI Platform Developer",
     "Senior Applied AI Platform Engineer"),
    ("senior conversational ai developer", "Conversational AI Engineer", "Senior Conversational AI Developer",
     "Senior Conversational AI Engineer"),
    # a draft that copies the post's capitals keeps them: only the noun changes, as for 'SENIOR AI DEVELOPER'
    ("SENIOR APPLIED AI DEVELOPER", "Applied AI Engineer", "SENIOR APPLIED AI DEVELOPER",
     "SENIOR APPLIED AI ENGINEER"),
    # and the draft's own joins stay
    ("SENIOR APPLIED AI DEVELOPER", "Applied AI Engineer", "Senior Applied AI-Developer", "Senior Applied AI-Engineer"),
])
def test_only_the_noun_changes_whatever_the_posts_letter_case(profile, post, general, current, title):
    """A post written in capitals, lower case or sentence case never sets the letter case of the resume's title: the
    draft's own words take Engineer, in the three places and again on the rewrite pass's draft."""
    first, again = built_twice(profile, posting(post, general), current, current)
    assert first.headline == first.experience[0].job_title == title
    assert first.summary.startswith(title + " with 9+ years")
    assert (again.headline, again.summary) == (first.headline, first.summary)  # the rewrite pass moves nothing


@pytest.mark.parametrize("post,general,current,mention", [
    ("SENIOR APPLIED AI DEVELOPER", "Applied AI Engineer", "Senior Applied AI Developer", "an applied AI developer"),
    # and the draft's article stays, never 'an RESPONSIBLE AI ENGINEER' (capitals read as letters)
    ("SENIOR RESPONSIBLE AI DEVELOPER", "Responsible AI Engineer", "Senior Responsible AI Developer",
     "a responsible AI developer"),
])
def test_a_later_mention_of_the_role_keeps_the_drafts_letter_case(profile, post, general, current, mention):
    resume, notes = drafted(profile, posting(post, general), (
        f"{current} with 8+ years of Python work. Joined Northwind Labs as {mention} in 2022."),
        [current, "AI Developer", "Software Engineer"], headline=current)
    title = current.replace("Developer", "Engineer")
    assert resume.summary == (f"{title} with 8+ years of Python work. Joined Northwind Labs as "
                              f"{mention.replace('developer', 'engineer')} in 2022.")
    assert resume.headline == title and notes == []


@pytest.mark.parametrize("general", ["Artificial Intelligence / Machine Learning Engineer",
                                     "Generative AI and LLM Engineer"])
def test_a_common_title_too_long_to_be_one_leaves_the_posts_usual_title(profile, general):
    analysis = posting("Senior AI Developer", general)
    resume, notes = drafted(profile, analysis, "Senior AI Developer with 9+ years of Python work.",
                            ["Senior AI Developer", "AI Developer", "Software Engineer"],
                            headline="Senior AI Developer")
    assert resume.headline == resume.experience[0].job_title == "Senior AI Engineer"
    assert resume.summary == "Senior AI Engineer with 9+ years of Python work."
    assert [exp.job_title for exp in resume.experience] == ["Senior AI Engineer", "AI Engineer", "Software Engineer"]
    assert notes == []


def test_a_game_studios_programmer_post_keeps_its_titles(profile):
    """Programmer is the usual noun at a game studio: an 'AI Programmer' post keeps it under the name, in the summary
    and in the job titles."""
    analysis = posting("Senior AI Programmer", "Gameplay Programmer")
    resume, notes = drafted(profile, analysis, (
        "Senior AI Programmer with 8+ years building NPC behavior trees in C++ and Unreal."),
        ["Senior AI Programmer", "AI Programmer", "Gameplay Programmer"], headline="Senior AI Programmer")
    assert resume.headline == resume.experience[0].job_title == "Senior AI Programmer"
    assert resume.summary == "Senior AI Programmer with 8+ years building NPC behavior trees in C++ and Unreal."
    assert [exp.job_title for exp in resume.experience] == [
        "Senior AI Programmer", "AI Programmer", "Gameplay Programmer"]
    assert notes == []


def test_a_salesforce_platform_post_keeps_its_titles_and_asks_no_rewrite(profile):
    """'Platform Developer (Salesforce)', for which the model keeps 'Salesforce Developer': Developer is the usual noun
    of Salesforce work, so the titles stay and the path asks no rewrite toward 'Platform Engineer'."""
    analysis = posting("Platform Developer (Salesforce)", "Salesforce Developer")
    resume, notes = drafted(profile, analysis, "Senior Salesforce Developer with 6+ years of Apex work.",
                            ["Senior Salesforce Developer", "Salesforce Developer", "Salesforce Administrator"],
                            headline="Salesforce Developer")
    assert resume.headline == resume.experience[0].job_title == "Senior Salesforce Developer"
    assert resume.summary == "Senior Salesforce Developer with 6+ years of Apex work."
    assert [exp.job_title for exp in resume.experience] == [
        "Senior Salesforce Developer", "Salesforce Developer", "Salesforce Administrator"]
    assert notes == [] and validate.title_path_problems(resume, analysis) == ([], False)


def test_big_data_is_a_field_never_a_specialty(profile):
    analysis = posting("Senior Big Data Developer", "Data Engineer")
    resume, notes = drafted(profile, analysis, "Senior Big Data Engineer with 7+ years of big data pipelines on Spark.",
                            ["Senior Big Data Engineer", "Data Developer", "Software Developer"],
                            headline="Senior Big Data Engineer")
    assert resume.headline == resume.experience[0].job_title == "Senior Big Data Engineer"
    assert resume.summary == "Senior Big Data Engineer with 7+ years of big data pipelines on Spark."
    assert [exp.job_title for exp in resume.experience] == [
        "Senior Big Data Engineer", "Data Engineer", "Software Developer"]
    assert notes == [] and validate.specialty_problems(resume, analysis) == []


# ------------------------------------------------------------------ the noun step: only a post whose own noun changed
def test_a_niche_engineer_post_leaves_older_developer_titles_alone(profile):
    """A 'Voice AI Engineer' post changes no older title or summary phrase that a common 'AI Engineer' post keeps."""
    resume, notes = drafted(profile, posting("Senior Voice AI Engineer", "AI Engineer"),
                            "Senior AI Engineer with 8+ years, the first 3 as a data developer at Fabrikam.",
                            ["Senior AI Engineer", "Data Developer", "Cloud Developer"])
    assert [exp.job_title for exp in resume.experience] == ["Senior AI Engineer", "Data Developer", "Cloud Developer"]
    assert resume.summary == "Senior AI Engineer with 8+ years, the first 3 as a data developer at Fabrikam."
    assert notes == []


def test_a_niche_full_stack_developer_post_leaves_an_older_data_developer_alone(profile):
    resume, notes = drafted(profile, posting("Senior Payments Full Stack Developer", "Full Stack Developer"),
                            "Senior Full Stack Developer with 8+ years.",
                            ["Senior Full Stack Developer", "Full Stack Developer", "Data Developer"])
    assert [exp.job_title for exp in resume.experience] == [
        "Senior Full Stack Developer", "Full Stack Developer", "Data Developer"]
    assert notes == []


def test_a_niche_engineer_post_never_writes_its_special_title_into_an_older_job(profile):
    analysis = posting("Senior Computer Vision Engineer", "Machine Learning Engineer")
    resume, notes = drafted(profile, analysis, "Senior Machine Learning Engineer with 8+ years.",
                            ["Senior Machine Learning Engineer", "Computer Vision Developer", "Software Engineer"])
    assert resume.experience[1].job_title == "Computer Vision Developer"  # never 'Computer Vision Engineer'
    assert notes == []


@pytest.mark.parametrize("post,general", [
    ("Senior AI Developer Advocate", "Developer Relations Engineer"),
    ("Senior AI Developer Advocate", "AI Engineer"),
    ("Senior AI Developer Advocate", "Developer Advocate"),
    ("Senior AI Developer Evangelist", "Developer Relations Engineer"),
    ("Developer Relations Manager", "Developer Relations Engineer"),
    ("AI Developer Relations Lead", "Developer Relations Engineer"),
    ("Senior AI Developer Success Manager", "Developer Relations Engineer"),
])
def test_a_developer_advocate_post_leaves_older_developer_titles_alone(profile, post, general):
    """'Developer' only starts the post's noun ('Developer Advocate', 'Developer Relations Manager'): the post's own
    noun never became Engineer, so the model's Engineer title changes no older title or summary phrase, as its
    'Developer Advocate' answer does."""
    resume, notes = drafted(profile, posting(post, general),
                            f"{post} with 9+ years. Previously a data developer at Fabrikam.",
                            [post, "AI Developer", "Data Developer"])
    assert [exp.job_title for exp in resume.experience][1:] == ["AI Developer", "Data Developer"]
    assert resume.summary.endswith("Previously a data developer at Fabrikam.") and notes == []


@pytest.mark.parametrize("post", [
    "Senior AI Developer and Evangelist", "Senior AI Developer & Advocate", "Senior AI Developer / Advocate"])
def test_a_developer_and_another_role_post_still_takes_the_usual_noun(profile, post):
    """An 'and', '&' or '/' after the noun goes on with another role, as in the summary: Developer is the post's own
    noun, so the noun step runs as it does for 'AI Developer / Tech Lead'."""
    resume, notes = drafted(profile, posting(post, "AI Engineer"),
                            "Senior AI Engineer with 9+ years. Previously a data developer at Fabrikam.",
                            ["Senior AI Engineer", "AI Developer", "Data Developer"])
    assert [exp.job_title for exp in resume.experience] == ["Senior AI Engineer", "AI Engineer", "Data Engineer"]
    assert resume.summary == "Senior AI Engineer with 9+ years. Previously a data engineer at Fabrikam."
    assert notes == []


@pytest.mark.parametrize("general", ["AI Developer Intern", "AI Engineer Intern"])
def test_a_post_with_a_word_after_its_noun_still_takes_the_usual_noun(profile, general):
    resume, notes = drafted(profile, posting("AI Developer Intern", general),
                            "AI Developer Intern with Python and PyTorch coursework.",
                            ["AI Developer Intern", "Data Developer", "Software Developer"])
    assert resume.headline == resume.experience[0].job_title == "AI Engineer Intern"
    assert resume.summary == "AI Engineer Intern with Python and PyTorch coursework."
    assert [exp.job_title for exp in resume.experience] == ["AI Engineer Intern", "Data Engineer", "Software Developer"]
    assert notes == []


@pytest.mark.parametrize("general", ["AI Engineer", "Software Developer"])  # whatever common title the model gives
def test_an_ai_developer_lead_post_gives_a_lead_ai_engineer(profile, general):
    resume, notes = drafted(profile, posting("AI Developer Lead", general),
                            "Lead AI Developer with 9+ years of Python work.",
                            ["Lead AI Developer", "AI Developer", "Software Developer"])
    assert resume.headline == resume.experience[0].job_title == "Lead AI Engineer"
    assert resume.summary == "Lead AI Engineer with 9+ years of Python work."
    assert [exp.job_title for exp in resume.experience] == ["Lead AI Engineer", "AI Engineer", "Software Developer"]
    assert notes == []


@pytest.mark.parametrize("post", [
    "Senior AI Developer – Remote", "Senior AI Developer — Remote", "Senior AI Developer / Tech Lead",
    "Senior AI Developer [Contract]", "Senior AI Developer: LLM Apps", "Senior AI Developer · Remote",
])
@pytest.mark.parametrize("general", ["AI Engineer", "Software Developer", "AI Application Developer"])
def test_a_post_title_with_more_after_the_role_reads_senior_ai_engineer(profile, post, general):
    """The post's title as the model writes it, with a dash, a '/', a bracket, a ':' or a middle dot after the role: a
    draft that copies 'Senior AI Developer' reads 'Senior AI Engineer' in the three places, whatever common title the
    model gives."""
    resume, notes = drafted(profile, posting(post, general), "Senior AI Developer with 9+ years of Python work.",
                            ["Senior AI Developer", "AI Developer", "Software Developer"],
                            headline="Senior AI Developer")
    assert resume.headline == resume.experience[0].job_title == "Senior AI Engineer"
    assert resume.summary == "Senior AI Engineer with 9+ years of Python work."
    assert [exp.job_title for exp in resume.experience] == ["Senior AI Engineer", "AI Engineer", "Software Developer"]
    assert notes == []


@pytest.mark.parametrize("post,general,titles", [
    ("Platform Developer: Salesforce", "Salesforce Developer",
     ["Senior Platform Developer", "Platform Developer", "Salesforce Administrator"]),
    ("Platform Developer [ServiceNow]", "ServiceNow Developer",
     ["Senior Platform Developer", "Platform Developer", "ServiceNow Administrator"]),
    ("Platform Developer · Power Platform", "Power Platform Developer",
     ["Senior Platform Developer", "Platform Developer", "Power Apps Developer"]),
    ("Platform Developer Lead", "Salesforce Developer",
     ["Senior Platform Developer", "Platform Developer", "Salesforce Administrator"]),
    ("Platform Developer – Salesforce", "Salesforce Developer",
     ["Senior Platform Developer", "Platform Developer", "Salesforce Administrator"]),
    ("Senior Data Developer: ETL", "ETL Developer", ["Senior Data Developer", "Data Developer", "SQL Developer"]),
])
def test_a_product_after_the_posts_role_keeps_developer_in_every_title(profile, post, general, titles):
    """A product where Developer is the usual noun, after the post's role or in the model's common title ('Platform
    Developer: Salesforce' with 'Salesforce Developer'): the titles stay as the draft writes them."""
    summary = f"{titles[0]} with 6+ years of platform work."
    resume, notes = drafted(profile, posting(post, general), summary, titles, headline=titles[0])
    assert resume.headline == resume.experience[0].job_title == titles[0]
    assert resume.summary == summary
    assert [exp.job_title for exp in resume.experience] == titles
    assert notes == []


# ------------------------------------------------------------------ the post's level number
def test_the_posts_level_number_goes_from_its_usual_title_too(profile):
    analysis = posting("AI Developer II", "AI Developer")
    resume, notes = drafted(profile, analysis, "AI Developer II with 7+ years of Python work.",
                            ["Senior AI Developer", "AI Developer", "Software Developer"], headline="AI Developer II")
    assert resume.headline == resume.experience[0].job_title == "Senior AI Engineer"
    assert resume.summary == "Senior AI Engineer with 7+ years of Python work."
    assert notes == [("Summary: wrote 'Senior AI Engineer' instead of the posting's level 'AI Developer II', which "
                      "is not your title.")]


def test_the_level_note_names_the_form_the_summary_holds(profile):
    analysis = posting("AI Developer II", "AI Developer")
    resume, notes = drafted(profile, analysis, (
        "Senior AI Developer with 7+ years of Python work, the last 3 as an AI Developer II at Northwind Labs."),
        ["Senior AI Developer", "AI Developer", "Software Developer"])
    assert resume.summary == ("Senior AI Engineer with 7+ years of Python work, the last 3 as an AI Engineer at "
                              "Northwind Labs.")
    assert notes == [("Summary: wrote 'AI Engineer' instead of the posting's level 'AI Developer II', which is not "
                      "your title.")]


def test_a_current_title_with_the_posts_level_keeps_it(profile):
    analysis = posting("AI Developer II", "AI Developer")
    resume, notes = drafted(profile, analysis, "AI Developer II with 7+ years of Python work.",
                            ["AI Developer II", "AI Developer", "Software Developer"])
    assert resume.headline == resume.experience[0].job_title == "AI Engineer II"
    assert resume.summary == "AI Engineer II with 7+ years of Python work." and notes == []


# ------------------------------------------------------------------ whole runs
def test_a_senior_ai_developer_run_with_a_letter_keeps_the_posts_title_outside_the_resume(client):
    assert client.post("/api/profile", json=five_jobs().model_dump()).status_code == 200
    run = client.post("/api/tailor", json={"jd": AI_DEV_POST, "model": "demo-concise", "cover_letter": True,
                                           "company_name": "Contoso Learning"}).json()
    assert run["status"] == "ok" and run["retries"] == 0  # no rewrite pass
    resume = run["resume"]
    assert [exp["job_title"] for exp in resume["experience"]] == [
        "Senior AI Engineer", "AI Engineer II", "AI Engineer", "Data Scientist", "Junior Data Scientist"]
    assert resume["headline"] == "Senior AI Engineer" and resume["summary"].startswith("Senior AI Engineer with ")
    assert run["analysis"]["target_role"] == "Senior AI Developer" and run["analysis"]["general_role"] == "AI Engineer"
    assert run["cover_letter"]["paragraphs"][0].startswith(
        "The Senior AI Developer role at Contoso Learning is built around ")
    run_id = run["run_id"]
    pdf = client.get(f"/api/runs/{run_id}/resume.pdf?download=1")
    text = "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf.content)).pages)
    assert "Senior AI Engineer" in text and "Developer" not in text
    letter = client.get(f"/api/runs/{run_id}/cover.pdf").content
    assert "The Senior AI Developer role at Contoso Learning" in " ".join(
        " ".join(page.extract_text() for page in PdfReader(io.BytesIO(letter)).pages).split())
    assert client.get("/api/runs").json()["runs"][0]["target_role"] == "Senior AI Developer"  # History
    assert [row["role"] for row in client.get("/api/downloads").json()["downloads"]] == ["Senior AI Developer"]
    assert client.get(f"/api/runs/{run_id}/jd.txt").text.splitlines()[0] == (
        "Company: Contoso Learning | Job title: Senior AI Developer")


class KeepsDeveloper(LLMClient):
    """A model that writes the post's noun everywhere: 'AI Developer' (or `general`) as the common title, and
    `current` under the name, at the start of the summary and as the current job's title; `target` is the post's title
    as the model writes it."""

    def __init__(self, inner, general="AI Developer", current="Senior AI Developer", target="Senior AI Developer"):
        self.inner, self.general, self.current, self.target = inner, general, current, target

    async def generate_structured(self, **kwargs):
        result = await self.inner.generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output":
            result.data["jd_analysis"].update(target_role=self.target, general_role=self.general)
            sections = result.data["sections"]
            sections["headline"] = self.current
            sections["summary"] = self.current + " with " + sections["summary"].split(" with ", 1)[1]
            titles = [self.current, "AI Developer", "Software Developer", "Associate Software Developer",
                      "Junior Software Developer"]
            for exp, title in zip(sections["experience"], titles):
                exp["job_title"] = title
        return result


@pytest.mark.parametrize("general,current,usual", [
    ("AI Developer", "Senior AI Developer", "Senior AI Engineer"),
    # five words only for the spaced slash: an answer too long to be a title counts as none
    ("Machine Learning / AI Developer", "Senior Machine Learning / AI Developer",
     "Senior Machine Learning / AI Engineer"),
])
def test_a_model_that_keeps_ai_developer_still_ends_with_engineer(router, db, registry, monkeypatch, general, current,
                                                                  usual):
    # a run made before prompt v56: the longer title takes the room the demo's summary leaves on its last line since
    # then (tests/test_full_lines.py), and this test is about the title alone
    monkeypatch.setattr(tailor, "PROMPT_VERSION", "v55")
    router.overrides["demo-concise"] = KeepsDeveloper(FakeClient(registry.get("demo-concise")), general, current)
    result = asyncio.run(run_tailor(router, db, profile=five_jobs(), profile_id=None, jd=AI_DEV_POST,
                                    model_id="demo-concise", save=False))
    assert result.status == "ok" and result.retries == 0
    resume = result.resume
    assert resume.headline == resume.experience[0].job_title == usual
    assert resume.summary.startswith(usual + " with ")
    assert [exp.job_title for exp in resume.experience] == [
        usual, "AI Engineer", "Software Developer", "Associate Software Developer",
        "Junior Software Developer"]  # Developer is the usual noun of software work
    assert result.analysis.target_role == "Senior AI Developer"


@pytest.mark.parametrize("target", ["Senior AI Developer – Remote", "Senior AI Developer / Tech Lead"])
def test_a_post_title_with_more_after_the_role_ends_with_engineer_in_a_whole_run(router, db, registry, target):
    router.overrides["demo-concise"] = KeepsDeveloper(FakeClient(registry.get("demo-concise")), "Software Developer",
                                                      target=target)
    result = asyncio.run(run_tailor(router, db, profile=five_jobs(), profile_id=None, jd=AI_DEV_POST,
                                    model_id="demo-concise", save=False))
    assert result.status == "ok" and result.retries == 0
    resume = result.resume
    assert resume.headline == resume.experience[0].job_title == "Senior AI Engineer"
    assert resume.summary.startswith("Senior AI Engineer with ")
    assert [exp.job_title for exp in resume.experience][:2] == ["Senior AI Engineer", "AI Engineer"]
    assert result.analysis.target_role == target  # the cover letter and History keep the post's own title


SAME_POSTS = [  # (post, the title it keeps)
    (("Senior Front End Developer at Contoso. You will build the React checkout in TypeScript. Required: React, "
      "TypeScript, CSS, Jest."), "Senior Front End Developer"),
    (("Senior Full Stack Developer at Fabrikam. You will build the order pages and their APIs in React and "
      "Node.js. Required: React, Node.js, PostgreSQL, AWS."), "Senior Full Stack Developer"),
    (("Senior iOS Developer at Fabrikam. You will build our iPhone app in Swift and SwiftUI. Required: Swift, iOS, "
      "Xcode, CI/CD."), "Senior iOS Developer"),
    (("Senior ETL Developer at Fabrikam. You will build the nightly loads into Snowflake with SQL and Python. "
      "Required: SQL, Python, Snowflake, Airflow."), "Senior ETL Developer"),
    (BIZDEV_POST, "Business Developer"),
    (("Senior AI Platform Engineer at Contoso Learning. You will build the platform behind our AI features. "
      "Required: Python, Kubernetes, PostgreSQL, CI/CD, AWS."), "Senior AI Platform Engineer"),
]


@pytest.mark.parametrize("jd,title", SAME_POSTS)
def test_the_demo_keeps_a_title_whose_noun_is_already_usual(router, db, jd, title):
    result = asyncio.run(run_tailor(router, db, profile=five_jobs(3), profile_id=None, jd=jd,
                                    model_id="demo-concise", save=False))
    assert result.status == "ok"
    assert result.resume.headline == result.resume.experience[0].job_title == title
    assert result.resume.summary.startswith(title + " with ")
    assert validate.common_title(result.analysis) == ("", "")


# ------------------------------------------------------------------ the prompt, the language rule
def test_the_prompt_names_the_usual_noun_of_each_field():
    text = tailor_system("estimate")
    assert "the target role title as the posting writes it" in text
    assert ("The role's noun is part of the common title too: in AI, machine learning, data, cloud, platform, "
            'infrastructure, DevOps, MLOps, site reliability and security the usual title says "Engineer", so a '
            '"Developer" title there is a special one ("AI Engineer" for "AI Developer", "Machine Learning Engineer" '
            'for "Machine Learning Developer", "Data Engineer" for "Data Developer"); where "Developer" is the usual '
            'noun the title stays as it is ("Software Developer", "Web Developer", "Frontend Developer", "Full Stack '
            'Developer", "iOS Developer", "Salesforce Developer", "Salesforce Platform Developer", "ServiceNow '
            'Developer", "Power Platform Developer", "BI Developer", "ETL Developer", "SQL Developer", "Database '
            'Developer", "Data Warehouse Developer"), and so does a "Programmer" title, the usual noun at a game '
            'studio ("AI Programmer", "Gameplay Programmer").') in text
    assert "whatever noun the posting uses" not in text
    assert '"Backend Engineer" for "Payments Backend Engineer", "AI Engineer" for "Senior AI Developer");' in text
    assert '(for a "Senior Voice AI Engineer" or a "Senior AI Developer" post: "Senior AI Engineer")' in text
    assert PROMPT_VERSION == "v56"


@pytest.mark.parametrize("target,general,usual", [
    ("Senior AI Developer", "AI Engineer", "Python"),
    ("Senior AI Developer", "AI Developer", "Python"),
    ("Data Developer", "Data Engineer", "Python"),
    ("Business Developer", "Business Developer", None),
    ("Real Estate Developer", "", None),
])
def test_the_usual_title_changes_no_language(target, general, usual):
    assert languages.usual_language(posting(target, general)) == usual


# ------------------------------------------------------------------ long crafted text
LONG_TEXTS = [
    "ai " * 5000 + "x", "ai/" * 5000, "data and " * 3000, "a ai " * 3000, "an " + "ai " * 5000 + "developer tools",
    "a " + "senior " * 3000 + "x", "ai" + " " * 5000 + "x", ("ai" + " " * 50) * 200 + "developer x",
    "a " + "ai - " * 3000 + "x", "a " + "ai / " * 3000 + "developer x", "a " + "ai and " * 3000 + "developer x",
    "a " + "machine learning " * 2000 + "developer x", " ".join(["as a ai developer x"] * 1000),
    "A " + "AI-" * 5000 + "Developer tools", "a " + "ai &" * 5000 + " developer x", "a ai/ml " * 3000,
    "a " + "ai ops " * 3000 + "x", "a " + "data ops " * 3000 + "developer x", "big data " * 3000 + "developer x",
    "a " + "cyber security " * 3000 + "developer tools", "a " + "llm ops & " * 3000 + "developer x",
    ("a ai " + "ai " * 50 + "x ") * 200, "applied " * 3000 + "ai developer", "power" + " " * 5000 + "x",
    "a " * 5000 + "developer", "Platform Developer (" + "Salesforce " * 2000 + ")",
    "previously " * 3000 + "a ai developer x", "promoted to " * 2000 + "a ai developer x",
    ("was a " + "ai " * 20) * 200 + "developer x", "AI developer programme " * 1000, "front " * 3000 + "end developer",
    "dev - " * 3000 + "ops developer", "Senior Developer, " + "AI " * 3000, "Power " * 3000 + "Platform Developer",
    "Trained an intern who is now a data developer at Contoso. " * 300, ", who is now a data developer" * 600,
    "Senior AI Developer" + " – Python" * 1500, "Senior AI Developer" + " | SQL" * 2500,
]


@pytest.mark.parametrize("text", LONG_TEXTS)
def test_long_crafted_titles_and_summaries_are_read_in_time(profile, text):
    """Every pattern here is read in linear time: a pattern that backtracked without end would hang this test."""
    assert validate.usual_title(text) == text
    validate.common_title(posting(text, text))
    validate.common_title(posting(text, "Applied AI Engineer"))  # the model's noun on the post's own words
    validate.common_title(posting(text, "Salesforce Developer"))  # a word the post's short title leaves out
    analysis = posting("Senior AI Developer", "AI Developer")
    resume = validate.build_resume(profile, make_output(headline="AI Developer", summary="Built Python services."))
    resume.summary, resume.experience[1].job_title = text, text[:80]
    validate.general_role_fixes(resume, analysis)
    validate.role_level_fixes(resume, posting("AI Developer II", "AI Developer"))
    validate.same_title(resume)


def test_a_long_title_of_fields_is_read_whole():
    assert validate.usual_title("ai " * 5000 + "developer") == "ai " * 5000 + "engineer"
    assert validate.usual_title("AI/" * 5000 + "ML Developer II") == "AI/" * 5000 + "ML Engineer II"
