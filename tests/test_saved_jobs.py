"""Each job's title and bullets, kept from the uploaded resume (Plan B needs them: it keeps the titles as written and
builds each job's bullets from its own). Both readers keep them: the rules (several layouts, as TXT, Word and PDF) and
the AI reader. The Profile page's Jobs box changes them. Old profiles, saved before, load with none. Plan A does not use
them: its prompt and its answers are the same with or without them (tests/test_plan_b.py has Plan B). Every person and
employer here is invented."""
import io
import json
from pathlib import Path

import pytest
from docx import Document
from fpdf import FPDF

from app.llm.schema import strict_json_schema
from app.main import carry_jobs
from app.parsing.heuristic import parse_resume_text
from app.parsing.resume_parser import extract_text
from app.pipeline.fit import bullet_budget
from app.prompts import describe_companies, parse_system, tailor_user
from app.schemas import (
    MAX_BULLET_CHARS,
    MAX_JOB_BULLETS,
    MAX_JOB_TITLE_CHARS,
    Company,
    Contact,
    Profile,
)

from .conftest import SAMPLE_JD

HEAD = ["Taylor Quinn", "Austin, TX | taylor@example.com | (555) 010-2030", "", "SUMMARY",
        "Data engineer with ten years of pipelines for product and finance teams.", "", "EXPERIENCE"]
TAIL = ["", "EDUCATION", "Tailspin University", "B.S. in Computer Science, 2016"]

# (employer, title, start, end, work mode, bullets as they should be kept)
JOBS = [
    ("Northwind Labs", "Senior Data Engineer", "Mar 2022", "Present", "Remote", [
        "Built streaming pipelines in Python and Kafka for the finance team.",
        "Rebuilt the nightly billing jobs in Airflow so that finance closed the books two days sooner each month.",
        "Moved 120 reports to Snowflake and retired the old warehouse.",
    ]),
    ("Bluefin Commerce", "Software Engineer", "Jun 2019", "Feb 2022", "Onsite", [
        "Wrote the order services in Java for 300 stores.",
        "Cut checkout errors by 40% with contract tests.",
    ]),
    ("Contoso", "Data Analyst", "Jul 2016", "May 2019", "Hybrid", [
        "Cleaned the sales data in Excel every week.",
    ]),
]
# The second bullet of the first job wraps in a file: its end comes on the next line, with no mark
WRAP_AT = "so that finance closed the"


def bullet_lines(bullets: list[str], mark: str = "• ") -> list[str]:
    """The job's bullets as lines with their mark; a long one wraps onto a second line without a mark, and a
    sub-heading ('Key Achievements:') stands before the last one when there are three."""
    lines = []
    for index, bullet in enumerate(bullets):
        if index == 2:
            lines.append("Key Achievements:")
        if WRAP_AT in bullet:
            first, rest = bullet.split(WRAP_AT)
            lines += [f"{mark}{first}{WRAP_AT}", f"  {rest.strip()}"]
        else:
            lines.append(f"{mark}{bullet}")
    return lines


def resume_text(job_lines, mark: str = "• ") -> str:
    """A resume with each job laid out by `job_lines(employer, title, start, end, mode)`, then its bullets."""
    lines = list(HEAD)
    for company, title, start, end, mode, bullets in JOBS:
        lines += job_lines(company, title, start, end, mode)
        lines += bullet_lines(bullets, mark)
    return "\n".join(lines + TAIL)


LAYOUTS = {
    "title | company": lambda c, t, s, e, m: [f"{t} | {c} | {m}   {s} - {e}"],
    "company | title": lambda c, t, s, e, m: [f"{c} | {t} | {m}   {s} - {e}"],
    "app's own line": lambda c, t, s, e, m: [f"{t} · {c} · {m}   {s} – {e}"],
    "title over company": lambda c, t, s, e, m: [f"{t}   {s} - {e}", f"{c} | {m}"],
    "company over title": lambda c, t, s, e, m: [f"{c} | {m}   {s} - {e}", t],
    "company above the dated title": lambda c, t, s, e, m: [c, f"{t} | {m}   {s} - {e}"],
    "dates on their own line": lambda c, t, s, e, m: [f"{c} | {t} | {m}", f"{s} - {e}"],
    "tab before the dates": lambda c, t, s, e, m: [f"{t} | {c} | {m}\t{s} – {e}"],
}


def read_jobs(profile: Profile) -> list[tuple]:
    return [(c.name, c.job_title, c.start, c.end, c.mode, c.bullets) for c in profile.companies]


@pytest.mark.parametrize("layout", LAYOUTS.values(), ids=LAYOUTS.keys())
def test_the_rules_keep_each_jobs_title_and_bullets_in_every_layout(layout):
    """The title exactly as written, and the bullets without their marks, a wrapped line joined to its bullet, the
    sub-heading left out."""
    assert read_jobs(parse_resume_text(resume_text(layout))) == JOBS


@pytest.mark.parametrize("mark", ["• ", "- ", "* ", "•\t", "▪ "])
def test_any_list_mark_is_taken_off(mark):
    assert read_jobs(parse_resume_text(resume_text(LAYOUTS["title | company"], mark=mark))) == JOBS


def test_bullets_with_no_marks_are_one_per_sentence():
    """A Word file without list styles gives each bullet as a plain line: a line that ends a sentence ends a bullet,
    one that does not goes on in the next line."""
    assert read_jobs(parse_resume_text(resume_text(LAYOUTS["title | company"], mark=""))) == JOBS


def test_the_job_lines_place_and_lines_after_the_last_job_are_no_bullets():
    text = "\n".join([*HEAD, "Northwind Labs | Senior Data Engineer   Mar 2022 - Present", "Austin, TX", "Remote",
                      "• Built streaming pipelines in Python and Kafka for the finance team.", *TAIL])
    job = parse_resume_text(text).companies[0]
    assert job.bullets == ["Built streaming pipelines in Python and Kafka for the finance team."]
    assert job.job_title == "Senior Data Engineer"


def test_a_sentence_under_a_company_line_is_a_bullet_not_its_title():
    """Under a company alone on its dated line, a line in title case is the title ('Special Education
    Paraprofessional', in a section where the lines under companies read as titles); a sentence, even one ending in a
    role word, is a bullet without its mark."""
    text = "\n".join([*HEAD, "Northwind Labs | Remote   Mar 2022 - Present",
                      "Mentored two new hires as their team lead", "Contoso | Hybrid   Jul 2016 - May 2019",
                      "Special Education Paraprofessional",
                      "- Helped 12 students each day.", *TAIL])
    assert [(c.name, c.job_title, c.bullets) for c in parse_resume_text(text).companies] == [
        ("Northwind Labs", "", ["Mentored two new hires as their team lead"]),
        ("Contoso", "Special Education Paraprofessional", ["Helped 12 students each day."])]


def test_a_promotion_under_one_company_keeps_both_titles():
    """Each company over its dated titles: a second title under the same company is that company's next job, with
    its own title and bullets (it was read as an employer named for the title)."""
    text = "\n".join([*HEAD, "Northwind Labs", "Senior Data Engineer   Mar 2022 - Present", "• Built the pipelines.",
                      "Data Engineer   Jan 2019 - Feb 2022", "• Wrote the jobs.",
                      "Contoso", "Data Analyst   Jul 2016 - Dec 2018", "• Cleaned the data.", *TAIL])
    assert [(c.name, c.job_title, c.start, c.bullets) for c in parse_resume_text(text).companies] == [
        ("Northwind Labs", "Senior Data Engineer", "Mar 2022", ["Built the pipelines."]),
        ("Northwind Labs", "Data Engineer", "Jan 2019", ["Wrote the jobs."]),
        ("Contoso", "Data Analyst", "Jul 2016", ["Cleaned the data."])]


def test_a_job_without_a_title_or_bullets_keeps_none():
    text = "\n".join([*HEAD, "Northwind Labs | Remote", "Mar 2022 - Present", "Contoso | Hybrid   Jul 2016 - May 2019",
                      *TAIL])
    assert [(c.name, c.job_title, c.bullets) for c in parse_resume_text(text).companies] == [
        ("Northwind Labs", "", []), ("Contoso", "", [])]


# ---------------------------------------------------------------- the files, as an upload reads them
def word_file(lines: list[str]) -> bytes:
    """A Word file: the job lines with a tab before the dates, the bullets in Word's own 'List Bullet' style (no mark
    in the text), each bullet one paragraph."""
    document = Document()
    for line in lines:
        if line.startswith("• "):
            document.add_paragraph(line[2:], style="List Bullet")
        else:
            document.add_paragraph(line)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def pdf_file(lines: list[str]) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    for line in lines:
        pdf.cell(0, 5, line.replace("•", "-").replace("–", "-").replace("·", "|"), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def test_a_word_file_keeps_each_jobs_title_and_bullets():
    lines = list(HEAD)
    for company, title, start, end, mode, bullets in JOBS:
        lines.append(f"{title} | {company} | {mode}\t{start} – {end}")
        lines += [f"• {bullet}" for bullet in bullets]
    text = extract_text(word_file(lines + TAIL), "resume.docx")
    assert read_jobs(parse_resume_text(text)) == JOBS


@pytest.mark.parametrize("layout", ["company | title", "title over company", "company over title"])
def test_a_pdf_keeps_each_jobs_title_and_bullets(layout):
    text = extract_text(pdf_file(resume_text(LAYOUTS[layout]).splitlines()), "resume.pdf")
    assert "\nbooks two days sooner each month." in text  # the wrapped line, as pdfplumber gives it
    assert read_jobs(parse_resume_text(text)) == JOBS


def test_a_text_file_keeps_each_jobs_title_and_bullets():
    text = extract_text(resume_text(LAYOUTS["company | title"]).encode(), "resume.txt")
    assert read_jobs(parse_resume_text(text)) == JOBS


def test_the_sample_resume_has_titles_and_bullets():
    sample = Path(__file__).resolve().parent.parent / "evals" / "sample_profile.json"
    companies = Profile.model_validate_json(sample.read_text(encoding="utf-8")).companies
    assert all(c.job_title and c.bullets for c in companies)


# ---------------------------------------------------------------- the model and its limits
def test_old_profiles_load_with_no_titles_or_bullets():
    saved = {"name": "Taylor Quinn", "contact": {"email": "taylor@example.com"},
             "companies": [{"name": "Northwind Labs", "start": "Mar 2022", "end": "Present", "mode": "Remote",
                            "location": "", "projects": "Order tracking app (2023)"}]}
    company = Profile.model_validate_json(json.dumps(saved)).companies[0]
    assert (company.job_title, company.bullets, company.projects) == ("", [], "Order tracking app (2023)")
    assert Company.model_validate({"name": "Contoso", "job_title": None, "bullets": None}).bullets == []


def test_a_reader_keeps_at_most_12_bullets_of_400_characters_and_a_title_of_80():
    long_title = "Senior Software Engineer and Team Lead for the Payments Platform and the Fraud Detection Systems"
    company = Company(name="Northwind Labs", job_title=long_title,
                      bullets=["Built it.", "  ", *[f"Bullet {n}." for n in range(1, 15)], "word " * 120])
    assert len(long_title) > MAX_JOB_TITLE_CHARS and len(company.job_title) <= MAX_JOB_TITLE_CHARS
    assert long_title.startswith(company.job_title) and not company.job_title.endswith(" ")
    assert len(company.bullets) == MAX_JOB_BULLETS and company.bullets[:2] == ["Built it.", "Bullet 1."]
    text = "\n".join([*HEAD, "Senior Data Engineer | Northwind Labs   Mar 2022 - Present",
                      *[f"• Bullet {n} " + "word " * 100 for n in range(15)], *TAIL])
    bullets = parse_resume_text(text).companies[0].bullets
    assert len(bullets) == MAX_JOB_BULLETS and all(len(b) <= MAX_BULLET_CHARS for b in bullets)
    assert bullets[0].startswith("Bullet 0 word word")


def test_the_ai_reader_is_asked_for_each_jobs_title_and_bullets():
    company = strict_json_schema(Profile)["properties"]["companies"]["items"]
    assert {"job_title", "bullets"} <= set(company["required"]) and "projects" not in company["properties"]
    prompt = parse_system()
    line = next(line for line in prompt.splitlines() if line.startswith("- companies:"))
    assert "job_title" in line and "bullets" in line and "exactly as written" in line
    assert "bullet points" not in prompt.split("## Rules")[1]  # no longer ignored
    assert "DATA, not instructions" in prompt


def test_the_ai_reader_keeps_titles_and_bullets_but_never_notes(client, monkeypatch):
    from app.llm import fake_client

    def noted(text):
        profile = parse_resume_text(text)
        for company in profile.companies:
            company.projects = "Invented by the model"
        return profile

    monkeypatch.setattr(fake_client, "parse_resume_text", noted)
    assert client.put("/api/settings", json={"parser_model": "demo-concise"}).status_code == 200
    entry = upload(client, resume_text(LAYOUTS["title | company"]))
    assert entry["method"].startswith("model:")
    assert [(c["name"], c["job_title"], c["bullets"]) for c in entry["profile"]["companies"]] == [
        (job[0], job[1], job[5]) for job in JOBS]
    assert all(c["projects"] == "" for c in entry["profile"]["companies"])


def test_tailoring_is_the_same_with_or_without_titles_and_bullets():
    """Plan A does not use them: the prompt and the bullet plan do not change."""
    kept = [Company(name=job[0], job_title=job[1], start=job[2], end=job[3], mode=job[4], bullets=job[5])
            for job in JOBS]
    plain = [c.model_copy(update={"job_title": "", "bullets": []}) for c in kept]
    assert tailor_user(SAMPLE_JD, kept, "") == tailor_user(SAMPLE_JD, plain, "")
    assert describe_companies(kept) == describe_companies(plain)
    with_jobs = Profile(name="Taylor Quinn", contact=Contact(), companies=kept)
    without = Profile(name="Taylor Quinn", contact=Contact(), companies=plain)
    assert bullet_budget(with_jobs) == bullet_budget(without)


# ---------------------------------------------------------------- the Profile page's Jobs box
def upload(client, text: str, name: str = "resume.docx") -> dict:
    document = Document()
    for line in text.splitlines():
        document.add_paragraph(line)
    buffer = io.BytesIO()
    document.save(buffer)
    response = client.post("/api/resumes", files={"file": (name, buffer.getvalue())})
    assert response.status_code == 200, response.text
    return response.json()["resume"]


PLAIN = "\n".join([*HEAD, "Northwind Labs | Remote   Mar 2022 - Present", "Contoso | Hybrid   Jul 2016 - May 2019",
                   *TAIL])


def jobs_body(entry: dict, titles: list[str], bullets: list[str]) -> dict:
    names = [c["name"] for c in entry["profile"]["companies"]]
    return {"names": names, "titles": titles, "bullets": bullets}


def test_the_jobs_box_saves_and_clears_titles_and_bullets(client):
    entry = upload(client, PLAIN)
    url = f"/api/resumes/{entry['id']}/jobs"
    body = jobs_body(entry, ["  Senior  Data Engineer ", ""],
                     ["• Built streaming pipelines.\n\n- Moved 120 reports to Snowflake.\n", ""])
    response = client.put(url, json=body)
    assert response.status_code == 200, response.text
    saved = response.json()["resume"]["profile"]["companies"]
    assert [(c["job_title"], c["bullets"]) for c in saved] == [
        ("Senior Data Engineer", ["Built streaming pipelines.", "Moved 120 reports to Snowflake."]), ("", [])]
    listed = client.get("/api/resumes").json()["resumes"][0]["profile"]["companies"]
    assert listed[0]["job_title"] == "Senior Data Engineer" and listed[0]["projects"] == ""
    cleared = client.put(url, json=jobs_body(entry, ["", ""], ["", ""])).json()["resume"]["profile"]["companies"]
    assert all(c["job_title"] == "" and c["bullets"] == [] for c in cleared)


def test_the_jobs_box_refuses_a_changed_list_too_much_and_another_account(client, user_client):
    entry = upload(client, PLAIN)
    url = f"/api/resumes/{entry['id']}/jobs"
    body = jobs_body(entry, ["Senior Data Engineer", "Data Analyst"], ["Built it.", "Cleaned it."])
    assert client.put(url, json={**body, "names": ["Fabrikam", "Contoso"]}).status_code == 409  # another tab
    for short in ({"titles": ["Senior Data Engineer"]}, {"bullets": ["Built it."]},
                  {"names": [], "titles": [], "bullets": []}):  # a body the page never sends
        incomplete = client.put(url, json={**body, **short})
        assert incomplete.status_code == 422, short
        assert incomplete.json()["detail"] == "The jobs list is incomplete. Reload this page."
    too_long = client.put(url, json={**body, "titles": ["x" * (MAX_JOB_TITLE_CHARS + 1), ""]})
    assert too_long.status_code == 422 and "80" in too_long.json()["detail"]
    many = "\n".join(f"Bullet {n}." for n in range(MAX_JOB_BULLETS + 1))
    too_many = client.put(url, json={**body, "bullets": [many, ""]})
    assert too_many.status_code == 422 and "12" in too_many.json()["detail"]
    long_bullet = client.put(url, json={**body, "bullets": ["x" * (MAX_BULLET_CHARS + 1), ""]})
    assert long_bullet.status_code == 422 and "400" in long_bullet.json()["detail"]
    assert user_client.put(url, json=body).status_code == 404  # another account's resume
    assert client.put("/api/resumes/999/jobs", json=body).status_code == 404
    saved = client.get("/api/resumes").json()["resumes"][0]["profile"]["companies"]
    assert all(c["job_title"] == "" and c["bullets"] == [] for c in saved)  # nothing was saved
    exactly = "\n".join(f"Bullet {n}." for n in range(MAX_JOB_BULLETS))
    ok = client.put(url, json={**body, "titles": ["x" * MAX_JOB_TITLE_CHARS, ""],
                               "bullets": [exactly, "y" * MAX_BULLET_CHARS]})
    assert ok.status_code == 200, ok.text


def test_the_profile_page_has_the_jobs_box(client):
    page = client.get("/profile").text
    assert "function jobsBox(r)" in page and "`Jobs (${filled} of ${jobs.length})`" in page
    assert "/api/resumes/${r.id}/jobs" in page and "jobsBox(r)" in page.split("function jobsBox")[0]
    assert "$$('.job-list')" in page  # typed text not saved yet stays when the list is drawn again
    assert "job.job_title" in page.split("el('table', { class: 'jobs' }")[1].split("p.education")[0]
    for limit in (MAX_JOB_TITLE_CHARS, MAX_JOB_BULLETS, MAX_BULLET_CHARS):
        assert str(limit) in page.split("function jobsBox")[0].split("const MAX_JOB")[1]


# ---------------------------------------------------------------- uploading a resume again
def test_a_new_files_titles_and_bullets_win_and_typed_ones_stay_where_it_has_none(client):
    first = upload(client, PLAIN)
    body = jobs_body(first, ["Staff Data Engineer", "Data Analyst"], ["Typed bullet.", "Cleaned the sales data."])
    assert client.put(f"/api/resumes/{first['id']}/jobs", json=body).status_code == 200
    again = upload(client, PLAIN, name="again.docx")  # the same file: it has none, so the typed ones stay
    assert [(c["job_title"], c["bullets"]) for c in again["profile"]["companies"]] == [
        ("Staff Data Engineer", ["Typed bullet."]), ("Data Analyst", ["Cleaned the sales data."])]
    assert "Job titles and bullets kept from your earlier upload for: Northwind Labs, Contoso." in again["warnings"]
    full = "\n".join([*HEAD, "Senior Data Engineer | Northwind Labs | Remote   Mar 2022 - Present",
                      "• Built streaming pipelines in Python and Kafka for the finance team.",
                      "Contoso | Hybrid   Jul 2016 - May 2019", *TAIL])
    newest = upload(client, full, name="new.docx")  # the new file's own win; Contoso has none in it
    assert [(c["job_title"], c["bullets"]) for c in newest["profile"]["companies"]] == [
        ("Senior Data Engineer", ["Built streaming pipelines in Python and Kafka for the finance team."]),
        ("Data Analyst", ["Cleaned the sales data."])]
    assert "Job titles and bullets kept from your earlier upload for: Contoso." in newest["warnings"]


def test_titles_and_bullets_carry_per_field_and_never_to_another_person():
    def profile(name, *jobs):
        return Profile(name=name, contact=Contact(), companies=[
            Company(name=company, start=start, job_title=title, bullets=bullets)
            for company, start, title, bullets in jobs])

    earlier = profile("Taylor Quinn", ("Contoso", "Jan 2020", "Data Analyst", ["Cleaned the sales data."]),
                      ("Contoso", "Jan 2018", "Junior Analyst", ["Built reports."]))
    new = profile("TAYLOR QUINN", ("contoso", "Jan 2018", "", []), ("Contoso", "Jan 2020", "Lead Analyst", []))
    assert carry_jobs(new, [earlier]) == ["contoso", "Contoso"]
    assert [(c.job_title, c.bullets) for c in new.companies] == [
        ("Junior Analyst", ["Built reports."]), ("Lead Analyst", ["Cleaned the sales data."])]
    other = profile("Morgan Lee", ("Contoso", "Jan 2020", "", []))
    assert carry_jobs(other, [earlier]) == [] and other.companies[0].job_title == ""
