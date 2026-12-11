"""How the upload reads each job's title and bullets, in the layouts the review of Plan B found read wrong: Word lists
kept in the 'Normal' style, numbered and 'o' bullets, 'Tools:' notes, a description line over the marks, a wrap after
'U.S.', title, company and dates each on a line of their own, a title the rules do not know, a bullet that starts
with '>' or '*'. And what the upload does with them: the AI reader's are checked against the file, what did not fit
is said, and a file read the same way again keeps what the person typed in the Jobs box. Every person and employer
here is invented."""
import io

import pytest
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from app.parsing.heuristic import parse_resume_text
from app.parsing.resume_parser import checked_jobs, extract_text
from app.schemas import Company, Profile

HEAD = ["Taylor Quinn", "Austin, TX | taylor@example.com | (555) 010-2030", "", "EXPERIENCE"]
TAIL = ["", "EDUCATION", "Tailspin University", "B.S. in Computer Science, 2016"]


def jobs(*body: str) -> list[tuple[str, str, list[str]]]:
    return [(c.name, c.job_title, c.bullets) for c in parse_resume_text("\n".join([*HEAD, *body, *TAIL])).companies]


# ---------------------------------------------------------------- Word lists in the 'Normal' style
def numbered(paragraph, num_id: str = "1") -> None:
    """Numbering of the paragraph's own, as Google Docs and LibreOffice give a list in the 'Normal' style."""
    properties = paragraph._p.get_or_add_pPr()
    numbering, level, number = OxmlElement("w:numPr"), OxmlElement("w:ilvl"), OxmlElement("w:numId")
    level.set(qn("w:val"), "0")
    number.set(qn("w:val"), num_id)
    numbering.append(level)
    numbering.append(number)
    properties.append(numbering)


def test_a_word_list_in_the_normal_style_keeps_one_bullet_per_paragraph():
    document = Document()
    for line in [*HEAD[:2], "EXPERIENCE", "Senior Data Engineer | Northwind Labs | Mar 2022 - Present"]:
        document.add_paragraph(line)
    for bullet in ["Built data pipelines in Python and Airflow", "Cut cloud costs by 30 percent with Terraform."]:
        numbered(document.add_paragraph(bullet))
    numbered(document.add_paragraph("Moved 120 reports to Snowflake for finance"), num_id="0")  # numbering taken off
    for line in TAIL[1:]:
        document.add_paragraph(line)
    buffer = io.BytesIO()
    document.save(buffer)
    text = extract_text(buffer.getvalue(), "resume.docx")
    assert "• Built data pipelines" in text and "\nMoved 120 reports" in text
    assert parse_resume_text(text).companies[0].bullets == [
        "Built data pipelines in Python and Airflow", "Cut cloud costs by 30 percent with Terraform.",
        "Moved 120 reports to Snowflake for finance"]


def test_unmarked_bullets_without_full_stops_are_one_per_line():
    """A text file's bullets with no marks and no full stops, all about as long: a line that starts with a capital
    letter or a digit starts a bullet, unless the line before ends with a linking word, a comma or a hyphen."""
    assert jobs("Senior Data Engineer | Northwind Labs | Mar 2022 - Present",
                "Built data pipelines in Python and Airflow for the finance and the",
                "Billing teams",
                "Cut cloud costs by 30 percent with Terraform,",
                "Snowflake and dbt",
                "120 reports moved to Snowflake for finance") == [
        ("Northwind Labs", "Senior Data Engineer", [
            "Built data pipelines in Python and Airflow for the finance and the Billing teams",
            "Cut cloud costs by 30 percent with Terraform, Snowflake and dbt",
            "120 reports moved to Snowflake for finance"])]


# ---------------------------------------------------------------- marks, numbers and notes
def test_numbered_and_o_bullets_are_marks():
    assert jobs("Senior Data Engineer | Northwind Labs | Mar 2022 - Present", "1. Built streaming pipelines in Python",
                "2) Cut costs by 30%", "Software Engineer | Bluefin Commerce | Jun 2019 - Feb 2022",
                "* Built pipelines", "o Cut costs by 30%", "o Moved reports") == [
        ("Northwind Labs", "Senior Data Engineer", ["Built streaming pipelines in Python", "Cut costs by 30%"]),
        ("Bluefin Commerce", "Software Engineer", ["Built pipelines", "Cut costs by 30%", "Moved reports"])]


@pytest.mark.parametrize("note", ["Tools: Python, Kafka, Airflow", "Environment: Java, Spring, AWS",
                                  "Reason for leaving: company closed", "Tech Stack: Go, Postgres"])
def test_a_label_line_after_the_bullets_is_no_bullet(note):
    for last in ("Cut costs by 30%", "Cut costs by 30%."):
        assert jobs("Senior Data Engineer | Northwind Labs | Mar 2022 - Present", "• Built pipelines", f"• {last}",
                    note, "Software Engineer | Bluefin Commerce | Jun 2019 - Feb 2022", "• Wrote services") == [
            ("Northwind Labs", "Senior Data Engineer", ["Built pipelines", last]),
            ("Bluefin Commerce", "Software Engineer", ["Wrote services"])]


def test_in_a_marked_list_a_wrap_after_a_short_form_goes_on_and_a_line_over_the_marks_is_no_bullet():
    assert jobs("Senior Data Engineer | Northwind Labs | Mar 2022 - Present",
                "Fintech startup serving two million users.",
                "• Led the move of billing to AWS for the U.S.", "  and Canada teams, saving 2 days a month",
                "• Built the pipelines for Contoso Inc.", "Northwind and Bluefin used them daily",
                "• Cut costs by 30%") == [
        ("Northwind Labs", "Senior Data Engineer", [
            "Led the move of billing to AWS for the U.S. and Canada teams, saving 2 days a month",
            "Built the pipelines for Contoso Inc. Northwind and Bluefin used them daily", "Cut costs by 30%"])]


def test_a_bullets_own_greater_than_or_star_stays():
    """'>' and '*' are marks only with a space after them; the mark is taken off once, by the reader, never again
    when a saved profile is loaded."""
    assert jobs("Senior Data Engineer | Northwind Labs | Mar 2022 - Present", "• >99.9% uptime for the billing API",
                "*Nix servers kept patched", "* Cut costs by 30%") == [
        ("Northwind Labs", "Senior Data Engineer",
         [">99.9% uptime for the billing API *Nix servers kept patched", "Cut costs by 30%"])]
    company = Company(name="Northwind Labs", bullets=[">99.9% uptime for the billing API", "*Nix servers kept patched"])
    again = Profile.model_validate({"name": "Taylor Quinn", "contact": {}, "companies": [company.model_dump()]})
    assert again.companies[0].bullets == company.bullets == [">99.9% uptime for the billing API",
                                                             "*Nix servers kept patched"]


# ---------------------------------------------------------------- titles
def test_title_company_and_dates_each_on_their_own_line():
    assert jobs("Senior Data Engineer", "Northwind Labs", "Mar 2022 - Present", "• Built streaming pipelines",
                "Software Engineer", "Bluefin Commerce", "Jun 2019 - Feb 2022", "• Wrote services") == [
        ("Northwind Labs", "Senior Data Engineer", ["Built streaming pipelines"]),
        ("Bluefin Commerce", "Software Engineer", ["Wrote services"])]


def test_a_title_the_rules_do_not_know_over_its_bullets_is_the_title():
    """A company alone on its dated line over a title the rules do not know ('Scrum Master'): the title, whatever the
    number of jobs; a title with its town after a comma gives the town to the job."""
    assert jobs("Northwind Labs   Mar 2022 - Present", "Scrum Master", "• Ran sprints") == [
        ("Northwind Labs", "Scrum Master", ["Ran sprints"])]
    assert jobs("Northwind Labs   Mar 2022 - Present", "Scrum Master", "• Ran the sprints",
                "Bluefin Commerce   Jun 2019 - Feb 2022", "Barista", "• Made coffee") == [
        ("Northwind Labs", "Scrum Master", ["Ran the sprints"]), ("Bluefin Commerce", "Barista", ["Made coffee"])]
    company = parse_resume_text("\n".join([*HEAD, "Northwind Labs   Mar 2022 - Present",
                                           "Senior Data Engineer, Austin, TX", "• Built streaming pipelines",
                                           *TAIL])).companies[0]
    assert (company.job_title, company.location, company.bullets) == (
        "Senior Data Engineer", "Austin, TX", ["Built streaming pipelines"])


def test_a_sentence_under_a_company_is_still_a_bullet():
    assert jobs("Northwind Labs   Mar 2022 - Present", "Ran the sprints for two teams", "Cut costs by 30%") == [
        ("Northwind Labs", "", ["Ran the sprints for two teams", "Cut costs by 30%"])]


# ---------------------------------------------------------------- the AI reader's answer is checked
def test_the_ai_readers_titles_and_bullets_must_be_in_the_text():
    text = "\n".join([*HEAD, "Senior Data Engineer | Northwind Labs | Mar 2022 - Present",
                      "• Built streaming pipelines in Python and Kafka for the finance", "  team’s close.",
                      "• Cut costs by 30%", "Software Engineer | Bluefin Commerce | Jun 2019 - Feb 2022",
                      "• Wrote services", *TAIL])
    answer = Profile(name="Taylor Quinn", contact={}, companies=[
        Company(name="Northwind Labs", job_title="Senior Data Engineer",
                bullets=["Built streaming pipelines in Python and Kafka for the finance team's close.",
                         "Cut costs by 45%"]),
        Company(name="BLUEFIN COMMERCE", job_title="Software  Engineer", bullets=["wrote services"]),
    ])
    assert checked_jobs(answer, text) == ["Northwind Labs"]
    assert answer.companies[0].bullets == [  # the rules' bullets for that job
        "Built streaming pipelines in Python and Kafka for the finance team’s close.", "Cut costs by 30%"]
    assert answer.companies[1].bullets == ["wrote services"]  # in the text, in any case and spacing
    invented = Profile(name="Taylor Quinn", contact={}, companies=[
        Company(name="Contoso", job_title="Staff Engineer", bullets=["Led everything"])])
    assert checked_jobs(invented, text) == ["Contoso"]
    assert (invented.companies[0].job_title, invented.companies[0].bullets) == ("", [])


def test_the_ai_reader_has_its_answer_checked_on_upload(client, monkeypatch):
    from app.llm import fake_client

    def tidied(text):
        profile = parse_resume_text(text)
        profile.companies[0].bullets = ["• Cut costs by 45%", "Built pipelines"]
        return profile

    monkeypatch.setattr(fake_client, "parse_resume_text", tidied)
    assert client.put("/api/settings", json={"parser_model": "demo-concise"}).status_code == 200
    entry = upload(client, "\n".join([*HEAD, "Senior Data Engineer | Northwind Labs | Mar 2022 - Present",
                                      "• Built pipelines", "• Cut costs by 30%", *TAIL]))
    assert entry["profile"]["companies"][0]["bullets"] == ["Built pipelines", "Cut costs by 30%"]
    assert any("not in the resume text for: Northwind Labs" in note for note in entry["warnings"])


def test_the_ai_reader_prompt_reads_numbers_and_sentences():
    from app.prompts import parse_system

    prompt = parse_system()
    assert "without its bullet mark or number" in prompt
    assert "give each sentence as one bullet" in prompt and '"Tools: ..."' in prompt


# ---------------------------------------------------------------- the upload
def upload(client, text: str, name: str = "resume.docx") -> dict:
    document = Document()
    for line in text.splitlines():
        document.add_paragraph(line)
    buffer = io.BytesIO()
    document.save(buffer)
    response = client.post("/api/resumes", files={"file": (name, buffer.getvalue())})
    assert response.status_code == 200, response.text
    return response.json()["resume"]


def test_the_upload_says_which_bullets_did_not_fit(client, user_client):
    text = "\n".join([*HEAD, "Senior Data Engineer | Northwind Labs | Mar 2022 - Present",
                      "• " + "word " * 99 + "end", *[f"• Bullet {n}" for n in range(14)], *TAIL])
    note = "Northwind Labs: kept 12 of 15 bullets; 1 bullet was shortened. Check the Jobs box."
    assert note in upload(client, text)["warnings"]
    assert note in upload(user_client, text)["warnings"]  # every account sees it
    fits = "\n".join([*HEAD, "Senior Data Engineer | Northwind Labs | Mar 2022 - Present", "• Built it", *TAIL])
    assert not [w for w in upload(client, fits)["warnings"] if "Check the Jobs box" in w]


JOB = "Senior Data Engineer | Northwind Labs | Mar 2022 - Present"


def test_the_same_file_again_keeps_what_was_typed_in_the_jobs_box(client, user_client):
    for account in (client, user_client):
        first = upload(account, "\n".join([*HEAD, JOB, "• Built pipelines Cut costs", *TAIL]))
        url = f"/api/resumes/{first['id']}/jobs"
        typed = {"names": ["Northwind Labs"], "titles": ["Senior Data Engineer"],
                 "bullets": ["Built pipelines\nCut costs"]}
        assert account.put(url, json=typed).status_code == 200
        again = upload(account, "\n".join([*HEAD, JOB, "• Built pipelines Cut costs", *TAIL]), name="again.docx")
        company = again["profile"]["companies"][0]
        assert company["bullets"] == ["Built pipelines", "Cut costs"]  # the typed fix stays
        assert "Job titles and bullets kept from your earlier upload for: Northwind Labs." in again["warnings"]
        newer = upload(account, "\n".join([*HEAD, JOB, "• Built pipelines", "• Cut costs by 30%", *TAIL]),
                       name="new.docx")
        assert newer["profile"]["companies"][0]["bullets"] == ["Built pipelines", "Cut costs by 30%"]
        assert ("Your new file changed the job titles or bullets you typed for: Northwind Labs. Check the Jobs box."
                in newer["warnings"])
        newest = upload(account, "\n".join([*HEAD, JOB, "• Built pipelines", "• Cut costs by 30%", *TAIL]),
                        name="newest.docx")  # nothing typed since: no note
        assert not [w for w in newest["warnings"] if "you typed" in w or "kept from" in w]


def test_the_jobs_box_page_takes_the_mark_off_before_counting(client):
    page = client.get("/profile").text
    lines = page.split("const bulletLines")[1].split("\n")[0]
    assert "replace(LIST_MARK, '')" in lines
    assert "const LIST_MARK = /^(?:[•·▪◦‣●○■□◆◇♦❖➢➤►▸✓✔\\uf0b7\\uf0a7]+|[-–—*>]+(?=\\s))\\s*/;" in page
