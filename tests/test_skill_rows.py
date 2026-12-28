"""A fuller Skills section (prompt v43): 3 rows that each fill one full line, about 24 skills. The job post's most
important skills come first, then the related tools, platforms and methods that the work at each job needs. Code keeps
each row to one line as the PDF draws it (the label with its colon, the labels' column or in line, the paper, the size
it is printed at), keeps a posting term cut for room in the room left on its line or moves it to another row in place
of related tools, keeps a related tool no bullet shows, and still leaves out qualities, soft skills, whole fields and
certifications; the notes name what it left out or moved, after the rewrite pass too. Since prompt v44 the items are
short names and, for work built in code, the first row is "Languages": a long phrase from the post ("Voice Agent
Evaluation") leaves the skills when a bullet shows it, else it goes last in its row, and code puts the Languages row
first, or makes one from the items that are only language names ('Python', 'C/C++'), which then takes their main
frameworks from a row too long for its line while it has room (never for work not built in code: a marketing analyst's
SQL stays with its tools). Every person, employer and product here is invented."""
import asyncio
import io
from pathlib import Path

import pytest
from pypdf import PdfReader

from app.llm.base import LLMClient
from app.llm.fake_client import FakeClient, languages_row
from app.pipeline import rules, validate
from app.pipeline.fit import styles
from app.pipeline.languages import codes, frameworks_of, only_language
from app.pipeline.page_fit import _PLAN_SKILLS, design_style
from app.pipeline.tailor import first_draft_notes, run_checks, run_tailor
from app.prompts import PROMPT_VERSION, tailor_system
from app.render import pdf
from app.schemas import (
    Company,
    Contact,
    Education,
    FitStyle,
    JDAnalysis,
    Profile,
    Resume,
    ResumeExperience,
    SkillGroup,
    TailorResult,
)


def person(jobs: int = 3) -> Profile:
    companies = [Company(name="Northwind Labs", start="Mar 2022", end="Present", mode="Remote"),
                 Company(name="Bluefin Commerce", start="Jun 2019", end="Feb 2022", mode="Hybrid",
                         location="Austin, TX"),
                 Company(name="Contoso", start="Jul 2016", end="May 2019", mode="Onsite")]
    return Profile(name="Taylor Quinn",
                   contact=Contact(email="taylor@example.com", phone="(555) 010-4477", location="Austin, TX"),
                   companies=companies[:jobs],
                   education=[Education(school="Tailspin University", degree="B.S.", field="Computer Science",
                                        end="2016")])


def posting(must=(), nice=(), keywords=()) -> JDAnalysis:
    return JDAnalysis(target_role="Senior Python Engineer", seniority="Senior", domain="E-commerce",
                      must_have_skills=list(must), nice_to_have_skills=list(nice), keywords=list(keywords))


SUMMARY = ("Senior Python Engineer with 9+ years of experience across retail and logistics platforms. At Northwind "
           "Labs, build the order service behind checkout for 4.6K merchants.")
BULLETS = [
    [("Build the FastAPI order service in Python on PostgreSQL for 4.6K merchants, cutting failed checkouts from "
      "41 to 28 a week."),
     "Move nightly stock loads to Amazon DynamoDB streams, so merchants see stock changes within 2 minutes."],
    [("Built the partner webhook ingestion service in Go with idempotent retries, cutting lost partner orders "
      "from 63 to 51 a month.")],
    ["Wrote the Java pricing jobs behind weekly promotions for 613 stores, replacing hand-edited price sheets."],
]


def resume_with(skills: list[SkillGroup], profile: Profile | None = None) -> Resume:
    profile = profile or person()
    return Resume(profile=profile, headline="Senior Python Engineer", summary=SUMMARY, skills=skills,
                  experience=[ResumeExperience(company_index=i, job_title="Senior Python Engineer",
                                               bullets=list(BULLETS[i])) for i in range(len(profile.companies))])


def listed(resume: Resume) -> list[list[str]]:
    return [list(group.skills) for group in resume.skills]


# The rows that fill or overflow a line here were written for the lines of layout 3: the tests that need them lay new
# runs out in it (the layout_three fixture); the rows are measured and cut the same way in the new design.
def drawn_rows(resume: Resume, style: FitStyle) -> list[int]:
    """Each skills row's lines as the PDF draws them: the lines after the SKILLS heading up to the next heading (the
    new design prints Skills last), where a row starts at each line that opens with its label (SemiBold, or EB
    Garamond Bold in the new design)."""
    sheet = pdf.resume_sheet(resume, style)
    lines: list[tuple[int, float, str]] = []  # (page, y, the weight of the line's first text)
    page, inside = 1, False
    for note in sheet._notes:
        if note[0] == "page":
            page += 1
        if note[0] != "text":
            continue
        first_text, (weight, _color, _tracking), _width = note[1][0]
        if first_text in ("SKILLS", "EXPERIENCE", "PROFESSIONAL EXPERIENCE", "EDUCATION AND CERTIFICATIONS"):
            inside = first_text == "SKILLS"
            continue
        if inside and (page, note[3]) not in {(p, y) for p, y, _w in lines}:
            lines.append((page, note[3], weight))
    rows: list[int] = []
    for _page, _y, weight in lines:
        if weight in (pdf.SEMIBOLD, pdf.G_BOLD):
            rows.append(1)
        else:
            rows[-1] += 1
    return rows


def pdf_skill_lines(resume: Resume, style: FitStyle) -> list[str]:
    """The text lines a PDF reader finds after the SKILLS heading, up to the EXPERIENCE heading or the end (the new
    design prints Skills last)."""
    reader = PdfReader(io.BytesIO(pdf.render_resume_pdf(resume, style)[0]))
    text = "\n".join(page.extract_text() for page in reader.pages)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    end = lines.index("EXPERIENCE") if "EXPERIENCE" in lines[lines.index("SKILLS"):] else len(lines)
    return [line for line in lines[lines.index("SKILLS") + 1:end] if line]


# ------------------------------------------------------------------ the prompt
def test_the_prompt_asks_for_three_full_rows_of_about_24_skills():
    text = tailor_system("estimate")
    assert ("SKILLS: exactly 3 groups (rows), each filled to one full line: about 8 items a row, 21-27 in total "
            "(shorter names fit more; the app keeps each row to one line).") in text
    assert ("Order the groups, and the items in each, by relevance to the JD: first the JD's most important skills "
            "(its must-have skills, then its nice-to-have skills and keywords), in the JD's spelling; then the related "
            "tools, platforms and methods that the work in the candidate's bullets needs (for example \"Pydantic\" "
            "and \"SQLAlchemy\" next to FastAPI services, \"Airflow\" next to data pipelines), in common use during "
            "those jobs' dates. No unrelated or trendy filler, no soft skills, no proficiency ratings. Write tools "
            "with their official names, as their makers write them (PostgreSQL, pytest, GitHub Actions, "
            "Node.js).") in text
    # the rest of the rule stays word for word
    assert ('never a quality or outcome such as "High-Quality Code" or "Scalable and Maintainable Applications", even '
            "when the JD requires it; show those qualities in the bullets instead.") in text
    assert ('never as a phrase from the JD ("advanced SQL statements", "AWS-hosted systems", "AI tools like Copilot, '
            'Cursor, or Claude Code")') in text
    assert ('Never list a certification or license as a skill ("AWS Certified Developer", "PMP"): certifications have '
            "their own section.") in text
    # no longer only what a bullet shows, in the rule or in the check before answering
    assert "never an item no bullet supports" not in text and "12-18 items" not in text
    assert "the skills hold only what the bullets or the summary show" not in text
    assert ("and that the skills fill 3 rows of about 8 short names, the Languages row first for work built in code: "
            "the JD's most important skills first, then the related tools the work in the bullets needs.") in text
    assert "a must-have listed only in SKILLS does not count" in text  # unchanged: a listed skill is not shown
    assert PROMPT_VERSION == "v57"


def test_the_prompt_asks_for_a_languages_row_first_and_short_names():
    """Prompt v44: for work built in code the first row is 'Languages' (the work's languages, then their frameworks);
    work not built in code has none, and its required language ('SQL') stays with its tools, as BULLETS names no
    language for it but that one; every item a short name of 1-3 words, never a phrase that describes work (the
    bullets show those), and the other groups named plainly; the rest of the rule stays as it was."""
    text = tailor_system("estimate")
    assert ("SKILLS: exactly 3 groups (rows), each filled to one full line: about 8 items a row, 21-27 in total "
            "(shorter names fit more; the app keeps each row to one line). For work built in code, the first row is "
            "\"Languages\": the programming and query languages the work uses (the JD's first) and their main "
            "frameworks and libraries (for example \"Python, SQL, TypeScript, FastAPI, Pydantic, pandas\"). Work not "
            "built in code (nursing, sales, marketing) has no Languages row: a language the JD requires (\"SQL\") goes "
            "in the group of its tools. Each item is a short name of one to three words, the way people list skills "
            "on a resume: a language, framework, library, tool, platform or method (Python, FastAPI, OpenAI, "
            "LangGraph, PostgreSQL, RAG); a product keeps its full official name (\"Google Kubernetes Engine\"). Never "
            "a phrase that describes work or a concept from the JD (\"Voice Agent Evaluation\", \"AI System "
            "Evaluation\", \"LLM Tool Use\"): the bullets show those (see ATS WORDING), so list the tools that work "
            "uses, or its short keyword (\"LLM Evals\"). Name the other groups plainly (\"Cloud and Data\", "
            "\"Practices\"). Order the groups, and the items in each, by relevance to the JD: first the JD's most "
            "important skills") in text
    assert "The first row is \"Languages\"" not in text  # never for every post: a nurse's resume has no language
    assert ("Work that is not built in code (nursing, sales, marketing) names no language, unless one of the post's "
            "required skills is a language on its own (then that one).") in text  # BULLETS, which SKILLS now follows
    assert "Group names are plain" not in text
    assert ("Every item is something a person uses or does: a language, tool, platform or method (for example "
            "Test-Driven Development, Pair Programming)") in text  # the rest of the rule word for word
    assert "ATS WORDING: an ATS matches words, not meaning." in text  # the rule it points to
    assert PROMPT_VERSION == "v57"


def test_the_readme_says_the_posts_skills_come_first_in_each_row():
    """The README tells the owner what code does: in each row the posting's most important skills come first, then
    the related tools; never that every row starts with them (a Languages row leads though it may hold no posting
    term: test_a_languages_row_goes_first)."""
    text = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert "Each skills row starts with the job description's most important skills" not in text
    assert ("In each skills row, the job description's most important skills come first. Then come the related tools, "
            "platforms and methods that your work needs") in text


# ------------------------------------------------------------------ what stays, and in what order
def test_a_related_tool_no_bullet_shows_stays_after_the_posts_terms_and_the_shown_ones():
    resume = resume_with([SkillGroup(category="Languages and Frameworks",
                                     skills=["SQLAlchemy", "FastAPI", "Pydantic", "Docker", "Python", "PostgreSQL"])])
    notes = rules.shape_skills(resume, posting(must=["Python"], nice=["PostgreSQL"], keywords=["Docker"]))
    # the must-have, the nice-to-have and the keyword (shown or not), then what a bullet shows (FastAPI), then the
    # related tools no bullet shows, in the model's order
    assert listed(resume) == [["Python", "PostgreSQL", "Docker", "FastAPI", "SQLAlchemy", "Pydantic"]]
    assert notes == []


def test_a_row_of_related_tools_comes_last():
    resume = resume_with([SkillGroup(category="Data", skills=["Celery", "Pydantic"]),
                          SkillGroup(category="Cloud", skills=["Amazon S3", "Amazon DynamoDB"]),
                          SkillGroup(category="Languages", skills=["Go", "Python"])])
    assert rules.shape_skills(resume, posting(must=["Python"])) == []
    # the row with the must-have, then the one a bullet shows (DynamoDB), then the row no bullet shows
    assert [group.category for group in resume.skills] == ["Languages", "Cloud", "Data"]
    assert listed(resume) == [["Python", "Go"], ["Amazon DynamoDB", "Amazon S3"], ["Celery", "Pydantic"]]


def test_qualities_soft_skills_and_whole_fields_still_go_unless_asked_for_or_shown():
    resume = resume_with([SkillGroup(category="Practices", skills=[
        "High-Quality Code", "Communication", "Teamwork", "Python", "Engineering", "Accounting", "Pydantic",
        "Scalable Systems", "Marketing", "Leadership", "Collaboration", "Stakeholder Management"])])
    notes = rules.shape_skills(resume, posting(must=["Python"], keywords=["Collaboration"]))
    # the post asks for Collaboration: it stays; a related tool stays after the shown ones (and Python, only a
    # language, makes the Languages row at the top, prompt v44)
    assert listed(resume) == [["Python"], ["Collaboration", "Pydantic"]]
    assert notes == [("Skills: left out qualities, soft skills and fields that no bullet shows: High-Quality Code, "
                      "Communication, Teamwork, Engineering, Accounting, Scalable Systems, Marketing, Leadership "
                      "and 1 more.")]
    resume.experience[0].bullets[1] = ("Coach 9 engineers in weekly leadership reviews of the order service, cutting "
                                       "review rounds from 4 to 2.")
    resume.skills = [SkillGroup(category="Practices", skills=["Leadership", "Pydantic", "Python"])]
    assert rules.shape_skills(resume, posting(must=["Python"])) == []
    assert listed(resume) == [["Python"], ["Leadership", "Pydantic"]]  # a bullet shows it: it stays, as before


def test_a_fourth_row_joins_the_third_the_posts_terms_first():
    resume = resume_with([SkillGroup(category="Languages", skills=["Python", "Go"]),
                          SkillGroup(category="Data", skills=["PostgreSQL", "Amazon DynamoDB"]),
                          SkillGroup(category="Frameworks", skills=["Celery", "FastAPI", "Docker"]),
                          SkillGroup(category="Cloud", skills=["Amazon S3", "Kafka", "Go"])])
    notes = rules.shape_skills(resume, posting(must=["Python"], nice=["PostgreSQL"], keywords=["Docker", "Kafka"]))
    assert [group.category for group in resume.skills] == ["Languages", "Data", "Frameworks"]
    # the 4th row's keyword goes before the 3rd row's shown and related items, its related tool after them, and
    # 'Go' is listed once
    assert listed(resume) == [["Python", "Go"], ["PostgreSQL", "Amazon DynamoDB"],
                              ["Docker", "Kafka", "FastAPI", "Celery", "Amazon S3"]]
    assert notes == []


def test_the_list_holds_at_most_27_items_the_least_relevant_going_first():
    rows = {"Languages": ["Go", "Rust", "Java", "Ruby", "Perl", "Bash", "Lua", "Dart", "Elm", "PHP", "SQL", "Zig"],
            "Cloud and Data": ["AWS", "GCP", "Helm", "Kafka", "Redis", "Flink", "Spark", "Hive", "Solr", "etcd",
                               "Trino", "Druid"],
            "Practices": ["dbt", "Jest", "Vite", "Yarn", "npm", "Git", "Make", "Nix", "gRPC", "REST", "YAML", "JSON"]}
    resume = resume_with([SkillGroup(category=name, skills=list(items)) for name, items in rows.items()])
    resume.summary = "Senior Python Engineer with 9+ years of experience. " + ", ".join(rows["Cloud and Data"]) + "."
    notes = rules.shape_skills(resume, posting(must=rows["Languages"]))
    # the must-haves and the shown items stay; the related tools go first, from the end of their row
    assert listed(resume) == [rows["Languages"], rows["Cloud and Data"], rows["Practices"][:3]]
    assert notes == ["Skills: kept 27 items, so left out JSON, YAML, REST, gRPC, Nix, Make, Git, npm and 1 more."]

    resume = resume_with([SkillGroup(category=name, skills=list(items)) for name, items in rows.items()])
    for exp in resume.experience:  # no bullet shows any of them
        exp.bullets = ["Cut failed checkouts from 41 to 28 a week for 4.6K merchants on the order service."]
    notes = rules.shape_skills(resume, posting())
    # all of one kind: the longest row gives first, the later one on a tie, so the rows stay as full as they can
    assert listed(resume) == [items[:9] for items in rows.values()]
    assert notes == ["Skills: kept 27 items, so left out JSON, Druid, Zig, YAML, Trino, SQL, REST, etcd and 1 more."]
    assert pdf.skills_row_lines(resume.skills, design_style("Letter")) == [1, 1, 1]  # the cap, not the line, cut them


# ------------------------------------------------------------------ each row on one line, as the PDF draws it
CLOUD = ["AWS Lambda", "Amazon SQS", "Amazon DynamoDB", "Amazon EventBridge", "AWS Step Functions", "Amazon CloudWatch",
         "AWS Glue", "Amazon Athena", "Amazon Redshift", "AWS Fargate", "Amazon ECS", "Amazon Kinesis"]
MORE_CLOUD = CLOUD + ["Amazon Aurora", "Amazon ElastiCache", "AWS CloudFormation", "AWS CodePipeline",
                      "Amazon Route 53", "AWS IAM", "Amazon VPC", "AWS KMS", "Amazon SNS", "AWS Batch", "Amazon EMR",
                      "AWS Secrets Manager"]
WIDE = "Cloud Infrastructure, Platform Engineering and Site Reliability"  # over 40% of the line: labels in line


@pytest.mark.parametrize("paper", ["Letter", "A4"])
@pytest.mark.parametrize("labels", [("Languages", "Cloud and Data", "Practices"), ("Languages", WIDE, "Practices")],
                         ids=["column", "in line"])
def test_a_row_too_long_for_one_line_loses_its_last_items(paper, labels):
    style = design_style(paper)
    rows = [["Python", "Go", "Java"], list(CLOUD), ["Code Review", "TDD", "CI/CD"]]
    resume = resume_with([SkillGroup(category=label, skills=list(items)) for label, items in zip(labels, rows)])
    notes = rules.shape_skills(resume, posting(must=["Python", "AWS Lambda"], keywords=["Amazon SQS"]), style)
    kept = resume.skills[1].skills
    # the post's terms, then what a bullet shows (DynamoDB), then the related tools: the last of them went
    assert kept == CLOUD[:len(kept)] and 2 <= len(kept) < len(CLOUD)
    assert notes == ["Skills: kept each row to one line, so left out " + ", ".join(CLOUD[len(kept):][:8])
                     + (f" and {len(CLOUD) - len(kept) - 8} more" if len(CLOUD) - len(kept) > 8 else "") + "."]
    assert listed(resume)[0::2] == [rows[0], rows[2]]  # rows that fit lose nothing
    assert drawn_rows(resume, style) == [1, 1, 1]
    lines = pdf_skill_lines(resume, style)
    assert [line.split(": ", 1)[0] for line in lines] == list(labels)  # one line each, the label with its colon
    resume.skills[1].skills = CLOUD[:len(kept) + 1]  # the most that fit: one more takes a second line
    assert drawn_rows(resume, style) == [1, 2, 1]


def test_the_in_line_step_and_a_smaller_size_are_measured_as_drawn():
    """The ladder's last step puts each label in line with its values; a smaller step fits more on a line."""
    ladder, counts = styles("Letter", 1), []
    order = ["Amazon DynamoDB"] + [item for item in MORE_CLOUD if item != "Amazon DynamoDB"]  # a bullet shows it
    for style in (ladder[0], ladder[3], ladder[-2], ladder[-1]):
        # a short label: in line, its values start well before the labels' column
        resume = resume_with([SkillGroup(category="Cloud", skills=list(MORE_CLOUD))])
        rules.shape_skills(resume, posting(), style)
        counts.append(len(resume.skills[0].skills))
        assert resume.skills[0].skills == order[:counts[-1]] and drawn_rows(resume, style) == [1]
        resume.skills[0].skills = order[:counts[-1] + 1]
        assert drawn_rows(resume, style) == [2]
    assert counts[0] < counts[1] < counts[2] < counts[3]  # smaller type, then the label in line, fit more
    assert ladder[-1].inline_skills and not ladder[-2].inline_skills


def test_a_row_keeps_its_first_item_even_when_it_alone_does_not_fit():
    label = "Platform " * 22 + "Engineering"  # about 200 characters: in line, and too long for one line on its own
    resume = resume_with([SkillGroup(category=label, skills=["Kubernetes", "Helm", "Argo CD"])])
    notes = rules.shape_skills(resume, posting())
    assert listed(resume) == [["Kubernetes"]]
    assert notes == ["Skills: kept each row to one line, so left out Helm, Argo CD."]


def test_the_labels_colon_takes_room_in_the_measure(layout_three):
    """In line, the label's colon takes room on the first line too: here it leaves room for 2 of these items, where
    the label without it would leave room for 3."""
    style, items = design_style("Letter"), MORE_CLOUD[9:]
    sheet = pdf.resume_sheet(resume_with([]), style)

    def lines(label: str, count: int) -> int:
        runs = [pdf.Run(label, weight=pdf.SEMIBOLD), pdf.Run(" " + ", ".join(items[:count]))]
        return len(sheet.wrap(runs, sheet.width, sheet.size))

    assert lines(f"{WIDE}:", 2) == 1 and lines(f"{WIDE}:", 3) == 2 and lines(WIDE, 3) == 1  # the colon decides
    resume = resume_with([SkillGroup(category=WIDE, skills=list(items))])
    assert rules.shape_skills(resume, posting(), style) == [
        "Skills: kept each row to one line, so left out " + ", ".join(items[2:10]) + f" and {len(items) - 10} more."]
    assert listed(resume) == [items[:2]] and drawn_rows(resume, style) == [1]


@pytest.mark.parametrize("style", [design_style("Letter"), design_style("A4"), styles("Letter", 1)[-1],
                                   styles("A4", 1)[-2], styles("Letter", 1)[2]],
                         ids=["Letter", "A4", "Letter in line", "A4 compact", "Letter 9.05 pt"])
def test_the_measure_is_how_the_pdf_draws_the_rows(style):
    cases = [
        [SkillGroup(category="Languages", skills=["Python", "Go"]),
         SkillGroup(category="Cloud and Data", skills=CLOUD),
         SkillGroup(category="Practices", skills=CLOUD * 3)],
        [SkillGroup(category=WIDE, skills=CLOUD), SkillGroup(category="Languages", skills=["Python"])],
        [SkillGroup(category=WIDE, skills=MORE_CLOUD[9:12])],  # on Letter, the label's colon takes it to 2 lines
        [SkillGroup(category="Data", skills=["Amazon Kinesis Data Firehose/Kinesis Data Analytics/Amazon MSK" * 3]),
         SkillGroup(category="Links", skills=["northwind" * 30, "Go"])],  # a run longer than a line: split by letters
        [SkillGroup(category="Languages", skills=["Python"] * 40), SkillGroup(category="Tools", skills=["dbt"])],
    ]
    for groups in cases:
        assert pdf.skills_row_lines(groups, style) == drawn_rows(resume_with(groups), style)
    assert pdf.skills_row_lines(_PLAN_SKILLS, design_style("Letter")) == [1, 1, 1]  # the page plan's rows: one line


def test_the_one_line_search_is_linear_in_the_rows_length(monkeypatch):
    """A crafted row of hundreds of long items and a label of 200 characters: each row is wrapped whole once, then at
    most about two lines' worth of its items a few times, so four times the items cost about four times the work."""
    real, calls = pdf.text_width, []

    def counted(text, *args, **kwargs):
        calls.append(len(text))
        return real(text, *args, **kwargs)

    monkeypatch.setattr(pdf, "text_width", counted)

    def work(n: int) -> int:
        items = [f"Northwind Event Ingestion Pipeline Tool {i}" for i in range(n)]
        resume = resume_with([SkillGroup(category="Platform " * 22 + "Engineering", skills=items[: n // 2]),
                              SkillGroup(category="Data", skills=items[n // 2:])])
        resume.summary += " Runs " + ", ".join(items[n // 2:]) + "."  # shown: the whole row stays until it is measured
        calls.clear()
        rules.shape_skills(resume, posting(keywords=["Northwind Event Ingestion Pipeline Tool 7"]))
        assert len(resume.skills[0].skills) == 1 and len(resume.skills[1].skills) < 10  # one line's worth
        return sum(calls)

    small, large = work(250), work(1000)
    assert large < 5 * small


# ------------------------------------------------------------------ the format notes' aim
def skills_of(count: int) -> list[SkillGroup]:
    items = [f"Tool{i}" for i in range(count)]
    return [SkillGroup(category=name, skills=items[i::3]) for i, name in enumerate(("Languages", "Data", "Practices"))]


def skills_warnings(count: int, *args) -> list[str]:
    return [w for w in validate.ats_lint(resume_with(skills_of(count)), *args) if "skills listed" in w]


def test_the_lint_aims_for_about_24_skills_in_3_full_rows_from_v43():
    assert skills_warnings(17) == ["17 skills listed (aim for about 24 in 3 full rows)."]  # a new run
    for count in (18, 24, 27):
        assert skills_warnings(count, 1, "v43") == [] and skills_warnings(count, 2, "v44") == []
    assert skills_warnings(17, 1, "v43") == ["17 skills listed (aim for about 24 in 3 full rows)."]
    assert skills_warnings(28, 1, "v43") == ["28 skills listed (aim for about 24 in 3 full rows)."]
    # runs made with an older prompt keep its aim, so their notes stay as they were
    for count in (8, 16, 24):
        assert skills_warnings(count, 1, "v42") == []
    assert skills_warnings(25, 1, "v42") == ["25 skills listed (aim for 12-18 in at most 3 rows)."]
    assert skills_warnings(7, 1, "v38") == ["7 skills listed (aim for 12-18 in at most 3 rows)."]
    assert skills_warnings(24, 0, "v36") == [] and skills_warnings(10, 0, "v36") == [
        "10 skills listed (aim for roughly 24-32)."]
    # a version it cannot read is an older run's, even one of 5,000 digits (more than Python turns into a number)
    for version in ("", "draft", "v" + "9" * 5000):
        assert skills_warnings(7, 1, version) == ["7 skills listed (aim for 12-18 in at most 3 rows)."]


def test_the_checks_read_each_run_by_its_own_prompt():
    def checked(version: str) -> list[str]:
        result = TailorResult(requested_model="demo-concise", resume=resume_with(skills_of(16)),
                              analysis=posting(must=["Python"]), jd="Senior Python Engineer. Python, FastAPI.",
                              page_target=1, style=design_style("Letter"), metrics_mode="estimate", spelling="us",
                              prompt_version=version)
        run_checks(result, result.jd)
        return [w for w in result.ats_warnings if "skills listed" in w]

    assert checked("v43") == ["16 skills listed (aim for about 24 in 3 full rows)."]
    assert checked("v44") == checked(PROMPT_VERSION) == checked("v43")  # the current prompt keeps v43's aim
    assert checked("v42") == []  # saved before: its own aim


# ------------------------------------------------------------------ the demo model, end to end
PYTHON_POST = (
    "Senior Python Engineer at Bluefin Commerce (Remote, US). You will design and build Python services and REST APIs "
    "for the checkout platform. Requirements: 6+ years with Python, SQL and PostgreSQL; Docker and Kubernetes on AWS; "
    "CI/CD with Git; testing and code review. Nice to have: Kafka, Redis, Terraform, GraphQL. We work in Agile teams."
)
AI_POST = (
    "Senior AI Engineer at Contoso. Build LLM agents and retrieval (RAG) features in Python for the support assistant. "
    "Requirements: 5+ years of Python, Machine Learning in production, PyTorch, evaluation of LLM systems, AWS, "
    "Docker and SQL. Nice to have: Kubernetes, Airflow, Spark."
)


class Rows(LLMClient):
    """The demo model, keeping the bullet plan of each draft it is asked for; with `old`, the skills it wrote before
    prompt v43: only the post's own terms, 6 to a row."""

    def __init__(self, inner, old: bool = False):
        self.inner, self.old, self.budgets = inner, old, []

    async def generate_structured(self, **kwargs):
        result = await self.inner.generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output":
            self.budgets.append(kwargs["context"]["bullets"])
            analysis = result.data["jd_analysis"]
            terms = list(dict.fromkeys(analysis["must_have_skills"] + analysis["keywords"]))
            if self.old:
                result.data["sections"]["skills"] = [
                    {"category": name, "skills": terms[i:i + 6]}
                    for name, i in (("Core Skills", 0), ("Tools and Platforms", 6), ("Practices", 12))
                    if terms[i:i + 6]]
        return result


@pytest.mark.parametrize("model", ["demo-concise", "demo-detailed"])
@pytest.mark.parametrize("paper,spelling", [("Letter", "us"), ("A4", "eu")])
def test_a_demo_run_fills_3_rows_with_about_24_skills_and_keeps_its_page(router, db, registry, model, paper,
                                                                         spelling):
    db.set_settings({"paper_size": paper})
    profile = person()

    def run(old: bool):
        client = Rows(FakeClient(registry.get(model)), old)
        router.overrides[model] = client
        return client, asyncio.run(run_tailor(router, db, profile=profile, profile_id=None, jd=PYTHON_POST,
                                              model_id=model, save=False, spelling=spelling))

    client, result = run(old=False)
    assert result.status == "ok"
    rows, style = result.resume.skills, result.style
    assert len(rows) == 3 and 21 <= sum(len(group.skills) for group in rows) <= 27
    assert drawn_rows(result.resume, style) == [1, 1, 1]
    lines = pdf_skill_lines(result.resume, style)
    assert len(lines) == 3 and all(line.startswith(f"{group.category}: ") for line, group in zip(lines, rows))
    assert not [w for w in result.ats_warnings if "skills" in w]
    assert not any(note.startswith("Skills:") for note in result.notes)  # each row filled, nothing cut
    # the same page as with the old rows (3 rows of 6, one line each): the plan, the bullets, the pages and the
    # rewrite passes are the same
    old_client, old = run(old=True)
    assert drawn_rows(old.resume, old.style) == [1, 1, 1]
    assert client.budgets == old_client.budgets
    assert [exp.bullets for exp in result.resume.experience] == [exp.bullets for exp in old.resume.experience]
    assert (result.resume.summary, result.resume.headline, result.pages, result.retries, result.style) == (
        old.resume.summary, old.resume.headline, old.pages, old.retries, old.style)
    assert result.prompt_version == "v57"


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_the_demo_lists_the_posts_terms_then_related_tools(router, db, paper):
    db.set_settings({"paper_size": paper})
    result = asyncio.run(run_tailor(router, db, profile=person(), profile_id=None, jd=AI_POST,
                                    model_id="demo-concise", save=False))
    # it fills each row to one line on the run's own paper (A4 is narrower), so the app cuts nothing
    assert not any(note.startswith("Skills:") for note in result.notes)
    assert drawn_rows(result.resume, result.style) == [1, 1, 1]
    items = [item for group in result.resume.skills for item in group.skills]
    terms = [*result.analysis.must_have_skills, *result.analysis.nice_to_have_skills, *result.analysis.keywords]
    posts = [item for item in items if any(item.lower() == term.lower() for term in terms)]
    related = [item for item in items if item not in posts]
    # the Languages row first (prompt v44): the post's language and SQL lead it; the other must-haves lead the rows
    # after it
    first, *others = result.resume.skills
    must = [term for term in result.analysis.must_have_skills if term not in first.skills]
    assert first.category == "Languages" and first.skills[:2] == ["Python", "SQL"]
    assert [item for group in others for item in group.skills][:len(must)] == must and must
    assert len(posts) >= 9 and {"Pydantic", "Docker Compose", "Helm"} <= set(related)
    assert 21 <= len(items) <= 27 and len(result.resume.skills) == 3
    # each related tool is flagged for the person to keep only if they have it
    flagged = {flag.text for flag in result.flags if flag.section == "skills"}
    assert set(related) <= flagged


AZURE = ["Azure Kubernetes Service", "Azure Functions", "Azure Cosmos DB", "Azure Event Hubs", "Azure Data Factory",
         "Azure Monitor", "Azure Key Vault", "Azure Service Bus", "Azure Blob Storage", "Azure SQL Database",
         "Azure DevOps", "Azure Container Apps"]


def no_keyword_rewrite(monkeypatch):
    """Rows of cloud names match few of the post's keywords, which since prompt v51 asks for the rewrite pass
    (tests/test_keyword_match.py): these tests are about the rows, so that rewrite is left out."""
    monkeypatch.setattr(validate, "KEYWORD_MATCH_AIM", 0.0)


class LongRows(LLMClient):
    """The demo model, but its skills are 3 rows far too long for one line, as a model may still write them."""

    def __init__(self, inner):
        self.inner = inner

    async def generate_structured(self, **kwargs):
        result = await self.inner.generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output":
            result.data["sections"]["skills"] = [
                {"category": name, "skills": list(items)}
                for name, items in (("Cloud", CLOUD), ("More Cloud", MORE_CLOUD[len(CLOUD):]), ("Azure", AZURE))]
        return result


@pytest.mark.parametrize("paper,spelling", [("Letter", "us"), ("A4", "eu")])
def test_a_models_rows_too_long_for_the_runs_paper_keep_one_line_each(router, db, registry, paper, spelling,
                                                                      monkeypatch):
    """build() measures each row on the run's own paper (A4 is narrower than Letter) and names what it left out."""
    no_keyword_rewrite(monkeypatch)
    db.set_settings({"paper_size": paper})
    router.overrides["demo-concise"] = LongRows(FakeClient(registry.get("demo-concise")))
    result = asyncio.run(run_tailor(router, db, profile=person(), profile_id=None, jd=PYTHON_POST,
                                    model_id="demo-concise", save=False, spelling=spelling))
    assert result.status == "ok" and result.style.paper == paper and result.retries == 0
    assert drawn_rows(result.resume, result.style) == [1, 1, 1]
    lines = pdf_skill_lines(result.resume, result.style)
    assert [line.split(": ", 1)[0] for line in lines] == [group.category for group in result.resume.skills]
    [note] = [note for note in result.notes if note.startswith("Skills:")]
    assert note.startswith("Skills: kept each row to one line, so left out ")


# ------------------------------------------------------------------ soft skills, traits and fields in other words
SOFT_PADDING = ["Technical Leadership", "Cross-functional Collaboration", "Mentoring", "Strong Communication Skills",
                "Team Player", "Results-Driven", "Software Engineering", "Computer Science"]


@pytest.mark.parametrize("item", [
    "Technical Leadership", "Cross-functional Collaboration", "Mentoring", "Written Communication",
    "Strong Communication Skills", "Team Player", "Results-Driven", "Detail-Oriented", "Quick Learner",
    "Presentation Skills", "End-to-End Ownership", "Software Engineering", "Computer Science", "Business Skills"])
def test_soft_skills_traits_and_fields_in_other_words_still_go(item):
    resume = resume_with([SkillGroup(category="Practices", skills=["Python", item, "Pydantic"])])
    notes = rules.shape_skills(resume, posting(must=["Python"]))
    assert listed(resume) == [["Python"], ["Pydantic"]]  # the related tool stays; Python makes the Languages row
    assert notes == [f"Skills: left out qualities, soft skills and fields that no bullet shows: {item}."]


@pytest.mark.parametrize("item", [
    "Inter-service Communication", "Real-time Communication", "Communication Protocols", "Site Reliability Engineering",
    "Data Engineering", "Business Intelligence", "Code Ownership", "Total Cost of Ownership", "Collaborative Filtering",
    "Team Foundation Server", "Microsoft Teams"])
def test_a_tool_or_method_whose_name_has_a_soft_word_stays(item):
    resume = resume_with([SkillGroup(category="Practices", skills=["Python", item, "Pydantic"])])
    assert rules.shape_skills(resume, posting(must=["Python"])) == []
    # it stays; Python makes the Languages row, and 'Site Reliability Engineering', 3 words that end with a noun of
    # work, is a phrase no bullet shows: after the related tool (prompt v44)
    stays = ["Pydantic", item] if item == "Site Reliability Engineering" else [item, "Pydantic"]
    assert listed(resume) == [["Python"], stays]


def test_a_soft_skill_the_posting_asks_for_or_a_bullet_shows_stays():
    resume = resume_with([SkillGroup(category="Practices", skills=["Python", "Pydantic", "Technical Leadership"])])
    assert rules.shape_skills(resume, posting(must=["Python"], keywords=["leadership"])) == []
    assert listed(resume) == [["Python"], ["Technical Leadership", "Pydantic"]]  # the post asks for leadership
    resume = resume_with([SkillGroup(category="Practices", skills=["Python", "Pydantic", "Mentoring"])])
    resume.experience[0].bullets[1] = ("Lead weekly mentoring sessions for 6 engineers on the order service, cutting "
                                       "review rounds from 4 to 2.")
    assert rules.shape_skills(resume, posting(must=["Python"])) == []
    assert listed(resume) == [["Python"], ["Mentoring", "Pydantic"]]  # a bullet shows it: before the related tool


class SoftPadding(LLMClient):
    """The demo model, its last skills row padded with soft skills, traits and fields, as a model filling 3 rows of
    about 8 may still do."""

    def __init__(self, inner):
        self.inner = inner

    async def generate_structured(self, **kwargs):
        result = await self.inner.generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output":
            rows = result.data["sections"]["skills"]
            rows[-1]["skills"] = rows[-1]["skills"][:2] + SOFT_PADDING + ["Pydantic"]
        return result


@pytest.mark.parametrize("paper,spelling", [("Letter", "us"), ("A4", "eu")])
def test_a_run_prints_none_of_the_soft_skills_a_model_pads_its_rows_with(router, db, registry, paper, spelling):
    db.set_settings({"paper_size": paper})
    router.overrides["demo-concise"] = SoftPadding(FakeClient(registry.get("demo-concise")))
    result = asyncio.run(run_tailor(router, db, profile=person(), profile_id=None, jd=PYTHON_POST,
                                    model_id="demo-concise", save=False, spelling=spelling))
    printed = " ".join(pdf_skill_lines(result.resume, result.style))
    assert not [item for item in SOFT_PADDING if item in printed]
    assert len(result.resume.skills) == 3 and drawn_rows(result.resume, result.style) == [1, 1, 1]
    [note] = [note for note in result.notes if note.startswith("Skills: left out qualities")]
    assert set(SOFT_PADDING) <= set(note.split(": ", 2)[2].rstrip(".").split(", "))


# ------------------------------------------------------------------ certifications the run does not name
@pytest.mark.parametrize("item", [
    "CKA", "PMP", "CISSP", "CompTIA Security+", "Terraform Associate", "Azure Fundamentals",
    "Google Cloud Professional Data Engineer", "Security+", "OSCP+", "CEHv12", "CKA/CKAD", "PMI-ACP", "CSPO", "MCSE",
    "ITIL 4 Foundation", "Six Sigma Green Belt", "Azure Solutions Architect Expert"])
def test_a_certification_the_run_does_not_name_never_stays_as_a_related_skill(item):
    resume = resume_with([SkillGroup(category="Cloud and Data", skills=["Python", item, "Pydantic"])])
    assert validate.remove_certification_skills(resume, []) == []  # not one of the run's names
    notes = rules.shape_skills(resume, posting(must=["Python"]))
    assert listed(resume) == [["Python"], ["Pydantic"]]  # the related tool stays; Python makes the Languages row
    assert notes == [f"Skills: left out certifications that no bullet shows: {item}."]


@pytest.mark.parametrize("item", [
    "ITIL", "PRINCE2", "Six Sigma", "Model Context Protocol", "MCP", "PMP Deals", "CPA Bidding", "C++", "Notepad++",
    "Expert Systems", "Foundation Models", "Association Rule Mining", "Fundamental Analysis", "Network Security",
    "Linux Administration"])
def test_a_tool_or_method_that_shares_a_word_with_a_certification_stays(item):
    resume = resume_with([SkillGroup(category="Practices", skills=["Python", item, "Pydantic"])])
    assert rules.shape_skills(resume, posting(must=["Python"])) == []
    # it stays; Python makes the Languages row, and so does C++, only a language name too (prompt v44)
    assert listed(resume) == ([["Python", "C++"], ["Pydantic"]] if item == "C++" else [["Python"], [item, "Pydantic"]])


def test_a_certification_word_the_posting_asks_for_or_a_bullet_shows_stays_and_each_kind_has_its_note():
    resume = resume_with([SkillGroup(category="Ad Tech", skills=["Python", "Pydantic", "PMP"])])
    assert rules.shape_skills(resume, posting(must=["Python"], keywords=["PMP"])) == []  # a private marketplace
    assert listed(resume) == [["Python"], ["PMP", "Pydantic"]]  # Python makes the Languages row (prompt v44)
    resume = resume_with([SkillGroup(category="Practices", skills=["Python", "Pydantic", "Professional Services"])])
    resume.experience[0].bullets[1] = ("Move 9 Professional Services onboarding jobs to the order service, cutting "
                                       "setup time for new merchants from 6 days to 2.")
    assert rules.shape_skills(resume, posting(must=["Python"])) == []
    assert listed(resume) == [["Python"], ["Professional Services", "Pydantic"]]  # a bullet shows it
    resume = resume_with([SkillGroup(category="Practices", skills=["Python", "Communication", "CKA", "Pydantic"])])
    assert rules.shape_skills(resume, posting(must=["Python"])) == [
        "Skills: left out qualities, soft skills and fields that no bullet shows: Communication.",
        "Skills: left out certifications that no bullet shows: CKA."]
    assert listed(resume) == [["Python"], ["Pydantic"]]


CERTIFICATIONS = ["CKA", "CKAD", "PMP", "CISSP", "CompTIA Security+", "Azure Fundamentals"]


class CertificationPadding(LLMClient):
    """The demo model, its last skills row padded with certifications the post does not name, as a model filling 3
    rows of about 8 may still do, though the prompt says never to."""

    def __init__(self, inner):
        self.inner = inner

    async def generate_structured(self, **kwargs):
        result = await self.inner.generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output":
            rows = result.data["sections"]["skills"]
            rows[-1]["skills"] = rows[-1]["skills"][:2] + CERTIFICATIONS + ["Pydantic"]
        return result


@pytest.mark.parametrize("paper,spelling", [("Letter", "us"), ("A4", "eu")])
def test_a_run_prints_none_of_the_certifications_a_model_pads_its_rows_with(router, db, registry, paper, spelling):
    db.set_settings({"paper_size": paper})  # the Certifications section is off, as by default
    router.overrides["demo-concise"] = CertificationPadding(FakeClient(registry.get("demo-concise")))
    result = asyncio.run(run_tailor(router, db, profile=person(), profile_id=None, jd=PYTHON_POST,
                                    model_id="demo-concise", save=False, spelling=spelling))
    lines = pdf_skill_lines(result.resume, result.style)
    printed = {item for line in lines for item in line.split(": ", 1)[1].split(", ")}
    assert not printed & set(CERTIFICATIONS)
    assert len(result.resume.skills) == 3 and drawn_rows(result.resume, result.style) == [1, 1, 1]
    assert f"Skills: left out certifications that no bullet shows: {', '.join(CERTIFICATIONS)}." in result.notes


# ------------------------------------------------------------------ a posting term cut for room
DATA_MUST = ["Python", "SQL", "Apache Spark", "Apache Airflow", "dbt", "Snowflake", "Apache Kafka", "Amazon Redshift",
             "Databricks", "Terraform"]


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_a_posting_term_cut_for_room_takes_the_place_of_related_tools_in_another_row(paper, layout_three):
    """A data post's must-haves fill the 'Cloud and Data' row past its line: the one that does not fit goes to the
    'Practices' row in place of its last related tools, so no must-have is left out while a related tool stays."""
    style = design_style(paper)
    resume = resume_with([
        SkillGroup(category="Languages", skills=["Python", "SQL", "Scala", "Bash", "TypeScript"]),
        SkillGroup(category="Cloud and Data", skills=[*DATA_MUST[2:9], "Amazon S3"]),
        SkillGroup(category="Practices", skills=["Terraform", "CI/CD", "Git", "Great Expectations", "Docker Compose",
                                                 "pytest", "Data Quality"])])
    notes = rules.shape_skills(resume, posting(must=DATA_MUST, nice=["Scala"], keywords=["data quality"]), style)
    languages, cloud, practices = listed(resume)
    assert cloud == DATA_MUST[2:2 + len(cloud)] and len(cloud) < 7  # the row's line holds only some must-haves
    assert set(DATA_MUST) <= {item for row in listed(resume) for item in row}  # every must-have stays
    # the cut must-haves go after that row's must-have, before its keyword and its related tools; the last gave way
    moved = DATA_MUST[2 + len(cloud):9]
    assert practices[:len(moved) + 2] == ["Terraform", *moved, "Data Quality"] and "pytest" not in practices
    assert languages == ["Python", "SQL", "Scala", "Bash", "TypeScript"]  # a row with room keeps its own
    assert drawn_rows(resume, style) == [1, 1, 1]
    note, move = notes  # what was left out: only related tools, Amazon S3, then what gave way; and what moved
    assert note.startswith("Skills: kept each row to one line, so left out Amazon S3, ") and note.endswith("pytest.")
    assert not [term for term in DATA_MUST if term in note]
    assert move == f"Skills: moved {', '.join(moved)} to the Practices row, so each row keeps one line."


CLOUD_MUST = ["Python", "Amazon Web Services", "AWS Lambda", "Amazon DynamoDB", "Amazon EventBridge",
              "AWS Step Functions", "Amazon CloudWatch", "Terraform"]
LANGUAGES = ["Python", "Go", "Java", "TypeScript", "Bash", "SQL", "Kotlin", "Rust"]  # a bullet shows Go and Java


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_a_languages_row_never_takes_a_cloud_service_cut_for_room(paper):
    """The 'Languages' row has the most related items, but a cloud service in it would read as a mistake: the cut
    must-haves go to 'Practices' instead."""
    style = design_style(paper)
    resume = resume_with([SkillGroup(category="Languages", skills=list(LANGUAGES)),
                          SkillGroup(category="Cloud", skills=[*CLOUD_MUST[1:7], "Amazon SQS", "Amazon S3"]),
                          SkillGroup(category="Practices", skills=["Terraform", "Docker", "GitHub Actions"])])
    notes = rules.shape_skills(resume, posting(must=CLOUD_MUST), style)
    languages, cloud, practices = listed(resume)
    assert languages == LANGUAGES  # nothing moved in, nothing cut
    assert len(cloud) < 6 and set(CLOUD_MUST) <= set(languages + cloud + practices)
    assert practices[0] == "Terraform" and set(practices[1:]) - {"Docker", "GitHub Actions"} <= set(CLOUD_MUST)
    assert drawn_rows(resume, style) == [1, 1, 1]
    moved = [item for item in practices if item in CLOUD_MUST[1:7]]  # after Terraform, in the post's order
    assert moved == [item for item in CLOUD_MUST[1:7] if item not in cloud] and len(moved) == 6 - len(cloud)
    assert notes == ["Skills: kept each row to one line, so left out Amazon SQS, Amazon S3.",
                     f"Skills: moved {', '.join(moved)} to the Practices row, so each row keeps one line."]


def test_a_languages_row_neither_takes_nor_gives_a_term_cut_for_room():
    """When only the 'Languages' row has room, the must-have that does not fit stays out, and the note names it; and a
    language cut from a languages row never goes under another label."""
    resume = resume_with([SkillGroup(category="Languages", skills=list(LANGUAGES)),
                          SkillGroup(category="Cloud", skills=CLOUD_MUST[1:7])])
    notes = rules.shape_skills(resume, posting(must=CLOUD_MUST))
    languages, cloud = listed(resume)
    assert languages == LANGUAGES and len(cloud) < 6
    assert notes == ["Skills: kept each row to one line, so left out " + ", ".join(CLOUD_MUST[1 + len(cloud):7]) + "."]
    many = [f"Language{i}" for i in range(30)]
    resume = resume_with([SkillGroup(category="Programming Languages", skills=["Python", *many]),
                          SkillGroup(category="Cloud", skills=["Amazon S3", "Amazon SQS"])])
    rules.shape_skills(resume, posting(must=["Python", *many]))
    assert listed(resume)[1] == ["Amazon S3", "Amazon SQS"] and len(listed(resume)[0]) < 31


def test_an_item_whose_posting_term_another_item_still_lists_is_not_moved():
    """'AWS Secrets Manager' names the post's 'AWS', which 'AWS Lambda' still lists: cut for room, it stays out, and the
    other rows keep their own (never 'Azure: AWS Secrets Manager, Azure Functions')."""
    aws = ["AWS Lambda", "AWS Step Functions", "AWS Glue", "AWS Fargate", "AWS CloudFormation", "AWS CodePipeline",
           "AWS Secrets Manager", "AWS Batch", "AWS Elastic Beanstalk"]
    resume = resume_with([SkillGroup(category="AWS", skills=list(aws)),
                          SkillGroup(category="Azure", skills=["Azure Functions", "Azure Monitor"]),
                          SkillGroup(category="Practices", skills=["CI/CD", "Git"])])
    notes = rules.shape_skills(resume, posting(must=["Python", "AWS"]))
    kept, azure, practices = listed(resume)
    assert kept == aws[:len(kept)] and len(kept) < len(aws)
    assert azure == ["Azure Functions", "Azure Monitor"] and practices == ["CI/CD", "Git"]
    assert notes == ["Skills: kept each row to one line, so left out " + ", ".join(aws[len(kept):]) + "."]


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_a_term_another_item_holds_only_part_of_still_moves(paper):
    """'Kubernetes' does not list the post's 'Azure Kubernetes Service' for a job site's scan, so the cut service still
    takes the place of related tools in the other row."""
    style = design_style(paper)
    azure = ["Azure Functions", "Azure Cosmos DB", "Azure Event Hubs", "Azure Monitor", "Azure Key Vault",
             "Azure Kubernetes Service"]
    resume = resume_with([SkillGroup(category="Cloud", skills=list(azure)),
                          SkillGroup(category="Platform", skills=["Kubernetes", "Helm", "Argo CD", "Git", "Grafana"])])
    notes = rules.shape_skills(resume, posting(must=azure), style)
    cloud, platform = listed(resume)
    assert set(azure) <= set(cloud + platform) and platform[0] == "Kubernetes"
    assert drawn_rows(resume, style) == [1, 1]
    assert notes[-1].startswith("Skills: moved ") and notes[-1].endswith(
        "Azure Kubernetes Service to the Platform row, so each row keeps one line.")


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_a_shorter_term_cut_for_room_stays_in_the_room_left_on_its_own_line(paper, layout_three):
    """A must-have after one too long for the room left on its row's line stays there when it fits, under its own
    label and with no note (it did not move), before it would take a related tool's place in another row; the long
    one moves."""
    style = design_style(paper)
    data = ["Apache Spark", "Apache Kafka", "Snowflake", "Amazon Managed Workflows for Apache Airflow", "dbt"]
    resume = resume_with([SkillGroup(category="Data", skills=list(data)),
                          SkillGroup(category="Practices", skills=["Terraform", "Great Expectations", "Docker Compose",
                                                                   "pytest", "Helm", "Argo CD"])])
    notes = rules.shape_skills(resume, posting(must=[*data, "Terraform"]), style)
    data_row, practices = listed(resume)
    assert data_row == [*data[:3], "dbt"]  # in the room the long one left
    assert practices[:2] == ["Terraform", data[3]]  # the long one takes related tools' place in the other row
    assert drawn_rows(resume, style) == [1, 1]
    assert notes[-1] == f"Skills: moved {data[3]} to the Practices row, so each row keeps one line."
    assert not [note for note in notes if "dbt" in note]


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_a_languages_row_keeps_a_shorter_term_in_the_room_left_and_gives_none(paper):
    """A posting language after one too long for the room left on the 'Languages' line stays there, with no note; the
    long one never goes under another label, though the other row has related tools to give way."""
    style = design_style(paper)
    long = "Northwind Query Language for Partner Webhooks, Event Ingestion Pipelines and Nightly Stock Loads"
    languages = ["Python", "SQL", "Go", "Java", long, "R"]
    resume = resume_with([SkillGroup(category="Languages", skills=list(languages)),
                          SkillGroup(category="Cloud", skills=["Amazon S3", "Amazon SQS", "AWS Lambda"])])
    notes = rules.shape_skills(resume, posting(must=languages), style)
    assert listed(resume) == [["Python", "SQL", "Go", "Java", "R"], ["Amazon S3", "Amazon SQS", "AWS Lambda"]]
    assert notes == [f"Skills: kept each row to one line, so left out {long}."]
    assert drawn_rows(resume, style) == [1, 1]


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_a_term_cut_for_room_never_takes_the_place_of_a_tool_the_summary_shows(paper):
    """Only related tools no bullet shows give way: a row full of tools the summary shows keeps them, and the cut
    must-haves stay out, named in the note."""
    style = design_style(paper)
    shown = ["FastAPI", "Celery", "Pydantic", "SQLAlchemy", "Redis", "RabbitMQ", "Nginx", "Grafana", "Prometheus",
             "Sentry", "Gunicorn", "Alembic", "Uvicorn", "Jinja", "Flower", "Loki"]
    resume = resume_with([SkillGroup(category="Cloud", skills=CLOUD_MUST[1:7]),
                          SkillGroup(category="Tools", skills=list(shown))])
    resume.summary += " Runs " + ", ".join(shown) + "."
    notes = rules.shape_skills(resume, posting(must=CLOUD_MUST), style)
    cloud, tools = listed(resume)
    assert cloud == CLOUD_MUST[1:1 + len(cloud)] and len(cloud) < 6  # the row's line holds only some must-haves
    assert tools == shown[:len(tools)] and len(tools) < len(shown)  # its own line is full: nothing gave way
    left = [*CLOUD_MUST[1 + len(cloud):7], *shown[len(tools):]]
    assert notes == [f"Skills: kept each row to one line, so left out {rules._listed(left)}."]  # and no move
    assert drawn_rows(resume, style) == [1, 1]


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_a_row_a_must_have_moved_into_takes_its_place_in_the_rows_order(paper):
    """The rows follow their first item: the must-haves moved to the front of the related tools' row bring that row
    before the row a nice-to-have leads, as a second call orders them, and a second call changes nothing."""
    style, analysis = design_style(paper), posting(must=CLOUD_MUST, nice=["Apache Kafka"])
    resume = resume_with([SkillGroup(category="Cloud", skills=CLOUD_MUST[1:7]),
                          SkillGroup(category="Data", skills=["Apache Kafka", "Redis"]),
                          SkillGroup(category="Practices", skills=["Helm", "Argo CD", "Grafana", "Istio", "Envoy"])])
    notes = rules.shape_skills(resume, analysis, style)
    cloud, practices, data = listed(resume)
    assert [group.category for group in resume.skills] == ["Cloud", "Practices", "Data"]
    moved = [item for item in CLOUD_MUST[1:7] if item not in cloud]
    assert moved and practices[:len(moved)] == moved and data == ["Apache Kafka", "Redis"]
    assert notes[-1] == f"Skills: moved {', '.join(moved)} to the Practices row, so each row keeps one line."
    shaped = listed(resume)
    assert rules.shape_skills(resume, analysis, style) == [] and listed(resume) == shaped


# ------------------------------------------------------------------ the rewrite pass keeps the notes of what was cut
def test_the_rewrite_pass_keeps_the_first_drafts_notes_of_skills_cut_for_room():
    """first_draft_notes: the revision starts from the first draft's skills as they were kept (apply_revision), so the
    notes of the skills cut for room stay while it brings in no skill the first draft did not keep, and the note of a
    skill moved to another row while it changes no skill; the note of qualities no bullet shows goes, as the bullets
    may have changed."""
    draft = resume_with([SkillGroup(category="Languages", skills=["Python", "Go"]),
                         SkillGroup(category="Cloud", skills=["AWS Lambda", "Amazon SQS"])])
    notes = ["Skills: left out qualities, soft skills and fields that no bullet shows: Teamwork.",
             "Skills: kept each row to one line, so left out Amazon Kinesis, AWS Glue.",
             "Skills: moved Amazon SQS to the Cloud row, so each row keeps one line.",
             "Skills: kept 27 items, so left out JSON."]
    fixed = draft.model_copy(deep=True)
    assert first_draft_notes(notes, draft, fixed) == notes[1:]
    fixed.skills[1].skills = ["AWS Lambda"]  # the moved skill removed: the ones cut are still out, its move goes
    assert first_draft_notes(notes, draft, fixed) == [notes[1], notes[3]]
    fixed.skills[1].skills = ["AWS Lambda", "Amazon Kinesis"]  # one brought back: the notes may not be true now
    assert first_draft_notes(notes, draft, fixed) == []


WEAK_BULLET = ("Used Python and SQL on the partner order pipeline for 613 stores, cutting failed nightly loads from 63 "
               "to 51 a month.")


class LongRowsToRewrite(LongRows):
    """LongRows, and two older jobs' last bullets open with a weak verb, so the one rewrite pass runs. Its revision
    makes `changes` to the skills it was shown (none: as a model does when it is not asked to)."""

    def __init__(self, inner, changes=None):
        super().__init__(inner)
        self.changes = changes

    async def generate_structured(self, **kwargs):
        result = await super().generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output":
            for job in result.data["sections"]["experience"][1:3]:
                job["bullets"][-1] = WEAK_BULLET
        if kwargs["schema_name"] == "tailor_revision":
            shown = [item for group in kwargs["context"]["draft"]["skills"] for item in group["skills"]]
            result.data["skill_changes"] = self.changes(shown) if self.changes else []
        return result


def test_the_notes_name_the_skills_cut_for_room_after_the_rewrite_pass(router, db, registry, monkeypatch):
    no_keyword_rewrite(monkeypatch)

    def run(client: LLMClient):
        router.overrides["demo-concise"] = client
        return asyncio.run(run_tailor(router, db, profile=person(), profile_id=None, jd=PYTHON_POST,
                                      model_id="demo-concise", save=False))

    def skills_notes(result) -> list[str]:
        return [note for note in result.notes if note.startswith("Skills:")]

    first = run(LongRows(FakeClient(registry.get("demo-concise"))))
    [note] = skills_notes(first)
    assert first.retries == 0 and note.startswith("Skills: kept each row to one line, so left out ")
    # the rewrite pass fixed the weak openings and changed no skill: the same skills, and the same note
    rewritten = run(LongRowsToRewrite(FakeClient(registry.get("demo-concise"))))
    assert rewritten.retries == 1 and WEAK_BULLET not in str(rewritten.resume.experience)
    assert listed(rewritten.resume) == listed(first.resume) and skills_notes(rewritten) == [note]
    # it removed a skill: the ones cut for room are still out
    removed = run(LongRowsToRewrite(FakeClient(registry.get("demo-concise")),
                                    lambda shown: [{"old": shown[-1], "new": ""}]))
    assert removed.retries == 1 and skills_notes(removed) == [note]
    # it brought one cut for room back in place of the last row's last skill: the note goes
    back = min((item for item in AZURE if item not in listed(first.resume)[2]), key=len)
    returned = run(LongRowsToRewrite(FakeClient(registry.get("demo-concise")),
                                     lambda shown: [{"old": shown[-1], "new": back}]))
    assert returned.retries == 1 and back in listed(returned.resume)[2] and skills_notes(returned) == []


class DataRowsToRewrite(LLMClient):
    """The demo model with a data post's must-haves, its 'Cloud and Data' row too long for one line, and two older
    jobs' last bullets that open with a weak verb, so the one rewrite pass runs; its revision changes no skill."""

    def __init__(self, inner):
        self.inner = inner

    async def generate_structured(self, **kwargs):
        result = await self.inner.generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output":
            result.data["jd_analysis"]["must_have_skills"] = list(DATA_MUST)
            result.data["sections"]["skills"] = [
                {"category": "Languages", "skills": ["Python", "SQL", "Scala", "Bash", "Java", "Go", "TypeScript"]},
                {"category": "Cloud and Data", "skills": [*DATA_MUST[2:9], "Amazon S3"]},
                {"category": "Practices", "skills": ["Terraform", "CI/CD", "Git", "Great Expectations",
                                                     "Docker Compose", "pytest", "Data Quality"]}]
            for job in result.data["sections"]["experience"][1:3]:
                job["bullets"][-1] = WEAK_BULLET
        if kwargs["schema_name"] == "tailor_revision":
            result.data["skill_changes"] = []
        return result


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_the_notes_name_a_must_have_moved_for_room_after_the_rewrite_pass(router, db, registry, paper, layout_three):
    """A must-have the 'Cloud and Data' row has no room for moves to 'Practices'; the rewrite pass changes no skill,
    so the first draft's notes of what moved and what was cut stay true, and stay."""
    db.set_settings({"paper_size": paper})
    router.overrides["demo-concise"] = DataRowsToRewrite(FakeClient(registry.get("demo-concise")))
    result = asyncio.run(run_tailor(router, db, profile=person(), profile_id=None, jd=PYTHON_POST,
                                    model_id="demo-concise", save=False))
    assert result.retries == 1 and WEAK_BULLET not in str(result.resume.experience)
    rows = {group.category: group.skills for group in result.resume.skills}
    moved = [item for item in DATA_MUST[2:9] if item not in rows["Cloud and Data"]]
    assert moved and set(DATA_MUST) <= {item for items in rows.values() for item in items}
    assert drawn_rows(result.resume, result.style) == [1, 1, 1]
    cut, move = [note for note in result.notes if note.startswith("Skills:")]
    assert cut.startswith("Skills: kept each row to one line, so left out Amazon S3")
    assert move == f"Skills: moved {', '.join(moved)} to the Practices row, so each row keeps one line."


# ------------------------------------------------------------------ the size ladder's smaller steps
class WideLabel(LLMClient):
    """The demo model, its middle skills row named so long that the labels go in line at the design's own sizes (over
    LABEL_COLUMN_LIMIT of the line) and fit a column at the size ladder's smaller steps."""

    def __init__(self, inner):
        self.inner = inner

    async def generate_structured(self, **kwargs):
        result = await self.inner.generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output":
            result.data["sections"]["skills"] = [
                {"category": "Languages", "skills": ["Python", "Go", "SQL", "TypeScript", "Kotlin", "Rust", "Java",
                                                     "Scala", "Bash", "Ruby", "PHP", "Swift", "Elixir", "Haskell"]},
                {"category": "Machine Learning and Data Platform Work", "skills": ["PostgreSQL", "Docker"]},
                {"category": "Practices", "skills": ["CI/CD", "Git"]}]
        return result


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_rows_stay_on_one_line_at_the_smaller_step_a_long_career_is_printed_at(router, db, registry, paper,
                                                                           layout_three):
    """24 short jobs do not fit two pages at the design's own sizes even with every bullet that may go gone, so the
    size ladder lays out the whole draft (no bullet removed). The long label is in line at the design's sizes and fits
    a column at the smaller step, where a row filled in line has less room: each row is measured again there."""
    db.set_settings({"paper_size": paper})
    names = ["Northwind Labs", "Bluefin Commerce", "Contoso", "Fabrikam", "Tailspin Toys"]
    profile = person()
    profile.companies = [Company(name=f"{names[i % 5]} {i}", start=f"Jan {2025 - i}",
                                 end="Present" if i == 0 else f"Dec {2025 - i}", mode="Remote") for i in range(24)]
    router.overrides["demo-concise"] = WideLabel(FakeClient(registry.get("demo-concise")))
    result = asyncio.run(run_tailor(router, db, profile=profile, profile_id=None, jd=PYTHON_POST,
                                    model_id="demo-concise", save=False))
    style, design, rows = result.style, design_style(paper), result.resume.skills
    assert result.status == "ok" and style.paper == paper and style.font_pt < design.font_pt  # the size ladder
    assert not any(note.startswith("Removed") for note in result.notes)  # the whole draft
    assert pdf.skills_column(rows, design.font_pt, pdf._resume_page(design).width) is None  # in line there
    assert pdf.skills_column(rows, style.font_pt, pdf._resume_page(style).width) is not None  # a column here
    assert drawn_rows(result.resume, style) == [1, 1, 1]
    lines = pdf_skill_lines(result.resume, style)
    assert [line.split(": ", 1)[0] for line in lines] == [group.category for group in rows]


# ------------------------------------------------------------------ prompt v44: short names, phrases in the bullets
@pytest.mark.parametrize("item", [
    "Voice Agent Evaluation", "AI System Evaluation", "LLM Tool Use", "Large Language Models", "Large Language Model",
    "Real-Time Voice Agents", "Cloud Cost Optimisation", "REST API Design"])
def test_a_phrase_that_describes_work_is_no_name(item):
    """3 words or more (a hyphenated word counts once) that end with a general noun of work, and no word with a digit
    or a capital inside it: a phrase from the post, which the bullets show."""
    assert rules._concept(item)


@pytest.mark.parametrize("item", [
    "Regression Testing", "Google Kubernetes Engine", "Microsoft SQL Server", "GitHub Actions", "Speech-to-Text",
    "Amazon Web Services", "Test-Driven Development", "Retrieval-Augmented Generation", "Infrastructure as Code",
    "Route 53 Health Monitoring", "PostgreSQL Schema Design", "LLM Evals", "Python", "",
    "Azure API Management", "Jira Service Management", "Vertex AI Pipelines", "Amazon Bedrock Agents",
    "AWS Data Pipeline", "Google Cloud Workflows", "Test Driven Development", "Event Driven Architecture"])
def test_a_name_is_no_phrase(item):
    """Fewer than 3 words, another last word, a word with a digit or a capital inside it, or a maker's or a cloud's
    name first (a product keeps its full official name), or a method without its hyphen ('Test Driven Development'):
    the short name of a tool, platform or method."""
    assert not rules._concept(item)


def test_a_products_full_name_or_a_method_without_its_hyphen_stays_when_a_bullet_shows_it():
    """Prompt v44 keeps a product's full official name and the post's spelling: 'Azure API Management' and 'Test Driven
    Development' are names, not phrases, so a must-have a bullet shows still leads its row, and no note says it
    left."""
    resume = resume_with([SkillGroup(category="Azure", skills=["Azure Functions", "Azure API Management"]),
                          SkillGroup(category="Practices", skills=["Code Review", "Test Driven Development"])])
    resume.experience[0].bullets[1] = ("Build the partner API layer on Azure API Management with test driven "
                                       "development, cutting partner onboarding from 9 days to 2.")
    analysis = posting(must=["Azure API Management", "Test Driven Development"], nice=["Azure Functions"])
    assert rules.shape_skills(resume, analysis) == []
    assert listed(resume) == [["Azure API Management", "Azure Functions"], ["Test Driven Development", "Code Review"]]


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_a_products_full_name_no_bullet_shows_keeps_its_place_before_the_related_tools(paper):
    """A nice-to-have product no bullet shows ('Amazon Bedrock Agents') is one of the post's terms, not a phrase: it
    comes before the related tools, so a full row cuts them first."""
    style = design_style(paper)
    tools = ["Amazon SQS", "Amazon CloudWatch", "AWS Step Functions", "Amazon EventBridge", "AWS CDK", "AWS X-Ray"]
    resume = resume_with([SkillGroup(category="AWS", skills=[*tools, "Amazon Bedrock Agents", "Amazon DynamoDB"])])
    notes = rules.shape_skills(resume, posting(must=["Amazon DynamoDB"], nice=["Amazon Bedrock Agents"]), style)
    assert listed(resume)[0][:3] == ["Amazon DynamoDB", "Amazon Bedrock Agents", "Amazon SQS"]
    assert notes[0].startswith("Skills: kept each row to one line, so left out ") and "Bedrock" not in notes[0]
    assert drawn_rows(resume, style) == [1]


VOICE_MUST = ["Python", "SQL", "Voice Agent Evaluation", "AI System Evaluation", "Large Language Models",
              "LLM Tool Use", "OpenAI", "Docker"]
VOICE_BULLETS = [
    ("Build the voice agent evaluation suite in Python that replays 3,142 recorded calls before every release, cutting "
     "failed launches from 9 to 2."),
    ("Design LLM tool use for the call assistant on large language models from OpenAI, letting agents book 41% of "
     "callbacks without a person."),
]


def voice_resume(skills: list[SkillGroup]) -> Resume:
    """resume_with, the current job's bullets showing three of a voice post's phrases ('voice agent evaluation', 'LLM
    tool use', 'large language models'), never 'AI system evaluation'."""
    resume = resume_with(skills)
    resume.experience[0].bullets = list(VOICE_BULLETS)
    return resume


def test_a_phrase_a_bullet_shows_leaves_the_skills_with_its_note():
    resume = voice_resume([SkillGroup(category="AI and LLMs", skills=[
        "Voice Agent Evaluation", "OpenAI", "LLM Tool Use", "LangGraph", "AI System Evaluation", "Langfuse"])])
    notes = rules.shape_skills(resume, posting(must=VOICE_MUST))
    # the post's must-have, the related tools, then the phrase no bullet shows: last, though the post requires it
    assert listed(resume) == [["OpenAI", "LangGraph", "Langfuse", "AI System Evaluation"]]
    assert notes == ["Skills: left out phrases the bullets already show: Voice Agent Evaluation, LLM Tool Use."]
    resume.summary += " Leads AI system evaluation for 9 voice agents."  # the summary shows it: it leaves too
    assert rules.shape_skills(resume, posting(must=VOICE_MUST)) == [
        "Skills: left out phrases the bullets already show: AI System Evaluation."]
    assert listed(resume) == [["OpenAI", "LangGraph", "Langfuse"]]


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_a_phrase_no_bullet_shows_goes_last_and_a_full_row_cuts_it_first(paper, layout_three):
    """A must-have phrase no bullet shows stays only while its row has room: after the related tools, so the line cuts
    it before any of them, and it never takes their place in another row as one of the post's terms would."""
    style = design_style(paper)
    tools = ["OpenAI", "LangGraph", "Langfuse", "Deepgram", "pgvector", "Twilio", "LiveKit"]
    practices = ["CI/CD", "Code Review", "Helm"]
    resume = voice_resume([SkillGroup(category="AI and LLMs", skills=["AI System Evaluation", *tools]),
                           SkillGroup(category="Practices", skills=list(practices))])
    notes = rules.shape_skills(resume, posting(must=VOICE_MUST), style)
    assert listed(resume) == [tools, practices]  # every tool stays, and no related tool gave way
    assert notes == ["Skills: kept each row to one line, so left out AI System Evaluation."]
    assert drawn_rows(resume, style) == [1, 1]
    resume.skills[0].skills.append("AI System Evaluation")
    assert drawn_rows(resume, style) == [2, 1]  # it did not fit


def test_when_every_item_would_go_none_does():
    """A row of only phrases the bullets show, and soft skills: the section is never left empty."""
    resume = voice_resume([SkillGroup(category="AI", skills=["Voice Agent Evaluation", "Communication",
                                                             "LLM Tool Use"])])
    assert rules.shape_skills(resume, posting(must=VOICE_MUST)) == []
    assert listed(resume) == [["Communication", "Voice Agent Evaluation", "LLM Tool Use"]]


# ------------------------------------------------------------------ prompt v44: the Languages row first
@pytest.mark.parametrize("item,alone", [
    ("SQL", True), ("Python 3", True), ("Python 3.12", True), ("golang", True), ("T-SQL", True), ("C++", True),
    ("Go", True), ("SQL Server", False), ("Go-to-market", False), ("Python scripting", False), ("NoSQL", False),
    ("PostgreSQL", False), ("Spark SQL", False), ("SWIFT", False), ("SQL or Python", False)])
def test_an_item_that_is_only_a_language_name(item, alone):
    """What leaves its row for a new Languages row: one language and nothing else, a version or another of its names
    too; never a database, a word that only starts like a language, or the banks' SWIFT."""
    assert only_language(item) is alone


@pytest.mark.parametrize("item,alone", [
    ("C/C++", True), ("C / C++", True), ("Java/Kotlin", True), ("JavaScript/TypeScript", True), ("Go/Rust", True),
    ("Python 3/SQL", True), ("C/C++/C#", True), ("PL/SQL", True), ("Python", True), ("CI/CD", False),
    ("TCP/IP", False), ("HTML/CSS", False), ("A/B Testing", False), ("SQL/NoSQL", False), ("Python/Django", False),
    ("C#/.NET", False), ("Go/No-Go", False), ("Shell/Bash", False), ("C/", False), ("/", False)])
def test_languages_joined_by_a_slash_are_only_language_names(item, alone):
    """What a Languages row that code makes also takes: languages joined by a slash, as a resume lists them ('C/C++');
    never a slash between other words ('CI/CD', 'HTML/CSS'), a database or a framework ('SQL/NoSQL', 'C#/.NET')."""
    assert rules._only_languages(item) is alone


def test_languages_joined_by_a_slash_lead_the_languages_row_code_makes():
    """An embedded post's 'C/C++' is its main language: with no row that names languages, it leads the 'Languages' row
    code makes, before a keyword's 'Python', and leaves its own row; 'CI/CD' stays. A post's must-have is still read
    one language at a time ('C/C++' wants C or C++), and a second call changes nothing."""
    resume = resume_with([SkillGroup(category="Embedded", skills=["C/C++", "FreeRTOS", "ARM Cortex-M", "SPI"]),
                          SkillGroup(category="Tools", skills=["Python", "Git", "CI/CD", "Jenkins"])])
    analysis = JDAnalysis(target_role="Senior Embedded Software Engineer", seniority="Senior", domain="Energy",
                          must_have_skills=["C/C++", "FreeRTOS", "ARM Cortex-M"], nice_to_have_skills=[],
                          keywords=["Python", "Git"])
    assert rules.shape_skills(resume, analysis) == []
    assert [group.category for group in resume.skills] == ["Languages", "Embedded", "Tools"]
    assert listed(resume) == [["C/C++", "Python"], ["FreeRTOS", "ARM Cortex-M", "SPI"], ["Git", "CI/CD", "Jenkins"]]
    assert not only_language("C/C++")
    shaped = listed(resume)
    assert rules.shape_skills(resume, analysis) == [] and listed(resume) == shaped
    resume = resume_with([SkillGroup(category="Front End", skills=["React", "JavaScript/TypeScript", "Redux"]),
                          SkillGroup(category="Tools", skills=["Git", "Jest", "HTML/CSS"])])
    assert rules.shape_skills(resume, posting(must=["React"])) == []
    assert listed(resume) == [["JavaScript/TypeScript"], ["React", "Redux"], ["Git", "Jest", "HTML/CSS"]]


def test_a_languages_row_goes_first():
    """The row whose label names languages leads, though no posting term leads it; the other rows follow their first
    item, as before."""
    resume = resume_with([SkillGroup(category="Cloud", skills=["AWS Lambda", "Amazon S3"]),
                          SkillGroup(category="Data", skills=["PostgreSQL", "Redis"]),
                          SkillGroup(category="Programming Languages", skills=["Rust", "Elixir"])])
    assert rules.shape_skills(resume, posting(must=["AWS Lambda"], nice=["PostgreSQL"])) == []
    assert [group.category for group in resume.skills] == ["Programming Languages", "Cloud", "Data"]
    assert listed(resume) == [["Rust", "Elixir"], ["AWS Lambda", "Amazon S3"], ["PostgreSQL", "Redis"]]


def test_languages_inside_other_rows_make_a_new_languages_row_first():
    """No row names languages: the items that are only a language name, also with a version or by another of its names
    ('Python 3', 'golang'), leave their rows for a 'Languages' row at the top, never a database or a name that only
    starts like one ('SQL Server', 'Go-to-Market'); a 4th row then joins the 3rd, and a second call changes nothing."""
    resume = resume_with([SkillGroup(category="Core", skills=["FastAPI", "Python 3", "Docker"]),
                          SkillGroup(category="Data", skills=["SQL Server", "PostgreSQL", "SQL"]),
                          SkillGroup(category="Practices", skills=["Go-to-Market", "CI/CD", "golang", "TypeScript"])])
    analysis = posting(must=["Python", "SQL"], keywords=["Docker"])
    assert rules.shape_skills(resume, analysis) == []
    assert [group.category for group in resume.skills] == ["Languages", "Data", "Core"]
    assert listed(resume) == [["Python 3", "SQL", "golang", "TypeScript"], ["SQL Server", "PostgreSQL"],
                              ["Docker", "FastAPI", "Go-to-Market", "CI/CD"]]
    shaped = listed(resume)
    assert rules.shape_skills(resume, analysis) == [] and listed(resume) == shaped


def test_a_row_of_language_models_or_spoken_languages_is_no_languages_row():
    """'Large Language Models' and 'Spoken Languages' name no programming languages: the languages in other rows still
    make the 'Languages' row at the top."""
    resume = resume_with([SkillGroup(category="Large Language Models", skills=["OpenAI", "LangGraph"]),
                          SkillGroup(category="Engineering", skills=["FastAPI", "Python", "SQL"]),
                          SkillGroup(category="Spoken Languages", skills=["English", "Spanish"])])
    assert rules.shape_skills(resume, posting(must=["Python", "OpenAI"])) == []
    assert [group.category for group in resume.skills] == ["Languages", "Large Language Models", "Engineering"]
    assert listed(resume) == [["Python", "SQL"], ["OpenAI", "LangGraph"], ["FastAPI", "English", "Spanish"]]


MARKETING = JDAnalysis(target_role="Marketing Analyst", general_role="Marketing Analyst", seniority="Mid-level",
                       domain="Retail", must_have_skills=["SQL", "Google Analytics", "Tableau", "A/B Testing"],
                       nice_to_have_skills=["Looker"], keywords=["HubSpot", "Google Ads"])
MARKETING_ROWS = [  # the rows a model writes for a marketing analyst (invented): SQL with its analytics tools
    SkillGroup(category="Analytics", skills=["SQL", "Google Analytics", "Tableau", "Looker", "Excel", "BigQuery",
                                             "Hotjar"]),
    SkillGroup(category="Marketing Tools", skills=["HubSpot", "Google Ads", "Salesforce", "Mailchimp", "Klaviyo",
                                                   "SEMrush"]),
    SkillGroup(category="Practices", skills=["A/B Testing", "Segmentation", "Attribution", "Forecasting", "KPIs"]),
]


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_work_not_built_in_code_keeps_its_language_with_its_tools(paper):
    """A marketing analyst's 'SQL' (work not built in code: languages.codes) stays with its tools, as BULLETS names
    no language for such work but a required one: no 'Languages' row of one item, so no 4th row joins the 3rd and
    loses its items. The same rows for work built in code get the Languages row (prompt v44)."""
    style = design_style(paper)
    resume = resume_with([group.model_copy(deep=True) for group in MARKETING_ROWS])
    assert not codes(MARKETING)
    assert rules.shape_skills(resume, MARKETING, style) == []
    assert [group.category for group in resume.skills] == ["Analytics", "Practices", "Marketing Tools"]
    assert listed(resume)[0][:4] == ["SQL", "Google Analytics", "Tableau", "Looker"]
    assert sum(map(len, listed(resume))) == sum(len(group.skills) for group in MARKETING_ROWS)  # none cut
    assert drawn_rows(resume, style) == [1, 1, 1]
    built = resume_with([group.model_copy(deep=True) for group in MARKETING_ROWS])
    rules.shape_skills(built, posting(must=MARKETING.must_have_skills), style)  # a Senior Python Engineer's post
    assert built.skills[0].category == "Languages" and "SQL" in built.skills[0].skills


OWNER_LIKE = [  # a voice post's rows as a model wrote them before v44 (invented): the post's long phrases lead the
    # first row, and Python and SQL end the last
    SkillGroup(category="AI and LLMs", skills=["Voice Agent Evaluation", "AI System Evaluation",
                                               "Large Language Models", "LLM Tool Use", "OpenAI", "LangGraph", "RAG",
                                               "Langfuse", "Deepgram"]),
    SkillGroup(category="Cloud and Data", skills=["AWS", "Docker", "Kubernetes", "PostgreSQL", "Redis", "Kafka",
                                                  "Terraform"]),
    SkillGroup(category="Engineering", skills=["FastAPI", "Pydantic", "pytest", "GitHub Actions", "Python", "SQL",
                                               "TypeScript"]),
]
VOICE_ANALYSIS = posting(must=VOICE_MUST, nice=["Kubernetes", "Kafka", "Redis"], keywords=["AWS", "RAG"])


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_rows_like_the_owners_get_the_languages_row_first_and_lose_the_phrases_the_bullets_show(paper):
    """The rows a voice post got before v44: the phrases the bullets show leave, the one they do not show goes last in
    its row, Python and SQL make the 'Languages' row at the top, their frameworks follow them from the row too long
    for its line (the 4th row joined the 3rd), and each row keeps one line: nothing is cut for room."""
    style = design_style(paper)
    resume = voice_resume([group.model_copy(deep=True) for group in OWNER_LIKE])
    notes = rules.shape_skills(resume, VOICE_ANALYSIS, style)
    first, ai, rest = resume.skills
    assert (first.category, first.skills) == ("Languages", ["Python", "SQL", "TypeScript", "FastAPI", "Pydantic",
                                                            "pytest"])
    assert ai.category == "AI and LLMs" and ai.skills[:2] == ["OpenAI", "RAG"]
    assert ai.skills[-1] == "AI System Evaluation"  # last in its row
    assert rest.skills[0] == "Docker" and "GitHub Actions" in rest.skills  # the 4th row joined the 3rd
    assert notes == [("Skills: left out phrases the bullets already show: Voice Agent Evaluation, Large Language "
                      "Models, LLM Tool Use.")]
    assert sum(len(group.skills) for group in resume.skills) == 20 and drawn_rows(resume, style) == [1, 1, 1]


SPREAD = [  # 3 full rows as a model that ignores the v44 rule writes them (invented): no row names languages
    SkillGroup(category="Core", skills=["Python", "FastAPI", "Pydantic", "pytest", "SQLAlchemy", "pandas", "NumPy",
                                        "Celery"]),
    SkillGroup(category="Cloud and Data", skills=["AWS", "Docker", "Kubernetes", "PostgreSQL", "SQL", "Redis", "Kafka",
                                                  "Terraform"]),
    SkillGroup(category="Practices", skills=["CI/CD", "Git", "Code Review", "TypeScript", "REST APIs", "GraphQL",
                                             "Agile", "TDD"]),
]
SPREAD_ANALYSIS = posting(must=["Python", "SQL", "PostgreSQL", "Docker", "Kubernetes", "AWS", "CI/CD", "Git",
                                "Code Review", "REST APIs"], nice=["Kafka", "Redis", "Terraform", "GraphQL"],
                          keywords=["Agile", "FastAPI", "TDD"])


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_languages_spread_over_full_rows_keep_all_24_skills_on_3_lines(paper):
    """The Languages row code makes from 3 full rows holds 3 names, and the 4th row then joins the 3rd: alone, that
    cut a line's worth of skills (24 became 20). The languages' frameworks follow them, while the Languages row fits
    on its line, so all 24 stay on 3 lines, each row under its own label, and a second call changes nothing."""
    style = design_style(paper)
    resume = resume_with([group.model_copy(deep=True) for group in SPREAD])
    notes = rules.shape_skills(resume, SPREAD_ANALYSIS, style)
    first, cloud, practices = resume.skills
    assert first.category == "Languages" and first.skills[:2] == ["Python", "SQL"]
    assert {"TypeScript", "FastAPI", "pytest", "Pydantic", "SQLAlchemy"} <= set(first.skills)
    assert (cloud.category, practices.category) == ("Cloud and Data", "Practices")
    assert sum(len(group.skills) for group in resume.skills) == 24 and drawn_rows(resume, style) == [1, 1, 1]
    assert not [note for note in notes if note.startswith("Skills: kept each row to one line")]
    shaped = listed(resume)
    assert rules.shape_skills(resume, SPREAD_ANALYSIS, style) == [] and listed(resume) == shaped


FULL_STACK = [  # a full-stack post's rows as v43 allowed them (invented): whole rows of frameworks
    SkillGroup(category="Backend", skills=["Python", "FastAPI", "Django", "Flask", "Celery", "SQLAlchemy", "pytest",
                                           "Pydantic"]),
    SkillGroup(category="Frontend", skills=["TypeScript", "JavaScript", "React", "Next.js", "Node.js", "Jest",
                                            "Vue.js", "Angular"]),
    SkillGroup(category="Cloud and Data", skills=["AWS", "Docker", "Kubernetes", "SQL", "PostgreSQL", "Redis",
                                                  "Terraform", "Go"]),
]
FULL_STACK_MUST = ["Python", "TypeScript", "JavaScript", "SQL", "Django", "FastAPI", "React", "Next.js", "Node.js",
                   "Vue.js", "Angular", "PostgreSQL", "AWS"]


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_frameworks_follow_only_while_the_languages_row_fits_and_each_row_keeps_its_own(paper):
    """Whole rows of frameworks never move at once: one follows only while the Languages row still fits on its line
    (a must-have that moved there could not be moved on, so it is never cut) and the row it leaves keeps one of its
    own items on its line. So 3 rows stay, each one line under a label that names some of its items, with every
    must-have and at least as many skills as without the frameworks (22)."""
    style = design_style(paper)
    resume = resume_with([group.model_copy(deep=True) for group in FULL_STACK])
    rules.shape_skills(resume, posting(must=FULL_STACK_MUST, nice=["Docker"]), style)
    items = [item for group in resume.skills for item in group.skills]
    assert resume.skills[0].category == "Languages" and len(resume.skills) == 3
    assert not [term for term in FULL_STACK_MUST if term not in items] and len(items) >= 22
    assert drawn_rows(resume, style) == [1, 1, 1]
    written = {group.category: set(group.skills) for group in FULL_STACK}
    assert all(set(group.skills) & written[group.category] for group in resume.skills[1:])


def test_a_languages_row_the_model_wrote_takes_no_framework():
    """Only the row code makes takes frameworks: the model's own Languages row stays as it wrote it, and a framework
    its row has no room for is cut, as before."""
    resume = resume_with([SkillGroup(category="Languages", skills=["Python", "SQL"]),
                          SkillGroup(category="Libraries", skills=[
                              "FastAPI", "Pydantic", "pytest", "SQLAlchemy", "pandas", "NumPy", "PySpark", "PyTorch",
                              "TensorFlow", "scikit-learn", "asyncio", "Celery", "Django", "Flask"]),
                          SkillGroup(category="Cloud", skills=["AWS", "Docker"])])
    notes = rules.shape_skills(resume, posting(must=["Python"]))
    assert listed(resume)[0] == ["Python", "SQL"]
    assert notes[-1].startswith("Skills: kept each row to one line, so left out ")


def test_the_main_frameworks_of_a_language():
    """What may follow a language into the Languages row code makes: its main frameworks and libraries, by any of its
    names ('Python 3', 'golang'), in lower case; none for SQL."""
    assert {"fastapi", "pydantic", "pytest", "pandas"} <= frameworks_of(["Python 3", "SQL"])
    assert frameworks_of(["golang"]) == {"grpc", "gin"} and frameworks_of(["SQL", "Bash"]) == set()
    assert {"react", "node.js", "next.js"} <= frameworks_of(["TypeScript"])


V44_ROWS = [  # what a model writes for the same post with prompt v44 (invented): one phrase slipped in
    SkillGroup(category="Languages", skills=["Python", "SQL", "TypeScript", "FastAPI", "Pydantic", "asyncio", "pytest",
                                             "pandas"]),
    SkillGroup(category="AI and LLMs", skills=["OpenAI", "LangGraph", "RAG", "LLM Evals", "Langfuse", "Deepgram",
                                               "Pipecat", "Voice Agent Evaluation"]),
    SkillGroup(category="Cloud and Data", skills=["AWS", "Docker", "Kubernetes", "PostgreSQL", "Redis", "Kafka",
                                                  "Terraform", "Amazon S3"]),
]


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_a_voice_post_gets_about_24_short_names_with_the_languages_row_first(paper):
    """The owner's case with prompt v44: 3 one-line rows of short names, 20 skills or more where the long phrases left
    room for only 14, the Languages row first; the phrase a bullet shows leaves."""
    style = design_style(paper)
    resume = voice_resume([group.model_copy(deep=True) for group in V44_ROWS])
    notes = rules.shape_skills(resume, VOICE_ANALYSIS, style)
    items = [item for group in resume.skills for item in group.skills]
    assert [group.category for group in resume.skills] == ["Languages", "AI and LLMs", "Cloud and Data"]
    assert resume.skills[0].skills[:3] == ["Python", "SQL", "TypeScript"] and 20 <= len(items) <= 27
    assert "Voice Agent Evaluation" not in items and not [item for item in items if rules._concept(item)]
    assert notes[0] == "Skills: left out phrases the bullets already show: Voice Agent Evaluation."
    assert drawn_rows(resume, style) == [1, 1, 1]


VOICE_POST = (
    "Senior Voice AI Engineer at Fabrikam (Remote). Build real-time voice agents for customer calls. Requirements: "
    "Python and SQL; Voice Agent Evaluation; AI System Evaluation; Large Language Models; LLM Tool Use; speech-to-text "
    "and text-to-speech; OpenAI and Docker on AWS. Nice to have: Kubernetes, Kafka, Redis."
)


@pytest.mark.parametrize("post", [PYTHON_POST, AI_POST, VOICE_POST], ids=["python", "ai", "voice"])
@pytest.mark.parametrize("paper,spelling", [("Letter", "us"), ("A4", "eu")])
def test_a_demo_run_prints_the_languages_row_first_each_row_on_one_line(router, db, post, paper, spelling):
    """The demo model writes the v44 shape: 'Languages' first (the post's language and SQL, then their frameworks),
    short names only; the PDF prints each row on one line."""
    db.set_settings({"paper_size": paper})
    result = asyncio.run(run_tailor(router, db, profile=person(), profile_id=None, jd=post, model_id="demo-concise",
                                    save=False, spelling=spelling))
    assert result.status == "ok"
    first = result.resume.skills[0]
    assert first.category == "Languages" and first.skills[:3] == ["Python", "SQL", "FastAPI"]
    assert drawn_rows(result.resume, result.style) == [1, 1, 1]
    lines = pdf_skill_lines(result.resume, result.style)
    assert len(lines) == 3 and lines[0].startswith("Languages: Python, SQL, FastAPI, ")
    items = [item for group in result.resume.skills for item in group.skills]
    assert not [item for item in items if rules._concept(item)] and len(items) >= 18
    assert not any(note.startswith("Skills:") for note in result.notes)  # each row filled, nothing cut
    assert result.prompt_version == "v57"


class OwnerLikeRows(LLMClient):
    """The demo model with a voice post's must-have phrases (all but 'AI System Evaluation', which no bullet shows, so
    no rewrite pass is asked for) and the rows a model wrote before v44 (OWNER_LIKE); its current job's bullets show
    three of the phrases."""

    def __init__(self, inner):
        self.inner = inner

    async def generate_structured(self, **kwargs):
        result = await self.inner.generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output":
            must = [term for term in VOICE_MUST if term != "AI System Evaluation"]
            result.data["jd_analysis"]["must_have_skills"] = must
            result.data["sections"]["skills"] = [group.model_dump() for group in OWNER_LIKE]
            result.data["sections"]["experience"][0]["bullets"][1:3] = VOICE_BULLETS
        return result


@pytest.mark.parametrize("paper,spelling", [("Letter", "us"), ("A4", "eu")])
def test_a_run_with_rows_like_the_owners_prints_the_languages_row_first(router, db, registry, paper, spelling):
    db.set_settings({"paper_size": paper})
    router.overrides["demo-concise"] = OwnerLikeRows(FakeClient(registry.get("demo-concise")))
    result = asyncio.run(run_tailor(router, db, profile=person(), profile_id=None, jd=VOICE_POST,
                                    model_id="demo-concise", save=False, spelling=spelling))
    assert result.status == "ok" and result.retries == 0
    lines = pdf_skill_lines(result.resume, result.style)
    assert len(lines) == 3 and lines[0] == "Languages: Python, SQL, TypeScript, FastAPI, Pydantic, pytest"
    assert drawn_rows(result.resume, result.style) == [1, 1, 1]
    assert not [note for note in result.notes if note.startswith("Skills: kept each row to one line")]
    printed = " ".join(lines)
    assert not [phrase for phrase in ("Voice Agent Evaluation", "LLM Tool Use", "Large Language Models")
                if phrase in printed]
    assert ("Skills: left out phrases the bullets already show: Voice Agent Evaluation, Large Language Models, LLM "
            "Tool Use.") in result.notes


MARKETING_POST = (
    "Marketing Analyst at Tailspin Toys. You will report on campaign results for the toy catalogue and find what lifts "
    "sales. Requirements: SQL, Google Analytics, Tableau, A/B testing, Excel, HubSpot and campaign reporting. Nice to "
    "have: Looker, Salesforce, Google Ads, segmentation, attribution."
)


def test_the_demo_writes_a_languages_row_only_for_work_built_in_code():
    """No language for the current job (work not built in code): no Languages row, though an item is 'SQL'."""
    assert languages_row(["SQL", "Tableau", "HubSpot"], None) == []
    assert languages_row(["SQL", "Tableau"], "Python")[:3] == ["Python", "SQL", "FastAPI"]


@pytest.mark.parametrize("paper,spelling", [("Letter", "us"), ("A4", "eu")])
def test_a_demo_run_for_work_not_built_in_code_writes_no_languages_row(router, db, paper, spelling):
    """A marketing analyst's run: SQL leads the first row with its tools, as before v44, and no 'Languages' row of
    one item takes a line of its own (that line could cost a bullet when the page is full)."""
    db.set_settings({"paper_size": paper})
    result = asyncio.run(run_tailor(router, db, profile=person(), profile_id=None, jd=MARKETING_POST,
                                    model_id="demo-concise", save=False, spelling=spelling))
    assert result.status == "ok" and result.retries == 0
    first = result.resume.skills[0]
    assert first.category == "Core Skills" and first.skills[0] == "SQL" and len(first.skills) > 1
    assert "Languages" not in [group.category for group in result.resume.skills]
    assert drawn_rows(result.resume, result.style) == [1] * len(result.resume.skills)


# ------------------------------------------------------------------ the phrase note after the rewrite pass
REPLAY = ("Build the call replay test suite in Python that replays 3,142 recorded calls before every release, cutting "
          "failed launches from 9 to 2.")  # VOICE_BULLETS' first, no longer saying 'voice agent evaluation'
PHRASES = ["Voice Agent Evaluation", "LLM Tool Use", "Large Language Models", "AI System Evaluation",
           "Speech Pipeline Optimization", "Call Quality Monitoring", "Dialogue Flow Design",
           "Prompt Regression Analysis", "Barge-In Detection Models", "Turn Taking Analysis"]


def test_the_rewrite_pass_keeps_the_note_of_phrases_the_fixed_draft_still_shows():
    """first_draft_notes: the revision starts from the skills as shape_skills left them, so a phrase a bullet showed
    stays out of them, and build() no longer sees it. The note keeps the phrases the fixed draft still shows, whatever
    else the revision changed in the skills, and goes when no bullet shows any of them."""
    draft = voice_resume([SkillGroup(category="AI and LLMs", skills=["OpenAI", "LangGraph", "Langfuse"])])
    note = rules.PHRASES_NOTE + "Voice Agent Evaluation, LLM Tool Use."
    fixed = draft.model_copy(deep=True)
    assert first_draft_notes([note], draft, fixed) == [note]
    fixed.skills[0].skills.append("Phoenix")  # a skill the first draft did not keep: the phrases are still out
    assert first_draft_notes([note], draft, fixed) == [note]
    fixed.experience[0].bullets[0] = REPLAY  # no bullet says 'voice agent evaluation' now
    assert first_draft_notes([note], draft, fixed) == [rules.PHRASES_NOTE + "LLM Tool Use."]
    fixed.experience[0].bullets[1] = "Design the call assistant on OpenAI models, booking 41% of callbacks alone."
    assert first_draft_notes([note], draft, fixed) == []


def test_a_phrase_note_is_read_back_only_as_shape_skills_writes_it():
    """rules.phrases_still_shown: a long note ('... and 2 more') stays as it is while the fixed draft shows each phrase
    it names, and keeps only the shown ones once it does not; a phrase the skills list again goes from it; a list it
    cannot read back (a phrase with a comma in it) and any other note give None."""
    resume = resume_with([SkillGroup(category="AI and LLMs", skills=["OpenAI", "LangGraph"])])
    resume.summary = "Leads " + ", ".join(PHRASES[:8]).lower() + " for 9 voice agents."
    note = rules.PHRASES_NOTE + ", ".join(PHRASES[:8]) + " and 2 more."
    assert rules.phrases_still_shown(note, resume) == note
    resume.summary = resume.summary.replace("voice agent evaluation, ", "")
    assert rules.phrases_still_shown(note, resume) == rules.PHRASES_NOTE + ", ".join(PHRASES[1:8]) + "."
    resume.skills[0].skills.append("LLM Tool Use")
    assert rules.phrases_still_shown(note, resume) == rules.PHRASES_NOTE + ", ".join(PHRASES[2:8]) + "."
    resume.summary += " Builds model serving (batch, online) pipelines."
    assert rules.phrases_still_shown(rules.PHRASES_NOTE + "Model Serving (Batch, Online) Pipelines.", resume) is None
    assert rules.phrases_still_shown("Skills: kept each row to one line, so left out Kafka.", resume) is None


class V44RowsToRewrite(LLMClient):
    """The demo model with the v44 rows (V44_ROWS: 'Voice Agent Evaluation', which a bullet shows) and the voice post's
    must-haves, among them 'AI System Evaluation', which no bullet shows, so the one rewrite pass runs. Its revision
    keeps the current job's two voice bullets, or writes `bullet` for the first of them; `renames` are its skill
    changes."""

    def __init__(self, inner, bullet: str | None, renames: list[tuple[str, str]]):
        self.inner, self.bullet, self.renames = inner, bullet, renames

    async def generate_structured(self, **kwargs):
        result = await self.inner.generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output":
            result.data["jd_analysis"]["must_have_skills"] = list(VOICE_MUST)
            result.data["sections"]["skills"] = [group.model_dump() for group in V44_ROWS]
            result.data["sections"]["experience"][0]["bullets"][1:3] = VOICE_BULLETS
        if kwargs["schema_name"] == "tailor_revision":
            result.data["skill_changes"] = [{"old": old, "new": new} for old, new in self.renames]
            changes = [change for change in result.data["bullets"]
                       if change["company_index"] != 0 or change["bullet_index"] not in (1, 2)]
            if self.bullet is not None:
                changes.append({"company_index": 0, "bullet_index": 1, "text": self.bullet})
            result.data["bullets"] = changes
        return result


@pytest.mark.parametrize("bullet,renames,noted", [
    (None, [], True),  # the revision keeps the voice bullets and the skills
    (None, [("Langfuse", "Phoenix")], True),  # it renames another skill: the phrase is still out, a bullet shows it
    (REPLAY, [], False),  # it takes the phrase out of its bullet: no note may say a bullet shows it
], ids=["kept", "renamed", "rewritten"])
@pytest.mark.parametrize("paper,spelling", [("Letter", "us"), ("A4", "eu")])
def test_after_the_rewrite_pass_the_phrase_note_names_what_the_bullets_still_show(router, db, registry, paper,
                                                                                  spelling, bullet, renames, noted):
    """A whole run with the one rewrite pass: the Format notes still say that a phrase a bullet shows left the skills
    (it is still out of them), also when the revision renamed another skill, and never once the revision took the
    phrase out of its bullet."""
    db.set_settings({"paper_size": paper})
    router.overrides["demo-concise"] = V44RowsToRewrite(FakeClient(registry.get("demo-concise")), bullet, renames)
    result = asyncio.run(run_tailor(router, db, profile=person(), profile_id=None, jd=VOICE_POST,
                                    model_id="demo-concise", save=False, spelling=spelling))
    assert result.status == "ok" and result.retries == 1  # the rewrite pass ran
    items = [item for group in result.resume.skills for item in group.skills]
    assert "Voice Agent Evaluation" not in items and ("Phoenix" in items) is bool(renames)
    assert rules._shown(validate.evidence_text(result.resume), "Voice Agent Evaluation") is noted
    phrase_note = "Skills: left out phrases the bullets already show: "  # as the Format notes print it
    expected = [phrase_note + "Voice Agent Evaluation."] if noted else []
    assert [note for note in result.notes if note.startswith(phrase_note)] == expected
