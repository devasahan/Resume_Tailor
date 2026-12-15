"""The top of the resume backs the title, and no text ends on a short last line (prompt v56, item 17 part 3: the owner's
choices after a real new resume).

(a) "The headline is too simple": the line under the name printed only "Senior AI Platform Engineer | RAG", because the
app left out 3 of the model's 4 areas. The prompt now asks for 6 short areas, the most important first, and when fewer
than 4 pass the app's checks, the app fills the line from the post's must-haves, then its keywords, that the summary or
a bullet shows, each passing the same checks. (b) "Do the other parts of the summary support the title?": after the
title, every part of the summary backs it (its level, its field, its kind of work), and when the title's field started
later in the career, the summary gives the years in it from the "Years since" line of the facts, even when the post's
narrower area (LLM agents) started later; "now" then introduces that narrower area. (c) "So many gaps at the end of the
sentence": every bullet fills one full line or two full lines, and the summary's last line is nearly full. The app
measures each text as the PDF prints it, and the rewrite pass names each one that ends short, with how many words to
add or cut. Runs made before keep their own rules. Every person, employer, post and figure here is invented."""
import asyncio
import io
import math
import re

import pytest
from pypdf import PdfReader

from app import prompts
from app.llm import fake_client
from app.llm.fake_client import FakeClient
from app.pipeline import facts, rules, tailor, validate
from app.pipeline.fit import styles
from app.pipeline.page_fit import design_style, plan_style
from app.render import pdf as pdf_module
from app.render.pdf import (
    MEDIUM,
    REGULAR,
    Run,
    render_resume_pdf,
    text_width,
    title_line,
    wrap_runs,
)
from app.schemas import (
    Company,
    Contact,
    Education,
    JDAnalysis,
    Profile,
    Resume,
    ResumeExperience,
    SkillGroup,
)

from .test_first_try import (  # noqa: F401 (the short_limit fixture)
    SKIPPED,
    Counted,
    demo,
    rounded,
    short_limit_setting,
)
from .test_job_match import HEALTH_POST, run, taylor

PAPERS = ("Letter", "A4")

# ------------------------------------------------------------------ hand-built texts, measured on both papers
# a bullet that ends its second line short (about a third of the line), one that fills both lines, a short one-line
# bullet and a full one-line bullet, the same on Letter and on A4
SHORT_TWO = ("Rebuilt the order sync service behind the partner REST API in Go with idempotent retries, cutting failed "
             "partner syncs from 41 to 6 a week.")
FULL_TWO = ("Added contract tests to every partner webhook and wrote the runbook the on-call engineers used during "
            "incidents, cutting pages from 23 to 9 a month for the support team and its leads.")
SHORT_ONE = "Moved the nightly billing jobs to Airflow on AWS."
FULL_ONE = "Moved the nightly billing jobs to Airflow on AWS, cutting missed invoice runs from 9 to 2 a month."
# a summary of 3 lines whose last one is short on both papers
SHORT_SUMMARY = ("Senior Backend Engineer with 9+ years of experience building order and billing APIs for retail "
                 "companies. Built Go and PostgreSQL services on AWS in production, cutting failed partner syncs from "
                 "41 to 6 a week. Rolled out contract tests to 14 partner teams.")
JOBS = [("Northwind Labs", "Mar 2022", "Present"), ("Bluefin Commerce", "Jun 2019", "Feb 2022"),
        ("Contoso", "Jul 2016", "May 2019"), ("Fabrikam", "Jan 2014", "Jun 2016"),
        ("Tailspin Toys", "Jun 2012", "Dec 2013")]


def person(jobs: int = 2) -> Profile:
    return Profile(
        name="Taylor Quinn", contact=Contact(email="taylor@example.com", phone="(555) 010-2030", location="Austin, TX"),
        companies=[Company(name=name, start=start, end=end, mode="Remote") for name, start, end in JOBS[:jobs]],
        education=[Education(school="Tailspin University", degree="B.S.", field="Computer Science", end="2012")])


def hand_built(jobs: int = 2, summary: str = SHORT_SUMMARY) -> Resume:
    """Northwind Labs holds the four bullets; every older job one full two-line bullet."""
    first = [SHORT_TWO, FULL_TWO, SHORT_ONE, FULL_ONE]
    return Resume(
        profile=person(jobs), headline="Senior Backend Engineer", summary=summary,
        skills=[SkillGroup(category="Languages", skills=["Go", "Python", "SQL"])],
        experience=[ResumeExperience(company_index=i, job_title="Senior Backend Engineer" if not i else "Engineer",
                                     bullets=first if not i else [FULL_TWO]) for i in range(jobs)])


def wrapped(text: str, paper: str, bullet: bool = True) -> tuple[list[str], float, float]:
    """(the text's lines, its line's width, the size) as the renderer wraps it at the design's sizes."""
    sheet = pdf_module._resume_page(design_style(paper))
    width = sheet.width - sheet.text_x if bullet else sheet.width
    lines = ["".join(piece.text for piece in line) for line in wrap_runs([Run(text)], width, sheet.size)]
    return lines, width, sheet.size


def fill_of(text: str, paper: str, bullet: bool = True) -> float:
    lines, width, size = wrapped(text, paper, bullet)
    return text_width(lines[-1], REGULAR, size) / width


@pytest.mark.parametrize("paper", PAPERS)
def test_the_texts_end_as_this_file_says(paper):
    """The renderer's own wrap: the hand-built texts end short or full on both papers."""
    assert len(wrapped(SHORT_TWO, paper)[0]) == 2 and fill_of(SHORT_TWO, paper) < 0.5
    assert len(wrapped(FULL_TWO, paper)[0]) == 2 and fill_of(FULL_TWO, paper) > 0.8
    assert len(wrapped(SHORT_ONE, paper)[0]) == 1 and fill_of(SHORT_ONE, paper) < 0.6
    assert len(wrapped(FULL_ONE, paper)[0]) == 1 and fill_of(FULL_ONE, paper) > 0.85
    assert len(wrapped(SHORT_SUMMARY, paper, False)[0]) == 3 and fill_of(SHORT_SUMMARY, paper, False) < 0.65


# ------------------------------------------------------------------ 3. the measure
@pytest.mark.parametrize("jobs", [2, 5], ids=["one page", "two pages"])
@pytest.mark.parametrize("paper", PAPERS)
def test_the_measure_finds_each_text_that_ends_short(paper, jobs):
    resume = hand_built(jobs)
    assert rules.FULL_LINE == 0.7
    style = plan_style(paper, 2 if jobs == 5 else 1, jobs)
    short = rules.short_endings(resume, paper, style)
    # the summary first, then the bullets in order, each named as the draft numbers it
    assert [(e.company_index, e.index) for e in short] == [(None, None), (0, 0), (0, 2)]
    summary, two, one = short
    assert (len(summary.lines), len(two.lines), len(one.lines)) == (3, 2, 1)
    assert summary.fill == pytest.approx(fill_of(SHORT_SUMMARY, paper, False))
    assert two.fill == pytest.approx(fill_of(SHORT_TWO, paper)) and one.fill == pytest.approx(fill_of(SHORT_ONE, paper))
    assert all(ending.fill < rules.FULL_LINE for ending in short)
    every = rules.text_endings(resume, paper, style)
    assert len(every) == 1 + sum(len(exp.bullets) for exp in resume.experience)
    assert [e for e in every if e.fill < rules.FULL_LINE] == short
    full = {(e.company_index, e.index): e for e in every}
    assert full[(0, 1)].fill >= rules.FULL_LINE and full[(0, 3)].fill >= rules.FULL_LINE
    assert all(full[(i, 0)].fill >= rules.FULL_LINE for i in range(1, jobs))  # each older job's full bullet


@pytest.mark.parametrize("paper", PAPERS)
def test_the_counts_say_how_many_words_to_add_or_cut(paper):
    """Words to add bring the last line to about 90% of its width, and words to cut end the text one line sooner, both
    from the text's own average word width; a one-line text has nothing to cut."""
    resume = hand_built()
    endings = {(e.company_index, e.index): e for e in rules.text_endings(resume, paper)}
    assert rules.FILL_AIM == 0.9
    for key, text, bullet in (((None, None), SHORT_SUMMARY, False), ((0, 0), SHORT_TWO, True),
                              ((0, 2), SHORT_ONE, True)):
        lines, width, size = wrapped(text, paper, bullet)
        last = text_width(lines[-1], REGULAR, size)
        average = text_width(text, REGULAR, size) / len(text.split())
        ending = endings[key]
        assert ending.lines == tuple(lines)
        assert ending.add == math.ceil((rules.FILL_AIM * width - last) / average)
        assert ending.cut == (math.ceil(last / average) if len(lines) > 1 else 0)
    assert endings[(0, 0)].add > 0 and endings[(0, 0)].cut > 0 and endings[(0, 2)].cut == 0
    # words of the text's own average width: as many as the short second line is wide, and the words that fill it
    two = endings[(0, 0)]
    lines, width, size = wrapped(SHORT_TWO, paper)
    average = text_width(SHORT_TWO, REGULAR, size) / len(SHORT_TWO.split())
    assert (two.cut - 1) * average < text_width(lines[-1], REGULAR, size) <= two.cut * average
    assert (two.fill * width + two.add * average) / width >= rules.FILL_AIM


def pdf_lines(pdf: bytes) -> list[str]:
    reader = PdfReader(io.BytesIO(pdf))
    return [line.removeprefix("\u2022 ") for page in reader.pages for line in page.extract_text().splitlines()]


@pytest.mark.parametrize("jobs", [2, 5], ids=["one page", "two pages"])
@pytest.mark.parametrize("paper", PAPERS)
def test_the_measure_agrees_with_the_pdf_as_drawn(paper, jobs):
    """Each text's lines, as the measure reads them, are the lines the PDF prints, in order, on every page."""
    resume = hand_built(jobs)
    style = plan_style(paper, 2 if jobs == 5 else 1, jobs)
    pdf, pages = render_resume_pdf(resume, style)
    assert pages == (2 if jobs == 5 else 1)
    printed = pdf_lines(pdf)
    at = 0
    endings = rules.text_endings(resume, paper, style)
    for ending in endings:
        for line in ending.lines:
            at = printed.index(line, at) + 1  # found in order, each after the one before
    assert sum(len(e.lines) for e in endings) == 3 + 6 + 2 * (jobs - 1)


def test_the_measure_reads_a_saved_runs_own_style():
    """A smaller step of the size ladder holds more on a line: the same text ends elsewhere."""
    resume = hand_built()
    design, smaller = styles("Letter", 2)[0], styles("Letter", 2)[-1]
    assert design.font_pt > smaller.font_pt
    big = {(e.company_index, e.index): e.fill for e in rules.text_endings(resume, "Letter", design)}
    small = {(e.company_index, e.index): e.fill for e in rules.text_endings(resume, "Letter", smaller)}
    assert big != small


# ------------------------------------------------------------------ 3. the rewrite pass names each text that ends short
def shortened(text: str, bullet: bool = True) -> str:
    """The text cut to its first clause, then by its last words (never one in capitals, such as a language), until its
    last line is short on Letter."""
    text = text.split(", ")[0].rstrip(".") + "."
    words = text.rstrip(".").split()
    while (fill_of(text, "Letter", bullet) >= 0.6 or len(wrapped(text, "Letter", bullet)[0]) > (1 if bullet else 4)) \
            and len(words) > 4 and not words[-1][:1].isupper():
        words = words[:-1]
        text = " ".join(words).rstrip(",") + "."
    return text


def short_draft(bullets: int, summary: bool):
    """A first draft whose first `bullets` bullets of the most recent job end short, and, with `summary`, a summary
    whose last line is short."""
    def change(data: dict) -> None:
        sections = data["sections"]
        job = sections["experience"][0]
        job["bullets"] = [shortened(b) if n < bullets else b for n, b in enumerate(job["bullets"])]
        if summary:
            head = ". ".join(sections["summary"].split(". ")[:2]).rstrip(".") + "."
            endings = ("Led 3 engineers.", "Rolled out the checks to 14 teams.",
                       "Rolled out the shared checks to 14 product teams.",
                       "Rolled out the shared pipeline checks to 14 product teams across the company.")
            sections["summary"] = next(text for text in (f"{head} {ending}" for ending in endings)
                                       if fill_of(text, "Letter", False) < 0.6)
    return change


def short_lines_of(text: str) -> list[str]:
    return re.findall(r"(?:Northwind Labs bullet \[\d\]|The summary) ends its [^:]*: [^.]*\.", text)


def test_the_rewrite_names_each_short_text_with_its_counts(router, registry, db, monkeypatch):
    db.set_settings({"resume_time_limit_s": 0})  # no limit: the rewrite runs
    seen = []
    original = rules.short_endings

    def recorded(resume, *args, **kw):
        found = original(resume, *args, **kw)
        seen.append((resume.model_copy(deep=True), found))
        return found

    monkeypatch.setattr(rules, "short_endings", recorded)
    client = demo(router, registry, short_draft(2, True))
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", "tailor_revision"]
    revision = client.revision()
    draft, found = seen[0]
    named = [e for e in found if e.company_index is None or len(e.lines) <= rules.MAX_BULLET_LINES]
    assert any(e.company_index is None for e in named) and sum(e.company_index == 0 for e in named) >= 2
    for ending in named:
        assert tailor.short_ending_fix(ending, draft) in revision
    assert len(short_lines_of(revision)) == len(named)


def test_the_rewrite_lines_name_each_kind_of_text():
    resume = hand_built()
    endings = {(e.company_index, e.index): e for e in rules.text_endings(resume, "Letter")}
    two, one, summary = endings[(0, 0)], endings[(0, 2)], endings[(None, None)]
    assert tailor.short_ending_fix(two, resume) == (
        f"Northwind Labs bullet [0] ends its second line at {round(two.fill * 100)}% of the line: add about {two.add} "
        f"words (more of the how or the result) or cut about {two.cut} so it ends on one line.")
    assert tailor.short_ending_fix(one, resume) == (
        f"Northwind Labs bullet [2] ends its first line at {round(one.fill * 100)}% of the line: add about {one.add} "
        "words (more of the how or the result) so it fills the line.")
    assert tailor.short_ending_fix(summary, resume) == (
        f"The summary ends its third line at {round(summary.fill * 100)}% of the line: add about {summary.add} words "
        f"or cut about {summary.cut} so it ends on two lines, keeping its 3 sentences and 4 lines at most.")


@pytest.mark.parametrize(("bullets", "summary"), [(0, True), (3, False)], ids=["the summary", "3 bullets"])
def test_the_rewrite_runs_past_the_time_limit_for_the_summary_or_3_bullets(router, registry, short_limit, bullets,
                                                                           summary):
    client = demo(router, registry, short_draft(bullets, summary))
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", "tailor_revision"]
    assert not any(SKIPPED in note for note in result.notes)
    assert short_lines_of(client.revision())


@pytest.mark.parametrize("bullets", [1, 2])
def test_one_or_two_short_bullets_keep_the_time_limit(router, registry, short_limit, bullets):
    """Two round guesses, polish, ask for the pass, and 1 or 2 bullets that end short go along with them: the pass
    keeps the time limit, so at the limit it is skipped, with its note."""
    def change(data: dict) -> None:
        rounded(data)
        job = data["sections"]["experience"][0]
        job["bullets"] = [shortened(b) if 0 < n <= bullets else b for n, b in enumerate(job["bullets"])]

    client = demo(router, registry, change)
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output"]
    assert any(SKIPPED in note for note in result.notes)
    assert sum(e.company_index == 0 for e in rules.short_endings(result.resume, "Letter", result.style)) == bullets


def test_one_short_bullet_alone_asks_for_no_rewrite(router, registry, db):
    """1 or 2 bullets that end short are polish, named only along with other fixes (as one 3-line bullet is): a draft
    whose only problem is one costs no rewrite, even with no time limit."""
    def change(data: dict) -> None:
        job = data["sections"]["experience"][0]
        job["bullets"][3] = shortened(job["bullets"][3])

    db.set_settings({"resume_time_limit_s": 0})
    client = demo(router, registry, change)
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output"]
    assert [(e.company_index, e.index) for e in rules.short_endings(result.resume, "Letter", result.style)] == [(0, 3)]


# ------------------------------------------------------------------ the prompt (v56)
def section(text: str, name: str) -> str:
    start = text.index(f"\n{name}: ") + 1
    return text[start:text.index("\n\n", start)]


def bullet_rule(text: str) -> str:
    start = text.index("\nBULLETS: ") + 1
    return text[start:text.index("\n", start)]


def test_the_version_is_v56_and_gates_the_new_rules():
    assert prompts.PROMPT_VERSION == "v56" and validate.FULL_LINES == 56
    assert validate.made_since("v56", validate.FULL_LINES) and not validate.made_since("v55", validate.FULL_LINES)
    assert validate.full_lines(None) and validate.full_lines("v56") and not validate.full_lines("v55")


def targets(paper: str) -> dict[str, str]:
    bullet, summary = rules.line_chars(paper)
    near = math.ceil(rules.FULL_LINE * bullet)
    last = math.ceil(rules.FULL_LINE * summary)
    return {"bullet": str(bullet), "one": f"{near}-{bullet}", "two": f"{bullet + near}-{2 * bullet}",
            "summary": str(summary), "three": f"{2 * summary + last}-{3 * summary}",
            "four": f"{3 * summary + last}-{4 * summary}"}


def test_the_line_targets_come_from_measured_widths():
    letter, a4 = rules.line_chars("Letter"), rules.line_chars("A4")
    assert 90 <= letter[0] <= 115 and 90 <= letter[1] <= 120
    assert a4[0] < letter[0] and a4[1] < letter[1]  # A4 is narrower
    assert letter[0] < letter[1]  # a bullet's text starts after its marker
    sheet = pdf_module._resume_page(design_style("Letter"))
    average = text_width(rules.LINE_SAMPLE, REGULAR, sheet.size) / len(rules.LINE_SAMPLE)
    assert letter == (int((sheet.width - sheet.text_x) / average), int(sheet.width / average))


@pytest.mark.parametrize("paper", PAPERS)
@pytest.mark.parametrize("plan", ["A", "B"])
@pytest.mark.parametrize("metrics", ["estimate", "hints_only"])
def test_the_bullets_and_summary_rules_give_the_line_targets(paper, plan, metrics):
    text = prompts.tailor_system(metrics, plan=plan, paper=paper)
    numbers = targets(paper)
    assert (
        "Each bullet is one sentence that fills one full line or two full lines, never three: a bullet line holds "
        f"about {numbers['bullet']} characters with spaces on this resume's paper, so a bullet has about "
        f"{numbers['one']} characters (one line) or {numbers['two']} (two lines), its last line at least about 70% "
        "full, never a few words alone on it. It is built as: strong verb + WHAT, specifically") in bullet_rule(text)
    summary = section(text, "SUMMARY")
    assert (f"A summary line holds about {numbers['summary']} characters with spaces on this resume's paper: keep the "
            f"3 sentences and 4 lines at most, about {numbers['three']} characters (three lines) or {numbers['four']} "
            "(four lines), so the last line is nearly full (at least about 70% of a line), never a few words alone on "
            "it.") in summary
    assert "does not fill one or two full lines (its last line at least about 70% full)" in text  # step 4
    assert "15-22" not in text and "15 or over 22" not in text and "{{" not in text
    assert "lengths differ within the range" not in text


@pytest.mark.parametrize("paper", PAPERS)
@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_fix_round_gives_the_same_line_targets(paper, plan):
    numbers = targets(paper)
    analysis = JDAnalysis(target_role="Senior Data Engineer", seniority="Senior", domain="Healthcare",
                          must_have_skills=["SQL"], nice_to_have_skills=[], keywords=["SQL"])
    text = prompts.revise_user(HEALTH_POST, person().companies, "", "", analysis=analysis, plan=[], draft="D",
                               problems="P", plan_mode=plan, paper=paper)
    assert ("each bullet fills one full line or two full lines, never three (a bullet line holds about "
            f"{numbers['bullet']} characters with spaces: about {numbers['one']} characters, or {numbers['two']}), and "
            "the summary keeps its 3 sentences and 4 lines at most with its last line nearly full (a summary line "
            f"holds about {numbers['summary']} characters: about {numbers['three']} characters, or "
            f"{numbers['four']});") in text
    assert ("- specialties: the complete new list (6 short areas, the most important first), or [] to keep the "
            "draft's.") in text
    assert "(4 short areas)" not in text and "15-22" not in text and "{{" not in text


def test_no_word_range_is_left_in_a_new_runs_prompts():
    shorter = prompts.tailor_user(HEALTH_POST, person().companies, "", "", shorten=True)
    assert "15-22" not in shorter and "15-22" not in prompts.SHORTEN_NOTE
    assert "Keep every bullet to one or two full lines and the summary at 45-60 words" in prompts.SHORTEN_NOTE


@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_specialties_rule_asks_for_6_areas(plan):
    rule = section(prompts.tailor_system("estimate", plan=plan), "SPECIALTIES")
    assert rule.startswith(
        "SPECIALTIES: `specialties` holds 6 short areas, the most important first: the app prints the first 4 that "
        "pass its checks after the headline on the line under the name, as many as fit on one line (\"Senior Data "
        "Engineer | Data Platforms | Streaming Pipelines | Snowflake | Healthcare\").")
    assert "holds 4 short areas" not in rule and "The app leaves the last one out" not in rule
    assert ("Never the title or its level, a special title's specialty (see COMMON TITLE), a quality "
            '("Leadership"), a certification, or a tool no bullet shows.') in rule


@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_summary_backs_its_title(plan):
    summary = section(prompts.tailor_system("estimate", plan=plan), "SUMMARY")
    assert ("After the title, every part of the summary backs it, for any title, with what the bullets show: its "
            "level (Senior: what the candidate owned, designed or led; Lead: leading a team; Staff or Principal: "
            "direction across teams), its field (AI, Data, Backend, Front End, Mobile, Security, DevOps and so on) and "
            "its kind of work (Platform: shared services or tools that other teams or products build on; Full-Stack: "
            "both sides). A part that backs none of these, or a vague tail (\"covering CI/CD and security\"), is left "
            "out.") in summary


@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_summary_gives_the_years_in_the_titles_field(plan):
    first = next(line for line in section(prompts.tailor_system("estimate", plan=plan), "SUMMARY").splitlines()
                 if line.startswith("(1) "))
    for phrase in (
        ("when the title's field (AI, Data, Backend and so on) started later in the career, the years in that field "
         'go before that phrase: the figure of the "Years since" line of <candidate_facts> for the job where it '
         "started, exactly as written, when that job did the field's work from its start (its title or its bullets "
         "show it), as did every later job, and the figure is at least the years the JD asks for"),
        '("Senior AI Platform Engineer with 7+ years of experience and 5+ years building production AI systems")',
        ('also when the JD\'s narrower area (such as LLM agents) started later still: "now" then introduces that '
         'narrower area after the phrase (", now building LLM agents"), whose own years count only from its start '
         "(LLM work only from 2023), so it never gets a figure of its own"),
        ("when the field started later but no figure fits (it began partway through a job, or the figure is under the "
         'years the JD asks for), "now" goes before that phrase ("10+ years of experience, now building LLM agents"), '
         "so the total years never read as years in that field; a figure the line does not give is never written;"),
    ):
        assert phrase in first, phrase
    assert "only when the JD's main area started later in the career" not in first
    assert facts.SINCE_USE == (
        "Use one only as the years in the field of the headline's title (such as AI or Data), exactly as written, and "
        "only when that field started later in the career, that job did the field's work from its start and every "
        "later job did too, and the figure is at least the years the job post asks for; otherwise state no years in "
        "that field.")


# ------------------------------------------------------------------ 2. the line under the name is filled
POST = JDAnalysis(
    target_role="Senior AI Platform Engineer", general_role="AI Platform Engineer", seniority="Senior",
    domain="Fintech",
    must_have_skills=["Senior", "Leadership", "AWS Certified Solutions Architect", "Kubernetes", "agentic AI",
                      "data platform", "RAG", "Python"],
    nice_to_have_skills=[], keywords=["PostgreSQL", "gRPC", "Healthcare", "model serving", "Terraform"])
CERTIFICATION = ["AWS Certified Solutions Architect"]
PLATFORM_SUMMARY = ("Senior AI Platform Engineer with 7+ years of experience and 5+ years building production AI "
                    "systems, now building agentic AI services for fintech companies. Built the data platform and the "
                    "RAG services in Python on Kubernetes, cutting answer times from 9 to 4 seconds. Led 3 engineers "
                    "who rolled out the platform to 14 product teams.")
PLATFORM_BULLETS = [
    "Built the RAG services in Python behind the support assistant, cutting answer times from 9 to 4 seconds.",
    "Moved the feature store onto PostgreSQL with gRPC endpoints, so model serving stayed under 80 ms for every team.",
]


def platform_resume(specialties: list[str]) -> Resume:
    return Resume(
        profile=person(), headline="Senior AI Platform Engineer", specialties=specialties, summary=PLATFORM_SUMMARY,
        skills=[SkillGroup(category="Languages", skills=["Python", "SQL"])],
        experience=[ResumeExperience(company_index=0, job_title="Senior AI Platform Engineer",
                                     bullets=list(PLATFORM_BULLETS)),
                    ResumeExperience(company_index=1, job_title="AI Platform Engineer", bullets=[FULL_TWO])])


def filled(resume: Resume, version: str | None = None, analysis: JDAnalysis = POST, special: str = "") -> list[str]:
    """clean_specialties, then fill_specialties, as a run reads them."""
    notes = rules.clean_specialties(resume, CERTIFICATION, special, version, domain=analysis.domain)
    return notes + rules.fill_specialties(resume, analysis, CERTIFICATION, special, version, domain=analysis.domain)


def test_a_line_whose_areas_mostly_fail_is_filled_to_4_from_the_posts_must_haves():
    """The owner's line: the model's areas were a title, a level, an industry the job is not in and one area that
    passes. The app fills the line from the post's must-haves, in the post's order, that the summary or a bullet
    shows: never a level, a quality, a certification or a tool only the summary shows ('Kubernetes'), and a lowercase
    term takes capitals ('agentic AI' -> 'Agentic AI', 'data platform' -> 'Data Platform'); 'RAG' stays as written."""
    resume = platform_resume(["AI Platform Engineer", "Senior", "Healthcare", "RAG"])
    notes = filled(resume)
    assert resume.specialties == ["RAG", "Agentic AI", "Data Platform", "Python"]
    assert notes[0].startswith(rules.SPECIALTIES_NOTE)  # what was left out, as before
    assert notes[1:] == [("Specialties: added 'Agentic AI', 'Data Platform' and 'Python' from the job post, as the "
                          "summary or a bullet shows them.")]


def test_the_keywords_fill_after_the_must_haves_and_names_keep_their_capitals():
    """With the must-haves used up, the keywords fill in the post's order: never an industry the job is not in
    ('Healthcare', a fintech job), a tool only when a bullet shows it ('PostgreSQL', 'gRPC' are in a bullet;
    'Terraform' is nowhere)."""
    analysis = POST.model_copy(update={"must_have_skills": ["Senior", "RAG"]})
    resume = platform_resume([])
    notes = filled(resume, analysis=analysis)
    assert resume.specialties == ["RAG", "PostgreSQL", "gRPC", "Model Serving"]
    assert notes == [("Specialties: added 'RAG', 'PostgreSQL', 'gRPC' and 'Model Serving' from the job post, as the "
                      "summary or a bullet shows them.")]


def test_a_full_line_and_a_run_made_before_v56_are_left_as_they_are():
    resume = platform_resume(["RAG", "Data Platforms", "Kubernetes Operators", "Model Serving"])
    resume.summary += " Wrote Kubernetes Operators and the data platforms behind them."
    assert filled(resume) == [] and len(resume.specialties) == 4
    old = platform_resume(["AI Platform Engineer", "Senior", "Healthcare", "RAG"])
    notes = filled(old, "v55")
    assert old.specialties == ["RAG"] and not any(n.startswith("Specialties: added") for n in notes)


def test_a_special_titles_specialty_and_a_repeat_never_fill():
    analysis = POST.model_copy(update={"must_have_skills": ["RAG", "voice agents", "Python"],
                                       "keywords": ["Python", "data platform"]})
    resume = platform_resume(["python"])
    resume.summary += " Built voice agents on the same platform."
    filled(resume, analysis=analysis, special="Voice")
    assert resume.specialties == ["python", "RAG", "Data Platform"]


def test_an_employers_name_never_fills_the_line():
    """An analysis may list the hiring company's name as a keyword: it is no area, nor is one of the person's
    employers."""
    analysis = POST.model_copy(update={"company": "Fabrikam", "keywords": [],
                                       "must_have_skills": ["Fabrikam", "Northwind Labs", "RAG"]})
    resume = platform_resume([])
    resume.summary += " Built RAG search for Fabrikam and Northwind Labs."
    filled(resume, analysis=analysis)
    assert resume.specialties == ["RAG"]


@pytest.mark.parametrize("paper", PAPERS)
def test_the_width_rule_still_leaves_off_the_last_ones_that_do_not_fit(paper):
    analysis = POST.model_copy(update={"must_have_skills": [
        "retrieval and ranking systems", "model serving platform", "feature store pipelines", "agentic AI"],
        "keywords": []})
    resume = platform_resume([])
    resume.summary += (" Built the retrieval and ranking systems, the model serving platform and the feature store "
                       "pipelines.")
    filled(resume, analysis=analysis)
    assert resume.specialties == ["Retrieval and Ranking Systems", "Model Serving Platform", "Feature Store Pipelines",
                                  "Agentic AI"]
    sheet = pdf_module._resume_page(design_style(paper))
    runs, _size = title_line(resume.headline, resume.specialties, sheet.size, sheet.width)
    shown = "".join(run.text for run in runs)
    assert text_width(shown, MEDIUM, sheet.size) <= sheet.width < text_width(
        " | ".join([resume.headline, *resume.specialties]), MEDIUM, sheet.size)
    assert shown.startswith("Senior AI Platform Engineer | Retrieval and Ranking Systems | ")


KEEP_ALL = {"headline": "", "specialties": [], "summary": "", "titles": [], "bullets": [], "skill_changes": []}


def test_a_run_fills_the_line_and_notes_what_it_added(router, registry, db):
    """A whole run whose draft names only areas that fail: the line under the name gets 4 from the post (a rewrite
    pass, if any, changes nothing)."""
    def change(data: dict) -> None:
        data["sections"]["specialties"] = ["Senior Data Engineer", "Leadership", "Banking"]

    db.set_settings({"resume_time_limit_s": 0})
    router.overrides["demo-concise"] = Counted(FakeClient(registry.get("demo-concise")), change, KEEP_ALL)
    result = run(router, registry)
    assert result.status == "ok" and len(result.resume.specialties) == 4
    terms = [term.casefold() for term in result.analysis.must_have_skills + result.analysis.keywords]
    assert all(item.casefold() in terms for item in result.resume.specialties)
    assert any(note.startswith("Specialties: added ") for note in result.notes)


# ------------------------------------------------------------------ the demo writes full lines
@pytest.mark.parametrize("metrics", ["estimate", "hints_only"])
@pytest.mark.parametrize("paper", PAPERS)
@pytest.mark.parametrize("plan", ["A", "B"])
def test_a_demo_runs_bullets_and_summary_all_end_at_least_70_percent_full(router, registry, db, plan, paper,
                                                                          metrics):
    db.set_settings({"paper_size": paper, "metrics_mode": metrics})
    result = run(router, registry, plan=plan)
    assert result.status == "ok", result.error
    endings = rules.text_endings(result.resume, paper, result.style)
    assert [(e.company_index, e.index, round(e.fill, 2)) for e in endings if e.fill < rules.FULL_LINE] == []
    assert all(len(e.lines) <= rules.MAX_BULLET_LINES for e in endings[1:]) and len(endings[0].lines) <= 4


@pytest.mark.parametrize("plan", ["A", "B"])
def test_a_two_page_demo_run_ends_every_text_full(router, registry, db, plan):
    from .test_stronger_summary import DATA_POST
    from .test_stronger_summary import taylor as six_jobs

    result = asyncio.run(tailor.run_tailor(router, db, profile=six_jobs(6), profile_id=None, jd=DATA_POST,
                                           model_id="demo-concise", save=False, plan=plan))
    assert result.status == "ok" and result.pages == 2, result.error
    assert [e for e in rules.text_endings(result.resume, "Letter", result.style) if e.fill < rules.FULL_LINE] == []


# ------------------------------------------------------------------ 1. an early AI job: the years in the field
AI_JOBS = [("Northwind Labs", "Senior AI Engineer", "Mar 2023", "Present",
            "Built LLM agents in Python for the support assistant, cutting answer times from 9 to 4 seconds."),
           ("Bluefin Commerce", "AI Engineer", "Jun 2021", "Feb 2023",
            "Shipped the document search models on AWS for the claims team."),
           ("Contoso", "Machine Learning Engineer", "Jun 2019", "May 2021",
            "Trained the fraud models in Python and moved them to production on Docker.")]
AI_POST = ("Senior AI Engineer at Fabrikam. You will build LLM agents and RAG search with Python, Machine Learning, "
           "Docker, Kubernetes and AWS, ship them through CI/CD and track experiments in SQL. 3+ years of experience "
           "with LLM applications required.")


def ai_profile() -> Profile:
    return Profile(
        name="Taylor Quinn", contact=Contact(email="taylor@example.com", phone="(555) 010-2030"),
        companies=[Company(name=name, job_title=title, start=start, end=end, mode="Remote", bullets=[bullet])
                   for name, title, start, end, bullet in AI_JOBS],
        education=[Education(school="Tailspin University", degree="B.S.", end="2019")])


def test_a_demo_run_with_an_early_ai_job_gives_the_years_in_the_field(router, registry, db):
    """AI Engineer titles since Jun 2021, LLM work only since 2023: the summary gives the years since the first AI
    Engineer job, a figure of the facts' 'Years since' line, and the app's own summary checks accept it."""
    result = asyncio.run(tailor.run_tailor(router, db, profile=ai_profile(), profile_id=None, jd=AI_POST,
                                           model_id="demo-concise", save=False, plan="B"))
    assert result.status == "ok", result.error
    resume, analysis = result.resume, result.analysis
    total = facts.years_phrase(facts.experience_months(resume.profile.companies))
    field = facts.years_since(resume.profile.companies, 1)
    assert field != total and f"{field} since Bluefin Commerce (Jun 2021)" in result.facts
    assert resume.summary.startswith(f"Senior AI Engineer with {total} of experience and {field} building ")
    assert rules.summary_strength(resume, analysis) is None and rules.summary_skill_list(resume) == []
    assert rules.self_praise(resume.summary) == []
    for fix in (rules.summary_tense, lambda r: validate.same_headline(r, r.headline)):
        fixed = resume.model_copy(deep=True)
        fix(fixed)
        assert fixed.summary == resume.summary
    assert rules.long_text(resume, "Letter", result.style)[1] == 0
    assert not any(e.company_index is None for e in rules.short_endings(resume, "Letter", result.style))
    assert validate.figure_style_problems(resume, f"{result.hints}\n{result.facts}") == []
    summary_flags = [flag for flag in result.flags if flag.section == "summary"]
    assert not [flag for flag in summary_flags if flag.level == "verify"
                and re.search(rf"'{field[:-6]}'|'{total[:-6]}'", flag.reason)]
    assert [flag.reason for flag in summary_flags if flag.level == "info"] == [(
        f"'{field}' counts your time at Bluefin Commerce (Jun 2021) and every job after it. Keep it only if you did "
        'this work there from the start and in every job since. If not, remove it and write "now" before what you '
        "build.")]


def test_the_rules_field_years_opening_passes_the_apps_checks():
    """The prompt's own case, with "now" before the narrower area: the checks read it as they read any opening."""
    profile = ai_profile()
    known = facts.candidate_facts(profile)
    total = facts.years_phrase(facts.experience_months(profile.companies))
    field = facts.years_since(profile.companies, 1)
    summary = (f"Senior AI Engineer with {total} of experience and {field} building production AI systems, now "
               "building LLM agents for fintech companies. Built LLM agents and RAG search in Python with LangGraph on "
               "AWS, cutting answer times from 9 to 4 seconds. Moved the retrieval index to PostgreSQL for 14 product "
               "teams.")
    analysis = JDAnalysis(target_role="Senior AI Engineer", general_role="AI Engineer", seniority="Senior",
                          domain="Fintech", must_have_skills=["Python", "LangGraph", "PostgreSQL", "AWS", "RAG"],
                          nice_to_have_skills=[], keywords=["Python", "LangGraph", "PostgreSQL", "AWS", "RAG"])
    bullets = [[("Built LLM agents and RAG search in Python with LangGraph on AWS, cutting answer times from 9 to 4 "
                 "seconds for the support team.")],
               ["Moved the retrieval index to PostgreSQL for 14 product teams, so every answer cited its source page."],
               ["Trained the fraud models in Python, cutting chargebacks from 1.4% to 0.8% across 312 stores."]]
    resume = Resume(profile=profile, headline="Senior AI Engineer", summary=summary,
                    skills=[SkillGroup(category="Languages", skills=["Python", "SQL"])],
                    experience=[ResumeExperience(company_index=i, job_title=title, bullets=own)
                                for i, ((_name, title, _start, _end, _own), own) in enumerate(zip(AI_JOBS, bullets))])
    assert 45 <= validate.word_count(summary) <= 60
    assert rules.summary_strength(resume, analysis) is None and rules.summary_skill_list(resume) == []
    for fix in (validate.same_title, lambda r: validate.same_headline(r, r.headline), rules.summary_tense):
        fixed = resume.model_copy(deep=True)
        fix(fixed)
        assert fixed.summary == summary
    flags = [flag for flag in validate.claim_flags(resume, AI_POST, f"\n{known}", plan="B")
             if flag.section == "summary"]
    years = rf"'{field[:-6]}'|'{total[:-6]}'"  # the bullets' figures are estimates here: the years are the facts'
    assert not [flag for flag in flags if flag.level == "verify" and re.search(years, flag.reason)]
    assert [flag.level for flag in flags if flag.level == "info"] == ["info"]  # the field figure, to confirm
    assert validate.figure_style_problems(resume, f"\n{known}") == []


# ------------------------------------------------------------------ word limits, and runs made before
ONE_LINE = "Rebuilt the Terraform modules behind every staging environment, ending configuration drift."
LONG_TWO = ("Wrote the runbook and the contract tests for every partner webhook the on-call engineers used, so a "
            "failed sync was traced in minutes and pages fell from 23 to 9 a month for the support team.")


def counted_resume(bullets: list[str]) -> Resume:
    resume = hand_built()
    resume.experience[0].bullets = bullets
    return resume


def test_a_full_one_line_bullet_and_a_full_two_line_bullet_pass_the_word_limits():
    assert len(wrapped(ONE_LINE, "Letter")[0]) == 1 and fill_of(ONE_LINE, "Letter") >= rules.FULL_LINE
    assert validate.word_count(ONE_LINE) < validate.MIN_BULLET_WORDS == 15
    assert len(wrapped(LONG_TWO, "Letter")[0]) == 2 and validate.word_count(LONG_TWO) > 26
    resume = counted_resume([ONE_LINE, LONG_TWO, ONE_LINE.replace("Terraform", "Ansible")])
    assert validate.thin_text_problems(resume, prompt_version=None) == []
    lint = validate.ats_lint(resume, 1, None)
    assert not any("words long" in w or "has only" in w for w in lint), lint
    assert validate.min_bullet_words(None) == validate.MIN_LINE_BULLET_WORDS == 10
    assert validate.min_bullet_words("v55") == validate.MIN_BULLET_WORDS
    assert validate.MAX_LINE_BULLET_WORDS == 40


def test_a_run_made_before_v56_keeps_its_word_rules_and_texts():
    resume = counted_resume([ONE_LINE, ONE_LINE.replace("Terraform", "Ansible"), LONG_TWO])
    assert validate.thin_text_problems(resume, prompt_version="v55")[0].startswith("2 bullets are under 15 words")
    count = validate.word_count(ONE_LINE)
    assert (f"Northwind Labs: a bullet has only {count} words; say how it was done and what changed."
            in validate.ats_lint(resume, 1, "v55"))
    lint = validate.ats_lint(counted_resume([LONG_TWO]), 1, "v55")
    assert f"Northwind Labs: a bullet is {validate.word_count(LONG_TWO)} words long (aim for 15-22)." in lint
    three = f"{FULL_TWO} {FULL_TWO}"
    old = tailor.reviewer_warnings(counted_resume([three]), design_style("Letter"), None, "v55")
    assert "1 bullet(s) run to 3 lines: aim for 15-22 words (1-2 lines) each." in old
    new = tailor.reviewer_warnings(counted_resume([three]), design_style("Letter"), None, None)
    assert "1 bullet(s) run to 3 lines: aim for one or two full lines each." in new
    lint = validate.ats_lint(counted_resume([three]), 1, None)
    assert (f"Northwind Labs: a bullet is {validate.word_count(three)} words long (aim for one or two full lines)."
            in lint)


def test_the_demo_writes_as_before_for_a_run_made_before_v56(registry):
    """The demo fills its lines only in a new run: asked as a v55 run, it writes its bullets and summary as before."""
    client = FakeClient(registry.get("demo-concise"))
    context = {"profile": taylor().model_dump(), "jd": HEALTH_POST, "bullets": [4, 3, 3], "metrics": "estimate",
               "paper": "Letter"}

    def answer(version):
        return asyncio.run(client.generate_structured(
            system="", user="", schema={}, schema_name="tailor_output", max_tokens=1,
            context={**context, "prompt_version": version})).data["sections"]

    old, new = answer("v55"), answer("v56")
    assert old != new and answer(None) == new
    assert old["experience"][0]["bullets"][1] == (
        "Wrote the Airflow services in Python with tests on every change, letting 23 teams ship weekly without "
        "rollbacks.")  # as the demo wrote it before prompt v56
    written = " ".join([old["summary"], *(bullet for exp in old["experience"] for bullet in exp["bullets"])])
    assert not any(tail.strip() in written for tail in fake_client.FULL_TAILS)
