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
add or cut. Runs made before keep their own rules. Every person, employer, post and figure here is invented.

The texts here were written to fill (or not) the lines of layout 3, the design before Item 18: these tests lay new runs
out in it (the layout_three fixture), as the measures and the rewrite pass's rules are the same in every design. The new
design's line targets are checked below (test_the_line_targets_come_from_the_lines_the_renderer_wraps) and in
tests/test_new_design.py. The prompt's own example bullets (prompt v56, unchanged) were written for layout 3 too."""
import asyncio
import io
import math
import re
from pathlib import Path

import pytest
from pypdf import PdfReader

from app import prompts
from app.llm import fake_client
from app.llm.fake_client import FakeClient
from app.pipeline import facts, rules, tailor, validate
from app.pipeline.fit import styles
from app.pipeline.page_fit import Fitted, design_style, plan_style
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
pytestmark = pytest.mark.usefixtures("layout_three")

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
    """Words to add bring the last line to about 90% of its width, from the text's own average word width; words to
    cut end the text one line sooner: as many as the last line is wide in that average word, and never fewer than the
    words it holds. A one-line text has nothing to cut."""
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
        assert ending.cut == (max(math.ceil(last / average), len(lines[-1].split())) if len(lines) > 1 else 0)
    assert endings[(0, 0)].add > 0 and endings[(0, 0)].cut > 0 and endings[(0, 2)].cut == 0
    # words of the text's own average width: at least as many as the short second line is wide, and the words that
    # fill it
    two = endings[(0, 0)]
    lines, width, size = wrapped(SHORT_TWO, paper)
    average = text_width(SHORT_TWO, REGULAR, size) / len(SHORT_TWO.split())
    assert text_width(lines[-1], REGULAR, size) <= two.cut * average and two.cut >= len(lines[-1].split())
    assert (two.fill * width + two.add * average) / width >= rules.FILL_AIM


@pytest.mark.parametrize("paper", PAPERS)
def test_cutting_the_counted_words_ends_the_text_a_line_sooner(paper):
    """Cutting the words the count gives from the end ends the text one line sooner: a last line of short words ('41 to
    6 a week.') holds more words than its width in the text's average word, so on A4 cutting only those left '41 to'
    alone on the summary's third line."""
    for text, bullet in ((SHORT_SUMMARY, False), (SHORT_TWO, True), (FULL_TWO, True), (LONG_TWO, True)):
        ending = rules.text_ending(text, paper, bullet)
        assert len(ending.lines) > 1 and ending.cut >= len(ending.lines[-1].split())
        after = rules.text_ending(" ".join(text.split()[:-ending.cut]), paper, bullet)
        assert len(after.lines) == len(ending.lines) - 1, (paper, ending.cut, after.lines[-1])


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
        f"The summary ends its third line at {round(summary.fill * 100)}% of the line: add about {summary.add} words, "
        "keeping its 3 sentences and 4 lines at most.")


@pytest.mark.parametrize("paper", PAPERS)
def test_a_short_three_line_summary_is_never_told_to_end_on_two_lines(paper):
    """A summary that ends its third line short has 2 lines and a part of a third: cut to two lines it would have about
    35 words, under the SUMMARY rule's 45 and thin (validate.MIN_SUMMARY_WORDS). It is told to add words, which keeps it
    within 60."""
    resume = hand_built()
    ending = next(e for e in rules.text_endings(resume, paper) if e.company_index is None)
    assert len(ending.lines) == 3 and ending.fill < rules.FULL_LINE
    line = tailor.short_ending_fix(ending, resume)
    assert "two lines" not in line and "cut" not in line, line
    assert f"add about {ending.add} words" in line
    assert validate.word_count(SHORT_SUMMARY) + ending.add <= validate.SUMMARY_WORDS[1]


# 60 words, the most the SUMMARY rule allows, on 4 lines with a short last line on both papers: four full lines would
# need about 65 words
LONG_SUMMARY = ("Senior Backend Engineer with 9+ years of experience building order, billing and refund APIs for "
                "retail companies (PCI DSS). Built Go and PostgreSQL services on AWS in production, cutting checkout "
                "errors from 52 to 9 a week and refund time from 6 days to 2. Rolled out contract tests to 14 partner "
                "teams, ending manual release checks and late fixes.")
TWO_LINE_SUMMARY = ("Senior Backend Engineer with 9+ years of experience building order APIs. Built Go services on "
                    "AWS, cutting failed syncs from 41 to 6.")


@pytest.mark.parametrize("paper", PAPERS)
def test_the_summary_advice_keeps_it_within_its_words_on_three_full_lines(paper):
    """The summary keeps its 45-60 words and ends on three full lines: a 60-word summary that ends its fourth line
    short is told to cut words so it ends on three lines (never to add: more than 60 words would break the rule), and a
    summary of two lines to end on three full lines (the words that fill its second line would leave it thin)."""
    fewest, most = validate.SUMMARY_WORDS
    long_one = hand_built(summary=LONG_SUMMARY)
    ending = next(e for e in rules.text_endings(long_one, paper) if e.company_index is None)
    assert validate.word_count(LONG_SUMMARY) == most and len(ending.lines) == 4 and ending.fill < rules.FULL_LINE
    assert tailor.short_ending_fix(ending, long_one) == (
        f"The summary ends its fourth line at {round(ending.fill * 100)}% of the line: cut about {ending.cut} so it "
        "ends on three lines, keeping its 3 sentences and 4 lines at most.")
    assert most - ending.cut >= fewest
    short_one = hand_built(summary=TWO_LINE_SUMMARY)
    ending = next(e for e in rules.text_endings(short_one, paper) if e.company_index is None)
    assert len(ending.lines) == 2 and ending.fill < rules.FULL_LINE
    assert tailor.short_ending_fix(ending, short_one) == (
        f"The summary ends its second line at {round(ending.fill * 100)}% of the line: rewrite it so it ends on three "
        "full lines, keeping its 3 sentences and 4 lines at most.")


# 49 words on four lines, the fourth short, on both papers: cut to three lines it would keep fewer than 45 words
FOUR_LINE_SUMMARY = ("Senior Platform Engineer with 11+ years of experience building Kubernetes platforms for "
                     "healthcare companies (HIPAA). Built Terraform modules and GitHub Actions pipelines on AWS in "
                     "production, cutting provisioning incidents from 37 to 8 a quarter. Rolled out shared templates "
                     "to 23 product teams, ending configuration drift across staging environments.")


@pytest.mark.parametrize("paper", PAPERS)
def test_a_four_line_summary_is_never_told_to_fill_its_fourth_line(paper):
    """The SUMMARY rule, step 4 and the fix round give the summary three full lines: a summary that ends its fourth line
    short, and cannot lose that line within 45 words, is told to end on three full lines, never to add the words that
    would fill a fourth."""
    resume = hand_built(summary=FOUR_LINE_SUMMARY)
    ending = next(e for e in rules.text_endings(resume, paper) if e.company_index is None)
    assert len(ending.lines) == 4 and ending.fill < rules.FULL_LINE
    assert validate.word_count(FOUR_LINE_SUMMARY) - ending.cut < validate.SUMMARY_WORDS[0]  # no cut within 45 words
    assert tailor.short_ending_fix(ending, resume) == (
        f"The summary ends its fourth line at {round(ending.fill * 100)}% of the line: rewrite it so it ends on three "
        "full lines, keeping its 3 sentences and 4 lines at most.")


# 3 sentences of over 70 words on five lines, the fifth short on both papers
FIVE_LINE_SUMMARY = ("Senior Data Engineer with 9+ years of experience building data platforms and reporting tools for "
                     "healthcare companies (HIPAA), with claims and billing work for clinics. Built Python, SQL and "
                     "Airflow pipelines on Snowflake in production with stakeholders, cutting late claim reports from "
                     "41 to 6 a month for 38 analysts. Rolled out dbt tests to 14 teams and mentored engineers on data "
                     "models and reviews across CI/CD and Spark jobs for the platform.")


def five_line_summary(data: dict) -> None:
    data["sections"]["summary"] = FIVE_LINE_SUMMARY


@pytest.mark.parametrize("paper", PAPERS)
def test_the_five_line_summary_ends_as_this_file_says(paper):
    ending = rules.text_ending(FIVE_LINE_SUMMARY, paper, bullet=False)
    assert len(ending.lines) == 5 and ending.fill < rules.FULL_LINE
    assert validate.word_count(FIVE_LINE_SUMMARY) > validate.SUMMARY_WORDS[1]


def test_a_summary_over_its_lines_is_told_to_end_on_three_full_lines(router, registry, db):
    """A summary of 5 lines or more asks for the rewrite pass on its own. It is told the words and the characters of
    three full lines, as the SUMMARY rule gives them (rules.SUMMARY_FULL_LINES), never the 60 words that fit four lines
    and end the fourth short (LONG_SUMMARY)."""
    db.set_settings({"resume_time_limit_s": 0})
    client = demo(router, registry, five_line_summary)
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", "tailor_revision"], result.error
    words, (fewest, most) = validate.word_count(FIVE_LINE_SUMMARY), validate.SUMMARY_WORDS
    aim = min(most, max(fewest, words * rules.SUMMARY_FULL_LINES // 5))
    assert (f"The summary takes 5 lines: it has {words} words; cut it to about {aim} words on three full lines (about "
            f"{targets('Letter')['three']} characters), in 3 sentences: the role with its years and what the candidate "
            "builds") in client.revision()
    assert "cut it to 60 or fewer" not in client.revision()


def test_a_five_line_summary_that_ends_short_asks_for_the_pass_past_the_time_limit(router, registry, short_limit):
    """README: the rewrite pass always runs when the summary ends short. A summary over its 4 lines that ends short is
    named by its own line (the long summary's), not by the short-ending one, and asks for the pass past the time limit
    too, as a summary of 3 or 4 lines that ends short does."""
    client = demo(router, registry, five_line_summary)
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", "tailor_revision"], result.error
    assert not any(SKIPPED in note for note in result.notes)
    assert "The summary takes 5 lines" in client.revision()


def test_a_shorter_draft_that_ends_more_texts_short_is_not_kept():
    """keeps_as_much: with no time limit, a draft trimmed by 2 or more bullets asks once for a shorter one, which no fix
    round follows. Laid out as well with fewer bullets removed, it is still not kept when more of its texts end short
    than the trimmed draft's (rules.short_endings, prompt v56): no rewrite pass named them."""
    analysis = JDAnalysis(target_role="Senior Backend Engineer", seniority="Senior", domain="E-commerce",
                          must_have_skills=["Airflow"], nice_to_have_skills=[], keywords=["Airflow", "AWS"])

    def fitted(last: str, removed: int) -> Fitted:
        resume = hand_built()
        resume.experience[0].bullets = [FULL_TWO, last]
        return Fitted(resume, design_style("Letter"), 1, [], removed)

    assert tailor.keeps_as_much(fitted(FULL_ONE, 2), fitted(FULL_ONE, 0), [analysis])  # fewer removed: kept
    assert not tailor.keeps_as_much(fitted(FULL_ONE, 2), fitted(SHORT_ONE, 0), [analysis])
    assert tailor.keeps_as_much(fitted(SHORT_ONE, 2), fitted(SHORT_ONE, 0), [analysis])  # no more short: kept
    assert tailor.keeps_as_much(fitted(SHORT_ONE, 2), fitted(FULL_ONE, 0), [analysis])


def without_tails(data: dict) -> None:
    """The demo's draft without the words that fill its bullets' last lines (fake_client.FULL_TAILS, and their
    pairs)."""
    tails = sorted({tail for tail, *_rest in fake_client._tail_options()}, key=len, reverse=True)
    for exp in data["sections"]["experience"]:
        exp["bullets"] = [next((f"{bullet[:-len(tail) - 1]}." for tail in tails if bullet.endswith(f"{tail}.")), bullet)
                          for bullet in exp["bullets"]]


class ShorterEndsShort(Counted):
    """The demo, whose shorter draft (asked for once with no time limit, and followed by no fix round) ends its bullets
    short: without the words that fill their last lines."""

    async def generate_structured(self, **kwargs):
        result = await super().generate_structured(**kwargs)
        if kwargs["schema_name"] == "tailor_output" and (kwargs.get("context") or {}).get("shorten"):
            without_tails(result.data)
        return result


def test_a_run_keeps_its_full_trimmed_draft_over_a_shorter_one_that_ends_short(router, registry, db):
    """Six jobs with the detailed demo and no time limit: its draft is trimmed by many bullets, so the model is asked
    once for a shorter one. That one ends many bullets short, so the trimmed draft, whose texts all end full, stays."""
    from .test_stronger_summary import DATA_POST
    from .test_stronger_summary import taylor as six_jobs

    db.set_settings({"resume_time_limit_s": 0})
    client = ShorterEndsShort(FakeClient(registry.get("demo-detailed")))
    router.overrides["demo-detailed"] = client
    result = asyncio.run(tailor.run_tailor(router, db, profile=six_jobs(6), profile_id=None, jd=DATA_POST,
                                           model_id="demo-detailed", save=False))
    assert result.status == "ok" and client.kinds().count("tailor_output") == 2, result.error
    assert not any("shortened" in note for note in result.notes), result.notes
    assert [(e.company_index, e.index, round(e.fill, 2))
            for e in rules.short_endings(result.resume, "Letter", result.style)] == []


def test_a_promotion_at_the_same_employer_names_each_bullet_as_the_draft_numbers_it():
    """Two entries at Northwind Labs (a promotion): the draft numbers each entry's bullets from 0 under its
    company_index (draft_text), so the line names the entry by it; 'Northwind Labs bullet [0]' would also name the
    other entry's full first bullet."""
    resume = hand_built(2)
    resume.profile.companies[1] = Company(name="Northwind Labs", start="Jun 2019", end="Feb 2022", mode="Remote")
    resume.experience[0].bullets = [FULL_TWO]
    resume.experience[1].bullets = [SHORT_ONE]
    ending = next(e for e in rules.short_endings(resume, "Letter") if e.company_index is not None)
    assert (ending.company_index, ending.index) == (1, 0)
    assert f"company_index 1 (Northwind Labs): Engineer\n[0] {SHORT_ONE}" in tailor.draft_text(resume)
    assert tailor.short_ending_fix(ending, resume).startswith(
        "company_index 1 (Northwind Labs) bullet [0] ends its first line at "), tailor.short_ending_fix(ending, resume)


def short_part(revision: str) -> tuple[str, str]:
    """(the rewrite pass's line for the texts that end short, what follows it) in a revision prompt."""
    part = revision.split("These texts end on a short last line, which looks unfinished: ", 1)[1]
    head, _end, rest = part.partition("the must-have phrases it shows.")
    return head, rest


def test_plan_b_lines_for_short_endings_keep_to_the_original_bullets(router, registry, db):
    """Plan B builds each job's bullets from its own original bullets: the line for texts that end short says to say
    only what they support, as the weak-bullet and thin lines do. An older job whose own short bullets are kept as
    written is named too (every printed bullet ends near the end of its line). Plan A's line has no such limit."""
    from .test_plan_b import JD as PLAN_B_POST
    from .test_plan_b import career

    profile = career(6)

    def own_words(data: dict) -> None:  # the older jobs keep the person's own bullets, as written
        for exp in data["sections"]["experience"]:
            if exp["company_index"] >= validate.PLAN_B_TAILORED_JOBS:
                own = profile.companies[exp["company_index"]].bullets
                exp["bullets"] = [own[n] if n < len(own) else bullet for n, bullet in enumerate(exp["bullets"])]

    db.set_settings({"resume_time_limit_s": 0})
    client = demo(router, registry, own_words)
    result = asyncio.run(tailor.run_tailor(router, db, profile=profile, profile_id=None, jd=PLAN_B_POST,
                                           model_id="demo-concise", save=False, plan="B"))
    assert result.status == "ok" and "tailor_revision" in client.kinds(), result.error
    head, rest = short_part(client.revision())
    assert any(f"{name} bullet [" in head for name in ("Contoso", "Fabrikam", "Tailspin Toys")), head
    assert rest.startswith(" Say only what that job's original bullets support."), rest[:200]
    plan_a = demo(router, registry, short_draft(3, False))
    assert run(router, registry).status == "ok" and "tailor_revision" in plan_a.kinds()
    assert "original bullets" not in short_part(plan_a.revision())[1][:120]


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
    assert prompts.PROMPT_VERSION == "v57" and validate.FULL_LINES == 56
    assert validate.made_since("v56", validate.FULL_LINES) and not validate.made_since("v55", validate.FULL_LINES)
    assert validate.full_lines(None) and validate.full_lines("v56") and not validate.full_lines("v55")


def targets(paper: str) -> dict[str, str]:
    """The line targets the prompts give: each range's last line from FULL_LINE to LINE_TOP of a line, the summary on
    three full lines."""
    bullet, summary = rules.line_chars(paper)
    near, top = math.ceil(rules.FULL_LINE * bullet), math.floor(rules.LINE_TOP * bullet)
    last, end = math.ceil(rules.FULL_LINE * summary), math.floor(rules.LINE_TOP * summary)
    return {"bullet": str(bullet), "one": f"{near}-{top}", "two": f"{bullet + near}-{bullet + top}",
            "summary": str(summary), "three": f"{2 * summary + last}-{2 * summary + end}"}


def test_the_line_targets_come_from_the_lines_the_renderer_wraps():
    """A line breaks between words, so it holds a little less than its width over the average letter: a line holds the
    characters of a full line, with the space it breaks at, as the renderer wraps LINE_SAMPLE (its full lines'
    average), and each range ends at LINE_TOP of a line. In the new design (layout 4, every new run): EB Garamond at
    10.5 pt holds 118 characters on a bullet's line and 122 on the summary's on Letter (layout 3 held 94 and 99)."""
    new = {paper: styles(paper, 4)[0] for paper in PAPERS}
    letter, a4 = rules.line_chars("Letter", new["Letter"]), rules.line_chars("A4", new["A4"])
    assert letter == (118, 122) and a4 == (114, 118)
    assert a4[0] < letter[0] and a4[1] < letter[1]  # A4 is narrower
    assert letter[0] < letter[1]  # a bullet's text starts after its marker
    assert rules.LINE_TOP == 0.93
    sheet = pdf_module._resume_page(new["Letter"])
    average = text_width(rules.LINE_SAMPLE, sheet.body_weight, sheet.size) / len(rules.LINE_SAMPLE)
    for width, chars in ((sheet.width - sheet.text_x, letter[0]), (sheet.width, letter[1])):
        full = ["".join(piece.text for piece in line)
                for line in wrap_runs([sheet.text_run(" ".join([rules.LINE_SAMPLE] * 6))], width, sheet.size)][:-1]
        assert chars == round(sum(len(line) + 1 for line in full) / len(full))
        assert chars < width / average


# Bullets as long as the first v56 prompt's top of the one-line range (103 characters on Letter, 100 on A4): each
# printed a second line holding one word
TOP_TEXTS = (
    "Implemented the order export jobs in Python and SQL, so finance closed each month without manual fixes.",
    "Moved the media services to AWS with autoscaling, so weekend tournaments no longer slowed uploads.",
    "Led a team of 4 engineers through the move to Kubernetes, cutting deploy time from 40 to 12 minutes.",
    "Moved order events to Kafka on AWS, so refunds posted within 2 minutes instead of the next morning.",
)


def longest(text: str, most: int) -> str:
    """The longest run of the text's words, said again as often as needed, that ends with a full stop within `most`
    characters."""
    words = " ".join([text.rstrip(".")] * 4).split()
    count = max(n for n in range(1, len(words) + 1) if len(" ".join(words[:n])) < most)
    return " ".join(words[:count]).rstrip(",") + "."


@pytest.mark.parametrize("paper", PAPERS)
def test_a_text_at_the_top_of_a_range_keeps_its_lines(paper):
    """A text as long as a line's width over the average letter runs onto one more line ('... without manual' /
    'fixes.'), so each range the prompt gives ends below what a wrapped line holds: usual bullets as long as the top of
    the one-line range stay on one line, as long as the top of the two-line range on two, and summaries as long as the
    top of their range on three."""
    numbers = prompts.line_targets(paper)
    for key, count, bullet, texts in (("bullet_one", 1, True, TOP_TEXTS), ("bullet_two", 2, True, TOP_TEXTS),
                                      ("summary_three", 3, False, (SHORT_SUMMARY, PLATFORM_SUMMARY, LONG_SUMMARY))):
        high = int(numbers[key].split("-")[1])
        for text in texts:
            top = longest(text, high)
            assert high - 15 < len(top) <= high
            assert len(rules.text_ending(top, paper, bullet).lines) == count, (paper, key, len(top), top)


@pytest.mark.parametrize("paper", PAPERS)
@pytest.mark.parametrize("plan", ["A", "B"])
def test_the_summary_aims_for_three_full_lines_that_hold_its_words(paper, plan):
    """Four full lines need about 65 usual words, over the 60 the SUMMARY rule allows: the prompts give the summary's
    three full lines alone, whose characters hold 45-60 usual words (a word and its space as LINE_SAMPLE's), and no
    four-line range."""
    numbers = prompts.line_targets(paper)
    assert set(numbers) == {"bullet_line", "bullet_one", "bullet_two", "summary_line", "summary_three"}
    per_word = (len(rules.LINE_SAMPLE) + 1) / validate.word_count(rules.LINE_SAMPLE)
    low, high = map(int, numbers["summary_three"].split("-"))
    most = validate.SUMMARY_WORDS[1]
    assert validate.MIN_SUMMARY_WORDS < low / per_word and high / per_word < most
    line = int(numbers["summary_line"])
    assert (3 * line + math.ceil(rules.FULL_LINE * line)) / per_word > most  # four full lines
    summary = section(prompts.tailor_system("estimate", plan=plan, paper=paper), "SUMMARY")
    assert "(four lines)" not in summary and "(three lines)" not in summary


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
            f"3 sentences on three full lines, about {numbers['three']} characters, so the last line is nearly full "
            "(at least about 70% of a line), never a few words alone on it.") in summary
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
            "the summary keeps its 3 sentences on three full lines, its last line nearly full (a summary line holds "
            f"about {numbers['summary']} characters: about {numbers['three']} characters in all);") in text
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


@pytest.mark.parametrize("plan", ["A", "B"])
def test_a_field_held_since_the_first_job_still_says_now_before_a_newer_area(plan):
    """A career in AI since its first job and a post for LLM agents: the field did not start later, so the 'Years
    since' line gives no figure for it, but the post's narrower area did (LLM work only from 2023): "now" introduces
    that area, so '12+ years of experience building LLM agents' never claims 12 years of LLM work. The fix round says
    so where it points to the SUMMARY rule, and the README in plain words."""
    first = next(line for line in section(prompts.tailor_system("estimate", plan=plan), "SUMMARY").splitlines()
                 if line.startswith("(1) "))
    phrase = ('when the field started at the first job but the JD\'s narrower area started later (LLM work only from '
              '2023), "now" introduces that area after the phrase in the same way ("12+ years of experience building '
              'production AI systems, now building LLM agents"), so the total years never read as years in it;')
    assert phrase in first
    assert (first.index("a figure the line does not give is never written;") < first.index(phrase)
            < first.index("then the settings that match the JD"))
    analysis = JDAnalysis(target_role="Senior AI Engineer", seniority="Senior", domain="Fintech",
                          must_have_skills=["LLM agents"], nice_to_have_skills=[], keywords=["LLM agents"])
    revision = prompts.revise_user(AI_POST, ai_profile().companies, "", "", analysis=analysis, plan=[], draft="D",
                                   problems="P", plan_mode=plan)
    assert ("with the years in the title's field only as the SUMMARY rule allows, and \"now\" before newer work such "
            "as LLM agents, so the total years never read as years in it;") in revision
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert 'When your field goes back to your first job, "now" still names newer work, such as LLM agents.' in readme


def test_the_readme_says_what_the_rewrite_pass_does_with_short_endings():
    """1 or 2 bullets that end short ask for no rewrite pass on their own, and keep the time limit with other polish
    (test_one_short_bullet_alone_asks_for_no_rewrite): the README never says the pass fixes every short ending."""
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert "the rewrite pass fixes any that end with a short last line" not in readme
    assert ("Each bullet fills one full line or two full lines, and the last line of the summary is nearly full: the "
            "app measures them as the PDF prints them, and the rewrite pass names each one that ends with a short last "
            "line. It always runs when the summary or 3 or more bullets end short. 1 or 2 short bullets are named only "
            "along with other fixes.") in readme


def test_the_time_limit_texts_name_the_rewrite_for_short_endings():
    """The rewrite pass for a summary, or 3 or more bullets, that end short runs past the time limit (Strong bullets):
    the README's time-limit setting and the Settings page's help say so, after Part 1's sentence, which stays."""
    root = Path(__file__).parent.parent
    readme = (root / "README.md").read_text(encoding="utf-8")
    setting = next(line for line in readme.splitlines() if line.startswith("- **time limit for a resume"))
    assert ("A rewrite that adds a missing required skill, the post's language or the post's keywords (under 80%) "
            "always runs too, so such a resume takes a little longer. So does a rewrite for a summary, or 3 or more "
            "bullets, that end on a short last line.") in setting
    page = (root / "app/web/templates/settings.html").read_text(encoding="utf-8")
    shown = " ".join(page[page.index('<p id="time-limit-help">'):].split("</p>")[0].split())
    assert ("always runs, so such a resume takes a little longer; so does one for a summary, or 3 or more bullets, "
            "that end on a short last line; 0 = no limit") in shown


def example_bullets(text: str) -> list[str]:
    """The bullets the system prompt shows as the ones to follow: the BULLETS rule's "Strong" examples and the METRICS
    rule's first bullet ('instead of "Built backend services ...": "..."'), each with its full stop."""
    found = re.findall(r'Strong \([^)]*\): "([^"]+)"', text)
    found += re.findall(r'instead of "Built backend services using Java, MySQL and AWS": "([^"]+)"', text)
    return [example if example.endswith(".") else f"{example}." for example in found]


@pytest.mark.parametrize("paper", PAPERS)
@pytest.mark.parametrize("plan", ["A", "B"])
@pytest.mark.parametrize("metrics", ["estimate", "hints_only"])
def test_the_prompts_example_bullets_end_on_two_full_lines(paper, plan, metrics):
    """BULLETS asks every bullet to fill one full line or two, its last line at least 70% full: the bullets the same
    prompt shows as the ones to follow fill two full lines on both papers, within the two-line range it gives (a model
    copies their length; at 122-139 characters each one ended its second line 17-45% full)."""
    text = prompts.tailor_system(metrics, plan=plan, paper=paper)
    examples = example_bullets(text)
    assert len(examples) == 4
    low, high = map(int, prompts.line_targets(paper)["bullet_two"].split("-"))
    for example in examples:
        ending = rules.text_ending(example, paper)
        assert len(ending.lines) == 2 and ending.fill >= rules.FULL_LINE, (example, round(ending.fill, 2))
        assert low <= len(example) <= high, (example, len(example))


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


AGENT_BULLETS = [
    ("Built LLM agents with RAG search in Python behind the support assistant, cutting answer times from 9 to 4 "
     "seconds."),
    "Added evaluation runs to every change of the agent services, cutting bad answers from 41 to 12 a week."]


@pytest.mark.parametrize(("line", "must"), [
    (["LLM Agents & RAG"], ["RAG", "LLM agents", "evaluation"]),
    (["LLM Agents/RAG"], ["RAG", "LLM agents", "evaluation"]),
    (["RAG and LLM Agents"], ["LLM agents", "RAG", "evaluation"]),
    (["RAG, LLM Agents"], ["LLM agents", "RAG", "evaluation"]),
    (["RAG"], ["LLM agents and RAG", "evaluation"]),
])
def test_the_fill_never_repeats_a_part_of_a_joined_area(line, must):
    """An area that joins two ('LLM Agents & RAG', the form the draft shows) counts as each of its parts: the post's
    must-haves 'RAG' and 'LLM agents' never fill the line again ('LLM Agents & RAG | RAG | LLM Agents'), nor does a
    joined must-have that holds an area the line has ('RAG | LLM Agents and RAG')."""
    resume = platform_resume(list(line))
    resume.experience[0].bullets = list(AGENT_BULLETS)
    analysis = POST.model_copy(update={"must_have_skills": must, "keywords": []})
    rules.fill_specialties(resume, analysis, CERTIFICATION, "", None, domain=POST.domain)
    assert resume.specialties == [*line, "Evaluation"]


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
    shown = "".join(piece.text for piece in runs)
    assert text_width(shown, MEDIUM, sheet.size) <= sheet.width < text_width(
        " | ".join([resume.headline, *resume.specialties]), MEDIUM, sheet.size)
    assert shown.startswith("Senior AI Platform Engineer | Retrieval and Ranking Systems | ")


# Terms a post's analysis may list that are no area: the people the engineer works with and the practices step 1 adds
# to the must-haves (a healthcare post's nurses, a startup's founders), a soft must-have, a phrase every post uses, a
# spoken language (with its level too), a degree or the way and the terms of the work
NOT_AREAS = ["QA", "stakeholders", "customers", "PMs", "security teams", "clinicians", "documentation",
             "technical tradeoffs", "production systems", "software development", "best practices", "German",
             "English", "bachelor's degree", "remote", "on-call", "hiring", "nurses", "physicians", "doctors",
             "executives", "leaders", "founders", "partners", "vendors", "merchants", "sellers", "students",
             "teachers", "Fluent English", "English (C1)", "business English", "native German", "English fluency",
             "on-call rotation", "on-call support", "full-time", "part-time", "remote-first", "remote only"]


@pytest.mark.parametrize("term", NOT_AREAS)
def test_the_fill_never_puts_people_practices_or_soft_skills_on_the_line(term):
    """The summary and a bullet show every must-have (ATS WORDING), the people and practices step 1 adds among them
    ('QA', 'stakeholders', 'documentation'), and a soft one ('technical tradeoffs'): none of these is a skill area, a
    platform or the job's own industry (SPECIALTIES), so none fills the line under the name."""
    resume = platform_resume([])
    resume.experience[0].bullets[1] = ("Moved the feature store onto PostgreSQL with gRPC endpoints, covering "
                                       f"{term}, so model serving stayed under 80 ms.")
    resume.summary += f" Worked across {term} for the platform."
    analysis = POST.model_copy(update={"must_have_skills": [term], "keywords": []})
    assert rules.fill_specialties(resume, analysis, CERTIFICATION, "", None, domain=POST.domain) == []
    assert resume.specialties == []


@pytest.mark.parametrize("term", ["identity providers", "cloud providers", "partner integrations", "vendor management",
                                  "executive dashboards", "remote monitoring", "student information systems"])
def test_an_area_named_after_people_or_the_way_of_work_still_fills(term):
    """Only the people themselves and the way of work are no area: an area that names them as what it is about still
    fills the line ('Identity Providers', 'Vendor Management', 'Remote Monitoring')."""
    resume = platform_resume([])
    resume.experience[0].bullets[1] = ("Moved the feature store onto PostgreSQL with gRPC endpoints, covering "
                                       f"{term}, so model serving stayed under 80 ms.")
    analysis = POST.model_copy(update={"must_have_skills": [term], "keywords": []})
    rules.fill_specialties(resume, analysis, CERTIFICATION, "", None, domain=POST.domain)
    assert resume.specialties == [rules._capitalized(term)]


@pytest.mark.parametrize(("term", "bullets", "printed"), [
    ("Observability", ["Added observability to the answer services with traces, cutting triage from 47 to 12 minutes."],
     "Observability"),
    ("Microservices", ["Split the answer monolith into microservices on AWS, cutting deploys from 41 to 9 minutes."],
     "Microservices"),
    ("Agile", ["Moved the platform team to agile planning, cutting missed sprint goals from 9 to 2 a quarter."],
     "Agile"),
    ("React", ["Added paging alerts so on-call engineers could react to incidents within 4 minutes, not 19.",
               "Rebuilt the support console in React with typed APIs, cutting failed answers from 41 to 6 a week."],
     "React"),
    ("Go", ["Moved 14 partners onto the new API, so each could go live in 9 days, not 41.",
            "Rebuilt the answer services in Go with typed APIs, cutting failed answers from 41 to 6 a week."], "Go"),
    ("Spring", ["Shipped the spring release of the assistant, cutting failed answers from 41 to 6 a week.",
                "Rebuilt the answer services in Spring Boot, cutting their start time from 41 to 9 seconds."],
     "Spring"),
])
def test_a_filled_area_keeps_the_capitals_the_post_gives_it(term, bullets, printed):
    """A post writes an area or a tool with a capital ('Observability', 'React'), and a bullet says the same word in
    small letters first: mid-sentence, or as another word ('react to', 'go live', 'the spring release'). The line under
    the name prints the area as the post writes it, and a tool as a bullet prints its name, never the small word."""
    resume = platform_resume([])
    resume.experience[0].bullets = list(bullets)
    analysis = POST.model_copy(update={"must_have_skills": [term], "keywords": []})
    rules.fill_specialties(resume, analysis, CERTIFICATION, "", None, domain=POST.domain)
    assert resume.specialties == [printed]


@pytest.mark.parametrize(("term", "written", "printed"), [
    ("postgresql", "postgresql", "PostgreSQL"), ("typescript", "typescript", "TypeScript"),
    ("node.js", "node.js", "Node.js"), ("python", "Python", "Python"), ("kubernetes", "Kubernetes", "Kubernetes"),
    ("pytest", "pytest", "pytest")])
def test_a_tool_the_post_writes_in_small_letters_fills_as_the_bullets_print_it(term, written, printed):
    """A post that writes its tools in small letters ('postgresql, typescript, node.js'): the analysis keeps its
    spelling (step 1), the bullets print each one's own name (official_names, or as the model writes it: 'Python'), and
    the line under the name prints it the same way; a tool its maker writes in small letters stays so ('pytest')."""
    resume = platform_resume([])
    resume.experience[0].bullets[0] = (f"Built the {written} services behind the support assistant, cutting answer "
                                       "times from 9 to 4 seconds.")
    analysis = POST.model_copy(update={"must_have_skills": [term], "keywords": []})
    post = f"Senior AI Platform Engineer. Must have: {term}."
    rules.official_names(resume, analysis, post)
    assert f"Built the {printed} services" in resume.experience[0].bullets[0]
    rules.fill_specialties(resume, analysis, CERTIFICATION, "", None, domain=POST.domain, post=post)
    assert resume.specialties == [printed]


@pytest.mark.parametrize("term", ["Pinecone", "Fivetran", "Dagster", "Weaviate"])
def test_a_tool_only_the_summary_names_never_fills_the_line(term):
    """A tool the app does not know by name, written as its maker writes it ('Pinecone'), fills the line only when a
    bullet shows it, as a tool the app knows does (SPECIALTIES: never a tool no bullet shows)."""
    analysis = POST.model_copy(update={"must_have_skills": [term], "keywords": []})
    resume = platform_resume([])
    resume.summary += f" Moved the search index to {term}."
    rules.fill_specialties(resume, analysis, CERTIFICATION, "", None, domain=POST.domain)
    assert resume.specialties == []
    resume.experience[0].bullets[1] = f"Moved the search index to {term}, so model serving stayed under 80 ms."
    rules.fill_specialties(resume, analysis, CERTIFICATION, "", None, domain=POST.domain)
    assert resume.specialties == [term]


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
@pytest.mark.parametrize("model", ["demo-concise", "demo-detailed"])
@pytest.mark.parametrize("metrics", ["estimate", "hints_only"])
@pytest.mark.parametrize("paper", PAPERS)
@pytest.mark.parametrize("plan", ["A", "B"])
def test_a_demo_runs_bullets_and_summary_all_end_at_least_70_percent_full(router, registry, db, plan, paper,
                                                                          metrics, model):
    """Both demo models, both plans and both metrics modes, on both papers: the detailed demo's long bullets too, the
    ones its summary quotes among them."""
    db.set_settings({"paper_size": paper, "metrics_mode": metrics})
    result = run(router, registry, model=model, plan=plan)
    assert result.status == "ok", result.error
    endings = rules.text_endings(result.resume, paper, result.style)
    assert [(e.company_index, e.index, round(e.fill, 2)) for e in endings if e.fill < rules.FULL_LINE] == []
    assert all(len(e.lines) <= rules.MAX_BULLET_LINES for e in endings[1:]) and len(endings[0].lines) <= 4


# Words that say who a change served or where it ran ('for every team', 'across production environments')
WHO_OR_WHERE = re.compile(r"\b(?:for|across|every|teams?|customers?|users?|support|operations|finance|analytics"
                          r"|products?|platforms?|environments?|company|desk|shift)\b", re.IGNORECASE)


def test_the_demos_line_filling_words_say_when_never_who_or_where():
    """The demo fills a short last line with a few words about when the change came or how long it held ('once the
    change shipped', 'since then'), never with who it served or where it ran: in Plan B that is work the person's own
    bullets do not give, and the SUMMARY rule leaves such a vague tail out. No figure either."""
    assert fake_client.FULL_TAILS and not [tail for tail in fake_client.FULL_TAILS if WHO_OR_WHERE.search(tail)]
    assert not [tail for tail in fake_client.FULL_TAILS if re.search(r"\d", tail)]


def test_a_plan_b_demo_run_adds_no_scope_its_own_bullets_do_not_give(router, registry, db):
    """6 jobs in Plan B, under 'No figures': each older job's bullet that keeps the person's own words keeps them as
    written, and what fills its line after them says no one it served and nowhere it ran."""
    from .test_stronger_summary import DATA_POST
    from .test_stronger_summary import taylor as six_jobs

    db.set_settings({"metrics_mode": "hints_only"})
    profile = six_jobs(6)
    result = asyncio.run(tailor.run_tailor(router, db, profile=profile, profile_id=None, jd=DATA_POST,
                                           model_id="demo-concise", save=False, plan="B"))
    assert result.status == "ok", result.error
    kept = []
    for exp in result.resume.experience[validate.PLAN_B_TAILORED_JOBS:]:
        for own in profile.companies[exp.company_index].bullets:
            words = own.rstrip(".")
            kept += [bullet[len(words):] for bullet in exp.bullets if bullet.startswith(words)]
    assert len(kept) >= 3
    assert not [added for added in kept if WHO_OR_WHERE.search(added)], kept


@pytest.mark.parametrize("plan", ["A", "B"])
def test_a_two_page_demo_run_ends_every_text_full(router, registry, db, plan):
    from .test_stronger_summary import DATA_POST
    from .test_stronger_summary import taylor as six_jobs

    result = asyncio.run(tailor.run_tailor(router, db, profile=six_jobs(6), profile_id=None, jd=DATA_POST,
                                           model_id="demo-concise", save=False, plan=plan))
    assert result.status == "ok" and result.pages == 2, result.error
    assert [e for e in rules.text_endings(result.resume, "Letter", result.style) if e.fill < rules.FULL_LINE] == []


@pytest.mark.parametrize("paper", PAPERS)
def test_a_detailed_two_page_demo_run_ends_every_text_on_its_lines(router, registry, db, paper):
    """Six jobs with the detailed demo under 'No figures': its longest bullet ('Hardened ... deployments ... agreed with
    operations, ...') with a longer tool ran to 3 lines on A4, its third about a tenth full. It leaves out an optional
    phrase, so every bullet ends on one or two full lines."""
    from .test_stronger_summary import DATA_POST
    from .test_stronger_summary import taylor as six_jobs

    db.set_settings({"paper_size": paper, "metrics_mode": "hints_only"})
    result = asyncio.run(tailor.run_tailor(router, db, profile=six_jobs(6), profile_id=None, jd=DATA_POST,
                                           model_id="demo-detailed", save=False))
    assert result.status == "ok" and result.pages == 2, result.error
    endings = rules.text_endings(result.resume, paper, result.style)
    assert [(e.company_index, e.index, round(e.fill, 2), len(e.lines)) for e in endings
            if e.fill < rules.FULL_LINE or (e.company_index is not None and len(e.lines) > rules.MAX_BULLET_LINES)
            ] == []


@pytest.mark.parametrize("paper", PAPERS)
@pytest.mark.parametrize("term", ["Python", "Airflow", "Docker", "Snowflake", "Kubernetes", "TypeScript", "PostgreSQL"])
def test_the_detailed_demos_longest_bullet_ends_on_two_full_lines(paper, term):
    """The detailed demo's longest bullet, with tools of every length: it leaves out its optional phrase (' agreed with
    operations') when it would run to 3 lines, so it ends on two full lines on both papers."""
    bullet = fake_client.DETAILED[8].format(k1=term, k2=term, k3=term)
    done = fake_client.filled(bullet, paper)
    assert done is not None, bullet
    ending = rules.text_ending(done.text, paper)
    assert len(ending.lines) == 2 and ending.fill >= rules.FULL_LINE, (done.text, round(ending.fill, 2))


# The most recent job's own bullets: three give the person's own figures, and each holds words the demo leaves out of
# its own text to fill a line ('legacy', 'internal teams', 'active users', 'a quarter': fake_client.FULL_DROPS)
OWN_BULLETS = [
    "Rebuilt the legacy billing dashboards in Looker, cutting load times from 9 to 3 seconds for 12.4K active users.",
    "Added data tests in Python to the nightly release checks for billing, catching 9 broken releases a quarter.",
    "Moved the internal teams onto one shared warehouse, cutting report errors from 41 to 6 a month.",
    "Built streaming pipelines in Python and Kafka for the finance team.",
]


def own_words_profile() -> Profile:
    return Profile(
        name="Taylor Quinn", contact=Contact(email="taylor@example.com", phone="(555) 010-2030"),
        companies=[Company(name="Northwind Labs", start="Mar 2022", end="Present", job_title="Senior Data Engineer",
                           bullets=list(OWN_BULLETS)),
                   Company(name="Bluefin Commerce", start="Jun 2019", end="Feb 2022", job_title="Data Engineer",
                           bullets=["Wrote the first batch loads into the warehouse."]),
                   Company(name="Contoso", start="Jul 2016", end="May 2019", job_title="Data Analyst",
                           bullets=["Cleaned the sales data in SQL every week."])],
        education=[Education(school="Tailspin University", degree="B.S.", end="2012")])


@pytest.mark.parametrize("paper", PAPERS)
@pytest.mark.parametrize("metrics", ["estimate", "hints_only"])
def test_a_plan_b_demo_never_leaves_words_out_of_the_persons_own(router, registry, db, metrics, paper):
    """Plan B builds each job's bullets from the person's own, and in estimate mode keeps the ones that give their own
    figures as written (Part 1: their own numbers are used first and never changed). The demo leaves an optional phrase
    out of its own words only: never out of the person's, in a bullet or through the summary that quotes one ('9
    broken releases a quarter' as '9 broken releases', '12.4K active users' as '12.4K users', 'legacy' or
    'internal')."""
    from .test_plan_b import JD as PLAN_B_POST

    db.set_settings({"paper_size": paper, "metrics_mode": metrics})
    result = asyncio.run(tailor.run_tailor(router, db, profile=own_words_profile(), profile_id=None, jd=PLAN_B_POST,
                                           model_id="demo-concise", save=False, plan="B"))
    assert result.status == "ok", result.error
    printed = result.resume.experience[0].bullets
    text = "\n".join([result.resume.summary, *(bullet for exp in result.resume.experience for bullet in exp.bullets)])
    if metrics == "estimate":  # the bullets that give the person's own figures open with their words, as written
        assert all(any(bullet.startswith(own.rstrip(".")) for bullet in printed) for own in OWN_BULLETS[:3]), printed
    assert "the legacy billing dashboards in Looker" in text and "the internal teams onto one shared" in text, printed
    for shorter, whole in (("billing dashboards", "legacy billing dashboards"), ("12.4K", "12.4K active users"),
                           ("9 broken releases", "9 broken releases a quarter"),
                           ("teams onto one shared", "internal teams onto one shared")):
        assert text.count(shorter) == text.count(whole), (whole, text)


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


# A career in AI from its first job: the field did not start later, but an LLM-agents post's narrower area did
ALL_AI_JOBS = [("Northwind Labs", "Senior AI Engineer", "Mar 2023", "Present"),
               ("Bluefin Commerce", "Senior Machine Learning Engineer", "Jun 2019", "Feb 2023"),
               ("Contoso", "Machine Learning Engineer", "Jun 2014", "May 2019")]


def test_the_rules_now_opening_for_a_field_held_since_the_first_job_passes_the_apps_checks():
    """The prompt's case for a career in AI from its first job: the total years, what the candidate builds, then "now"
    and the newer area. The checks read it as they read any opening, and mark no years."""
    profile = Profile(name="Taylor Quinn", contact=Contact(email="taylor@example.com", phone="(555) 010-2030"),
                      companies=[Company(name=name, job_title=title, start=start, end=end, mode="Remote")
                                 for name, title, start, end in ALL_AI_JOBS],
                      education=[Education(school="Tailspin University", degree="B.S.", end="2014")])
    known = facts.candidate_facts(profile)
    total = facts.years_phrase(facts.experience_months(profile.companies))
    summary = (f"Senior AI Engineer with {total} of experience building production AI systems, now building LLM agents "
               "for fintech companies. Built LLM agents and RAG search in Python with LangGraph on AWS, cutting answer "
               "times from 9 to 4 seconds. Moved the retrieval index to PostgreSQL for 14 product teams.")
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
                                for i, ((_name, title, _start, _end), own) in enumerate(zip(ALL_AI_JOBS, bullets))])
    assert 45 <= validate.word_count(summary) <= 60
    assert rules.summary_strength(resume, analysis) is None and rules.summary_skill_list(resume) == []
    for fix in (validate.same_title, lambda r: validate.same_headline(r, r.headline), rules.summary_tense):
        fixed = resume.model_copy(deep=True)
        fix(fixed)
        assert fixed.summary == summary
    flags = [flag for flag in validate.claim_flags(resume, AI_POST, f"\n{known}", plan="B")
             if flag.section == "summary"]
    assert not [flag for flag in flags if re.search(rf"'{total[:-6]}'|years", flag.reason)], flags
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
