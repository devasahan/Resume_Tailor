"""Two pages for a career of 5 or more jobs (the owner's layout since prompt v49): page 1 holds only the two most recent
jobs, the current one with the most detail (8 + 5 bullets for a career like the owner's), and page 2 the older jobs at
exactly 3 bullets for the third and 2 for every older one, never more to fill the page, then Certifications (every
one the person saved that has not expired since layout 3, tests/test_all_certifications.py; at most 3 in layout 2) and
Education, with only the graduation date on the right. Careers of 1-4 jobs keep their one full page, and runs saved
before (layouts 0 and 1) look, refit and check exactly as they did. Every person, employer and school here is invented.

New names are read from their modules inside the tests (page_fit.plan_style, not imported at the top), so on the code
before this layout each test fails for its own reason."""
import asyncio
import hashlib
import io
import re
from datetime import date
from pathlib import Path

import pytest
from docx import Document

from app import prompts
from app.pipeline import page_fit, validate
from app.pipeline.fit import LADDER, styles
from app.pipeline.tailor import fit_report, refit, run_tailor
from app.render import pdf as pdf_module
from app.render.docx import resume_docx
from app.render.pdf import resume_sheet
from app.schemas import (
    Certification,
    CertificationChoice,
    CertificationPick,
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

from .conftest import SAMPLE_JD
from .test_certifications import made_before, ticks
from .test_one_page import fit_notes, unchanged
from .test_render import _lines_by_page

TODAY = date(2026, 12, 6)
EMPLOYERS = ["Northwind Labs", "Bluefin Commerce", "Contoso", "Fabrikam", "Tailspin Toys", "Contoso Retail",
             "Fabrikam Health", "Northwind Data", "Bluefin Studio", "Tailspin Games", "Contoso Media",
             "Fabrikam Labs", "Northwind Travel", "Bluefin Freight"]
# stays like the owner's (12, 18, 37, 13 and 15 months), then older and shorter ones
STAYS = [("Jan 2026", "Present"), ("Jul 2024", "Dec 2025"), ("Jun 2021", "Jun 2024"), ("May 2020", "May 2021"),
         ("Mar 2019", "May 2020"), ("Jan 2018", "Feb 2019"), ("Jun 2017", "Dec 2017"), ("Oct 2016", "May 2017"),
         ("Jan 2016", "Sep 2016"), ("Jan 2015", "Dec 2015"), ("Jan 2014", "Dec 2014"), ("Jan 2013", "Dec 2013"),
         ("Jan 2012", "Dec 2012"), ("Jan 2011", "Dec 2011")]
BULLETS = [
    "Rebuilt the order sync service behind the partner REST API in Go, adding retries and rate limits for partners.",
    "Moved nightly billing reports to dbt models with tests, cutting month-end fixes from 14 to 3 a quarter.",
    "Led the checkout redesign in TypeScript and React for 4.6K merchant stores, lifting completed orders by 6%.",
]
SUMMARY = ("Senior Full-Stack Engineer with 9+ years of experience building checkout flows and partner integrations. "
           "At Northwind Labs, rebuilt the checkout service behind 4.6K merchant stores, cutting checkout latency from "
           "912 to 684ms.")
SKILLS = [SkillGroup(category="Languages", skills=["TypeScript", "Python", "Go", "SQL"]),
          SkillGroup(category="Cloud and Data", skills=["AWS", "PostgreSQL", "Redis", "Docker"])]


def career(jobs: int, certifications: int = 0, stays: list[tuple[str, str]] = STAYS, contact: bool = True) -> Profile:
    """Taylor Quinn with `jobs` jobs of `stays` (most recent first), a degree and `certifications` of their own."""
    return Profile(
        name="Taylor Quinn",
        contact=(Contact(email="taylor@example.com", phone="(555) 010-2030", location="Austin, TX",
                         linkedin="linkedin.com/in/taylorquinn") if contact else Contact()),
        companies=[Company(name=EMPLOYERS[i], start=start, end=end, mode="Remote", location="Austin, TX")
                   for i, (start, end) in enumerate(stays[:jobs])],
        education=[Education(school="Tailspin University", degree="B.S.", field="Computer Science",
                             location="Austin, TX", start="Aug 2011", end="May 2015")],
        certifications=[Certification(name=f"Contoso Certified Cloud Engineer, level {i + 1}", issuer="Contoso",
                                      year="2024") for i in range(certifications)])


def written(profile: Profile, counts: list[int], certifications: int | None = None) -> Resume:
    """A resume of `profile` with `counts` bullets per job (real ones, mostly one or two lines) and its first
    `certifications` printed (all of them when not given)."""
    return Resume(profile=profile, headline="Senior Full-Stack Engineer", specialties=["Payments", "Checkout"],
                  summary=SUMMARY, skills=list(SKILLS),
                  experience=[ResumeExperience(company_index=i, job_title="Senior Full-Stack Engineer",
                                               bullets=[BULLETS[(i + j) % 3] for j in range(n)])
                              for i, n in enumerate(counts)],
                  certifications=list(profile.certifications[:certifications]))


def drawn(resume: Resume, style: FitStyle) -> list[tuple[int, str]]:
    """(page, text) of every line piece the PDF draws, in order."""
    return [(page, text) for page, _y, _x, text in _lines_by_page(resume, style)[1]]


def pages_of_jobs(resume: Resume, style: FitStyle) -> list[int]:
    """The page each job's line is drawn on, read from what the PDF draws: 'Title, a middle dot, Company' in layouts
    before 4, the company's name (and ' | ' its company line) on the first line of a job in the new design."""
    lines = drawn(resume, style)
    found = []
    for exp in resume.experience:
        name = resume.profile.companies[exp.company_index].name
        line = f"{exp.job_title} \u00b7 {name}"
        if style.layout >= 4:
            found.append(next(page for page, text in lines if text == name or text.startswith(name + " | ")))
        else:
            found.append(next(page for page, text in lines if text == line or text.startswith(line + " \u00b7 ")))
    return found


def counts_of(resume: Resume) -> list[int]:
    return [len(exp.bullets) for exp in resume.experience]


# ------------------------------------------------------------------ the plan
@pytest.mark.parametrize("paper", ["Letter", "A4"])
@pytest.mark.parametrize("certifications", [0, 1, 3, 5])
def test_five_jobs_get_two_pages_with_the_two_most_recent_on_page_one(paper, certifications):
    """The owner's numbers for a career like theirs: page 1 the current job 8 and the second 6 (in the new design,
    layout 4, both fit on Letter too: 5 on Letter in layout 3); page 2 exactly 3, 2 and 2: 21 bullets. The
    certifications are on page 2, so page 1 does not change with them."""
    second = 6
    assert page_fit.plan_pages(career(5, certifications), paper, TODAY) == (2, [8, second, 3, 2, 2])
    style = page_fit.plan_style(paper, 2, 5)
    assert style.layout == page_fit.LAYOUT == 4 and style.break_before_job == page_fit.PAGE_ONE_JOBS == 2
    assert page_fit.plan_style(paper, 1, 4).break_before_job == 0  # 1-4 jobs: one page, no break
    assert page_fit.plan_style(paper, 2, 4).break_before_job == 0  # nor when the minimum of 1-4 jobs overflows one


@pytest.mark.parametrize(("paper", "second"), [("Letter", 6), ("A4", 6)])
def test_page_one_is_filled_by_measure_the_current_job_first(paper, second):
    """A second job of a year or more may hold 6: in the new design page 1 holds 8 + 6 on Letter and on A4 (in layout
    3 Letter held 8 + 5). Page 1 is measured, not fixed: one more bullet there would push the second job to page 2."""
    profile = career(5)  # an 18-month second job, like the owner's
    assert page_fit.two_page_caps(profile.companies, TODAY) == [8, 6, 3, 2, 2]
    pages, counts = page_fit.plan_pages(profile, paper, TODAY)
    assert (pages, counts) == (2, [8, second, 3, 2, 2])
    style = page_fit.plan_style(paper, 2, 5)
    assert resume_sheet(page_fit._plan_resume(profile, counts), style).job_pages == [1, 1, 2, 2, 2]
    if second < 6:  # one more bullet for the second job: it no longer fits page 1
        more = resume_sheet(page_fit._plan_resume(profile, [8, second + 1, 3, 2, 2]), style).job_pages
        assert more[1] == 2 and more[2] == 3


def test_page_one_caps_follow_the_stays():
    """The current job may hold 8 once its stay is 6 months (or its dates cannot be read), a shorter current stay keeps
    bullet_caps; the second job 6 once it has lasted a year, a shorter one keeps its stay cap; page 2 is 3 for the
    third job and 2 for every older one, fewer only for a stay under 6 months."""
    short_now = [("Aug 2026", "Present"), *STAYS[1:6]]  # 5 months now
    caps = page_fit.two_page_caps(career(6, stays=short_now).companies, TODAY)
    assert caps[0] == page_fit.bullet_caps(career(6, stays=short_now).companies, TODAY)[0] < 8 and caps[1:] == [
        6, 3, 2, 2, 2]
    unread = [("sometime", "Present"), *STAYS[1:5]]
    assert page_fit.two_page_caps(career(5, stays=unread).companies, TODAY)[0] == 8
    short_second = [STAYS[0], ("Jan 2025", "Aug 2025"), *STAYS[2:5]]  # 8 months at the second job: its stay cap, 3
    assert page_fit.two_page_caps(career(5, stays=short_second).companies, TODAY) == [8, 3, 3, 2, 2]
    assert page_fit.plan_pages(career(5, stays=short_second), "A4", TODAY) == (2, [8, 3, 3, 2, 2])
    short_third = [*STAYS[:2], ("Jan 2024", "Apr 2024"), *STAYS[3:5]]  # 4 months at the third job
    assert page_fit.two_page_caps(career(5, stays=short_third).companies, TODAY) == [8, 6, 2, 2, 2]
    assert page_fit.plan_pages(career(5, stays=short_third), "Letter", TODAY) == (2, [8, 6, 2, 2, 2])


@pytest.mark.parametrize("jobs", [5, 6])
def test_page_two_is_fixed_never_filled(jobs):
    """Page 2 is about half full on purpose: more bullets for the older jobs would still fit, but the plan gives the
    third job 3 and every older job 2."""
    profile = career(jobs, 3)
    pages, counts = page_fit.plan_pages(profile, "Letter", TODAY)
    assert pages == 2 and counts[:3] == [8, 6, 3] and counts[3:] == [2] * (jobs - 3)
    style = page_fit.plan_style("Letter", 2, jobs)
    sheet = resume_sheet(page_fit._plan_resume(profile, counts), style)
    assert sheet.pdf.page == 2 and sheet.last_page_fill() < 0.75, sheet.last_page_fill()
    roomier = [*counts[:2], 4, *[3] * (jobs - 3)]
    assert resume_sheet(page_fit._plan_resume(profile, roomier), style).pdf.page == 2  # room the plan leaves free


def page_two_drops(caps: list[int]) -> list[tuple[int, int]]:
    """(job, bullets left) for each bullet a long career's page 2 gives up, in order: the oldest job first, each down
    to 1, the third job last."""
    return [(i, level) for i in range(len(caps) - 1, 1, -1) for level in range(caps[i] - 1, 0, -1)]


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_a_long_career_drops_the_oldest_jobs_to_one_bullet_first(paper):
    """Only when page 2 would overflow do the oldest jobs drop to 1 bullet, the oldest first and never below 1 (the
    third job last); page 1 still holds only the two most recent jobs. As few drop as page 2 needs: the plan fits
    two pages (unless even every older job at 1 does not) and one drop fewer would overflow page 2. 10 jobs drop some
    on both papers (9 drop none, 14 drop every one)."""
    ones, checked = {}, 0
    for jobs in (9, 10, 14):
        profile = career(jobs, 3)
        pages, counts = page_fit.plan_pages(profile, paper, TODAY)
        caps = page_fit.two_page_caps(profile.companies, TODAY)
        assert pages == 2 and counts[:2] == [8, 6] and min(counts) >= 1, counts
        drops, plan = page_two_drops(caps), list(caps[:2]) + list(caps[2:])
        for given in range(len(drops) + 1):  # the plan is the page-2 counts after the first few drops
            if plan[2:] == counts[2:]:
                break
            assert given < len(drops), (counts, caps)
            index, level = drops[given]
            plan[index] = level
        style = page_fit.plan_style(paper, 2, jobs)
        sheet = resume_sheet(page_fit._plan_resume(profile, counts), style)
        assert sheet.job_pages[:3] == [1, 1, 2], sheet.job_pages
        assert sheet.pdf.page == 2 or counts[2:] == [1] * (jobs - 2), counts  # 3 pages only with every older job at 1
        if given and sheet.pdf.page == 2:  # one drop fewer would overflow page 2
            fewer = [*counts[:2], *caps[2:]]  # page 1 as planned
            for index, level in drops[:given - 1]:
                fewer[index] = level
            fuller = resume_sheet(page_fit._plan_resume(profile, fewer), style)
            assert fuller.job_pages[:3] == [1, 1, 2] and fuller.pdf.page > 2, (counts, fuller.job_pages)
            checked += 1
        if not given:  # nothing dropped: page 2 holds the fixed counts
            assert sheet.pdf.page == 2 and counts == caps
        ones[jobs] = counts.count(1)
    assert ones[14] > ones[10] > ones[9]  # a longer career drops more
    assert checked  # a career that drops some, not every one, so 'one drop fewer' is checked on this paper


# plans of 1-4 job careers in the new design (layout 4, Item 18), Letter and A4, with 0, 1 and 3 certifications: the
# design holds more on a page than layout 3, so most jobs get their caps
ONE_PAGE_PLANS = {
    ("one", "Letter", 0): [5], ("one", "A4", 3): [5],
    ("two", "Letter", 0): [6, 5], ("two", "Letter", 1): [6, 5], ("two", "Letter", 3): [6, 5],
    ("two", "A4", 0): [6, 5], ("two", "A4", 3): [6, 5],
    ("three", "Letter", 0): [6, 5, 5], ("three", "Letter", 1): [6, 5, 4], ("three", "Letter", 3): [6, 5, 4],
    ("three", "A4", 0): [6, 5, 5], ("three", "A4", 1): [6, 5, 5], ("three", "A4", 3): [6, 5, 5],
    ("four", "Letter", 0): [6, 4, 3, 2], ("four", "Letter", 1): [6, 3, 3, 2], ("four", "Letter", 3): [6, 3, 3, 2],
    ("four", "A4", 0): [6, 4, 4, 3], ("four", "A4", 1): [6, 4, 4, 2], ("four", "A4", 3): [6, 4, 4, 2],
    ("four long", "Letter", 0): [8, 3, 2, 2], ("four long", "A4", 0): [8, 4, 3, 2],
    ("four long", "A4", 3): [8, 3, 3, 2],
    ("four short", "Letter", 1): [6, 3, 3, 2], ("four short", "A4", 0): [6, 3, 4, 4],
}
FOUR_LONG = [("Mar 2022", "Present"), ("Jun 2019", "Feb 2022"), ("Jul 2016", "May 2019"), ("Jan 2014", "Jun 2016")]
FOUR_SHORT = [("Aug 2026", "Present"), ("Jan 2025", "Nov 2025"), ("Jan 2024", "Dec 2024"), ("Jan 2023", "Dec 2023")]
CAREERS = {"one": (1, STAYS), "two": (2, STAYS), "three": (3, STAYS), "four": (4, STAYS), "four long": (4, FOUR_LONG),
           "four short": (4, FOUR_SHORT)}


@pytest.mark.parametrize(("name", "paper", "certifications"), list(ONE_PAGE_PLANS))
def test_one_to_four_jobs_keep_their_one_page_plan(name, paper, certifications):
    jobs, stays = CAREERS[name]
    profile = career(jobs, certifications, stays)
    assert page_fit.plan_pages(profile, paper, TODAY) == (1, ONE_PAGE_PLANS[(name, paper, certifications)])


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_the_plan_keeps_room_for_every_certification(paper):
    """Every one of them is printed since layout 3 (Item 17), so 5 of a person's own take the room of 5: fewer bullets
    on one page than with 3, never more."""
    for name in ("three", "four", "four long"):
        jobs, stays = CAREERS[name]
        five, three = (page_fit.plan_pages(career(jobs, n, stays), paper, TODAY) for n in (5, 3))
        assert five[0] == three[0] == 1 and sum(five[1]) <= sum(three[1]), (name, five, three)
    assert len(page_fit._plan_resume(career(5, 5), [8, 5, 3, 2, 2]).certifications) == 5


def test_the_readme_says_what_the_older_jobs_get():
    """The README's Known limits say what the plans give the older jobs. 4 employers: the page decides, 1 or 2 bullets
    each and never 1 for all three (ONE_PAGE_PLANS), the current job about half. 5 or more: page 2 gives 3, 2, 2 and
    so on (test_page_two_is_fixed_never_filled), and only a long career's oldest jobs drop to 1
    (test_a_long_career_drops_the_oldest_jobs_to_one_bullet_first), as the two-page section says. Not 'one each' for
    4 or more employers, as it said before the two-page layout."""
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert "with 4 or more employers" not in readme
    assert ("with 4 employers the page, not the per-job limits, decides how many bullets older jobs get, often 1 or 2 "
            "each, since the most recent job takes about half of them; with 5 or more employers the jobs on page 2 get "
            "3, 2, 2 and so on, and in a long career the oldest get 1 each;") in readme
    assert "Page 2 is fixed: exactly 3 bullets for the third job and 2 for every older one" in readme  # two pages
    assert all(counts[1:] != [1, 1, 1] for (name, _paper, _certifications), counts in ONE_PAGE_PLANS.items()
               if CAREERS[name][0] == 4)


# ------------------------------------------------------------------ the page break, the order and the date
@pytest.mark.parametrize("paper", ["Letter", "A4"])
@pytest.mark.parametrize("counts", [[8, 5, 3, 2, 2], [3, 2, 3, 2, 2]])
def test_the_third_job_always_starts_page_two_in_the_pdf(paper, counts):
    """Even when page 1 has room left ([3, 2] leaves most of it), the third job starts page 2, at its top."""
    resume = written(career(5, 3), counts)
    style = page_fit.plan_style(paper, 2, 5)
    assert pages_of_jobs(resume, style) == [1, 1, 2, 2, 2]
    lines = drawn(resume, style)
    page_two = [text for page, text in lines if page == 2]
    assert page_two[0] == "Contoso"  # the new design: the company's name first
    assert max(page for page, _text in lines) == 2
    headings = [text for _page, text in lines if is_heading(text)]
    assert headings == ["SUMMARY", "PROFESSIONAL EXPERIENCE", "EDUCATION AND CERTIFICATIONS", "SKILLS"]
    four = written(career(4, 3), [3, 2, 2, 1])
    assert set(pages_of_jobs(four, page_fit.plan_style(paper, 1, 4))) == {1}  # 1-4 jobs: no break


def test_word_breaks_the_page_before_the_third_job():
    style = page_fit.plan_style("Letter", 2, 5)
    doc = Document(io.BytesIO(resume_docx(written(career(5, 3), [8, 5, 3, 2, 2]), style)))
    breaks = [p.text for p in doc.paragraphs if p.paragraph_format.page_break_before]
    assert len(breaks) == 1 and breaks[0].startswith("Contoso\t"), breaks
    [row] = [p for p in doc.paragraphs if p.text.startswith("Contoso\t")]
    assert not row.paragraph_format.space_before  # at the top of its page, as on the PDF
    texts = [p.text for p in doc.paragraphs]
    assert texts.index("EDUCATION AND CERTIFICATIONS") < texts.index("SKILLS")  # the new design's order
    assert "Tailspin University, B.S. in Computer Science\tMay 2015" in texts
    four = Document(io.BytesIO(resume_docx(written(career(4, 3), [3, 2, 2, 1]), page_fit.plan_style("Letter", 1, 4))))
    assert not any(p.paragraph_format.page_break_before for p in four.paragraphs)


def test_the_education_row_shows_only_the_graduation_date():
    """Like the job dates, on the right: the graduation date alone ('May 2020'), a year alone when only the year is
    known, nothing when there is none. A study still going on keeps its range. Layouts 0 and 1 keep the range."""
    dates = pdf_module.education_dates
    assert dates(Education(school="Tailspin University", start="Aug 2016", end="May 2020"), 2) == "May 2020"
    assert dates(Education(school="Tailspin University", end="2020"), 2) == "2020"
    assert dates(Education(school="Tailspin University"), 2) == ""
    assert dates(Education(school="Tailspin University", start="Aug 2016"), 2) == ""  # no graduation date
    assert dates(Education(school="Tailspin University", start="Aug 2024", end="Present"), 2) == "Aug 2024 – Present"
    for layout in (0, 1):
        assert dates(Education(school="Tailspin University", start="Aug 2016", end="May 2020"), layout) == (
            "Aug 2016 – May 2020")
    resume = written(career(3, 1), [3, 2, 2])
    new = [text for _page, text in drawn(resume, page_fit.design_style("Letter"))]
    assert "May 2015" in new and "Aug 2011 – May 2015" not in new
    old = [text for _page, text in drawn(resume, styles("Letter", 1)[0])]
    assert "Aug 2011 – May 2015" in old


def test_at_most_three_certifications_are_printed():
    """In a run made in the two-page layout (FitStyle.layout 2) with Settings > Certifications section on, the model
    listed 4 (the person's own first, then suggestions to tick), and the resume printed the first 3 the person has. A
    run saved before it prints up to 4, as it did. A new run prints every one: tests/test_all_certifications.py."""
    from app import schemas

    assert schemas.PRINTED_CERTIFICATIONS == 3 and schemas.MAX_CERTIFICATIONS == 4
    assert schemas.most_certifications(2) == 3 and schemas.most_certifications(1) == 4
    profile = career(5, 5)
    picks = [CertificationPick(name=cert.name, issuer=cert.issuer, candidate_index=i)
             for i, cert in enumerate(profile.certifications)]
    printed, rows = validate.resolve_certifications(profile, picks, TODAY, most=3)
    assert len(rows) == 4 and [c.name for c in printed] == [c.name for c in profile.certifications[:3]]
    assert len(validate.resolve_certifications(profile, picks, TODAY)[0]) == 4  # a run saved before
    assert len(validate.printed_certifications(rows, 3)) == 3 and len(validate.printed_certifications(rows)) == 4
    # the demo model, like a real one asked for the 2 or 3 most relevant of the person's own: 3, then a suggestion
    from app.llm.fake_client import demo_certifications

    picked = demo_certifications(SAMPLE_JD, [cert.model_dump() for cert in profile.certifications])
    assert [pick["candidate_index"] for pick in picked] == [0, 1, 2, -1]


# ------------------------------------------------------------------ the fit
MUST = JDAnalysis(target_role="Senior Full-Stack Engineer", seniority="Senior", domain="E-commerce",
                  must_have_skills=["TypeScript", "Go", "dbt"], nice_to_have_skills=["Python"], keywords=["React"])
THREE_LINES = ("Re-architected the Kubernetes-orchestrated multi-tenant observability infrastructure with "
               "OpenTelemetry instrumentation and Prometheus federation, reducing incident-detection latency from 14 "
               "minutes to 83 seconds.")


def test_a_draft_with_more_bullets_on_page_two_is_trimmed_to_the_plan():
    """The model is asked for 3, 2 and 2 on page 2; a draft with more there loses its extra bullets even though page 2
    has room, the ones holding a must-have's only mention last."""
    profile = career(5)
    draft = written(profile, [8, 5, 5, 4, 4])
    draft.experience[2].bullets[3] = "Wrote the Snowflake loaders in Scala, cutting failed loads from 41 to 6 a week."
    analysis = MUST.model_copy(update={"must_have_skills": [*MUST.must_have_skills, "Scala"]})
    style = page_fit.plan_style("Letter", 2, 5)
    assert page_fit.measure(draft, "Letter", style) == 2  # it fits as it is
    fitted = page_fit.fit_new(draft, "Letter", 2, analysis, style=style, plan=[8, 5, 3, 2, 2])
    assert counts_of(fitted.resume) == [8, 5, 3, 2, 2] and fitted.pages == 2 and fitted.style == style
    assert "Scala" in " ".join(fitted.resume.experience[2].bullets)  # its only mention stays
    assert fitted.removed == 6 and len(fitted.notes) == 1, fitted.notes
    # the note says why they went: the plan, not the pages (page 2 had room for them)
    assert fitted.notes[0].startswith("Removed 6 bullet(s) to fit the plan for page 2: ")
    assert page_fit.REMOVED_NOTE.match(fitted.notes[0])  # kept on a refit while those bullets are off the resume
    kept = page_fit.fit_new(draft, "Letter", 2, analysis, style=style)  # no plan (a tick): nothing to trim
    assert counts_of(kept.resume) == [8, 5, 5, 4, 4] and kept.removed == 0 and kept.notes == []


def test_when_page_one_overflows_the_second_job_gives_first(layout_three):
    """Then the current job, never below the second job's count + 1 and never its lead; a current job over 8 (a draft
    that ignored its plan) gives its extras first."""
    profile = career(5)
    style = page_fit.plan_style("Letter", 2, 5)
    draft = written(profile, [8, 5, 3, 2, 2])
    draft.experience[0].bullets = [THREE_LINES] * 8  # page 1 runs over: the second job no longer fits on it
    assert resume_sheet(draft, style).job_pages[:3] == [1, 2, 3]
    fitted = page_fit.fit_new(draft, "Letter", 2, style=style, plan=[8, 5, 3, 2, 2])
    counts = counts_of(fitted.resume)
    assert fitted.pages == 2 and counts[2:] == [3, 2, 2] and counts[0] == 8 and 1 < counts[1] < 5, counts
    assert fitted.notes[0].startswith(f"Removed {5 - counts[1]} bullet(s) to fit two pages: Bluefin Commerce: ")
    assert resume_sheet(fitted.resume, style).job_pages[:3] == [1, 1, 2]
    order = page_fit.page_one_order(written(profile, [12, 7, 3, 2, 2]), 2)
    left = [12, 7]
    for position, _index in order:
        if position == 0:  # the current job gives only above 8, or once the second job is down to its first
            assert left[0] > 8 or left[1] == 1 or left[0] - 1 > left[1], (order, left)
        left[position] -= 1
    assert order[:4] == [(0, 11), (0, 10), (0, 9), (0, 8)] and order[4] == (1, 6)  # over 8, then the second job
    assert left == [2, 1] and all(position < 2 for position, _index in order)


def test_bullets_beyond_the_plan_and_bullets_the_pages_need_get_their_own_notes(layout_three):
    """A draft with more bullets on page 2 and a page 1 that runs over: the extra ones on page 2 go to fit the plan for
    page 2 (it has room for them), the second job's to fit two pages, each named in its own note."""
    profile = career(5)
    style = page_fit.plan_style("Letter", 2, 5)
    draft = written(profile, [8, 5, 4, 3, 3])
    draft.experience[0].bullets = [THREE_LINES] * 8  # page 1 runs over
    fitted = page_fit.fit_new(draft, "Letter", 2, style=style, plan=[8, 5, 3, 2, 2])
    counts = counts_of(fitted.resume)
    assert fitted.pages == 2 and counts[0] == 8 and counts[2:] == [3, 2, 2] and counts[1] < 5, counts
    planned, paged = fitted.notes
    assert planned.startswith("Removed 3 bullet(s) to fit the plan for page 2: Tailspin Toys: ")
    assert paged.startswith(f"Removed {5 - counts[1]} bullet(s) to fit two pages: Bluefin Commerce: ")
    assert fitted.removed == 3 + 5 - counts[1]
    tick = "Removed 1 bullet(s) to fit two pages: Contoso: Moved nightly billing reports to dbt models with te..."
    assert page_fit.refitted_notes([*fitted.notes, tick], [], restored=True) == fitted.notes  # only the tick's goes


def test_when_page_two_overflows_the_oldest_jobs_give_first(layout_three):
    profile = career(9, 3)
    style = page_fit.plan_style("Letter", 2, 9)
    _pages, plan = page_fit.plan_pages(profile, "Letter", TODAY)
    draft = written(profile, plan)
    for exp in draft.experience[2:]:
        exp.bullets = [THREE_LINES] * len(exp.bullets)
    assert page_fit.measure(draft, "Letter", style) == 3
    fitted = page_fit.fit_new(draft, "Letter", 2, MUST, style=style, plan=plan)
    counts = counts_of(fitted.resume)
    assert fitted.pages == 2 and fitted.style == style and counts[:2] == plan[:2], counts  # page 1 keeps its plan
    gave = [i for i in range(2, 9) if counts[i] < plan[i]]
    assert gave and min(counts) >= 1, counts  # never below 1
    assert all(counts[i] == 1 for i in range(min(gave), 9)), counts  # the oldest first: every older one is down to 1
    assert all(counts[i] == plan[i] for i in range(2, min(gave))), counts
    assert page_fit.page_two_order(draft, 2)[0][0] == max(i for i in range(9) if plan[i] > 1)


def test_a_certification_tick_refits_a_two_page_run_in_its_own_layout():
    """A tick on a two-page run keeps its page break: the older jobs give for a longer Certifications section, page 1
    stays as it was. A hand edit keeps the break too."""
    profile = career(9, 3)
    style = page_fit.plan_style("Letter", 2, 9)
    _pages, plan = page_fit.plan_pages(profile, "Letter", TODAY)
    draft = written(profile, plan, certifications=1)
    for exp in draft.experience[2:]:  # page 2 nearly full
        exp.bullets = [THREE_LINES if j == 0 else exp.bullets[j] for j in range(len(exp.bullets))]
    ticked = draft.model_copy(update={"certifications": list(profile.certifications)})
    trimmed, tick_style, pages, fits, _notes, _removed = asyncio.run(refit(ticked, "Letter", 2, MUST, "", style))
    assert tick_style == style and pages == 2 and fits and counts_of(trimmed)[:2] == plan[:2]
    assert resume_sheet(trimmed, style).job_pages[:3] == [1, 1, 2]
    report = asyncio.run(fit_report(draft, "Letter", 2, style))
    assert report[0] == style and report[1] == 2  # a hand edit keeps it too


# ------------------------------------------------------------------ the prompt (v49)
def test_the_prompt_says_how_the_two_pages_are_split():
    five, four = career(5), career(4)
    two = prompts.tailor_user(SAMPLE_JD, five.companies, "", bullets=[8, 5, 3, 2, 2], pages=2)
    employers = two.split("<employers", 1)[1].split("</employers>", 1)[0]
    assert prompts.TWO_PAGE_LAYOUT_LINE in employers and prompts.TWO_PAGES_LINE not in employers
    assert "page 1 holds the two most recent jobs" in prompts.TWO_PAGE_LAYOUT_LINE
    assert "The current job carries the most detail." in prompts.TWO_PAGE_LAYOUT_LINE
    old = prompts.tailor_user(SAMPLE_JD, four.companies, "", bullets=[2, 1, 1, 1], pages=2)
    assert prompts.TWO_PAGES_LINE in old and prompts.TWO_PAGE_LAYOUT_LINE not in old
    assert prompts.TWO_PAGE_LAYOUT_LINE not in prompts.tailor_user(SAMPLE_JD, five.companies, "", bullets=[1] * 5)
    rule = prompts.tailor_system(certifications_section=True)
    assert "the 2 or 3 most relevant" in rule and "never more than 3" in rule
    assert prompts.PROMPT_VERSION == "v56"


def test_the_two_page_line_names_the_job_that_gets_the_most():
    """The plan gives the job listed first the most bullets. When a job after it is marked current (a contract that
    ended, or a side job, listed before the current job), the line names the job listed first instead of 'the current
    job', so it never contradicts the counts. A usual career, or one with no current job, keeps the design's line."""
    for first_end in ("Jun 2026", "Present"):  # a contract that ended; a side job held now too
        profile = career(5, stays=[("Jan 2026", first_end), ("Mar 2020", "Present"), *STAYS[2:5]])
        pages, plan = page_fit.plan_pages(profile, "Letter", TODAY)
        assert pages == 2 and plan[0] == max(plan) > plan[1], plan
        user = prompts.tailor_user(SAMPLE_JD, profile.companies, "", bullets=plan, today=TODAY, pages=pages)
        employers = user.split("<employers", 1)[1].split("</employers>", 1)[0]
        assert prompts.TWO_PAGE_FIRST_LINE in employers and prompts.TWO_PAGE_LAYOUT_LINE not in employers
    assert prompts.TWO_PAGE_FIRST_LINE.endswith("The job listed first carries the most detail.")
    third = career(5, stays=[("Jan 2026", "Jun 2026"), ("Jul 2025", "Dec 2025"), ("Mar 2020", "Present"),
                             *STAYS[3:5]])  # the current job on page 2
    assert prompts.describe_companies(third.companies, [8, 3, 3, 2, 2], TODAY, 2).endswith(
        prompts.TWO_PAGE_FIRST_LINE)
    for usual in (career(5), career(5, stays=[("Jan 2024", "Oct 2026"), *STAYS[1:5]])):  # current first; none current
        assert prompts.describe_companies(usual.companies, [8, 5, 3, 2, 2], TODAY, 2).endswith(
            "\n" + prompts.TWO_PAGE_LAYOUT_LINE)
    four = career(4, stays=[("Jan 2026", "Jun 2026"), ("Mar 2020", "Present"), *STAYS[2:4]])
    assert prompts.describe_companies(four.companies, [2, 1, 1, 1], TODAY, 2).endswith(prompts.TWO_PAGES_LINE)


# ------------------------------------------------------------------ saved runs look, refit and check as before
SAVED = {  # (jobs, bullets per job, certifications printed)
    "five, one page": (5, [5, 2, 1, 1, 1], 3),
    "six, two pages": (6, [8, 4, 3, 3, 2, 2], 2),
    "three": (3, [6, 3, 3], 1),
    "nine, two pages": (9, [8, 3, 2, 2, 2, 1, 1, 1, 1], 4),
    "five, one page on A4": (5, [6, 2, 2, 1, 1], 3),
}
SAVED_STYLES = {
    "layout 0": FitStyle(),
    "layout 0, A4": FitStyle(paper="A4"),
    "layout 1": styles("Letter", 1)[0],
    "layout 1, A4": styles("A4", 1)[0],
    "layout 1, smaller": styles("Letter", 1)[3],
}
# (pages, digest of everything the PDF draws, drawing()), recorded on the code before this layout (16ec024), the same
# on Python 3.11 and 3.13
DRAWN_BEFORE = {
    ("five, one page", "layout 0"): (1, "59e148c1776a34f9"),
    ("five, one page", "layout 0, A4"): (1, "598e85c9b6d411bb"),
    ("five, one page", "layout 1"): (2, "93d783ff452b7a8b"),
    ("five, one page", "layout 1, A4"): (1, "4091d87b788b42e2"),
    ("five, one page", "layout 1, smaller"): (1, "d3458783a0756ec8"),
    ("six, two pages", "layout 0"): (2, "f5e1aefbef130eb9"),
    ("six, two pages", "layout 0, A4"): (1, "747908fe3860262a"),
    ("six, two pages", "layout 1"): (2, "f03559a95c5af1cf"),
    ("six, two pages", "layout 1, A4"): (2, "89011819e1ae93f1"),
    ("six, two pages", "layout 1, smaller"): (1, "8ea3441cdd8ef2d9"),
    ("three", "layout 0"): (1, "3651214be56dd2c0"),
    ("three", "layout 0, A4"): (1, "dfb3062ac4bd6fab"),
    ("three", "layout 1"): (1, "2ec6df88292a3f9b"),
    ("three", "layout 1, A4"): (1, "71cd00bde317cb6e"),
    ("three", "layout 1, smaller"): (1, "f1dbf7d859373e0e"),
    ("nine, two pages", "layout 0"): (2, "166a77f6cf380d7b"),
    ("nine, two pages", "layout 0, A4"): (2, "3a6fb4d18c902dc3"),
    ("nine, two pages", "layout 1"): (2, "69eccaf21a14a049"),
    ("nine, two pages", "layout 1, A4"): (2, "82dad0ad98eec89e"),
    ("nine, two pages", "layout 1, smaller"): (2, "2950b9518b46971b"),
}


def drawing(sheet) -> str:
    """A digest of everything a sheet draws (its lines, rules, links and page breaks, in order), its numbers rounded
    to a millionth of a point: Python 3.12 adds floats more exactly, so their last digits differ between versions
    while the file does not."""
    def plain(value):
        if isinstance(value, float):
            return round(value, 6)
        if isinstance(value, list | tuple):
            return [plain(item) for item in value]
        return value

    return hashlib.sha256(repr(plain(sheet._notes)).encode()).hexdigest()[:16]


def saved_resume(case: str) -> Resume:
    jobs, counts, certifications = SAVED[case]
    return written(career(jobs, certifications), counts)


@pytest.mark.parametrize(("case", "style"), list(DRAWN_BEFORE))
def test_saved_runs_draw_exactly_as_before(case, style, monkeypatch):
    """Apart from the contact line's LinkedIn, printed now as the underlined word 'LinkedIn' (a new look for every
    resume drawn, tests/test_header_links.py, which shows it changes nothing else): printed as its address, as when
    these were recorded, each saved run draws exactly as before."""
    monkeypatch.setattr(pdf_module, "link_word", lambda kind, link: "")
    sheet = resume_sheet(saved_resume(case), SAVED_STYLES[style])
    assert (sheet.pdf.page, drawing(sheet)) == DRAWN_BEFORE[(case, style)]


def test_a_saved_runs_word_copy_keeps_its_order_and_dates():
    doc = Document(io.BytesIO(resume_docx(saved_resume("six, two pages"), styles("Letter", 1)[0])))
    texts = [p.text for p in doc.paragraphs]
    assert not any(p.paragraph_format.page_break_before for p in doc.paragraphs)
    education = next(i for i, t in enumerate(texts) if t.startswith("EDUCATION"))
    assert education < next(i for i, t in enumerate(texts) if t.startswith("CERTIFICATIONS"))
    assert "B.S. in Computer Science · Tailspin University · Austin, TX\tAug 2011 – May 2015" in texts


JD = "Senior Full-Stack Engineer. TypeScript, React, Go and dbt. REST APIs for partners. Python is a plus."
EXTRA = CertificationChoice(name="Fabrikam Certified Data Engineer", issuer="Fabrikam", year="2023")
# (bullets after the tick, its pages, its fit notes; the hand edit's pages and fit notes), recorded on the code before
# this layout (16ec024) for runs saved at layout 1 (page target 1 or 2) and at layout 0 (page target 0)
REFIT_BEFORE = {
    ("five, one page", "layout 1", 1): (
        [5, 1, 1, 1, 1], 1,
        ["Removed 1 bullet(s) to fit one page: Bluefin Commerce: Led the checkout redesign in TypeScript an..."],
        2, ["Still 2 pages at the design's own sizes: the resume is meant to fit one page. Shorten the text."]),
    ("five, one page on A4", "layout 1, A4", 1): (
        [5, 2, 1, 1, 1], 1,
        [("Removed 2 bullet(s) to fit one page: Contoso: Rebuilt the order sync service behind the partner R... / "
          "Northwind Labs: Led the checkout redesign in TypeScript and ...")],
        2, ["Still 2 pages at the design's own sizes: the resume is meant to fit one page. Shorten the text."]),
    ("six, two pages", "layout 1", 2): ([8, 4, 3, 3, 2, 2], 2, [], 2, []),
    ("nine, two pages", "layout 1", 2): ([8, 3, 2, 2, 2, 1, 1, 1, 1], 2, [], 2, []),
    ("three", "layout 1", 1): (
        [6, 3, 2], 1,
        ["Removed 1 bullet(s) to fit one page: Contoso: Moved nightly billing reports to dbt models with te..."],
        1, []),
    ("five, one page", "layout 0", 0): ([5, 2, 1, 1, 1], 1, [], 1, []),
    ("nine, two pages", "layout 0", 0): (
        [8, 3, 2, 2, 2, 1, 1, 1, 1], 1, ["Font reduced to 8 pt and side margins to 0.5 in to fit one page."],
        1, ["Font reduced to 8 pt and side margins to 0.5 in to fit one page."]),
}


@pytest.mark.parametrize(("case", "style", "target"), list(REFIT_BEFORE))
def test_saved_runs_refit_after_a_tick_and_an_edit_as_before(client, case, style, target):
    """A run saved at layout 0 or 1 keeps its own layout through a certification tick (which prints up to 4 there, as
    before) and a hand edit: the same bullets, pages and notes as on the code before, and the same style."""
    db = client.app.state.db
    resume, saved_style = saved_resume(case), SAVED_STYLES[style]
    rows = [CertificationChoice(name=c.name, issuer=c.issuer, year=c.year, have=True) for c in resume.certifications]
    run_id = db.save_run(TailorResult(
        requested_model="demo-concise", status="ok", resume=resume, analysis=MUST, jd=JD, page_target=target,
        style=saved_style, pages=target or 1, fits=True, certifications=[*rows, EXTRA][:4], prompt_version="v45"),
        None, "")
    counts, pages, notes, edit_pages, edit_notes = REFIT_BEFORE[(case, style, target)]
    if len(rows) < 4:
        ticked = ticks(client, run_id, [True] * (len(rows) + 1))
        assert ticked.status_code == 200, ticked.text
        run = db.get_run(run_id)
        assert counts_of(run.resume) == counts and run.pages == pages and fit_notes(run.notes) == notes, run.notes
        assert len(run.resume.certifications) == len(rows) + 1  # up to 4 printed, as before
        assert run.style.layout == saved_style.layout and getattr(run.style, "break_before_job", 0) == 0
        if target:  # fitted again at the design's own sizes of its own layout
            assert run.style == styles(saved_style.paper, saved_style.layout)[0]
    edited_resume = saved_resume(case)
    db.update_run(db.get_run(run_id).model_copy(update={"resume": edited_resume, "notes": []}))
    edited = client.put(f"/api/runs/{run_id}/resume", json=unchanged(edited_resume))
    assert edited.status_code == 200, edited.text
    run = db.get_run(run_id)
    assert run.pages == edit_pages and fit_notes(run.notes) == edit_notes, run.notes
    assert run.style.layout == saved_style.layout and getattr(run.style, "break_before_job", 0) == 0


# ------------------------------------------------------------------ whole runs with the demo models
def is_heading(text: str) -> bool:
    return text in ("SUMMARY", "SKILLS", "EXPERIENCE", "CERTIFICATIONS", "EDUCATION", "PROFESSIONAL EXPERIENCE",
                    "EDUCATION AND CERTIFICATIONS")


@pytest.mark.parametrize("model", ["demo-concise", "demo-detailed"])
@pytest.mark.parametrize("jobs", [3, 4, 5, 6, 9])
@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_whole_demo_runs(router, db, model, jobs, paper):
    """End to end with the demo models: 1-4 jobs on one full page, 5 or more on two with only the two most recent on
    page 1 and page 2 at 3, 2 and 2 at most; every certification of the person's, on the Certifications line under
    the school, with no rows to tick; Education's graduation date alone on the right; Skills last (the new design)."""
    db.set_settings({"paper_size": paper})
    profile = career(jobs, 3)
    result = asyncio.run(run_tailor(router, db, profile=profile, profile_id=None, jd=SAMPLE_JD, model_id=model,
                                    save=False))
    assert result.status == "ok" and result.fits, result.error
    counts = counts_of(result.resume)
    style = result.style
    assert style.paper == paper and style.layout == 4 and style.font_pt == styles(paper, 4)[0].font_pt
    if jobs >= 5:
        _pages, plan = page_fit.plan_pages(profile, paper, date.today())
        assert result.page_target == result.pages == 2 and style.break_before_job == 2
        assert pages_of_jobs(result.resume, style) == [1, 1] + [2] * (jobs - 2)
        assert counts[1] >= 1 and counts[0] <= 8
        if model == "demo-concise":  # the new design's page 1 holds the demo-detailed draft's 14 or more bullets at
            # the second job, which keep page 1 within its page: only a draft at its plan keeps the current job ahead
            assert counts[0] > counts[1]
        assert all(1 <= n <= limit for n, limit in zip(counts[2:], plan[2:])), (counts, plan)
        if model == "demo-concise":  # it writes the counts it is given: page 2 exactly as planned
            assert counts[2:] == plan[2:], (counts, plan)
    else:
        assert result.page_target == result.pages == 1 and style.break_before_job == 0
    lines = [text for _page, text in drawn(result.resume, style)]
    headings = [text for text in lines if is_heading(text)]
    assert result.resume.certifications == profile.certifications and result.certifications == []
    assert headings[-2:] == ["EDUCATION AND CERTIFICATIONS", "SKILLS"]
    assert "May 2015" in lines and "Aug 2011 – May 2015" not in lines


def test_a_tick_on_a_run_made_in_the_two_page_layout_prints_at_most_three(client):
    """The ticks of a run made in layout 2: a fourth one ticked is remembered, but the resume shows the first 3, and
    says so."""
    from .test_api import tailor as tailor_request
    from .test_certifications import upload

    run = made_before(client, tailor_request(client, profile_id=upload(client)["id"]).json()["run_id"])
    rows = run["certifications"]
    assert len(rows) == 4 and len(run["resume"]["certifications"]) == sum(row["have"] for row in rows) <= 3
    ticked = ticks(client, run["run_id"], [True] * 4).json()
    assert len(ticked["resume"]["certifications"]) == 3
    assert [c["name"] for c in ticked["resume"]["certifications"]] == [row["name"] for row in rows[:3]]
    assert re.search(r"at most 3 certifications", ticked["message"]), ticked.get("message")


# ------------------------------------------------------------------ a career too long for page 2
def very_long(jobs: int, certifications: int = 3) -> Profile:
    """Taylor Quinn with `jobs` one-year jobs, the current one since Jan 2025, a degree and `certifications`."""
    profile = career(1, certifications)
    profile.companies = [Company(name=f"Contoso Unit {i + 1}", start=f"Jan {2025 - i}",
                                 end="Present" if i == 0 else f"Dec {2025 - i}", mode="Remote", location="Austin, TX")
                         for i in range(jobs)]
    return profile


def test_a_career_too_long_for_page_two_stays_on_two_pages_without_the_break():
    """30 jobs: page 2 cannot hold 28 of them even at 1 bullet each and the smallest font, so the fit drops the page
    break (page 1 takes older jobs too, as before the two-page layout) rather than print a third page. The older jobs
    keep their planned counts: a draft with more there loses those bullets, not page 1's, and gets no smaller font."""
    profile = very_long(30)
    pages, plan = page_fit.plan_pages(profile, "Letter", TODAY)
    style = page_fit.plan_style("Letter", pages, 30)
    assert pages == 2 and style.break_before_job == 2 and plan[2:] == [1] * 28
    fitted = page_fit.fit_new(written(profile, plan), "Letter", 2, style=style, plan=plan)
    assert (fitted.pages, fitted.style.break_before_job, fitted.removed) == (2, 0, 0), fitted.notes
    assert not any(note.startswith("Still") for note in fitted.notes), fitted.notes
    assert resume_sheet(fitted.resume, fitted.style).finish()[1] == 2 and counts_of(fitted.resume) == plan
    longer = page_fit.fit_new(written(profile, [*plan[:2], *[2] * 28]), "Letter", 2, style=style, plan=plan)
    assert counts_of(longer.resume) == plan and longer.removed == 28, (counts_of(longer.resume), longer.notes)
    assert (longer.pages, longer.style) == (2, fitted.style)
    # a certification tick fits in the run's own layout, with its break: the same way out
    _resume, ticked, ticked_pages, fits, _notes, _removed = asyncio.run(refit(fitted.resume, "Letter", 2, None, "",
                                                                              style))
    assert (ticked_pages, fits, ticked.break_before_job) == (2, True, 0)


def test_the_break_goes_only_when_two_pages_cannot_be_reached_with_it():
    """A usual career keeps its break at the design's own sizes, and a long one that fits two pages with the break at a
    smaller step of the size ladder keeps it there: the owner's page 1 comes first."""
    style = page_fit.plan_style("Letter", 2, 5)
    five = page_fit.fit_new(written(career(5, 3), [8, 5, 3, 2, 2]), "Letter", 2, style=style, plan=[8, 5, 3, 2, 2])
    assert (five.style, five.pages) == (style, 2)
    profile = very_long(18)
    pages, plan = page_fit.plan_pages(profile, "Letter", TODAY)
    kept = page_fit.fit_new(written(profile, plan), "Letter", 2, style=page_fit.plan_style("Letter", pages, 18),
                            plan=plan)
    assert kept.pages == 2 and kept.style.break_before_job == 2 and kept.style.font_pt < LADDER[0][0], kept.notes
