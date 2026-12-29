"""One page for a new run of 1-4 jobs (the owner's rule since prompt v38: words are cut, never the font or the margins),
and two pages for a career of 5 or more jobs (the owner's layout since prompt v49).

  0. before the model writes anything, plan how many bullets each job gets at the design's own sizes (plan_pages):
     - 1-4 jobs, one page: the most recent job gets 2 and every other job 1, then the most recent job's extras until it
       holds about half of all the bullets that fit (the owner's choice: about half the page), then the older jobs'
       extras (recent jobs, long stays and the jobs the person's project notes show most relevant to the posting; the
       most recent job always keeps the most) while the placeholder resume fits, or runs over by less than one of its
       two-line bullets: real bullets are mostly shorter, so the page ends full (a draft as long as its plan loses that
       one bullet by design, planned_removals, which never counts toward asking the model for a shorter draft); only
       when even that minimum overflows one page is the plan made for two (without that allowance)
     - 5 or more jobs, two pages (two_page_plan): page 1 holds only the two most recent jobs, as many bullets as fill
       it, the current job first (at most 8, the second job at most 6 and fewer than it: 8 + 5 on Letter and 8 + 6 on
       A4 for a career like the owner's); page 2 the older jobs at exactly 3 bullets for the third and 2 for every
       older one, never more to fill the page (it is about half full on purpose), then Certifications and Education.
       Only when page 2 would overflow do the oldest jobs drop to 1 bullet, the oldest first
  1. after the draft, measure it at the design's own sizes (a few milliseconds, no file is made); on two pages, a
     draft with more bullets at the older jobs than planned first loses them (over_plan_order)
  2. when it is over, remove bullets (trim_to_page). One page: the most recent job's last bullet while it holds more
     than half of them, or more than 8 (the most any job gets), and keeps the most; else the last bullet of the older
     job with the most bullets, the less relevant job first (its bullets' must-have and keyword mentions), then the
     older (removal_order). Two pages: each page gives for itself, page 1 the second job first, then the current job
     (never below the second job's count + 1), page 2 the oldest jobs first, never below 1 (page_one_order,
     page_two_order). Every job keeps its first bullet, and a bullet that holds a must-have's only mention goes last
     (but before the most recent job's lead), as does the current job's last bullet naming the post's programming
     language (the owner's rule since prompt v39, read with the post's text as the check reads it)
  3. when the planned pages cannot be reached even then, two pages from the untrimmed draft, trimmed only as far as two
     pages need; only when two pages cannot be reached at the design's sizes either, the old size ladder (fit.py), whose
     notes say the font was reduced: on the untrimmed draft when a smaller step fits it on two pages, else with only
     the bullets removed that its smallest steps need for two pages; when page 2 of a two-page run cannot hold a very
     long career's older jobs even then, the same without the page break, rather than a third page

A whole job always stays on one page (FitStyle.layout 1 to 5: its title line and all its bullets), so two pages
never split a job. Since the two-page layout (FitStyle.layout 2) a resume prints its Certifications before Education
and only the graduation date on an education row, and a two-page one of 5 or more jobs starts page 2 at its third job
(FitStyle.break_before_job). Since layout 3 (every new run, Item 17) the Certifications section holds every
certification the person saved that has not expired, each one line as printed (two when its name and issuer wrap
beside 'Credential'): the plan keeps room for every one, so a one-page resume with many of them gets fewer bullets, and
none is ever dropped to fit (layout 2 printed at most 3). Since layout 4 (every new run, Item 18) the resume is drawn
in the owner's own design (app/render/pdf.py classic_sheet): every plan and fit here measures that design, with its
own size ladder (fit.CLASSIC_LADDER). A Plan B run whose profile has a design read from the upload (FitStyle.layout
5, Item 20) is planned, measured and fitted in that design instead, with its own ladder (fit.own_ladder): when the
text does not fit, it is first made at most 1 pt smaller with slightly smaller margins, then its gaps closer, and only
then are bullets removed (_fit_own). Every fit here takes the run's own style, so runs saved before
keep their own layout: layouts 1 and 2 are fitted, refitted and checked as before, and layout 0 keeps the old fitting
(fit.py). They look exactly as they did.
"""
from __future__ import annotations

import math
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache

from ..render.pdf import page_break_job, resume_layout, resume_sheet
from ..schemas import (
    Company,
    FitStyle,
    JDAnalysis,
    Profile,
    Resume,
    ResumeExperience,
    SkillGroup,
    SourceDesign,
)
from .facts import (
    RECENCY_CAPS,
    TWO_PAGE_JOBS,
    bullet_caps,
    stay_caps,
    stay_months,
    unexpired_certifications,
)
from .fit import OWN_LAYOUT, _reduced, render_smallest, styles, try_styles

# The owner's own design (Item 18): layout 3 (every saved certification that has not expired printed, Item 17) drawn in
# the owner's one-page look, see FitStyle.layout. What every new run is laid out in
LAYOUT = 4
ONE_PAGE, TWO_PAGES = 1, 2
# The two-page layout (a career of TWO_PAGE_JOBS or more): page 1 holds only the two most recent jobs, the current one
# at most 8 bullets and the second at most 6 (RECENCY_CAPS); page 2 exactly 3 for the third job and 2 for every older
# one
PAGE_ONE_JOBS = 2
PAGE_ONE_CAPS = RECENCY_CAPS[:PAGE_ONE_JOBS]
SECOND_MONTHS = 12  # ... the second job may hold its 6 once it has lasted a year (two_page_caps)
PAGE_TWO_COUNTS = (3, 2)
MAX_REMOVED_IN_NOTE = 5
# How the notes of a fit start (fit_new, fit_report, and fit.py for older runs), see refitted_notes: the notes on how
# the text was laid out (FIT_NOTE) give way to a new fit's; a note naming the bullets removed (REMOVED_NOTE) stays while
# they are off the resume
FIT_NOTE = re.compile(r"Kept two pages|Font reduced|Still ")
REMOVED_NOTE = re.compile(r"Removed \d+ bullet\(s\) to fit ")


def design_style(paper: str = "Letter", break_before_job: int = 0, design: SourceDesign | None = None) -> FitStyle:
    """The design's own sizes in the new layout: every new run is laid out at it (the font is never reduced, except
    as the very last resort, see fit_new), with page 2 starting at the job `break_before_job` when given
    (plan_style). With the person's own `design` (a Plan B run whose profile has one, Item 20): that design at its own
    sizes (layout 5, fit.own_ladder)."""
    if design is not None:
        return styles(paper, OWN_LAYOUT, break_before_job, design)[0]
    return styles(paper, LAYOUT, break_before_job)[0]


def plan_style(paper: str, pages: int, jobs: int, design: SourceDesign | None = None) -> FitStyle:
    """The style a new run is laid out at, from its plan (plan_pages: `pages` for a career of `jobs`): the design's own
    sizes (the person's own `design` when given), and for a two-page plan of TWO_PAGE_JOBS or more jobs the page break
    before the third job, so page 1 holds only the two most recent ones. One page, or 1-4 jobs on two (their minimum
    overflows one): no break."""
    return design_style(paper, PAGE_ONE_JOBS if pages == TWO_PAGES and jobs >= TWO_PAGE_JOBS else 0, design)


def own_design(style: FitStyle | None, paper: str = "Letter") -> FitStyle:
    """The design's own sizes in a run's own layout, page break and paper (`style`, its saved style, at whatever step
    of the size ladder): a hand edit and a certification tick (a run made before layout 3) fit a run in the layout it
    was made in, so a run saved before the two-page layout, or before layout 3, keeps its look and its fit. None (a new
    run's): design_style(paper)."""
    if style is None:
        return design_style(paper)
    return styles(style.paper, style.layout, style.break_before_job, style.design)[0]


# Placeholder text at the longest the prompt asks for: a 22-word bullet (two lines, as every bullet of 16-30 words), a
# 60-word summary of 3 sentences (four lines on Letter and on A4, prompt v45), in the shape prompt v52 asks for (the
# role with its years, the post's must-haves as hands-on work, the strongest figure and the post's other areas), and 3
# skill rows of 6 items (one line each). The title line under the name is one line with or without its specialties,
# 4 since prompt v52 (pdf.title_line leaves the last out while the line would wrap).
_PLAN_BULLET = ("Built the order sync service behind the partner REST API in Go, adding retries and rate limits so "
                "integrations stayed stable at peak")
_PLAN_SUMMARY = ("Senior Full-Stack Engineer with 9+ years of experience and 6+ years building checkout and partner "
                 "integrations for e-commerce companies (PCI DSS). Built React and TypeScript checkout pages on "
                 "Node.js and PostgreSQL, cutting checkout latency from 912 to 684ms. Rolled out the order sync to "
                 "4.6K merchant stores, cutting failed syncs from 41 to 6, and fixed billing and refund bugs.")
_PLAN_SKILLS = [
    SkillGroup(category="Languages", skills=["TypeScript", "Python", "Go", "SQL", "React", "Node.js"]),
    SkillGroup(category="Cloud and Data", skills=["AWS", "PostgreSQL", "Redis", "Docker", "Terraform", "Kafka"]),
    SkillGroup(category="Practices", skills=["REST APIs", "CI/CD", "pytest", "Observability", "Code Review", "TDD"]),
]


def _plan_resume(profile: Profile, counts: list[int], today: date | None = None) -> Resume:
    return Resume(
        profile=profile.model_copy(deep=True), headline="Full-Stack Engineer", summary=_PLAN_SUMMARY,
        skills=_PLAN_SKILLS,
        experience=[ResumeExperience(company_index=i, job_title="Senior Full-Stack Engineer",
                                     bullets=[_PLAN_BULLET] * n) for i, n in enumerate(counts)],
        # room for every certification a new resume prints, each line as printed (with its link): every one the person
        # saved that has not expired on `today` (the run's day; today when not given), however many
        certifications=unexpired_certifications(profile, today),
    )


# ---------------------------------------------------------------------- relevance
_WORD = re.compile(r"[a-z][a-z0-9+#.]*[a-z0-9+#]|[a-z]")
_COMMON = frozenset("""
a about above across after again all also an and any are as at be been being both but by can could did do does each
for from had has have having how if in into is it its just more most no not of on once only or other our out over own
same should so some such than that the their them then there these they this those through to too under until up very
was we were what when where which while who why will with within without would you your
ability able add build building built work working experience experienced years year strong team teams new using use
used including include across help role roles job jobs company candidate candidates skills skill knowledge required
preferred plus etc well looking join our us
""".split())  # noqa: SIM905 (a word list reads better as text)


def _words(text: str) -> set[str]:
    return {w.strip(".") for w in _WORD.findall(text.lower()) if len(w) > 2 and w not in _COMMON}


def job_relevance(profile: Profile, jd: str) -> tuple[float, ...]:
    """How much each job's project notes share with the posting, 0..1 (the most relevant job 1), before the draft: the
    profile holds no job titles, so a job without notes scores 0. Only a tie-breaker after recency and stay length."""
    posting = _words(jd)
    shared = [len(_words(company.projects) & posting) if company.projects.strip() else 0
              for company in profile.companies]
    top = max(shared, default=0)
    return tuple(round(n / top, 3) if top else 0.0 for n in shared)


def _terms(analysis: JDAnalysis | None) -> tuple[list[str], list[str]]:
    if analysis is None:
        return [], []
    return list(analysis.must_have_skills), list(analysis.nice_to_have_skills) + list(analysis.keywords)


def draft_relevance(resume: Resume, analysis: JDAnalysis | None) -> list[float]:
    """Each job's relevance to the posting in the draft, 0..1 (the most relevant 1): its bullets' mentions of the
    posting's must-haves (counted twice) and of its other skills and keywords."""
    from .validate import (
        mentions,  # validate imports this module's callers; kept local to avoid a cycle
    )

    must, other = _terms(analysis)
    scores = []
    for exp in resume.experience:
        text = " ".join(exp.bullets)
        scores.append(2 * sum(mentions(text, t) for t in must) + sum(mentions(text, t) for t in other))
    top = max(scores, default=0)
    return [round(s / top, 3) if top else 0.0 for s in scores]


# ---------------------------------------------------------------------- the plan
# The most recent job holds about half of a plan's bullets (the owner's choice: about half the page, 5-6 bullets that
# cover the posting's main requirements, 1-2 for each older job). Once it has lasted CURRENT_MONTHS, it may hold
# CURRENT_CAP however short the older stays are (bullet_caps alone gives an 11-month job 3, or one more than any
# other job: 4 beside an 11-month one); a shorter stay keeps bullet_caps (its cap is not raised), though like any
# current job it still takes about half of the bullets that fit, up to that cap.
CURRENT_CAP, CURRENT_MONTHS = 6, 6


def plan_caps(companies: list[Company], today: date | None = None) -> list[int]:
    """Most bullets each employer can get in a new one-page run's plan (1-4 jobs): bullet_caps, except that the most
    recent job (the first) of a career of two or more may hold CURRENT_CAP once its stay is CURRENT_MONTHS or longer
    (or its dates cannot be read): 11 months and 11 months -> [6, 3], not [4, 3]. A career of one job keeps its own
    cap. The two-page layout has its own: two_page_caps."""
    caps = bullet_caps(companies, today)
    if len(caps) > 1 and (stay_months(companies[0], today) or CURRENT_MONTHS) >= CURRENT_MONTHS:
        caps[0] = max(caps[0], CURRENT_CAP)
    return caps


def two_page_caps(companies: list[Company], today: date | None = None) -> list[int]:
    """The two-page layout's bullets per employer (a career of TWO_PAGE_JOBS or more), most recent first. Page 1: the
    most each of the two most recent jobs may get, as many as fill it (two_page_plan): the current job 8 once its stay
    is CURRENT_MONTHS or longer (or its dates cannot be read; a shorter stay keeps bullet_caps), and the second job 6
    once its stay is SECOND_MONTHS or longer (a shorter one keeps its stay cap: 3, or 2 under 6 months), so the owner's
    numbers hold: 8 + 5 on Letter, 8 + 6 on the taller A4. Page 2: exactly 3 for the third job and 2 for every older
    one, each at most its stay cap (2 under 6 months, stay_caps). Relevance never changes them. Stays of 12, 18, 37, 13
    and 15 months: [8, 6, 3, 2, 2]."""
    stays = stay_caps(companies, today)
    current = (PAGE_ONE_CAPS[0] if (stay_months(companies[0], today) or CURRENT_MONTHS) >= CURRENT_MONTHS
               else bullet_caps(companies, today)[0])
    second = PAGE_ONE_CAPS[1] if (stay_months(companies[1], today) or SECOND_MONTHS) >= SECOND_MONTHS else stays[1]
    older = [min(PAGE_TWO_COUNTS[0] if index == PAGE_ONE_JOBS else PAGE_TWO_COUNTS[1], cap)
             for index, cap in enumerate(stays) if index >= PAGE_ONE_JOBS]
    return [current, second, *older]


def plan_pages(profile: Profile, paper: str = "Letter", today: date | None = None,
               relevance: tuple[float, ...] = (), design: SourceDesign | None = None) -> tuple[int, list[int]]:
    """(pages, bullets per employer, most recent first) at the design's own sizes, when every bullet is two lines
    (see module docstring). A career of TWO_PAGE_JOBS or more: two pages (two_page_plan). Else on one page about half
    of them for the most recent job, and as many as fill the page (the placeholder may run over by less than one
    bullet); two pages only when even 2 bullets for the most recent job and 1 for every other one do not fit on one. A
    short career gets every job's own cap (plan_caps). `relevance` (job_relevance) decides between older jobs otherwise
    equal on one page. The style to lay a run out at follows from the plan (plan_style). With the person's own
    `design` (a Plan B run in it, layout 5) the plan is measured in that design at its own sizes. Cached per profile,
    paper, day, relevance and design (compare mode asks once per model for the same profile and posting)."""
    key = _plan_key(profile, paper, today, relevance, design)
    pages, counts = _plan(*key)
    with _PLANNED_LOCK:  # the keys the cache now holds, in its own order: the one just asked for is the newest
        _PLANNED[key] = None
        _PLANNED.move_to_end(key)
        while len(_PLANNED) > PLAN_CACHE_SIZE:
            _PLANNED.popitem(last=False)
    return pages, list(counts)


PLAN_CACHE_SIZE = 64
_PLANNED: OrderedDict[tuple, None] = OrderedDict()  # what plan_pages' cache holds (plan_is_cached)
_PLANNED_LOCK = threading.Lock()


def _plan_key(profile: Profile, paper: str, today: date | None, relevance: tuple[float, ...] | list[float],
              design: SourceDesign | None = None) -> tuple:
    # notes, and the title and bullets the upload kept, take no room: the plan measures a placeholder resume (Plan B
    # prints the kept titles, yet both plans get the same bullets and pages: the owner's choice); the profile's design
    # counts only when the run is laid out in it (`design`)
    notes_out = profile.model_dump_json(exclude={"companies": {"__all__": {"projects", "job_title", "bullets"}},
                                                 "design": True})
    return notes_out, paper, today or date.today(), tuple(relevance), design.model_dump_json() if design else ""


def plan_is_cached(profile: Profile, paper: str = "Letter", today: date | None = None,
                   relevance: tuple[float, ...] = (), design: SourceDesign | None = None) -> bool:
    """Whether plan_pages has this plan in its cache, so it answers at once: a run then asks for it without a worker
    thread, which on a busy host can take longer to start than the answer takes."""
    key = _plan_key(profile, paper, today, relevance, design)
    with _PLANNED_LOCK:
        return key in _PLANNED


def _fewest(count: int, fits: Callable[[int], bool]) -> int:
    """The fewest of 0..`count` for which `fits` holds, found by halving: once it holds, it holds for every larger
    number (more bullets removed never take more room). `count` when it never holds."""
    if fits(0):
        return 0
    if not fits(count):
        return count
    low, high = 0, count  # fits(high), not fits(low)
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if fits(middle) else (middle, high)
    return high


def two_page_plan(profile: Profile, paper: str = "Letter", today: date | None = None,
                  design: SourceDesign | None = None) -> list[int]:
    """The two-page layout's plan for a career of TWO_PAGE_JOBS or more (see two_page_caps), at the design's own sizes
    with every bullet two lines. Page 1 is measured: the most bullets with which it still holds both jobs, the current
    job's first ([8, 1] before [7, 2]: when page 1 runs over, the second job gives first). Page 2 is fixed: only when it
    would overflow (a long career) do the oldest jobs drop to 1 bullet, the oldest first and the third job last, as
    few as page 2 needs; when even every one at 1 does not fit, all at 1 (fit_new then reaches two pages: at a smaller
    step, or without the page break). Measured in the person's own `design` when given."""
    today = today or date.today()
    caps = two_page_caps(profile.companies, today)
    style = design_style(paper, PAGE_ONE_JOBS, design)
    current, older = caps[0], caps[PAGE_ONE_JOBS:]

    def page_one(total: int) -> list[int]:  # the two most recent jobs' bullets, `total` in all
        first = min(current, total - 1)
        return [first, total - first]

    def holds(total: int) -> bool:  # page 1 holds both jobs: the third starts page 2
        laid_out = resume_sheet(_plan_resume(profile, [*page_one(total), *older], today), style)
        return laid_out.job_pages[PAGE_ONE_JOBS] == TWO_PAGES

    most = current + min(caps[1], current - 1)
    counts = [*page_one(most - _fewest(most - 2, lambda fewer: holds(most - fewer))), *older]
    drops = [(index, level) for index in range(len(counts) - 1, PAGE_ONE_JOBS - 1, -1)
             for level in range(counts[index] - 1, 0, -1)]  # (job, bullets it keeps): the oldest first

    def dropped(n: int) -> list[int]:
        planned = list(counts)
        for index, level in drops[:n]:
            planned[index] = level
        return planned

    return dropped(_fewest(len(drops), lambda n: resume_layout(_plan_resume(profile, dropped(n), today), style)[0]
                           <= TWO_PAGES))


@lru_cache(maxsize=PLAN_CACHE_SIZE)
def _plan(profile_json: str, paper: str, today: date, relevance: tuple[float, ...],
          design_json: str = "") -> tuple[int, tuple[int, ...]]:
    profile = Profile.model_validate_json(profile_json)
    design = SourceDesign.model_validate_json(design_json) if design_json else None
    if len(profile.companies) >= TWO_PAGE_JOBS:
        return TWO_PAGES, tuple(two_page_plan(profile, paper, today, design))
    caps = plan_caps(profile.companies, today)
    if not caps:
        return ONE_PAGE, ()
    style = design_style(paper, design=design)

    def pages(counts: list[int]) -> int:
        return resume_layout(_plan_resume(profile, counts, today), style)[0]

    if pages(caps) <= ONE_PAGE:
        return ONE_PAGE, tuple(caps)
    least = [min(2, caps[0])] + [min(1, cap) for cap in caps[1:]]
    if pages(least) <= ONE_PAGE:  # one page, filled: one bullet fewer must fit (the current job has 2 or more)
        return ONE_PAGE, tuple(_most_that_fit(profile, caps, least, today, relevance,
                                              lambda counts: pages([counts[0] - 1, *counts[1:]]) <= ONE_PAGE))
    # two pages, without that allowance: whole jobs move to the next page, so a bullet too many there can cost more
    # than one removed bullet
    two = [min(2, cap) for cap in caps]
    start = two if pages(two) <= TWO_PAGES else least
    return TWO_PAGES, tuple(_most_that_fit(profile, caps, start, today, relevance,
                                           lambda counts: pages(counts) <= TWO_PAGES))


def extra_order(profile: Profile, caps: list[int], start: list[int], today: date,
                relevance: tuple[float, ...] = ()) -> list[tuple[int, int]]:
    """(employer, bullet number) for every bullet above `start`, in the order they are handed out: recent roles
    first, long stays before short ones, the more relevant job before an otherwise equal one; the most recent role
    stays one ahead (its bullet N+1 comes before any other role's bullet N)."""
    years = [min((stay_months(c, today) or 12) / 12, 3) for c in profile.companies]  # unreadable dates: 1 year

    def score(index: int, level: int) -> float:
        weight = relevance[index] if index < len(relevance) else 0.0
        return level + 0.75 * index - 0.5 * years[index] - weight

    others = [(score(index, level), index, level) for index, cap in enumerate(caps) if index
              for level in range(start[index] + 1, cap + 1)]
    lead: dict[int, float] = {}  # the most recent role's bullet N+1 goes before any other role's bullet N
    for value, _index, level in others:
        lead[level + 1] = min(lead.get(level + 1, math.inf), value)
    first, best = [], math.inf
    for level in range(caps[0], start[0], -1):  # from its last bullet down, so its own stay in order
        best = min(best, score(0, level), lead.get(level, math.inf))
        first.append((best, 0, level))
    return [(index, level) for _value, index, level in sorted(others + first)]  # a tie: the most recent role first


def _most_that_fit(profile: Profile, caps: list[int], start: list[int], today: date, relevance: tuple[float, ...],
                   fits) -> list[int]:
    """The most bullets above `start` that `fits` allows, the most recent job first: its extras until it holds about
    half of them all (ceil of half, up to its cap), then extra_order for the rest (the older jobs' extras, and its own
    above that half where it must stay ahead). How many fit in all is found first, with its extras all first: on one
    page every placeholder bullet takes the same room, so the total does not depend on who gets them (on two pages
    whole jobs move between pages, so it is close). For example 10 that fit for 5 jobs: [5, 2, 1, 1, 1]."""

    def longest(extras: list[tuple[int, int]]) -> list[int]:
        """`start` with the longest run of `extras` that fits, found by halving: more bullets never take less room."""

        def with_first(n: int) -> list[int]:
            counts = list(start)
            for index, level in extras[:n]:
                counts[index] = max(counts[index], level)
            return counts

        if fits(with_first(len(extras))):
            return with_first(len(extras))
        low, high = 0, len(extras)  # with_first(low) fits, with_first(high) does not
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if fits(with_first(middle)) else (low, middle)
        return with_first(low)

    def first_to(level: int) -> list[tuple[int, int]]:  # the most recent job's extras up to `level`, then the rest
        own = [(0, n) for n in range(start[0] + 1, level + 1)]
        return own + extra_order(profile, caps, [max(start[0], level), *start[1:]], today, relevance)

    room = sum(longest(first_to(caps[0])))
    return longest(first_to(min(caps[0], math.ceil(room / 2))))


def planned_removals(profile: Profile, counts: list[int], pages: int, paper: str = "Letter",
                     style: FitStyle | None = None) -> int:
    """Bullets a draft as long as its plan (plan_pages: `pages`, `counts`) loses by design: 1 when a one-page plan
    fills its page, its placeholder running over by less than one of its bullets (_plan), else 0 (a career of one job
    keeps room to spare, and a two-page plan has no such allowance). Measured at the run's `style` (plan_style; the
    design's own sizes when not given). One layout, a few milliseconds."""
    return int(pages == ONE_PAGE and measure(_plan_resume(profile, counts), paper, style) > ONE_PAGE)


# ---------------------------------------------------------------------- after the draft
def measure(resume: Resume, paper: str = "Letter", style: FitStyle | None = None) -> int:
    """Pages at the design's own sizes in the new layout, or at a run's own `style` (plan_style, own_design: its layout
    and page break). No file is made."""
    return resume_layout(resume, style or design_style(paper))[0]


def _must_mentions(resume: Resume, analysis: JDAnalysis | None) -> dict[tuple[int, int], set[str]]:
    """For each bullet (job position, bullet index), the must-haves it mentions that the summary does not: removing the
    last bullet left that mentions one would leave the posting's requirement unshown."""
    from .validate import mentions

    must, _other = _terms(analysis)
    found: dict[tuple[int, int], set[str]] = {}
    for term in dict.fromkeys(must):
        if mentions(resume.summary, term):
            continue
        for i, exp in enumerate(resume.experience):
            for j, bullet in enumerate(exp.bullets):
                if mentions(bullet, term):
                    found.setdefault((i, j), set()).add(term)
    return found


def _language_places(resume: Resume, analysis: JDAnalysis | None, jd: str = "") -> tuple[int, set[int]] | None:
    """(the current job's position, its bullets that each name the post's programming language), read by
    validate.missing_language itself with the post's text `jd`, as the fix round and the final check read it: the
    owner's rule since prompt v39, which trimming must not undo. None when the rule does not apply (the current job
    passes the check without any bullet: work not built in code whose post names no language)."""
    from .validate import current_job, missing_language

    job = current_job(resume)
    if job is None:
        return None

    def missing(bullets: list[str]) -> bool:  # the check, with only these bullets at the current job
        trial = [exp.model_copy(update={"bullets": bullets}) if exp is job else exp for exp in resume.experience]
        return missing_language(resume.model_copy(update={"experience": trial}), analysis, jd) is not None

    if not missing([]):
        return None
    position = next(i for i, exp in enumerate(resume.experience) if exp is job)
    return position, {j for j, bullet in enumerate(job.bullets) if not missing([bullet])}


# How an order picks the job that gives next: choose(alive, protect, removable) -> (position, guarded), or None to end
# the pass (see _order)
Choose = Callable[[list[list[int]], bool, Callable[[int, bool], list[int]]], "tuple[int, bool] | None"]


def removal_order(resume: Resume, analysis: JDAnalysis | None = None, relevance: list[float] | None = None,
                  jd: str = "") -> list[tuple[int, int]]:
    """(job position, bullet index) in the order trim_to_page removes bullets from a resume without a page break (one
    page, or two for a career of 1-4 jobs or a run saved before), without any layout: from the most recent job only
    while it holds more than half of the bullets left, or more than 8 (the most any job gets: on two pages half of them
    can be more), and keeps the most after it ([6, 2, 1, 1, 1] -> [5, 2, 1, 1, 1]; [11, 3, 2, ...] -> [8, 3, 2, ...]),
    else from the older job with the most bullets, the less relevant one and then the older one first ([5, 2, 1, 1, 1]
    -> [5, 1, 1, 1, 1]); within a job its last bullet. A bullet holding a must-have's only mention among the bullets
    left goes only when no other bullet can (so the most recent job gives one of its others first, even at half), or
    when only the most recent job's are left and taking one would end its lead; so does the current job's last bullet
    still naming the post's programming language (_order, with the post's text `jd`). Every job keeps its first
    bullet."""
    relevance = relevance if relevance is not None else draft_relevance(resume, analysis)

    def weight(i: int) -> float:
        return relevance[i] if i < len(relevance) else 0.0

    def choose(alive: list[list[int]], protect: bool,
               removable: Callable[[int, bool], list[int]]) -> tuple[int, bool] | None:
        jobs = [i for i in range(len(alive)) if removable(i, protect)]
        if not jobs:
            return None
        guarded = protect
        older = [i for i in jobs if i]
        lead_kept = len(alive[0]) - 1 > max((len(bullets) for bullets in alive[1:]), default=0)
        # more than half of the bullets left, or more than any job gets (RECENCY_CAPS: 8, a two-page plan's cap)
        over = 2 * len(alive[0]) > sum(map(len, alive)) or len(alive[0]) > RECENCY_CAPS[0]
        if 0 in jobs and over and lead_kept:
            jobs = [0]  # the most recent job gives
        elif older:
            jobs = older
        elif protect and not lead_kept:
            # only the most recent job could give, and that would end its lead: first an older job's bullet holding a
            # must-have's only mention
            held_older = [i for i in range(1, len(alive)) if removable(i, False)]
            if held_older:
                jobs, guarded = held_older, False
        return max(jobs, key=lambda i: (len(alive[i]) - weight(i), i)), guarded

    return _order(resume, analysis, jd, choose)


def page_one_order(resume: Resume, split: int = PAGE_ONE_JOBS, analysis: JDAnalysis | None = None,
                   jd: str = "") -> list[tuple[int, int]]:
    """(job position, bullet index) in the order bullets go when page 1 of a two-page resume runs over (its jobs before
    `split`, the job that starts page 2): first a job over the most it gets (the current job over 8, then the second
    over 6: a draft that ignored its plan), then the second job, down to its first bullet, then the current job, never
    below the second job's count + 1 (so never its lead). [12, 7] -> [8, 7] -> [8, 6] -> [8, 1] -> [2, 1]. A bullet
    holding a must-have's only mention, or the current job's last naming the post's language, goes last (_order)."""
    page = range(min(split, len(resume.experience)))

    def choose(alive: list[list[int]], protect: bool,
               removable: Callable[[int, bool], list[int]]) -> tuple[int, bool] | None:
        jobs = [i for i in page if removable(i, protect)]
        over = [i for i in jobs if len(alive[i]) > PAGE_ONE_CAPS[min(i, len(PAGE_ONE_CAPS) - 1)]]
        if over:
            return min(over), protect  # the current job first
        older = [i for i in jobs if i]
        if older:
            return max(older, key=lambda i: (len(alive[i]), i)), protect
        second = max((len(alive[i]) for i in page if i), default=0)
        return (0, protect) if 0 in jobs and len(alive[0]) - 1 > second else None

    return _order(resume, analysis, jd, choose)


def page_two_order(resume: Resume, split: int = PAGE_ONE_JOBS, analysis: JDAnalysis | None = None,
                   jd: str = "") -> list[tuple[int, int]]:
    """(job position, bullet index) in the order bullets go when page 2 of a two-page resume runs over (its jobs from
    `split` on): the oldest job first, down to its first bullet, then the next oldest, the third job last. A bullet
    holding a must-have's only mention goes last (_order)."""

    def choose(alive: list[list[int]], protect: bool,
               removable: Callable[[int, bool], list[int]]) -> tuple[int, bool] | None:
        jobs = [i for i in range(split, len(alive)) if removable(i, protect)]
        return (max(jobs), protect) if jobs else None

    return _order(resume, analysis, jd, choose)


def over_plan_order(resume: Resume, plan: list[int], split: int = PAGE_ONE_JOBS, analysis: JDAnalysis | None = None,
                    jd: str = "") -> list[tuple[int, int]]:
    """(job position, bullet index) of every bullet that takes a two-page draft's older jobs (from `split` on) down to
    their planned counts (`plan`: bullets per employer, as plan_pages gives them): page 2 holds exactly those, never
    more to fill it. The page-1 jobs go down to their caps (PAGE_ONE_CAPS: 8 and 6) too, even when page 1 has room
    for more: a draft that gives the second job more bullets than its plan would otherwise put more under it than
    under the current job. The oldest job first; within a job, a bullet holding a must-have's only mention goes last
    (_order)."""
    def most(position: int) -> int:
        index = resume.experience[position].company_index
        return plan[index] if 0 <= index < len(plan) else len(resume.experience[position].bullets)

    def choose(alive: list[list[int]], protect: bool,
               removable: Callable[[int, bool], list[int]]) -> tuple[int, bool] | None:
        jobs = [i for i in range(len(alive))
                if len(alive[i]) > (most(i) if i >= split else PAGE_ONE_CAPS[min(i, len(PAGE_ONE_CAPS) - 1)])
                and removable(i, protect)]
        return (max(jobs), protect) if jobs else None

    return _order(resume, analysis, jd, choose)


def _order(resume: Resume, analysis: JDAnalysis | None, jd: str, choose: Choose) -> list[tuple[int, int]]:
    """(job position, bullet index) in the order bullets go, the job each time chosen by `choose(alive, protect,
    removable)`: (position, guarded), or None to end the pass. `alive` holds each job's bullets left, and
    removable(position, guarded) the job's bullets that may go: never its first, and while `guarded` never a bullet
    holding a must-have's only mention among the bullets left (_must_mentions: one mentioned twice is held once the
    other bullet has gone), nor the current job's last bullet still naming the post's programming language
    (_language_places, with the post's text `jd`), counting its first bullet. A first pass guards them (`protect`), a
    second one takes any."""
    mentioned = _must_mentions(resume, analysis)
    holders: dict[str, set[tuple[int, int]]] = {}  # the bullets left that mention each must-have
    for place, terms in mentioned.items():
        for term in terms:
            holders.setdefault(term, set()).add(place)
    # each bullet that is the only one left mentioning one of its must-haves: kept up to date as bullets go, so each
    # step costs what a set lookup costs
    held = {next(iter(places)) for places in holders.values() if len(places) == 1}
    language = _language_places(resume, analysis, jd)
    alive = [list(range(len(exp.bullets))) for exp in resume.experience]
    order: list[tuple[int, int]] = []

    def removable(position: int, protect: bool) -> list[int]:
        rest = alive[position][1:]  # never the first bullet: the job's strongest
        if not protect:
            return rest
        kept = [j for j in rest if (position, j) not in held]
        if language is not None and position == language[0]:
            naming = [j for j in alive[position] if j in language[1]]  # with its first bullet, which never goes
            if len(naming) == 1:  # the last one left that names the post's language
                kept = [j for j in kept if j != naming[0]]
        return kept

    for protect in (True, False):
        while True:
            chosen = choose(alive, protect, removable)
            if chosen is None:
                break
            position, guarded = chosen
            index = removable(position, guarded)[-1]
            alive[position].remove(index)
            order.append((position, index))
            for term in mentioned.get((position, index), ()):
                places = holders[term]
                places.discard((position, index))
                if len(places) == 1:  # the last bullet left that mentions it
                    held.add(next(iter(places)))
    return order


def _without(resume: Resume, order: list[tuple[int, int]], k: int) -> Resume:
    work = resume.model_copy(deep=True)
    gone: dict[int, set[int]] = {}
    for position, index in order[:k]:
        gone.setdefault(position, set()).add(index)
    for position, indexes in gone.items():
        exp = work.experience[position]
        exp.bullets = [b for j, b in enumerate(exp.bullets) if j not in indexes]
    return work


@dataclass
class Trim:
    resume: Resume
    pages: int
    removed: list[str] = field(default_factory=list)  # 'Company: bullet' for each bullet removed, in order


def _removed(resume: Resume, places: list[tuple[int, int]]) -> list[str]:
    """'Company: bullet' for each of these bullets of `resume`, in order (Trim.removed)."""
    names = resume.profile.companies
    return [f"{names[resume.experience[p].company_index].name}: {resume.experience[p].bullets[j]}" for p, j in places]


def trim_to_page(resume: Resume, paper: str, target: int, analysis: JDAnalysis | None = None,
                 relevance: list[float] | None = None, at: list[FitStyle] | None = None, jd: str = "",
                 style: FitStyle | None = None) -> Trim:
    """The fewest bullets removed (removal_order, `jd` the post's text) for the resume to fit `target` pages at the
    design's own sizes, or at the run's own `style` (plan_style, own_design), or at whichever of the styles `at` takes
    the fewest pages, found by halving (a few layouts of ~3 ms); with every removable bullet gone when even that does
    not fit. On two pages with a page break (FitStyle.break_before_job) each page gives for itself (_trim_pages). Works
    on a copy."""
    style = style or design_style(paper)
    at = at or [style]
    split = page_break_job(style, len(resume.experience))
    if split > 0 and target >= TWO_PAGES:
        return _trim_pages(resume, split, target, analysis, at, jd)
    order = removal_order(resume, analysis, relevance, jd)
    seen: dict[int, int] = {}

    def pages(k: int) -> int:
        if k not in seen:
            work = _without(resume, order, k)
            seen[k] = min(resume_layout(work, step)[0] for step in at)
        return seen[k]

    k = _fewest(len(order), lambda k: pages(k) <= target)  # fewer removals never fit better
    if not k:
        return Trim(resume.model_copy(deep=True), pages(0))
    return Trim(_without(resume, order, k), pages(k), _removed(resume, order[:k]))


def _trim_pages(resume: Resume, split: int, target: int, analysis: JDAnalysis | None, at: list[FitStyle],
                jd: str) -> Trim:
    """trim_to_page for a two-page resume whose page 2 starts at the job `split`: page 1 can only give to page 1, page 2
    to page 2. So first the fewest of page 1's bullets (page_one_order) for its jobs to fit on it, then the fewest of
    page 2's (page_two_order) for the resume to fit `target` pages, each found by halving, at whichever of the styles
    `at` fits."""
    def page_one_holds(work: Resume) -> bool:  # its jobs fit on page 1: page 2 starts at the job `split`
        return any(resume_sheet(work, step).job_pages[split] == TWO_PAGES for step in at)

    first = page_one_order(resume, split, analysis, jd)
    given = _fewest(len(first), lambda k: page_one_holds(_without(resume, first, k)))
    work = _without(resume, first, given)
    second = page_two_order(work, split, analysis, jd)  # on what page 1 left: its held bullets follow the ones gone
    seen: dict[int, int] = {}

    def pages(k: int) -> int:
        if k not in seen:
            seen[k] = min(resume_layout(_without(work, second, k), step)[0] for step in at)
        return seen[k]

    k = _fewest(len(second), lambda k: pages(k) <= target)
    return Trim(_without(work, second, k), pages(k), _removed(resume, first[:given]) + _removed(work, second[:k]))


def pages_word(pages: int) -> str:
    return {1: "one page", 2: "two pages"}.get(pages, f"{pages} pages")


PLAN_REASON = "the plan for page 2"  # why to_plan's bullets go: the plan, not the pages (page 2 may have room)


def removed_note(removed: list[str], pages: int, reason: str = "") -> str:
    """'Removed 2 bullet(s) to fit two pages: ...', naming the first bullets removed; to fit `reason` instead of the
    pages when they went for another reason (PLAN_REASON). Either way it is a REMOVED_NOTE."""
    shown = " / ".join(r[:60] + "..." for r in removed[:MAX_REMOVED_IN_NOTE])
    more = f" and {len(removed) - MAX_REMOVED_IN_NOTE} more" if len(removed) > MAX_REMOVED_IN_NOTE else ""
    return f"Removed {len(removed)} bullet(s) to fit {reason or pages_word(pages)}: {shown}{more}"


def removal_notes(planned: list[str], removed: list[str], pages: int) -> list[str]:
    """The notes on a fit's removed bullets: the ones beyond the plan for page 2 (to_plan, `planned`: they go even when
    page 2 has room) apart from the ones the `pages` needed (`removed`), so no note says a bullet went to fit the pages
    when it did not. 'Removed 3 bullet(s) to fit the plan for page 2: Contoso: ...'."""
    return ([removed_note(planned, pages, PLAN_REASON)] if planned else []) + (
        [removed_note(removed, pages)] if removed else [])


def refitted_notes(notes: list[str], fit: list[str], restored: bool = False) -> list[str]:
    """A run's notes after it is fitted again (a hand edit, a certification tick), each note once: the earlier fit's
    notes on the layout (FIT_NOTE: two pages kept, the font reduced, still over) give way to the new fit's `fit`. A note
    naming removed bullets (REMOVED_NOTE: when the run was made, or by a tick) stays while they are off the resume; only
    `restored` (a tick that started again from the bullets an earlier tick removed, TailorResult.untrimmed) drops the
    last such note, that tick's, with any copy of it."""
    removed = [note for note in notes if REMOVED_NOTE.match(note)]
    back = removed[-1] if restored and removed else None
    return list(dict.fromkeys([note for note in notes if note != back and not FIT_NOTE.match(note)] + fit))


def shortest_over_two(resume: Resume, paper: str = "Letter", style: FitStyle | None = None) -> bool:
    """Whether the text is over two pages at the design's own sizes (in the run's own `style`, own_design) even with
    every removable bullet gone (each job with only its first): only then does fit_new lay it out on the size ladder."""
    order = removal_order(resume)
    return measure(_without(resume, order, len(order)), paper, style) > TWO_PAGES


def on_the_ladder(resume: Resume, paper: str, document: str = "Resume",
                  style: FitStyle | None = None) -> tuple[FitStyle, int, bytes, list[str]]:
    """Text over two pages at the design's own sizes, as it is, on the old size ladder (fit.py) in the run's own layout
    and page break (`style`, its design style: plan_style, own_design; the new layout when not given): the largest step
    that fits two pages (try_styles), else the smallest step (render_smallest); a note says the font was reduced (and to
    fit how many pages, only when it does)."""
    design = style or design_style(paper)
    paper, own = design.paper, {"layout": design.layout, "break_before_job": design.break_before_job}
    found = try_styles(resume, paper, document, **own)
    if found:
        small, pages, pdf, notes = found
    else:
        small, pages, pdf = render_smallest(resume, paper, document, **own)
        notes = []
    if not any(note.startswith("Font reduced") for note in notes) and small != design:
        to_fit = f" to fit {pages_word(pages)}" if pages <= TWO_PAGES else ""
        notes.append(f"Font reduced to {small.font_pt:g} pt{to_fit}.")
    return small, pages, pdf, notes


@dataclass
class Fitted:
    resume: Resume
    style: FitStyle
    pages: int
    notes: list[str] = field(default_factory=list)
    removed: int = 0  # bullets removed
    pdf: bytes | None = None  # made only by the size ladder (the last resort); else made by the caller


def to_plan(resume: Resume, plan: list[int] | None, style: FitStyle, analysis: JDAnalysis | None = None,
            jd: str = "") -> Trim:
    """The draft with the older jobs on page 2 of a two-page run (its `style` breaks the page) at their planned counts
    (`plan`, over_plan_order): the model is asked for exactly 3 and 2 there, so a draft with more loses them even with
    room left. The draft itself with no page break or no plan (a tick or a hand edit keeps what the person has). Never
    changes `resume`."""
    split = page_break_job(style, len(resume.experience))
    if split < 0 or not plan:
        return Trim(resume, 0)
    order = over_plan_order(resume, plan, split, analysis, jd)
    return Trim(_without(resume, order, len(order)), 0, _removed(resume, order))


def fit_new(resume: Resume, paper: str, target: int, analysis: JDAnalysis | None = None,
            document: str = "Resume", jd: str = "", style: FitStyle | None = None,
            plan: list[int] | None = None) -> Fitted:
    """A run's resume on `target` pages (plan_pages) at the design's own sizes in the run's own layout and page break
    (`style`: plan_style for a new run, own_design for a saved one; the new layout when not given): as it is, or with
    the fewest bullets removed (trim_to_page; `analysis` and the post's text `jd` keep the must-haves and the post's
    language); on two pages with a page break, first with the older jobs at their planned counts (to_plan, from the
    counts the model was asked for, `plan`); when one page cannot be reached even then, two pages from the untrimmed
    draft; only when two pages cannot be reached at the design's sizes either, the old size ladder (on_the_ladder, its
    note says the font was reduced) on the untrimmed draft when one of its steps fits it on two pages, else with the
    fewest bullets removed for two pages at its smallest steps, else on the shortest version. When a page break leaves
    even that over two pages (page 2 cannot hold the older jobs of a very long career, about 20 jobs or more), the same
    fit without the break, as before the two-page layout (page 1 takes older jobs too, which keep their planned counts),
    when it takes fewer pages. Never changes `resume`."""
    style = style or design_style(paper)
    relevance = draft_relevance(resume, analysis)
    planned = to_plan(resume, plan, style, analysis, jd)
    fitted = _fit_planned(planned, paper, target, analysis, relevance, document, jd, style)
    if fitted.pages > TWO_PAGES and style.break_before_job:
        flowing = _fit_planned(planned, paper, target, analysis, relevance, document, jd,
                               style.model_copy(update={"break_before_job": 0}))
        if flowing.pages < fitted.pages:
            return flowing
    return fitted


def own_step(resume: Resume, ladder: list[FitStyle], pages: int, paper: str = "Letter") -> FitStyle | None:
    """The largest step of an own design's ladder (fit.own_ladder) at which the resume takes at most `pages` pages, or
    None."""
    return next((step for step in ladder if measure(resume, paper, step) <= pages), None)


def _fit_own(planned: Trim, paper: str, target: int, analysis: JDAnalysis | None, relevance: list[float], jd: str,
             style: FitStyle) -> Fitted:
    """fit_new in the person's own design (layout 5, the owner's rule for it): the text as it is at the largest step
    of its ladder that fits `target` pages (the source's sizes, then at most 1 pt smaller with slightly smaller
    margins, then the gaps closer: fit.own_ladder); only when even the compact steps do not hold it, the fewest bullets
    removed (trim_to_page, at the compact steps), at the largest step that then fits. One page that cannot be reached
    even so gives two pages from the untrimmed draft, in the same order; text over two pages even then keeps the
    shortest version at the step with the fewest pages. A note says when the font was made smaller.
    A known trade-off: the run fills each bullet's last line (rules.short_endings, the quick line fix) at the source's
    size, the ladder's first step. A smaller step puts more words on a line, so a bullet that was full there may end
    short in a resume printed up to 1 pt smaller. The owner's order (make it smaller before cutting a bullet) is kept;
    the endings are not measured again at the smaller step."""
    ladder = styles(style.paper, style.layout, style.break_before_job, style.design)
    floor = ladder[-2:]
    draft = planned.resume

    def fitted(resume: Resume, step: FitStyle, pages: int, removed: list[str], extra: list[str]) -> Fitted:
        notes = list(extra)
        if step.font_pt < ladder[0].font_pt or step.spacing < 1:
            notes.append(f"{_reduced(step)} to fit {pages_word(min(pages, TWO_PAGES))}.")
        notes += removal_notes(planned.removed, removed, min(pages, TWO_PAGES))
        return Fitted(resume, step, pages, notes, len(planned.removed) + len(removed))

    for pages in sorted({target, TWO_PAGES}):
        extra = [] if pages == target else [
            "Kept two pages: even one bullet for each older job does not fit on one page in your design."]
        step = own_step(draft, ladder, pages, paper)
        if step is not None:
            return fitted(draft, step, measure(draft, paper, step), [], extra)
        trim = trim_to_page(draft, paper, pages, analysis, relevance, floor, jd=jd, style=floor[0])
        step = own_step(trim.resume, ladder, pages, paper)
        if step is not None:
            return fitted(trim.resume, step, measure(trim.resume, paper, step), trim.removed, extra)
    trim = trim_to_page(draft, paper, TWO_PAGES, analysis, relevance, floor, jd=jd, style=floor[0])
    step = min(floor, key=lambda candidate: measure(trim.resume, paper, candidate))
    result = fitted(trim.resume, step, measure(trim.resume, paper, step), trim.removed, [])
    result.notes.append(f"Still more than {pages_word(TWO_PAGES)} after trimming. Shorten the text in the editor.")
    return result


def _fit_planned(planned: Trim, paper: str, target: int, analysis: JDAnalysis | None, relevance: list[float],
                 document: str, jd: str, style: FitStyle) -> Fitted:
    """fit_new for a draft already at its planned counts (`planned`, to_plan, with the bullets that took it there) at
    the run's `style`."""
    if style.layout >= OWN_LAYOUT and style.design is not None:
        return _fit_own(planned, paper, target, analysis, relevance, jd, style)
    draft = planned.resume
    first = trim_to_page(draft, paper, target, analysis, relevance, jd=jd, style=style)
    if first.pages <= target:
        removed = planned.removed + first.removed
        notes = removal_notes(planned.removed, first.removed, target)
        return Fitted(first.resume, style, first.pages, notes, len(removed))
    if target < TWO_PAGES:
        two = trim_to_page(draft, paper, TWO_PAGES, analysis, relevance, jd=jd, style=style)
        if two.pages <= TWO_PAGES:
            removed = planned.removed + two.removed
            notes = [("Kept two pages: even one bullet for each older job does not fit on one page at the design's "
                      "own sizes.")]
            notes += removal_notes(planned.removed, two.removed, TWO_PAGES)
            return Fitted(two.resume, style, two.pages, notes, len(removed))
    # the size ladder: the untrimmed draft when its smallest steps fit it on two pages (then try_styles finds the
    # largest step that does), else trimmed only as far as they need, else the shortest version (every removable bullet
    # gone) at the smallest step; every step in the run's own layout and page break
    floor = styles(style.paper, style.layout, style.break_before_job)[-2:]
    kept = trim_to_page(draft, paper, TWO_PAGES, analysis, relevance, floor, jd=jd, style=style)
    small, pages, pdf, notes = on_the_ladder(kept.resume, paper, document, style)
    removed = planned.removed + kept.removed
    notes += removal_notes(planned.removed, kept.removed, min(pages, TWO_PAGES))
    if pages > TWO_PAGES:
        notes.append(f"Still more than {pages_word(TWO_PAGES)} after trimming. Shorten the text in the editor.")
    return Fitted(kept.resume, small, pages, notes, len(removed), pdf)
