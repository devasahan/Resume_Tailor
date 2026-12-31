"""Prompt files plus the small functions that fill them in.

Bump PROMPT_VERSION whenever the wording changes; every run records the version it used.
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from datetime import date
from functools import cache
from pathlib import Path

from ..pipeline.facts import (
    TWO_PAGE_JOBS,
    UNKNOWN_YEARS,
    bullet_caps,
    experience_before,
    is_current,
    is_expired,
    months_phrase,
    stay_months,
)
from ..pipeline.notes import clean_notes
from ..schemas import (
    PLANS,
    CareerStep,
    Certification,
    Company,
    FitStyle,
    JDAnalysis,
    Resume,
)

PROMPT_VERSION = "v57"
RETRY_MARKER = "Your previous answer was rejected"

_DIR = Path(__file__).parent
_TOKEN = re.compile(r"\{\{(\w+)\}\}")

SHORTEN_NOTE = (
    " The previous draft did not fit its page plan, so some employers above now get fewer bullets. Keep every bullet "
    "to one or two full lines and the summary at 45-60 words, but keep the same quality: each bullet still says what "
    "was done, how, and what changed, each percentage keeps its base, and every must-have phrase from the job "
    "description still appears word for word in the summary or a bullet."
)


@cache
def _read(name: str) -> str:
    """A prompt file, read once per process: the files change only with a deploy, which restarts the app, and on a
    host's network storage each read can be slow."""
    return (_DIR / name).read_text(encoding="utf-8")


def read_all() -> int:
    """Read every prompt file now (when the server starts, see main.warm_up). Returns how many there are."""
    names = sorted(path.name for path in _DIR.glob("*.md"))
    for name in names:
        _read(name)
    return len(names)


def _fill(template: str, **values: str) -> str:
    # One pass, so text inside a value (a job description with braces) is never re-interpreted.
    return _TOKEN.sub(lambda m: values.get(m.group(1), m.group(0)), template)


# The Tailor page's Plan A / Plan B switch. Plan A (every run before it) writes the job titles as a career path and the
# bullets from the job post. Plan B keeps each job's title as the uploaded resume writes it (Company.job_title) and
# builds each job's bullets from its own original bullets (Company.bullets). The wording that differs lives in
# plan_a.md and plan_b.md, one part per {{token}} of system.md and revise.md, so Plan A's prompt stays word for word as
# it was (PROMPT_VERSION covers both: the plan is saved with the run, TailorResult.plan).
_PART = re.compile(r"^@@ (\w+)\n", re.MULTILINE)


@cache
def plan_parts(plan: str = "A") -> dict[str, str]:
    """The plan's own wording, by token: each part of plan_<plan>.md, from its '@@ token' line to the next one, without
    the line break that ends it."""
    if plan not in PLANS:
        raise ValueError(f"plan must be one of {PLANS}")
    pieces = _PART.split(_read(f"plan_{plan.lower()}.md"))
    return {name: text.removesuffix("\n") for name, text in zip(pieces[1::2], pieces[2::2])}


# the last line of <employers> when the page plan is two pages (system.md: "or two pages when <employers> says so"): for
# a career of 1-4 jobs whose minimum does not fit one page, and for a career of 5 or more jobs (the two-page layout)
TWO_PAGES_LINE = ("The resume is planned for two pages (about 900 words): even one bullet per older job does not fit "
                  "on one page.")
TWO_PAGE_LAYOUT_LINE = ("The resume is planned for two pages: page 1 holds the two most recent jobs, page 2 the older "
                        "ones. The current job carries the most detail.")
# ... and when a job after the first is marked current too (a contract that ended, or a side job, listed before the
# current job): the plan gives the job listed first the most bullets (page_fit.two_page_caps), so the line says so
TWO_PAGE_FIRST_LINE = ("The resume is planned for two pages: page 1 holds the two most recent jobs, page 2 the older "
                       "ones. The job listed first carries the most detail.")


def describe_companies(
    companies: list[Company], bullets: list[int] | None = None, today: date | None = None, pages: int = 1,
    plan: str = "A",
) -> str:
    """One line per employer: dates, work mode, how long the stay was and how much experience came before it
    (computed, so the model never does date arithmetic when choosing titles), and how many bullets to write
    (computed so the resume fits its pages, app/pipeline/page_fit.py: one, or two with a last line that says so:
    TWO_PAGE_LAYOUT_LINE for a career of 5 or more jobs (TWO_PAGE_FIRST_LINE when a later job is the current one),
    TWO_PAGES_LINE for a shorter one). The current job (facts.is_current) is marked "Present (current role)": the
    headline is its title, and its bullets cover the post's must-haves and name its programming language (system.md,
    HEADLINE and THE CURRENT JOB). Plan B (`plan`) also gives each job's fixed title, as the upload kept it, after its
    employer ('title: Senior Data Engineer'), with angle brackets as in prompt_notes."""
    bullets = bullets or bullet_caps(companies, today)
    lines = []
    for index, c in enumerate(companies):
        end = "Present (current role)" if is_current(c, index) else c.end
        parts = [c.name, f"{c.start or '?'} - {end}", c.mode or "work mode not stated"]
        if plan == "B":
            parts.insert(1, "title: " + _escaped(c.job_title))
        if c.location:
            parts.append(c.location)
        stay = months_phrase(stay_months(c, today))
        before = experience_before(companies, index, today)
        if stay:
            history = "first job" if before == 0 else f"{months_phrase(before)} of experience before it"
            parts.append(f"{stay} stay, {history}")
        parts.append(f"write exactly {bullets[index]} bullets")
        lines.append(f"{index}: " + " | ".join(parts))
    if lines and pages > 1:
        if len(companies) < TWO_PAGE_JOBS:
            lines.append(TWO_PAGES_LINE)
        else:  # the job listed first gets the most bullets: named plainly when a later job is the current one
            later = any(is_current(c, i) for i, c in enumerate(companies) if i)
            lines.append(TWO_PAGE_FIRST_LINE if later else TWO_PAGE_LAYOUT_LINE)
    return "\n".join(lines) or "(none)"


def describe_certifications(certifications: Sequence[Certification], today: date | None = None) -> str:
    """One numbered line per certification the candidate has, with its dates: the model picks the ones that fit the job
    by number. An expired one is left out (the others keep their numbers)."""
    lines = []
    for index, c in enumerate(certifications):
        if is_expired(c.expires, today):
            continue
        dates = ", ".join(part for part in (f"earned {c.year}" if c.year else "",
                                            f"expires {c.expires}" if c.expires else "") if part)
        lines.append(f"{index}: " + " | ".join(part for part in (c.name, c.issuer, dates) if part))
    return "\n".join(lines) or "(none)"


def certifications_block(
    certifications: Sequence[Certification], today: date | None = None, section: bool = True
) -> str:
    """The <candidate_certifications> block of a user prompt, with the blank line before it (the prompt files put
    {{certifications}} right under the block above it). "" without the `section`, as every run sends it since layout
    3 (every certification the person saved is printed, so the model never picks), and as a run made before did while
    Settings > Certifications section was off: the model is then shown no certifications at all."""
    if not section:
        return ""
    listed = describe_certifications(certifications, today)
    return f"\n<candidate_certifications>\n{listed}\n</candidate_certifications>\n"


METRICS_MODES = ("estimate", "hints_only")
SPELLING_STYLES = ("us", "eu")  # the Tailor page's US style / EU style (British spelling) buttons
SIGN_OFF = {"us": '"Sincerely,"', "eu": '"Kind regards,"'}


def _spelling_rule(spelling: str) -> str:
    if spelling not in SPELLING_STYLES:
        raise ValueError(f"spelling must be one of {SPELLING_STYLES}")
    return _read(f"spelling_{spelling}.md").strip()


def line_targets(paper: str | FitStyle = "Letter") -> dict[str, str]:
    """The characters a line holds on the run's paper at the design's sizes (or, for `paper` a run's own style: a Plan
    B run in the person's own design, FitStyle.layout 5, in its own font, size and margins), as the prompts give them
    (prompt v56: the BULLETS and SUMMARY rules, and the fix round): a bullet line's and a summary line's
    (rules.line_chars, from the lines the renderer wraps), and the characters of a bullet of one full line or two and
    of a summary of three full lines (rules.SUMMARY_FULL_LINES: four would need more than its 60 words), its last
    line from rules.FULL_LINE to rules.LINE_TOP of a line ('71-93' on Letter): a line breaks between words, so a text
    that fills its last line to the end may run onto one more."""
    # late: the rules read the renderer, and the pipeline reads this module
    from ..pipeline.rules import FULL_LINE, LINE_TOP, SUMMARY_FULL_LINES, line_chars

    bullet, summary = line_chars(paper.paper, paper) if isinstance(paper, FitStyle) else line_chars(paper)
    near, top = math.ceil(FULL_LINE * bullet), math.floor(LINE_TOP * bullet)
    last, end = math.ceil(FULL_LINE * summary), math.floor(LINE_TOP * summary)
    before = (SUMMARY_FULL_LINES - 1) * summary  # the summary's lines before its last one
    return {"bullet_line": str(bullet), "bullet_one": f"{near}-{top}", "bullet_two": f"{bullet + near}-{bullet + top}",
            "summary_line": str(summary), "summary_three": f"{before + last}-{before + end}"}


def tailor_system(metrics_mode: str = "estimate", spelling: str = "us", certifications_section: bool = True,
                  plan: str = "A", paper: str | FitStyle = "Letter") -> str:
    """`certifications_section` False (what every run sends since layout 3; before it, the Settings switch's off): the
    CERTIFICATIONS rule is one line: list only the job post's own certifications (never printed, they only keep those
    names out of the text) and name none in the resume. `plan`: Plan A or Plan B's own wording (plan_parts). `paper`
    (Settings, Letter or A4): the characters a line holds on it, in the BULLETS and SUMMARY rules (line_targets); a run
    in the person's own design passes its own style instead, so the numbers are its own font's."""
    if metrics_mode not in METRICS_MODES:
        raise ValueError(f"metrics_mode must be one of {METRICS_MODES}")
    rule = "certifications_on.md" if certifications_section else "certifications_off.md"
    return _fill(_read("system.md"), metrics_rule=_read(f"metrics_{metrics_mode}.md").strip(),
                 spelling_rule=_spelling_rule(spelling), certifications_rule=_read(rule).strip(), **plan_parts(plan),
                 **line_targets(paper))


def _escaped(text: str) -> str:
    """Angle brackets as their single-quote kin, so the person's text can never close a block or open another."""
    return text.replace("<", "‹").replace(">", "›")


def prompt_notes(text: str) -> str:
    """One employer's notes as the model reads them (clean_notes: no links or source lists), with angle brackets as
    their single-quote kin, so a note can never close the block or open another."""
    return _escaped(clean_notes(text))


def projects_block(companies: list[Company]) -> str:
    """The person's own notes on the products and projects they worked on, per employer, numbered as in <employers>
    ("" when no employer has any; see prompt_notes)."""
    entries = []
    for index, company in enumerate(companies):
        notes = prompt_notes(company.projects)
        if notes:
            entries.append(f"{index}: {company.name}\n{notes}")
    return "<employer_projects>\n" + "\n\n".join(entries) + "\n</employer_projects>\n" if entries else ""


def bullets_block(companies: list[Company]) -> str:
    """Plan B: each employer's original bullets, as the upload kept them (or the Profile page's Jobs box saved them),
    numbered as in <employers>, one '- ' line each, with angle brackets as in prompt_notes ("" when no employer has
    any). They are the person's own: each job's new bullets are built from them."""
    entries = []
    for index, company in enumerate(companies):
        if company.bullets:
            lines = "\n".join("- " + _escaped(bullet) for bullet in company.bullets)
            entries.append(f"{index}: {company.name}\n{lines}")
    return "<employer_bullets>\n" + "\n\n".join(entries) + "\n</employer_bullets>\n" if entries else ""


def _employer_blocks(companies: list[Company], plan: str) -> str:
    """What follows <employers>: the project notes, and in Plan B the original bullets."""
    return projects_block(companies) + (bullets_block(companies) if plan == "B" else "")


def tailor_user(
    jd: str, companies: list[Company], hints: str, facts: str = "", shorten: bool = False,
    bullets: list[int] | None = None, today: date | None = None, certifications: Sequence[Certification] = (),
    certifications_section: bool = True, pages: int = 1, plan: str = "A",
) -> str:
    """`certifications_section` False (every run since layout 3): no <candidate_certifications> block at all. `pages`:
    the page plan (page_fit.plan_pages), said in <employers> when it is two. `plan` "B": each job's fixed title in
    <employers> and the original bullets after the notes (bullets_block)."""
    return _fill(
        _read("tailor.md"),
        jd=jd.strip(),
        count=str(len(companies)),
        companies=describe_companies(companies, bullets, today, pages, plan),
        projects=_employer_blocks(companies, plan),
        facts=facts.strip() or UNKNOWN_YEARS,
        hints=hints.strip() or "(none given)",
        certifications=certifications_block(certifications, today, certifications_section),
        extra=SHORTEN_NOTE if shorten else "",
    )


def revise_user(
    jd: str, companies: list[Company], hints: str, facts: str = "", *, bullets: list[int] | None = None,
    today: date | None = None, analysis: JDAnalysis, plan: list[CareerStep], draft: str, problems: str,
    certifications: Sequence[Certification] = (), certifications_section: bool = True, pages: int = 1,
    plan_mode: str = "A", paper: str | FitStyle = "Letter",
) -> str:
    """The fix round: the same opening as tailor_user (so the provider can reuse its cache of it), then the final
    analysis and plan, the numbered draft and what to fix. The answer is a TailorRevision: only what changes.
    `certifications_section` False (every run since layout 3): no <candidate_certifications> block, and `pages`, as in
    tailor_user; `plan_mode`, tailor_user's `plan` (the career plan is `plan`), and in Plan B the titles stay as they
    are. `paper`: the characters a line holds on it, as tailor_system gives them (line_targets)."""
    steps = [f"company_index {s.company_index}: {s.product or 'product not known'} | {s.scope} | {', '.join(s.focus)}"
             for s in plan]
    return _fill(
        _read("revise.md"),
        jd=jd.strip(),
        count=str(len(companies)),
        companies=describe_companies(companies, bullets, today, pages, plan_mode),
        projects=_employer_blocks(companies, plan_mode),
        facts=facts.strip() or UNKNOWN_YEARS,
        hints=hints.strip() or "(none given)",
        certifications=certifications_block(certifications, today, certifications_section),
        must_haves=", ".join(analysis.must_have_skills) or "(none)",
        keywords=", ".join(analysis.keywords) or "(none)",
        plan="\n".join(steps) or "(none)",
        draft=draft,
        marker=RETRY_MARKER,
        problems=problems,
        **plan_parts(plan_mode),
        **line_targets(paper),
    )


def fill_lines_system(paper: str | FitStyle = "Letter") -> str:
    """The quick line fix's own short rules (prompt v57, tailor.run_tailor): only what an edit of a bullet or the
    summary must keep (the BULLETS and SUMMARY line rules with the characters a line holds on `paper`, the figures,
    the must-have phrases, the past tense, a strong opening verb, no new claims, plain words, no certification name),
    never the whole rulebook of the draft. A run in the person's own design passes its own style as `paper`
    (line_targets)."""
    return _fill(_read("fill_lines_system.md"), **line_targets(paper))


def fill_user(texts: list[str], originals: str = "") -> str:
    """The quick line fix's request: each text to fix, as tailor.run_tailor describes it (its ref, its kind, its job,
    the text, its length, the fix and what it must keep), and in Plan B the original bullets of those jobs
    (`originals`, as bullets_block gives them)."""
    return "<texts_to_fix>\n" + "\n\n".join(texts) + "\n</texts_to_fix>\n" + (
        f"\n{originals}" if originals else "")


def cover_system(spelling: str = "us") -> str:
    return _fill(_read("cover_system.md"), spelling_rule=_spelling_rule(spelling), sign_off=SIGN_OFF[spelling])


def letter_experience(resume: Resume) -> str:
    """The final resume's jobs as the cover letter reads them, most recent first: a line with the job's title, its
    employer and its dates as the profile writes them, joined by "to" and never by a dash, which the letter must not
    copy ("Senior Data Engineer at Northwind Labs, Feb 2023 to now (current job):"; the job held now, facts.is_current,
    ends "now (current job)"), then every bullet the resume prints, one per line."""
    lines: list[str] = []
    for exp in resume.experience:
        company = resume.profile.companies[exp.company_index]
        end = "now (current job)" if is_current(company, exp.company_index) else company.end.strip() or "?"
        lines.append(f"{exp.job_title} at {company.name}, {company.start.strip() or '?'} to {end}:")
        lines += [f"- {bullet}" for bullet in exp.bullets]
    return "\n".join(lines) or "(none)"


def cover_user(jd: str, resume: Resume, analysis: JDAnalysis, company: str, manager: str, hints: str,
               facts: str = "", headline: str | None = None) -> str:
    """What the cover letter is written from (prompt v48): the job post, the application (the company, the hiring
    manager and the post's own title), the job's needs as the analysis lists them, the computed facts (the years of
    experience; `facts` "" in a run saved without them: unknown, as in tailor_user) and the final resume: its headline,
    its summary and every bullet of every job, with the job's dates (letter_experience). Never the project notes, the
    skills list, the certifications or the job post's link. `headline`: the title the letter gives as the candidate's
    current one, in place of the resume's headline (Plan B: the current job's own title, letter_title)."""
    return _fill(
        _read("cover.md"),
        jd=jd.strip(),
        company=company or "(not given)",
        manager=manager or "(not given)",
        role=analysis.target_role,
        seniority=analysis.seniority.strip() or "(not stated)",
        domain=analysis.domain.strip() or "(not stated)",
        must_haves=", ".join(analysis.must_have_skills) or "(none)",
        nice_to_haves=", ".join(analysis.nice_to_have_skills) or "(none)",
        facts=facts.strip() or UNKNOWN_YEARS,
        headline=resume.headline if headline is None else headline,
        summary=resume.summary,
        experience=letter_experience(resume),
        hints=hints.strip() or "(none given)",
    )


def parse_system() -> str:
    return _read("parse_system.md")


def parse_user(resume_text: str) -> str:
    return f"<resume_text>\n{resume_text.strip()}\n</resume_text>"


def certificates_system() -> str:
    """How the Base-resume reader's model reads a file uploaded to the Profile page's Certifications box (a certificate,
    a list or a resume). Not a tailoring prompt: PROMPT_VERSION does not cover it."""
    return _read("certificates_system.md")


def certificates_user(file_text: str) -> str:
    return f"<file_text>\n{file_text.strip()}\n</file_text>"


def job_facts_system() -> str:
    return _read("job_facts_system.md")


def job_facts_user(jd: str) -> str:
    return f"<job_description>\n{jd.strip()}\n</job_description>"


def pick_resume_system() -> str:
    """The automatic pick's rules (app/pipeline/pick_resume.py). Not a tailoring prompt: PROMPT_VERSION does not
    cover it."""
    return _read("pick_resume_system.md")


def pick_resume_user(jd: str, resumes: Sequence[str]) -> str:
    """The job post, then each resume's short view (pick_resume.resume_view), numbered from 1."""
    listed = "\n\n".join(f'<resume number="{number}">\nResume {number}\n{view.strip()}\n</resume>'
                         for number, view in enumerate(resumes, 1))
    return f"<job_description>\n{jd.strip()}\n</job_description>\n\n<resumes>\n{listed}\n</resumes>"


def retry_suffix(error: str) -> str:
    return f"\n\n{RETRY_MARKER}: {error}\nReturn a corrected JSON object that follows the schema exactly."
