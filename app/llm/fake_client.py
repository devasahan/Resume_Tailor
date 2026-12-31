"""Offline demo provider. No network, no key, no cost.

It builds generic but structurally valid output from the job description so the whole app (compare mode, review,
fit-to-one-page, export, history) can be tried before any API key exists. Its text is template-based and is NOT a
measure of what real models write. Its bullets name only tools that each job could have used during its dates, open
with a strong verb, in the past tense at every job, the current one too (v46), as the prompt asks, and in a new run
(v56) each one and the summary end near the end of their line, one full line or two (filled: a few plain words before
the full stop about when the change came or how long it held, never who it served or where, or an optional phrase left
out, in Plan B never one of the person's own words, measured as the app measures them); a run made before (the
context's prompt_version) keeps its 15-22 words. Its
headline is followed by 4 short areas (v52: the post's top terms its bullets show, one to an area and never a
programming language, then the post's industry when it names one of INDUSTRIES, which its analysis gives as the post's
domain, v54). Its analysis lists the skills the post asks for only as a plus
("Preferred: C#, MongoDB") as nice-to-haves (v54), and when the person's own titles, bullets, notes or hints are
there to read, it leaves out of the resume each one they never name, as a careful model does (the Tailor page's Check
before you send box lists them). Its summary is 3
sentences of 45-60 words in at most 4 lines (v52), in the past tense with no pronouns: the title, the years and the
post's first two terms with that industry; the post's must-haves as hands-on work in the current job's lead result, with
the figure its bullet gives; then an older job's lead result with its reach (for one job, its second bullet) and the
post's other terms as a short list. Its skills are 3 rows that each fill one line (v43): the posting's terms first, then
related tools from a small fixed map (RELATED), short names only, the first row "Languages" for work built in code (v44:
the post's languages and SQL, then their frameworks from another small map, FRAMEWORKS). As the prompt asks (v39), its
titles climb into the posting's field and stay in it (v50: Junior Platform Engineer, Platform Engineer, AI Platform
Engineer, AI Platform Engineer II, Senior AI Platform Engineer), its headline and its summary's first words are the most
recent title, and the current job names the post's most wanted programming language (Python for AI work when the post
names none). Its common title takes the usual noun of the posting's field (v40: "AI Engineer" for a "Senior AI
Developer" post, whose titles then climb to "Senior AI Engineer"), while the analysis keeps the posting's own title for
the cover letter and History. Its middle jobs fit their work and each older title is one of its time (v42): a senior AI
post's five jobs read Junior Data Scientist, Data Scientist, AI Engineer, AI Engineer II, Senior AI Engineer (v50), and
a job that ended before 2023 is a "Machine Learning Engineer", not an "AI Engineer", unless its notes name that title.
Plan B (the Tailor page's switch, `plan` in the context) keeps each job's title as the profile holds it and builds
each job's bullets from its own original bullets (plan_b_bullets): the most recent job's say each project with the
post's terms, jobs 2-3 work one of the post's terms into the project's own words, and older jobs keep their bullets as
written; in estimate mode, as in Plan A, the most recent job (the one held now, else the first) has 2 or 3 bullets with
figures and every other job 1, its first (v55: a project that gives a figure of the person's own leads its job and is
kept when the job has room for fewer, and an older job's first bullet without one is written as it is, with its size
and its result after it); its headline is the post's role at its level, which the summary opens with, followed by the
years in the post's area when the person's own titles show it started later in the career and they meet the years the
post asks for (area_years, v52).
Its cover letter has the shape the letter prompt asks for (v48): 4 paragraphs of 280-360 words in plain, confident
sentences: why the person fits the role, the post's next needs one by one (each named as the post names it, then the
resume's own result for it), two first steps on the work the post describes ("I will ..."), and a short close.
Its automatic pick (schema "resume_pick", the Tailor page's "Automatic" choice) is a word match: the resume that shares
the most words with the post (resume_pick).

Styles:  concise | detailed (too many long bullets, includes one invented number so the check can flag it)
         flaky (returns invalid JSON until the retry feedback appears in the prompt)

A fix request (schema "tailor_revision") is answered like a real model should: only the parts of the draft that
differ from what this model would write itself, so a corrupted draft gets exactly its repairs back.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from functools import lru_cache
from typing import NamedTuple

from ..parsing.heuristic import parse_resume_text
from ..parsing.job_post import read_company, read_job_facts
from ..pipeline import languages, tense
from ..pipeline.facts import (
    experience_months,
    is_current,
    is_expired,
    since_years,
    years_phrase,
    years_since,
)
from ..pipeline.notes import clean_notes
from ..pipeline.validate import (
    FULL_LINES,
    dated_title,
    has_figure,
    made_since,
    same_certification,
    usual_title,
)
from ..prompts import RETRY_MARKER
from ..schemas import Company, CoverLetter, JDAnalysis, SkillGroup
from .base import LLMClient, LLMResult, Usage
from .registry import ModelSpec

VOCAB = [
    "Python", "Java", "JavaScript", "TypeScript", "SQL", "NoSQL", "AWS", "Azure", "GCP", "Docker",
    "Kubernetes", "Terraform", "React", "React Native", "Node.js", "Spark", "Airflow", "Kafka", "Snowflake", "dbt",
    "Tableau", "Power BI", "Excel", "Git", "CI/CD", "REST APIs", "GraphQL", "Linux", "Agile", "Scrum",
    "Jira", "Salesforce", "SAP", "Figma", "Machine Learning", "Data Modeling", "ETL",
    "Stakeholder Management", "Project Management", "Budgeting", "Forecasting", "Compliance",
    "Customer Success", "Product Roadmap", "A/B Testing", "Analytics", "Communication", "Leadership",
    "Mentoring", "Testing", "Automation", "Security", "Cloud", "DevOps", "API Design", "Microservices",
    "Go", "C#", "C++", "Ruby", "PHP", "Swift", "Kotlin", "PostgreSQL", "MySQL", "MongoDB", "Redis",
    "Pandas", "TensorFlow", "PyTorch", "Hadoop", "Looker", "HubSpot", "Zendesk", "QuickBooks", "GAAP",
    "SEO", "Copywriting",
]
_VOCAB_SET = frozenset(VOCAB)  # keywords the demo never takes for a company name
GENERIC = ["Communication", "Problem Solving", "Collaboration", "Documentation", "Process Improvement",
           "Stakeholder Management", "Planning", "Reporting"]
# The related tools, platforms and methods the demo lists after the posting's terms (prompt v43): what the work around
# a term usually needs, a small fixed map (a real model knows far more). An item it adds brings its own too (Python
# brings FastAPI, which brings SQLAlchemy).
RELATED = {
    "Python": ("FastAPI", "Pydantic", "pytest"),
    "FastAPI": ("Pydantic", "SQLAlchemy"),
    "SQL": ("PostgreSQL",),
    "PostgreSQL": ("SQL",),
    "MySQL": ("SQL",),
    "Docker": ("Docker Compose",),
    "Kubernetes": ("Helm",),
    "AWS": ("Amazon S3", "AWS Lambda"),
    "Git": ("GitHub Actions",),
    "CI/CD": ("GitHub Actions",),
    "REST APIs": ("OpenAPI",),
    "Kafka": ("Kafka Connect",),
    "Machine Learning": ("scikit-learn", "MLflow"),
    "PyTorch": ("NumPy",),
    "Pandas": ("NumPy",),
    "Spark": ("PySpark",),
    "Airflow": ("dbt",),
    "Snowflake": ("dbt",),
    "Linux": ("Bash",),
    "Java": ("Spring Boot",),
    "Go": ("gRPC",),
    "JavaScript": ("TypeScript",),
    "React": ("TypeScript", "Jest"),
    "Agile": ("Scrum", "Jira"),
}
# Each language's main frameworks and libraries, after the languages in the demo's Languages row (prompt v44: "Python,
# SQL, FastAPI, Pydantic, ..."): a small fixed map too
FRAMEWORKS = {
    "Python": ("FastAPI", "Pydantic", "pytest", "SQLAlchemy", "pandas", "NumPy"),
    "Java": ("Spring Boot", "JUnit", "Hibernate"),
    "Kotlin": ("Spring Boot", "JUnit"),
    "Go": ("gRPC", "Gin"),
    "JavaScript": ("Node.js", "React", "Jest"),
    "TypeScript": ("Node.js", "React", "Jest"),
    "C#": (".NET", "ASP.NET Core"),
    "Ruby": ("Ruby on Rails", "RSpec"),
    "PHP": ("Laravel", "PHPUnit"),
    "Swift": ("SwiftUI", "XCTest"),
}
SKILL_ROWS = ("Core Skills", "Tools and Platforms", "Practices")  # with a Languages row first, its last two
LANGUAGES_ROW = "Languages"
MOST_IN_A_ROW = 9  # 27 in all, the most the prompt asks for
DRAFT_KEYWORDS = 12  # the post's keywords a first draft lists in its skills (the rewrite pass lists them all)


def with_related(listed: list[str]) -> list[str]:
    """The listed items, then the related ones RELATED gives for each of them and for each one it adds, once each:
    ['Python', 'Docker'] -> Python, Docker, FastAPI, Pydantic, pytest, Docker Compose, SQLAlchemy."""
    items = list(dict.fromkeys(listed))
    seen = {item.lower() for item in items}
    for item in items:  # grows while it is read: an added item's own related items come after
        for extra in RELATED.get(item, ()):
            if extra.lower() not in seen:
                seen.add(extra.lower())
                items.append(extra)
    return items


def languages_row(items: list[str], language: str | None) -> list[str]:
    """The demo's Languages row (prompt v44): the post's languages (`language`, the one it wants most, first; then the
    items that are only a language name, the posting's terms before their related tools) and SQL when the work uses
    a language, then their main frameworks (FRAMEWORKS), written as `items` write them ('Pandas'), once each:
    'Python' -> Python, SQL, FastAPI, Pydantic, pytest, SQLAlchemy, pandas, NumPy. [] when there is no language (work
    not built in code: a marketing analyst's 'SQL' stays with its tools)."""
    if not language:
        return []
    names = [language, *[item for item in items if languages.only_language(item)], "SQL"]
    spelled = {item.lower(): item for item in items}
    frameworks = [spelled.get(name.lower(), name) for lang in names for name in FRAMEWORKS.get(lang, ())]
    row: list[str] = []
    seen: set[str] = set()
    for name in names + frameworks:
        if name.lower() not in seen:
            seen.add(name.lower())
            row.append(name)
    return row


def skill_rows(items: list[str], paper: str = "Letter", first: list[str] | None = None) -> list[dict]:
    """The demo's skills rows, each filled while its items fit on one line as the app prints them at the design's
    sizes on the run's paper, at most MOST_IN_A_ROW: as full as the prompt asks (v43). With `first` (languages_row),
    the first row is 'Languages' and holds only those (v44), and SKILL_ROWS' last two take the next items of `items`;
    without, the three SKILL_ROWS do."""
    from ..pipeline.rules import measure_style  # late, as in fits_era
    from ..render.pdf import items_on_one_line

    style = measure_style(paper)  # the paper's design sizes, or a run's own design (`paper` its measure)
    names = (LANGUAGES_ROW, *SKILL_ROWS[1:]) if first else SKILL_ROWS
    groups = [SkillGroup(category=name, skills=[]) for name in names]  # every label sets the values' column
    start = 0
    for index, group in enumerate(groups):
        own = index == 0 and bool(first)  # the Languages row: its own items only
        group.skills = (first if own else items[start:])[:MOST_IN_A_ROW]
        group.skills = group.skills[:items_on_one_line(groups, style)[index]]
        start += 0 if own else len(group.skills)
    return [{"category": group.category, "skills": group.skills} for group in groups if group.skills]
STOP = {"The", "And", "With", "You", "Our", "We", "This", "That", "Will", "Have", "For", "Are", "Your",
        "From", "About", "Join", "Experience", "Requirements", "Responsibilities", "Role", "Team",
        "Company", "Job", "Work", "Years", "Strong", "Ability", "Must", "Preferred", "Required"}
ROLE_RE = re.compile(
    r"\b((?:Senior|Sr\.?|Lead|Principal|Staff|Junior|Jr\.?)\s+)?"
    r"([A-Z][A-Za-z/&+ -]{1,30}?(?:Engineer|Developer|Analyst|Manager|Designer|Scientist|Architect|"
    r"Consultant|Specialist|Administrator|Coordinator|Director|Accountant|Recruiter|Marketer))\b"
)
# The industries the demo names when a post does (prompt v45: the summary and the specialties name the post's industry
# the candidate worked in): a small fixed list, the first a post names (a real model reads any post)
INDUSTRIES = (
    ("Healthcare", r"health ?care|clinical|patients?"),
    ("Fintech", r"fintech|payments|banking"),
    ("E-commerce", r"e-?commerce|retail"),
    ("Logistics", r"logistics|supply chain"),
    ("Insurance", r"insurance"),
    ("Sports", r"sports?"),
)


def post_industry(jd: str) -> str:
    """The first of INDUSTRIES the post names ('Healthcare' for '... for our healthcare products'), else ''."""
    return next((name for name, words in INDUSTRIES if re.search(rf"\b(?:{words})\b", jd, re.IGNORECASE)), "")


# What a post asks for only as a plus: a part of a sentence or a line with one of these ('Preferred: C#, MongoDB',
# 'Nice to have: Kafka', 'Python is a plus'), and the same as a heading, whose terms follow it ('nice to have: MongoDB')
_PREFERRED = re.compile(r"\b(?:preferred|nice[ -]to[ -]have|bonus|a plus|pluses)\b", re.IGNORECASE)
_PREFERRED_HEAD = re.compile(r"\b(?:preferred|nice[ -]to[ -]have|bonus(?:es)?|pluses)\b[^:;.]{0,30}:", re.IGNORECASE)
# What a post asks for outright ('required', 'must', 'Requirements:', 'the requirements are', 'requirements include',
# 'the main requirement is', 'is a requirement'; never the work's own requirements: 'requirements gathering', 'business
# requirements into ...', 'writing requirements is a plus'; never one the post negates, _NOT_REQUIRED: 'not', 'never',
# 'no' or "n't" with a straight or a curly apostrophe (a post pasted from a career site has the curly one) right before
# it, a word before it or 'at all' before it, as in 'preferred but not required', 'a plus, though not strictly
# required', '(not required)', 'not a must', 'isn't required', 'No degree required', 'not at all required'; but 'not
# only required' (or 'just', 'merely', 'simply') and 'no doubt a must' still ask for it), and where a sentence that
# also takes something as a plus turns to its next part ('Kubernetes is required, and MongoDB is a plus'), never inside
# brackets ('AWS (Kubernetes, Helm, and Docker preferred)')
_REQUIRED = re.compile(r"\b(?:required|must)\b|\brequirements?\s*:|\brequirements\s+(?:are|include)\b"
                       r"|\brequirement\s+is\b|\b(?:is|are)\s+(?:a\s+)?requirements?\b", re.IGNORECASE)
_NOT_REQUIRED = re.compile(r"(?:\bnot|\bnever|\bno|n['\u2019]t)\s+"
                           r"(?:at\s+all\s+|(?!(?:only|just|merely|simply|doubt)\b)\w+\s+)?(?:required|a\s+must)\b",
                           re.IGNORECASE)
_CLAUSE = re.compile(r",\s+(?=(?:and|but|while|with)\s)(?![^()]*\))", re.IGNORECASE)


def preferred_only(jd: str, keywords: list[str]) -> list[str]:
    """The post's keywords it names only where it asks for them as a plus, in its order: the demo's nice-to-have skills
    (prompt v54: the Check before you send list shows the ones the resume leaves out). A sentence, a line or a part of
    one after a semicolon asks for its terms as a plus when it holds one of _PREFERRED ('MongoDB is a plus', 'Python
    (preferred)'); after such a heading only the terms that follow it do ('Must have: TypeScript, CI/CD, nice to have:
    MongoDB'), and inside brackets only the bracket's own ('AWS (Kubernetes preferred)'). A sentence that holds both
    one of _REQUIRED and one of _PREFERRED, and no such heading, is read in parts, split before ', and', ', but',
    ', while' or ', with' outside brackets (_CLAUSE): 'Kubernetes and Terraform are required, and MongoDB is a plus'
    takes only MongoDB as a plus. A 'required' or 'a must' right after 'not', 'never', 'no' or n't (with a straight
    or a curly apostrophe), a word after one or 'at all' after one never counts (_NOT_REQUIRED: 'preferred but not
    required', '(not required)', 'isn't required', 'No degree required'), but one after 'not only' still does. Any
    other sentence, a heading's list and a bracket are read whole, so a list's last ', and' stays in its part
    ('Experience with AWS, GCP, and Azure is a plus', 'Experience with AWS, GCP, and Azure is a plus, but not
    required', 'Must have: TypeScript, nice to have: MongoDB, Redis, and Kafka', 'Requirements: AWS (Kubernetes, Helm,
    and Docker preferred)', 'Experience with requirements gathering, Jira, and Confluence is a plus'). In a sentence
    read in parts it starts one: 'Python is required, and experience with AWS, GCP, and Azure is a plus' takes only
    Azure (the demo's limit)."""
    plus: list[str] = []
    other: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+|;", jd):
        both = (_REQUIRED.search(_NOT_REQUIRED.sub(" ", sentence))  # never 'preferred but not required'
                and _PREFERRED.search(sentence)  # 'X is required, and Y is a plus'
                and not _PREFERRED_HEAD.search(sentence))  # a plus heading's list is all its own
        for part in (_CLAUSE.split(sentence) if both else [sentence]):
            for inside in re.findall(r"\(([^()]*)\)", part):
                if _PREFERRED.search(inside) and _PREFERRED.sub("", inside).strip(" ,."):  # terms with their cue
                    plus.append(inside)
                    part = part.replace(f"({inside})", " ")
            head = _PREFERRED_HEAD.search(part)
            if head:
                other.append(part[:head.start()])
                plus.append(part[head.end():])
            else:
                (plus if _PREFERRED.search(part) else other).append(part)
    return [term for term in keywords
            if any(count(part, term) for part in plus) and not any(count(part, term) for part in other)]


def job_facts(jd: str) -> dict:
    """{company, work_mode, work_mode_detail, salary}: the site's own rules (app/parsing/job_post.py), as a real model
    would answer them for a plain post."""
    return read_job_facts(jd, skip=_VOCAB_SET).model_dump()


def resume_pick(jd: str, resumes: list[str]) -> dict:
    """{choice, reason, scores}: the automatic pick (app/pipeline/pick_resume.py) as a plain word match, so the demo
    and the tests need no key. Each resume scores its share of the post's words (0-100); the best one is chosen (the
    first, the newest, on a tie), and the reason names the first two of the post's tools it shows."""
    post = {word for word in re.findall(r"[a-z0-9+#]+", jd.lower()) if len(word) > 2}
    shared = [len(post & set(re.findall(r"[a-z0-9+#]+", view.lower()))) for view in resumes]
    best = max(range(len(resumes)), key=lambda i: (shared[i], -i)) if resumes else 0
    shown = [term for term in VOCAB if count(jd, term) and resumes and count(resumes[best], term)]
    tools = sorted(shown, key=lambda term: jd.lower().find(term.lower()))[:2]  # in the post's order
    reason = (f"It shows the {' and '.join(tools)} work the job post asks for." if tools
              else "It shares the most words with the job post.")
    return {"choice": best + 1, "reason": reason,
            "scores": [{"index": i + 1, "score": round(100 * n / len(post)) if post else 0}
                       for i, n in enumerate(shared)]}


# Each job's first bullet with estimated figures: the job's biggest win, with its size and its result. The result is
# written in a different shape each time, as the prompt asks: its base in brackets (once), its base in words, or the
# real numbers alone.
LEADS = [  # the same at every job, in the past tense, the current one too (prompt v46)
    "Rebuilt the {k1} pipeline for {size}, cutting failed nightly runs by {result} (from {was} to {now} a month).",
    "Launched {k1} self-service reporting for {size}, and answer times dropped by {result}, from {was} to {now} hours.",
    ("Moved {k1} order processing for {size} to a tested setup, cutting missing-order tickets from {was} to {now} a "
     "week."),
]
LEAD_SIZES = ["38 internal teams", "12.4K active users", "613 stores", "47 partner companies", "83K customers",
              "23 regional offices", "4.6K merchants", "2.3K clinics", "36 product teams"]
LEAD_RESULTS = ["17.8%", "21%", "12.6%", "8.3%", "19%", "26.1%", "14%", "31.7%", "9.4%"]
# Each result's base, before and after: it agrees with the percentage (101 to 83 is 17.8%), as the prompt asks; a
# result written as the real numbers alone uses only these
LEAD_BASES = [(101, 83), (62, 49), (87, 76), (96, 88), (63, 51), (46, 34), (43, 37), (41, 28), (64, 58)]
# Each lead's result as the summary says it (prompt v52: what was built and what changed, in the past tense, with the
# figure its bullet gives), the real numbers alone, so the resume keeps its one base in brackets: the second sentence
# names the post's must-haves in it as hands-on work ({tools}: ' in Python with SQL and Airflow'), the third gives its
# reach ({size}: ' for 12.4K active users'); each goes, in turn, while the summary takes more than 4 lines or 60 words
SUMMARY_RESULTS = [
    "Rebuilt the {k1} pipeline{tools}{size}, cutting failed nightly runs from {was} to {now} a month",
    "Launched {k1} self-service reporting{tools}{size}, cutting answer times from {was} to {now} hours",
    ("Moved {k1} order processing{tools}{size} to a tested setup, cutting missing-order tickets from {was} to {now} a "
     "week"),
]
# How the third sentence ends: the post's other terms the bullets show, as a short list (prompt v52: 2-4 of them),
# saying only that the work used them, as the bullets do
SUMMARY_AREAS = ", and worked across {areas} systems"
SUMMARY_LINES = 4  # the most the prompt asks for (v45)
SUMMARY_MOST_WORDS = 60  # ... and its words (45-60)
# the most recent job's scale and results beyond its first bullet (estimate mode; the job held now, else the first):
# one figure each in two more bullets
CURRENT_COUNTS = ("23", "17")
# The current job names the post's language where the work used it: in its second bullet (its first is its biggest
# win), and the concise demo in its third too, so a test that swaps one bullet keeps it. Each shows the keyword and the
# figure of the bullet it stands in for (CONCISE[1] and DETAILED[1]: k3, count1; CONCISE[2]: k1, count2).
LANGUAGE_BULLETS = [  # (an older job's form, as the summary quotes it; the current job's, with its figure)
    ("Wrote the {k3} services in {lang} with tests on every change, letting the team ship weekly without rollbacks.",
     ("Wrote the {k3} services in {lang} with tests on every change, letting {count1} teams ship weekly without "
      "rollbacks.")),
    (("Designed {k1} components in {lang} for the core customer workflow with simple, testable interfaces, cutting "
      "regressions in each release."),
     ("Designed {k1} components in {lang} for the core customer workflow with simple, testable interfaces, catching "
      "{count2} regressions a quarter before release.")),
]
ABOVE_SENIOR = ("Principal", "Lead", "Staff")  # levels the demo steps down from through Senior
SCOPES = ["implemented", "built", "designed", "owned", "led"]
CONCISE = [  # each with its result, in the past tense at every job (v46), filled to full lines in a new run (v56);
    # one ends with a "so ..." clause
    "Migrated legacy {k1} jobs to a versioned setup, running old and new side by side until the results matched.",
    (("Streamlined {k3} reporting with a shared, automated pipeline, letting managers see current numbers each morning "
      "instead of weekly exports."),
     ("Streamlined {k3} reporting with a shared, automated pipeline, letting {count1} managers see current numbers "
      "each morning instead of weekly exports.")),
    (("Designed {k1} components for the core customer workflow with simple, testable interfaces, cutting regressions "
      "in each release."),
     ("Designed {k1} components for the core customer workflow with simple, testable interfaces, catching {count2} "
      "regressions a quarter before release.")),
    ("Built {k2} automation for recurring operational work, replacing manual hand-offs with reliable runs the team no "
     "longer had to watch."),
    ("Turned loosely defined requests into scoped {k3} deliverables with clear acceptance criteria, cutting late "
     "changes during delivery."),
    ("Documented {k1} and {k2} conventions and coached teammates through reviews, making onboarding faster and the "
     "team's work more consistent."),
    ("Reworked {k3} processes that caused repeated rework, tracing failure points and rolling out fixes that kept "
     "issues from coming back."),
    ("Introduced {k2} monitoring and alerting for customer-facing services, catching problems before users reported "
     "them and feeding fixes into planning."),
    ("Hardened {k2} deployments with staged rollouts, health checks and quick rollbacks, letting the team release "
     "during working hours."),
    "Standardized how {k1} and {k3} work was reviewed and tested, so reviews took fewer rounds as the team grew.",
]
DETAILED = [  # deliberately long, in the past tense at every job (v46)
    ("Migrated legacy {k1} jobs to a versioned, documented setup, running both side by side until every output "
     "matched, so the cut-over caused no downtime."),
    ("Streamlined recurring {k3} reporting with a shared automated pipeline and clear ownership, so managers saw "
     "current numbers every morning instead of weekly exports."),
    ("Cut release lead time from 47 to 36 days, a 23.4% drop, by redesigning {k1} workflows across teams and "
     "documenting trade-offs for every release."),
    ("Owned the day-to-day execution of {k2} initiatives from intake to hand-off, tracking risks openly and reporting "
     "status to leadership in plain language."),
    ("Partnered with stakeholders to translate ambiguous requirements into clear {k3} deliverables, validating "
     "assumptions early, agreeing on acceptance criteria, and reducing late changes during delivery."),
    ("Mentored colleagues on {k1} and {k2} practices through reviews, pairing sessions and short written guides, "
     "raising consistency and shortening onboarding for new team members."),
    ("Improved {k3} processes by identifying recurring failure points, proposing practical fixes, and following up "
     "with owners until the changes were adopted and measured."),
    ("Monitored {k2} health with simple dashboards and alerts, triaged issues quickly, and wrote post-incident notes "
     "that fed back into the team's planning."),
    ("Hardened {k2} deployments with staged rollouts, automated health checks and one-step rollbacks agreed with "
     "operations, letting the team release during working hours without late-night follow-ups."),
    ("Standardized how {k1} and {k3} work was reviewed and tested, writing short checklists that cut back-and-forth "
     "in reviews as the team doubled."),
]


def written(template: str | tuple[str, str], current: bool) -> str:
    """A template as a job writes it, in the past tense at every job, the current one too (prompt v46): a pair holds
    an older job's text and the current job's, which gives its scale or a result as a figure (CURRENT_COUNTS); a single
    text is the same at every job."""
    if isinstance(template, str):
        return template
    return template[1] if current else template[0]


def count(text: str, term: str) -> int:
    """How often the term is in the text as a whole word (case-sensitive for short ones such as 'SQL')."""
    flags = 0 if len(term) <= 3 else re.IGNORECASE
    return len(re.findall(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9+#])", text, flags))


def extract_keywords(jd: str, limit: int = 16) -> list[str]:
    found: list[tuple[int, str]] = []
    for term in VOCAB:
        flags = 0 if len(term) <= 3 else re.IGNORECASE
        pattern = rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9+#])"
        m = re.search(pattern, jd, flags)
        if m:
            found.append((m.start(), term))
    found.sort()
    keywords = [t for _, t in found]
    if len(keywords) < 6:
        for word in re.findall(r"\b[A-Z][a-zA-Z]{3,}\b", jd):
            if word not in STOP and word not in keywords:
                keywords.append(word)
            if len(keywords) >= 8:
                break
    for item in GENERIC:
        if len(keywords) >= 6:
            break
        if item not in keywords:
            keywords.append(item)
    return keywords[:limit]


def guess_role(jd: str) -> tuple[str, str]:
    """Return (seniority prefix, base role)."""
    match = ROLE_RE.search(jd)
    if not match:
        return "", "Professional"
    prefix = (match.group(1) or "").strip().rstrip(".")
    prefix = {"Sr": "Senior", "Jr": "Junior"}.get(prefix, prefix)
    return prefix, match.group(2).strip()


def summary_lines(summary: str, paper: str = "Letter") -> int:
    """The lines the summary takes on the run's paper at the design's sizes (or in the run's own design: `paper` is
    the run's measure, rules.measure_style), as the app measures it."""
    from ..pipeline.rules import measure_style  # late, as in fits_era
    from ..render.pdf import _resume_page

    sheet = _resume_page(measure_style(paper))
    return len(sheet.wrap([sheet.text_run(summary)], sheet.width, sheet.size))


def _listed(terms: list[str]) -> str:
    """'A', 'A and B', 'A, B and C'."""
    return terms[0] if len(terms) == 1 else ", ".join(terms[:-1]) + " and " + terms[-1]


def _post_terms(k: list[str], said: str, bullets: str, most: int) -> list[str]:
    """Up to `most` of the post's own terms (`k` without the demo's GENERIC padding) that `said` does not name yet and
    the bullets show, never a soft skill or a quality (rules._no_tool): the must-haves the summary adds as hands-on
    work, or the short list of the post's other areas that ends it (prompt v52)."""
    from ..pipeline import rules  # late, as in fits_era

    found: list[str] = []
    for term in k:
        if (len(found) < most and term not in GENERIC and not rules._no_tool(term) and not count(said, term)
                and count(bullets, term)):
            found.append(term)
    return found


# Where a bullet's first clause ends: before its '-ing' clause ('..., cutting ...') or its 'so', 'and' or 'by' clause,
# never inside a list ('with simple, testable interfaces', 'a versioned, documented setup')
_NEXT_CLAUSE = re.compile(r", (?=(?:[a-z]+ing|so|and|by)\b)")


def _first_clause(text: str) -> str:
    """A bullet's first clause, without its full stop ('Migrated legacy ETL jobs to a versioned, documented setup' of
    '..., running both side by side ...'); the whole bullet when it has only one."""
    return _NEXT_CLAUSE.split(text.rstrip("."), maxsplit=1)[0]


def _first_fitting(variants: list[str], paper: str, full: bool = False, keep: str = "") -> Fill:
    """The first summary of `variants` (the richest first) that takes at most SUMMARY_LINES lines and
    SUMMARY_MOST_WORDS words on the run's paper, as the app measures it; else the last (a Fill). In a new run (`full`,
    prompt v56) the first of them that ends on a nearly full line, as it is, with a few words added or a phrase left
    out (filled: the bullets that hold that phrase leave it out too, _followed; never a phrase `keep`, the person's own
    text, holds), before one that ends short."""
    def fits(summary: str) -> bool:
        return len(summary.split()) <= SUMMARY_MOST_WORDS and summary_lines(summary, paper) <= SUMMARY_LINES

    for aim in (FULL_AIM, SUMMARY_AIM) if full else ():  # the richest that reaches the aim, then the lower one
        for summary in variants:
            if fits(summary) and (done := filled(summary, paper, bullet=False, most=SUMMARY_LINES, aim=aim,
                                                 most_words=SUMMARY_MOST_WORDS, keep=keep)):
                return done
    for summary in variants:
        if fits(summary):
            return Fill(summary)
    return Fill(variants[-1])


# A new run's bullets and summary end near the end of their line (prompt v56: one full line or two, the app's
# rules.FULL_LINE), measured as the app measures them (rules.text_ending): a text that ends short takes the change
# that costs the fewest words, a few plain words before its full stop (FULL_TAILS, never one that repeats a word of
# the text's end; for a longer gap one of WHEN_TAILS, 'and', and one of HELD_TAILS) or one or two optional phrases
# left out (FULL_DROPS), which ends it on one line sooner; a job's first two bullets leave a phrase out only when no
# tail fills them (full_bullets). The summary and the bullets it quotes leave out the same phrases (Fill, _followed).
# In Plan B a phrase the person's own text holds is never left out (`keep`): their own words and figures stay as
# written ('9 broken releases a quarter', '12.4K active users').
# A run made before (the context's prompt_version) keeps its texts as they were. Aimed above the app's 70%, so its own
# fixes after the draft (a figure's shape, the spelling) keep it full.
FULL_AIM = 0.8
FULL_TOP = 0.93  # ... and below this, where a tail can: a word more or less, after the draft, keeps it on its lines
TOP_WORDS = 2  # a tail that fills past FULL_TOP costs as much as this many words more
SUMMARY_AIM = 0.72  # the summary keeps its 60 words too: when no summary reaches FULL_AIM, one that reaches this
# A tail says when the change came or how long it held, never who it served or where ('for every team', 'across
# production environments'): in Plan B that would be work the person's own bullets do not give
WHEN_TAILS = (" after the first rollout", " once the change shipped", " within a month of the change",
              " within the first weeks of the launch", " soon after the launch", " by the next release")
HELD_TAILS = (" since then", " ever since", " in the months after it", " through the next releases",
              " over the following quarters", " through the releases after it",
              " through the next releases and the quarters after them")
FULL_TAILS = WHEN_TAILS + HELD_TAILS
FULL_DROPS = (
    ("a shared, automated pipeline", "a shared pipeline"), ("simple, testable interfaces", "testable interfaces"),
    ("legacy ", ""), ("recurring operational work", "operational work"), ("loosely defined requests", "requests"),
    ("customer-facing services", "services"), ("a versioned, documented setup", "a versioned setup"),
    (" side by side", ""), ("staged rollouts, health checks and quick rollbacks", "staged rollouts and rollbacks"),
    ("internal teams", "teams"), ("failed nightly runs", "failed runs"), (" self-service", ""),
    (" to a tested setup", ""), ("missing-order tickets", "missing orders"), (" on every change", ""),
    ("the core customer workflow", "the customer workflow"), (" each morning", ""), ("reliable runs", "runs"),
    (" during delivery", ""), (" through reviews", ""), ("repeated rework", "rework"),
    (" and feeding fixes into planning", ""), (" agreed with operations", ""),
    (" as the team grew", ""), ("manual follow-up", "follow-up"), (" for the parts that needed it", ""),
    ("active users", "users"), ("partner companies", "partners"), ("regional offices", "offices"),
    # ... and of Plan B's forms (PLAN_B_FULL and the others)
    (" that relied on it", ""), ("the team's work consistent", "work consistent"),
    (" so releases stopped breaking reports", " so reports kept working"), ("report errors", "errors"),
    (" the team reused", ""), ("broken releases a quarter", "broken releases"),
    ("teams' work consistent", "teams in step"),
)
DROP_WORDS = 3  # a phrase left out costs as much as this many words added: a tail is tried first
REUSED_TAIL = 4  # ... and a tail another bullet of the job ends with costs this many more: the job's endings differ
# a percentage that says its pair's change once more ('from 47 to 36 days, a 23.4% drop'), which the app may leave out
# (validate.vary_figures): a text that holds one ends on a full line without it too
_RESTATED = re.compile(r",\s+an?\s+\d+(?:\.\d+)?%\s+[a-z]+(?=[,.])")


@lru_cache(maxsize=8192)
def _ending(text: str, paper: str, bullet: bool) -> tuple[int, float]:
    """(lines, how full the last one is) of a text as the app measures it (rules.text_ending)."""
    from ..pipeline import rules  # late, as in fits_era

    ending = rules.text_ending(text, paper, bullet)
    return len(ending.lines), ending.fill


def _with_tail(text: str, tail: str) -> str:
    """The text with `tail` before its full stop."""
    body = text.rstrip()
    stop = "." if body.endswith(".") else ""
    return f"{body[:len(body) - len(stop)]}{tail}{stop}"


def _words_of(text: str) -> set[str]:
    """The longer words of a text, in small letters."""
    return {word.lower() for word in re.findall(r"[A-Za-z]{4,}", text)}


TAIL_READS = 10  # a tail never repeats a word of the text's last this many words, which it follows


@lru_cache(maxsize=1)
def _tail_options() -> tuple[tuple[str, int, frozenset[str], tuple[str, ...]], ...]:
    """Each tail, and for a longer gap each tail of WHEN_TAILS, 'and', and one of HELD_TAILS with no word in common
    ('once the change shipped and since then'): (its text, its words, its longer words, the tails it is made of)."""
    singles = [(tail, len(tail.split()), frozenset(_words_of(tail)), (tail,)) for tail in FULL_TAILS]
    pairs = [(f"{first} and{second}", words + more + 1, seen | other, (first, second))
             for first, words, seen, _one in singles[:len(WHEN_TAILS)]
             for second, more, other, _two in singles[len(WHEN_TAILS):] if not seen & other]
    return tuple(singles + pairs)


@lru_cache(maxsize=4096)
def _tail_width(tail: str, paper: str) -> float:
    """A tail's width in points at the design's size for `paper`, as the renderer measures it. Here, as in every
    measure of the demo's, `paper` is the run's measure (rules.measure_style): its paper, or its own design's style."""
    from ..pipeline import rules  # late, as in fits_era
    from ..render.pdf import text_width

    _bullet, _summary, size, weight = rules._widths(paper)
    return text_width(tail, weight, size)


class Fill(NamedTuple):
    """A text as filled (filled): as it is printed, and the optional phrases left out of it (FULL_DROPS pairs, in
    order), which a summary that quotes it leaves out too (left_out)."""
    text: str
    drops: tuple[tuple[str, str], ...] = ()


def left_out(text: str, drops: tuple[tuple[str, str], ...]) -> str:
    """The text with the phrases a Fill left out of its bullet left out too, each once, in order."""
    for old, new in drops:
        text = text.replace(old, new, 1)
    return text


def filled(text: str, paper: str, bullet: bool = True, most: int = 2, aim: float = FULL_AIM, drop: bool = True,
           used: set[str] | None = None, most_words: int | None = None, keep: str = "") -> Fill | None:
    """The text ending on a full line (at least `aim` of it, in at most `most` lines and `most_words` words when
    given), by the change that costs the fewest words: as it is, with a tail (FULL_TAILS, or a pair of them; one in
    `used`, which another bullet of the job ends with, costs REUSED_TAIL more) whose width fits between the aim and the
    end of its last line, or, with `drop`, with one or two of its optional phrases left out (FULL_DROPS, each costing
    DROP_WORDS; never one that `keep`, the person's own text, holds), with a tail or not; None when none does. A text
    that holds a percentage the app may leave out (_RESTATED) ends on a full line without it too. Each text is measured
    once, a tail by its own width, and the one chosen is measured again. The tails it ends with join `used`."""
    from ..pipeline import rules  # late, as in fits_era

    used = set() if used is None else used
    width = rules._widths(paper)[0 if bullet else 1]
    drops = [(old, new) for old, new in FULL_DROPS if old in text and old not in keep] if drop else []
    bodies = [((), 0)] + [(((old, new),), DROP_WORDS) for old, new in drops]
    bodies += [((a, b), 2 * DROP_WORDS) for n, a in enumerate(drops) for b in drops[n + 1:]]
    candidates: list[tuple[int, str, tuple[str, ...], tuple[tuple[str, str], ...]]] = []
    for left, cost in bodies:
        body = left_out(text, left)
        lines, fill = _ending(body, paper, bullet)
        if lines > most:
            continue
        candidates.append((cost, body, (), left))
        last, seen = fill * width, _words_of(" ".join(body.split()[-TAIL_READS:]))
        for tail, words, tail_words, parts in _tail_options():
            added = _tail_width(tail, paper)
            if not seen & tail_words and aim * width <= last + added <= width:  # it fills the line, and stays on it
                candidates.append((cost + words + REUSED_TAIL * sum(part in used for part in parts)
                                   + (TOP_WORDS if last + added > FULL_TOP * width else 0),
                                   _with_tail(body, tail), parts, left))
    for _cost, candidate, parts, left in sorted(candidates, key=lambda entry: entry[0]):  # the cheapest first
        lines, fill = _ending(candidate, paper, bullet)
        shorter = _RESTATED.sub("", candidate)
        if (lines <= most and fill >= aim and (shorter == candidate or _ending(shorter, paper, bullet)[1] >= aim)
                and (most_words is None or len(candidate.split()) <= most_words)):
            used.update(parts)
            return Fill(candidate, left)
    return None


def full_bullets(bullets: list[str], paper: str, drop: bool = True, keep: str = "") -> list[Fill]:
    """A new run's bullets of one job, each ending on a full line (filled), or as written when none fits; its first
    two, the strongest, which a summary may quote, keep their words when a few words at their end fill them, and only
    else leave a phrase out, never one the person's own text holds (`keep`); without `drop`, every one takes only a
    few words at its end."""
    used: set[str] = set()
    return [(index < 2 and filled(bullet, paper, drop=False, used=used))
            or filled(bullet, paper, drop=drop, used=used, keep=keep) or Fill(bullet)
            for index, bullet in enumerate(bullets)]


def _followed(bullet: str, fill: Fill, drops: tuple[tuple[str, str], ...], paper: str) -> str:
    """A bullet as written (`bullet`) and as filled (`fill`), without the phrases the summary left out (`drops`) that
    its words hold too, so a summary that quotes it quotes it word for word: then filled again, with a few words at its
    end only; as filled when it holds none of them."""
    body = left_out(bullet, fill.drops)
    more = tuple((old, new) for old, new in drops if old in body)
    if not more:
        return fill.text
    body = left_out(body, more)
    return (filled(body, paper, drop=False) or Fill(body)).text


def area_years(companies: list[dict], role: str, asked: int = 0) -> str:
    """Plan B (prompt v52): the years in the post's area when the person's own titles show it started later in the
    career: the jobs listed first whose own title, without its level, is the post's role (`role`: 'Data Engineer' in
    'Senior Data Engineer', not 'Data Analyst'), down to the oldest such job, give the years since that job started
    (facts.years_since), when the facts list that figure (facts.since_years: 1 year or more, never the total); '' when
    every job, or none at the top, holds that title, the facts do not list the figure, or it is below the years the
    post asks for (`asked`, asked_years: the SUMMARY rule gives the total alone then, never a shortfall)."""
    from ..pipeline import spelling, validate  # late, as in fits_era

    def plain(title: str) -> str:  # 'Senior Data Engineer' -> 'data engineer', in either spelling
        return spelling.us_text(validate._without_level(title)).lower()

    jobs = [Company.model_validate(c) for c in companies]
    held = 0
    while held < len(jobs) and plain(jobs[held].job_title) == plain(role):
        held += 1
    if not held or held == len(jobs):
        return ""
    phrase = years_since(jobs, held - 1)
    known = {figure for _index, figure in since_years(jobs)}
    return phrase if phrase in known and int(phrase.split("+")[0]) >= asked else ""


def demo_specialties(must: list[str], industry: str, title: str) -> list[str]:
    """The demo's specialties (prompt v52): 4 short areas: its must-haves, which its summary and bullets show, one to an
    area, the post's industry last when it names one ('Healthcare'); never a soft skill or a quality (rules._no_tool),
    nor a level, the title or only its words ('Senior', which a post with few known tools gives its keywords; 'Python'
    for a 'Senior Python Engineer' post: rules._names_a_role), nor an area of more than 3 words, nor a programming
    language ('Python', 'SQL': the Languages row lists those; the line names areas, platforms and industries)."""
    from ..pipeline import rules  # late, as in fits_era

    terms = [term for term in must if not rules._no_tool(term) and not rules._names_a_role(term, title)
             and term.casefold() != industry.casefold() and not languages.only_language(term)
             and sum(1 for word in term.split() if rules._SPECIALTY_WORD.search(word)) <= 3]
    return terms[:rules.MAX_SPECIALTIES - (1 if industry else 0)] + ([industry] if industry else [])


def first_project(notes: str) -> str:
    """The first product or project a person's notes name, as the model reads them (no links or sources): the first
    line's words before a colon, a bracket or a dash, at most five ('Order tracking app (2023): rebuilt its API' ->
    'Order tracking app')."""
    for line in clean_notes(notes).splitlines():
        words = re.split(r"[:(]| - | – ", line.strip(" -*•\t"))[0].split()
        if words:
            return " ".join(words[:5])
    return ""


def guess_company(jd: str) -> str:
    """'... at Stripe', 'About Acme Corp', 'Company: Globex' -> the name; '' when the JD names none (the site's rules,
    app/parsing/job_post.py read_company)."""
    return read_company(jd, skip=_VOCAB_SET)


def fits_era(term: str, index: int, end: str) -> bool:
    """Whether a job (the index-th most recent, ending `end`) could have used the term: not a tool that became
    common after the job ended, nor an AI tool outside the most recent jobs (the rules era_problems checks)."""
    from ..pipeline import validate  # late: the pipeline imports the LLM clients

    if index >= validate.AI_RECENT_JOBS and any(validate._mentions_tool(term, t) for t in validate.AI_TOOLS):
        return False
    probe = validate.parse_point(end, is_end=True)
    if probe is None or end.strip().lower() in validate._CURRENT:
        return True
    years = {**validate.COMMON_YEAR, **validate.AI_TOOLS}
    return not any(year > probe[0] and validate._mentions_tool(term, t) for t, year in years.items())


# Fields a shorter title can name on its own, as languages.title_words reads a title ('Machine Learning' is 'ml',
# 'Front End' is 'frontend'): 'Platform Engineer' is a title, 'Learning Engineer' and 'End Developer' are not
FIELD_WORDS = frozenset({
    "ai", "ml", "mlops", "data", "cloud", "platform", "infrastructure", "backend", "frontend", "fullstack", "sre",
    "devops", "security", "systems", "mobile", "ios", "android", "web", "analytics", "product", "network", "embedded",
})
LEVEL_WORDS = ("Senior", "Junior", "Lead", "Principal", "Staff", "Associate", "Graduate", "Intern", "Trainee")


def _title_ladder(prefix: str, base: str, count: int, current: int = 0) -> list[str]:
    """The demo's titles, most recent first, as the JOB TITLES rule asks: they move into the posting's field as they get
    closer to today, and for a post of a field they stay in it down to the oldest job (prompt v50). The posting's title
    at its level, the same title one level lower (or, at a plain level, a title of the field one step lower: 'Associate
    Data Engineer'), then titles nearer the general one, one field word fewer at a time while what is left still names
    a field (FIELD_WORDS: 'Platform Engineer', never 'Learning Engineer'), then the field's lower titles:
    - a post whose last title of the field, as it read before 2023, is in AI's field alone ('Senior AI Engineer',
      'Senior Machine Learning Engineer', 'Generative AI Engineer' over 'AI Engineer') steps back to 'Data Scientist'
      and 'Junior Data Scientist' (data preparation, features, model training and evaluation: the work before models
      in production), with no 'Associate' title of its own; an MLOps or LLMOps post to 'Data Engineer' and 'Junior
      Data Engineer' (data pipelines);
    - another post of a field to the junior form of its last title ('Junior Platform Engineer', 'Junior Backend
      Engineer');
    - a plain post keeps plain titles ('Software Engineer', 'Junior Software Engineer').
    When the career has room for more, a senior field post adds the level between ('Machine Learning Engineer II'),
    then an 'Associate' title before the junior one. For a senior post, a nearer title is no step of its own when it had
    the same title of its time as the posting's title ('AI Engineer' under 'Generative AI Engineer', 'ML Engineer' under
    'AI & ML Engineer': each is 'Machine Learning Engineer' at a job that ended before 2023, so two jobs in a row would
    read the same). A longer career repeats the oldest titles, each at most twice, so no title is held at three
    employers in a row while there are titles enough. The posting's title is the current job's (`current`: the one
    marked 'Present', else the most recent), and a job listed above it, which ended later, keeps it too. These are the
    titles of today: _tailor gives each other job the one of its time (dated_title: 'Machine Learning Engineer' for 'AI
    Engineer' at a job that ended before 2023), unless that job's notes name its title ('joined as an AI Engineer')."""
    from ..pipeline import validate  # late, as in fits_era

    level, _, rest = base.partition(" ")
    if not prefix and level in LEVEL_WORDS[:5] and rest:  # guess_role keeps a level its pattern cannot split off
        prefix, base = level, rest  # ('Senior iOS Developer', 'Senior Engineer')
    words = base.split()
    noun, field = words[-1], words[:-1]
    plain = f"Software {noun}" if noun in ("Engineer", "Developer") else base
    senior = prefix == "Senior" or prefix in ABOVE_SENIOR
    nearer = [" ".join(field[k:] + [noun]) for k in range(1, len(field))
              if field[k][:1].isalnum() and set(languages.title_words(" ".join(field[k:]))) <= FIELD_WORDS]
    if senior:  # the posting's title without its level is a step too: a nearer title of the same time adds none
        then = languages.title_words(validate.earlier_title(base))  # ('Machine Learning' and 'ML' read the same)
        nearer = [title for title in nearer if languages.title_words(validate.earlier_title(title)) != then]
    ladder = [f"{prefix} {base}".strip()] + ([f"Senior {base}"] if prefix in ABOVE_SENIOR else [])
    # the field's last title in AI's field alone ('Machine Learning Engineer', 'AI Engineer' under 'Generative AI
    # Engineer'): its older jobs step back to data science
    ai_alone = noun == "Engineer" and validate._field_words(validate.earlier_title((nearer or [base])[-1])) == {"ai"}
    if senior:
        ladder.append(base)
    elif field and base != plain and not nearer and field[0] not in LEVEL_WORDS and not ai_alone:  # the field's
        ladder.append(f"Associate {base}")  # title one step lower ('Associate Data Engineer'), never 'Associate
        # Associate ...'; an AI post's steps back to data science at the same level ('Data Scientist') instead
    ladder = list(dict.fromkeys(ladder + nearer))
    room = count - current
    if base == plain or not validate._field_words(base):  # a plain post: plain titles down to the oldest
        ladder = list(dict.fromkeys(ladder + ([plain] if senior else [])))
        lowest = ([f"Associate {plain}"] if room > len(ladder) + 1 else []) + [f"Junior {plain}"]
        return _spread(list(dict.fromkeys(ladder + lowest)), count, current)
    ops = any(word.endswith("ops") for word in languages.title_words(base))
    entry = validate.title_level(ladder[-1])[1] <= 0  # an 'Associate' title last: only a junior one may follow
    if ai_alone:  # the work before models in production: data science, or data pipelines for an MLOps post
        nearest = "Data Engineer" if ops else "Data Scientist"
        tail = ([] if entry else [nearest]) + [f"Junior {nearest}"]
    else:  # the junior form of the last title of the field ('Junior Platform Engineer')
        nearest = " ".join(word for word in ladder[-1].split() if word not in LEVEL_WORDS)
        tail = [f"Junior {nearest}"]
    ladder = list(dict.fromkeys(ladder + tail))
    if room > len(ladder) and senior and validate.title_level(base)[1] == 1:  # room for the level between:
        # 'Machine Learning Engineer II'
        ladder.insert(ladder.index(base), f"{base} II")
    if room > len(ladder) and f"Associate {nearest}" not in ladder:  # then an 'Associate' title before the junior one
        ladder.insert(len(ladder) - 1, f"Associate {nearest}")
    return _spread(ladder, count, current)


# Plan B: how the most recent job's bullets say a project in the post's terms (fully tailored), and how jobs 2-3 work
# one of the post's terms into the project's own words. Each ends the bullet; the project is the original's words.
PLAN_B_FULL = [
    "{verb} {project} with {k1} and {k2}, cutting manual follow-up for {size}.",
    "{verb} {project} in {k1}, adding {k2} checks so releases stopped breaking reports.",
    "{verb} {project} on {k1}, with {k2} reviews that kept the team's work consistent.",
]
PLAN_B_TAILORED = "{verb} {project}, using {k1} for the parts that needed it."
# Plan B in estimate mode (prompt v55): the most recent job's (the one held now, else the first) first bullet gives its
# size and its result and 1 or 2 more of its bullets one figure each (CURRENT_COUNTS), up to 3 bullets with figures;
# every other job's first bullet gives its size and its result, unless it gives a figure of the person's own (a project
# that gives one leads its job: the person's own figures are kept, and estimates are added only where a job has
# fewer). A later bullet of the most recent job says its reach in words.
PLAN_B_LEAD = "{verb} {project} with {k1} for {size}, cutting manual follow-up from {was} to {now} hours."
PLAN_B_TAILORED_LEAD = "{verb} {project} with {k1} for {size}, cutting rework from {was} to {now} hours."
PLAN_B_OLDER_LEAD = "{bullet}, covering {size} and cutting report errors from {was} to {now} a week."
PLAN_B_COUNTED = ("{verb} {project} in {k1}, adding {k2} checks that caught {count} broken releases a quarter.",
                  "{verb} {project} on {k1}, with {k2} reviews that kept {count} teams' work consistent.")
PLAN_B_FULL_WORDS = "{verb} {project} with {k1} and {k2}, cutting manual follow-up for the teams that relied on it."
# A project that carries a second bullet (a job given more bullets than its original has; in estimate mode one without
# a figure of the person's own) opens with another verb, and an older job's says the same project once more in other
# words
PLAN_B_AGAIN = ("Extended", "Tested", "Documented", "Monitored", "Hardened", "Reviewed")
PLAN_B_OLDER_AGAIN = "{verb} {project} with a checklist the team reused."
PLAN_B_TAILORED_JOBS = 3  # the most recent job fully, then jobs 2 and 3 (the owner's choice)
PROJECT_WORDS = 10  # the original bullet's words a tailored bullet keeps after its verb, up to its first clause


def _project(bullet: str) -> tuple[str, str]:
    """(its verb, what follows it up to its first clause) of an original bullet: 'Built streaming pipelines in Python
    for the finance team.' -> ('Built', 'streaming pipelines in Python for the finance team'); 'Rebuilt the billing
    jobs so finance closed sooner.' -> ('Rebuilt', 'the billing jobs'), at most PROJECT_WORDS words after the verb."""
    words = bullet.strip().rstrip(".").split()
    if not words:
        return "Delivered", "the team's work"
    rest = re.split(r",| so | and | which | to cut | cutting ", " ".join(words[1:]), maxsplit=1)[0]
    return words[0][0].upper() + words[0][1:], " ".join(rest.split()[:PROJECT_WORDS]) or "the team's work"


def plan_b_bullets(company: dict, index: int, n: int, mine: list[str], language: str | None,
                   current: bool, estimate: bool = False, recent: bool = False) -> list[str]:
    """Plan B's bullets for one job (the index-th most recent), `n` of them, from its own original bullets in order (a
    project carries a second bullet when there are fewer): the job listed first says each project with the post's
    terms (`mine`, what the job could use; the current job names `language` in its second bullet), jobs 2-3 work one
    term into the project's own words, and older jobs keep each original bullet as written. In estimate mode
    (`estimate`, prompt v55) the figures follow the METRICS rule's counts (_estimated): 2 or 3 bullets with figures at
    the most recent job (`recent`: the one held now, else the first, as validate.current_job reads it), the first one
    at every other job (an older job's first bullet as written, with its size and its result after it), and the
    projects that give one of the person's own figures come first, so they lead the job and are kept when it has
    room for fewer. Such a bullet stays as written when the project's words (_project: up to its first clause) leave
    its figures out, and a project carried into a second bullet is one without such a figure when the job has one,
    so the person's own result is said once."""
    originals = [str(b) for b in company.get("bullets") or []] or ["Delivered the team's planned work."]
    if estimate:  # a project that gives a figure of the person's own first, the others in their order
        originals.sort(key=lambda bullet: not has_figure(bullet))
    # a project carried into a second bullet in estimate mode: one without a figure of the person's own, if any
    plain = [bullet for bullet in originals if not has_figure(bullet)] or originals
    bullets, parts = [], []
    for j in range(n):
        again = j >= len(originals)  # a second bullet for the same project: another verb
        source = plain if estimate and again else originals
        original = source[j % len(source)]
        verb, project = _project(original)
        if again:
            verb = PLAN_B_AGAIN[(j - len(originals)) % len(PLAN_B_AGAIN)]
        fresh = [term for term in mine if count(project, term) == 0] or mine  # a term the project does not name
        k1, k2 = fresh[j % len(fresh)], fresh[(j + 1) % len(fresh)]
        if current and language and j == 1 and not count(project, language):
            k1 = language
        parts.append((verb, project, k1, k2, original))
        if index == 0:
            template = PLAN_B_FULL[j % len(PLAN_B_FULL)]
            if estimate and j and "{size}" in template:  # estimate mode: a figure only where the METRICS rule asks
                template = PLAN_B_FULL_WORDS
            bullets.append(template.format(verb=verb, project=project, k1=k1, k2=k2,
                                           size=LEAD_SIZES[j % len(LEAD_SIZES)]))
        elif index < PLAN_B_TAILORED_JOBS:
            bullets.append(PLAN_B_TAILORED.format(verb=verb, project=project, k1=k1))
        elif again:
            bullets.append(PLAN_B_OLDER_AGAIN.format(verb=verb, project=project))
        else:  # the same project, in the person's own words
            bullets.append(original if original.endswith(".") else original + ".")
        if estimate and not again and has_figure(original) and not has_figure(project):  # its own figures, as given
            bullets[-1] = original if original.endswith(".") else original + "."
    return _estimated(bullets, parts, index, recent) if estimate else bullets


def _estimated(bullets: list[str], parts: list[tuple[str, str, str, str, str]], index: int,
               recent: bool = False) -> list[str]:
    """Plan B's bullets of the index-th most recent job with the estimates the METRICS rule asks for (prompt v55): the
    first bullet, when it gives no figure (plan_b_bullets puts a project that gives one of the person's own first),
    gives its size and its result (LEAD_SIZES, LEAD_BASES) at every job; then the most recent job's (`recent`: the one
    held now, else the first) second and third bullets one figure each (CURRENT_COUNTS) while it has fewer than 3
    bullets with figures. `parts`: each bullet's (verb, project, first term, second term, original bullet)."""
    bullets = list(bullets)
    figured = sum(map(has_figure, bullets))
    if bullets and not has_figure(bullets[0]):
        verb, project, k1, _k2, original = parts[0]
        was, now = LEAD_BASES[index % len(LEAD_BASES)]
        values = {"verb": verb, "project": project, "k1": k1, "size": LEAD_SIZES[index % len(LEAD_SIZES)],
                  "was": was, "now": now, "bullet": original.strip().rstrip(".")}
        template = (PLAN_B_LEAD if index == 0 else PLAN_B_TAILORED_LEAD if index < PLAN_B_TAILORED_JOBS
                    else PLAN_B_OLDER_LEAD)
        bullets[0] = template.format(**values)
        figured += 1
    for j in (1, 2) if recent else ():
        if j < len(bullets) and figured < 3 and not has_figure(bullets[j]):
            verb, project, k1, k2, _original = parts[j]
            bullets[j] = PLAN_B_COUNTED[j - 1].format(verb=verb, project=project, k1=k1, k2=k2,
                                                      count=CURRENT_COUNTS[j - 1])
            figured += 1
    return bullets


def _spread(ladder: list[str], count: int, current: int) -> list[str]:
    """`count` titles from a ladder (most recent first): a job listed above the current one keeps the posting's title;
    when the career is longer than the ladder, the oldest titles repeat, the oldest first and each at most twice while
    there are titles enough, so none is held at three employers in a row."""
    need = max(count - current, 1)
    extra = max(need - len(ladder), 0)
    doubled = set(range(len(ladder) - min(extra, len(ladder)), len(ladder)))
    titles = [title for i, title in enumerate(ladder) for _ in range(2 if i in doubled else 1)]
    titles += [ladder[-1]] * (need - len(titles))
    return [titles[min(max(i - current, 0), len(titles) - 1)] for i in range(count)]


# Real certifications the demo suggests when the job description mentions these words (name, issuer, words).
DEMO_CERTIFICATIONS = [
    ("AWS Certified Solutions Architect Professional", "Amazon Web Services", ("aws", "amazon web services")),
    ("Microsoft Certified: Azure Solutions Architect Expert", "Microsoft", ("azure",)),
    ("Google Cloud Professional Cloud Architect", "Google Cloud", ("gcp", "google cloud")),
    ("Certified Kubernetes Administrator (CKA)", "The Linux Foundation", ("kubernetes", "k8s")),
    ("Certified Information Systems Security Professional (CISSP)", "ISC2", ("security", "cissp")),
    ("Project Management Professional (PMP)", "Project Management Institute", ("project management", "pmp")),
    ("Certified ScrumMaster (CSM)", "Scrum Alliance", ("scrum", "agile")),
    ("Databricks Certified Data Engineer Professional", "Databricks", ("spark", "databricks", "data engineer")),
]


def demo_certifications(jd: str, own: list[dict]) -> list[dict]:
    """The demo's picks, like a real model's: the candidate's own first (by number), at most 3 of them as the prompt
    asks (prompt v49: the 2 or 3 most relevant), then real certifications the job's words point to, then common ones,
    4 in all."""
    picks = [{"name": c.get("name", ""), "issuer": c.get("issuer", ""), "candidate_index": i}
             for i, c in enumerate(own) if c.get("name") and not is_expired(str(c.get("expires") or ""))][:3]
    low = jd.lower()
    matched = [row for row in DEMO_CERTIFICATIONS if any(word in low for word in row[2])]
    for name, issuer, _words in matched + [row for row in DEMO_CERTIFICATIONS if row not in matched]:
        if len(picks) == 4:
            break
        if not any(same_certification(name, p["name"]) for p in picks):
            picks.append({"name": name, "issuer": issuer, "candidate_index": -1})
    return picks


# ---------------------------------------------------------------------- the cover letter (prompt v48)
# What a post says the new hire will do, in its own words: 'You will build the platform behind our AI features: ...'
# -> ('build', 'the platform behind our AI features'); else 'We are looking for a Senior Data Engineer to own the
# pipelines that move ...' -> ('own', 'the pipelines that move ...'). The work ends at a comma, a colon, a full stop,
# a bracket, a line break or a figure, so the letter repeats no number of the post.
_WORK = "build|own|shape|run|lead|design|maintain|scale|develop|create|manage|improve"
POST_WORK = re.compile(rf"\b[Yy]ou(?:\s+will|['’]ll)\s+({_WORK})\s+([A-Za-z][^.:;,()\n\d]{{2,80}})")
POST_WORK_TO = re.compile(rf"\bto\s+({_WORK})\s+((?:the|our)\s[^.:;,()\n\d]{{2,80}})")
# words that cannot end the work ('the pipelines that move data into our' was cut at its 80 characters)
_OPEN_END = frozenset({"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "our", "so",
                       "that", "the", "to", "which", "with", "your"})
_THEIRS = {"our": "your", "we": "you", "us": "you"}  # the post's own voice, as the letter says it to the reader
_THEIR_WORD = re.compile(r"\b(?:our|we|us)\b")  # lower case only: 'US' is a country
# the years of experience a post asks for: '5+ years', '5 years', the 3 of '3-5 years'; never 'founded 12 years ago'
POST_YEARS = re.compile(r"(?<![\d.,-])(\d{1,2})(?:\s?(?:-|–|to)\s?\d{1,2})?\+?\s{0,3}(?:years?|yrs?)\b"
                        r"(?!\s+(?:ago|old)\b)", re.IGNORECASE)


def asked_years(jd: str) -> int:
    """The most years of experience the post asks for (POST_YEARS), 0 when it asks for none: the letter gives the
    total years only when they meet it, and the Plan B summary the years in the area (area_years)."""
    return max((int(number) for number in POST_YEARS.findall(jd)), default=0)


FACTS_YEARS = re.compile(r"experience: (\d+)\+ years")  # as facts.candidate_facts writes them
# The prompt asks for 280-360 words. The demo adds a sentence of LETTER_MORE to paragraph 3 while its letter has fewer
# than LETTER_AIM words (the app's own fixes may take a few out afterwards), and leaves out the sentences that only
# sum a paragraph up while it has more than LETTER_MOST (bullets much longer than the usual one or two lines).
LETTER_AIM, LETTER_MOST = 290, 360
LETTER_MORE = (
    "I keep each change small and easy to undo, so a mistake costs minutes and not a release.",
    "I also write down how each piece works, so the next person can run it without me.",
    "I plan the work in short steps that the team can check, and I say early when a step slips.",
    "I ask my questions where the whole team can read them, so the answers help the next new hire too.",
    "When a plan changes, I say what it costs before the work starts.",
    "I test each fix on real data before it ships, and I show the team how I checked it.",
    "I hand over each piece with its notes, its tests and a named owner, so nothing depends on me alone.",
)


def posted_work(jd: str) -> tuple[str, str] | None:
    """(verb, work) the post says the new hire will do, as the letter says it back: the post's 'our' is 'your' ('build',
    'the platform behind your AI features'); None when the post says it in no such sentence. The first sentence that
    gives at least 2 whole words of work counts, a 'You will ...' one before any other; the work ends on no word that
    leaves it open ('... into our')."""
    for pattern in (POST_WORK, POST_WORK_TO):
        for found in pattern.finditer(jd):
            words = found.group(2).split()
            if not found.group(2)[-1].isspace() and jd[found.end():found.end() + 1].isalnum():
                words = words[:-1]  # cut inside a word, at its 80 characters or at a figure ('the S3 buckets')
            while words and words[-1].lower() in _OPEN_END:
                words = words[:-1]
            if len(words) >= 2:
                return found.group(1), _THEIR_WORD.sub(lambda word: _THEIRS[word.group(0)], " ".join(words))
    return None


def _lowered(text: str) -> str:
    """The text with a small first letter, unless it opens with a name or an abbreviation ('ETL jobs', 'A/B tests')."""
    return text[:1].lower() + text[1:] if text[1:2].islower() else text


_REGULAR_PAST = re.compile(r"[a-z]{3,}ed")  # 'turned', 'shipped'


def _in_the_past(bullet: str) -> str | None:
    """The bullet as something the person did, with its opening verb in the past tense ('Build the ETL jobs ...' ->
    'Built the ETL jobs ...'; as it is when it opens so already), or None when it cannot be said so after "I": its
    opening stays in the present ('Document the checks and coach ...': tense.past_opening leaves a second verb alone),
    is no verb ('Lead time fell ...', 'Shared dashboards replaced ...') or is a passive ('Promoted to ...'), as the
    tense module reads a listed verb. A verb it does not list counts by its ending ('Turned ...')."""
    text = tense.past_opening(bullet)
    word = text.split(" ", 1)[0].lower().rsplit("-", 1)[-1]
    if word in tense.SAME:  # 'Cut', 'Set': the same word in both tenses
        return text
    if word in tense.PAST_TO_BASE:  # an action: tense can say it in the present, or would but for a second verb
        acted = (tense.present_opening(text) != text or tense.other_tense(text, current=True)
                 or tense.PAST_TO_BASE[word] in tense.WEAK_BASES)  # 'Ran', 'Used': a plain past action too
        return text if acted else None
    return text if _REGULAR_PAST.fullmatch(word) else None


def _stop(text: str) -> str:
    """The text as a sentence, with one full stop: '... what I will do first at Fabrikam Inc.' has its own."""
    return text if text.endswith(".") else text + "."


def _did(lead: str, done: str) -> str:
    """A resume bullet, with its opening in the past (_in_the_past), as a sentence of the letter in the first person:
    ('At Contoso', 'Built the ETL jobs, cutting failed runs from 101 to 83 a month.') -> 'At Contoso I built the ETL
    jobs, cutting failed runs from 101 to 83 a month.'"""
    return f"{lead} I {_lowered(done.rstrip('.'))}."


def _reads_plain(sentence: str, terms: list[str]) -> bool:
    """Whether the letter's own checks would name nothing in the sentence: wording that sounds machine-written or
    unsure, praise, a percentage without its base or one that disagrees with it (`terms`: the post's own keywords)."""
    from ..pipeline import rules, validate  # late, as in fits_era

    probe = CoverLetter(greeting="Dear Hiring Manager,", paragraphs=[sentence], closing="Sincerely,")
    return not (validate._plain_problems([("", sentence)], terms) or rules.weak_letter_wording(probe)
                or validate.unbased_percentages(sentence) or validate.base_mismatches(sentence))


def letter_proofs(jobs: list[dict], terms: list[str]) -> list[tuple[str, tuple[str, str] | None]]:
    """The 3 needs the demo's letter answers, in the post's order (`terms`: its must-haves, then its keywords), each
    with its proof from the final resume, (employer, bullet), or None when no bullet is left. The post's first need
    always leads. The next 2 are the first ones a bullet names; when fewer have one, the needs after them. A proof is
    the bullet that names its need: one with a figure first, then the most recent job (`jobs` in the resume's order).
    A need no bullet names gets the next job's first bullet. A bullet is used once, said in the past tense
    (_in_the_past: one that cannot be is no proof), and never one the letter's own checks would name (_reads_plain)."""
    from ..pipeline import validate  # late, as in fits_era

    # (job, bullet number, employer, bullet in the past tense) of every bullet the letter may say again
    left = [(index, number, job["company"], _in_the_past(" ".join(bullet.split())))  # its spaces as one
            for index, job in enumerate(jobs) for number, bullet in enumerate(job["bullets"])]
    left = [entry for entry in left if entry[3] and _reads_plain(_did("There", entry[3]), terms)]

    def proof(need: str, named: bool = True) -> tuple[str, str] | None:
        if named:
            found = sorted((entry for entry in left if validate.mentions(entry[3], need)),
                           key=lambda entry: (not validate.has_figure(entry[3]), entry[0], entry[1]))
        else:  # each job's first bullet, the most recent job first, then any other bullet
            found = sorted(left, key=lambda entry: (entry[1] > 0, entry[0], entry[1]))
        if not found:
            return None
        left.remove(found[0])
        return found[0][2], found[0][3]

    answered = [(terms[0], proof(terms[0]) or proof(terms[0], named=False))]
    for term in terms[1:]:
        found = proof(term) if len(answered) < 3 else None
        if found:
            answered.append((term, found))
    for term in terms[1:]:
        if len(answered) < 3 and term not in [need for need, _proof in answered]:
            answered.append((term, proof(term, named=False)))
    return sorted(answered, key=lambda pair: terms.index(pair[0]))


# The quick line fix (prompt v57): the demo answers with versions of each text that end on a full line, as a draft's
# texts do (filled: a few words at the end, or an optional phrase left out), the figures and words of the text kept.
# A test hook: FILL_FAULT names a rule every version breaks ("figure": a figure changed or added, "must_have": a term
# the text shows taken out, "short": the text as it was, "three_lines": a bullet of 3 lines or a summary of 5), and
# with FILL_GOOD_TOO a good version follows each bad one. LAST_FILL holds the bad versions of the last answer.
FILL_FAULT = ""
FILL_GOOD_TOO = False
LAST_FILL: list[str] = []
_LAST_NUMBER = re.compile(r"\d+(?!.*\d)")


def _broken(text: str, original: str, terms: list[str], paper: str, bullet: bool, fault: str) -> str:
    """A version of `text` that breaks the rule `fault` names (FILL_FAULT)."""
    from ..pipeline import rules  # late, as in fits_era

    if fault == "short":
        return original
    if fault == "must_have" and terms:
        return re.sub(re.escape(terms[0]), "the tools", text, flags=re.IGNORECASE)
    if fault == "three_lines":
        longer, words = text.rstrip("."), text.rstrip(".").split()
        while len(rules.text_ending(f"{longer}.", paper, bullet).lines) <= (2 if bullet else rules.MAX_SUMMARY_LINES):
            longer += ", " + " ".join(words[1:8])
        return f"{longer}."
    if _LAST_NUMBER.search(text):  # "figure", and a must-have fault for a text that shows none
        return _LAST_NUMBER.sub(lambda m: str(int(m.group(0)) + 1), text)
    return _with_tail(text, " for 7 teams")


def fill_lines(ctx: dict) -> dict:
    """The quick line fix's answer (FillLines): for each text of the context's `fill`, the versions that end on a full
    line (filled, as it is, then with an optional phrase left out; a summary within its 4 lines and 60 words), or the
    text as it is when none does; with the test hook (FILL_FAULT), a version that breaks a rule first."""
    from ..pipeline.rules import measure_of  # late, as in fits_era

    paper = measure_of(ctx)  # the run's paper, or its own design (Plan B, layout 5): what it is measured at
    LAST_FILL.clear()
    texts = []
    for item in ctx.get("fill", []):
        text, bullet = item["text"], item["bullet"]
        good: list[str] = []
        for drop, aim in ((False, FULL_AIM), (True, FULL_AIM), (True, SUMMARY_AIM)):
            done = filled(text, paper, bullet, most=2 if bullet else SUMMARY_LINES, aim=aim, drop=drop,
                          most_words=None if bullet else SUMMARY_MOST_WORDS)
            if done and done.text not in good:
                good.append(done.text)
        good = good or [text]
        candidates = good
        if FILL_FAULT:
            bad = _broken(good[0], text, item.get("terms") or [], paper, bullet, FILL_FAULT)
            LAST_FILL.append(bad)
            candidates = [bad, *good] if FILL_GOOD_TOO else [bad]
        texts.append({"ref": item["ref"], "candidates": candidates[:3]})
    return {"texts": texts}


class FakeClient(LLMClient):
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.style = spec.settings.get("style", "concise")

    async def generate_structured(self, *, system, user, schema, schema_name, max_tokens, context=None) -> LLMResult:
        await asyncio.sleep(float(os.environ.get("FAKE_DELAY", "0.15")))
        ctx = context or {}
        if self.style == "flaky" and RETRY_MARKER not in user and schema_name != "profile":
            data: dict = {"jd_analysis": {"target_role": "x"}} if schema_name == "tailor_output" else {"greeting": "Hi"}
        elif schema_name == "tailor_output":
            data = self._tailor(ctx)
        elif schema_name == "tailor_revision":
            data = self._revise(ctx)
        elif schema_name == "fill_lines":
            data = fill_lines(ctx)
        elif schema_name == "job_facts":
            data = job_facts(ctx.get("jd", ""))
        elif schema_name == "resume_pick":
            data = resume_pick(ctx.get("jd", ""), ctx.get("resumes", []))
        elif schema_name == "cover_letter":
            data = self._cover_letter(ctx)
        elif schema_name == "profile":
            data = parse_resume_text(ctx.get("resume_text", "")).model_dump()
        elif schema_name == "certificates":  # a file for the Profile page's Certifications box: read as the rules do
            # imported here: that module imports the router, which imports this one
            from ..parsing.certificates import read_certificate_text

            rows = read_certificate_text(ctx.get("certificate_text", ""), ctx.get("person", ""))
            data = {"certifications": [row.model_dump() for row in rows]}
        else:
            data = {}
        text = json.dumps(data)
        return LLMResult(
            data=data,
            usage=Usage(max(1, len(system + user) // 4), max(1, len(text) // 4)),
            served_model=self.spec.model,
            raw_text=text,
        )

    # ------------------------------------------------------------------ content
    def _revise(self, ctx: dict) -> dict:
        """What differs between the draft in the context and this model's own clean sections."""
        clean, draft = self._tailor(ctx)["sections"], ctx.get("draft") or {}
        own = {e["company_index"]: e for e in clean["experience"]}
        titles, bullets = [], []
        for exp in draft.get("experience", []):
            mine = own.get(exp["company_index"])
            if mine is None:
                continue
            if mine["job_title"] != exp["job_title"]:
                titles.append({"company_index": exp["company_index"], "job_title": mine["job_title"]})
            for index, (theirs, ours) in enumerate(zip(exp["bullets"], mine["bullets"])):
                if theirs != ours:
                    bullets.append({"company_index": exp["company_index"], "bullet_index": index, "text": ours})
        clean_skills = [skill for group in clean["skills"] for skill in group["skills"]]
        draft_skills = [skill for group in draft.get("skills", []) for skill in group["skills"]]
        missing = [s for s in clean_skills if s.lower() not in {d.lower() for d in draft_skills}]
        changes = [{"old": skill, "new": missing.pop(0) if missing else ""}
                   for skill in draft_skills if skill.lower() not in {c.lower() for c in clean_skills}]
        # the post's keywords the draft left out, each in place of a related tool the post does not name, the last
        # listed first (prompt v51: in its skills row, in place of a less related item)
        posted = {term.lower() for term in extract_keywords(ctx.get("jd", ""))}
        wanted = [skill for skill in missing if skill.lower() in posted]
        replaced = {change["old"].lower() for change in changes}
        spare = [skill for skill in reversed(draft_skills) if skill.lower() not in posted | replaced]
        changes += [{"old": old, "new": new} for old, new in zip(spare, wanted)]
        return {
            "headline": clean["headline"] if clean["headline"] != draft.get("headline") else "",
            "specialties": clean["specialties"] if clean["specialties"] != draft.get("specialties") else [],
            "summary": clean["summary"] if clean["summary"] != draft.get("summary") else "",
            "titles": titles, "bullets": bullets, "skill_changes": changes,
        }

    def _tailor(self, ctx: dict) -> dict:
        from ..pipeline import validate  # late, as in fits_era
        from ..pipeline.rules import measure_of

        jd = ctx.get("jd", "")
        companies = ctx.get("profile", {}).get("companies", [])
        keywords = extract_keywords(jd)
        prefix, base = guess_role(jd)
        general = usual_title(base)  # the usual noun of the field: 'AI Engineer' for an 'AI Developer' post
        seniority = prefix or "Mid-level"
        target = f"{prefix} {base}".strip()
        # the post's most wanted language, else the one this work is usually built in (Python for AI work), named at
        # the current job (the first one marked 'Present', else the most recent), as the prompt asks
        industry, paper = post_industry(jd), measure_of(ctx)  # the paper, or the run's own design (layout 5)
        posting = JDAnalysis(target_role=target, general_role=general, seniority=seniority,
                             domain=industry or "General", must_have_skills=[], nice_to_have_skills=[],
                             keywords=keywords)
        language = languages.wanted_language(posting, jd) or languages.usual_language(posting)
        # the post's nice-to-haves (only asked for as a plus) that the person's own titles, bullets, notes and hints
        # never name: like a careful model, the demo leaves them out of the resume (prompt v54: the Check before you
        # send list names them), but for the language the current job names by the owner's rule. With none of these
        # to read, it has no history to judge by, and writes the post's terms in as before
        own = " ".join([str(ctx.get("hints") or ""), *(str(c.get(key) or "") for c in companies
                                                         for key in ("job_title", "projects")),
                        *(str(b) for c in companies for b in c.get("bullets") or [])])
        optional = ([term for term in preferred_only(jd, keywords) if term != language and not count(own, term)]
                    if own.strip() else [])
        written_in = [term for term in keywords if term not in optional]
        k = (written_in + GENERIC)[:12]
        current = next((i for i, c in enumerate(companies) if is_current(Company.model_validate(c), i)), 0)
        titles = _title_ladder(prefix, general, len(companies), current)  # the current job's: the post's, usual noun
        plan_b = ctx.get("plan") == "B"
        role = titles[current] if titles else general  # Plan B's headline: the post's role at its level
        bank = DETAILED if self.style == "detailed" else CONCISE
        if self.style == "detailed":  # deliberately too long, to exercise the fit-to-one-page steps; asked to
            # shorten, it follows the smaller budget it is given, as a real model would
            counts = [24, 22, 20] if not ctx.get("shorten") else (ctx.get("bullets") or [8, 6, 5])
        else:  # follows the bullet budget in the prompt, like a real model
            counts = ctx.get("bullets") or [4, 3, 3]

        estimate = ctx.get("metrics", "estimate") == "estimate"
        full = made_since(ctx.get("prompt_version"), FULL_LINES)  # a new run's texts fill their lines (prompt v56)
        experience = []
        # Plan B: each job's bullets without the tails that fill their lines, which its summary quotes
        as_written: list[dict] = []
        # (job, bullet) -> its text as an older job writes it (without the current job's own figures), as its own job
        # writes it, and its words: the summary quotes it
        made: dict[tuple[int, int], tuple[str, str, dict]] = {}
        dropped: dict[tuple[int, int], tuple[tuple[str, str], ...]] = {}  # ... and the phrases its fill left out
        drafts: list[tuple[list[str], list[Fill]]] = []  # each job's bullets as written, and as filled
        for index, company in enumerate(companies):
            end = str(company.get("end", ""))
            n = counts[min(index, len(counts) - 1)]
            if len(companies) == 1:  # one job cannot overflow its page without repeating the whole bank
                n = min(n, len(bank))
            if plan_b:  # the person's own title, the bullets from the job's own; the post's tools by their dates only
                mine = [term for term in k if fits_era(term, 0, end)] or GENERIC
                held = is_current(Company.model_validate(company), index)
                written_b = plan_b_bullets(company, index, n, mine, language, held, estimate, index == current)
                # the job listed first, said in the post's terms, may leave out a phrase, but never one the person's
                # own text holds (`own`: their figures and words stay as written); the others keep the person's words
                # closer and only take a few words at their end
                done = (full_bullets(written_b, paper, drop=index == 0, keep=own) if full
                        else [Fill(bullet) for bullet in written_b])
                drafts.append((written_b, done))
                as_written.append({"company_index": index,
                                   "bullets": [left_out(bullet, fill.drops) for bullet, fill in zip(written_b, done)]})
                experience.append({"company_index": index, "job_title": str(company.get("job_title", "")),
                                   "bullets": [fill.text for fill in done]})
                continue
            mine = [term for term in k if fits_era(term, index, end)] or GENERIC  # only what this job could use
            lead = first_project(str(company.get("projects", "")))  # the person's own work, from their notes
            bullets = []
            held = is_current(Company.model_validate(company), index)  # the job held now
            for j in range(n):
                template = bank[(index * 2 + j) % len(bank)]
                # the one invented figure: once per job, and in estimate mode only at the current job, whose 3 bullets
                # with figures the METRICS rule allows (prompt v55: every other job has 1, its first)
                if "23.4%" in written(template, held) and (j >= len(bank) or (estimate and index != current)):
                    template = bank[(index * 2 + j + 1) % len(bank)]
                if j == 0 and ctx.get("metrics", "estimate") == "estimate":  # opens with its size and its result
                    template = LEADS[index % len(LEADS)]
                # the language: in the second bullet, and in the concise demo's third too
                if index == current and language and j in ((1, 2) if bank is CONCISE else (1,)):
                    template = tuple(text.replace("{lang}", language) for text in LANGUAGE_BULLETS[j - 1])
                # the current job's form at the job held now, and in estimate mode at the most recent job, the first
                # when none is held now (validate.current_job): its 2 or 3 bullets with figures
                past, template = written(template, False), written(template, held or (estimate and index == current))
                alone = index == current and n == 1 and language and not lead  # one bullet: it names the language
                first = language if alone else lead if j == 0 and lead else mine[j % len(mine)]
                values = {"k1": first, "k2": mine[(j + 1) % len(mine)], "k3": mine[(j + 2) % len(mine)],
                          "size": LEAD_SIZES[index % len(LEAD_SIZES)],
                          "result": LEAD_RESULTS[index % len(LEAD_RESULTS)],
                          "was": LEAD_BASES[index % len(LEAD_BASES)][0], "now": LEAD_BASES[index % len(LEAD_BASES)][1],
                          "count1": CURRENT_COUNTS[0] if estimate else "the",
                          "count2": CURRENT_COUNTS[1] if estimate else "most"}
                bullets.append(template.format(**values))
                if j < 2:
                    made[(index, j)] = (past, template, values)
            # each job but the current one has the title of its time (v42: 'Machine Learning Engineer' for 'AI
            # Engineer' at a job that ended before 2023), unless that job's notes name its title ('joined as an AI
            # Engineer'), as the prompt asks; the headline and the summary keep titles[0], the current job's title
            title = titles[index] if index == current else dated_title(titles[index], end)
            job_notes = str(company.get("projects", "")) if title != titles[index] else ""  # only for a dated title
            if job_notes and validate._notes_name_role(clean_notes(job_notes), titles[index]):
                title = titles[index]  # the title the person's notes name
            done = full_bullets(bullets, paper) if full else [Fill(bullet) for bullet in bullets]
            drafts.append((bullets, done))
            dropped.update(((index, j), fill.drops) for j, fill in enumerate(done[:2]))  # the summary may quote them
            experience.append({"company_index": index, "job_title": title, "bullets": [fill.text for fill in done]})

        if plan_b:  # the years in the post's area when the person's own titles show it started later (prompt v52)
            summary_fill = self._summary_b(role, k, companies, current, as_written, industry, paper,
                                           area_years(companies, role, asked_years(jd)), full, own)
        else:
            summary_fill = self._summary(titles[0] if titles else target, k, companies, current, made, estimate,
                                         industry, paper, language,
                                         " ".join(b for exp in experience for b in exp["bullets"]), full, dropped)
        # a phrase the summary leaves out of its words to fill its line is left out of the bullets that hold it too
        for exp, (as_drafted, done) in zip(experience, drafts):
            exp["bullets"] = [_followed(bullet, fill, summary_fill.drops, paper)
                              for bullet, fill in zip(as_drafted, done)]
        summary = summary_fill.text
        shown = " ".join([summary] + [b for exp in experience for b in exp["bullets"]])
        # its must-haves: the keywords it shows at least twice (a real model writes the posting's must-haves in), so a
        # test that swaps one bullet never takes away a must-have's only mention; and the language the post wants most,
        # shown at the current job, among the first 6, as a real model lists it
        must = [term for term in written_in if count(shown, term) >= 2 or (term == language and count(shown, term))]
        if language in must[6:]:
            must = must[:5] + [language] + [term for term in must[5:] if term != language]
        # 3 rows that each fill one line, as the prompt asks (v43): the posting's own keywords (the must-haves first)
        # and the current job's language when they lack it, then the related tools the work needs; for work built in
        # code the first row is 'Languages' (v44): the post's languages and SQL, then their frameworks, and the other
        # two rows the rest
        # A first draft lists at most DRAFT_KEYWORDS of them, as a model short on room does, so a post with more
        # keywords can be matched under 80% (12 of 16); the rewrite pass (its context holds the draft) lists them all,
        # so a draft under 80% gets the rewrite with the missing ones named (prompt v51) and comes back matching them
        shown_keywords = written_in if ctx.get("draft") else written_in[:DRAFT_KEYWORDS]
        listed = must + [term for term in shown_keywords if term not in must] or k[:6]
        if language and language not in listed:
            listed = [language] + listed
        items = with_related(listed)
        first = languages_row(items, language)
        taken = {item.lower() for item in first}
        groups = skill_rows([item for item in items if item.lower() not in taken], measure_of(ctx), first)
        return {
            "jd_analysis": {
                "company": guess_company(jd),
                "target_role": target,  # the posting's own title: the cover letter and History name it
                "general_role": general,
                "seniority": seniority,
                "domain": industry or "General",  # the post's industry, as the specialties and the summary name it
                "must_have_skills": must[:6],  # what it shows in the summary or a bullet, as a real model does
                # the post's own nice-to-haves first, then the keywords it shows less
                "nice_to_have_skills": [*optional, *(term for term in written_in
                                                     if term not in must[:6])][:max(4, len(optional))],
                "keywords": keywords,
            },
            # none for every new run (run_tailor sends "certifications_section" False since layout 3: every
            # certification the person saved is printed): a real model then lists only the job post's own
            # certifications, which are never printed and only keep their names out of the resume. The picks below
            # are what a run made before with Settings > Certifications section on was given
            "certifications": (demo_certifications(jd, ctx.get("profile", {}).get("certifications", []) or [])
                               if ctx.get("certifications_section", True) else []),
            "career_plan": [  # recent jobs show more of the JD, with more scope
                {"company_index": i, "product": "", "focus": k[: max(2, 6 - 2 * i)],  # it knows no companies
                 "scope": SCOPES[max(0, len(SCOPES) - 2 - i)]}
                for i in range(len(companies))
            ],
            "sections": {
                # the most recent title, word for word (Plan B: the post's role)
                "headline": role if plan_b else titles[0] if titles else general,
                "specialties": demo_specialties(must, industry, role if plan_b else titles[0] if titles else general),
                "summary": summary,
                "skills": groups,
                "experience": experience,
            },
        }

    @staticmethod
    def _summary(title: str, k: list[str], companies: list[dict], current: int,
                 made: dict[tuple[int, int], tuple[str, str, dict]], estimate: bool, industry: str, paper: str,
                 language: str | None, bullets: str, full: bool = False,
                 dropped: dict[tuple[int, int], tuple[tuple[str, str], ...]] | None = None) -> Fill:
        """3 sentences of 45-60 words in at most 4 lines on the run's paper (prompt v52), in the past tense with no
        pronouns: (1) the title and the years as the facts give them, building with the post's first two terms, for
        the post's industry; (2) the post's must-haves as hands-on work: the current job's lead result with the post's
        language and two more of its terms (_post_terms), and the figure its bullet gives (SUMMARY_RESULTS in estimate
        mode; under 'No figures', the first clause of the bullet's own words with the same terms, or the whole bullet
        when it names no more); (3) scale and reach: the lead result of the job before, with its size and its figure
        (for one job, the current job's second bullet as that job writes it, with its own figure), then up to 3 more of
        the post's terms the bullets show (SUMMARY_AREAS). While the summary takes more than 4 lines or 60 words, the
        second sentence's size goes first, then a term of the list, then one of the second sentence's, then the third
        sentence's size (under 'No figures', where it has none, the later clauses of its bullet: _first_clause), then
        the list (_first_fitting); in a new run (`full`, prompt v56) the first of these that ends on a full line, as it
        is or with a few words added (a Fill). A lead it quotes, or whose size and result it says, leaves out the
        phrases its fill left out of it (`dropped`: (job, bullet) -> FULL_DROPS pairs, left_out)."""
        years = years_phrase(experience_months([Company.model_validate(c) for c in companies]))
        stay = f"{years} of experience" if years else "hands-on experience"
        who = industry.lower() if industry else "product and operations"
        opening = f"{title} with {stay} building systems with {k[0]} and {k[1]} for {who} organizations."
        if not companies or (current, 0) not in made:
            return Fill(f"{opening} Built {k[2]} automation for recurring work, so the team stopped repeating manual "
                        "steps.")
        dropped = dropped or {}
        _past, _lead, lead_values = made[(current, 0)]
        lang = f" in {language}" if language and language != lead_values["k1"] else ""
        tools = _post_terms(k, f"{opening} {lead_values['k1']} {language or ''}", bullets, 2)
        older = next((index for index in range(current + 1, len(companies)) if (index, 0) in made), None)

        def own_words(key: tuple[int, int], older_form: bool = True) -> str:  # a bullet as the summary quotes it
            past, own, values = made[key]
            return left_out((past if older_form else own).format(**values), dropped.get(key, ())).rstrip(".")

        def hands_on(sized: bool, extra: int) -> str:
            named = f"{lang} with {_listed(tools[:extra])}" if tools[:extra] else lang
            if not estimate:  # the lead bullet's own words, no figure: its first clause with the post's must-haves
                text = own_words((current, 0))
                return f"{_first_clause(text)}{named}." if tools[:extra] else f"{text}."
            size = f" for {lead_values['size']}" if sized else ""
            result = SUMMARY_RESULTS[current % len(SUMMARY_RESULTS)]  # its size and result as the lead bullet says them
            return left_out(result.format(**{**lead_values, "tools": named, "size": size}),
                            dropped.get((current, 0), ())) + "."

        def reach(sized: bool, areas: list[str]) -> str:
            ending = SUMMARY_AREAS.format(areas=_listed(areas)) if areas else ""
            if older is not None:  # the job before: its lead result, with its reach
                _past, _own, values = made[(older, 0)]
                size = f" for {values['size']}" if sized else ""
                said = SUMMARY_RESULTS[older % len(SUMMARY_RESULTS)].format(**{**values, "tools": "", "size": size})
                text = left_out(said, dropped.get((older, 0), ())) if estimate else own_words((older, 0))
            elif (current, 1) in made:  # one job: its second bullet, with the figure the current job gives it
                text = own_words((current, 1), False)
            else:
                return f"Also worked across {_listed(areas)} systems." if areas else ""
            if not estimate and not sized:  # no size to leave out under 'No figures': the bullet's later clauses go
                text = _first_clause(text)
            return f"{text}{ending}."

        areas = _post_terms(k, " ".join((opening, hands_on(True, 2), reach(True, []))), bullets, 3)
        steps = ((True, 2, True, 3), (False, 2, True, 3), (False, 2, True, 2), (False, 1, True, 2),
                 (False, 1, False, 2), (False, 0, False, 2), (False, 0, False, 0))
        return _first_fitting([" ".join(part for part in (opening, hands_on(sized, extra), reach(wide, areas[:most]))
                                        if part) for sized, extra, wide, most in steps], paper, full)

    @staticmethod
    def _summary_b(role: str, k: list[str], companies: list[dict], current: int, experience: list[dict],
                   industry: str, paper: str, area: str = "", full: bool = False, keep: str = "") -> Fill:
        """Plan B's summary (prompt v52), in the past tense with no pronouns: (1) the post's role (the headline) with
        the years and, when the person's own titles show that the post's area started later in the career, the years
        in it (`area`, a figure the facts list: area_years), building with the post's first two terms, for its
        industry; (2) the current job's first bullet, which says its project with the post's terms and the figure the
        demo gives it; (3) the scale: the first clause of the first bullet with a figure from the job after the
        current one on (else the current job's later bullets, else the next job's first bullet), then up to 3 more of
        the post's terms the bullets show (SUMMARY_AREAS). While the summary takes more than 4 lines or 60 words, the
        list goes, a term at a time, then the third sentence becomes the short list alone ('Also worked across ...'),
        and only then is each bullet cut to its first words (_first_fitting): the first bullet stays whole, with its
        figure, as long as it can. In a new run (`full`, prompt v56) the first of these that ends on a full line, as it
        is, with a few words added or with a phrase left out that the person's own text (`keep`) never holds, so the
        bullets that quote it never lose their own words (a Fill, _followed)."""
        years = years_phrase(experience_months([Company.model_validate(c) for c in companies]))
        stay = f"{years} of experience" if years else "hands-on experience"
        who = industry.lower() if industry else "product and operations"
        since = f" and {area}" if area and years else ""
        opening = f"{role} with {stay}{since} building systems with {k[0]} and {k[1]} for {who} organizations."
        own = experience[current]["bullets"] if current < len(experience) else []
        if not own:
            return Fill(f"{opening} Built {k[2]} automation for recurring work, so the team stopped repeating manual "
                        "steps.")

        def clause(bullet: str) -> str:  # its first clause when that gives its figure, else the whole bullet
            text = bullet.strip().rstrip(".")
            head = text.split(", ")[0]
            return head if has_figure(head) or not has_figure(text) else text

        later = [clause(b) for exp in experience[current + 1:] for b in exp["bullets"]] + [clause(b) for b in own[1:]]
        scale = next((text for text in later if has_figure(text)), later[0] if later else "")
        bullets = " ".join(b for exp in experience for b in exp["bullets"])
        first = own[0].strip().rstrip(".")
        areas = _post_terms(k, f"{opening} {first} {scale}", bullets, 3)

        def cut(text: str, words: int) -> str:
            return " ".join(text.split()[:words]).rstrip(",")

        def summary(words: int, most: int, short: bool = False) -> str:
            ending = SUMMARY_AREAS.format(areas=_listed(areas[:most])) if areas[:most] else ""
            third = f"{cut(scale, words)}{ending}." if scale and not short else (
                f"Also worked across {_listed(areas[:most])} systems." if areas[:most] else "")
            return " ".join(part for part in (opening, f"{cut(first, words)}.", third) if part)

        # the first bullet whole, with its figure, and a short third sentence before a bullet is cut to its first words
        return _first_fitting([summary(40, 3), summary(40, 2), summary(40, 0), summary(40, 2, short=True),
                               *(summary(words, 0) for words in (16, 12, 9))], paper, full, keep)

    def _cover_letter(self, ctx: dict) -> dict:
        """The letter the prompt asks for (v48), from what tailor._write_letter gives a demo model: 4 paragraphs of
        280-360 words in plain, confident sentences, with no figure and no fact about the company of its own.
        1. Why the person fits: the role and the company, the post's first need and the job where they do that work
           (with their years as the facts give them, unless the post asks for more), then the resume's result for it.
        2. The post's next two needs, one by one: each named as the post names it ('Your post also asks for RAG.'),
           then its proof from the resume (letter_proofs), said as what was done. A need is one of the post's
           must-haves, then its keywords; never a plain word of the role's own title or of the company's name
           ('Engineer', 'Contoso'), which the demo's own analysis may list.
        3. What the post says the new hire will do, in its own words (posted_work), then two first steps on that work,
           each said as "I will ..." ('First, I will take over the RAG work at Contoso: ...').
        4. An offer to walk the reader through the first result, and thanks."""
        company = ctx.get("company_name") or "your company"
        role = f"The {ctx['target_role']} role" if ctx.get("target_role") else "This role"
        jd = ctx.get("jd") or ""
        # the post's needs in its order; a word of the role's title or the company's name is none, unless it is a skill
        named = re.findall(r"[\w+#]+", f"{ctx.get('target_role') or ''} {ctx.get('company_name') or ''}".lower())
        terms = [term for term in dict.fromkeys([*(ctx.get("must_haves") or []), *(ctx.get("keywords") or []),
                                                 *GENERIC])
                 if term.strip() and (term in VOCAB or term.lower() not in named)]
        jobs = [job for job in ctx.get("jobs") or [] if job.get("bullets")]
        (need, first), *others = letter_proofs(jobs, terms)
        now = next((job for job in jobs if job.get("current")), None)
        latest = now or (jobs[0] if jobs else None)

        years = FACTS_YEARS.search(ctx.get("facts") or "")
        asked = asked_years(jd)
        behind = (f", with {years.group(1)}+ years of professional experience behind me"
                  if years and int(years.group(1)) >= asked else "")
        title = ctx.get("headline") or ctx.get("target_role") or ""
        work = ((("I do today" if now else "I did most recently") + (f" as {title}" if title else "")
                 + f" at {latest['company']}") if latest else "I have done in my recent jobs")
        opening = [_stop(f"{role} at {company} is built around {need}, and that is the work {work}{behind}")]
        sums_up = []  # (paragraph, sentence): what a letter that is too long leaves out, in this order
        if first:
            opening += [_did("There" if first[0] == latest["company"] else f"At {first[0]}", first[1]),
                        "It is the result that matters most for this job, because your post asks for the same work."]
            sums_up.append((opening, opening[-1]))
        else:
            opening.append("My resume shows that work job by job, with the tools I used and what changed.")

        proved = [(term, found) for term, found in others if found]
        if proved:
            (second, (employer, done)), *more = proved
            proofs = [f"Your post also asks for {second}.", _did(f"At {employer}", done)]
            for third, (other, done) in more:
                again = "in the same job" if other == employer else f"at {other}"
                proofs.append(f"It asks for {third} as well, and " + _did(again, done))
            proofs += [f"It asks for {term} as well, and my resume shows where I have done that work."
                       for term, found in others if not found]
            proofs.append("Each of these results is on my resume, with the tools I used and what changed.")
            sums_up.insert(0, (proofs, proofs[-1]))
        else:
            proofs = [f"Your post also asks for {others[0][0]} and {others[1][0]}.",
                      "My resume shows where I have done both, with the tools I used and what changed."]

        posted = posted_work(jd)
        start = (f"Your post says the new hire will {posted[0]} {posted[1]}, and that is where I will start."
                 if posted else "")
        if not start or not _reads_plain(start, terms):  # a post's buzzword is never said back
            start = "In this role I will start with the work your post describes."
        plan = [start,
                (f"First, I will take over the {need} work at {company}: I will learn how it runs today, find what "
                 "fails most often and fix that first."),
                (f"Second, I will bring my {others[0][0]} experience to the same work, with tests on every change and "
                 "a clear owner for each failure, so problems show up in review and not in production."),
                "Both are work I have done before, so I can start on them in my first weeks."]
        sums_up.append((plan, plan[-1]))
        walk = f"the {need} work at {first[0]}" if first else f"my {need} work"
        close = [_stop(f"I can walk you through {walk} and what I will do first at {company}"),
                 "Thank you for your time."]

        paragraphs = [opening, proofs, plan, close]

        def words() -> int:
            return sum(len(sentence.split()) for paragraph in paragraphs for sentence in paragraph)

        for sentence in LETTER_MORE:
            if words() >= LETTER_AIM:
                break
            plan.append(sentence)
        for paragraph, sentence in sums_up:
            if words() > LETTER_MOST:
                paragraph.remove(sentence)
        return {"greeting": f"Dear {ctx.get('hiring_manager') or 'Hiring Manager'},",
                "paragraphs": [" ".join(paragraph) for paragraph in paragraphs], "closing": "Sincerely,"}
