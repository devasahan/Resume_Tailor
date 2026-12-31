"""FastAPI app: JSON API + server-rendered pages, behind a login.

Two roles. A user uploads resumes, tailors them and downloads the PDFs; every resume and run is visible only
to its owner. The admin (the ADMIN_EMAIL account from .env) also has History (every download), Users (approve
sign-ups) and Settings. New sign-ups wait until the admin approves them.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
import secrets
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote, urlsplit

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.routing import Mount

from . import auth, config, timing
from .llm.base import CostCapError, LLMError
from .llm.registry import ModelSpec, Registry
from .llm.router import Router
from .parsing.certificates import (
    MAX_CERTIFICATE_FILES,
    file_label,
    read_certificate_files,
)
from .parsing.design import read_design
from .parsing.heuristic import MAX_OWN_CERTIFICATIONS, read_certification_list
from .parsing.job_post import missing_fields, read_job_facts
from .parsing.resume_parser import (
    JOBS_BOX_CHECK,
    MAX_BYTES,
    bullet_cut_notes,
    extract_text,
    parse_resume,
    profile_warnings,
    read_resume,
)
from .pipeline import validate
from .pipeline.facts import is_expired, parse_point
from .pipeline.fit import saved_resume_pdf, saved_style
from .pipeline.generate import GenerationFailed
from .pipeline.job_facts import fill_job_facts, fill_model
from .pipeline.page_fit import pages_word, refitted_notes
from .pipeline.pick_resume import Candidate, candidate_names, only_one, pick_resume
from .pipeline.tailor import (
    analysis_terms,
    check_lists,
    fit_report,
    refit,
    run_checks,
    run_tailor,
    write_cover_letter,
)
from .prompts import METRICS_MODES
from .prompts import read_all as read_prompt_files
from .render.docx import cover_docx, resume_docx
from .render.pdf import (
    cover_pdf,
    degree_holds,
    document_language,
    document_name,
    email_link,
    forget_resume_pdfs,
    person_name,
    recent_resume_pdf,
    remember_resume_pdf,
    render_resume_pdf,
    web_link,
)
from .schemas import (
    EMAIL_RE,
    LIST_MARK,
    MAX_BULLET_CHARS,
    MAX_CERTIFICATIONS,
    MAX_JOB_ABOUT_CHARS,
    MAX_JOB_BULLETS,
    MAX_JOB_TITLE_CHARS,
    MAX_PROJECT_CHARS,
    PLAN_B_NOTE,
    Certification,
    Company,
    Education,
    ExperienceOut,
    FitStyle,
    JobFacts,
    Profile,
    Resume,
    ResumeExperience,
    SkillGroup,
    SourceDesign,
    TailoredSections,
    TailorOutput,
    TailorResult,
    most_certifications,
    plan_b_ready,
)
from .storage.db import Database

WEB = Path(__file__).parent / "web"


def asset_version(folder: Path) -> str:
    """A fingerprint of the script and style files. Pages ask for /static/app.js?v=<it>, so after an update every
    browser loads the new files instead of an old cached copy (an old app.js with a new page breaks the buttons)."""
    digest = hashlib.sha256()
    for name in ("app.js", "style.css"):
        digest.update((folder / name).read_bytes())
    return digest.hexdigest()[:12]


KNOWN_REGIONS = ["US", "EU", "SG", "CN", "UNKNOWN", "DEMO"]
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


# ------------------------------------------------------------------ request bodies
class JobFactsRequest(BaseModel):
    jd: str = Field(min_length=40, max_length=20000)
    fill: bool = False  # also ask the AI for the fields the rules did not find


FACTS_CACHE_SIZE = 200  # the AI's answers kept by job-post text, so pasting the same post again costs nothing
FACT_FIELDS = ("company", "work_mode", "salary")
FILL_FAILED = "The AI could not look for the rest this time."
FILL_SLOW = "The AI took too long to look for the rest."

# The contact's links: the Profile page's Links box edits them and the Tailor page's tick boxes choose which ones a
# resume prints (every account's, on its own resumes), by these names, in the order they are printed
LINK_KINDS = ("linkedin", "github", "website")
LINK_NAMES = {"linkedin": "LinkedIn", "github": "GitHub", "website": "Website"}
MAX_LINK_CHARS = 300  # one link typed in the Links box (the page checks the same), or after a certification
# What the Profile page's Certifications box says of a certification's link it cannot keep (api_resume_certifications)
CERT_LINK_RULE = ("This link cannot be opened: {link}. Put the whole web address with no spaces, like "
                  "https://www.credly.com/badges/..., or take the link out.")
CERT_LINK_LONG = "A certification's link has {count:,} characters: a link can have up to {most}."

# The Profile page's Contact box (every account's): the phone, the email and the town that every new resume and cover
# letter prints at the top, each at most this long (the page checks the same)
CONTACT_FIELDS = {"phone": "Phone", "email": "Email", "location": "Town"}
MAX_PHONE_CHARS, MAX_EMAIL_CHARS, MAX_TOWN_CHARS = 40, 254, 80
PHONE_TYPED = re.compile(r"(?P<number>\+?[0-9().\- ]+)(?: ?(?:ext\.?|x) ?[0-9]{1,6})?", re.IGNORECASE)  # + an extension


class TailorRequest(BaseModel):
    jd: str = Field(min_length=40, max_length=20000)
    profile_id: int | None = None  # which uploaded resume; None = the newest one (ignored with auto_pick)
    hints: str = Field(default="", max_length=4000)
    model: str | None = None  # None = the resume model chosen in Settings
    compare: bool = False  # True: no fallback, no per-task cover-letter model (each model stands on its own)
    cover_letter: bool = False
    company_name: str = Field(default="", max_length=120)
    hiring_manager: str = Field(default="", max_length=120)
    spelling: Literal["us", "eu"] = "us"  # the US style / EU style (British spelling) buttons
    # The Plan A / Plan B switch: Plan B keeps each job's title and builds its bullets from the job's own (it needs a
    # resume whose titles and bullets were kept: plan_b_ready). The page sends it only for Plan B.
    plan: Literal["A", "B"] = "A"
    job_link: str = Field(default="", max_length=2 * 2000)  # the job post's address (checked_job_link); optional here
    # The Tailor page's tick boxes (every account's): the saved links the resume and its letter print, the others are
    # left off (chosen_links). None: every saved link, as before.
    links: list[Literal["linkedin", "github", "website"]] | None = Field(default=None, max_length=len(LINK_KINDS))
    # The Tailor page's "Automatic" choice (Item 21): the AI picks the best of the account's resumes that are ready for
    # Plan B (app/pipeline/pick_resume.py) and that one is tailored with Plan B. It needs plan "B"; profile_id is
    # ignored.
    auto_pick: bool = False


# What POST /api/tailor says to an automatic pick (TailorRequest.auto_pick) it cannot start
AUTO_PICK_PLAN = "The automatic pick works with Plan B only."
NO_READY_RESUME = "None of your resumes is ready for Plan B. Upload them again."


class EditRequest(BaseModel):
    headline: str
    # the specialties after the headline on the line under the name ('LLM Agents & RAG'); None keeps the run's
    specialties: list[str] | None = None
    summary: str
    skills: list[SkillGroup]
    experience: list[ExperienceOut]
    cover_greeting: str | None = None
    cover_paragraphs: list[str] | None = None
    cover_closing: str | None = None


class CertificationList(BaseModel):
    text: str = Field(max_length=20000)  # one certification per line, as pasted on the Profile page
    # The list the page showed when it was opened: if it changed since (another tab), nothing is saved
    loaded: list[Certification] | None = Field(default=None, max_length=500)


class ProjectNotes(BaseModel):
    # one text per employer, in the order the Profile page showed them, and their names then: a changed list (the
    # resume uploaded again in another tab) is refused, never saved against the wrong employer
    projects: list[Annotated[str, Field(max_length=MAX_PROJECT_CHARS)]] = Field(max_length=100)
    names: list[str] = Field(max_length=100)


class JobList(BaseModel):
    # each employer's title and bullets (one text per employer, a bullet per line), in the order the Profile page's
    # Jobs box showed them, and their names then: a changed list (the resume uploaded again in another tab) is
    # refused, never saved against the wrong employer. The limits (MAX_JOB_TITLE_CHARS, ...) are checked by the route,
    # with a plain message; these only stop a huge body.
    titles: list[Annotated[str, Field(max_length=4 * MAX_JOB_TITLE_CHARS)]] = Field(max_length=100)
    bullets: list[Annotated[str, Field(max_length=4 * MAX_JOB_BULLETS * MAX_BULLET_CHARS)]] = Field(max_length=100)
    names: list[str] = Field(max_length=100)
    # each employer's company line (Company.about), one text per employer; None (a page opened before the company
    # line) keeps the saved ones
    abouts: list[Annotated[str, Field(max_length=4 * MAX_JOB_ABOUT_CHARS)]] | None = Field(None, max_length=100)


# What the upload readers store and the Profile page's Education box saves (the page checks the same): the schools an
# upload keeps, and the characters of a school and of each other box
MAX_EDUCATION = 50
MAX_SCHOOL_CHARS, MAX_EDUCATION_CHARS = 500, 300
EDUCATION_KEYS = ("school", "degree", "field", "location", "start", "end")  # what the Education box edits


class EducationEntry(BaseModel):
    """One school as the Profile page's Education box edits it: the degree as on the diploma ("B.S."), its field, the
    school, its town ("St. Louis, MO") and the dates."""
    school: str = Field(max_length=MAX_SCHOOL_CHARS)
    degree: str = Field("", max_length=MAX_EDUCATION_CHARS)
    field: str = Field("", max_length=MAX_EDUCATION_CHARS)
    location: str = Field("", max_length=MAX_EDUCATION_CHARS)
    start: str = Field("", max_length=MAX_EDUCATION_CHARS)
    end: str = Field("", max_length=MAX_EDUCATION_CHARS)


class EducationList(BaseModel):
    # the entries as typed, in the order the Profile page showed them, and each one as the page loaded it: if any of
    # it changed since (another tab saved it), nothing is saved, so a stale tab never undoes another tab's save
    entries: list[EducationEntry] = Field(max_length=MAX_EDUCATION)
    loaded: list[Education] = Field(max_length=MAX_EDUCATION)


class SavedLinks(BaseModel):
    linkedin: str = ""
    github: str = ""
    website: str = ""


class LinkList(BaseModel):
    # each link as typed in the Profile page's Links box ("" clears it; checked_link), and all three as the page loaded
    # them: if any changed since (another tab saved them), nothing is saved, so a stale tab never undoes another's save
    linkedin: str = Field("", max_length=2 * MAX_LINK_CHARS)
    github: str = Field("", max_length=2 * MAX_LINK_CHARS)
    website: str = Field("", max_length=2 * MAX_LINK_CHARS)
    loaded: SavedLinks


class SavedContact(BaseModel):
    phone: str = ""
    email: str = ""
    location: str = ""


class ContactBox(BaseModel):
    # each field as typed in the Profile page's Contact box ("" clears it; checked_contact), and all three as the page
    # loaded them: if any changed since (another tab saved them), nothing is saved
    phone: str = Field("", max_length=1000)
    email: str = Field("", max_length=1000)
    location: str = Field("", max_length=1000)
    loaded: SavedContact


class StaleList(Exception):
    """The saved list changed after the page was opened."""


class CertificationTicks(BaseModel):
    # one "I have it" tick per row of a run made before layout 3, in its rows' order (a new run has none)
    have: list[bool] = Field(max_length=MAX_CERTIFICATIONS)


class CoverRequest(BaseModel):
    # Only needed for runs saved before job descriptions were kept with the run.
    jd: str = Field(default="", max_length=20000)
    job_link: str = Field(default="", max_length=2 * 2000)  # a corrected link for the run's History; "" keeps its own


class CheckRequest(BaseModel):
    models: list[str]


class KeyRequest(BaseModel):
    value: str = Field(max_length=600)


# An API key as one .env line: letters, digits and . _ - + / = : only (no spaces, quotes, '#' or line breaks)
KEY_VALUE = re.compile(r"[A-Za-z0-9._\-+/=:]{8,512}")


def key_names(registry: Registry) -> list[str]:
    """The key variables the models need, in models.yaml order."""
    return list(dict.fromkeys(spec.key_env for spec in registry.all() if spec.key_env))


def keys_view(registry: Registry) -> list[dict]:
    """For the Settings page: each key variable, the models it opens, and whether it is set. Never the key itself,
    only its hint (the provider's marker and its last 4 characters)."""
    return [{"name": name, "models": [spec.label for spec in registry.all() if spec.key_env == name],
             "set": bool(config.key_hint(name)), "hint": config.key_hint(name),
             "in_env_file": name in config.FROM_DOTENV} for name in key_names(registry)]


class LoginRequest(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(max_length=1000)
    next: str = Field(default="", max_length=500)


class SignupRequest(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(max_length=1000)
    confirm: str = Field(max_length=1000)


class PasswordChange(BaseModel):
    current: str = Field(max_length=1000)
    new: str = Field(max_length=1000)


PUBLIC_PATHS = {"/login", "/signup", "/api/login", "/api/signup", "/api/logout"}
LIMIT_MESSAGE = "Today's limit for this site has been reached. Try again tomorrow."
BUSY_MESSAGE = "The service is busy or unavailable right now. Try again in a few minutes."
_TECHNICAL = (
    "api key", "settings", ".env", "model", "provider", "region", "http ", "quota", "rate limit", "token",
    "json", "invalid structure", "empty answer", "response shape", "declined", "unexpected error", "network",
)


# Tailoring can take minutes when a model is slow or busy, longer than hosting proxies wait for an answer
# (PythonAnywhere then shows "Gateway Time-out"). So a request waits at most JOB_WAIT_SECONDS; slower work goes on
# in the background and the page asks GET /api/jobs/{id} every few seconds until it ends. While it runs, the job
# writes a heartbeat; a restart (Reload) ends the process without warning, and the missing heartbeat tells the page.
JOB_WAIT_SECONDS = 20.0
# On PythonAnywhere work done while no request is open runs slowly or not at all: the Web-tab server (uWSGI) has no
# thread support, and on the uvicorn site the log showed steps after the first 20 s taking 3-4 times longer. A check on
# a running job therefore waits up to this long for it to end, so the job runs while a request is open. Under the
# POST's 20 s, so no proxy times out.
JOB_POLL_WAIT_SECONDS = 15.0
JOB_BEAT_SECONDS = 15.0
JOB_LOST_SECONDS = 90.0  # no heartbeat for this long: the process that ran the job is gone
JOB_LOST = "The server restarted before this finished. Try again."


class JobFailed(Exception):
    """Background work that ended without a result. The message is the admin's; users see failure_message."""


class PlainError(HTTPException):
    """A message the app wrote itself and that is fine for every user as it is, even when it contains their own
    text (a file name): the error handler never rewrites it."""


def failure_message(text: str) -> str:
    """A failed model call as a user sees it: the daily limit, or a plain 'try again'. Never the model, the
    provider, the fallback chain or what the model answered."""
    return LIMIT_MESSAGE if "cost cap" in text.lower() else BUSY_MESSAGE


def public_error(text: str, names: frozenset[str] = frozenset()) -> str:
    """What a user (not the admin) is told for a refused request: no model names, key hints or Settings advice."""
    low = text.lower()
    if "cost cap" in low:
        return LIMIT_MESSAGE
    if any(word in low for word in _TECHNICAL) or any(name in low for name in names):
        return BUSY_MESSAGE
    return text


def public_run(result: TailorResult) -> dict:
    """A run as a user sees it: only what the Tailor page needs (no models, costs, notes or attempts). `check`: the
    Check before you send list (prompt v54: what the job asks for that the resume does not show, tailor.check_lists;
    since prompt v55 nothing of what was added to match it), never anything else of the run's notes. `auto_pick`: the
    resume the Automatic choice picked, why and every candidate's score (no model name); None for a resume picked by
    hand."""
    return {
        "run_id": result.run_id, "status": result.status, "error": failure_message(result.error) if result.error else "",
        "pages": result.pages, "fits": result.fits, "coverage": result.coverage.model_dump(),
        "cover_letter": result.cover_letter.model_dump() if result.cover_letter else None,
        "created_at": result.created_at, "spelling": result.spelling or "us", "plan": result.plan,
        "auto_pick": result.auto_pick.model_dump() if result.auto_pick else None,
        "certifications": [row.model_dump() for row in result.certifications], "check": check_lists(result),
    }


def safe_next(target: str | None) -> str:
    """A local path to go to after login, or ''. Never another site ('//evil.example', 'https://...')."""
    target = (target or "").strip()
    if not target.startswith("/") or target.startswith(("//", "/\\")) or "\\" in target:
        return ""
    parts = urlsplit(target)
    if parts.scheme or parts.netloc or target.startswith(("/api/", "/static/", "/login", "/signup")):
        return ""
    return target


MAX_JOB_LINK = 2000
JOB_LINK_RULE = ("The job link must be the web address of the job post, starting with https:// (or http://), with no "
                 f"spaces, up to {MAX_JOB_LINK:,} characters. Copy it from the address bar of the job post's page.")


def checked_job_link(text: str) -> str:
    """The job post's link as it is kept: trimmed, with https:// added when it has no scheme ('www.example.com/jobs/1')
    and its scheme in small letters; '' when empty. Anything but an http or https address with a host name (a dot in
    it) is refused (PlainError 422, JOB_LINK_RULE), because History shows it as a link: 'javascript:' and the like are
    never stored. Spaces, backslashes and control or invisible characters are refused first, since a browser drops
    some of them while it reads an address ('java', a tab, then 'script:' is javascript: to a browser)."""
    link = text.strip()
    if not link:
        return ""
    if len(link) > MAX_JOB_LINK or any(ch in " \\" or not ch.isprintable() for ch in link):
        raise PlainError(422, JOB_LINK_RULE)
    if ":" not in link.split("/", 1)[0]:  # no scheme: 'www.example.com/jobs/1', 'jobs.example.com/1'
        link = "https://" + link
    if not re.match(r"https?://", link, re.IGNORECASE):  # javascript:, data:, file:, ftp:, mailto:, 'https:host'
        raise PlainError(422, JOB_LINK_RULE)
    try:
        parts = urlsplit(link)
        _ = parts.port  # a port that is no number, or out of range
    except ValueError:
        raise PlainError(422, JOB_LINK_RULE) from None
    if "." not in (parts.hostname or ""):
        raise PlainError(422, JOB_LINK_RULE)
    return parts.scheme + link[len(parts.scheme):]


LINK_RULES = {  # what the Links box says of a value that is no address of its site
    "linkedin": "The LinkedIn box needs your LinkedIn address, like linkedin.com/in/your-name.",
    "github": "The GitHub box needs your GitHub address, like github.com/your-name.",
    "website": "The Website box needs the address of your own site, like your-name.dev.",
}
OTHER_SITE = ("The Website box is for another site of yours, like a portfolio: put your {name} address in the {name} "
              "box.")


def checked_link(kind: str, text: str) -> str:
    """A link typed in the Profile page's Links box ('linkedin', 'github' or 'website'), as it is kept: trimmed, as
    typed; "" when empty. Refused in plain words (PlainError 422): anything longer than MAX_LINK_CHARS, anything the
    files could not link (pdf.web_link: another scheme such as javascript:, spaces, quotes, angle brackets, no host name
    with a dot), and an address on another box's site. LinkedIn's is a page on linkedin.com (with or without www. or a
    country: 'uk.linkedin.com/in/taylorquinn'), GitHub's a page on github.com or gitlab.com ('github.com/taylorquinn'),
    and the website any other site ('taylorquinn.dev', 'taylorquinn.github.io')."""
    value = text.strip()
    if not value:
        return ""
    name = LINK_NAMES[kind]
    if len(value) > MAX_LINK_CHARS:
        raise PlainError(422, f"The {name} box has {len(value):,} characters: a link can have up to {MAX_LINK_CHARS}.")
    target = web_link(value)
    parts = urlsplit(target) if target else None
    host = (parts.hostname or "").removeprefix("www.") if parts else ""
    page = bool(parts and parts.path.strip("/"))  # a page of the site, not its home page ('github.com/' is none)
    on_linkedin = host == "linkedin.com" or host.endswith(".linkedin.com")
    on_code_site = host in ("github.com", "gitlab.com")
    if kind == "website" and on_linkedin:
        raise PlainError(422, OTHER_SITE.format(name="LinkedIn"))
    if kind == "website" and on_code_site:
        raise PlainError(422, OTHER_SITE.format(name="GitHub"))
    wanted = {"linkedin": on_linkedin and page, "github": on_code_site and page, "website": bool(target)}[kind]
    if not wanted:
        raise PlainError(422, LINK_RULES[kind])
    return value


def checked_contact(phone: str, email: str, town: str) -> dict[str, str]:
    """The Contact box's three fields as they are kept: trimmed, with single spaces; "" when empty. Refused in plain
    words (PlainError 422): a field longer than its limit, a hidden character (one that is not printed), a phone
    without 7 digits or with other signs than + ( ) - . and 'ext' or 'x', and an email the files could not link
    (pdf.email_link, as the upload reader reads one)."""
    values = {"phone": " ".join(phone.split()), "email": email.strip(), "location": " ".join(town.split())}
    limits = {"phone": (MAX_PHONE_CHARS, "a phone number"), "email": (MAX_EMAIL_CHARS, "an email"),
              "location": (MAX_TOWN_CHARS, "a town")}
    for key, value in values.items():
        most, what = limits[key]
        if len(value) > most:
            box = CONTACT_FIELDS[key].lower()
            raise PlainError(422, f"The {box} box has {len(value):,} characters: {what} can have up to {most}.")
    if not values["location"].isprintable():
        raise PlainError(422, "The town box has a hidden character. Type it again without it.")
    phone = PHONE_TYPED.fullmatch(values["phone"])  # 7 digits at least, the extension not counted
    if values["phone"] and not (phone and sum(ch.isdigit() for ch in phone["number"]) >= 7):
        raise PlainError(422, "The phone box needs a phone number, like (555) 123-4567.")
    email = values["email"]
    if email and not (email.isprintable() and EMAIL_RE.fullmatch(email) and email_link(email)):
        raise PlainError(422, "The email box needs an email address, like name@example.com.")
    return values


def profile_problem(profile: Profile) -> str | None:
    """Why a profile cannot be used for tailoring, or None."""
    if not profile.name.strip():
        return "your name"
    if not profile.companies or any(not c.name.strip() for c in profile.companies):
        return "any employer"
    return None


KEPT_NOTES = "Project notes kept from your earlier upload for: "  # an upload note every user sees


def _same_name(name: str) -> str:
    return " ".join(name.lower().split())


def _paired(new: list[Company], old: list[Company]) -> list[tuple[Company, Company]]:
    """Employers of the same name in a new and an earlier upload, in pairs: those with the same start date first (a
    promotion listed as two jobs keeps each job's notes), then the rest in their order. Each one pairs once at most."""
    def start(company: Company) -> tuple[int, int] | str:
        return parse_point(company.start, is_end=False) or _same_name(company.start)

    pairs, left = [], list(old)
    for company in new:
        match = next((o for o in left if start(o) == start(company)), None)
        if match is not None:
            pairs.append((company, match))
            left.remove(match)
    rest = [company for company in new if all(company is not pair[0] for pair in pairs)]
    return pairs + list(zip(rest, left))


def _carry(profile: Profile, earlier: list[Profile], take: Callable[[Company, Company], bool]) -> list[str]:
    """For each employer of a resume uploaded again (the name, whatever its case and spacing), `take(new, old)` moves
    what the person kept from the newest earlier upload of the same person (the same name) that lists it, so what
    was cleared there stays cleared, and another person's resume never gets it. Returns the names of the employers
    `take` gave something."""
    person = _same_name(profile.name)
    mine = [old for old in earlier if _same_name(old.name) == person]  # newest first
    kept: list[str] = []
    for name in dict.fromkeys(_same_name(company.name) for company in profile.companies):
        source = next((old for old in mine if any(_same_name(c.name) == name for c in old.companies)), None)
        if source is None:
            continue
        for company, old in _paired([c for c in profile.companies if _same_name(c.name) == name],
                                    [c for c in source.companies if _same_name(c.name) == name]):
            if take(company, old):
                kept.append(company.name)
    return list(dict.fromkeys(kept))


def carry_project_notes(profile: Profile, earlier: list[Profile]) -> list[str]:
    """A resume uploaded again keeps the project notes typed on the Profile page (see _carry). Returns the names of
    the employers given notes."""
    def take(company: Company, old: Company) -> bool:
        if old.projects.strip() and not company.projects.strip():
            company.projects = old.projects
            return True
        return False

    return _carry(profile, earlier, take)


KEPT_JOBS = "Job titles and bullets kept from your earlier upload for: "  # an upload note every user sees
# an upload note every user sees: the new file reads differently, so its titles and bullets replace typed ones
NEW_JOBS = "Your new file changed the job titles or bullets you typed for: "


def carry_jobs(profile: Profile, earlier: list[Profile], replaced: list[str] | None = None) -> list[str]:
    """A resume uploaded again keeps each job's title and bullets from the earlier upload (typed in the Jobs box, or
    read then; see _carry). Where the new file reads them as the earlier upload did (Company.read_title and
    read_bullets: the same file), what the person typed in the Jobs box stays, both of them. Otherwise the new file's
    own win, and the earlier ones are kept only where it has none, the title and the bullets each on its own; an
    employer whose typed title or bullets the new file replaces is added to `replaced`. Returns the names of the
    employers given any. The company line (Company.about) is kept the way the title is (carry_about), without a note
    of its own."""
    def take(company: Company, old: Company) -> bool:
        carry_about(company, old)
        return take_job(company, old)

    def take_job(company: Company, old: Company) -> bool:
        if (company.job_title, company.bullets) == (old.read_title, old.read_bullets):  # the same read
            took = (old.job_title, old.bullets) != (company.job_title, company.bullets)
            company.job_title, company.bullets = old.job_title, list(old.bullets)
            return took
        typed = (old.read_title or old.read_bullets) and (old.job_title, old.bullets) != (old.read_title,
                                                                                            old.read_bullets)
        took = False
        if old.job_title and not company.job_title:
            company.job_title, took = old.job_title, True
        if old.bullets and not company.bullets:
            company.bullets, took = list(old.bullets), True
        if typed and replaced is not None and (company.job_title, company.bullets) != (old.job_title, old.bullets):
            replaced.append(company.name)
        return took

    return _carry(profile, earlier, take)


def carry_about(company: Company, old: Company) -> bool:
    """A job's company line (Company.about) on a new upload, as carry_jobs keeps a title: where the new file reads it
    as the earlier upload did (Company.read_about), the one typed in the Jobs box stays; else the new file's own wins,
    and the earlier one is kept only where the new file has none. True when the earlier one was taken."""
    if old.read_about and company.about == old.read_about:  # the same read: what was typed (or cleared) stays
        took = old.about != company.about
        company.about = old.about
        return took
    if not company.about and old.about:
        company.about = old.about
        return True
    return False


def _school_name(name: str) -> str:
    """A school's name to compare two uploads, whatever its case, punctuation, 'The' and '&' or 'and': 'The Fabrikam
    College of Arts & Sciences' and 'Fabrikam College of Arts and Sciences' are one school, 'Fabrikam College' is
    another."""
    words = re.sub(r"[^\w\s]", " ", re.sub(r"[.'’]", "", name.lower().replace("&", " and "))).split()
    return " ".join(word for word in words if word != "the")


_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


def _end_year(edu: Education) -> int | str:
    """When a school ended, to compare two uploads: the year ('May 2014' and '2014' match, so do 'Expected May 2027'
    and 'May 2027'), else the text."""
    point = parse_point(edu.end, is_end=True)
    if point:
        return point[0]
    years = _YEAR.findall(edu.end)
    return int(years[-1]) if years else _same_name(edu.end)


def _degree_name(degree: str) -> str:
    """A degree to compare, whatever its case, spacing and dots: 'B.S.' and 'bs' are the same."""
    return " ".join(degree.lower().replace(".", "").split())


def _other_degree(new: Education, old: Education) -> bool:
    """Two entries of one school that are surely not the same: both end years known and different, or both degrees
    known and different. The same end year at a named school is the same entry, however its degree is written ('B.S.'
    as on the diploma, the file's 'Bachelor of Science'); rows without a school must have the same degree too. A
    degree written with its field ('B.S. Computer Science') is still the 'B.S.'."""
    if new.end.strip() and old.end.strip():
        if _end_year(new) != _end_year(old):
            return True
        if _school_name(new.school):
            return False
    one, two = _degree_name(new.degree), _degree_name(old.degree)
    return bool(one and two) and not (f"{one} ".startswith(f"{two} ") or f"{two} ".startswith(f"{one} "))


def _paired_education(new: list[Education], old: list[Education]) -> list[tuple[Education, Education]]:
    """Entries of one school in a new and an earlier upload, in pairs, in passes over all the new ones: the same end
    year and degree first, then the same end year, then the same degree, then the rest in their order. Two that are
    surely different (_other_degree) never pair (a master's never takes what was typed for the bachelor's). Each one
    pairs once at most."""
    def year(a: Education, b: Education) -> bool:
        return bool(a.end.strip() and b.end.strip()) and _end_year(a) == _end_year(b)

    def degree(a: Education, b: Education) -> bool:
        return bool(a.degree.strip()) and _degree_name(a.degree) == _degree_name(b.degree)

    passes = (lambda a, b: year(a, b) and degree(a, b), year, degree, lambda a, b: True)
    pairs: list[tuple[Education, Education]] = []
    left = list(old)
    for same in passes:
        for edu in new:
            if any(edu is pair[0] for pair in pairs):
                continue
            match = next((o for o in left if same(edu, o) and not _other_degree(edu, o)), None)
            if match is not None:
                pairs.append((edu, match))
                left.remove(match)
    return pairs


def carry_education(profile: Profile, earlier: list[Profile]) -> list[str]:
    """A resume uploaded again keeps what the Profile page's Education box added: for each school (the name, whatever
    its case, punctuation, 'The' and '&' or 'and': _school_name) the new file leaves without a town, degree or field,
    the newest earlier upload of the same person (the same name) that lists the school gives it, entry by entry
    (_paired_education), never to another school. What the new file says wins. The degree and its field go together:
    the field is given only with the degree, or to the same degree, and never to a degree that already names it ('B.S.
    Computer Science'). Returns the schools changed."""
    person = _same_name(profile.name)
    mine = [old for old in earlier if _same_name(old.name) == person]  # newest first
    kept: list[str] = []
    for name in dict.fromkeys(_school_name(edu.school) for edu in profile.education):
        upload = next((old for old in mine if any(_school_name(e.school) == name for e in old.education)), None)
        if upload is None:
            continue
        for edu, source in _paired_education([e for e in profile.education if _school_name(e.school) == name],
                                             [e for e in upload.education if _school_name(e.school) == name]):
            before = (edu.location, edu.degree, edu.field)
            if not edu.location.strip() and source.location.strip():
                edu.location = source.location
            if not edu.degree.strip() or _degree_name(edu.degree) == _degree_name(source.degree):
                if not edu.degree.strip() and source.degree.strip():
                    edu.degree = source.degree
                if not edu.field.strip() and source.field.strip() and not degree_holds(edu.degree, source.field):
                    edu.field = source.field
            if (edu.location, edu.degree, edu.field) != before:
                kept.append(edu.school)
    return list(dict.fromkeys(kept))


KEPT_LINKS = "Links kept from your earlier upload: "  # an upload note, for every account


def carry_links(profile: Profile, earlier: list[Profile]) -> list[str]:
    """A resume uploaded again keeps the links typed in the Profile page's Links box: a LinkedIn, GitHub or website
    address the new file leaves out comes from the newest earlier upload of the same person (the same name), so a link
    cleared there stays cleared, and another person's resume never gets one. What the new file says wins. Returns the
    links given ('GitHub', 'Website')."""
    person = _same_name(profile.name)
    source = next((old for old in earlier if _same_name(old.name) == person), None)  # newest first
    if source is None:
        return []
    kept: list[str] = []
    for kind in LINK_KINDS:
        if not getattr(profile.contact, kind).strip() and getattr(source.contact, kind).strip():
            setattr(profile.contact, kind, getattr(source.contact, kind))
            kept.append(LINK_NAMES[kind])
    return kept


KEPT_CONTACT = "Contact details kept from your earlier upload: "  # an upload note, for every account


def carry_contact(profile: Profile, earlier: list[Profile]) -> list[str]:
    """A resume uploaded again keeps the phone, email and town typed in the Profile page's Contact box, as carry_links
    does the links: a field the new file leaves out comes from the newest earlier upload of the same person, so a
    field cleared there stays cleared, and another person's resume never gets one. What the new file says wins.
    Returns the fields given ('Phone', 'Town')."""
    person = _same_name(profile.name)
    source = next((old for old in earlier if _same_name(old.name) == person), None)  # newest first
    if source is None:
        return []
    kept: list[str] = []
    for key, name in CONTACT_FIELDS.items():
        if not getattr(profile.contact, key).strip() and getattr(source.contact, key).strip():
            setattr(profile.contact, key, getattr(source.contact, key))
            kept.append(name)
    return kept


def chosen_links(profile: Profile, links: list[str]) -> Profile:
    """A copy of the profile whose contact keeps only these links ('github'), the Tailor page's ticks: the others are
    blank, so the page plan, the resume, its letter and their files (PDF and Word) leave them off. The saved resume is
    never changed."""
    chosen = profile.model_copy(deep=True)
    for kind in LINK_KINDS:
        if kind not in links:
            setattr(chosen.contact, kind, "")
    return chosen


def design_note(design: SourceDesign | None) -> str:
    """The one plain line the Profile page shows about the design read from the upload (Plan B prints in it): its font
    and size, its headings, and the look-alike font the PDF uses. Empty when the upload had none (a text file, or one
    saved before the app read designs)."""
    if design is None:
        return ""
    size = f"{design.size:g}"
    look = [word for word, has in (("in capitals", design.heading_caps), ("with a line", design.heading_rule)) if has]
    headings = "headings " + " ".join(look) if look else "plain headings"
    if design.family == design.font:
        files = f"The PDF and the Word file use {design.font}."
    else:
        files = f"The PDF uses {design.family}, a look-alike; the Word file uses {design.font}."
    return f"Your design: {design.font} {size} pt, {headings}. {files}"


def resume_entry(entry: dict, registry: Registry, admin: bool) -> dict:
    """An uploaded resume as the Profile and Tailor pages show it. Users do not see which model read it. `expired`
    names the certifications whose expiry date has passed: they are never printed. `design_note`: the design read from
    the upload, in one plain line (design_note)."""
    method = entry["method"]
    profile: Profile = entry["profile"]
    expired = [cert.name for cert in profile.certifications if is_expired(cert.expires)]
    note = design_note(profile.design)
    if not admin:  # of the upload notes, only what was kept and the Jobs box check: the others name the models
        kept = [note for note in entry["notes"]
                if note.startswith((KEPT_NOTES, KEPT_JOBS, KEPT_CONTACT, KEPT_LINKS)) or note.endswith(JOBS_BOX_CHECK)]
        return {
            "id": entry["id"], "created_at": entry["created_at"], "filename": entry["filename"], "method": "",
            "read_with": "", "profile": profile.model_dump(), "warnings": kept + profile_warnings(profile),
            "expired": expired, "design_note": note,
        }
    if method.startswith("model:"):
        model_id = method.split(":", 1)[1]
        try:
            read_with = registry.get(model_id).label
        except KeyError:
            read_with = model_id
    else:
        read_with = {"rules": "built-in rules", "form": "typed in"}.get(method, "earlier version")
    return {
        "id": entry["id"], "created_at": entry["created_at"], "filename": entry["filename"], "method": method,
        "read_with": read_with, "profile": profile.model_dump(),
        "warnings": entry["notes"] + profile_warnings(profile), "expired": expired, "design_note": note,
    }


UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def cross_site(request: Request) -> bool:
    """True for a state-changing request sent by another website. Browsers label every request with
    Sec-Fetch-Site and send Origin on cross-origin posts; a plain HTML form on any other page (which needs no
    CORS preflight, e.g. a multipart upload) is caught here. Scripts and tests send neither header."""
    site = request.headers.get("sec-fetch-site")
    if site and site not in ("same-origin", "none"):
        return True
    origin = request.headers.get("origin")
    if origin and origin != "null":
        # Behind a proxy (PythonAnywhere) the site's own name may arrive as X-Forwarded-Host. A web page cannot set
        # that header on a request to another site, so accepting it keeps other websites out.
        hosts = {request.headers.get("host", "")} | {h.strip() for h in request.headers.get("x-forwarded-host", "").split(",")}
        return urlsplit(origin).netloc.lower() not in {h.lower() for h in hosts if h}
    return origin == "null"


def forwarded_proto(request: Request) -> str:
    """The scheme the browser used, as the proxy in front of the app reports it ('' when there is no proxy)."""
    return request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()


def show_app_log() -> None:
    """Send the app's own INFO lines (one per model call: how long it took and how many tokens) to stderr, which
    hosts keep as the server log. Called by the server entry points; it does nothing once the 'app' logger has a
    level, so `python -m app` keeps its console quiet unless LOG_LEVEL is info or debug."""
    logger = logging.getLogger("app")
    if logger.level == logging.NOTSET:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)


HTTPS_PROBE = "rt_https"  # a Secure cookie: browsers send it only over https://
log = logging.getLogger("resume_tailor")
timing_log = logging.getLogger(__name__)  # under "app": its INFO lines reach the server log (show_app_log)


def warm_up() -> None:
    """Do the first tailoring's one-time work when the server starts: read the prompt files (kept in memory), and lay
    out a small made-up resume as a PDF, which loads the font and page-layout code and brings the font files into the
    system's file cache (fpdf2 still reads and parses them for every layout; the job lines count those loads). On a
    host's network storage that is slow the first time (PythonAnywhere). Called by the server entry points
    (app/asgi.py, app/wsgi.py); a failure is logged and never keeps the site from starting."""
    began = time.perf_counter()
    try:
        prompt_files = read_prompt_files()
        sample = Resume(
            profile=Profile(name="Sample Person", companies=[Company(name="Sample Company", start="Jan 2020", end="Present")]),
            headline="Software Engineer", summary="Builds reliable web services.",
            skills=[SkillGroup(category="Languages", skills=["Python"])],
            experience=[ResumeExperience(company_index=0, job_title="Software Engineer",
                                         bullets=["Built a sample service used by 1,000 people, cutting load time by 20%."])],
        )
        render_resume_pdf(sample, FitStyle())
    except Exception as exc:
        log.exception("Warm-up failed (%s); the first tailoring will do this work instead", type(exc).__name__)
        return
    timing_log.info("warm-up done in %.1fs (%d prompt files, the font and page layout code)",
                    time.perf_counter() - began, prompt_files)
SLOW_REQUEST_SECONDS = 2.0  # a request this slow is named in the server log, with its time


class SlowRequestLog:
    """Names each request that took SLOW_REQUEST_SECONDS or more in the server log: its method, its route as the app
    declares it (/api/runs/{run_id}/resume.pdf, never the address the browser sent, which could hold anything) and
    its seconds. Job checks (/api/jobs/...) are left out: they wait for the job on purpose."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        began = time.perf_counter()
        try:
            await self.app(scope, receive, send)
        finally:
            took = time.perf_counter() - began
            if took >= SLOW_REQUEST_SECONDS and not scope["path"].startswith("/api/jobs/"):
                timing_log.info("slow request %s %s: %.1fs", scope["method"], route_name(scope), took)


def route_name(scope) -> str:
    """The route a request went to, as the app declares it: FastAPI records the API route it matched; a mounted folder
    (/static) is named by its mount. Otherwise '(no route)': an unknown address, or a login redirect."""
    route = getattr(scope.get("route"), "path", None)
    if route:
        return route
    for mounted in getattr(scope.get("app"), "routes", ()):
        if isinstance(mounted, Mount) and scope["path"].startswith(mounted.path + "/"):
            return mounted.path
    return "(no route)"
_proxy_logged = False


def needs_https_redirect(request: Request) -> bool:
    """FORCE_HTTPS=1: send a plain-http visitor to https://. Some proxies (PythonAnywhere's) report "http" even
    when the browser used https; a Secure cookie in the request proves it was https, because browsers never send
    one over http. So a visitor is redirected at most once, never in a loop."""
    if not config.force_https() or forwarded_proto(request) != "http":
        return False
    return not (request.cookies.get(HTTPS_PROBE) or request.cookies.get(auth.COOKIE))


def log_proxy_headers(request: Request) -> None:
    """Once per process, what the proxy says about the scheme: helps when HTTPS behaves oddly on a host."""
    global _proxy_logged
    if _proxy_logged:
        return
    _proxy_logged = True
    names = ("x-forwarded-proto", "x-forwarded-host", "x-forwarded-ssl", "x-forwarded-port", "x-scheme", "forwarded")
    seen = {n: request.headers.get(n) for n in names if request.headers.get(n)}
    log.warning("FORCE_HTTPS redirect: scheme=%s host=%s proxy headers=%s", request.url.scheme,
                request.headers.get("host", ""), seen)


def current_user(request: Request) -> auth.User:
    user = getattr(request.state, "user", None)
    if user is None:
        raise HTTPException(401, "Please log in.")
    return user


def admin_user(user: auth.User = Depends(current_user)) -> auth.User:
    if not user.is_admin:
        raise HTTPException(403, "Only the admin can do that.")
    return user


def file_part(text: str, limit: int = 50) -> str:
    """'José Álvarez' -> 'Jose_Alvarez' (accents become plain letters, everything else becomes _)."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Za-z0-9]+", "_", ascii_text).strip("_")[:limit].strip("_")


def document_word(result: TailorResult) -> str:
    """What the run calls the document: a CV in EU style (British usage), a resume otherwise."""
    return document_name(result.spelling)


def document_lang(result: TailorResult) -> str:
    """The language the PDF and DOCX files declare: British English for an EU style run."""
    return document_language(result.spelling)


NO_JD = ("No job description was saved with this run. Runs tailored before the app kept the job description "
         "with each run have none.")


def job_names(result: TailorResult) -> tuple[str, str]:
    """A run's company and job title as History records them (the company typed on the Tailor form wins)."""
    analysis = result.analysis
    return result.company_name or (analysis.company if analysis else ""), analysis.target_role if analysis else ""


def jd_text(result: TailorResult) -> str:
    """A run's job description as plain text: a header line (and a 'Job link:' line when the run has one), then the
    text as it was pasted, or NO_JD."""
    company, role = (" ".join(name.split()) or "-" for name in job_names(result))
    link = f"Job link: {result.job_link}\n" if result.job_link else ""
    return f"Company: {company} | Job title: {role}\n{link}\n{result.jd.strip() or NO_JD}\n"


def download_name(result: TailorResult, ext: str, cover: bool = False) -> str:
    """The usual pattern for job applications: the name on the resume, then the document. 'Jordan_Rivera_Resume.pdf'
    and 'Jordan_Rivera_Cover_Letter.pdf'. No company in it, so a file sent to the wrong company does not show it."""
    assert result.resume is not None
    name = file_part(person_name(result.resume.profile.name), 60)
    kind = "Cover_Letter" if cover else document_word(result)
    return f"{name}_{kind}.{ext}" if name else f"{kind}.{ext}"


def model_info(registry: Registry, spec: ModelSpec, allowed_regions: list[str]) -> dict:
    status = registry.status(spec, allowed_regions)
    return {
        "id": spec.id, "label": spec.label, "provider": spec.provider, "model": spec.model,
        "price_in": spec.price_in, "price_out": spec.price_out, "data_region": spec.data_region,
        "verified": spec.verified, "notes": spec.notes, "available": status.available, "reason": status.reason,
        "demo": spec.provider == "fake",
        "key_hint": config.key_hint(spec.key_env) if spec.key_env else "",
        "key_env": spec.key_env,  # the variable's name only, to tell which models share a key
    }


def validate_settings(registry: Registry, values: dict) -> dict:
    out: dict = {}
    for key, value in values.items():
        try:
            if key in ("resume_model", "cover_letter_model", "parser_model"):
                if value in (None, ""):
                    out[key] = None
                elif key == "parser_model" and value == config.RULES_READER:
                    out[key] = value
                else:
                    registry.get(value)
                    out[key] = value
            elif key == "fallback_models":
                for model_id in value:
                    registry.get(model_id)
                out[key] = list(dict.fromkeys(value))
            elif key == "daily_cost_cap_usd":
                cap = float(value)
                if not math.isfinite(cap):
                    raise ValueError("must be a number of dollars")
                out[key] = max(0.0, cap)
            elif key == "allowed_regions":
                bad = set(value) - set(KNOWN_REGIONS)
                if bad:
                    raise ValueError(f"unknown region(s): {', '.join(sorted(bad))}")
                out[key] = list(value)
            elif key == "retention_days":
                out[key] = max(0, min(3650, int(value)))
            elif key == "resume_time_limit_s":
                seconds = float(value)
                if not math.isfinite(seconds) or seconds < 0:
                    raise ValueError("must be 0 (no limit) or a number of seconds")
                out[key] = min(600, math.ceil(seconds))  # 0.5 s is a 1 s limit, never 'no limit'
            elif key == "metrics_mode":
                if value not in METRICS_MODES:
                    raise ValueError(f"metrics_mode must be one of {', '.join(METRICS_MODES)}")
                out[key] = value
            elif key == "paper_size":
                if value not in ("Letter", "A4"):
                    raise ValueError("paper_size must be Letter or A4")
                out[key] = value
            elif key == "certifications_section":
                # the Certifications switch is gone (every saved certification is printed): a Settings page opened
                # before still sends it, whatever its value, so the save works and the key is ignored
                continue
            else:
                raise ValueError(f"unknown setting '{key}'")
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            raise HTTPException(422, f"Invalid value for '{key}': {exc}") from exc
    return out


def create_app(db: Database | None = None, registry: Registry | None = None, router: Router | None = None) -> FastAPI:
    db = db or Database()
    registry = registry or Registry.load()
    router = router or Router(registry, db)
    db.purge(db.get_settings()["retention_days"])
    auth.bootstrap_admin(db)

    model_names = frozenset(n.lower() for spec in registry.all() for n in (spec.id, spec.label, spec.model) if n)
    app = FastAPI(title="Resume Tailor", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.db, app.state.registry, app.state.router = db, registry, router

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        if needs_https_redirect(request):  # FORCE_HTTPS=1 on a server
            log_proxy_headers(request)
            if request.method not in ("GET", "HEAD"):
                return JSONResponse({"detail": "Use the https:// address of this site."}, status_code=403)
            redirect = RedirectResponse(str(request.url.replace(scheme="https")), status_code=307)
            # If the browser was on https already (the proxy's "http" was wrong), it now sends this cookie back
            # and gets the page; over real http the cookie is never sent, so it is redirected as it should be.
            redirect.set_cookie(HTTPS_PROBE, "1", max_age=365 * 86400, path="/", secure=True, httponly=True,
                                samesite="lax")
            return redirect
        if request.method in UNSAFE_METHODS and cross_site(request):
            return JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
        path = request.url.path
        if not path.startswith("/static/") and config.refresh_dotenv():
            router.forget_clients()  # .env changed (a key saved by another worker, or edited by hand)
        if path.startswith("/static/"):
            request.state.user = None
            response = await call_next(request)
        else:
            user = auth.session_user(db, request.cookies.get(auth.COOKIE))
            request.state.user = user
            if user is None and path not in PUBLIC_PATHS:
                if path.startswith("/api/"):
                    response = JSONResponse({"detail": "Please log in."}, status_code=401)
                else:
                    target = safe_next(path + (f"?{request.url.query}" if request.url.query else ""))
                    response = RedirectResponse("/login" + (f"?next={quote(target)}" if target else ""), 303)
            else:
                response = await call_next(request)
            response.headers.setdefault("Cache-Control", "no-store")  # nothing personal stays in a shared browser
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if config.force_https():  # browsers then use https:// for this site by themselves for a year
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
        if response.headers.get("content-type", "").startswith("text/html"):
            response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
            response.headers.setdefault(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                "script-src 'self' 'unsafe-inline'; frame-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'",
            )
        return response

    app.add_middleware(SlowRequestLog)  # added last, so it is the outermost: it times the whole request

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        """Users get plain messages; the admin keeps the technical detail (model, key hint, Settings advice)."""
        user = getattr(request.state, "user", None)
        detail = exc.detail
        if isinstance(detail, str) and not isinstance(exc, PlainError) and not (user and user.is_admin):
            detail = failure_message(detail) if exc.status_code >= 500 else public_error(detail, model_names)
        return JSONResponse({"detail": detail}, status_code=exc.status_code, headers=getattr(exc, "headers", None))

    app.mount("/static", StaticFiles(directory=WEB / "static"), name="static")
    templates = Jinja2Templates(directory=WEB / "templates")
    templates.env.globals["asset_version"] = asset_version(WEB / "static")
    templates.env.globals["local_zone"] = config.LOCAL_ZONE  # History's days are the same days as the cost cap's

    def page(request: Request, name: str, active: str, **ctx):
        user = getattr(request.state, "user", None)
        pending = db.count_users("pending") if user and user.is_admin else 0
        return templates.TemplateResponse(request, name, {"active": active, "user": user, "pending": pending, **ctx})

    def regions() -> list[str]:
        return db.get_settings()["allowed_regions"]

    def load_run(run_id: int, user: auth.User, *, write: bool = False) -> TailorResult:
        """A run its owner may read and change. The admin may read anyone's (History links) but changes only
        their own. Runs saved before accounts existed belong to the admin. Anything else is 'not found'."""
        found = db.get_run_owned(run_id)
        if found is not None:
            owner, result = found
            own = owner == user.id or (owner is None and user.is_admin)
            if own or (user.is_admin and not write):
                return result
        raise HTTPException(404, "Run not found (it may have passed the retention period).")

    def viewed(result: TailorResult, user: auth.User) -> dict:
        """A run as the page gets it: the admin's whole, the others' public_run; for every account with its Check
        before you send list (prompt v54)."""
        return {**result.model_dump(), "check": check_lists(result)} if user.is_admin else public_run(result)

    def job_error(message: str, user: auth.User) -> HTTPException:
        return HTTPException(502, message if user.is_admin else failure_message(message))

    # This process's unfinished jobs. The reference also keeps a task that nobody waits for from being garbage
    # collected. On the Web-tab website (uWSGI without threads) the event loop moves only while a request is served,
    # so a job here is never reported lost for a late heartbeat, and a check on it waits (JOB_POLL_WAIT_SECONDS).
    running: dict[str, asyncio.Task] = {}
    app.state.jobs = running

    def forget(job_id: str, task: asyncio.Task) -> None:
        running.pop(job_id, None)
        if not task.cancelled():
            task.exception()  # retrieved, so asyncio does not warn; run() has recorded it already

    async def answer_soon(user: auth.User, kind: str, work):
        """The run work(steps) makes, if it is ready within JOB_WAIT_SECONDS. Otherwise 202 {"job", "status":
        "running"}: the work goes on, and GET /api/jobs/{job} gives the same answer once it ends. The work marks its
        steps, and the server log gets one line with each step's time and the CPU used (see app/timing.py)."""
        job_id = secrets.token_urlsafe(16)
        db.create_job(job_id, user.id, kind)

        async def beat() -> None:
            while True:
                await asyncio.sleep(JOB_BEAT_SECONDS)
                db.touch_job(job_id)

        async def run() -> TailorResult:
            before, steps = timing.snapshot(), timing.Steps()
            beating = asyncio.create_task(beat())
            try:
                try:
                    result = await work(steps)
                except JobFailed:  # the work ended normally with an error to show: its steps are all marked
                    raise
                except BaseException:
                    steps.mark("until the error")  # from the last step the work finished to where it stopped
                    raise
                finally:  # before the job's own bookkeeping below, so the steps add up to the time logged
                    beating.cancel()
                    timing_log.info("%s job finished in %.1fs: %s", kind, steps.total(), timing.report(steps, before))
            except JobFailed as exc:
                db.finish_job(job_id, run_id=None, error=str(exc))
                raise
            except asyncio.CancelledError:  # Ctrl+C; a host's restart ends the process before this, see beat()
                db.finish_job(job_id, run_id=None, error=JOB_LOST)
                raise
            except Exception as exc:
                log.exception("Background %s failed", kind)
                db.finish_job(job_id, run_id=None, error=f"Unexpected error: {type(exc).__name__}")
                raise
            if not db.finish_job(job_id, run_id=result.run_id) and kind == "tailor" and result.run_id is not None:
                db.delete_run(result.run_id)  # the account (or all data) was deleted meanwhile: keep nothing of it
                forget_resume_pdfs()  # nor the PDF its job kept in memory
            return result

        task = asyncio.create_task(run())
        running[job_id] = task
        task.add_done_callback(lambda done: forget(job_id, done))
        await asyncio.wait({task}, timeout=JOB_WAIT_SECONDS)  # never cancels the task, even if this request ends
        if not task.done():
            return JSONResponse({"job": job_id, "status": "running"}, status_code=202)
        try:
            return viewed(task.result(), user)
        except JobFailed as exc:
            raise job_error(str(exc), user) from None

    def log_download(user: auth.User, run_id: int, result: TailorResult, kind: str, fmt: str, filename: str) -> None:
        company, role = job_names(result)
        db.record_download(
            user_id=user.id, email=user.email, run_id=run_id, kind=kind, format=fmt, filename=filename,
            candidate=result.resume.profile.name if result.resume else "",
            company=company, role=role, job_link=result.job_link, plan=result.plan,
            picked=result.auto_pick.filename if result.auto_pick else "",
            model=result.served_model or result.requested_model,
            cost_usd=result.cost_usd + result.cover_cost_usd,
        )

    def file_response(content: bytes, media_type: str, disposition: str, name: str) -> Response:
        return Response(content, media_type=media_type, headers={
            "Content-Disposition": f'{disposition}; filename="{name}"', "Cache-Control": "private, no-store"})

    # ------------------------------------------------------------------ pages
    @app.get("/")
    def index():
        return RedirectResponse("/tailor")

    @app.get("/login")
    def login_page(request: Request, next: str = ""):
        if request.state.user:
            return RedirectResponse(safe_next(next) or "/tailor", 303)
        return page(request, "login.html", "login", next=safe_next(next),
                    admin_ready=bool(auth.normalize_email(config.admin_credentials()[0])))

    @app.get("/signup")
    def signup_page(request: Request):
        if request.state.user:
            return RedirectResponse("/tailor", 303)
        return page(request, "signup.html", "signup")

    @app.get("/profile")
    def profile_page(request: Request):
        return page(request, "profile.html", "profile")

    @app.get("/tailor")
    def tailor_page(request: Request):
        return page(request, "tailor.html", "tailor")

    @app.get("/account")
    def account_page(request: Request):
        return page(request, "account.html", "account")

    def admin_page(request: Request, name: str, active: str):
        if not request.state.user.is_admin:
            return RedirectResponse("/tailor", 303)
        return page(request, name, active)

    @app.get("/history")
    def history_page(request: Request):
        return admin_page(request, "history.html", "history")

    @app.get("/users")
    def users_page(request: Request):
        return admin_page(request, "users.html", "users")

    @app.get("/settings")
    def settings_page(request: Request):
        return admin_page(request, "settings.html", "settings")

    @app.get("/run/{run_id}")
    def run_page(run_id: int):
        """The Review and edit page was removed: tailoring is final. Old links go to the Tailor page."""
        return RedirectResponse("/tailor")

    # ------------------------------------------------------------------ accounts
    @app.post("/api/signup")
    def api_signup(body: SignupRequest):
        """The same answer for a new or an existing email. Emails are not verified, so while an account still
        waits for approval the newest sign-up's password wins: signing up first with someone else's address
        cannot keep them out (the admin approves the person, not the first request)."""
        email = auth.normalize_email(body.email)
        if not email:
            raise HTTPException(422, "Enter a valid email address.")
        problem = auth.password_problem(body.password)
        if problem:
            raise HTTPException(422, problem)
        if body.password != body.confirm:
            raise HTTPException(422, "The two passwords do not match.")
        if db.count_users("pending") >= auth.MAX_PENDING:
            raise HTTPException(429, "Too many sign-ups are waiting for approval. Try again later.")
        hashed = auth.hash_password(body.password)
        is_admin_address = email == auth.normalize_email(config.admin_credentials()[0])  # never a sign-up
        if not is_admin_address and db.create_user(email, hashed, role="user", status="pending") is None:
            db.renew_pending_password(email, hashed)
        return {"ok": True, "message": "Request received. You can log in as soon as the admin approves your account."}

    @app.post("/api/login")
    def api_login(body: LoginRequest, request: Request):
        user, error = auth.login(db, body.email, body.password)
        if user is None:
            status = 429 if error == auth.LOCKED else 403 if error in (auth.PENDING, auth.DISABLED) else 401
            raise HTTPException(status, error)
        auth.end_session(db, request.cookies.get(auth.COOKIE))  # never keep a session id from before the login
        response = JSONResponse({"ok": True, "next": safe_next(body.next) or "/tailor"})
        response.set_cookie(auth.COOKIE, auth.start_session(db, user.id),
                            **auth.cookie_options(request.headers, request.url.scheme))
        return response

    @app.post("/api/logout")
    def api_logout(request: Request):
        auth.end_session(db, request.cookies.get(auth.COOKIE))
        response = JSONResponse({"ok": True})
        response.delete_cookie(auth.COOKIE, path="/")
        return response

    @app.get("/api/me")
    def api_me(user: auth.User = Depends(current_user)):
        return {"id": user.id, "email": user.email, "role": user.role}

    @app.post("/api/account/password")
    def api_change_password(body: PasswordChange, request: Request, user: auth.User = Depends(current_user)):
        if user.is_admin:
            raise HTTPException(409, "The admin password comes from the .env file: change ADMIN_PASSWORD there and restart.")
        if not auth.claim_attempt(db, user.id):  # the same limit as logging in, so a borrowed session cannot guess
            raise HTTPException(429, auth.LOCKED)
        row = db.get_user(user.id)
        if row is None or not auth.verify_password(body.current, row["password_hash"]):
            raise HTTPException(403, "The current password is not correct.")
        problem = auth.password_problem(body.new)
        if problem:
            raise HTTPException(422, problem)
        db.set_password_hash(user.id, auth.hash_password(body.new))  # ends every session, this one too
        response = JSONResponse({"ok": True})
        response.set_cookie(auth.COOKIE, auth.start_session(db, user.id),
                            **auth.cookie_options(request.headers, request.url.scheme))
        return response

    @app.get("/api/users", dependencies=[Depends(admin_user)])
    def api_users():
        return {"users": db.list_users(), "pending": db.count_users("pending")}

    def change_status(user_id: int, status: str, only_from: str) -> dict:
        if not db.set_user_status(user_id, status, only_from=only_from):
            raise HTTPException(409, "That account cannot be changed this way (it may have changed already).")
        return {"ok": True}

    @app.post("/api/users/{user_id}/approve", dependencies=[Depends(admin_user)])
    def api_approve(user_id: int):
        return change_status(user_id, "active", "pending")

    @app.post("/api/users/{user_id}/disable", dependencies=[Depends(admin_user)])
    def api_disable(user_id: int):
        return change_status(user_id, "disabled", "active")

    @app.post("/api/users/{user_id}/enable", dependencies=[Depends(admin_user)])
    def api_enable(user_id: int):
        return change_status(user_id, "active", "disabled")

    @app.post("/api/users/{user_id}/reset-password", dependencies=[Depends(admin_user)])
    def api_reset_password(user_id: int):
        """A one-time temporary password for the admin to pass on; the user changes it on the Account page."""
        row = db.get_user(user_id)
        if row is None or row["role"] != "user":
            raise HTTPException(404, "Account not found.")
        temporary = auth.temporary_password()
        db.set_password_hash(user_id, auth.hash_password(temporary))
        return {"ok": True, "password": temporary}

    @app.delete("/api/users/{user_id}", dependencies=[Depends(admin_user)])
    def api_delete_user(user_id: int):
        """Reject a sign-up, or remove an account with its resumes and runs (download history stays)."""
        if not db.delete_user(user_id):
            raise HTTPException(404, "Account not found.")
        forget_resume_pdfs()  # the PDFs kept in memory for the latest runs go too (everyone's: only a speed-up)
        return {"deleted": True}

    @app.get("/api/downloads", dependencies=[Depends(admin_user)])
    def api_downloads(user_id: int | None = None, company: str = "", role: str = "", limit: int = 200,
                      lists: int = 0):
        """History: the newest matching downloads (one account; part of the company and of the job title, any case),
        their totals and how many match. lists=1 (the page's first load) adds the filters' choices: the active
        accounts, and the companies and job titles already in History."""
        company, role = company.strip()[:200], role.strip()[:200]
        answer = {
            "downloads": db.list_downloads(user_id=user_id, company=company, role=role, limit=max(1, min(limit, 1000))),
            "totals": db.download_totals(user_id=user_id, company=company, role=role),
            "cost_today": round(db.cost_today(), 4),
        }
        if lists:
            answer.update(accounts=db.download_accounts(), **db.download_names())
        return answer

    # ------------------------------------------------------------------ models + settings (admin)
    @app.get("/api/models", dependencies=[Depends(admin_user)])
    def api_models():
        allowed = regions()
        return {"models": [model_info(registry, s, allowed) for s in registry.all()], "regions": KNOWN_REGIONS}

    def settings_view() -> dict:
        settings = db.get_settings()
        return {
            "settings": settings,
            "resolved": {t: router.default_model(t) for t in ("resume", "cover_letter", "parser")},
            "automatic": {t: router.default_model(t, automatic=True) for t in ("resume", "cover_letter", "parser")},
            "cost_today": round(db.cost_today(), 4),
        }

    @app.get("/api/settings", dependencies=[Depends(admin_user)])
    def api_settings():
        return settings_view()

    @app.put("/api/settings", dependencies=[Depends(admin_user)])
    def api_set_settings(values: dict):
        updated = db.set_settings(validate_settings(registry, values))
        db.purge(updated["retention_days"])
        return settings_view()

    @app.post("/api/models/check", dependencies=[Depends(admin_user)])
    async def api_check(body: CheckRequest):
        """One tiny real call per model (Router.check): verifies the key, the model name and the JSON mode. Costs
        cents."""
        results = []
        for model_id in body.models:
            started = time.perf_counter()
            try:
                result, spec = await router.check(model_id)
                results.append({"id": model_id, "ok": True, "served_model": result.served_model,
                                "ms": int((time.perf_counter() - started) * 1000), "cost_usd": round(spec.cost(result.usage), 6)})
            except LLMError as exc:
                results.append({"id": model_id, "ok": False, "error": str(exc)[:300]})
        return {"results": results}

    # ------------------------------------------------------------------ API keys (admin): kept only in .env
    def known_key(name: str) -> str:
        if name not in key_names(registry):
            raise HTTPException(404, "Unknown key name.")
        return name

    @app.get("/api/keys", dependencies=[Depends(admin_user)])
    def api_keys():
        return {"keys": keys_view(registry)}

    @app.put("/api/keys/{name}", dependencies=[Depends(admin_user)])
    def api_set_key(name: str, body: KeyRequest):
        """Save a pasted API key in .env and use it at once: no restart. The key is never sent back."""
        name, value = known_key(name), body.value.strip()
        if not KEY_VALUE.fullmatch(value):
            raise HTTPException(422, "That does not look like an API key. Paste only the key itself: no spaces, "
                                     "quotes or line breaks.")
        try:
            config.set_env_value(name, value)
        except OSError as error:
            raise HTTPException(500, f"The key could not be saved in .env ({type(error).__name__}).") from None
        router.forget_clients()
        return {"keys": keys_view(registry)}

    @app.delete("/api/keys/{name}", dependencies=[Depends(admin_user)])
    def api_delete_key(name: str):
        """Take a key out of .env; its models stop at once. A key set outside .env is left alone."""
        name = known_key(name)
        if name not in config.FROM_DOTENV:
            if config.key_hint(name):
                raise HTTPException(409, "This key is set as a system environment variable, not in .env: remove it "
                                         "where it was set.")
            return {"keys": keys_view(registry)}
        try:
            config.set_env_value(name, "")
        except OSError as error:
            raise HTTPException(500, f"The key could not be removed from .env ({type(error).__name__}).") from None
        router.forget_clients()
        return {"keys": keys_view(registry)}

    # ------------------------------------------------------------------ profile (older endpoints, admin only)
    @app.post("/api/profile/parse")
    async def api_parse(file: UploadFile = File(...), model: str = Form(""), user: auth.User = Depends(admin_user)):
        data = await file.read(MAX_BYTES + 1)  # never buffer more than the limit
        try:
            text = extract_text(data, file.filename or "")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        model_id = None if model in ("", "rules") else model
        if model_id:
            try:
                router.usable_spec(model_id)
            except LLMError as exc:
                raise HTTPException(422, str(exc)) from exc
        profile, method, warnings = await parse_resume(router, db, text, model_id, user_id=user.id)
        return {"profile": profile.model_dump(), "method": method, "warnings": warnings, "text_chars": len(text)}

    @app.get("/api/profile")
    def api_get_profile(user: auth.User = Depends(admin_user)):
        found = db.latest_profile(user_id=user.id)
        if not found:
            return {"profile": None, "warnings": []}
        profile_id, profile = found
        return {"id": profile_id, "profile": profile.model_dump(), "warnings": profile_warnings(profile)}

    @app.post("/api/profile")
    def api_save_profile(profile: Profile, user: auth.User = Depends(admin_user)):
        profile.name = profile.name.strip()
        if not profile.name:
            raise HTTPException(422, "Name is required.")
        if not profile.companies:
            raise HTTPException(422, "Add at least one employer.")
        if any(not c.name.strip() for c in profile.companies):
            raise HTTPException(422, "Every employer needs a name.")
        profile_id = db.save_profile(profile, user_id=user.id, method="form")
        db.purge(db.get_settings()["retention_days"])
        return {"id": profile_id, "warnings": profile_warnings(profile)}

    # ------------------------------------------------------------------ uploaded resumes (each user's own)
    @app.post("/api/resumes")
    async def api_upload_resume(file: UploadFile = File(...), user: auth.User = Depends(current_user)):
        """Read an uploaded base resume with the Settings reader and save it, with the design read from a PDF or Word
        file (parsing.design: its fonts, sizes, colours, margins and headings, which Plan B prints in). Nothing to
        check or confirm."""
        data = await file.read(MAX_BYTES + 1)  # never buffer more than the limit
        original = Path(file.filename or "resume").name
        suffix = Path(original).suffix[:10]
        filename = original if len(original) <= 120 else Path(original).stem[: 120 - len(suffix)] + suffix
        try:
            text = extract_text(data, original)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        profile, method, notes = await read_resume(router, db, text, router.default_model("parser"), user_id=user.id)
        profile.name = profile.name.strip()
        profile.design = read_design(data, original)  # the file's look, which Plan B prints in; None never fails it
        missing = profile_problem(profile)
        if missing:
            tip = (" Try a PDF or DOCX with selectable text, or a different Base-resume reader in Settings."
                   if method == "rules" and user.is_admin else " Try a PDF or DOCX with selectable text.")
            raise PlainError(422, f"Could not find {missing} in {filename}, so it was not saved.{tip}")
        for company in profile.companies:  # what the file reads, before the Jobs box of an earlier upload
            company.read_title, company.read_bullets = company.job_title, list(company.bullets)
            company.read_about = company.about
        notes += bullet_cut_notes(profile)  # what did not fit
        earlier = [entry["profile"] for entry in db.list_profiles(user_id=user.id)]
        kept = carry_project_notes(profile, earlier)
        replaced: list[str] = []
        jobs = carry_jobs(profile, earlier, replaced)
        profile.education = profile.education[:MAX_EDUCATION]  # as many as the Education box saves
        carry_education(profile, earlier)
        links = carry_links(profile, earlier)  # the Links box is every account's
        contact = carry_contact(profile, earlier)  # the Contact box is every account's
        if kept:
            notes.append(KEPT_NOTES + ", ".join(kept) + ".")
        if jobs:
            notes.append(KEPT_JOBS + ", ".join(jobs) + ".")
        if replaced:
            notes.append(NEW_JOBS + ", ".join(dict.fromkeys(replaced)) + "." + JOBS_BOX_CHECK)
        if contact:
            notes.append(KEPT_CONTACT + ", ".join(contact) + ".")
        if links:
            notes.append(KEPT_LINKS + ", ".join(links) + ".")
        profile_id = db.save_profile(profile, user_id=user.id, filename=filename, method=method, notes=notes)
        db.purge(db.get_settings()["retention_days"])
        entry = db.profile_entry(profile_id, user_id=user.id)
        assert entry is not None
        return {"resume": resume_entry(entry, registry, user.is_admin)}

    @app.get("/api/resumes")
    def api_list_resumes(user: auth.User = Depends(current_user)):
        return {"resumes": [resume_entry(e, registry, user.is_admin) for e in db.list_profiles(user_id=user.id)]}

    @app.put("/api/resumes/{profile_id}/certifications")
    def api_resume_certifications(profile_id: int, body: CertificationList, user: auth.User = Depends(current_user)):
        """The certifications the person has passed, pasted on the Profile page (they replace the saved list). Every
        one that has not expired is printed on each new resume, in this order, without asking. A line may end with the
        link where an employer can check it: it is kept as the certification's link when it is a web address the files
        can open (the Links box's test, pdf.web_link), and a new resume prints an underlined 'Credential' that opens
        it. Any other link is refused in plain words, and nothing is saved."""
        refused: list[str] = []
        certifications = read_certification_list(body.text, refused)
        if refused:
            link = refused[0] if len(refused[0]) <= 80 else refused[0][:77] + "..."
            raise PlainError(422, CERT_LINK_RULE.format(link=link))
        if long := next((cert.url for cert in certifications if len(cert.url) > MAX_LINK_CHARS), ""):
            raise PlainError(422, CERT_LINK_LONG.format(count=len(long), most=MAX_LINK_CHARS))
        if body.text.strip() and not certifications:  # never wipe the saved list by mistake
            raise HTTPException(422, "No certification could be read. Put one per line, for example: Certified "
                                     "Kubernetes Application Developer (CKAD), The Linux Foundation, 2024")
        if len(certifications) > MAX_OWN_CERTIFICATIONS:
            raise HTTPException(422, f"That is {len(certifications)} certifications. Keep the ones you have passed "
                                     f"(at most {MAX_OWN_CERTIFICATIONS}).")

        def replace(profile: Profile) -> None:
            if body.loaded is not None and profile.certifications != body.loaded:
                raise StaleList
            profile.certifications = certifications

        try:
            changed = db.change_profile(profile_id, user_id=user.id, change=replace)
        except StaleList:
            raise HTTPException(409, "This list was changed in another tab. Reload this page and save again.") from None
        if changed is None:
            raise HTTPException(404, "Resume not found.")
        entry = db.profile_entry(profile_id, user_id=user.id)
        assert entry is not None
        return {"resume": resume_entry(entry, registry, user.is_admin)}

    @app.post("/api/resumes/{profile_id}/certifications/read")
    async def api_read_certificates(profile_id: int, user: Annotated[auth.User, Depends(current_user)],
                                    files: Annotated[list[UploadFile] | None, File()] = None,
                                    text: Annotated[str, Form()] = ""):
        """The Profile page's Upload certificates button: certificate files (PDF, Word or TXT with text; at most 10),
        each read by the Base-resume reader in Settings, with the box's text (`text`), so one already in it is not
        added again. Returns the lines to add to the box and a note for each file that gave none
        (app/parsing/certificates.py). Saves nothing: the person checks the box, then clicks Save certifications. Only
        the resume's owner can, and the files are never kept."""
        profile = db.get_profile(profile_id, user_id=user.id)
        if profile is None:  # before anything is read: no one spends on another's resume
            raise HTTPException(404, "Resume not found.")
        if not files:
            raise PlainError(422, "Choose at least one file.")
        uploads: list[tuple[str, bytes | None]] = []
        for index, upload in enumerate(files):
            # never more than the limit of one file in memory, and nothing of a file past the 10th
            data = await upload.read(MAX_BYTES + 1) if index < MAX_CERTIFICATE_FILES else None
            uploads.append((file_label(upload.filename, index), data))
        return await read_certificate_files(router, db, uploads, text, router.default_model("parser"),
                                            user_id=user.id, person=profile.name, admin=user.is_admin)

    @app.put("/api/resumes/{profile_id}/projects")
    def api_resume_projects(profile_id: int, body: ProjectNotes, user: auth.User = Depends(current_user)):
        """Each employer's project notes, typed on the Profile page: the products and projects the person worked on
        there. Tailoring writes that employer's bullets about this work; the notes themselves are never printed."""

        def replace(profile: Profile) -> None:
            if [c.name for c in profile.companies] != body.names or len(body.projects) != len(body.names):
                raise StaleList
            for company, text in zip(profile.companies, body.projects):
                company.projects = text.strip()

        try:
            changed = db.change_profile(profile_id, user_id=user.id, change=replace)
        except StaleList:
            raise HTTPException(409, "The employers of this resume changed in another tab. Reload this page and "
                                     "save again.") from None
        if changed is None:
            raise HTTPException(404, "Resume not found.")
        entry = db.profile_entry(profile_id, user_id=user.id)
        assert entry is not None
        return {"resume": resume_entry(entry, registry, user.is_admin)}

    @app.put("/api/resumes/{profile_id}/jobs")
    def api_resume_jobs(profile_id: int, body: JobList, user: Annotated[auth.User, Depends(current_user)]):
        """Each job's title, company line and bullets, as the Profile page's Jobs box shows them (a bullet per line; ""
        clears). The upload reads them from the file; Plan B keeps the titles and builds the bullets from these, and
        every new resume prints the company line after the company's name. A page that sends no company lines (opened
        before them) keeps the saved ones."""
        if not body.names or not len(body.titles) == len(body.bullets) == len(body.names) or (
                body.abouts is not None and len(body.abouts) != len(body.names)):
            raise PlainError(422, "The jobs list is incomplete. Reload this page.")
        titles = [" ".join(title.split()) for title in body.titles]
        abouts = None if body.abouts is None else [" ".join(about.split()) for about in body.abouts]
        bullets = [[" ".join(LIST_MARK.sub("", line.strip()).split()) for line in text.splitlines()]
                   for text in body.bullets]
        bullets = [[line for line in lines if line] for lines in bullets]
        for index, (title, lines) in enumerate(zip(titles, bullets)):
            name = body.names[index] if index < len(body.names) else f"Job {index + 1}"
            if len(title) > MAX_JOB_TITLE_CHARS:
                raise PlainError(422, f"{name}: the title has {len(title)} characters. A title can have up to "
                                      f"{MAX_JOB_TITLE_CHARS}.")
            about = abouts[index] if abouts is not None else ""
            if len(about) > MAX_JOB_ABOUT_CHARS:
                raise PlainError(422, f"{name}: the company line has {len(about)} characters. A company line can have "
                                      f"up to {MAX_JOB_ABOUT_CHARS}.")
            if len(lines) > MAX_JOB_BULLETS:
                raise PlainError(422, f"{name}: {len(lines)} bullets. A job can have up to {MAX_JOB_BULLETS}.")
            longest = max((len(line) for line in lines), default=0)
            if longest > MAX_BULLET_CHARS:
                raise PlainError(422, f"{name}: a bullet has {longest} characters. A bullet can have up to "
                                      f"{MAX_BULLET_CHARS}.")

        def replace(profile: Profile) -> None:
            names = [c.name for c in profile.companies]
            if names != body.names or len(titles) != len(names) or len(bullets) != len(names):
                raise StaleList
            for index, (company, title, lines) in enumerate(zip(profile.companies, titles, bullets)):
                company.job_title, company.bullets = title, lines
                if abouts is not None:
                    company.about = abouts[index]

        try:
            changed = db.change_profile(profile_id, user_id=user.id, change=replace)
        except StaleList:
            raise HTTPException(409, "The employers of this resume changed in another tab. Reload this page and "
                                     "save again.") from None
        if changed is None:
            raise HTTPException(404, "Resume not found.")
        entry = db.profile_entry(profile_id, user_id=user.id)
        assert entry is not None
        return {"resume": resume_entry(entry, registry, user.is_admin)}

    @app.put("/api/resumes/{profile_id}/education")
    def api_resume_education(profile_id: int, body: EducationList, user: auth.User = Depends(current_user)):
        """Each school as typed in the Profile page's Education box: the degree exactly as on the diploma ("B.S."),
        its field, the school, its town ("St. Louis, MO") and the dates. Every new resume prints them as 'B.S. in
        Computer Science · School · St. Louis, MO'. A row read without its school may stay so; a school cleared is
        refused."""
        entries = [{key: " ".join(value.split()) for key, value in entry.model_dump().items()} for entry in body.entries]
        if any(not entry["school"] and shown.school.strip() for entry, shown in zip(entries, body.loaded)):
            raise HTTPException(422, "Each school needs its name.")

        def box(edu: Education) -> list[str]:
            return [getattr(edu, key) for key in EDUCATION_KEYS]

        def replace(profile: Profile) -> None:
            if [box(e) for e in profile.education] != [box(e) for e in body.loaded] or len(entries) != len(body.loaded):
                raise StaleList
            for edu, entry in zip(profile.education, entries):
                for key, value in entry.items():
                    setattr(edu, key, value)

        try:
            changed = db.change_profile(profile_id, user_id=user.id, change=replace)
        except StaleList:
            raise HTTPException(409, "The education of this resume was changed in another tab. Reload this page and "
                                     "save again.") from None
        if changed is None:
            raise HTTPException(404, "Resume not found.")
        entry = db.profile_entry(profile_id, user_id=user.id)
        assert entry is not None
        return {"resume": resume_entry(entry, registry, user.is_admin)}

    @app.put("/api/resumes/{profile_id}/links")
    def api_resume_links(profile_id: int, body: LinkList, user: Annotated[auth.User, Depends(current_user)]):
        """The Profile page's Links box, for every account's own resumes: LinkedIn, GitHub and the website, typed,
        changed or cleared. Each is empty or an address of its site that the files can link (checked_link), kept
        trimmed as typed. Every new resume and cover letter prints them, and the Tailor page's tick boxes choose
        which."""
        links = {kind: checked_link(kind, getattr(body, kind)) for kind in LINK_KINDS}

        def replace(profile: Profile) -> None:
            if {kind: getattr(profile.contact, kind) for kind in LINK_KINDS} != body.loaded.model_dump():
                raise StaleList
            for kind, value in links.items():
                setattr(profile.contact, kind, value)

        try:
            changed = db.change_profile(profile_id, user_id=user.id, change=replace)
        except StaleList:
            raise PlainError(409, "The links of this resume were changed in another tab. Reload this page and save "
                                  "again.") from None
        if changed is None:
            raise HTTPException(404, "Resume not found.")
        entry = db.profile_entry(profile_id, user_id=user.id)
        assert entry is not None
        return {"resume": resume_entry(entry, registry, user.is_admin)}

    @app.put("/api/resumes/{profile_id}/contact")
    def api_resume_contact(profile_id: int, body: ContactBox, user: Annotated[auth.User, Depends(current_user)]):
        """The Profile page's Contact box, for every account's own resumes: the phone, the email and the town, typed,
        changed or cleared (checked_contact). Every new resume and cover letter prints them at the top; resumes made
        before keep theirs. The name, employers and education stay as they are."""
        values = checked_contact(body.phone, body.email, body.location)

        def replace(profile: Profile) -> None:
            if {key: getattr(profile.contact, key) for key in CONTACT_FIELDS} != body.loaded.model_dump():
                raise StaleList
            for key, value in values.items():
                setattr(profile.contact, key, value)

        try:
            changed = db.change_profile(profile_id, user_id=user.id, change=replace)
        except StaleList:
            raise PlainError(409, "The contact details of this resume were changed in another tab. Reload this page "
                                  "and save again.") from None
        if changed is None:
            raise HTTPException(404, "Resume not found.")
        entry = db.profile_entry(profile_id, user_id=user.id)
        assert entry is not None
        return {"resume": resume_entry(entry, registry, user.is_admin)}

    @app.delete("/api/resumes/{profile_id}")
    def api_delete_resume(profile_id: int, user: auth.User = Depends(current_user)):
        if not db.delete_profile(profile_id, user_id=user.id):
            raise HTTPException(404, "Resume not found.")
        return {"deleted": True}

    # ------------------------------------------------------------------ work mode and salary of a pasted job post
    facts_cache: OrderedDict[str, dict] = OrderedDict()

    @app.post("/api/job-facts")
    async def api_job_facts(body: JobFactsRequest, user: auth.User = Depends(current_user)):
        """Who is hiring, where the pasted job is done and what it pays (shown under the job box), as the rules read
        the post, at once and for free. `from_rules` names the fields they found, `missing` the others; `fill` says
        whether the AI may look for those. With `fill: true` it does, in one small call (never with "Rules only"):
        it fills only the missing fields, the rules' answers stay. A failed or slow call gives the rules' answer with
        a short `note`."""
        found = read_job_facts(body.jd)
        from_rules = [name for name in FACT_FIELDS if name not in missing_fields(found)]
        answer = {**found.model_dump(), "from_rules": from_rules, "from_ai": [], "note": ""}
        can_fill = len(from_rules) < len(FACT_FIELDS) and fill_model(router) is not None
        if body.fill and can_fill:
            key = hashlib.sha256(body.jd.strip().encode("utf-8")).hexdigest()
            ai = facts_cache.get(key)
            if ai is not None:
                facts_cache.move_to_end(key)
            else:
                try:
                    ai = (await fill_job_facts(router, db, body.jd, user_id=user.id)).model_dump()
                except LookupError:
                    pass  # Settings changed meanwhile: the rules' answer stands
                except CostCapError as exc:
                    answer["note"] = str(exc) if user.is_admin else public_error(str(exc))
                except TimeoutError:
                    answer["note"] = FILL_SLOW
                except (GenerationFailed, LLMError):
                    answer["note"] = FILL_FAILED
                if ai is not None:
                    facts_cache[key] = ai
                    while len(facts_cache) > FACTS_CACHE_SIZE:
                        facts_cache.popitem(last=False)
            if ai is not None:
                filled = JobFacts.model_validate(ai)
                if "company" not in from_rules and filled.company:
                    answer["company"] = filled.company
                    answer["from_ai"].append("company")
                if "work_mode" not in from_rules and filled.work_mode != "Not stated":
                    answer["work_mode"], answer["work_mode_detail"] = filled.work_mode, filled.work_mode_detail
                    answer["from_ai"].append("work_mode")
                if "salary" not in from_rules and filled.salary:
                    answer["salary"] = filled.salary
                    answer["from_ai"].append("salary")
            can_fill = False  # asked once: the page does not ask again
        answer["missing"] = [name for name in FACT_FIELDS if name not in from_rules + answer["from_ai"]]
        answer["fill"] = can_fill
        return answer

    # ------------------------------------------------------------------ tailor
    @app.post("/api/tailor")
    async def api_tailor(body: TailorRequest, user: auth.User = Depends(current_user)):
        """Tailor one resume for the pasted job post, in a background job (answer_soon). With auto_pick (the Tailor
        page's "Automatic" choice) the resume is picked first, in the same job: from this account's resumes that are
        ready for Plan B, the AI picks the best one (pick_resume.py; with one such resume, that one, with no AI
        call), and it is tailored with Plan B. The run keeps which resume was picked and why
        (TailorResult.auto_pick)."""
        job_link = checked_job_link(body.job_link)  # before any work: a bad link changes nothing
        candidates: list[Candidate] = []
        if body.auto_pick:
            if body.plan != "B":
                raise PlainError(422, AUTO_PICK_PLAN)
            ready = [entry for entry in db.list_profiles(user_id=user.id) if plan_b_ready(entry["profile"])]
            candidates = [Candidate(entry["id"], name, entry["profile"])  # two resume.docx files: told apart
                          for entry, name in zip(ready, candidate_names(ready), strict=True)]
            if not candidates:
                raise PlainError(409, NO_READY_RESUME)
            profile_id, profile = candidates[0].profile_id, candidates[0].profile
        elif body.profile_id is not None:
            chosen_profile = db.get_profile(body.profile_id, user_id=user.id)
            if chosen_profile is None:
                raise HTTPException(404, "That resume was not found (it may have been deleted). Pick another one.")
            profile_id, profile = body.profile_id, chosen_profile
        else:
            found = db.latest_profile(user_id=user.id)
            if not found:
                raise HTTPException(400, "Upload a resume first (Profile page).")
            profile_id, profile = found
        if body.plan == "B" and not plan_b_ready(profile):  # an upload made before the titles and bullets were kept
            raise PlainError(409, PLAN_B_NOTE)
        if body.links is not None:  # the Tailor page's tick boxes, every account's: the rest are left off
            profile = chosen_links(profile, body.links)
        with router.keep_settings():  # one reading of the Settings, for these checks and the run they start
            compare = body.compare and user.is_admin  # users never pick a model: the admin's Settings decide
            model_id = (body.model if user.is_admin else None) or router.default_model("resume")
            if not model_id:
                raise HTTPException(422, "No model is available. Add an API key, or choose a model in Settings.")
            try:
                router.usable_spec(model_id)
            except LLMError as exc:
                raise HTTPException(422, str(exc)) from exc
            cover_model = None
            if body.cover_letter and not compare:
                chosen = router.settings().get("cover_letter_model")
                if chosen:
                    try:
                        router.usable_spec(chosen)
                        cover_model = chosen
                    except LLMError:
                        cover_model = None

            async def work(steps: timing.Steps) -> TailorResult:
                chosen_id, chosen, auto, picked, spent = profile_id, profile, None, None, 0.0
                if len(candidates) > 1:  # the AI picks, inside the job: the page's waiting screen covers it
                    began = time.perf_counter()
                    auto, picked = await pick_resume(router, candidates, body.jd, model_id,
                                                     allow_fallback=not compare)
                    spent = time.perf_counter() - began
                    steps.mark("resume pick")
                    chosen_id = auto.profile_id
                    chosen = next(c.profile for c in candidates if c.profile_id == chosen_id)
                    if body.links is not None:
                        chosen = chosen_links(chosen, body.links)
                elif candidates:
                    auto = only_one(candidates[0])
                return await run_tailor(
                    router, db, profile=chosen, profile_id=chosen_id, jd=body.jd, hints=body.hints, model_id=model_id,
                    allow_fallback=not compare, cover_letter=body.cover_letter, cover_model_id=cover_model,
                    company_name=body.company_name.strip(), hiring_manager=body.hiring_manager.strip(),
                    user_id=user.id, spelling=body.spelling, steps=steps, job_link=job_link, plan=body.plan,
                    auto_pick=auto, picked=picked, spent=spent,
                )

            return await answer_soon(user, "tailor", work)

    @app.get("/api/jobs/{job_id}")
    async def api_job(job_id: str, user: auth.User = Depends(current_user)):
        """Slow work started by POST /api/tailor or /api/runs/{id}/cover-letter: still running, or its answer. A job
        running in this process is given up to JOB_POLL_WAIT_SECONDS to end first (see JOB_POLL_WAIT_SECONDS)."""
        job = db.get_job(job_id, user.id) if len(job_id) <= 64 else None
        if job is None:
            raise HTTPException(404, "Not found.")
        task = running.get(job_id) if job["status"] == "running" else None
        if task is not None:
            await asyncio.wait({task}, timeout=JOB_POLL_WAIT_SECONDS)
            job = db.get_job(job_id, user.id) or job
            # it ended during this check: its run is answered from memory, as answer_soon does, not read back from
            # the database (the job, read again just now, is this user's and names that run)
            if (job["status"] == "done" and not job["error"] and task.done() and not task.cancelled()
                    and task.exception() is None and job["run_id"] is not None
                    and task.result().run_id == job["run_id"]):
                return viewed(task.result(), user)
        if job["status"] == "running":
            lost = auth.utc(auth.now_utc() - timedelta(seconds=JOB_LOST_SECONDS))
            if job_id in running or max(job["created_at"], job["beat_at"]) >= lost:
                return JSONResponse({"job": job_id, "status": "running"}, status_code=202)
            job["error"] = JOB_LOST
        if job["error"]:
            raise job_error(job["error"], user)
        return viewed(load_run(job["run_id"], user), user)

    # ------------------------------------------------------------------ runs
    @app.get("/api/runs", dependencies=[Depends(admin_user)])
    def api_runs(limit: int = 100):
        return {"runs": db.list_runs(min(limit, 500)), "cost_today": round(db.cost_today(), 4)}

    @app.get("/api/runs/{run_id}")
    def api_run(run_id: int, user: auth.User = Depends(current_user)):
        return viewed(load_run(run_id, user), user)

    @app.put("/api/runs/{run_id}/resume")
    async def api_edit_run(run_id: int, body: EditRequest, user: auth.User = Depends(admin_user)):
        result = load_run(run_id, user, write=True)
        if result.resume is None or result.analysis is None:
            raise HTTPException(409, "This run has no resume to edit.")
        try:
            merged = validate.build_resume(
                result.resume.profile,  # fixed facts always come from the stored profile, never from the request
                TailorOutput(
                    jd_analysis=result.analysis,
                    sections=TailoredSections(
                        headline=body.headline, summary=body.summary, skills=body.skills, experience=body.experience,
                        specialties=result.resume.specialties if body.specialties is None else body.specialties,
                    ),
                ),
                from_model=False,  # the user's own words: kept as typed, run_checks notes what to look at
            )
            # the printed certifications are not part of the text: they stay as printed (and count in the fit below)
            merged.certifications = [cert.model_copy() for cert in result.resume.certifications]
            result.untrimmed = []  # the edited text is the whole text now
            if result.cover_letter and body.cover_paragraphs is not None:
                greeting, paragraphs, closing = validate.clean_cover_letter(
                    body.cover_greeting or result.cover_letter.greeting,
                    body.cover_paragraphs,
                    body.cover_closing or result.cover_letter.closing,
                    from_model=False,
                )
                result.cover_letter.greeting, result.cover_letter.paragraphs, result.cover_letter.closing = (
                    greeting, paragraphs, closing,
                )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        result.resume = merged
        style, pages, fits, notes = await fit_report(merged, db.get_settings()["paper_size"], result.page_target,
                                                     result.style)
        latest = db.get_run(run_id)  # a cover letter may have been written while this edit was in flight
        if latest is not None:
            result.job_link = latest.job_link  # with a corrected job link, recorded by that letter's request
        if latest is not None and body.cover_paragraphs is None:
            result.cover_letter, result.cover_cost_usd = latest.cover_letter, latest.cover_cost_usd
        result.style, result.pages, result.fits = style, pages, fits
        # the earlier fit's notes on the layout give way to this one's; bullets removed before are still off the resume
        result.notes = refitted_notes(result.notes, notes)
        run_checks(result, result.jd or analysis_terms(result.analysis))
        db.update_run(result)
        return viewed(result, user)

    @app.put("/api/runs/{run_id}/certifications")
    async def api_certifications(run_id: int, body: CertificationTicks, user: auth.User = Depends(current_user)):
        """The "I have it" ticks of a run made before layout 3 with Settings > Certifications section on, one per
        certification the AI picked for its job (the Tailor page no longer shows them, and a new run has none: it
        answers 409). A ticked one is printed on the resume (before Education, the first 3 ticked, in the two-page
        layout; after Education, up to 4, in a run made before it) and remembered on the base resume; an unticked one
        comes off both. Only ticks that changed are applied, so an older run's rows never undo a tick made on another
        run. The page is fitted again in the run's own layout: a bullet is removed only if the run's pages (one page,
        two, or two for an older run) need it, and the reply says so, and says when a ticked one is not printed."""
        result = load_run(run_id, user, write=True)
        if result.status != "ok" or result.resume is None or result.analysis is None or not result.certifications:
            raise HTTPException(409, "This resume has no certifications to choose from.")
        if len(body.have) != len(result.certifications):
            raise HTTPException(422, f"Send one tick for each of the {len(result.certifications)} certifications.")
        changed = [(row, have) for row, have in zip(result.certifications, body.have) if row.have != have]
        if not changed:
            return viewed(result, user)
        # each with its link: one the person has keeps it (ticked again after an untick, it comes back with it)
        added = [Certification(name=row.name, issuer=row.issuer, year=row.year, expires=row.expires, url=row.url)
                 for row, have in changed if have]
        dropped = [row.name for row, have in changed if not have]
        links: dict[str, str] = {}  # each unticked one's link as the base resume holds it now

        def change(profile: Profile) -> None:
            for name in dropped:
                own = next((c for c in profile.certifications if validate.same_certification(c.name, name)), None)
                if own is not None:
                    links[name] = own.url
            validate.change_certifications(profile, added, dropped)

        profile_id, owner = db.run_source(run_id)
        if profile_id is not None:  # remembered for the next jobs with this base resume (if it still exists)
            db.change_profile(profile_id, user_id=owner, change=change)
        # an unticked row keeps the link the base resume had, so ticked again it comes back with that link
        rows = [row.model_copy(update={"have": have, "url": row.url if have else links.get(row.name, row.url)})
                for row, have in zip(result.certifications, body.have)]
        resume = result.resume.model_copy(deep=True)
        if result.untrimmed:  # start again from the bullets an earlier tick removed
            resume.experience = [exp.model_copy(deep=True) for exp in result.untrimmed]
        validate.change_certifications(resume.profile, added, dropped)
        most = most_certifications(result.style.layout)  # 3 in the two-page layout, 4 in a run made before it
        resume.certifications = validate.printed_certifications(rows, most)
        validate.assert_certifications_held(resume)
        whole = [exp.model_copy(deep=True) for exp in resume.experience]
        resume, style, pages, fits, notes, removed = await refit(resume, result.style.paper, result.page_target,
                                                                 result.analysis, result.jd, result.style)
        fresh = db.get_run(run_id) or result  # a cover letter may have been written while this was in flight
        fresh.resume, fresh.certifications = resume, rows
        fresh.untrimmed = whole if removed else []
        fresh.style, fresh.pages, fresh.fits = style, pages, fits
        # bullets brought back (from untrimmed) are no longer noted as removed; the ones removed before still are
        fresh.notes = refitted_notes(fresh.notes, notes, restored=bool(result.untrimmed))
        run_checks(fresh, fresh.jd or analysis_terms(fresh.analysis))
        db.update_run(fresh)
        view = viewed(fresh, user)
        messages, kind = [], "ok"
        if removed:
            total = sum(removed.values())
            parts = [f"{count} bullet{'' if count == 1 else 's'} from {name}" for name, count in removed.items()]
            messages.append(f"To keep {pages_word(result.page_target or 2)}, {' and '.join(parts)} "
                            f"{'was' if total == 1 else 'were'} removed. Untick a certification to bring them back.")
            kind = "warn"
        elif result.untrimmed:
            messages.append("The bullets removed earlier are back.")
        if sum(row.have for row in rows) > most:  # remembered as theirs, but not printed
            messages.append(f"Your resume shows at most {most} certifications: the first {most} you have, in the "
                            "order above.")
            kind = "warn"
        if messages:
            view["message"], view["message_kind"] = " ".join(messages), kind
        return view

    @app.post("/api/runs/{run_id}/cover-letter")
    async def api_make_cover_letter(run_id: int, body: CoverRequest, user: auth.User = Depends(current_user)):
        """Write (or rewrite) the cover letter for a tailored resume. The JSON body is required on purpose:
        a cross-site form cannot send one, so another website cannot spend money through this endpoint. A job link
        in the body (the Tailor page sends its box) is recorded on the run, for History."""
        result = load_run(run_id, user, write=True)
        job_link = checked_job_link(body.job_link)
        if result.status != "ok" or result.resume is None or result.analysis is None:
            raise HTTPException(409, "This run has no resume to write a cover letter from.")
        jd = result.jd or body.jd.strip()
        if len(jd) < 40:
            raise HTTPException(
                409, "This run was made before job descriptions were kept. Tailor the resume again, then make "
                     "the cover letter.")
        with router.keep_settings():  # one reading of the Settings, for these checks and the job they start
            model_id = router.default_model("cover_letter")
            if not model_id:
                raise HTTPException(422, "No model is available for cover letters. Choose one in Settings.")
            try:
                router.usable_spec(model_id)
            except LLMError as exc:
                raise HTTPException(422, str(exc)) from exc

            async def work(steps: timing.Steps) -> TailorResult:
                fresh, error = await write_cover_letter(router, db, run_id, jd=jd, model_id=model_id,
                                                        user_id=user.id, steps=steps, job_link=job_link)
                if error:
                    raise JobFailed(error)
                return fresh

            return await answer_soon(user, "cover_letter", work)

    # ------------------------------------------------------------------ files (a Download click is logged)
    @app.get("/api/runs/{run_id}/resume.pdf")
    def api_resume_pdf(run_id: int, download: int = 0, user: auth.User = Depends(current_user)):
        """The resume PDF, for the preview (inline) and the download. A file this process still keeps for the same
        text, style and title is served as it is (the run's own file, right after the run); otherwise the resume is
        laid out now (a run saved before the restyle in the current design, within its page count: see
        saved_resume_pdf), and that file is kept for the download that usually follows the preview."""
        result = load_run(run_id, user)
        if result.resume is None:
            raise HTTPException(404, "No resume in this run.")
        document = document_word(result)
        pdf = recent_resume_pdf(result.resume, result.style, document)
        if pdf is None:
            pdf, _shown_at = saved_resume_pdf(result.resume, result.style, result.pages, document)
            remember_resume_pdf(result.resume, result.style, document, pdf)
        name = download_name(result, "pdf")
        if download:
            log_download(user, run_id, result, "resume", "pdf", name)
        return file_response(pdf, "application/pdf", "attachment" if download else "inline", name)

    @app.get("/api/runs/{run_id}/resume.docx")
    def api_resume_docx(run_id: int, user: auth.User = Depends(admin_user)):  # users download PDFs only
        result = load_run(run_id, user)
        if result.resume is None:
            raise HTTPException(404, "No resume in this run.")
        name = download_name(result, "docx")
        log_download(user, run_id, result, "resume", "docx", name)
        # the sizes its PDF is shown at (a run saved before the restyle: the step of the new look that keeps its pages)
        style = saved_style(result.resume, result.style, result.pages)
        docx = resume_docx(result.resume, style, document_word(result))
        return file_response(docx, DOCX, "attachment", name)

    @app.get("/api/runs/{run_id}/cover.pdf")
    def api_cover_pdf(run_id: int, download: int = 0, user: auth.User = Depends(current_user)):
        result = load_run(run_id, user)
        if result.resume is None or result.cover_letter is None:
            raise HTTPException(404, "No cover letter in this run.")
        pdf = cover_pdf(result.resume, result.cover_letter, result.style.paper, document_lang(result))  # kept or made
        name = download_name(result, "pdf", cover=True)
        if download:
            log_download(user, run_id, result, "cover_letter", "pdf", name)
        return file_response(pdf, "application/pdf", "attachment" if download else "inline", name)

    @app.get("/api/runs/{run_id}/cover.docx")
    def api_cover_docx(run_id: int, user: auth.User = Depends(admin_user)):  # users download PDFs only
        result = load_run(run_id, user)
        if result.resume is None or result.cover_letter is None:
            raise HTTPException(404, "No cover letter in this run.")
        name = download_name(result, "docx", cover=True)
        log_download(user, run_id, result, "cover_letter", "docx", name)
        letter = cover_docx(result.resume, result.cover_letter, result.style.paper, document_lang(result))
        return file_response(letter, DOCX, "attachment", name)

    @app.get("/api/runs/{run_id}/jd.txt")
    def api_run_jd(run_id: int, user: auth.User = Depends(current_user)):
        """The job description a run was made for, as plain text (History opens it in a new tab). Its owner or the
        admin may read it, like the PDFs; like a preview, it is never counted as a download."""
        text = jd_text(load_run(run_id, user))
        return file_response(text.encode("utf-8"), "text/plain; charset=utf-8", "inline",
                             f"Job_Description_{run_id}.txt")

    @app.delete("/api/data", dependencies=[Depends(admin_user)])
    def api_delete_all():
        """Privacy control: remove every resume, run and download record (accounts and settings stay)."""
        db.purge_all()
        forget_resume_pdfs()  # and the PDFs kept in memory for the latest runs
        return {"deleted": True}

    return app
