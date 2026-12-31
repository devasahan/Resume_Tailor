"""Data models.

Three groups:
  * Profile and friends: the FIXED facts from the base resume. The AI never writes these.
  * TailorOutput and friends: what the model returns (all fields required, no defaults, so the
    JSON schema is strict and works across providers; a default, as on CareerStep.product, only serves
    hand-built outputs and old saved runs). TailorRevision is the answer to a fix request: only what changes. Its
    defaults only mean "keep" when a key is left out; the schema still requires every field.
  * Resume / TailorResult: the merged document and the full record of one run.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

# An email address as the app reads one from a resume (app/parsing/heuristic.py) and links one in its files
# (app/render/pdf.py email_link)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# A GitHub or GitLab address as a person writes their own: the site, with or without https:// and www., then a path
# ('github.com/taylorquinn', 'https://www.gitlab.com/tquinn/'). Contact keeps one as `github`, never as the website,
# and so does the rules reader (app/parsing/heuristic.py).
CODE_SITE = re.compile(r"(?:https?://)?(?:www\.)?(?:github|gitlab)\.com/\S+", re.IGNORECASE)


# ---------------------------------------------------------------- fixed facts (from the base resume)
class Contact(BaseModel):
    email: str = ""
    phone: str = ""
    linkedin: str = ""
    location: str = ""
    website: str = ""  # the person's own site other than LinkedIn and GitHub: a portfolio, a blog ('taylorquinn.dev')
    github: str = ""  # their GitHub or GitLab address; "" in profiles saved before, which kept it as the website

    @model_validator(mode="after")
    def _github_apart(self) -> Contact:
        """A GitHub or GitLab address kept as the website moves to `github` while that is empty: profiles and runs
        saved before held it there ('github.com/taylorquinn'), so they show it as GitHub and print the same text."""
        if not self.github.strip() and CODE_SITE.fullmatch(self.website.strip()):
            self.github, self.website = self.website, ""
        return self


MAX_PROJECT_CHARS = 4000  # one employer's project notes (Profile page), sources included: the model reads fewer
# The most a job keeps of the uploaded resume (and the Profile page's Jobs box saves): its title's characters, its
# bullets and each bullet's characters, and its company line's characters (Company.about)
MAX_JOB_TITLE_CHARS, MAX_JOB_BULLETS, MAX_BULLET_CHARS = 80, 12, 400
MAX_JOB_ABOUT_CHARS = 120
# A list mark before a bullet: '• ', '●', '- ', '* ' (and Word's own bullet, U+F0B7); never the '-' of a name, nor
# the '>' or '*' of a bullet's own text ('>99.9% uptime', '*Nix servers'): those need a space after them. The rules
# reader (app/parsing/heuristic.py) knows a bullet by it, and the Jobs box route takes it off.
LIST_MARK = re.compile("^(?:[•·▪◦‣●○■□◆◇♦❖➢➤►▸✓✔\uf0b7\uf0a7]+|[-–—*>]+(?=\\s))\\s*")
# A bullet's mark as a job's bullets are read: a LIST_MARK, a number ('1.', '2)') or the lone 'o' Word draws before a
# sub-bullet (a PDF gives it as the letter). Only for bullets: never a name's or a date's.
BULLET_MARK = re.compile(f"{LIST_MARK.pattern}|^(?:\\d{{1,2}}[.)]|o)\\s+")


def _cut(text: str, most: int) -> str:
    """Text of at most `most` characters, cut after its last whole word that fits."""
    if len(text) <= most:
        return text
    cut = text[: most + 1].rsplit(" ", 1)[0] if " " in text[: most + 1] else text[:most]
    return cut[:most].rstrip(" ,;:-–—")


def job_bullets(lines: list[str]) -> list[str]:
    """A job's bullets as kept: with single spaces, the empty ones left out; at most MAX_JOB_BULLETS of at most
    MAX_BULLET_CHARS characters. The mark is taken off once, by the reader or the Jobs box route, never here: a
    bullet's own '>99.9%' would lose a character each time a profile is loaded."""
    kept = (" ".join(str(line).split()) for line in lines)
    return [_cut(line, MAX_BULLET_CHARS) for line in kept if line][:MAX_JOB_BULLETS]


def bullet_cuts(lines: list[str]) -> tuple[int, int]:
    """(how many bullets a reader gave, how many of those kept were shortened) before job_bullets' limits: the upload
    says so (resume_parser.bullet_cut_notes)."""
    read = [" ".join(str(line).split()) for line in lines]
    read = [line for line in read if line]
    return len(read), sum(len(line) > MAX_BULLET_CHARS for line in read[:MAX_JOB_BULLETS])


class Company(BaseModel):
    name: str
    # The job's title exactly as the uploaded resume writes it ("" when it does not say), and its bullets, each copied
    # as written without its mark: Plan B (TailorResult.plan) prints the title as it is and builds the job's bullets
    # from these; Plan A does not use them. Both are "" and [] in profiles saved before; the Profile page's Jobs box
    # changes them.
    job_title: str = Field("", description="this job's title, exactly as written; \"\" when not stated")
    # The short line about the company that the uploaded resume writes after its name on the job line, after a '|' or
    # a spaced dash ('Northwind Labs | Patient intake software \u00b7 300 clinics'): printed after the company's name in
    # the new design (FitStyle.layout 4), exactly as written. Never rewritten by the AI and never sent in the tailoring
    # prompts or the cover letter. "" in profiles saved before; the Profile page's Jobs box changes it.
    about: str = Field("", description="a short line about the company printed after its name, exactly as written; "
                                       "\"\" when none")
    start: str = ""  # e.g. "Jan 2021"
    end: str = ""  # e.g. "Mar 2023" or "Present"
    mode: str = ""  # "Remote" | "Onsite" | "Hybrid" (blank when the base resume does not say)
    location: str = ""
    bullets: list[str] = Field(default_factory=list, description="this job's bullet lines, each copied exactly as "
                                                                 "written without its bullet mark; [] when none")
    # The person's own notes on the products and projects they worked on there, typed on the Profile page: that
    # employer's bullets are written about this work. Never printed. SkipJsonSchema keeps it out of the resume
    # reader's schema (strict_json_schema makes every property it sees required); "" in profiles saved before.
    projects: SkipJsonSchema[str] = ""
    # The title, company line and bullets as the upload read them, before any change in the Jobs box: a resume
    # uploaded again whose file reads the same keeps what the person typed there (main.carry_jobs). Set by the upload
    # only; "" and [] in profiles saved before. Out of the reader's schema, as `projects`.
    read_title: SkipJsonSchema[str] = ""
    read_about: SkipJsonSchema[str] = ""
    read_bullets: SkipJsonSchema[list[str]] = Field(default_factory=list)
    # (bullets read, bullets shortened) before the limits, for the upload's note (bullet_cuts); never saved
    _cuts: tuple[int, int] = PrivateAttr(default=(0, 0))

    @field_validator("job_title", "about", mode="before")
    @classmethod
    def _title_text(cls, value):
        return " ".join(str(value or "").split()) if isinstance(value, (str, int, float)) or value is None else value

    @field_validator("bullets", mode="before")
    @classmethod
    def _bullet_list(cls, value):
        return [] if value is None else value

    @model_validator(mode="after")
    def _job_limits(self) -> Company:
        """The title, company line and bullets as kept, within the limits (a reader's answer may hold more):
        MAX_JOB_TITLE_CHARS, MAX_JOB_ABOUT_CHARS, MAX_JOB_BULLETS of MAX_BULLET_CHARS, each cut after a whole word."""
        self.job_title = _cut(self.job_title, MAX_JOB_TITLE_CHARS)
        self.about = _cut(self.about, MAX_JOB_ABOUT_CHARS)
        # what the reader gave: kept when the model is checked again (a Profile runs this on the Company it is given)
        self._cuts = max(self._cuts, bullet_cuts(self.bullets))
        self.bullets = job_bullets(self.bullets)
        return self


def _as_text(value):
    """A model may send null or a number ("year": 2021) for a text field: read as text instead of failing the answer."""
    if value is None:
        return ""
    return str(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else value


class Education(BaseModel):
    school: str
    degree: str = ""  # as on the diploma ("B.S."), printed 'B.S. in Computer Science' (app/render/pdf.py)
    field: str = ""
    start: str = ""
    end: str = ""
    details: str = ""
    location: str = ""  # the school's town ("St. Louis, MO"); "" in profiles saved before, and when not given

    _text = field_validator("school", "degree", "field", "start", "end", "details", "location", mode="before")(_as_text)


# The most certifications the model lists for a job: the job post's own (TailorResult.posting_certifications), or in a
# run made before layout 3 with Settings > Certifications section on, its picks (the Tailor page's rows); a run saved
# before the two-page layout prints as many
MAX_CERTIFICATIONS = 4
PRINTED_CERTIFICATIONS = 3  # a run made in the two-page layout (FitStyle.layout 2) prints at most this many of its rows


def most_certifications(layout: int) -> int:
    """The most of its rows a run of this layout (FitStyle.layout) prints: 3 since the two-page layout (the owner's 2 or
    3 most relevant), 4 in a run saved before it. A run of layout 3 has no rows: it prints every certification the
    person saved that has not expired (facts.unexpired_certifications), so it is never asked."""
    return PRINTED_CERTIFICATIONS if layout >= 2 else MAX_CERTIFICATIONS


class Certification(BaseModel):
    """A certification or license the person has, copied exactly as written."""
    # From the uploaded resume, the Profile page's Certifications box, or ticked "I have it" on the Tailor page of a run
    # made before layout 3. Only these are ever printed on a resume: since layout 3 every one that has not expired.
    # (The docstring above is part of the AI resume reader's schema; this comment is not.)
    name: str
    issuer: str = ""
    # 'year' (not 'earned') so resumes saved before the expiry date was kept still load
    year: str = Field("", description='the date it was earned, as written ("2023", "Mar 2023"); "" when not stated')
    expires: str = Field("", description='the date it expires, as written ("Mar 2026"); "" when it does not expire '
                                         'or this is not stated')
    # The link where an employer can check it ('https://www.credly.com/badges/...'), as the person wrote it: a new
    # resume prints an underlined 'Credential' on the right of its line that opens it (app/render/pdf.py
    # credential_line), a run made before layout 3 an underlined 'Verify' (certification_runs), only when it is a safe
    # web address. Never sent to a tailoring prompt. "" in profiles and runs saved before.
    url: str = Field("", description='the link to check it online, exactly as written; "" when none')

    _text = field_validator("name", "issuer", "year", "expires", "url", mode="before")(_as_text)


_HEX = re.compile(r"#?([0-9a-fA-F]{6})")
SECTION_KINDS = ("summary", "experience", "education", "certifications", "skills")


def _luminance(color: str) -> float:
    """How light a '#RRGGBB' colour is, from 0 (black) to 1 (white): the relative luminance of the WCAG contrast
    rules. Text above PALE has less than about 3 to 1 contrast on a white page."""
    def linear(value: int) -> float:
        share = value / 255
        return share / 12.92 if share <= 0.03928 else ((share + 0.055) / 1.055) ** 2.4

    red, green, blue = (linear(int(color[i:i + 2], 16)) for i in (1, 3, 5))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


PALE = 0.3


def _clamp(value: float, low: float, high: float) -> float:
    return round(min(high, max(low, float(value))), 3)


class DesignSection(BaseModel):
    """A section heading of the uploaded resume: what it holds (one of SECTION_KINDS; 'education' for a heading over
    the schools and the certifications together) and its words as written ('WORK HISTORY')."""
    kind: Literal["summary", "experience", "education", "certifications", "skills"]
    text: str


class SourceDesign(BaseModel):
    """The look of the uploaded resume (Item 20), read from the file at upload (app/parsing/design.py) and saved on the
    profile (Profile.design). A Plan B run copies it into its style (FitStyle.design) and prints in it (layout 5).
    Each font is kept as the file names it (`font`: 'Calibri', the Word file prints it) and as the bundled look-alike
    the PDF draws it in (`family`: 'Carlito', app/render/design_fonts.py). Sizes are in points, margins in inches, the
    line spacing a multiple of the body size, colours '#RRGGBB'. Every value is kept within safe bounds: an odd file
    never makes a resume that is too small, too big or unreadable."""
    source: Literal["pdf", "docx"] = "docx"
    font: str = "Calibri"
    family: str = "Carlito"
    size: float = 11.0
    name_font: str = ""  # "" when the same as the body's
    name_family: str = ""
    name_size: float = 20.0
    name_bold: bool = True
    name_caps: bool = False
    name_centered: bool = True
    name_color: str = "#000000"
    heading_font: str = ""
    heading_family: str = ""
    heading_size: float = 12.0
    heading_bold: bool = True
    heading_caps: bool = True
    heading_color: str = "#000000"
    heading_rule: bool = False  # a line under each heading
    rule_width: float = 0.75
    rule_color: str = "#000000"
    heading_before: float = 10.0  # the space above a heading, in points
    heading_after: float = 4.0  # ... and under it (under its line, when it has one)
    body_color: str = "#000000"
    date_color: str = "#000000"
    margin_in: float = 0.75  # the side margins
    top_in: float = 0.75  # the top and bottom margins
    line_spacing: float = 1.2
    bullet: str = "\u2022"
    bullet_indent: float = 14.0  # where a bullet's text starts, in points from the left margin
    dates_right: bool = True
    sections: list[DesignSection] = Field(default_factory=list)  # the headings, in the file's order

    @model_validator(mode="after")
    def _in_bounds(self) -> SourceDesign:
        from .render.design_fonts import FAMILIES, look_alike

        self.size = _clamp(self.size, 9.0, 12.5)
        self.name_size = _clamp(self.name_size, max(self.size, 12.0), 36.0)
        self.heading_size = _clamp(self.heading_size, 0.8 * self.size, 2.0 * self.size)
        self.margin_in = _clamp(self.margin_in, 0.4, 1.2)
        self.top_in = _clamp(self.top_in, 0.4, 1.2)
        self.line_spacing = _clamp(self.line_spacing, 1.0, 1.6)
        self.rule_width = _clamp(self.rule_width, 0.25, 3.0)
        self.heading_before = _clamp(self.heading_before, 0.0, 30.0)
        self.heading_after = _clamp(self.heading_after, 0.0, 20.0)
        self.bullet_indent = _clamp(self.bullet_indent, 6.0, 40.0)
        for key in ("name_color", "heading_color", "rule_color", "body_color", "date_color"):
            found = _HEX.fullmatch(str(getattr(self, key)).strip())
            setattr(self, key, "#" + found.group(1).upper() if found else "#000000")
        # white or pale text (as a template prints it on a dark band or in a shaded sidebar) cannot be read on the
        # plain white page of the own design: the body falls back to black, the other text to the body's colour
        if _luminance(self.body_color) > PALE:
            self.body_color = "#000000"
        for key in ("name_color", "heading_color", "date_color"):
            if _luminance(getattr(self, key)) > PALE:
                setattr(self, key, self.body_color)
        if _luminance(self.rule_color) > PALE:
            self.rule_color = self.heading_color
        # one mark that is no letter or digit; never a symbol font's private character or a section sign (the
        # Wingdings square as some editors store it): those print as a box or the wrong mark
        bullet = self.bullet.strip()
        self.bullet = bullet if len(bullet) == 1 and not bullet.isalnum() and bullet != "\u00a7" and not (
            0xE000 <= ord(bullet) <= 0xF8FF) else "\u2022"
        for font, family in (("font", "family"), ("name_font", "name_family"), ("heading_font", "heading_family")):
            if getattr(self, family) not in FAMILIES and (getattr(self, font) or family == "family"):
                setattr(self, family, look_alike(getattr(self, font)))
        return self

    def family_of(self, part: str = "") -> str:
        """The bundled family the PDF draws a part in: `part` 'name', 'heading', or the body ("")."""
        return getattr(self, f"{part}_family", "") or self.family if part else self.family

    def font_of(self, part: str = "") -> str:
        """The font as the file names it, for a part (see family_of): what the Word file prints."""
        return getattr(self, f"{part}_font", "") or self.font if part else self.font


class Profile(BaseModel):
    name: str
    contact: Contact = Field(default_factory=Contact)
    companies: list[Company] = Field(default_factory=list)  # most recent first
    education: list[Education] = Field(default_factory=list)
    certifications: list[Certification] = Field(default_factory=list)  # what the person has ([] in older profiles)
    # the look of the uploaded file (Item 20), read at upload: None for a text file, a file whose look could not be
    # read, and every profile saved before. A Plan B run prints in it (FitStyle.layout 5)
    design: SourceDesign | None = None


PLANS = ("A", "B")  # the Tailor page's Plan A / Plan B switch (app/prompts/__init__.py says what each one does)
# Why Plan B cannot be chosen for a resume (plan_b_ready): an upload made before the titles and bullets were kept
PLAN_B_NOTE = ("Upload this resume again to use Plan B, or type each job's title and bullets in the Jobs box on the "
               "Profile page.")


def plan_b_ready(profile: Profile) -> bool:
    """Whether Plan B can tailor this resume: every job has its title and at least one bullet saved (the Jobs box's
    'n of m' is then 'm of m'). Plan B prints each title as it is and builds each job's bullets from its own."""
    return bool(profile.companies) and all(c.job_title.strip() and c.bullets for c in profile.companies)


# ---------------------------------------------------------------- what the model returns
class CertificateFile(BaseModel):
    """The certifications one uploaded file shows (a certificate, a list, or a resume's Certifications section), each
    copied exactly as written; [] when it shows none."""
    # The answer of the Base-resume reader's model for a file uploaded to the Profile page's Certifications box
    # (app/parsing/certificates.py). The docstring above is part of its schema; this comment is not.
    certifications: list[Certification]


class JDAnalysis(BaseModel):
    company: str = ""  # hiring company as the JD names it; "" if it does not (default keeps older runs loadable)
    target_role: str
    # The most similar common title, without the specialty that makes the posting's title a special one ('AI
    # Engineer' for 'Voice AI Engineer'): the headline, the summary and the job titles use it. "" in older runs.
    general_role: str = ""
    # The level the post's title names, read from target_role by the app since prompt v57 (validate.seniority_of), so
    # the model no longer writes it; the cover letter's prompt gives it. Kept so runs saved before load with the model's
    # own value; SkipJsonSchema keeps it out of the model's schema, as for key_responsibilities below.
    seniority: SkipJsonSchema[str] = ""
    domain: str
    must_have_skills: list[str]
    nice_to_have_skills: list[str]
    keywords: list[str]
    # No longer asked for (prompt v35): new runs never used it, and it cost 80-200 written tokens a draft. Kept so runs
    # saved before still load, and analysis_terms still reads it; SkipJsonSchema keeps it out of the model's schema
    # (strict_json_schema makes every property it sees required, so a default alone would not).
    key_responsibilities: SkipJsonSchema[list[str]] = Field(default_factory=list)


class SkillGroup(BaseModel):
    category: str
    skills: list[str]  # not called `items`: that is a JSON Schema keyword and confuses some providers


class ExperienceOut(BaseModel):
    company_index: int
    job_title: str
    bullets: list[str]


class TailoredSections(BaseModel):
    headline: str
    # Printed after the headline on the line under the name (prompt v45; 4 short areas since prompt v52, of the 6 the
    # model gives since prompt v56, the most important first). Required in the model's schema; the default only serves
    # code that builds sections by hand (a hand edit) and older outputs.
    specialties: list[str] = Field(default_factory=list, description=(
        "6 short areas, the most important first; the first 4 that pass are printed after the headline (\"Data "
        "Platforms\", \"Healthcare\"), each one to three words"))
    summary: str
    skills: list[SkillGroup]
    experience: list[ExperienceOut]


class CareerStep(BaseModel):
    """What one job will show, planned before the bullets are written (see CAREER FLOW in the prompt)."""
    company_index: int
    # Decided first, so the bullets describe work on what that company really offered at the time.
    product: str = Field("", description=(
        "the employer's main product or service during this job's dates, as the company itself names and describes "
        "it (for example \"Bluefin Commerce's marketplace for buying and selling small online stores\"); \"\" if you do not know "
        "this company"))
    focus: list[str] = Field(description="3-6 of the job description's skills or responsibilities this job shows, in its words")
    scope: str = Field(description="implemented, built, designed, owned or led")


class CertificationPick(BaseModel):
    """A certification the job post names, as the CERTIFICATIONS rule says: never printed."""
    # The docstring and descriptions are part of the model's schema, sent with the prompt of every run. Every new run
    # sends the one-line rule (certifications_off.md, since layout 3): the picks are never printed or shown; they only
    # keep names out of the text. A run made before with Settings > Certifications section on sent the other rule, and
    # its picks gave the number of one of the person's own certifications.
    name: str = Field(description=(
        "the certification's official full name, without dash punctuation (for example \"AWS Certified Solutions "
        "Architect Professional\")"))
    issuer: str = Field("", description="the organization that awards it (for example \"Amazon Web Services\")")
    # The number of the person's own certification, in a run made before layout 3 with the section on; -1 otherwise.
    # Always -1 since then, so no longer asked (prompt v57): SkipJsonSchema keeps it out of the model's schema, and an
    # older answer that gives it still loads.
    candidate_index: SkipJsonSchema[int] = -1

    _text = field_validator("name", "issuer", mode="before")(_as_text)

    @field_validator("candidate_index", mode="before")
    @classmethod
    def _number(cls, value):  # null, "" or "none" from a model: not one of the candidate's
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError):
            return -1


class TailorOutput(BaseModel):
    jd_analysis: JDAnalysis
    # Up to 4, best first, decided right after the analysis. Required in the model's schema; the default only serves
    # code that builds an output by hand and older outputs.
    certifications: list[CertificationPick] = Field(default_factory=list, description=(
        "the certifications the CERTIFICATIONS rule asks for, at most 4"))
    # Written before `sections`, so the bullets follow the plan. Required in the model's schema; the default only
    # serves code that builds an output by hand.
    career_plan: list[CareerStep] = Field(default_factory=list)
    sections: TailoredSections

    @field_validator("certifications", mode="before")
    @classmethod
    def _usable_picks(cls, value):
        """A malformed pick is dropped, not the whole draft: the picks are the smallest part of the answer."""
        if not isinstance(value, list):
            return []
        picks = []
        for item in value:
            if isinstance(item, str):  # a bare name
                item = {"name": item}
            try:
                pick = item if isinstance(item, CertificationPick) else CertificationPick.model_validate(item)
            except (ValueError, TypeError):  # pydantic's ValidationError is a ValueError
                continue
            if pick.name.strip() or pick.candidate_index >= 0:
                picks.append(pick)
        return picks


class FillText(BaseModel):
    """2 or 3 new versions of one text of the draft, the best first."""
    ref: str = Field(description="the text's ref as the prompt gives it in [brackets]")
    candidates: list[str] = Field(description="2 or 3 complete new versions of the text, the best first")


class FillLines(BaseModel):
    """The quick line fix's answer (prompt v57, tailor.run_tailor): new versions of only the texts it was asked to
    fix. The app measures each version and keeps the first one that passes its checks."""
    texts: list[FillText]


class TitleChange(BaseModel):
    company_index: int
    job_title: str


class BulletChange(BaseModel):
    company_index: int
    bullet_index: int = Field(
        description="the number in [brackets] before the bullet in the draft, counting from 0 within each employer")
    text: str = Field(description="the complete new bullet, without the [number]")


class SkillChange(BaseModel):
    old: str = Field(description="a skill exactly as the draft lists it")
    new: str = Field(description='what replaces it, or "" to remove it')


class TailorRevision(BaseModel):
    """A fix of a draft: only what changes. Everything left out stays as the draft has it, word for word."""
    headline: str = Field("", description='the complete new headline, or "" to keep the draft\'s')
    specialties: list[str] = Field(default_factory=list, description="the complete new specialties (6 short areas, "
                                                                     "the most important first), or [] to keep the "
                                                                     "draft's")
    summary: str = Field("", description='the complete new summary, or "" to keep the draft\'s')
    titles: list[TitleChange] = Field(default_factory=list, description="only the job titles that change")
    bullets: list[BulletChange] = Field(default_factory=list, description="only the bullets that change")
    skill_changes: list[SkillChange] = Field(default_factory=list, description="only the skills that are replaced")


class CoverLetterOut(BaseModel):
    greeting: str
    paragraphs: list[str]
    closing: str


class JobFacts(BaseModel):
    """What a pasted job post says about who is hiring, where the job is done and what it pays, as the AI reads it."""
    company: str = ""  # the hiring company's name as the post writes it; "" when it names none (never guessed)
    work_mode: Literal["Remote", "Hybrid", "On-site", "Not stated"]
    work_mode_detail: str  # "3 days a week in office", "US only"; "" when the post says nothing more
    salary: str  # as written, with currency and period: "$140,000 - $180,000 a year"; "" when not stated

    @field_validator("company")
    @classmethod
    def _one_company(cls, value: str) -> str:
        """The name the Company box takes: trimmed, and "" when it is too long to be one (over 120 characters)."""
        value = " ".join(value.split())
        return value if len(value) <= 120 else ""


class PickScore(BaseModel):
    """How well one resume fits the job post: its number in the list, and a score from 0 to 100."""
    index: int
    score: int


class ResumePick(BaseModel):
    """The resume that fits the job post best: its number in the list (`choice`), why, in one short sentence
    (`reason`), and a score from 0 to 100 for every resume (`scores`)."""
    # The automatic pick's answer (app/pipeline/pick_resume.py, the Tailor page's "Automatic" choice). The docstring
    # above is part of its schema; this comment is not. A choice that names no resume in the list is a failed pick.
    choice: int
    reason: str
    scores: list[PickScore]


class PickedScore(BaseModel):
    """One candidate resume of an automatic pick and its score (0-100), as the result shows it."""
    profile_id: int
    filename: str
    score: int


class AutoPick(BaseModel):
    """Which uploaded resume the automatic pick chose for a run (the Tailor page's "Automatic" choice, Item 21), and
    why: the AI's one-sentence reason and every candidate's score. `fell_back`: the AI could not pick (an error, no
    answer in time, an answer that names no resume or scores another one higher), so the resume that shares the most
    words with the job post was used; `note` then says so, and the scores are that word match's. `filename`: the file
    name, or "saved profile" for none, with the top job title and upload time when two resumes share it."""
    profile_id: int
    filename: str
    reason: str = ""
    scores: list[PickedScore] = Field(default_factory=list)
    fell_back: bool = False
    note: str = ""


# ---------------------------------------------------------------- merged document
class ResumeExperience(BaseModel):
    company_index: int  # index into Resume.profile.companies
    job_title: str
    bullets: list[str]


class Resume(BaseModel):
    profile: Profile  # fixed facts, copied verbatim from the saved profile
    headline: str
    # Printed after the headline on the line under the name, as far as one line holds them ('Senior Data Engineer |
    # Data Platforms | Streaming Pipelines | Snowflake | Healthcare', app/render/pdf.py title_line); at most 4 from the
    # model since prompt v52, 3 before (rules.clean_specialties). [] in runs saved before prompt v45, which print as
    # they did.
    specialties: list[str] = Field(default_factory=list)
    summary: str
    skills: list[SkillGroup]
    experience: list[ResumeExperience]
    # Printed under CERTIFICATIONS. Since layout 3 (Item 17): every certification the person saved that has not
    # expired, in the Profile page's order (facts.unexpired_certifications). In a run made before it: the model's picks
    # the person has, best for the job first, at most 3 in the two-page layout (most_certifications), 4 before it.
    # Always ones the person has (each is also in profile.certifications). [] in older runs.
    certifications: list[Certification] = Field(default_factory=list)


class CertificationChoice(BaseModel):
    """One of the model's picks for a run made before layout 3 with Settings > Certifications section on: `have` means
    the person has it, so it is printed on the resume (the first 3 of them in the two-page layout,
    most_certifications). The Tailor page listed them with an "I have it" tick; PUT /api/runs/{id}/certifications still
    takes the ticks of such a run. A new run has none."""
    name: str
    issuer: str = ""
    year: str = ""  # earned
    expires: str = ""
    have: bool = False
    url: str = ""  # one of the person's own: its link, printed with it and kept by a tick ("" in runs saved before)


class CoverLetter(BaseModel):
    greeting: str
    paragraphs: list[str]
    closing: str
    company_name: str = ""
    hiring_manager: str = ""


# ---------------------------------------------------------------- checks and run record
class Flag(BaseModel):
    section: str  # headline | summary | skills | experience:<n> | cover_letter
    text: str
    reason: str
    level: Literal["verify", "info"] = "verify"
    # A note on what was added to match the job post (validate.posting_match_flags, added_tool_flags): the post's terms
    # it names (prompt v54). Kept in the run's own flags only: since prompt v55 no page lists them. [] for any other
    # note, and in runs saved before.
    terms: list[str] = Field(default_factory=list)


class Coverage(BaseModel):
    score: float = 0.0  # share of JD keywords found in the resume, 0..1
    found: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    skills_only: list[str] = Field(default_factory=list)  # must-haves listed but not shown in summary or a bullet


class FitStyle(BaseModel):
    """The size step a resume was fitted at (app/pipeline/fit.py styles). The default is the first calibrated step,
    which holds as much text per page as the default before the restyle (10.5 pt, 0.65 in): whatever is laid out with
    a plain FitStyle() keeps its page count. Runs saved before the restyle hold an old step (fit.current_style), and
    may hold `stacked` (each job's title under its company), which is no longer used: it is ignored when they load.
    `spacing` scales the gaps between the body's parts (sections, jobs, bullets, rows; not the header, not letter
    spacing): 1 is the design, and only the ladder's last two steps bring them closer. `inline_skills` puts each skills
    label in line with its values, which then wrap across the full width instead of in the design's column: only the
    ladder's very last step does. Runs saved without these fields load with the design's (1 and False).
    `layout` 1 (runs made since the one-page rule, app/pipeline/page_fit.py): a job's title line and all its bullets
    stay on one page, and an education row reads 'B.S. in Computer Science · School · Town'. 0 (the default, and every
    run saved before): a job keeps only its first bullet with its title line, and 'B.S., Computer Science · School'.
    `layout` 2 (runs made since the two-page layout, prompt v49) is layout 1 with Certifications (at most 3) before
    Education, the education row's graduation date alone on the right ('May 2020'), and, for a run planned on two pages
    for a career of 5 or more jobs, a new page at the job `break_before_job` (its place in the experience: 2, so page 1
    holds only the two most recent jobs). 0 there means no such break: one page, a career of 1-4 jobs, a career too
    long for page 2 to hold its older jobs (page_fit.fit_new), or an older run. Runs saved without these fields load
    with 0. `layout` 3 (every new run since Item 17) is layout 2 with a new Certifications section: every certification
    the person saved that has not expired, in the Profile page's order, each line the name and the issuing company
    (app/render/pdf.py printed_issuer) on the left and an underlined 'Credential' on the right that opens its link
    (credential_line), with no dates and no 'Verify'. `layout` 4 (every new run since Item 18) is the owner's own
    one-page design: EB Garamond in black, the sections in the order Summary, Professional Experience, Education and
    Certifications, Skills, each job's company line (Company.about) after its name, and every certification's name on
    one 'Certifications:' line (app/render/pdf.py classic_sheet). Everything else (the page plan, a whole job on one
    page, the page break of a two-page run) is as in layout 3. Its size ladder has its own sizes
    (fit.CLASSIC_LADDER). `layout` 5 (a Plan B run whose profile has a design read from the upload, Item 20) is layout
    4 in the person's own design (`design`, kept with the run so it prints the same later): its look-alike fonts,
    sizes, colours, margins, line spacing, heading style, bullet symbol and section words in its order
    (app/render/pdf.py own_sheet), with its own ladder: at most 1 pt smaller, then the gaps closer (fit.own_ladder)."""
    font_pt: float = 9.1
    margin_in: float = 0.67
    paper: Literal["Letter", "A4"] = "Letter"
    spacing: float = Field(1.0, gt=0, le=1)
    inline_skills: bool = False
    layout: int = Field(0, ge=0, le=5)
    break_before_job: int = Field(0, ge=0)
    # layout 5's design: the uploaded resume's own look (Profile.design), copied into the run, so a saved run prints
    # the same even after a new upload. None in every other layout
    design: SourceDesign | None = None


class CallTime(BaseModel):
    """One AI call of a run, for the admin."""
    model: str
    # the answer asked for: tailor_output (a draft), fill_lines (the quick line fix, prompt v57), tailor_revision (the
    # rewrite pass), cover_letter
    kind: str
    seconds: float
    input: int = 0  # tokens in
    output: int = 0  # tokens out, thinking included (what is billed)
    thinking: int = 0  # of which thinking, when the provider says
    cache_read: int = 0  # of the tokens in, read from the provider's prompt cache (0 in runs saved before)
    cache_write: int = 0  # ... and written to it
    result: Literal["ok", "stopped", "no answer", "failed", "unusable"] = "ok"


class RunTiming(BaseModel):
    """Where a run's time went, for the admin's line on the Tailor page (never shown to users). No key in it is named
    cover_letter: History finds the runs with a letter by that key in the stored text (COVER_MARK in storage/db.py)."""
    steps: list[tuple[str, float]] = Field(default_factory=list)  # the job's steps in order, as the server log has them
    letter_seconds: float = 0.0  # how long the cover letter took, written alongside the layout (0: none asked for)
    calls: list[CallTime] = Field(default_factory=list)
    # why the draft was asked to be fixed (tailor.run_tailor's refine): "certification", "must-have", "language",
    # "keywords" and "short endings" for a fix that runs past the time limit, else "polish"; [] when none was sent
    # (a polish pass the time limit skipped) and in runs saved before
    rewrite: list[str] = Field(default_factory=list)
    total_seconds: float = 0.0  # from the start of the job until the run is saved (the saving itself not counted)


class TailorResult(BaseModel):
    run_id: int | None = None
    requested_model: str
    served_model: str = ""
    status: Literal["ok", "error"] = "ok"
    error: str = ""
    resume: Resume | None = None
    analysis: JDAnalysis | None = None
    cover_letter: CoverLetter | None = None
    flags: list[Flag] = Field(default_factory=list)
    coverage: Coverage = Field(default_factory=Coverage)
    ats_warnings: list[str] = Field(default_factory=list)
    pages: int = 0
    fits: bool = False
    # The pages the run was planned for (app/pipeline/page_fit.py plan_pages): 1, or 2 for a career of 5 or more jobs
    # (since prompt v49) or when even one bullet per older job does not fit on one. A hand edit (or a certification
    # tick, in a run made before layout 3) fits to it again, in the run's own layout (`style`). 0 in runs saved before:
    # they keep the old fitting (up to two pages, app/pipeline/fit.py).
    page_target: int = 0
    style: FitStyle = Field(default_factory=FitStyle)
    notes: list[str] = Field(default_factory=list)  # what the fit step did (shrunk font, trimmed bullets, ...)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cover_cost_usd: float = 0.0  # cover letters written later for this run (each also has its own dated cost row)
    latency_ms: int = 0
    attempts: int = 1  # model calls made in total (resume + cover letter + any retries)
    retries: int = 0  # times a model was asked again because its answer was unusable
    fallback_chain: list[str] = Field(default_factory=list)  # models tried, in order
    prompt_version: str = ""
    hints: str = ""  # the user's own facts, kept so claim checks can be re-run after manual edits
    facts: str = ""  # facts computed from the profile (years of experience) that were given to the model
    company_name: str = ""  # company the user typed on the tailor form (wins over the one read from the JD)
    # the job post's web address from the Tailor page (checked by the API: http or https only; "" for older runs and
    # for API calls without one): kept for History and the job description file, never sent to the AI
    job_link: str = ""
    jd: str = ""  # the job description this run was made for (a cover letter can be written later from it)
    metrics_mode: str = ""  # the "Numbers in bullets" setting the run was made with ("" for older runs)
    spelling: Literal["", "us", "eu"] = ""  # the Tailor page's US/EU style button ("" for older runs: US)
    # The Tailor page's Plan A / Plan B switch ("A" for older runs). Plan B keeps each job's title as the uploaded
    # resume writes it and builds its bullets from the job's own; an edit, a certification tick (a run made before
    # layout 3) and a new cover letter keep it.
    plan: Literal["A", "B"] = "A"
    # The Tailor page's "Automatic" choice (Item 21): the resume the AI picked for this Plan B run, and why. None for a
    # resume picked by hand, and in runs saved before.
    auto_pick: AutoPick | None = None
    career_plan: list[CareerStep] = Field(default_factory=list)  # how the model spread the JD across the jobs
    # The model's picks in a run made before layout 3 with Settings > Certifications section on: the rows its "I have
    # it" ticks change (PUT /api/runs/{id}/certifications). [] in every new run (it prints every certification the
    # person saved that has not expired), in a run made with the switch off, and in older runs.
    certifications: list[CertificationChoice] = Field(default_factory=list)
    # The certifications the job post names, as the model listed them (every new run, and a run made before layout 3
    # with the switch off). Never printed and never rows to tick: the checks only keep these names out of the text, as
    # they do the rows' names. [] in a run made with the switch on (its rows hold the picks) and in older runs.
    posting_certifications: list[str] = Field(default_factory=list)
    # The jobs' bullets as they were before a tick of a run made before layout 3 removed some to keep its pages ([]
    # when none did): each later tick starts from them again, so unticking brings those bullets back.
    untrimmed: list[ResumeExperience] = Field(default_factory=list)
    created_at: str = ""
    timing: RunTiming | None = None  # where the job's time went (admin only); None in older runs
