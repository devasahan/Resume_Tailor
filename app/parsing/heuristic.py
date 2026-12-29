"""Rule-based extraction of the fixed facts from resume text.

Used when no real model is configured for parsing (and by the offline demo models). It is
best-effort: the Profile page always shows the result for the user to correct before saving.
It also reads the app's own resumes back: job lines title first ("Data Engineer · Northwind Labs ·
Remote   Mar 2022 – Present") and, in resumes made before the restyle, company first ("Northwind
Labs | Data Engineer | Remote   Mar 2022 - Present").
"""
from __future__ import annotations

import re
from typing import NamedTuple
from urllib.parse import urlsplit

from ..pipeline.facts import parse_point
from ..pipeline.validate import same_certification
from ..render.pdf import web_link
from ..schemas import (
    BULLET_MARK,
    CODE_SITE,
    EMAIL_RE,
    Certification,
    Company,
    Contact,
    Education,
    Profile,
    bullet_cuts,
    job_bullets,
)

PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")
LINKEDIN_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/[\w\-/%.]+", re.IGNORECASE)
# The person's own sites, as found in a line: a GitHub or GitLab address, with or without https:// and www. (_github);
# and any other address written with http(s):// or www. (a portfolio: _website).
CODE_SITE_RE = re.compile(r"(?<![\w@./-])(?:https?://)?(?:www\.)?(?:github|gitlab)\.com/[\w\-./%~]+", re.IGNORECASE)
WEB_RE = re.compile(r"(?<![\w@./-])(?:https?://|www\.)[\w-]+(?:\.[\w-]+)+(?::\d+)?(?:[/?#][\w\-./%~?#=&+@:!$*]*)?",
                    re.IGNORECASE)
# An address written without http(s):// or www., as the app's own files print the website ('taylorquinn.dev'): a host
# with a dot and an ending in small letters (never '.js': 'Node.js'), maybe a path. Too like other text to read
# anywhere but on a contact line (_bare_site).
BARE_SITE_RE = re.compile(r"(?:[\w-]+\.)+(?!js\b)[a-z]{2,}(?:/[\w\-./%~?#=&+:!$*]*)?")
_SITE_ITEMS = re.compile(r"\s*[|•·—–,;]\s*|\s+-\s+|\s{2,}")  # what parts a header line's items, commas too
# A label before an address: words only ('GitHub: ', 'Portfolio: ', 'Personal site: '), never 'https:' or a host's
_SITE_LABEL = re.compile(r"[^\W\d_](?:[^\W\d_]|[ '&/-]){0,24}?\s*:\s*(?!//)")
_SHORT_LABEL = re.compile(r"[^\W\d_]+(?:[ '&/-][^\W\d_]+)?\s*:\s*(?!//)")  # one or two words: 'Personal site: '
# The words of a label that names a site ('Website:', 'Personal website:', 'Portfolio/Blog:', 'GitHub:'), not
# something else that has a dot in it ('Skype: taylor.quinn')
_SITE_WORDS = frozenset({"website", "web", "site", "personal", "portfolio", "blog", "homepage", "home", "page", "url",
                         "github", "gitlab", "online", "my", "own"})
# A web address with or without http(s)://, as an item of a line of links (_reads_as_sentence)
_ADDRESS = re.compile(r"(?:https?://)?[\w-]+(?:\.[\w-]+)+(?::\d+)?(?:[/?#]\S*)?", re.IGNORECASE)
LOCATION_RE = re.compile(r"\b([A-Z][A-Za-z.' -]+,\s*(?:[A-Z]{2}|[A-Z][a-z]+(?: [A-Z][a-z]+)?))\b")
_TOWN_AND_STATE = re.compile(r",\s*[A-Z]{2}$")  # a place no company is named like: 'Austin, TX' (not 'Rivera, Quinn')

# A month, cut short or in full ('Sep', 'Sept.', 'September'): at most six letters after its first three, as a longer
# run makes the date patterns slow ('janjanjan...': their time grows with the square of the run)
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]{0,6}\.?"
_POINT = rf"(?:{_MONTH}\s+\d{{4}}|\d{{1,2}}/\d{{4}}|\d{{4}})"
DATE_RANGE_RE = re.compile(
    rf"({_POINT})\s*(?:-|–|—|to)\s*({_POINT}|Present|Current|Now|Today)", re.IGNORECASE
)
POINT_RE = re.compile(rf"(?<![\w/]){_POINT}(?![\w/])", re.IGNORECASE)
_PRESENT = ("present", "current", "now", "today")
MODE_RE = re.compile(r"\b(Remote|On-?site|Hybrid)\b", re.IGNORECASE)
_MODE_WORD = re.compile(r"\s*\(?\b(?:Remote|On-?site|Hybrid)\b\)?", re.IGNORECASE)  # to take it out of a part
SEPARATOR_RE = re.compile(r"\s*[|•·—–]\s*|\s+-\s+")
_DOT = re.compile(r"\s+·\s+")  # the app's own separator between a job line's parts: 'Title · Company · Place · Mode'
# A run of tabs (and the spaces around it), or of more than three spaces: one gap. Long runs of white space make some
# of the patterns below slow (their time grows with the square of the run).
_GAPS = re.compile(r"\s*\t\s*|\s{4,}")
# The gap a tab leaves between two items on a line, and a narrower one ('Austin,  TX' keeps its spaces)
_WIDE_GAP = re.compile(r"(?<!,)\s{3,}")
_GAP = re.compile(r"(?<!,)\s{2,}")

EXPERIENCE_HEAD = re.compile(
    r"^(?:work |professional |employment )?(?:experience|history)|^employment", re.IGNORECASE
)
EDUCATION_HEAD = re.compile(r"^education", re.IGNORECASE)
OTHER_HEAD = re.compile(
    r"^(skills|summary|profile|objective|projects|awards|languages|"
    r"publications|references|interests|technical skills|core competencies)\b",
    re.IGNORECASE,
)
# Sections that often follow the certifications, so they end that section (only that one: inside a job,
# "Achievements:" is a sub-heading, never the end of Experience). The whole line must match.
OTHER_FULL = re.compile(
    r"^(?:honou?rs(?:\s+(?:&|and)\s+awards)?|awards\s+(?:&|and)\s+honou?rs|achievements|accomplishments|"
    r"(?:extracurricular\s+)?activities|affiliations|(?:professional\s+)?memberships|courses|coursework|training|"
    r"professional\s+development|volunteer(?:ing)?(?:\s+(?:experience|work))?|leadership(?:\s+experience)?|"
    r"additional\s+information|hobbies|patents|presentations|military\s+service|"
    r"community\s+(?:involvement|service))$",
    re.IGNORECASE,
)
_CERTS = r"(?:(?:professional\s+)?certifications?|certificates?|credentials|licen[cs]es?)"
_CERT_PAIR = rf"{_CERTS}(?:\s*(?:&|and)\s*{_CERTS})?"
CERT_HEAD = re.compile(rf"^{_CERT_PAIR}$", re.IGNORECASE)  # the whole line: "Certificate in Data Analytics" is none
# 'Certifications & Training', 'Certifications / Licenses', 'Certifications (Selected)', 'Certifications and Awards'
CERT_HEAD_JOINED = re.compile(rf"^{_CERTS}\s*(?:[&/,(+]|and\b)", re.IGNORECASE)
# "Certifications: AWS SAA, CKA" (not "Certificates:", which in a skills list means TLS certificates)
CERT_INLINE = re.compile(
    rf"^(?:(?:professional\s+)?certifications?|credentials|licen[cs]es?)(?:\s*(?:&|and)\s*{_CERTS})?\s*:\s*(\S.*)$",
    re.IGNORECASE)
CERT_WORD = re.compile(r"\bcertif|\blicen[cs]e|\bcredential", re.IGNORECASE)
# A line that reads as a credential, in a section that mixes certifications with something else
_CREDENTIAL_LINE = re.compile(
    r"\b(?:certif\w*|licen[cs]\w*|credential|associate|professional|expert|practitioner|specialist|fundamentals|"
    r"foundations?|administrator|architect|developer|engineer|master|belt|auditor)\b", re.IGNORECASE)
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9+]{1,6}\b")
# Only these words make a numbered line between a table's rows a certification, not a role title
_TITLE_IS_CREDENTIAL = re.compile(
    r"\b(?:certif\w*|licen[cs]\w*|credential|associate|professional|expert|practitioner|specialist|fundamentals|"
    r"foundations?)\b", re.IGNORECASE)
# A certification's dates: the date it was earned, after a separator or a word such as "Issued" ("Mar 2023", "2021"),
# and the end of a range, the date it expires ("- Mar 2026"; "- Present" or "No Expiration" is none). A number inside
# a name ("Windows Server 2016", "ISO 9001") is not a date.
_CERT_YEAR = rf"(?:{_MONTH}\s+)?(?:19|20)\d{{2}}"
_CERT_DATE = rf"(?:{_CERT_YEAR}|\d{{1,2}}/(?:19|20)\d{{2}})"  # also '03/2026', as a pasted table may give it
_RANGE_END = rf"(?:\s*(?:-|–|—|to)\s*({_CERT_YEAR}|present|current|no\s+expiration(?:\s+date)?))?"
CERT_DATE_RE = re.compile(
    rf"(?:\s*[,|(]|\s+[-–—]|\s*\b(?:issued|earned|obtained|awarded|completed|since)\b:?)\s*({_CERT_YEAR})"
    rf"{_RANGE_END}\s*\)?",
    re.IGNORECASE,
)
# The date it expires, said in words: 'Expires Jan 2026', 'expiry: 2026', 'valid until Dec 2025', '(exp. 2027)'
_EXPIRES_RE = re.compile(
    rf"(?:\s*[,|(·]\s*|\s+)?\b(?:expires?|expiry|expiration(?:\s+date)?|exp\.|valid\s+(?:until|through|thru|till))"
    rf"(?:\s+on)?\s*:?\s*({_CERT_DATE})\s*\)?",
    re.IGNORECASE,
)
# A month by its name, in full or cut short ('Mar', 'March', 'Sept.'), never a word that starts like one ('Marketing')
_MONTH_NAME = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
               r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?")
_ROW_DATE = rf"(?:(?:{_MONTH_NAME}\s+|\d{{1,2}}/)?(?:19|20)\d{{2}})"
# A row's own dates at its end, after the issuer: 'Name · Issuer   Mar 2023 – Mar 2026', 'Name | Issuer   2020' (the
# app's rows; see _row_dates for when they count)
_TRAILING_DATES = re.compile(
    rf"\s({_ROW_DATE})(?:\s*(?:-|–|—|to)\s*({_ROW_DATE}|present|current|no\s+expiration(?:\s+date)?))?\s*$",
    re.IGNORECASE,
)
_BARE_YEAR = re.compile(r"(?:19|20)\d{2}")
_DATE_WORD = re.compile(r"\b(?:issued|earned|obtained|awarded|completed|since)\b:?$", re.IGNORECASE)  # before a date
# The separators between a row's fields, with a space on each side: a dash or a dot inside a name never counts
_ROW_SEPARATOR = re.compile(r"\s[·|]\s")
# A link where a certification's field starts, as a line of the Profile page's box, an uploaded list or a resume ends
# with one ('..., 2024, https://www.credly.com/badges/...'): a web address with http(s):// or www., or a host in small
# letters and a path ('credly.com/badges/...', never 'Node.js/Express' or 'Socket.io/Redis'), or another scheme
# ('javascript:', 'data:') or a broken one ('https//www...', '//www...'), which is never kept. A scheme counts only with
# no space after its colon, so a name such as 'JavaScript: The Advanced Concepts' or 'Big Data: Hadoop and Spark
# Developer' is no link. A field starts the line, or comes after a space, a comma, '|', '·' or a bracket.
_LINK_START = re.compile(r"(?:^|(?<=[\s,|·(\[<]))(?:(?i:(?:https?|javascript|vbscript|data|file|mailto|ftp):(?=\S)"
                         r"|https?//(?=\S)|www\.)|//(?=[a-z0-9-]+\.)|(?:[a-z0-9-]+\.)+(?!js\b)[a-z]{2,}/)")
# a link written with its scheme (maybe broken) or www., not a bare host and path
_SCHEMED = re.compile(r"(?i:[a-z]+:|https?//|//|www\.)")
_BARE_WWW = re.compile(r"(?i:www\.)[\w-]+(?:\.[\w-]+)+\.?")  # 'www.scrum.org' with no path: an issuer's name
_FIELD_END = re.compile(r"\s[|·]\s|\t| {3}")  # where a link's field ends: a separator, a tab or a gap
# Dates alone after a link and one space, as an upload of the app's own PDF reads a certification's row (its 'Verify'
# read as the link, then one space, then the dates on the right): ' Mar 2025 – Mar 2028', ' Expires Mar 2027'
_DATES_AFTER_LINK = re.compile(
    rf"\s(?:expires?\s+)?{_ROW_DATE}(?:\s*(?:-|–|—|to)\s*(?:{_ROW_DATE}|present|current))?\s*$", re.IGNORECASE)
_CLOSING = {"(": ")", "[": "]", "<": ">"}
# The words a person writes before a certification's link, never part of a field: 'Verify: ...', 'Credly: ...',
# 'Credential URL ...', 'Verify at ...', '(Show credential: ...)'. A single word counts only with its colon, so an
# issuer named 'Credly' before a link stays.
_LINK_LABEL = re.compile(
    r"(?:^|(?<=[\s,|·(\[]))(?P<open>[(\[])?\s*"
    r"(?:(?:verify|verification|validate|validation|credly|badge|link|url)\s*:"
    r"|(?:verify|validate)\s+(?:at|here)\s*:?|(?:credential|certificate|certification|badge|verification)\s+"
    r"(?:url|link|id)\s*:?|(?:see|show)\s+credential\s*:?)\s*$", re.IGNORECASE)
LABEL_ROOM = 80  # characters before a link searched for its label: the longest label with its bracket and spaces fits
MAX_LINK_TRIES = 8  # link-like fields of one line looked at, from its end: a certification's line has one or two


def take_link(line: str) -> tuple[str, str]:
    """(the link a certification's line gives, as written, or "" for none; the line without it). The link is the last
    field that starts as one (_LINK_START), up to the field's end: a space inside it stays in it, so a link written
    with a space is one link that cannot be opened, unless only dates follow that space to the end of the line. A full
    stop or a comma after it, a bracket around it and a label before it ('Verify:', 'Credential URL', _LINK_LABEL)
    are no part of it. No link is taken from inside a name: a host and a path with more words after it in its field
    ('Socket.io/WebSockets Fundamentals'), or a bracket closed before the line's other fields ('Name (aws.amazon.com/
    certification), Issuer, 2023'); nor a bare 'www.' host, an issuer's name. The fields around it keep their
    separators, and dates after it get the gap a row has before its dates. Only the line's last MAX_LINK_TRIES fields
    that start as a link are looked at, and only LABEL_ROOM characters before one for its label, so a long or crafted
    line is read at once."""
    for found in reversed(list(_LINK_START.finditer(line))[-MAX_LINK_TRIES:]):
        start = found.start()
        stop = _FIELD_END.search(line, start)
        field = line[start:stop.start() if stop else len(line)].rstrip()
        first = field.split()[0]
        tail = field[len(first):]
        alone = not tail.strip() or (not stop and bool(_DATES_AFTER_LINK.match(tail)))
        opener = line[start - 1] if start else ""
        closing = _CLOSING.get(opener, "")
        head = line[:start - 1] if closing else line[:start]
        label = _LINK_LABEL.search(line, max(0, start - LABEL_ROOM), start)  # its look-behind sees the letter before
        if label:  # 'Verify: <link>', '(Credly: <link>)': the label goes with the link
            closing = closing or _CLOSING.get(label.group("open") or "", "")
            head = line[:label.start()]
        shut = line.find(closing, start) if closing else -1
        if shut != -1 and not _only_dates(line[shut + 1:]):
            continue  # a bracket closed before the line's other fields: part of a name, as written
        if not alone and not _SCHEMED.match(line, start):
            continue  # a host and a path inside a name ('Socket.io/WebSockets Fundamentals'), no link
        if alone and _BARE_WWW.fullmatch(first.rstrip(".,;" + closing)):
            continue  # 'www.scrum.org': the issuer's name, as a bare 'credly.com' is
        break
    else:
        return "", line
    end = start + (len(first) if alone else len(field))
    link = line[start:end]
    if closing and link.endswith(closing):
        link = link[:-1]
    link = link.rstrip(".,;")
    before = head.rstrip(" \t,;:|·-–—")
    after = line[end:].removeprefix(closing)
    if after.strip() and not (after.startswith(("   ", "\t")) or _FIELD_END.match(after)):
        after = "   " + after.strip()  # dates after the link and one space
    return link, (before + after if before.strip() else after.lstrip(" \t,;:|·-–—"))


def _only_dates(text: str) -> bool:
    """True when `text` (what follows a link's closing bracket) is empty or only dates, after its separators."""
    text = text.strip(" \t,;:|·-–—")
    return not text or bool(_DATES_AFTER_LINK.match(" " + text))


# The rest of a link that a narrow page wrapped onto the next line: one piece of a web address, with a digit, at least
# 8 characters long ('00000000-0000-4000-8000-000000000001', 'ABCDE12345'), never dates alone ('2024-2027')
_LINK_REST = re.compile(rf"(?!{_ROW_DATE}(?:[-–]{_ROW_DATE})?$)(?=\S*\d)[\w.~%/?#&=+-]{{8,}}")
MAX_JOINED_LINK = 300  # characters: a link is joined no longer than a saved one can be (app/main.py MAX_LINK_CHARS)


def _joined_links(lines: list[str]) -> list[str]:
    """The lines, each that ends with a link cut at a '/' or a '-' ('https://www.credly.com/badges/', as a resume that
    prints the whole address wraps it) joined with the next line when that line is the rest of the link (_LINK_REST),
    so the link is read whole and its rest is no certification of its own, up to MAX_JOINED_LINK characters. A site's
    own address ('https://taylorquinn.dev/') is no cut link."""
    joined: list[str] = []
    for line in lines:
        rest = line.strip()
        if joined and _LINK_REST.fullmatch(rest):
            link = take_link(joined[-1])[0]
            before = rest.startswith(("/", "-"))  # cut before the '/' or the '-'
            cut = (link.endswith(("/", "-")) or before) and len(link) + len(rest) <= MAX_JOINED_LINK
            address = web_link(link) if cut and joined[-1].rstrip().endswith(link) else ""
            if address and (before or urlsplit(address).path.strip("/")):
                joined[-1] = joined[-1].rstrip() + rest
                continue
        joined.append(line)
    return joined


def certification_url(value: str) -> str:
    """A certification's link as it is kept: as written, trimmed, when it is a link the box reads back at the end of a
    line (take_link: never a bare host such as 'credly.com', which is an issuer's name) and a web address the files
    can open (pdf.web_link, the Links box's test); "" for anything else."""
    value = value.strip()
    link, rest = take_link(value)
    return value if value and link == value and not rest.strip() and web_link(value) else ""


def _kept_link(link: str, refused: list[str] | None) -> str:
    """certification_url of a link a line gave ("" for none); one that cannot be kept is added to `refused`."""
    url = certification_url(link)
    if link and not url and refused is not None:
        refused.append(link)
    return url


def _expiry(end: str | None) -> str:
    """The end of a date range, or an Expires cell, as an expiry date: a date ('Mar 2026', '03/2026', '2026'), never
    'Present' or 'No Expiration'."""
    end = (end or "").strip()
    if not end or end.lower() in ("present", "current", "now", "today"):
        return ""
    return end if parse_point(end, is_end=True) is not None else ""
_ISSUED_LINE = re.compile(r"^(?:issued|earned|obtained)\b", re.IGNORECASE)
# A date that comes first: '2021 | AWS Certified Developer', 'Mar 2023 - Mar 2026 · Certified Kubernetes Administrator'
_LEAD_DATE = re.compile(
    rf"^\(?({_CERT_YEAR})\)?{_RANGE_END}\s*(?:[|,·:]|\s[-–—])\s*",
    re.IGNORECASE)
_SKIP_CERT_LINE = re.compile(
    r"^(?:expired|no\s+expiration|credential\s+(?:id|url)|(?:see|show)\s+credential)\b",
    re.IGNORECASE,
)
SCHOOL_RE = re.compile(r"\b(University|College|Institute|School|Academy|Polytechnic)\b", re.IGNORECASE)
DEGREE_RE = re.compile(
    r"\b(Bachelor|Master|B\.?\s?S\.?c?|M\.?\s?S\.?c?|B\.?A\.?|M\.?A\.?|MBA|Ph\.?D|Associate|Diploma|Doctorate)\b",
    re.IGNORECASE,
)

# The word a job title ends with: 'Senior Data Engineer', 'Product Owner', 'Founder & CEO'
_ROLE_NOUNS = (
    "engineer|developer|programmer|architect|administrator|admin|analyst|scientist|researcher|designer|manager|"
    "director|lead|head|officer|executive|president|founder|owner|partner|consultant|specialist|strategist|"
    "coordinator|associate|assistant|technician|technologist|intern|trainee|apprentice|fellow|student|recruiter|"
    "sourcer|accountant|auditor|controller|bookkeeper|actuary|underwriter|economist|statistician|nurse|physician|"
    "therapist|pharmacist|counsel|counselor|counsellor|attorney|lawyer|paralegal|teacher|instructor|lecturer|"
    "professor|tutor|trainer|coach|educator|editor|writer|copywriter|journalist|producer|marketer|representative|rep|"
    "agent|advisor|adviser|supervisor|superintendent|planner|buyer|clerk|receptionist|secretary|operator|mechanic|"
    "electrician|inspector|investigator|contractor|freelancer|generalist|evangelist|advocate|liaison|facilitator|"
    "sre|sdet|dba|ceo|cto|cfo|coo|cio|ciso|cmo|cpo"
)
# ... then maybe a level ('II', '3', 'L5') and a note in brackets ('(Contract)', its ')' maybe cut off by the split)
TITLE_END_RE = re.compile(
    rf"\b(?:{_ROLE_NOUNS})(?:\s+(?:i{{1,3}}|iv|v|[1-5]|l\d))?(?:\s*\([^()]*\)?)?$", re.IGNORECASE
)
# A title that starts with its rank: 'Head of Data', 'Senior Director of Engineering', 'VP Sales', 'Chief of Staff'
TITLE_START_RE = re.compile(
    r"^(?:(?:senior|sr\.?|deputy|associate|assistant|interim|acting|executive)\s+)?"
    r"(?:(?:head|director|manager|vp|vice\s+president|chief|member|dean|professor)\s+of\b|"
    r"[sea]?vp\b|vice\s+president\b|chief\s+\w)",
    re.IGNORECASE,
)
# The one comma a title may hold, right after its rank: 'VP, Engineering', 'Senior Manager, Data Engineering'
_RANK_COMMA_RE = re.compile(r"^(?:senior\s+)?(?:[sea]?vp|vice\s+president|director|head|manager)\s*,\s", re.IGNORECASE)
# What only a company has: 'Inc.', 'LLC', 'Ltd', 'Corp', 'plc', 'GmbH', '& Co.', a web address ('lead.io'). Not
# '.net': 'ASP.NET Developer' is a title.
COMPANY_MARK_RE = re.compile(
    r"\b(?:inc|llc|ltd|limited|corp|corporation|plc|gmbh|llp|pvt|pty)\b|&\s*co\b|\bco\.(?=\s|$)|"
    r"\.(?:com|io|ai|org|co|dev|app)\b",
    re.IGNORECASE,
)
# A sub-heading inside a job, never its company (the whole line): 'Key Responsibilities', 'Achievements', 'Tech Stack'
_JOB_SUB_HEADING = re.compile(
    r"(?:key\s+|main\s+|major\s+|selected\s+|notable\s+)?(?:responsibilities|achievements|accomplishments|highlights|"
    r"projects|duties|results|impact|contributions|overview|summary|technologies|tools|tech(?:nology)?\s+stack|"
    r"environment|skills|clients)",
    re.IGNORECASE,
)
# Small words a name keeps in small letters: 'Bank of America', 'Procter & Gamble'
_NAME_LINKS = frozenset({"of", "and", "the", "for", "at", "in", "on", "de", "la", "le", "du", "da", "di", "der", "von",
                         "van", "y", "&", "+"})
# One date at the end of a job line, when only the start or the end is known: '... · Remote   Present'
_LONE_DATE = re.compile(rf"\s({_POINT}|Present|Current)\s*$", re.IGNORECASE)


def _normalize_mode(text: str) -> str:
    low = text.lower().replace("-", "")
    return {"remote": "Remote", "onsite": "Onsite", "hybrid": "Hybrid"}.get(low, "")


def _reads_as_title(part: str) -> bool:
    """True when a part of a job line reads as a job title: it ends with a role, maybe with a level ('Senior Data
    Engineer', 'Data Engineer II', 'Software Engineer (Contract)'), or starts with a rank ('Head of Data', 'VP Sales').
    Never for a company ('Acme Consulting LLC', 'lead.io', 'The Lakeside Economist': no title starts with 'The') or a
    part holding more than a title ('Graduate Analyst, Initech, Leeds', as a line split only by commas has it)."""
    text = part.strip(" ,;:")
    if not text or COMPANY_MARK_RE.search(text) or text.lower().startswith("the "):
        return False
    if "," in text:  # only a rank's own comma ('VP, Engineering')
        return text.count(",") == 1 and bool(_RANK_COMMA_RE.match(text))
    return bool(TITLE_START_RE.match(text) or TITLE_END_RE.search(text))


def _capitalized(text: str) -> bool:
    """True when each word has a capital letter or a digit, apart from small linking words: a name or a title, not a
    sentence ('Built the data platform')."""
    return all(word.lower() in _NAME_LINKS or any(ch.isupper() or ch.isdigit() for ch in word) for word in text.split())


def _reads_as_name(text: str) -> bool:
    """True when a line reads as a name ('Bluefin Commerce', 'Bank of America', 'eBay'), not a sentence: a few
    capitalized words."""
    return 1 <= len(text.split()) <= 8 and _capitalized(text)


def _is_header(line: str, title_check: bool = True) -> str | None:
    bare = line.strip(" :").strip()
    if len(bare) > 40:
        return None
    # A job title is no heading, alone or leading its job line ('Experience Designer', 'History Teacher · Lakeside
    # High   2019 – 2021'): the app's own job lines start with the title, and a dated ' · ' line is one whatever its
    # title says ('Education Aide · Contoso   2019 – 2021'). A word in capitals before other text is a side label run
    # into the first line beside it ('EXPERIENCE Senior Data Engineer'), so it still starts a section; one in title case
    # ('Experience Senior Data Engineer') does only without `title_check` (see parse_resume_text).
    if _DOT.search(bare) and (DATE_RANGE_RE.search(bare) or _LONE_DATE.search(bare)):
        return None
    side_label = bool(bare) and bare.split()[0].isupper() and not bare.isupper()
    # without `title_check`, only an Experience heading on a line with no dates may lead a title
    relaxed = not title_check and EXPERIENCE_HEAD.match(bare) and not DATE_RANGE_RE.search(bare)
    if not relaxed and not side_label and _reads_as_title(
            SEPARATOR_RE.split(DATE_RANGE_RE.sub(" ", bare), maxsplit=1)[0]):
        return None
    if CERT_HEAD.match(bare):
        return "certifications"
    if CERT_HEAD_JOINED.match(bare):  # 'Certifications & Training': each line goes where it belongs
        return "education_and_certifications" if re.search(r"\beducation\b", bare, re.IGNORECASE) \
            else "certifications_and_more"
    if EXPERIENCE_HEAD.match(bare):
        return "experience"
    if EDUCATION_HEAD.match(bare):  # "Education & Certifications": each line goes where it belongs
        return "education_and_certifications" if CERT_WORD.search(bare) else "education"
    if OTHER_HEAD.match(bare):
        return "other"
    return None


def section_heading(line: str) -> str | None:
    """What a resume line heads, as the rules reader finds its sections: 'experience', 'education',
    'education_and_certifications', 'certifications', 'certifications_and_more' or 'other' (Summary, Skills, Projects
    and the like); None for a line that is no section heading. The design reader (app/parsing/design.py) finds the
    headings with it."""
    return _is_header(line)


def _reads_as_credential(line: str) -> bool:
    return bool(_CREDENTIAL_LINE.search(line) or _ACRONYM.search(line))


def _split_sections(lines: list[str], title_check: bool = True) -> tuple[list[str], dict[str, list[str]]]:
    head: list[str] = []
    sections: dict[str, list[str]] = {"experience": [], "education": [], "certifications": [], "other": []}
    current: str | None = None
    for line in lines:
        inline = CERT_INLINE.match(_LIST_MARK.sub("", line.strip())) if current != "experience" else None
        if inline:  # a list on the heading's own line belongs to it; the section around it goes on
            sections["certifications"] += [part for part in re.split(r"\s*[,;]\s*", inline.group(1)) if part]
            continue
        kind = _is_header(line, title_check)
        if kind is None and current in ("certifications", "certifications_and_more", "education_and_certifications") \
                and OTHER_FULL.match(line.strip(" :").strip()):
            kind = "other"  # the section after the certifications
        if kind:
            current = kind
            continue
        if current == "education_and_certifications":
            sections["certifications" if CERT_WORD.search(line) else "education"].append(line)
        elif current == "certifications_and_more":
            sections["certifications" if _reads_as_credential(line) else "other"].append(line)
        else:
            (sections[current] if current else head).append(line)
    return head, sections


def _titled_job_line(text: str) -> bool:
    """True when text reads as a job line without its dates: parts split by ' · ' or ' | ', the first or the second of
    them a job title ('Data Engineer · Northwind Labs · Remote', 'Northwind Labs | Data Engineer')."""
    if not _ROW_SEPARATOR.search(text):
        return False
    parts = [part.strip(" ,()") for part in SEPARATOR_RE.split(text) if part.strip(" ,()")]
    return len(parts) >= 2 and any(_reads_as_title(part) for part in parts[:2])


def _job_dates(line: str) -> tuple[str, str, str] | None:
    """(the line without its dates, start, end) for a job's dated line: a range with any dash ('Mar 2022 – Present',
    '2019 - 2021'), or one date ending a job line whose start or end is not known ('Data Engineer · Northwind Labs ·
    Remote   Present': the end). None for any other line, such as a bullet whose words around the range read as a
    sentence ('• Led the 2019 – 2021 move to AWS.', '• Scaled the API from 2000 to 9000 requests per second.'), not as
    a job ('• Northwind Labs — Data Engineer (2019 – 2021)')."""
    match = DATE_RANGE_RE.search(line)
    if match:
        # without its list mark ('* Northwind Labs', a PDF's Word bullet U+F0B7), which is no part of the employer
        rest = _LIST_MARK.sub("", line[: match.start()] + " " + line[match.end() :]).strip(" ,;|-–—•·()")
        text = re.sub(r"\([^()]*\)?", " ", SEPARATOR_RE.sub(" ", rest))  # judged without notes in brackets and signs
        if _LIST_MARK.match(line) and not _capitalized(" ".join(w for w in text.split() if any(c.isalpha() for c in w))):
            return None
        start, end = match.group(1).strip(), match.group(2).strip()
    else:
        lone = _LONE_DATE.search(line)
        if not lone or _LIST_MARK.match(line) or not _titled_job_line(line[: lone.start()]):
            return None
        rest, start, end = line[: lone.start()].strip(" ,;|-–—•·()"), "", lone.group(1).strip()
    return rest, start, "Present" if end.lower() in _PRESENT else end


def _job_parts(text: str) -> tuple[list[str], str, str]:
    """A job line's parts without its dates: (the parts kept, in order; location; work mode). A work mode in any part
    ('Remote', '(Hybrid)') is the mode; a place ('Dallas, TX') after the first part is the location. The app's own
    line is split only at its ' · ', so a title keeps its dash ('Engineer – Data Platform'), and its place is the last
    part that reads as one: a company before it may look like a place too ('Associate · Rivera, Quinn · New York,
    NY')."""
    dotted = bool(_DOT.search(text))
    mode = ""
    named: list[str] = []
    for part in (p.strip(" ,()") for p in (_DOT if dotted else SEPARATOR_RE).split(text)):
        found = MODE_RE.search(part)
        if found:
            mode = _normalize_mode(found.group(1))
            part = _MODE_WORD.sub("", part).strip(" ,-()")
        if part:
            named.append(part)
    places = [index for index, part in enumerate(named) if index and LOCATION_RE.fullmatch(part)]
    if dotted:
        places = places[-1:]
    location = named[places[-1]] if places else ""
    return [part for index, part in enumerate(named) if index not in places], location, mode


def _rest_of_job_line(line: str | None, need_company: bool) -> tuple[str, str, str] | None:
    """What a title-first job line too long for one line left for the line under it, as (company, location, mode):
    'Bluefin Commerce · Dallas, TX · Onsite' under a title alone, 'Dallas, TX · Onsite' under a title and its company.
    None when that line is anything else: a bullet, a dated line, a sub-heading ('Achievements:', 'Key Projects'), a
    sentence, another title (an old layout's title under its company), or (under a company) no place or work mode. A
    sentence that names a work mode is a bullet, as a Word file gives it without its mark ('Built a hybrid cloud
    platform.')."""
    if (not line or line.endswith(":") or _LIST_MARK.match(line) or _JOB_SUB_HEADING.fullmatch(line)
            or DATE_RANGE_RE.search(line) or POINT_RE.search(line)):
        return None
    dotted = bool(_DOT.search(line))
    mode = ""
    parts: list[str] = []
    for part in (p.strip(" ,()") for p in (_DOT if dotted else SEPARATOR_RE).split(line)):
        found = MODE_RE.search(part)
        if found and not mode:  # 'Onsite', or in a part: 'Contoso Systems, Remote', 'Hybrid (3 days onsite)'
            mode = _normalize_mode(found.group(1))
            # what the part says besides the mode and a note in brackets: a sentence is a bullet ('Led a remote team.')
            words = _MODE_WORD.sub("", re.sub(r"\([^()]*\)?", "", part)).strip(" ,-()")
            if words and not _reads_as_name(words):
                return None
            part = _MODE_WORD.sub("", part).strip(" ,-()")
        if part:
            parts.append(part)
    # the place is the first part that reads as one; in the app's own line its last ('Rivera, Quinn · New York, NY')
    places = [index for index, part in enumerate(parts) if LOCATION_RE.fullmatch(part)]
    place = (places[-1] if dotted else places[0]) if places else -1
    company = location = ""
    others = 0
    for index, part in enumerate(parts):
        if index == place:
            location = part
        elif need_company and not company and not others:  # the company comes first
            if ":" in part or not _reads_as_name(part) or _reads_as_title(part):
                return None
            company = part
        else:
            others += 1
    return (company, location, mode) if (company or location or mode) and others <= 1 else None


def _take_rest(company: Company, rest: tuple[str, str, str]) -> bool:
    """Fill what the employer's dated line left out from the line under it; True when that line gave anything."""
    name, location, mode = rest
    taken = False
    if name:  # under a title alone: the company's own name, in place of the title
        company.name, taken = name, True
    if location and not company.location:
        company.location, taken = location, True
    if mode and not company.mode:
        company.mode, taken = mode, True
    return taken


def _plain_order(first: str, second: str) -> int:
    """How a job line's first two parts plainly read: 1 the title first ('Data Engineer · Northwind Labs', 'Barista ·
    Fabrikam Inc.'), -1 the company first ('Northwind Labs · Data Engineer', 'Fabrikam Inc. · Barista'), 0 when no
    part has a company mark and both or neither read as a title ('Scrum Master · Northwind Labs')."""
    if COMPANY_MARK_RE.search(first):
        return -1
    if COMPANY_MARK_RE.search(second):
        return 1
    return int(_reads_as_title(first)) - int(_reads_as_title(second))


def _stacked_order(part: str, under: str) -> int:
    """How a dated line holding one part and the line under it plainly read: 1 a title over its company ('Senior Data
    Engineer   2019 – 2021' over 'Northwind Labs'), -1 a company over its title ('Northwind Labs   2019 – 2021' over
    'Senior Data Engineer'), 0 when neither reads as a title."""
    if _reads_as_title(part):
        rest = _rest_of_job_line(under, need_company=True)
        return 1 if rest and rest[0] else 0
    if _job_dates(under) is None and not _LIST_MARK.match(under):
        return -1 if _reads_as_title(SEPARATOR_RE.split(under, maxsplit=1)[0]) else 0
    return 0


class _Layout(NamedTuple):
    """How the Experience section lays its jobs out, by votes of the lines that show it plainly (_section_layout)."""
    dots: int  # its ' · ' job lines: > 0 the title first, < 0 the company first, 0 when no line decides or tied
    dotted: bool  # True when it has a dated ' · ' line
    stacks: int  # its dated lines holding one part: > 0 a title over its company, < 0 a company over its title
    own: int = 0  # the part of `dots` voted by ' · ' lines with their dates on the next line (never the app's)


def _broken_app_line(kept: list[str], dotted: bool, under: str) -> bool:
    """True when a dated line holding only `kept` (a title, or a title and company joined by ' · ': `dotted`) is the
    app's line too long for the page: what did not fit beside the dates is under it, two of the company, its place and
    its work mode joined by ' · ' ('Lead Barista and Coffee Program Mentor for the Flagship Store   2016 – 2019' over
    'Fourth Coffee · Seattle, WA · Onsite', or the title and company over 'Seattle, WA · Onsite'), and the parts make
    45 characters or more (shorter ones would have fitted on one line)."""
    if not (len(kept) == 1 or (len(kept) == 2 and dotted)) or not _DOT.search(under):
        return False
    rest = _rest_of_job_line(under, need_company=len(kept) == 1)
    if not rest or (len(kept) == 1 and not rest[0]) or sum(map(bool, rest)) < 2:
        return False
    return len("".join(kept)) + len(rest[0] or rest[1]) >= 45


def _section_layout(lines: list[str]) -> _Layout:
    """How the Experience section lays its jobs out. Its dated ' · ' lines (see _plain_order) hold the title first, as
    the app writes them, or the company first, as a person may ('Northwind Labs · Data Engineer · Austin, TX   2021 –
    Present'). The app's lines too long for the page vote for the title first too (see _broken_app_line), so one line
    whose employer reads as a title ('Principal · Bluefin Coach') does not turn the app's other lines around. Its dated
    lines holding a title or a company alone (see _stacked_order) have the other under them."""
    dots, dotted, stacks, own = 0, False, 0, 0
    for index, (line, under) in enumerate(zip(lines, [*lines[1:], ""])):
        dates = _job_dates(line)
        if dates and not dates[0] and index and _DOT.search(lines[index - 1]):  # dates alone under a ' · ' line
            above = _job_parts(lines[index - 1].strip(" ,|-–—•·"))[0]
            vote = _plain_order(above[0], above[1]) if len(above) > 1 else 0
            dots, own = dots + vote, own + vote
            continue
        text = _about_split(dates[0], under)[0] if dates and dates[0] else ""  # without a company line
        kept, location, mode = _job_parts(text) if text else ([], "", "")
        dotted_line = bool(text and _DOT.search(text))
        if dotted_line:
            dotted = True
            dots += _plain_order(kept[0], kept[1]) if len(kept) > 1 else 0
        if len(kept) == 1 and under:
            stacks += _stacked_order(kept[0], under)
        if kept and not (location or mode) and _broken_app_line(kept, dotted_line, under):
            dots += 1
    return _Layout(dots, dotted, stacks, own)


class _JobLine(NamedTuple):
    """What _parse_company_line read on a dated experience line."""
    company: Company | None  # the employer, with its title when the lines say which part it is; None for no job line
    taken: int = 0  # how many of the lines under it were read as the rest of it
    above: bool = False  # True when the line above it was read as part of it (its company, or its text over its dates)
    title_under: bool = False  # True when the line under it is its title (a company over its title), not a bullet
    lone_title: bool = False  # True when it holds a title alone and no line around it named the company
    dates_alone: bool = False  # True when its dates sit on a line of their own, under the line naming the company


# A title with its town after a comma ('Senior Data Engineer, Austin, TX'): the title, and the town
_TITLE_AND_TOWN = re.compile(r"(?P<title>[^,]+?),\s*(?P<town>[^,]+,\s*[^,]+)$")


def _title_under(line: str | None, stacks: int, after: str | None = None) -> tuple[str, str, str]:
    """(title, place, work mode) on the line under a dated line holding a company alone ('Northwind Labs | Remote
    2019 – 2021' over 'Senior Data Engineer'), or ("", "", ""): a part that reads as a title, or as a name ('Special
    Education Paraprofessional', 'Scrum Master'), each word capitalized, in a section whose lines like it hold a company
    over its title (`stacks` < 0), or of at most 6 words over a marked bullet (`after`) in a section whose lines do not
    hold a title over its company. A place or work mode after it ('Senior Data Engineer, Austin, TX', '... | Remote')
    is given apart. Never a bullet, a dated line, a sub-heading, a sentence ('Mentored the new lead.'), or a place or
    work mode alone."""
    if (not line or line.endswith(":") or _LIST_MARK.match(line) or BULLET_MARK.match(line)
            or _JOB_SUB_HEADING.fullmatch(line) or DATE_RANGE_RE.search(line) or POINT_RE.search(line)):
        return "", "", ""
    parts = SEPARATOR_RE.split(line, maxsplit=1)
    part, place, mode = parts[0].strip(" ,"), "", ""
    if len(parts) > 1:  # 'Senior Data Engineer | Austin, TX | Remote'
        _kept, place, mode = _job_parts(line)
    found = MODE_RE.search(part)
    if found and MODE_RE.sub("", part).strip(" ,()-"):  # 'Data Engineer (Remote)', 'Data Engineer, Austin, TX (Remote)'
        mode, part = mode or _normalize_mode(found.group(1)), _MODE_WORD.sub("", part).strip(" ,-()")
    town = _TITLE_AND_TOWN.fullmatch(part)
    if town and LOCATION_RE.fullmatch(town.group("town").strip()):
        part, place = town.group("title").strip(), place or town.group("town").strip()
    if (not part or part.endswith(".") or not _capitalized(part) or LOCATION_RE.fullmatch(part)
            or MODE_RE.fullmatch(part) or COMPANY_MARK_RE.search(part)):
        return "", "", ""
    over_bullet = stacks <= 0 and len(part.split()) <= 6 and bool(after and BULLET_MARK.match(after))
    if _reads_as_title(part) or (stacks < 0 and _reads_as_name(part)) or over_bullet:
        return part, place, mode
    return "", "", ""


# A company's name, then a '|' or a spaced dash, then the rest of its line ('Northwind Labs | Patient intake software
# and 300 clinics', 'Bluefin Commerce - Online checkout'): the name holds no separator of its own (a bar, a bullet, a
# middle dot, an em or en dash)
_ABOUT_SPLIT = re.compile(r"(?P<name>[^|\u2022\u00b7\u2014\u2013]+?)(?:\s*\|\s*|\s+[\u2014\u2013-]\s+)(?P<about>\S.*)")


def _about_split(text: str, under: str | None) -> tuple[str, str]:
    """(the job line's text without its company line, the company line) for a company's name followed by a short line
    about the company after a '|' or a spaced dash, as the owner's own resume writes it ('Northwind Labs | Patient
    intake software, 300 clinics'), when the line under it is the job's title ('Senior Data Engineer, Austin, TX
    (Remote)'). The company line is kept exactly as written. A place or a work mode after it ('Northwind Labs |
    Patient intake software | Austin, TX | Remote') stays the job's own: it is handed back with the name
    ('Northwind Labs | Austin, TX | Remote'), for _job_parts to read. A company line may use the word Remote, Hybrid
    or Onsite ('Contoso | Remote patient monitoring'). (text, "") for any other line: a part after the name that
    reads as a title, or is a place or a work mode alone ('Northwind Labs | Data Engineer', 'Contoso - Remote'), a
    name that reads as a title or is a work mode, or no title under it."""
    found = _ABOUT_SPLIT.fullmatch(text.strip())
    if not found:
        return text, ""
    name, about = found.group("name").strip(" ,"), found.group("about").strip()
    pieces, marks = SEPARATOR_RE.split(about), list(SEPARATOR_RE.finditer(about))
    tail = 0  # how many of the last pieces are a place or a work mode
    while len(pieces) - tail > 1 and (LOCATION_RE.fullmatch(last := pieces[-1 - tail].strip(" ,()"))
                                       or MODE_RE.fullmatch(last)):
        tail += 1
    rest = about[marks[-tail].end():].strip() if tail else ""
    about = about[:marks[-tail].start()].strip() if tail else about
    parts = [part.strip(" ,()") for part in pieces[:len(pieces) - tail] if part.strip(" ,()")]
    if (not parts or _reads_as_title(name) or MODE_RE.fullmatch(name)
            or any(_reads_as_title(part) or LOCATION_RE.fullmatch(part) or MODE_RE.fullmatch(part) for part in parts)
            or not _title_under(under, -1)[0]):
        return text, ""
    return name + (" | " + rest if rest else ""), about


def _parse_company_line(line: str, previous: str | None, below: list[str], company_above: bool,
                        layout: _Layout) -> _JobLine:
    """The employer on a dated experience line, if any, with its title where the lines say which part is the title,
    and which lines around it were read as part of it (see _JobLine).

    The company comes first in older layouts ('Northwind Labs | Data Engineer | Remote   Mar 2022 - Present') and
    second after a title in an upload's 'Title | Company'. The app's own line joins its parts with ' · ', the title
    first ('Scrum Master · Northwind Labs · Austin, TX · Remote   Mar 2022 – Present'); a person's may join them so
    too, the company first. A section's ' · ' lines are all read in the order they vote for (`layout.dots`): by
    position (the title first) when no line decides or the vote ties, whatever the titles say, unless a part has a
    company mark ('Fabrikam Inc.'). A line of dates alone takes the line above it (`previous`) as its text: never the
    app's line, it is read by what its parts say (see _plain_order). A title alone takes its company from the lines
    around it (`below`: the next two lines; `previous` too when `company_above`, in a layout with each company over its
    titles), see _company_of_title."""
    dates = _job_dates(line)
    if dates is None:
        return _JobLine(None)
    remainder, start, end = dates
    own_line = not remainder and bool(previous)
    if own_line:  # the date sits on its own line under the company name
        remainder, previous = previous.strip(" ,|-–—•·"), None
    following = below[0] if below else None
    remainder, about = _about_split(remainder, following)
    kept, location, mode = _job_parts(remainder)
    if not kept:
        return _JobLine(None)
    dotted = bool(_DOT.search(remainder))
    if dotted and len(kept) == 1 and location:
        under = _rest_of_job_line(following, need_company=False)
        # a job has one place: with it under the line, or in a section of the app's lines, the part read as one is the
        # company ('Barista · Rivera, Quinn' over 'New York, NY · Onsite', or with only a work mode: 'Barista · Rivera,
        # Quinn · Onsite'), unless it is a town and its state
        if (under and under[1]) or (layout.dots > 0 and not own_line and not _TOWN_AND_STATE.search(location)):
            kept, location = [kept[0], location], ""
    if dotted and len(kept) > 1:
        # the section's order, unless a company mark tells the parts apart; a line of dates alone is never the app's
        if own_line or COMPANY_MARK_RE.search(kept[0]) or COMPANY_MARK_RE.search(kept[1]):
            order = _plain_order(kept[0], kept[1])
            title_first = order > 0 if order else layout.dots > 0
        else:
            title_first = layout.dots >= 0
        at = 1 if title_first else 0
    else:
        title_first = _reads_as_title(kept[0])
        at = 1 if title_first and len(kept) > 1 and not _reads_as_title(kept[1]) else 0
    company = Company(name=kept[at], about=about, start=start, end=end, mode=mode, location=location)
    if len(kept) > 1:
        company.job_title = kept[1 - at]  # the other of the first two parts
        rest = _rest_of_job_line(following, need_company=False) if title_first else None
        return _JobLine(company, int(rest is not None and _take_rest(company, rest)), own_line, dates_alone=own_line)
    taken, rest = 1, _rest_of_job_line(following, need_company=True)
    # A title too long for a line of its own wraps by words where the app draws it, before the rest of its job line (a
    # company and its place or work mode): 'Senior Software Engineer, Payments Infrastructure and Fraud Detection   Jan
    # 2020 – 11/2021' over 'Systems' over 'Fourth Coffee · Seattle, WA · Onsite'. The two lines are read as its rest.
    tail = following if len(below) > 1 and not (location or mode or company_above) else None
    title = kept[0]
    if tail and len(kept[0]) >= 45 and _reads_as_name(tail) and not _job_dates(tail) and _DOT.search(below[1]):
        wrapped = _rest_of_job_line(below[1], need_company=True)
        if wrapped and wrapped[0] and (wrapped[1] or wrapped[2]):
            taken, rest, title = 2, wrapped, f"{kept[0]} {tail}"
    # A part the rules do not know as a title ('Scrum Master') alone on the line is a title over its company in a
    # section whose lines like it hold a title over its company (`layout.stacks`). With none, only where the app breaks
    # a line too long for the page before the company, whatever the title says ('Principal Agile Delivery and Release
    # Train Scrum Master   Mar 2022 – Present' over 'Northwind Labs · Austin, TX · Remote'): in a section with the app's
    # ' · ' lines (a dated one, or the one holding the company), for a title and company of 45 characters or more
    # together (shorter ones would have fitted beside the dates). Otherwise it is a person's company over a title
    # ('Lakeside Unified School District   Aug 2016 – Present' over 'Special Education Paraprofessional'), as always in
    # a section whose ' · ' lines put the company first.
    if layout.stacks:
        title_over = layout.stacks > 0
    else:
        # the app's lines: its dated ' · ' lines, or its broken lines' votes (not a person's ' · ' lines over dates)
        app_lines = layout.dotted or layout.dots - layout.own > 0 or bool(_DOT.search(below[taken - 1] if below else ""))
        title_over = app_lines and len(kept[0]) + len(rest[0] if rest else "") >= 45
    if not title_first and not (
            title_over and layout.dots >= 0 and rest and rest[0] and not (location or mode) and _capitalized(kept[0])
            and not COMPANY_MARK_RE.search(kept[0])):
        # a company over its title, maybe with its place or work mode after it
        company.job_title, place, work = _title_under(following, layout.stacks, below[1] if len(below) > 1 else None)
        company.location, company.mode = company.location or place, company.mode or work
        return _JobLine(company, 0, own_line, bool(company.job_title), dates_alone=own_line)
    under, above = _company_of_title(company, rest, dotted, previous if company_above else None, below)
    if company.name != kept[0]:  # the company was found, so the part on the line is the title
        company.job_title = title
    return _JobLine(company, taken if under else 0, own_line or above, lone_title=company.name == kept[0],
                    dates_alone=own_line)


def _company_of_title(company: Company, rest: tuple[str, str, str] | None, dotted: bool, previous: str | None,
                      below: list[str]) -> tuple[bool, bool]:
    """Find the company of a dated line holding a job title alone (in `company.name`, maybe with a place and work
    mode); (True when the line under it (`rest`, as read by _rest_of_job_line) was read as the rest of it, True when
    the line above it was).

    The company is on the line under it, where the app puts what did not fit beside the dates ('Bluefin Commerce ·
    Dallas, TX · Onsite'). It is on the line above it (`previous`, given only in a layout with each company over its
    titles: 'Northwind Labs' over 'Data Engineer   2019 – 2021') when the line under it names no company or is the next
    job's company, over its own dated title. On the app's own line it is the part read as its place ('Associate ·
    Rivera, Quinn') when no line around names one, unless that part is a town and its state ('Austin, TX')."""
    above = _rest_of_job_line(previous, need_company=True)
    next_job = len(below) > 1 and _job_dates(below[1]) is not None
    if above and above[0] and (not rest or not rest[0] or next_job):
        _take_rest(company, above)
        return bool(rest and not rest[0]) and _take_rest(company, rest), True
    if (not rest or not rest[0]) and dotted and company.location and not _TOWN_AND_STATE.search(company.location):
        company.name, company.location = company.location, ""
    return rest is not None and _take_rest(company, rest), False


def _read_companies(lines: list[str]) -> list[Company]:
    """The employers in the Experience section, each from its dated line, in the resume's order, with its title and
    its bullets (the lines from its job line to the next one's, see _job_bullets). A layout with each company on the
    line over its titles shows at the first job: a company's name over the first dated line. The app's own resumes
    start with a job line. Which part of a line is the title, where the line does not say, the section's other lines
    tell (see _section_layout)."""
    first = next((index for index, line in enumerate(lines) if _job_dates(line)), 0)
    above = _rest_of_job_line(lines[first - 1], need_company=True) if first else None
    company_above = bool(above and above[0])
    layout = _section_layout(lines)
    jobs: list[tuple[Company, int, int]] = []  # each employer, where its lines start and where its bullets start
    previous: str | None = None  # the line above, unless it belongs to a job line read already
    index = 0
    while index < len(lines):
        line = lines[index]
        read = _parse_company_line(line, previous, lines[index + 1 : index + 3], company_above, layout)
        if read.company and read.lone_title and company_above and jobs and _reads_as_title(read.company.name):
            # a second title under the company over the first one (a promotion): that company's next job
            read.company.job_title, read.company.name = read.company.name, jobs[-1][0].name
        if read.company:
            start = index - read.above
            # title, company and dates each on a line of their own: the title is the line over the company, never a
            # bullet of the job before
            if (read.dates_alone and not read.company.job_title and start >= 1
                    and start - 1 >= (jobs[-1][2] if jobs else 0) and _title_line(lines[start - 1])):
                read.company.job_title, start = lines[start - 1].strip(), start - 1
            jobs.append((read.company, start, index + 1 + read.taken + read.title_under))
            previous = None
        elif not MODE_RE.fullmatch(line.strip()):
            previous = line
        index += 1 + read.taken
    for number, (company, _start, body) in enumerate(jobs):
        end = jobs[number + 1][1] if number + 1 < len(jobs) else len(lines)
        read = _job_bullets(lines[body:end])
        company.bullets, company._cuts = job_bullets(read), bullet_cuts(read)
    return [company for company, _start, _body in jobs]


def _title_line(line: str) -> bool:
    """True when a line alone reads as a job title: a known title, or a few capitalized words with no full stop, no
    figure, no mark and no place."""
    text = line.strip()
    if (not text or text.endswith((".", ":")) or _LIST_MARK.match(text) or BULLET_MARK.match(text)
            or _JOB_SUB_HEADING.fullmatch(text) or DATE_RANGE_RE.search(text) or POINT_RE.search(text)
            or LOCATION_RE.fullmatch(text) or MODE_RE.fullmatch(text) or COMPANY_MARK_RE.search(text)):
        return False
    return _reads_as_title(text) or (len(text.split()) <= 6 and _capitalized(text)
                                     and not any(ch.isdigit() for ch in text))


# The end of a sentence, where a bullet without a mark ends
_SENTENCE_END = re.compile(r"[.!?][\"')\]”’]*$")
# ... but not a short form that ends with a full stop ('U.S.', 'Inc.', 'e.g.'): a bullet goes on after it
_SHORT_FORM_END = re.compile(
    r"(?:\b(?:[A-Za-z]\.){2,}|\b(?:Inc|Ltd|Co|Corp|Jr|Sr|St|Dr|Mr|Ms|Mrs|vs|approx|e\.g|i\.e)\.)[\"')\]”’]*$")
# The end of a line a bullet goes on after, in lines with no marks: a hyphen, a comma or a linking word
_GOES_ON = re.compile(r"(?:[-–—,&+/]|\b(?:and|or|nor|but|the|a|an|to|of|for|with|in|on|at|by|from|into|onto|via|as|"
                      r"than|that|using|across|over|under|through|per|within|without|including|between|while)\b)$",
                      re.IGNORECASE)
# A note after a job's bullets, before its ':' ('Tools: Python, Kafka', 'Reason for leaving: company closed')
_JOB_NOTE_LABELS = frozenset({"environment", "tools", "tech stack", "technologies", "technology", "stack",
                              "reason for leaving", "reference", "references", "tools used", "key tools"})


def _not_a_bullet(line: str) -> bool:
    """True for a line under a job that is no bullet: a sub-heading ('Key Achievements:', 'Projects'), a short label
    ending with ':', a label of up to 3 words and what follows it ('Tools: Python, Kafka', 'Environment: Java, AWS',
    'Reason for leaving: company closed'), or a place or work mode alone ('Austin, TX', 'Remote', 'Dallas, TX |
    Onsite')."""
    bare = line.strip(" :")
    if not bare or _JOB_SUB_HEADING.fullmatch(bare) or (line.endswith(":") and len(bare.split()) <= 5):
        return True
    head = bare.split(":", 1)[0].strip() if ":" in bare else ""
    if head and len(head.split()) <= 3 and (_JOB_SUB_HEADING.fullmatch(head) or head.lower() in _JOB_NOTE_LABELS):
        return True
    rest = _rest_of_job_line(line, need_company=False)
    return bool(rest and (rest[1] or rest[2]))


def _sentence_ends(line: str) -> bool:
    """True when a line ends a sentence: a full stop that is not a short form's ('U.S.', 'Inc.'), or ! or ?."""
    return bool(_SENTENCE_END.search(line)) and not _SHORT_FORM_END.search(line)


def _job_bullets(lines: list[str]) -> list[str]:
    """A job's bullets from the lines under its job line, each without its mark (schemas.BULLET_MARK: a list mark, a
    number or Word's 'o'), before the limits (schemas.job_bullets). Where the job's lines have marks, a line without
    one goes on the bullet before it (a long bullet wraps onto it in a PDF), unless that bullet ends a sentence and
    the line starts with a capital letter or a digit; the lines before the first mark are no bullets (a line about the
    company). In lines with no marks at all (a Word file without list styles, a text file), a line starts a bullet
    when the one before ends a sentence, or when it starts with a capital letter or a digit and the one before does
    not end with a hyphen, a comma or a linking word ('and', 'the', 'with'): a bullet may end without a full stop. A
    short form ('U.S.', 'Inc.') ends no sentence. Sub-headings, notes such as 'Tools: ...', and a place or work mode
    alone are left out (_not_a_bullet)."""
    marked = any(BULLET_MARK.match(line) for line in lines)
    bullets: list[str] = []
    open_end = False  # the last bullet may go on in the next line
    last = ""  # the last line read into it
    for line in lines:
        mark = BULLET_MARK.match(line)
        text = " ".join(BULLET_MARK.sub("", line, count=1).split())
        if not text:
            continue
        if not mark and (_not_a_bullet(text) or (marked and not bullets)):
            open_end = False
            continue
        capital = text[0].isupper() or text[0].isdigit()
        if marked:
            new = mark or not open_end or (_sentence_ends(last) and capital)
        else:
            new = not open_end or _sentence_ends(last) or (capital and not _GOES_ON.search(last))
        if new:
            bullets.append(text)
        else:
            glue = "" if re.search(r"[^\W\d_]-$", bullets[-1]) else " "
            bullets[-1] += glue + text
        open_end, last = True, text
    return bullets


def _take_dates(line: str) -> tuple[str, str, str]:
    """(the line without its dates, start, end), months kept: 'Lakeside University Aug 2016 – Aug 2020' ->
    ('Lakeside University', 'Aug 2016', 'Aug 2020'). One date is the end ('May 2020', graduation)."""
    match = DATE_RANGE_RE.search(line)
    if match:
        end = match.group(2).strip()
        rest = line[: match.start()] + " " + line[match.end() :]
        return rest.strip(" ,;|-–—•·()"), match.group(1).strip(), "Present" if end.lower() in _PRESENT else end
    points = [m.group(0).strip() for m in POINT_RE.finditer(line)]
    if not points:
        return line, "", ""
    rest = POINT_RE.sub(" ", line)
    return rest.strip(" ,;|-–—•·()"), points[0] if len(points) > 1 else "", points[-1]


def _degree_and_field(text: str) -> tuple[str, str]:
    """'B.S., Computer Science' or 'B.S. in Computer Science' -> ('B.S.', 'Computer Science'), cut at whichever of
    ', ' and ' in ' comes first. A degree without a field stays whole ('MBA')."""
    text = re.sub(r"\s{2,}", " ", text).strip(" ,-–—")
    cuts = [(text.find(mark), len(mark)) for mark in (", ", " in ") if text.find(mark) > 0]
    if not cuts:
        return text, ""
    index, width = min(cuts)
    return text[:index].strip(" ,"), text[index + width :].strip(" ,")


# 'Tailspin University, St. Louis, MO': the school, then its town and state after a comma
_SCHOOL_TOWN = re.compile(r"^(.*\b(?:University|College|Institute|School|Academy|Polytechnic)\b[^,]*),\s*"
                          r"([A-Z][A-Za-z.' -]+,\s*[A-Z]{2})$")
# A degree's letters: 'BBA', 'MFA', 'J.D.', 'BEng', 'B.Tech'
_DEGREE_LETTERS = re.compile(r"(?:[A-Z]\.?){2,4}|[A-Z]\.?[A-Z][a-z]{1,4}\.?")
# A state's code after a town, where a comma-only line has a degree's: 'Boston, MA, B.S. ...', 'Boston, MA 02115, ...'
_STATE_AFTER_TOWN = re.compile(r"[A-Z]{2}(?=,|\s*\d|$)")
_COMMA = re.compile(r",\s*")
# What a school's town ends with (see _real_place): a US state's or territory's code, a Canadian province's or
# territory's, the UK's; or a US state, Canadian province or country written out, in a form LOCATION_RE reads (one or
# two words)
_REGIONS = (
    "AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|"
    "RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC|PR|GU|VI|AS|MP|AB|BC|MB|NB|NL|NS|NT|NU|ON|PE|QC|SK|YT|UK|"
    "Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|"
    "Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|"
    "Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|"
    "Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|"
    "West Virginia|Wisconsin|Wyoming|Puerto Rico|Guam|"
    "Alberta|British Columbia|Manitoba|New Brunswick|Newfoundland|Nova Scotia|Ontario|Quebec|Saskatchewan|Yukon|"
    "Nunavut|Northwest Territories|"
    "United States|United Kingdom|Great Britain|Britain|England|Scotland|Wales|Northern Ireland|Afghanistan|Albania|"
    "Algeria|Andorra|Angola|Argentina|Armenia|Australia|Austria|Azerbaijan|Bahamas|Bahrain|Bangladesh|Barbados|Belarus|"
    "Belgium|Belize|Benin|Bermuda|Bhutan|Bolivia|Botswana|Brazil|Brunei|Bulgaria|Burma|Burundi|Cambodia|Cameroon|"
    "Canada|Cape Verde|Chad|Chile|China|Colombia|Comoros|Congo|Costa Rica|Croatia|Cuba|Cyprus|Czechia|Czech Republic|"
    "Denmark|Djibouti|Dominica|Dominican Republic|East Timor|Ecuador|Egypt|El Salvador|Eritrea|Estonia|Eswatini|"
    "Ethiopia|Fiji|Finland|France|Gabon|Gambia|Germany|Ghana|Greece|Greenland|Grenada|Guatemala|Guinea|Guyana|Haiti|"
    "Holland|Honduras|Hong Kong|Hungary|Iceland|India|Indonesia|Iran|Iraq|Ireland|Israel|Italy|Ivory Coast|Jamaica|"
    "Japan|Jordan|Kazakhstan|Kenya|Kiribati|Korea|Kosovo|Kuwait|Kyrgyzstan|Laos|Latvia|Lebanon|Lesotho|Liberia|Libya|"
    "Liechtenstein|Lithuania|Luxembourg|Macau|Macedonia|Madagascar|Malawi|Malaysia|Maldives|Mali|Malta|Mauritania|"
    "Mauritius|Mexico|Micronesia|Moldova|Monaco|Mongolia|Montenegro|Morocco|Mozambique|Myanmar|Namibia|Nauru|Nepal|"
    "Netherlands|New Zealand|Nicaragua|Niger|Nigeria|North Korea|North Macedonia|Norway|Oman|Pakistan|Palau|Palestine|"
    "Panama|Paraguay|Peru|Philippines|Poland|Portugal|Qatar|Romania|Russia|Rwanda|Saint Lucia|Samoa|San Marino|"
    "Saudi Arabia|Senegal|Serbia|Seychelles|Sierra Leone|Singapore|Slovakia|Slovenia|Somalia|South Africa|South Korea|"
    "South Sudan|Spain|Sri Lanka|Sudan|Suriname|Sweden|Switzerland|Syria|Taiwan|Tajikistan|Tanzania|Thailand|Togo|"
    "Tonga|Trinidad|Tunisia|Turkey|Turkmenistan|Tuvalu|Uganda|Ukraine|Uruguay|Uzbekistan|Vanuatu|Vatican City|"
    "Venezuela|Vietnam|Yemen|Zambia|Zimbabwe")
_REAL_PLACE = re.compile(rf",\s*(?:{_REGIONS})$")


def _real_place(part: str) -> bool:
    """A town and its state, province or country, as a school's town is written ('Springfield, IL', 'Toronto,
    Ontario', 'Mumbai, India'), never majors shaped like one ('Computer Science, AI', 'Finance, Economics')."""
    return bool(_REAL_PLACE.search(part))


def _degree_like(part: str) -> bool:
    """A part shaped like a town that names a degree instead: 'BBA, Finance', 'MFA, Creative Writing', 'Juris Doctor,
    Cum Laude' (a degree's letters or words before the comma; 'NYC, NY' is a town) or 'Computer Science, BS' (a
    degree's code where a state's would be; MA and MS are states too)."""
    head, _, tail = (piece.strip() for piece in part.rpartition(","))
    if DEGREE_RE.search(head) or re.search(r"\b(?:Doctor|Juris)\b", head, re.IGNORECASE):
        return True
    if _DEGREE_LETTERS.fullmatch(head) and not re.fullmatch(r"[A-Z]{2}", tail):
        return True
    return bool(DEGREE_RE.fullmatch(tail)) and tail not in ("MA", "MS")


def _peel_town(school: str) -> tuple[str, str]:
    """(the school, its town) from 'Tailspin University, St. Louis, MO'; (the school, '') when no town ends it
    ('Lakeside University, Computer Science, AI' stays whole)."""
    joined = _SCHOOL_TOWN.match(school)
    if joined and not _degree_like(joined.group(2)) and _real_place(joined.group(2)):
        return joined.group(1).strip(), joined.group(2).strip()
    return school, ""


def _degree_comma(text: str, start: int) -> tuple[int, int] | None:
    """Where the first comma after `start` (the end of the first word naming a school) that a degree directly follows
    starts and ends: 'University of Washington, Seattle, WA, B.S. in Informatics' is cut before 'B.S.', never at its
    town or at the rest of its name ('University of California, Berkeley, B.S. ...'). A state's code after a town is no
    degree ('Jackson, MS, B.S. ...'); after the school it is ('Lakeside University, MA, Economics')."""
    piece = text.rfind(",", 0, start) + 1  # where the part before each comma starts
    for comma in _COMMA.finditer(text, start):
        before = text[piece:comma.start()].strip()
        state = (_STATE_AFTER_TOWN.match(text, comma.end()) and not SCHOOL_RE.search(before)
                 and not re.fullmatch(r"[A-Z]{2}", before))
        if DEGREE_RE.match(text, comma.end()) and not state:
            return comma.start(), comma.end()
        piece = comma.end()
    return None


def _school_and_degree(text: str) -> tuple[str, str, str]:
    """An education line's (school, degree part, town), in any order: 'B.S. in Computer Science · State University ·
    Springfield, MA' (the app's own row) or 'State University | B.S. in Computer Science'. The school is the part naming
    a school, one that names no degree first (not 'Master of Science, School of Engineering'); without separators it is
    the whole line. A state's code is no degree: 'State University – Springfield, MA' names none, and that part is the
    school's town, as is one after a comma ('State University, Springfield, MA'). The town is the first real place
    after the school (_real_place), never a degree ('BBA, Finance | State University | Austin, TX') or majors shaped
    like a place ('Computer Science, AI', 'Computer Science, Statistics'); with none it stays empty, and the town
    warning asks for it."""
    parts = [part.strip(" ,-–—") for part in SEPARATOR_RE.split(text)]
    parts = [part for part in parts if part]
    schools = [part for part in parts if SCHOOL_RE.search(part)]
    school = next((part for part in schools if not DEGREE_RE.search(part)), schools[0] if schools else text)
    degree = next((part for part in parts
                   if part != school and DEGREE_RE.search(re.sub(r",\s*[A-Z]{2}$", "", part))), "")
    after = parts[parts.index(school) + 1:] if school in parts else []
    town = next((part for part in after if part != degree and LOCATION_RE.fullmatch(part) and not _degree_like(part)
                 and _real_place(part)), "")
    if not town:
        school, town = _peel_town(school)
    named = list(SCHOOL_RE.finditer(school))
    if len(parts) == 1 and not degree and named:
        if DEGREE_RE.search(school[:named[0].start()]):
            # commas only, the degree first: 'B.S. in Computer Science, Tailspin University'; cut at the comma before
            # the last word naming a school, so a name with its own comma stays whole ('University of California,
            # Berkeley') and so does a faculty ('Master of Science, School of Engineering, ...')
            before = school.rfind(", ", 0, named[-1].start())
            if before > 0 and DEGREE_RE.search(school[:before]) and not DEGREE_RE.search(school[before + 2:]):
                degree, school = school[:before].strip(), school[before + 2:].strip()
        else:
            # the school first: cut where its degree starts ('Tailspin University, Seattle, WA, B.S. in Informatics'),
            # then the town comes off the school; a line with no degree after a comma stays whole
            comma = _degree_comma(school, named[0].end())
            if comma is not None:
                school, degree = school[:comma[0]].strip(), school[comma[1]:].strip()
                if not town:
                    school, town = _peel_town(school)
    return school, degree, town


def _part_before_degree(text: str) -> bool:
    """True when a degree line holds a part before its degree, set off by a separator or a comma: its own school,
    written without a school word ('Fabrikam Tech | M.S. Computer Science', 'Fabrikam Tech, M.S. in Computer
    Science')."""
    found = DEGREE_RE.search(text)
    head = text[:found.start()].rstrip() if found else ""
    return bool(re.search(r"[^\W\d_]", head)) and head.endswith((",", "|", "•", "·", "—", "–", "-"))


def _parse_education(lines: list[str]) -> list[Education]:
    """Each school's row. A degree line above any school line ('Bachelor of Science in Computer Science   2016 -
    2020', then 'Lakeside University, Springfield, IL') joins the school line right under it (its dates on a line of
    their own between them aside), one that names no degree of its own. In that layout each later degree waits for the
    school line right under it too. A school written without a school word ('Fabrikam Tech, Atlanta, GA') is no school
    line to the rules: on a line before the first degree it is that degree's school, so that degree waits for none;
    under a degree it ends the wait; before the degree on its line, that line waits for none (_part_before_degree). A
    degree that finds no school line keeps no school, as before, never the next school's name."""
    entries: list[Education] = []
    above = False  # the degrees come above their schools
    waiting = False  # the last row is the degree line's just above, waiting for its school line
    unread = False  # a line before the first row that names no school, degree or dates
    for line in lines:
        text, start, end = _take_dates(_LIST_MARK.sub("", line.strip()))
        if SCHOOL_RE.search(text):
            school, degree_part, town = _school_and_degree(text)
            entry = Education(school=school or text, start=start, end=end, location=town)
            if degree_part:
                entry.degree, entry.field = _degree_and_field(degree_part)
            if waiting and not entry.degree:  # the degree line just above: this is its school
                held, above = entries[-1], True
                held.school, held.location = entry.school, entry.location
                if not held.end:
                    held.start, held.end = entry.start, entry.end
            else:
                entries.append(entry)
            waiting = False
        elif DEGREE_RE.search(text):
            fresh = not entries or (above and bool(entries[-1].degree))
            if fresh:
                entries.append(Education(school=""))
            waiting = fresh and not unread and not _part_before_degree(text)
            entry = entries[-1]
            if not entry.degree:
                entry.degree, entry.field = _degree_and_field(text)
            if end and not entry.end:
                entry.start, entry.end = start, end
        elif end and not text and entries and not entries[-1].end:  # the dates on their own line under the school
            entries[-1].start, entries[-1].end = start, end
        elif text:
            waiting, unread = False, unread or not entries
    return [e for e in entries if e.school or e.degree]


# '• AWS', '●AWS', '- AWS' (and Word's own bullet, U+F0B7); never the '-' of a name. A job's bullets are read with
# schemas.BULLET_MARK instead, which needs a space after a '*' or '>' ('>99.9% uptime' is a bullet's own text).
_LIST_MARK = re.compile("^(?:[•·▪◦‣*>●○■□◆◇♦❖➢➤►▸✓✔\uf0b7\uf0a7]+|[-–—]+(?=\\s))\\s*")


def _balanced(part: str) -> str:
    """A piece without a stray bracket left by the split: '(CKA)' stays, 'Foundation)' loses its ')'."""
    while part.endswith(")") and part.count(")") > part.count("("):
        part = part[:-1].rstrip()
    while part.startswith("(") and part.count("(") > part.count(")"):
        part = part[1:].lstrip()
    return part


def _row_dates(line: str, found: re.Match[str]) -> bool:
    """True when the dates ending a certification row (`found`, from _TRAILING_DATES) are its own dates: after a ' · '
    or ' | ' separator ('Name · Issuer   2020') or a gap of three spaces or more (a tab's: the app's Word copy has
    'Name<TAB>2020'), or dates no name ends with: a month and year or a range ('Name Mar 2024', a row without an
    issuer). A bare year right after the name is part of it ('MCSA: Windows Server 2016')."""
    before = line[: found.start() + 1]  # with the space before the date, which closes a separator
    if not before.strip():
        return False
    if _ROW_SEPARATOR.search(before) or before.endswith("   "):
        return True
    return found.group(2) is not None or not _BARE_YEAR.fullmatch(found.group(1))


def _parse_certifications(lines: list[str], refused: list[str] | None = None) -> list[Certification]:
    """One certification per line: 'Name, Issuer, 2023', 'Name | Issuer | Mar 2023 - Mar 2026', '• Name (2021,
    expires 2024)', the app's own 'Name · Issuer   Mar 2023 – Mar 2026'. A name is never split at a dash ('AWS Certified
    Solutions Architect – Professional'). LinkedIn's own lines ('Issued Jan 2023 · Expires Jan 2026', 'Expires Jan
    2026', 'Credential ID ...') are not certifications: their dates are the one above's. A line may end with the
    certification's link ('Name, Issuer, 2024, https://www.credly.com/badges/...', maybe after its label: 'Verify:
    https://...'; take_link), kept as its url when the files can open it (certification_url), else added to `refused`
    and never read as another field; a link alone on a line (maybe after its label: 'Credential URL: https://...') is
    the link of the one above, and a link a narrow page wrapped onto the next line is read whole (_joined_links)."""
    certifications: list[Certification] = []
    for raw in _joined_links(lines):
        line = _LIST_MARK.sub("", raw.strip())
        if not line:
            continue
        link, line = take_link(line)
        url = _kept_link(link, refused)
        if not line.strip():  # a link alone (maybe after its label: 'Credential URL: ...'), under its certification
            if url and certifications and not certifications[-1].url:
                certifications[-1].url = url
            continue
        if _SKIP_CERT_LINE.match(line):
            continue
        expiring = _EXPIRES_RE.match(line)
        if expiring and not line[expiring.end():].strip(" ·|,"):  # a line of its own: 'Expires Jan 2026'
            if certifications and not certifications[-1].expires:
                certifications[-1].expires = expiring.group(1)
            continue
        if _ISSUED_LINE.match(line):
            dated = CERT_DATE_RE.search(" " + line)
            expiring = _EXPIRES_RE.search(line)
            if (len(certifications) >= 2 and not certifications[-1].issuer and not certifications[-1].year
                    and not certifications[-2].issuer and not _CREDENTIAL_LINE.search(certifications[-1].name)):
                issuer = certifications.pop().name  # LinkedIn: name / issuer / Issued ...
                certifications[-1].issuer = issuer
            if dated and certifications and not certifications[-1].year:
                certifications[-1].year = dated.group(1)
            if certifications and not certifications[-1].expires:
                certifications[-1].expires = (expiring.group(1) if expiring else "") or _expiry(
                    dated.group(2) if dated else None)
            continue
        year = expires = ""
        expiring = _EXPIRES_RE.search(line)
        if expiring:  # 'Name, Issuer, 2023, expires 2026'
            expires, line = expiring.group(1), (line[: expiring.start()] + line[expiring.end():]).strip()
        lead = _LEAD_DATE.match(line)
        if lead:
            year, expires, line = lead.group(1), expires or _expiry(lead.group(2)), line[lead.end():]
        line = re.sub(r"\s*\(([^()]*,[^()]*)\)\s*$", r", \1", line)  # 'Name (Issuer, 2020)' -> fields
        trailing = _TRAILING_DATES.search(line)
        if trailing and _row_dates(line, trailing):  # 'Name · Issuer   Mar 2023 – Mar 2026'
            year, expires = year or trailing.group(1), expires or _expiry(trailing.group(2))
            # the separator or the word before the dates goes with them: 'CompTIA Security+ - Feb 2021', 'Name –
            # Issued Mar 2022', 'Six Sigma Green Belt: March 2019'
            line = _DATE_WORD.sub("", line[: trailing.start()].rstrip(" ·|,;:-–—")).rstrip(" ·|,;:-–—")
        elif dated := CERT_DATE_RE.search(" " + line):
            year, expires = year or dated.group(1), expires or _expiry(dated.group(2))
            spaced = " " + line
            line = (spaced[: dated.start()] + spaced[dated.end():]).strip()
        # ' | ' (the box's and older resumes') and ' · ' (the app's rows) separate the fields, so a name may keep a
        # comma ('Oracle Certified Professional, Java SE 11')
        pieces = re.split(r"\s+[|·]\s+", line) if _ROW_SEPARATOR.search(line) else re.split(r"\s*[|·]\s*|,\s+", line)
        parts = [_balanced(part.strip(" ,;|")) for part in pieces]
        parts = [part for part in parts if part]
        if not parts or not re.search(r"[A-Za-z]", parts[0]):
            continue
        name, issuer = parts[0], parts[1] if len(parts) > 1 else ""
        same = next((c for c in certifications if same_certification(name, c.name)), None)
        if same is not None:  # the same one again: kept once, with a link either line gave
            same.url = same.url or url
            continue
        certifications.append(Certification(name=name, issuer=issuer, year=year, expires=expires, url=url))
    return certifications


MAX_OWN_CERTIFICATIONS = 100  # a pasted list longer than this is refused
_ROW_NUMBER = re.compile(r"\(?\d{1,3}[.)]?")  # a table's number cell: '1', '16.', '(3)'
_LEAD_NUMBER = re.compile(r"^\s*\(?\d{1,3}[.)]\s+")  # '1. AWS ...', '3) AWS ...'
_HEADER_CELLS = frozenset({"s.no.", "s.no", "no.", "no", "#", "certification", "certifications", "name",
                           "exam code", "code"})
# A table's header row names its columns: only these are read, so an exam code is never taken for an issuer
_COLUMNS = {
    "name": {"certification", "certifications", "certificate", "name", "credential", "license", "licence"},
    "issuer": {"issuer", "issued by", "organization", "organisation", "provider", "vendor", "authority", "body"},
    "year": {"year", "date", "issued", "earned", "obtained", "date earned", "issue date", "issued on"},
    "expires": {"expires", "expiry", "expiration", "expiration date", "expiry date", "expires on", "valid until",
                "valid through", "valid till"},
}


def _table_header(cells: list[str]) -> dict[int, str] | None:
    roles = {index: role for index, cell in enumerate(cells) for role, words in _COLUMNS.items()
             if cell.strip().lower().rstrip(":") in words}
    return roles if "name" in roles.values() else None


def read_certification_list(text: str, refused: list[str] | None = None) -> list[Certification]:
    """The certifications a person pastes on the Profile page: one per line ('Name', 'Name, Issuer, 2023',
    'Name | Issuer | Mar 2023'), or rows copied from a table, whose cells are split by tabs. A header row says which
    column is the name (and the issuer, the year earned and the expiry date); without one, a row's first cell is the
    name, its first date the year earned and a second date the expiry date. Number and exam-code columns and numbered
    titles between the rows ('2. Backend Engineer') are left out, and so is a bullet copied from Word ('•<tab>Name').
    The same certification twice is kept once. A line may end with the certification's link, and a table's cell may
    hold it (maybe after its label: 'Verify: https://...'): kept as its url when it is one the files can open, else
    added to `refused` (_parse_certifications); a link alone on a line is the link of the one above, and a link a
    narrow page wrapped onto the next line is read whole (_joined_links)."""
    lines = _joined_links([line for line in text.replace("\r", "").splitlines() if line.strip()])
    table = any("\t" in line for line in lines)
    header: dict[int, str] | None = None
    found: list[Certification] = []
    for line in lines:
        if "\t" in line:
            raw = [cell.strip() for cell in line.split("\t")]
            links = [(index, *take_link(cell)) for index, cell in enumerate(raw)]
            # a cell that is a link, maybe after its label ('Verify: https://...')
            links = [(index, link) for index, link, rest in links if link and not rest.strip()]
            url = next((kept for _index, link in links if (kept := _kept_link(link, refused))), "")
            raw = ["" if index in {index for index, _link in links} else cell for index, cell in enumerate(raw)]
            columns = _table_header(raw)
            if columns:
                header = columns
                continue
            if header:
                pick = {role: raw[index] for index, role in header.items() if index < len(raw)}
                name, issuer, year = pick.get("name", ""), pick.get("issuer", ""), pick.get("year", "")
                expires = _expiry(pick.get("expires", ""))
            else:
                cells = [c for c in raw if c and not _ROW_NUMBER.fullmatch(c) and _LIST_MARK.sub("", c).strip()]
                if not cells or cells[0].lower() in _HEADER_CELLS:
                    continue
                if len(cells) == 1:  # a bullet and a whole line ('•<tab>Name, Issuer, 2022'), or a name and its link
                    read = _parse_certifications(cells, refused)
                    if read and url and not read[-1].url:
                        read[-1].url = url
                    found += read
                    continue
                name, issuer = cells[0], ""
                dates = [c for c in cells[1:] if re.fullmatch(_CERT_YEAR, c, re.IGNORECASE)]
                year, expires = (dates + ["", ""])[:2]
            name = _LIST_MARK.sub("", name).strip()
            if name and re.search(r"[A-Za-z]", name):
                found.append(Certification(name=name, issuer=issuer.strip(), year=year.strip(),
                                           expires=_expiry(expires), url=url))
            continue
        if table and _LEAD_NUMBER.match(line) and not _TITLE_IS_CREDENTIAL.search(line):
            continue  # a numbered title between a table's rows ('2. Backend Engineer', '4. AI Engineer')
        line = _LEAD_NUMBER.sub("", line).strip()
        if line.lower().rstrip(":") in _HEADER_CELLS:
            continue
        link, rest = take_link(_LIST_MARK.sub("", line))
        if link and not rest.strip():  # a link alone, under its certification
            url = _kept_link(link, refused)
            if url and found and not found[-1].url:
                found[-1].url = url
            continue
        found += _parse_certifications([line], refused)
    unique: list[Certification] = []
    for cert in found:
        same = next((other for other in unique if same_certification(cert.name, other.name)), None)
        if same is None:
            unique.append(cert)
        elif not same.url:  # the same one again: kept once, with a link either line gave
            same.url = cert.url
    return unique


def _header_items(line: str) -> list[str]:
    """A header line's items: the parts between its separators and gaps. Three spaces or more (a tab, by now) part two
    items ('Senior Data Engineer<TAB>Austin, TX': a headline, then a place), and so do two spaces, as in
    'Austin, TX  78701', but not inside one place ('New  York, NY'), unless a job title comes before them ('Senior Data
    Engineer  Austin, TX')."""
    items: list[str] = []
    for part in SEPARATOR_RE.split(line):
        for piece in _WIDE_GAP.split(part):
            words = _GAP.split(piece)
            one_place = (LOCATION_RE.fullmatch(piece.strip(" ,")) and len(words[0].split()) == 1
                         and not _reads_as_title(words[0]))
            items += [piece] if one_place else words
    return items


def _site_pairs(line: str, label: re.Pattern[str] = _SITE_LABEL) -> list[tuple[str, str]]:
    """A header line's items as a web address is looked for in them, each with its label: split at its separators,
    gaps, commas and semicolons, each without a label such as 'GitHub:' before it (given back in small letters without
    its colon, "" for none), brackets around it or a full stop after it."""
    pairs = []
    for item in _SITE_ITEMS.split(line):
        found = label.match(item)
        name = item[:found.end()].strip().rstrip(":").strip().lower() if found else ""
        pairs.append((name, item[found.end() if found else 0:].strip(" ()[]<>").rstrip(".")))
    return pairs


def _site_items(line: str, label: re.Pattern[str] = _SITE_LABEL) -> list[str]:
    """A header line's items as a web address is looked for in them, without their labels (_site_pairs)."""
    return [item for _name, item in _site_pairs(line, label)]


def _names_a_site(label: str) -> bool:
    """True when a label (from _site_pairs) is "" or names a site: 'portfolio', 'personal website', 'my github page'."""
    return all(word in _SITE_WORDS for word in re.split(r"[ '&/-]+", label) if word)


def _reads_as_sentence(line: str) -> bool:
    """True when a header line is words of a sentence, as a summary or a tagline under the contact lines is ('Data
    engineer at Northwind Labs, www.northwind.example, since 2022.'): no email, phone or LinkedIn address on it, and an
    item other than a web address holds a word with no capital letter or digit, apart from small linking words. Its
    addresses are an employer's or a project's, not the person's. A headline, a place or a line of links is none
    ('Senior Data Engineer | github.com/taylorquinn', 'Berlin', 'Portfolio: taylorquinn.dev'). A label is no words of
    the item when it has one or two words or names a site ('My GitHub page:'), so 'Most proud of: github.com/...' is a
    sentence."""
    if ("@" in line and EMAIL_RE.search(line)) or PHONE_RE.search(line) or LINKEDIN_RE.search(line):
        return False
    for (_short, item), (label, address) in zip(_site_pairs(line, _SHORT_LABEL), _site_pairs(line)):
        if label and _names_a_site(label):
            item = address
        if item and not _ADDRESS.fullmatch(item) and not _capitalized(item):
            return True
    return False


def _bare(item: str) -> bool:
    """True when an item is an address written without http(s):// or www. (BARE_SITE_RE), never an email's or
    LinkedIn's."""
    return bool(BARE_SITE_RE.fullmatch(item)) and "@" not in item and "linkedin.com" not in item.lower()


def _bare_site(lines: list[str]) -> str:
    """The first address written without http(s):// or www. ('taylorquinn.dev', as the app's own files print the
    website) on a contact line of the header, or on a line of nothing but such addresses right after one, where a
    contact line that wrapped puts the website. A contact line holds the email, a phone, LinkedIn's address or another
    web address, and does not read as a sentence (_reads_as_sentence). Only an address with no label before it or one
    that names a site ('Portfolio:', 'My website:'), never another one ('Skype: taylor.quinn'), nor a GitHub or GitLab
    address (_github's). "" when there is none."""
    after_contact = False
    for line in lines:
        pairs = [(label, item) for label, item in _site_pairs(line) if item]
        contact = not _reads_as_sentence(line) and bool(
            ("@" in line and EMAIL_RE.search(line)) or PHONE_RE.search(line) or LINKEDIN_RE.search(line)
            or any(CODE_SITE_RE.fullmatch(item) or WEB_RE.fullmatch(item) for _label, item in pairs))
        only_sites = bool(pairs) and all(_bare(item) for _label, item in pairs)
        if contact or (after_contact and only_sites):
            for label, item in pairs:
                if _bare(item) and not CODE_SITE.fullmatch(item) and _names_a_site(label):
                    return item
        after_contact = contact or (after_contact and only_sites)
    return ""


def _own_sites(lines: list[str]) -> list[str]:
    """The header lines' items a person's own address is looked for in: each an item of its line on its own
    (_site_items), never words of a sentence ('Maintainer of github.com/northwind/etl-kit'), and none of a line that
    reads as one (_reads_as_sentence: a summary or tagline under the contact lines, with an employer's site or a
    project's repository)."""
    return [item for line in lines if not _reads_as_sentence(line) for item in _site_items(line)]


def _github(lines: list[str]) -> str:
    """The person's GitHub or GitLab address, from the header lines: the first one among their own sites (_own_sites,
    CODE_SITE: 'github.com/taylorquinn', 'https://www.gitlab.com/tquinn/'). As written; "" when there is none."""
    return next((item for item in _own_sites(lines) if CODE_SITE.fullmatch(item)), "")


def _website(lines: list[str]) -> str:
    """The person's own site other than LinkedIn, GitHub and GitLab (a portfolio, a blog), from the header lines: the
    first address among their own sites (_own_sites) written with http(s):// or www. that is none of those, else the
    first one written without them on a contact line (_bare_site). As written; "" when there is none."""
    found = next((item for item in _own_sites(lines) if WEB_RE.fullmatch(item) and not CODE_SITE.fullmatch(item)
                  and "linkedin.com" not in item.lower()), "")
    return found or _bare_site(lines)


def _only_sites(line: str) -> bool:
    """True when the line holds nothing but web addresses (each maybe after a label): it is never the name."""
    items = [item for item in _site_items(line) if item]
    return bool(items) and all(CODE_SITE_RE.fullmatch(item) or WEB_RE.fullmatch(item) for item in items)


def _without_sites(line: str) -> str:
    """The line without its web addresses (GitHub, GitLab, or written with http(s):// or www.)."""
    return WEB_RE.sub(" ", CODE_SITE_RE.sub(" ", line))


def parse_resume_text(text: str) -> Profile:
    # A tab is a gap like the spaces before right-aligned dates: Word files (the app's own too) put dates on a tab stop.
    # A run of tabs or spaces is one gap.
    lines = [_GAPS.sub("   ", ln).strip() for ln in text.replace("\r", "").splitlines() if ln.strip()]
    head, sections = _split_sections(lines)
    if not sections["experience"]:
        # the only Experience heading may be a side label in title case run into the job title beside it, as a
        # two-column template gives it ('Experience Senior Data Engineer'): the job-title check takes it for a title
        without_check = _split_sections(lines, title_check=False)
        if without_check[1]["experience"]:
            head, sections = without_check
    top = head[:10] if head else lines[:10]

    email_match = EMAIL_RE.search(text)
    email = email_match.group(0) if email_match else ""
    phone_match = PHONE_RE.search(" ".join(top)) or PHONE_RE.search(text)
    phone = phone_match.group(0).strip() if phone_match else ""
    linkedin_match = LINKEDIN_RE.search(text)
    linkedin = linkedin_match.group(0) if linkedin_match else ""
    # only from lines before the first heading: when the text starts with one (the contact details in a Word table,
    # whose text comes last, or in its page header), `top` is the body's, with a bullet's repository in it. GitHub and
    # a portfolio are both kept, each in its own field.
    github, website = _github(head[:10]), _website(head[:10])

    name = ""
    for line in top:
        if EMAIL_RE.search(line) or PHONE_RE.search(line) or "linkedin" in line.lower() or _only_sites(line):
            continue
        if 1 <= len(line.split()) <= 5 and not any(ch.isdigit() for ch in line):
            name = line.strip()
            break

    location = ""
    for line in top:  # a web address is never part of the place
        cleaned = EMAIL_RE.sub("", PHONE_RE.sub("", LINKEDIN_RE.sub("", _without_sites(line))))
        for chunk in _header_items(cleaned):
            chunk = chunk.strip(" ,")
            if chunk != name and LOCATION_RE.fullmatch(chunk):
                location = chunk
                break
        if location:
            break

    return Profile(
        name=name,
        contact=Contact(email=email, phone=phone, linkedin=linkedin, location=location, website=website,
                        github=github),
        companies=_read_companies(sections["experience"]),
        education=_parse_education(sections["education"]),
        certifications=_parse_certifications(sections["certifications"]),
    )
