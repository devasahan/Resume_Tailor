"""Certificate files (PDF, Word or TXT) -> the certifications they show, for the Profile page's Certifications box.

The person uploads their certificates (one certification or one course in each, as AWS, Microsoft, Coursera and most
other issuers give them), a list (one per line, or a table) or a whole resume (only its Certifications section is
read). What is read is added to the box text, one per line, as the box writes a saved one ('AWS Certified Developer –
Associate | Amazon Web Services | Mar 2024 - Mar 2027'), and saved only when they click Save certifications. The reader
is the one Settings > Base-resume reader picks for resumes: a model (the file's text IS sent to that provider), or the
built-in rules here (free, nothing is sent), which also read a file when the model fails or the daily cost cap is
reached. The files are read in memory and never kept. A file that is only a picture (a scan, a photo) has no text to
read: the person types that one.
"""
from __future__ import annotations

import asyncio
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from docx.oxml.ns import qn
from docx.table import Table

from ..llm.base import CostCapError
from ..llm.router import Router, keeps_settings
from ..llm.schema import strict_json_schema
from ..pipeline.facts import MONTHS, parse_point
from ..pipeline.generate import GenerationFailed, Outcome, generate_validated
from ..pipeline.validate import (
    _CERT_ABBREVIATION,
    _without_brackets,
    same_certification,
)
from ..prompts import certificates_system, certificates_user
from ..schemas import EMAIL_RE, CertificateFile, Certification
from ..storage.db import Database
from .heuristic import (
    _ACRONYM,
    _CREDENTIAL_LINE,
    _HEADER_CELLS,
    _LEAD_NUMBER,
    _LIST_MARK,
    _MONTH_NAME,
    PHONE_RE,
    _capitalized,
    _parse_certifications,
    _split_sections,
    read_certification_list,
)
from .resume_parser import (
    MAX_BYTES,
    MAX_CHARS,
    READ_BUSY_SECONDS,
    file_kind,
    open_docx,
    pdf_text,
    record_cost,
)

log = logging.getLogger(__name__)

MAX_CERTIFICATE_FILES = 10  # read in one upload; each file after these gets a note
MAX_NAME_CHARS = 150  # a longer "name" is a sentence or a paragraph, never a certification's
MAX_ISSUER_CHARS = 100
MAX_BOX_CHARS = 20_000  # as the box (app/main.py CertificationList): what the box holds is read up to this
MAX_BOX_LINES = 200  # ... and its lines up to this (Save takes 100 certifications)
MAX_LIST_LINES = 250  # of one list or section, read: 100 certifications with LinkedIn's lines under some of them

# Each file's note, after its name ('badge.png: upload a PDF, Word (.docx) or TXT file.')
TYPE_NOTE = "upload a PDF, Word (.docx) or TXT file."
SIZE_NOTE = "larger than 5 MB."
PICTURE_NOTE = "no text found (it is a picture or a scan), so type this one in the box."
BROKEN_NOTE = "this file could not be read. Save it again as a PDF or Word file, then upload it."
NONE_NOTE = "no certification found: type it in the box."
MANY_NOTE = f"not read. Upload at most {MAX_CERTIFICATE_FILES} files at once."
ALREADY_NOTE = "already in the box."
RULES_NOTE = "The built-in rules read it instead."
INVENTED_NOTE = "the model named certifications the file does not show, so the built-in rules read it instead."
USER_RULES_NOTE = "the AI reader could not be used, so the built-in rules read this file."  # no model named to users

_PAGE = "\f"  # between a PDF's pages: a file of several certificates has one on each page
_MC_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"


# ------------------------------------------------------------------ the file's text
class NoText(ValueError):
    """The file holds no letters at all: a picture or a scan."""


def certificate_text(data: bytes, filename: str) -> str:
    """The text of an uploaded certificate file, read as the resume upload reads one (app/parsing/resume_parser.py: a
    PDF's first 10 pages, 5 MB, the unzip guard), but any text at all will do: a certificate is short. A PDF keeps its
    own spaces (a letter-spaced heading's words stay apart) and its pages apart (_PAGE); a Word file gives its lines in
    order, the lines of its text boxes once, and each table row as one line, its cells parted by tabs (as rows copied
    from a table are pasted). ValueError with the file's note when it cannot be read; NoText when it has no letters."""
    if len(data) > MAX_BYTES:
        raise ValueError(SIZE_NOTE)
    kind = file_kind(filename)
    if not kind:
        raise ValueError(TYPE_NOTE)
    try:
        if kind == "pdf":
            text = pdf_text(data, keep_blank_chars=True, separator=_PAGE)
        elif kind == "docx":
            text = _docx_text(open_docx(data))
        elif data[:2] in (b"\xff\xfe", b"\xfe\xff"):  # a TXT file in UTF-16 (Windows Notepad's "Unicode")
            text = data.decode("utf-16", errors="replace")
        else:  # UTF-8, maybe with the byte order mark Windows editors put first
            text = data.decode("utf-8-sig", errors="replace")
    except Exception as exc:  # a file the libraries cannot open, whatever they raise
        raise ValueError(BROKEN_NOTE) from exc
    if not re.search(r"[^\W\d_]", text):
        raise NoText(PICTURE_NOTE)
    return text.strip()[:MAX_CHARS]


def _docx_text(doc) -> str:
    lines: list[str] = []
    for block in doc.iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                cells, seen = [], []
                for cell in row.cells:
                    if any(cell._tc is tc for tc in seen):  # a merged cell comes once for each column it spans
                        continue
                    seen.append(cell._tc)
                    cells.append(" ".join(cell.text.split()))
                lines.append("\t".join(cells))
        else:
            lines.append(block.text)
            lines += _text_box_lines(block._p)
    return "\n".join(lines)


def _text_box_lines(paragraph) -> list[str]:
    """The lines in a Word paragraph's text boxes (a certificate made in Word often puts its text in them). Word writes
    each box twice, the second copy for old readers (inside mc:Fallback): that copy is left out."""
    lines = []
    for box in paragraph.iter(qn("w:txbxContent")):
        if any(parent.tag == _MC_FALLBACK for parent in box.iterancestors()):
            continue
        for line in box.iter(qn("w:p")):
            lines.append("".join(node.text or "" for node in line.iter(qn("w:t"))))
    return lines


# ------------------------------------------------------------------ dates
_DAY = r"(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?"
_YEAR = r"(?:19|20)\d{2}"
# A date with its day ('March 15, 2024', '15 March 2024', '15-Mar-2024', '2024-03-15', '03/15/2024', '15.03.2024'), or a
# month and year the box does not read as written ('2024-03', 'March, 2024', 'Mar-2024')
_DAY_DATE = re.compile(
    rf"\b(?P<m1>{_MONTH_NAME})\s*{_DAY},?\s+(?P<y1>{_YEAR})\b"
    rf"|\b{_DAY}(?:\s+|-)(?:of\s+)?(?P<m2>{_MONTH_NAME}),?(?:\s+|-)(?P<y2>{_YEAR})\b"
    rf"|\b(?P<y3>{_YEAR})[-/.](?P<n3>0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])\b"
    rf"|\b(?P<a4>\d{{1,2}})(?P<s4>[-/.])(?P<b4>\d{{1,2}})(?P=s4)(?P<y4>{_YEAR})\b"
    rf"|\b(?P<y5>{_YEAR})-(?P<n5>0[1-9]|1[0-2])\b(?![-/.]\d)"
    rf"|\b(?P<m6>{_MONTH_NAME})(?:,\s*|-)(?P<y6>{_YEAR})\b",
    re.IGNORECASE)
# A date as the box writes one and reads it back (app/parsing/heuristic.py _ROW_DATE): 'Mar 2024', 'March 2024',
# '03/2024', '2024'
_BOX_DATE = rf"(?:{_MONTH_NAME}\s+|(?:0?[1-9]|1[0-2])/)?{_YEAR}"
_DATE = re.compile(rf"(?<![\w/]){_BOX_DATE}(?![\w/])", re.IGNORECASE)
_BARE_YEAR = re.compile(_YEAR)
_SHORT_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _month(word: str) -> int:
    word = word.lower().rstrip(".")
    return MONTHS.get(word[:4]) or MONTHS[word[:3]]


def _plain_date(found: re.Match[str]) -> str:
    """A date found by _DAY_DATE as its month and year ('Mar 2024'), or its year alone when the order of its day and
    month is not clear ('05/03/2024': the 5th of March in Europe, May the 3rd in the US). 15/03 is the 15th of March and
    03/15 March the 15th."""
    part = found.groupdict()
    if part["y4"]:
        first, second = int(part["a4"]), int(part["b4"])
        if first > 12 and second > 12 or not first or not second:
            return found.group(0)  # not a date
        month = second if first > 12 else first if second > 12 or first == second else 0
        return f"{_SHORT_MONTHS[month - 1]} {part['y4']}" if month else part["y4"]
    if part["m1"] or part["m2"] or part["m6"]:
        month, year = _month(part["m1"] or part["m2"] or part["m6"]), part["y1"] or part["y2"] or part["y6"]
    else:
        month, year = int(part["n3"] or part["n5"]), part["y3"] or part["y5"]
    return f"{_SHORT_MONTHS[month - 1]} {year}"


def box_date(value: str) -> str:
    """A date as the box writes it, so Save certifications reads it back: as written when the box reads it ('Mar 2024',
    'March 2024', '03/2024', '2024'), else its month and year ('March 15, 2024' -> 'Mar 2024'; '05/03/2024', whose month
    is not clear, -> '2024'); "" for anything else ('No expiration', 'Lifetime')."""
    value = " ".join(value.split()).strip(" .,;:()")
    if re.fullmatch(_BOX_DATE, value, re.IGNORECASE):
        return value
    whole = _DAY_DATE.fullmatch(value)
    plain = _plain_date(whole) if whole else ""
    return plain if re.fullmatch(_BOX_DATE, plain, re.IGNORECASE) else ""


# Labels for a certificate's dates ('Issue Date:', 'Expiration Date', 'Valid until', 'Date of achievement'). The longer
# ones come first: 'Expiration Date' is no 'Date'.
_EXPIRY = (r"expires?(?:\s+on)?|expiry(?:\s+date)?|expiration(?:\s+date)?|exp\.|date\s+of\s+expir(?:y|ation)|"
           r"valid\s+(?:until|through|thru|till|to)|good\s+(?:until|through|thru)|renewal\s+(?:date|due)|"
           r"recertification\s+(?:date|due)")
_ISSUED = (r"issued(?:\s+on)?|issue\s+date|date\s+(?:of\s+)?issue|date\s+issued|issuance\s+date|awarded(?:\s+on)?|"
           r"date\s+awarded|earned(?:\s+on)?|date\s+earned|completed(?:\s+on)?|completion\s+date|"
           r"date\s+(?:of\s+)?completion|date\s+completed|achieved(?:\s+on)?|date\s+of\s+achievement|"
           r"achievement\s+date|certified(?:\s+(?:on|since))?|certification\s+date|date\s+(?:of\s+)?certification|"
           r"date\s+certified|granted(?:\s+on)?|(?:original\s+)?grant\s+date|date\s+granted|valid\s+from|"
           r"effective(?:\s+date)?|passed(?:\s+on)?|exam\s+date|since|date")
_LABEL = re.compile(rf"(?<![\w-])(?:(?P<expires>{_EXPIRY})|(?P<issued>{_ISSUED}))(?![\w-])", re.IGNORECASE)
# A label and its date: 'Issue Date: Mar 2024', 'Certified: Mar 2024', 'Valid until Mar 2027' (not 'Microsoft
# Certified: Azure ...')
_LABEL_VALUE = re.compile(rf"(?<![\w-])(?:{_EXPIRY}|{_ISSUED})\s?:?\s?(?:on\s)?{_BOX_DATE}(?![\w/])", re.IGNORECASE)
_COLON_DATE = re.compile(rf"\s?:\s?(?:on\s)?{_BOX_DATE}(?![\w/])", re.IGNORECASE)
_RANGE = frozenset({"-", "–", "—", "to", "through", "until", "till"})


def _dated(line: str) -> str:
    """The line with each date that has its day written as its month and year ('Issue Date: March 15, 2024' ->
    'Issue Date: Mar 2024'), so a date reads the same everywhere, as the box writes it."""
    return _DAY_DATE.sub(_plain_date, line)


def _label_of(before: str) -> str:
    """'issued' or 'expires' when the text before a date ends with its label ('Issue Date: ', 'Valid until '), else
    ""."""
    last = None
    for last in _LABEL.finditer(before):
        pass
    if last is None:
        return ""
    rest = before[last.end():].strip(" :.,-–—\t")
    if rest and rest.lower() != "on":
        return ""
    return "expires" if last.group("expires") else "issued"


def _line_dates(line: str) -> list[list[str]]:
    """Each date in a line as [date, kind]: 'issued', 'expires' or "" (no label). The end of a range ('Mar 2024 -
    Mar 2027') is the date it expires, its start the date it was earned."""
    found: list[list[str]] = []
    end = 0
    for match in _DATE.finditer(line):
        before = line[end:match.start()]
        kind = _label_of(before)
        if not kind and found and before.strip().lower() in _RANGE:
            kind = "expires"
            found[-1][1] = found[-1][1] or "issued"
        found.append([match.group(0), kind])
        end = match.end()
    return found


def _label_kinds(line: str) -> list[str]:
    """The kinds of the labels on a line that holds only labels ('Date of certification   Valid through', over the
    dates themselves), in order; [] for any other line."""
    if _LABEL.sub("", line).strip(" :|·-–—\t"):
        return []
    return ["expires" if found.group("expires") else "issued" for found in _LABEL.finditer(line)]


def _only_dates(line: str) -> bool:
    return not _DATE.sub("", line).strip(" ,;|·-–—\t")


def _certificate_dates(lines: list[str]) -> tuple[str, str]:
    """(the date it was earned, the date it expires) of one certificate, by their labels: on the date's own line, or on
    the line over a line of dates alone. With no label for the date it was earned, the one month-and-year date in the
    text is that date (a course certificate dates itself at the top); a year alone without a label is none (© 2024)."""
    issued = expires = ""
    unlabeled: list[str] = []
    for index, line in enumerate(lines):
        dates = _line_dates(line)
        if dates and index and not any(kind for _date, kind in dates) and _only_dates(line):
            kinds = _label_kinds(lines[index - 1])
            for date, kind in zip(dates, kinds):
                date[1] = kind
        for date, kind in dates:
            if kind == "issued" and not issued:
                issued = date
            elif kind == "expires" and not expires:
                expires = date
            elif not kind and not _BARE_YEAR.fullmatch(date):
                unlabeled.append(date)
    if not issued and len(set(unlabeled)) == 1:
        issued = unlabeled[0]
    return issued, expires


# ------------------------------------------------------------------ what a certification's name never is
# A web address: with http(s):// or www., or a host ending in a small-letter domain ('coursera.org/verify/...'); never
# '.NET'
_LINK = re.compile(r"https?://|www\.|\b[\w-]+\.(?:com|org|net|io|edu|gov|dev|ai|co|us|uk|info|biz)\b")
# A credential's number or code, or a line about checking one: 'Validation Number: ...', 'Credential ID ...', 'Cisco ID
# No. ...', 'Verify at:'
_ID = re.compile(
    r"\b(?:validation|verification|credential|certificate|certification|certificant|license|licence|member(?:ship)?|"
    r"candidate|registration|record|serial|badge|confirmation)\s*(?:number|no\b\.?|#|id\b|code)|\b(?:id|no)\s*[.:#]|"
    r"\b(?:verify|validate)\b|^\s*(?:id|code|number)\s*[:#]", re.IGNORECASE)
# ... or the number itself: capitals and digits ('9QX7B2KLD1E4', 'TSU-2024-0315-7781'), or a long number ('001234567');
# an exam code is shorter ('SAA-C03')
_CODE = re.compile(r"(?<![\w-])(?:(?=[A-Z0-9-]*\d)(?=[A-Z0-9-]*[A-Z])[A-Z0-9][A-Z0-9-]{7,}|\d{6,})(?![\w-])")
# Words in small letters that only a sentence of the certificate has ('has successfully completed', 'This certifies
# that', 'in recognition of'), never a certification's name
_SENTENCE = re.compile(
    r"\b(?:has|have|had|is|are|was|were|been|being|hereby|successfully|completed|certify|certifies|certifying|that|"
    r"this|these|recognized|recognised|requirements|presented|achieved|earned|fulfilled|granted|bestows|upon|confirms?|"
    r"confirmed|verified|identity|participation|authorized|authorised|offered|their|his|her|please|visit|awarded|"
    r"demonstrated|attended|signed)\b")
# A signer's line ('Jordan Rivera, Vice President, Training and Certification'), unless it names a credential
_SIGNER = re.compile(r"\b(?:president|vp|director|chief|officer|ceo|cto|coo|cfo|chair(?:man|woman|person)?|dean|"
                     r"registrar|provost|secretary|founder|instructor|signature|signed|head\s+of)\b", re.IGNORECASE)
# A heading's words: a line of only these is a heading ('CERTIFICATE OF COMPLETION', 'My certifications')
_HEADING_WORDS = frozenset({
    "certificate", "certificates", "certification", "certifications", "certified", "certify", "of", "the", "in",
    "and", "for", "a", "an", "this", "is", "to", "completion", "achievement", "accomplishment", "excellence",
    "participation", "attainment", "recognition", "appreciation", "merit", "award", "awards", "my", "list", "license",
    "licenses", "licence", "licences", "credential", "credentials", "professional", "honors", "honours", "course",
    "program", "programme", "training", "digital", "badge", "badges", "official"})


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _is_person(text: str, names: list[str]) -> bool:
    """True when the text holds one of the person's names: each word of it ('Taylor J. Quinn' holds 'Taylor Quinn')."""
    words = set(re.findall(r"[^\W\d_]+", text.lower()))
    return any(parts and all(part in words for part in parts)
               for parts in (re.findall(r"[^\W\d_]{2,}", name.lower()) for name in names))


def _name_ok(text: str, names: list[str]) -> bool:
    """True when a text can be a certification's name: never the person's name, a credential's number, a web address,
    a date or its label, a sentence of the certificate, a signer's line, a heading, or an issuer's name alone."""
    if not 2 <= len(text) <= MAX_NAME_CHARS or len(re.findall(r"[^\W\d_]", _DATE.sub("", text))) < 2:
        return False
    if _LINK.search(text) or _ID.search(text) or _CODE.search(text) or _SENTENCE.search(text):
        return False
    if _SIGNER.search(text) and not re.search(r"\bcertified\b", text, re.IGNORECASE):
        return False
    if _LABEL_VALUE.search(text) or not _LABEL.sub("", _DATE.sub("", text)).strip(" :|·,;-–—\t"):
        return False
    words = re.findall(r"[^\W\d_]+", text.lower())
    if all(word in _HEADING_WORDS for word in words) or _known_alone(text):
        return False
    return not _is_person(text, names)


# ------------------------------------------------------------------ issuers
# Issuers a certificate names, as each writes its own name (its text may use a short one: 'AWS'). Course sites come
# last: they offer other issuers' courses ('authorized by Tailspin University and offered through Coursera').
_ISSUERS = [(issuer, re.compile(rf"(?<![\w.-])(?:{pattern})(?![\w-])", re.IGNORECASE)) for issuer, pattern in (
    ("Amazon Web Services", r"amazon\s+web\s+services|aws"), ("Microsoft", r"microsoft"),
    ("Google Cloud", r"google\s+cloud"), ("Google", r"google"), ("Scrum Alliance", r"scrum\s+alliance"),
    ("Scrum.org", r"scrum\.org"), ("Project Management Institute", r"project\s+management\s+institute|pmi"),
    ("CompTIA", r"comptia"), ("Cisco", r"cisco"), ("Oracle", r"oracle"), ("Salesforce", r"salesforce"),
    ("The Linux Foundation", r"(?:the\s+)?linux\s+foundation"),
    ("Cloud Native Computing Foundation", r"cloud\s+native\s+computing\s+foundation|cncf"),
    ("ISC2", r"\(isc\)\s*(?:2|²)|isc\s*(?:2|²)"), ("ISACA", r"isaca"), ("EC-Council", r"ec-council"),
    ("GIAC", r"giac"), ("Red Hat", r"red\s+hat"), ("HashiCorp", r"hashicorp"), ("Databricks", r"databricks"),
    ("Snowflake", r"snowflake"), ("IBM", r"ibm"), ("Meta", r"meta"), ("NVIDIA", r"nvidia"), ("VMware", r"vmware"),
    ("SAP", r"sap"), ("ServiceNow", r"servicenow"), ("Atlassian", r"atlassian"), ("Tableau", r"tableau"),
    ("Splunk", r"splunk"), ("PeopleCert", r"peoplecert"), ("AXELOS", r"axelos"), ("IIBA", r"iiba"),
    ("Coursera", r"coursera"), ("edX", r"edx"), ("Udemy", r"udemy"), ("LinkedIn Learning", r"linkedin\s+learning"),
    ("Udacity", r"udacity"), ("DataCamp", r"datacamp"))]
_PLATFORMS = frozenset({"Coursera", "edX", "Udemy", "LinkedIn Learning", "Udacity", "DataCamp"})
# 'authorized by Tailspin University', 'issued by Contoso Academy': the issuer's name, in capitals, after the verb
_BY_ISSUER = re.compile(
    r"\b(?i:authori[sz]ed|issued|offered|awarded|granted|provided|presented|certified|accredited|conferred|endorsed|"
    r"delivered)\s+(?i:by):?\s+"
    r"(?P<org>(?:the[ \t]+)?[A-Z][\w&.'’-]*(?:[ \t]+(?:of|and|the|for|&|[A-Z][\w&.'’-]*)){0,7})")
# A line that names an organization ('Tailspin University', 'Fabrikam Training Institute', 'Contoso Labs Inc.')
_ORG_WORDS = re.compile(
    r"\b(?:university|college|institute|school|academy|polytechnic|foundation|association|society|council|board|"
    r"alliance|consortium|federation|organi[sz]ation|agency|center|centre|labs?|inc|llc|ltd|limited|corp|corporation|"
    r"company|group|gmbh|plc)\b", re.IGNORECASE)


def _known(text: str) -> str:
    """The issuer a text names first ('AWS' -> 'Amazon Web Services'), a course site only when it names no other; ""
    when it names none."""
    found = []
    for order, (issuer, pattern) in enumerate(_ISSUERS):
        match = pattern.search(text)
        if match:
            found.append((issuer in _PLATFORMS, match.start(), order, issuer))
    return min(found)[3] if found else ""


def _named_in(issuer: str, text: str) -> bool:
    """True when the text names this issuer: as written, or (for an issuer's own name) by a name of it ('Amazon Web
    Services' in a text that says 'AWS')."""
    if _letters(issuer) in _letters(text):
        return True
    own = _known(issuer) if _known_alone(issuer) else ""
    return bool(own) and any(pattern.search(text) for known, pattern in _ISSUERS if known == own)


def _known_alone(text: str) -> bool:
    """True for an issuer's name alone ('CompTIA', 'Amazon Web Services (AWS)'): no certification's name."""
    rest = text
    for _issuer, pattern in _ISSUERS:
        rest = pattern.sub("", rest)
    return not re.sub(r"[\s()\[\],.&-]+", "", rest) and rest != text


def _org_line(line: str, name: str, names: list[str]) -> bool:
    """True for a line that names an organization ('Tailspin University'), never the line the credential's name came
    from; the name may hold it ('Contoso Academy' for 'Contoso Academy Certified Analyst')."""
    return (1 <= len(line.split()) <= 6 and "," not in line and not re.search(r"\d", line)
            and bool(_ORG_WORDS.search(line)) and _capitalized(line) and not _SENTENCE.search(line)
            and not _LINK.search(line) and not _is_person(line, names) and _letters(name) not in _letters(line))


def _issuer(lines: list[str], name: str, names: list[str]) -> str:
    """The issuer a certificate names: after 'authorized by' / 'issued by' ('Tailspin University'), else one the
    credential's name names ('AWS Certified ...': Amazon Web Services), else the first one its text names ('Scrum
    Alliance', 'Project Management Institute'), else a line that names an organization ('Tailspin University'), else
    the course site it was offered through ('Coursera'). "" when it names none."""
    text = "\n".join(lines)
    by = _BY_ISSUER.search(text)
    if by:
        org = re.sub(r"(?:\s+(?:of|and|the|for|&))+$", "", by.group("org")).strip(" .,")
        if 2 <= len(org) <= MAX_ISSUER_CHARS and not _is_person(org, names):
            return _known(org) if _known_alone(org) else org
    for issuer, pattern in _ISSUERS:
        if issuer not in _PLATFORMS and pattern.search(name):
            return issuer
    named = _known(text)
    if named and named not in _PLATFORMS:
        return named
    org = next((line for line in lines if _org_line(line, name, names)), "")
    return org or named


# ------------------------------------------------------------------ one certificate
# The words of a certificate's sentences ('has successfully completed', 'is hereby designated', 'This certifies that',
# 'Certificate of Completion'): a text with one is a certificate
_SENTENCE_MARK = re.compile(
    r"\b(?:certif(?:y|ies)\s+that|this\s+is\s+to\s+certify|(?:has|have)\s+(?:successfully\s+)?(?:completed|earned|"
    r"achieved|passed|attained|fulfilled|met)|has\s+been\s+(?:awarded|granted|designated|recognized|certified)|"
    r"is\s+hereby|(?:is|be)\s+recognized\s+as|presented\s+to|awarded\s+to|granted\s+to|bestows\s+upon|"
    r"in\s+recognition\s+of|for\s+(?:successfully\s+)?completing|the\s+(?:title|designation)\s+of|certificate\s+of\s+"
    r"(?:completion|achievement|accomplishment|excellence|participation|attainment|recognition|competence|"
    r"proficiency))\b", re.IGNORECASE)
# The words just before a certificate's credential or course name; the last of them on a line counts ('has successfully
# completed the requirements to be recognized as a' Microsoft Certified: ...)
_LEAD_IN = re.compile(
    r"\b(?:completed|completing|completion\s+of|achieved|achieving|earned|earning|passed|passing|attained|"
    r"(?:recognized|recognised|certified|qualified)\s+as|designated(?:\s+as)?|awarded|granted|"
    r"(?:title|designation|credential)\s+of)\b", re.IGNORECASE)
# The words between those and the name ('the course', 'their:', Coursera's 'the online, non-credit Specialization');
# certification and certificate only in small letters
_FILLER = frozenset({
    "a", "an", "the", "their", "his", "her", "its", "as", "to", "be", "of", "for", "in", "and", "this", "following",
    "course", "courses", "program", "programme", "training", "online", "requirements", "requirement", "successfully",
    "hereby", "has", "have", "been", "is", "on", "by", "with", "all", "title", "designation", "credential", "named",
    "called", "entitled", "non-credit", "noncredit", "specialization", "specialisation"})
_TRAIL = frozenset({"certification", "certificate", "credential", "course", "program", "programme", "exam",
                    "examination", "badge", "training", "requirements"})
_END_DATE = re.compile(rf"(?:^|\s)(?:on\s)?{_BOX_DATE}$", re.IGNORECASE)
# A line that goes on on the next one: it ends with a dash, a colon, a joining word or 'Certified' ('Google Cloud
# Certified' over 'Professional Cloud Architect')
_OPEN_END = re.compile(r"(?:[-–—:,&/]|\b(?:of|and|for|in|the|to|with|on|at|certified))\s*$", re.IGNORECASE)
_TO_PERSON = re.compile(
    r"\b(?:certif(?:y|ies)\s+that|presented\s+to|awarded\s+to|granted\s+to|issued\s+to|conferred\s+(?:up)?on|"
    r"bestows\s+upon|is\s+to\s+certify)\s*:?(?P<rest>.*)$", re.IGNORECASE)
_SENTENCE_START = re.compile(r"(?:has|have|is|was)\b", re.IGNORECASE)
# Where the person's name ends in 'presented to Taylor J. Quinn for completing ...'
_AFTER_NAME = re.compile(r"[,;:]|\s(?:for|in|on|who|upon|as|has|have|is|was)\s", re.IGNORECASE)


def _name_part(text: str) -> str:
    """The name in a line of a certificate, without the sentence's words around it ('the Oracle Certified Professional:
    Java SE 17 Developer certification' -> 'Oracle Certified Professional: Java SE 17 Developer') or a date after it."""
    words = _END_DATE.sub("", text).split()
    while words and (words[0].lower().strip(":;,.") in _FILLER or words[0] in ("certification", "certificate")
                     or not re.search(r"\w", words[0])):
        words.pop(0)
    while words and (words[-1].strip(":;,.") in _TRAIL or not re.search(r"\w", words[-1])):
        words.pop()
    return " ".join(words).strip(" :;,.\"'“”‘’-–—")


def _joined(lines: list[str], index: int, names: list[str]) -> str:
    """The name on line `index`, with the next line when the name goes on there ('AWS Certified Solutions Architect –'
    over 'Associate')."""
    line = lines[index]
    if index + 1 < len(lines) and _OPEN_END.search(line) and _name_ok(_name_part(lines[index + 1]), names):
        return _name_part(f"{line} {lines[index + 1]}")
    return _name_part(line)


def _credential_lines(lines: list[str], names: list[str], most: int = 2) -> list[str]:
    """Up to `most` lines that read as a credential's name ('Salesforce Certified Platform Developer I'), each with the
    line it goes on to (_joined), in order."""
    found: list[str] = []
    index = 0
    while index < len(lines) and len(found) < most:
        name = _name_part(lines[index])
        if _name_ok(name, names) and _CREDENTIAL_LINE.search(name):
            whole = _joined(lines, index, names)
            index += whole != name
            if not any(same_certification(whole, other) for other in found):
                found.append(whole)
        index += 1
    return found


def _certificate_name(lines: list[str], names: list[str]) -> str:
    """A certificate's credential or course name: the words after its sentence's last lead-in ('... is hereby
    designated a' Certified ScrumMaster), on that line or one of the next two; else its first line that reads as a
    credential's name. "" when no line is sure."""
    for index, line in enumerate(lines):
        leads = list(_LEAD_IN.finditer(line))
        if not leads:
            continue
        raw = line[leads[-1].end():]
        rest = _name_part(raw)
        if _name_ok(rest, names):  # on the lead-in's own line, maybe going on on the next ('has earned the AWS ... –')
            following = lines[index + 1] if index + 1 < len(lines) else ""
            if following and _OPEN_END.search(raw) and _name_ok(_name_part(following), names):
                return _name_part(f"{raw} {following}")
            return rest
        # on one of the next two lines; a line that names a credential before one that may be a person's name (the
        # person's line under 'has awarded', when the resume spells the name another way)
        nearby = [at for at in range(index + 1, min(index + 3, len(lines))) if _name_ok(_name_part(lines[at]), names)]
        if nearby:
            chosen = nearby[0]
            if len(nearby) > 1 and _person_like(_name_part(lines[chosen])) \
                    and _CREDENTIAL_LINE.search(_name_part(lines[nearby[1]])):
                chosen = nearby[1]
            return _joined(lines, chosen, names)
    credentials = _credential_lines(lines, names, most=1)
    return credentials[0] if credentials else ""


def _certificate(lines: list[str], names: list[str]) -> list[Certification]:
    """One certificate's certification: its credential's or course's name, the issuer it names and its dates by their
    labels. [] when no name is sure."""
    name = _certificate_name(lines, names)
    if not name:
        return []
    issued, expires = _certificate_dates(lines)
    return [Certification(name=name, issuer=_issuer(lines, name, names), year=issued, expires=expires)]


def _person_like(text: str) -> bool:
    """True when a line reads as a person's name: a few capitalized words with no credential, sentence or
    organization's words ('Taylor Quinn'; not 'Contoso Academy')."""
    words = text.split()
    return (1 <= len(words) <= 5 and len(text) <= 60 and not re.search(r"\d", text) and _capitalized(text)
            and not _CREDENTIAL_LINE.search(text) and not _SENTENCE.search(text) and not _ORG_WORDS.search(text)
            and not _known(text))


def _people(lines: list[str], person: str) -> list[str]:
    """The person's names: the resume's, without letters after a comma ('Taylor Quinn, PMP'), when it reads as a
    person's name (never a title read as one, 'Data Engineer'); and the one a certificate is made out to ('This
    certifies that' Taylor Quinn; 'presented to Taylor Quinn for ...'; the line over 'has successfully completed')."""
    own = person.split(",")[0].strip()
    names = [own] if _person_like(own) else []
    for index, line in enumerate(lines):
        intro = _TO_PERSON.search(line)
        if intro:
            rest = _AFTER_NAME.split(intro.group("rest"))[0].strip(" ,.:;")
            if not rest and index + 1 < len(lines):
                rest = lines[index + 1]
            if _person_like(rest):
                names.append(rest)
        if index and _SENTENCE_START.match(line) and _person_like(lines[index - 1]):
            names.append(lines[index - 1])
    return names


def _labelled(line: str) -> bool:
    """True for a certificate's label line: a date's label at its start (after at most two words: 'PMP Expiration
    Date'), one that names a date or validity ('Issue Date', 'Valid until') or has a colon and a date ('Certified:
    Mar 2024'). A list's 'Issued Mar 2024 · Expires Mar 2027' (LinkedIn's) is none, and so are a table's row and a
    name with a colon ('Microsoft Certified: Azure Fundamentals')."""
    found = _LABEL.search(line)
    if "\t" in line or not found or len(line[:found.start()].split()) > 2:
        return False
    return bool(re.search(r"date|valid", found.group(0), re.IGNORECASE) or _COLON_DATE.match(line, found.end()))


def _certificate_like(lines: list[str]) -> bool:
    return any(_SENTENCE_MARK.search(line) or _labelled(line) for line in lines)


# ------------------------------------------------------------------ lists and sections
def _as_dates_line(line: str) -> str:
    """A certificate's label line in a list ('Issue Date: Mar 2024   Expiration Date: Mar 2027') as LinkedIn writes the
    dates under a certification ('Issued Mar 2024 · Expires Mar 2027'), which the list reader gives to the one above."""
    dates = _line_dates(line)
    if not dates or _LABEL.sub("", _DATE.sub("", line)).strip(" :|·,;-–—\t") or not all(kind for _d, kind in dates):
        return line
    return " · ".join(f"{'Issued' if kind == 'issued' else 'Expires'} {date}" for date, kind in dates)


def _listed(lines: list[str]) -> list[Certification]:
    """A list's certifications, as the box reads pasted ones: one per line with LinkedIn's lines under them
    (_parse_certifications, as a resume's section is read), or a table's rows (read_certification_list). An issuer's
    name alone under a name is that one's issuer ('The Linux Foundation' under 'Certified Kubernetes Administrator'),
    which the list reader would take for a certification of its own."""
    lines = [_as_dates_line(line) for line in lines[:MAX_LIST_LINES]]
    if any("\t" in line for line in lines):
        return read_certification_list("\n".join(lines))
    joined: list[str] = []
    for line in (_LEAD_NUMBER.sub("", line) for line in lines if line.lower().rstrip(":") not in _HEADER_CELLS):
        if (joined and _known_alone(line) and not _known_alone(joined[-1]) and not _DATE.search(joined[-1])
                and not re.search(r"\s[|·]\s|,", joined[-1])):  # not under a row that has its issuer or dates
            joined[-1] = f"{joined[-1]} | {line}"
        else:
            joined.append(line)
    return _parse_certifications(joined)


def _credential_like(cert: Certification) -> bool:
    """True when a list's line reads as a certification: credential words or letters ('Certified', 'Associate', 'CKA',
    'Security+'), an issuer's name ('CompTIA ...'), or its dates. A note ('Buy milk') is none."""
    return bool(_CREDENTIAL_LINE.search(cert.name) or _ACRONYM.search(cert.name) or re.search(r"\w\+", cert.name)
                or _known(cert.name) or cert.year or cert.expires)


def _list_of(lines: list[str]) -> list[Certification]:
    return [cert for cert in _listed(lines) if _credential_like(cert)]


# ------------------------------------------------------------------ one file's text, by the rules
def _plain(text: str) -> str:
    """The text with no ® or ™, and its characters in their plain form: one PDF gives 'ﬁ' as one character
    ('Certiﬁed'), another 'Ｃｅｒｔ' in wide letters."""
    return unicodedata.normalize("NFKC", re.sub("[®™©℠]", "", text))


def _clean(line: str) -> str:
    """A line in plain characters (_plain), its letter-spaced words in plain words ('C E R T I F I E D   S C R U M' ->
    'CERTIFIED SCRUM': three spaces or more between its words, one between their letters), and single spaces (tabs
    stay: they part a table's cells)."""
    line = _plain(line)
    chunks = re.split(r" {2,}", line)
    spaced = [len(tokens) >= 2 and all(len(token) == 1 for token in tokens)
              for tokens in (chunk.split(" ") for chunk in chunks)]
    if any(spaced):
        line = " ".join(chunk.replace(" ", "") if letters else chunk for chunk, letters in zip(chunks, spaced))
    return re.sub(r"[^\S\t\n]+", " ", line).strip()


def _field(text: str) -> str:
    """A name or an issuer as the box holds it: one line in plain characters (_plain), no '|' or '·' (they part the
    box's fields)."""
    text = re.sub(r" ?[|·] ?", " - ", " ".join(_plain(text).split()))
    return text.strip(" \"'“”‘’.,;:-–—")


def _tidy(cert: Certification, names: list[str]) -> Certification | None:
    """A row as the box will hold it, or None when its name cannot be a certification's (_name_ok). Its dates are
    written as the box writes them, an issuer that is no organization's name is left out, and the row is the one Save
    certifications reads back from its line (box_line): a name with a comma and nothing after it is read as a name and
    an issuer ('Oracle Certified Professional, Java SE 11 Developer'), as a pasted one is."""
    name = _field(_LEAD_NUMBER.sub("", _LIST_MARK.sub("", cert.name.strip())))
    if not _name_ok(name, names):
        return None
    issuer = _field(cert.issuer)
    if len(issuer) > MAX_ISSUER_CHARS or _LINK.search(issuer) or _ID.search(issuer) or _CODE.search(issuer) \
            or _SENTENCE.search(issuer) or _is_person(issuer, names) or not re.search(r"[^\W\d_]", issuer):
        issuer = ""
    row = Certification(name=name, issuer=issuer, year=box_date(cert.year), expires=box_date(cert.expires))
    back = read_certification_list(box_line(row))
    if len(back) == 1 and back[0] != row and read_certification_list(box_line(back[0])) == back:
        row = back[0]
    return row if _name_ok(row.name, names) else None


class _Seen:
    """Certifications met so far, to tell quickly whether another is one of them (validate.same_certification). Two
    can be one only when they share a spelling (their letters, with or without their bracket) or one is an abbreviation
    alone ('PMP'), so only those are compared: a long list is not compared pair by pair."""

    def __init__(self, certifications: list[Certification] = ()):
        self.names: list[str] = []
        self.spellings: dict[str, list[int]] = {}
        self.alone: list[int] = []
        for cert in certifications:
            self.add(cert.name)

    @staticmethod
    def _keys(name: str) -> set[str]:
        return {_letters(name), _letters(_without_brackets(name))} - {""}

    def has(self, name: str) -> bool:
        if _CERT_ABBREVIATION.fullmatch(name.strip()):
            maybe: set[int] | range = range(len(self.names))
        else:
            maybe = {index for key in self._keys(name) for index in self.spellings.get(key, ())} | set(self.alone)
        return any(same_certification(name, self.names[index]) for index in maybe)

    def add(self, name: str) -> None:
        index = len(self.names)
        self.names.append(name)
        for key in self._keys(name):
            self.spellings.setdefault(key, []).append(index)
        if _CERT_ABBREVIATION.fullmatch(name.strip()):
            self.alone.append(index)


def _tidied(rows: list[Certification], names: list[str]) -> list[Certification]:
    kept: list[Certification] = []
    seen = _Seen()
    for row in rows:
        tidy = _tidy(row, names)
        if tidy is not None and not seen.has(tidy.name):
            kept.append(tidy)
            seen.add(tidy.name)
    return kept


def _lines(text: str) -> list[list[str]]:
    """The text's pages, each as its lines, cleaned (_clean) with their dates as the box writes them (_dated)."""
    pages = [[_dated(_clean(line)) for line in page.splitlines()] for page in text.split(_PAGE)]
    return [lines for lines in ([line for line in page if line] for page in pages) if lines]


def read_certificate_text(text: str, person: str = "") -> list[Certification]:
    """The certifications a file's text shows, by the rules (`person`: the resume's name, never one of them).

    A whole resume gives only its Certifications section's entries, and so does a list under such a heading. A
    certificate gives one: its credential's or course's name, its issuer and its dates by their labels; a PDF of
    several certificates, one for each page. Any other text is a list: each line that reads as a certification ('Name
    | Issuer | Mar 2024', LinkedIn's lines, a table's rows), as the box reads pasted ones. Nothing that is the person's
    name, a credential's number, a web address or a sentence of the certificate is ever a certification."""
    pages = _lines(text)
    lines = [line for page in pages for line in page]
    if not lines:
        return []
    names = _people(lines, person)
    _head, sections = _split_sections(lines)
    resume = bool(sections["experience"]) or bool(sections["education"] and (EMAIL_RE.search(text)
                                                                              or PHONE_RE.search(text)))
    certificate = _certificate_like(lines)
    if resume or (sections["certifications"] and not certificate):
        rows = _listed(sections["certifications"])
    elif certificate:
        groups = [page for page in pages if _certificate_like(page)]
        rows = []
        for group in groups if len(groups) > 1 else [lines]:
            if not any(_SENTENCE_MARK.search(line) for line in group) and len(_credential_lines(group, names)) > 1:
                rows += _list_of(group)  # dates under several names: a list ('Issue Date: ...' under each)
            else:
                rows += _certificate(group, names)
    else:
        rows = _list_of(lines)
    return _tidied(rows, names)


# ------------------------------------------------------------------ the model's answer
def _shown(rows: list[Certification], text: str, person: str) -> list[Certification]:
    """The model's rows that the file shows. The model is asked to copy each value as written: a name the file does not
    show is left out (or its bracket, when only that is not shown: '(SAA-C03)'), and so are an issuer and dates it
    does not show. An issuer's own name counts as shown when the file names it so ('AWS': Amazon Web Services)."""
    lines = [line for page in _lines(text) for line in page]
    normal = "\n".join(lines)
    letters = _letters(normal)
    points: set[tuple[int, int]] = set()
    years: set[int] = set()
    for date in _DATE.findall(normal):
        point = parse_point(date, is_end=False)
        if point:
            years.add(point[0])
            if not _BARE_YEAR.fullmatch(date):  # a year alone shows no month
                points.add(point)
    names = _people(lines, person)
    kept: list[Certification] = []
    for row in rows:
        name = _field(row.name)
        if _letters(name) not in letters:
            bare = re.sub(r"\s*\([^()]*\)", "", name).strip()
            if len(bare.split()) < 2 or _letters(bare) not in letters:
                continue
            name = bare
        issuer = _field(row.issuer)
        if issuer and not _named_in(issuer, normal):
            issuer = ""
        dates = []
        for value in (row.year, row.expires):
            date = box_date(value)
            point = parse_point(date, is_end=False) if date else None
            shown = point is not None and (int(date) in years if _BARE_YEAR.fullmatch(date) else point in points)
            dates.append(date if shown else "")
        kept.append(Certification(name=name, issuer=issuer, year=dates[0], expires=dates[1]))
    return _tidied(kept, names)


# ------------------------------------------------------------------ the upload
@dataclass
class FileRead:
    """What one uploaded file gave: its rows and how they were read, or why it gave none."""
    name: str
    rows: list[Certification] = field(default_factory=list)
    method: str = ""  # 'model:<id>' or 'rules'; "" when the file was not read
    problem: str = ""  # the file's note when it could not be read (too big, a picture, another type)
    fallback: str = ""  # why the rules read it instead of the model, as the admin is told


def file_label(filename: str | None, index: int) -> str:
    """A file's name as its note shows it: without folders, at most 120 characters ('File 3' when it has none)."""
    original = Path(filename or "").name
    if not original:
        return f"File {index + 1}"
    suffix = Path(original).suffix[:10]
    return original if len(original) <= 120 else Path(original).stem[: 120 - len(suffix)] + suffix


async def _read_file(router: Router, db: Database, name: str, data: bytes | None, model_id: str | None, *,
                     user_id: int | None, person: str) -> FileRead:
    read = FileRead(name)
    if data is None:
        read.problem = MANY_NOTE
        return read
    try:
        text = await asyncio.to_thread(certificate_text, data, name)
    except ValueError as exc:
        read.problem = str(exc)
        return read
    if model_id:
        outcome: Outcome = Outcome()
        try:
            await generate_validated(
                router, [model_id], system=certificates_system(), user=certificates_user(text.replace(_PAGE, "\n\n")),
                schema=strict_json_schema(CertificateFile), schema_name="certificates",
                parse=CertificateFile.model_validate, context={"certificate_text": text, "person": person},
                outcome=outcome, busy_give_up=READ_BUSY_SECONDS,
            )
            answered = outcome.value.certifications  # type: ignore[union-attr]
            read.rows, read.method = _shown(answered, text, person), f"model:{model_id}"
            if read.rows or not answered:  # an empty answer is trusted: the file shows none
                return read
            read.fallback = INVENTED_NOTE
        except GenerationFailed as exc:
            read.fallback = f"the model could not read it ({str(exc)[:160]}). {RULES_NOTE}"
        except CostCapError as exc:
            read.fallback = f"{str(exc)[:200]} {RULES_NOTE}"
        finally:
            record_cost(db, model_id, outcome, user_id, task="certificates")
    read.rows = await asyncio.to_thread(read_certificate_text, text, person)
    read.method = "rules"
    return read


async def _read_safely(router: Router, db: Database, name: str, data: bytes | None, model_id: str | None, *,
                       user_id: int | None, person: str) -> FileRead:
    """One file's reading: a file that breaks it gets a note, and the others are still read."""
    try:
        return await _read_file(router, db, name, data, model_id, user_id=user_id, person=person)
    except Exception:  # one bad file never stops the others
        log.exception("A certificate file could not be read")
        return FileRead(name, problem=BROKEN_NOTE)


def box_line(cert: Certification) -> str:
    """A certification as the box writes a saved one (profile.html asText): 'Name | Issuer | Mar 2024 - Mar 2027',
    'Name | Issuer | Mar 2024', 'Name | Expires Mar 2027'. Save certifications reads it back as the same row."""
    dates = f"{cert.year} - {cert.expires}" if cert.year and cert.expires else cert.year or (
        f"Expires {cert.expires}" if cert.expires else "")
    return " | ".join(part for part in (cert.name, cert.issuer, dates) if part)


def _count(number: int, word: str) -> str:
    return f"{number} {word}{'' if number == 1 else 's'}"


def _summary(found: int, added: int, files: int) -> str:
    """The status line under the box: 'Read 3 certifications from 3 files. Check them, then click Save
    certifications.'"""
    if not found:
        return "No certification was read. The notes below say why."
    read = f"Read {_count(found, 'certification')} from {_count(files, 'file')}."
    if not added:
        return f"{read} {'It is' if found == 1 else 'They are'} already in the box."
    already = found - added
    more = f" {already} {'was' if already == 1 else 'were'} already in the box." if already else ""
    return f"{read}{more} Check them, then click Save certifications."


@keeps_settings
async def read_certificate_files(router: Router, db: Database, files: list[tuple[str, bytes | None]], box_text: str,
                                 model_id: str | None, *, user_id: int | None = None, person: str = "",
                                 admin: bool = False) -> dict:
    """Read uploaded certificate files together (one model call for each), for the Certifications box: `files` are
    (name, content), None for one not read (past MAX_CERTIFICATE_FILES); `model_id` is the Base-resume reader's model
    (None: the rules). Returns the lines to add to the box (one already in `box_text`, or in an earlier file, is not
    added again), their rows, a note for each file that gave none (plain words; the admin also reads why the rules
    read one instead of the model), the status line, and the reader ('' for a user: no model is named to them).
    Nothing is saved."""
    reads = await asyncio.gather(*(_read_safely(router, db, name, data, model_id, user_id=user_id, person=person)
                                   for name, data in files))
    box_lines = box_text[:MAX_BOX_CHARS].replace("\r", "").splitlines()[:MAX_BOX_LINES]
    existing = _Seen(await asyncio.to_thread(read_certification_list, "\n".join(box_lines)))
    seen = _Seen()
    found: list[Certification] = []
    added: list[Certification] = []
    notes: list[str] = []
    with_rows = 0
    for read in reads:
        if read.problem:
            notes.append(f"{read.name}: {read.problem}")
            continue
        if read.fallback:
            notes.append(f"{read.name}: {read.fallback if admin else USER_RULES_NOTE}")
        if not read.rows:
            notes.append(f"{read.name}: {NONE_NOTE}")
            continue
        with_rows += 1
        new = 0
        for cert in read.rows:
            if seen.has(cert.name):  # read from an earlier file
                continue
            seen.add(cert.name)
            found.append(cert)
            if not existing.has(cert.name):
                added.append(cert)
                new += 1
        if not new:
            notes.append(f"{read.name}: {ALREADY_NOTE}")
    return {
        "lines": [box_line(cert) for cert in added],
        "certifications": [cert.model_dump() for cert in added],
        "found": len(found),
        "notes": notes,
        "summary": _summary(len(found), len(added), with_rows),
        "method": (f"model:{model_id}" if model_id else "rules") if admin else "",
    }
