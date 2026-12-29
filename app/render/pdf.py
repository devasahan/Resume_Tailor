"""Resume and cover letter PDFs, drawn directly with fpdf2.

Pure Python: no system libraries (no Pango/Cairo/GTK), so the file is the same on Windows, macOS and Linux. Bundled
fonts only (Inter in four weights; EB Garamond for the new design, below; free look-alikes of common resume fonts
for a resume in the person's own design, own_sheet), single column, real text, no tables, images
or icons: the layout ATS parsers read best. The contact line's email is clickable (an invisible link annotation over
its text, so it looks as without it), and LinkedIn, GitHub and the website print as short words, 'LinkedIn', 'GitHub'
and 'Portfolio', underlined and opening their addresses, as the owner's own resume does (contact_items); so does a
certification's link: the word 'Credential' on the right of its line in a layout 3 resume (credential_line), and a
'Verify' at the end of its line in a run made before (certification_runs).

The look is the owner's design "standard" (a US Letter page drawn at 816 x 1056 CSS px): a centred header (the name,
the title line: the title, then its specialties after lighter bars, and the contact line), small spaced capitals in
navy for the section headings with a thin gray rule beside them, the job title first on each job line,
gray bullet markers and a column for the skills labels. Every size and gap below is the design's px value as a share of
its 13.5 px body text, so each step of the size ladder (app/pipeline/fit.py) is the same design, only larger or smaller.
The ladder's last two steps also bring the gaps between the body's parts closer (FitStyle.spacing), so a long career of
many short jobs keeps the pages it took before the restyle, and the very last puts each skills label in line with its
values (FitStyle.inline_skills), so a very large skills section does too.

The code is a small typesetter: measure text, wrap it into lines, draw the lines top to bottom. Drawing in reading order
also gives a clean text layer for ATS extraction. A page break never splits a bullet, and never leaves a section heading
or a job line alone at the bottom of a page. A resume made since the two-page layout (FitStyle.layout 2) prints its
Certifications before Education and only the graduation date on an education row, and a two-page one for a career of 5
or more jobs starts page 2 at its third job (FitStyle.break_before_job). Since layout 3 (every new resume) the
Certifications section prints every certification the person saved that has not expired, each line the name and the
issuing company (printed_issuer) on the left and an underlined 'Credential' on the right, with no dates and no
'Verify' (credential_line). Laying out needs no fonts (text widths come
from the font tables, text_width): a sheet notes what to draw, and only the file made (Sheet.finish) loads the fonts
and draws it, so a size that is only tried (a fit step, a cover letter size) costs no font load.

Since layout 4 (every new resume, Item 18) a resume is drawn in the owner's own one-page design instead
(classic_sheet): EB Garamond in black only, a centred header (the name in bold small capitals, the title line joined by
' | ', the contact line joined by bullets, LinkedIn, GitHub and the website only when ticked on the Tailor page), bold
capital headings with a black rule under them, and the sections SUMMARY, PROFESSIONAL EXPERIENCE, EDUCATION AND
CERTIFICATIONS and SKILLS. Each job reads 'Company | company line' (Company.about, in italic) with its dates on the
right, then 'Title, Town (Mode)' and its bullets; the certifications' names share one 'Certifications:' line, each
name with a safe link a link over it that looks like plain text. Runs saved before draw exactly as they did. The cover
letter keeps the Inter look.

The latest resume PDFs are kept in memory (remember_resume_pdf), so the preview and the downloads that follow a run
serve the file its job made instead of laying the resume out again. A cover letter's PDF is kept the same way once its
preview has made it (cover_pdf), for the download that usually follows.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote, urlsplit

from fontTools.ttLib import TTFont
from fpdf import FPDF
from fpdf.enums import XPos, YPos

try:
    from fpdf.fonts import SubsetMap
except ImportError:  # an fpdf2 without it has nothing to forget
    SubsetMap = None

from ..pipeline.facts import CURRENT
from ..schemas import (
    EMAIL_RE,
    Certification,
    Company,
    Contact,
    CoverLetter,
    Education,
    FitStyle,
    Resume,
    SkillGroup,
    SourceDesign,
)
from ..timing import FONTS
from . import design_fonts

FONT_DIR = Path(__file__).parent / "fonts"

# Inter's four weights as fpdf2 font families, with their files. fpdf2 keeps at most four styles in a family ("", "B",
# "I" and "BI"), so Medium and SemiBold have families of their own.
REGULAR, MEDIUM, SEMIBOLD, BOLD = "regular", "medium", "semibold", "bold"
WEIGHTS = {
    REGULAR: ("Inter", "", "Inter-Regular.ttf"),  # body text
    MEDIUM: ("InterMedium", "", "Inter-Medium.ttf"),  # the title line under the name
    SEMIBOLD: ("InterSemiBold", "", "Inter-SemiBold.ttf"),  # job titles, skills labels, degrees, certification names
    BOLD: ("Inter", "B", "Inter-Bold.ttf"),  # the name and the section headings
}
CAP_HEIGHT = 0.7275  # Inter's capital letters are this share of the font size tall (1490 of 2048 units)

# The owner's own design (FitStyle.layout 4, every new resume since Item 18): EB Garamond in four styles, as fpdf2 font
# families with their files (app/render/fonts/README.txt), and Bold with small capitals for the name (its small letters
# drawn as EB Garamond's own small capitals). SemiBold is bundled with them but no text uses it yet.
G_REGULAR, G_ITALIC, G_SEMIBOLD, G_BOLD = "g-regular", "g-italic", "g-semibold", "g-bold"
G_SMALL_CAPS = "g-small-caps"
CLASSIC_WEIGHTS = {
    G_REGULAR: ("EBGaramond", "", "EBGaramond-Regular.ttf"),  # body text, the title line, the contact line, dates
    G_ITALIC: ("EBGaramond", "I", "EBGaramond-Italic.ttf"),  # the company line after a company's name
    G_SEMIBOLD: ("EBGaramondSemiBold", "", "EBGaramond-SemiBold.ttf"),
    G_BOLD: ("EBGaramond", "B", "EBGaramond-Bold.ttf"),  # headings, companies, job titles, schools, labels
    G_SMALL_CAPS: ("EBGaramondSC", "", "EBGaramond-BoldSC.ttf"),  # the name
}
# The look-alike fonts of a resume in the person's own design (FitStyle.layout 5, Item 20: design_fonts.py), each
# family in four styles: 'd-Carlito-BI' is Carlito Bold Italic. EB Garamond and Inter use the weights above (own_weight)
DESIGN_WEIGHTS = {
    f"d-{family}-{style}": (design_fonts.BUNDLED[family], style, design_fonts.style_file(family, "B" in style,
                                                                                         "I" in style))
    for family in design_fonts.BUNDLED for style in ("", "B", "I", "BI")
}
FONT_FILES = {**WEIGHTS, **CLASSIC_WEIGHTS, **DESIGN_WEIGHTS}  # every weight a sheet may draw in
ITALIC_WEIGHTS = frozenset({G_ITALIC} | {key for key in DESIGN_WEIGHTS if key.endswith("I")})


def own_weight(family: str, bold: bool = False, italic: bool = False) -> str:
    """The weight a sheet draws a bundled family's style in (FONT_FILES): a look-alike's own four styles, EB Garamond's
    Regular, Italic and Bold (its bold italic is Bold), and Inter's Regular and Bold (it has no italic)."""
    if family == design_fonts.GARAMOND:
        return G_BOLD if bold else G_ITALIC if italic else G_REGULAR
    if family == design_fonts.INTER:
        return BOLD if bold else REGULAR
    style = ("B" if bold else "") + ("I" if italic else "")
    return f"d-{family if family in design_fonts.BUNDLED else 'Arimo'}-{style}"

# The design's colours
INK = "#0F1216"  # the name, job titles, skills labels, degrees and certification names
TEXT = "#1B1F24"  # body text
SOFT = "#3A4049"  # what follows a job title (company, place, work mode), the school, the issuer
MUTED = "#454B54"  # the contact line and the dates
MARKER = "#5F6672"  # bullet markers
RULE = "#CDD3DB"  # the thin rules beside the headings and under the letter's header
ACCENT = "#1F3A5F"  # navy: the title line and the headings
BAR = "#9AA3AE"  # the bars between the title and its specialties on the title line: lighter than its navy words

DESIGN_PX = 13.5  # the design's body text in CSS px: an em below


def em(px: float) -> float:
    """A length of the design, in CSS px, as a share of its body text size."""
    return px / DESIGN_PX


DESIGN_SIZE = 10.125  # the design's body text in points (13.5 px): the first step of the size ladder
DESIGN_MARGIN = 0.667  # its side margins in inches (64 px)
TOP_MARGIN = 56 / 64  # the top and bottom margins as a share of the side ones (56 and 64 px in the design)

# Font sizes, as shares of the body size
NAME_SIZE = em(30)
TITLE_SIZE = em(15)  # the title line under the name
CONTACT_SIZE = em(12.5)
HEADING_SIZE = em(11.5)
JOB_SIZE = em(14)  # a job line
DATE_SIZE = em(12.5)  # the dates on the right of a row

# Line heights, as multiples of the font size (the design's own)
LINE = 1.42  # body text and the rows
NAME_LINE, TITLE_LINE, HEADING_LINE = 1.1, 1.3, 1.2

# Letter spacing in em of the text's own size. ATS readers built like pdfminer read letters 0.10 em or more apart as
# separate words, so the headings' spacing stays at or below 0.09 em.
NAME_TRACKING = -0.02
HEADING_TRACKING = 0.08
MAX_TRACKING = 0.09
assert HEADING_TRACKING <= MAX_TRACKING

# Gaps, as shares of the body size. Those between the body's parts (sections, jobs, bullets, rows: not the header's) are
# measured in Sheet.gap_unit, the body size times FitStyle.spacing (1, or less at the ladder's last two steps).
SECTION_GAP = em(20)  # above a section heading (left out at the top of a page)
HEADER_GAP = em(6)  # between the name, the title line and the contact line
HEADING_GAP = em(8)  # from a heading to its first line
JOB_GAP = em(12)  # between jobs
BULLETS_GAP = em(4)  # from a job line to its first bullet
BULLET_GAP = em(2)  # between bullets
SKILLS_ROW_GAP = em(3)  # between skills rows
ENTRY_GAP = em(4)  # between education and certification rows
LABEL_COLUMN = em(112)  # the skills labels' column
LABEL_GAP = em(16)  # from the labels' column to the values
LABEL_COLUMN_LIMIT = 0.4  # a label column wider than this share of the text width: labels in line with the values
RULE_GAP = em(12)  # from a heading's text to its rule
DATE_GAP = 1.0  # the least room between a row's text and its right-aligned dates
MARKER_END = em(17)  # a bullet's marker ("• ") ends here, from the left margin (where CSS puts an outside marker)
TEXT_INDENT = em(20)  # where a bullet's text starts: its hanging indent
RULE_WIDTH = 0.75  # points: the design's 1 px rules, and the underline under a word that is a link
UNDERLINE_DROP = 348 / 2048  # an underline's top is this share of the font size under the baseline (Inter's own)

# The owner's own design (FitStyle.layout 4): black text only, every size as a share of its 10.5 pt body text, so each
# step of its size ladder (fit.CLASSIC_LADDER) is the same design, only smaller
BLACK = "#000000"
CLASSIC_SIZE = 10.5  # the body text in points: the first step of its ladder
CLASSIC_MARGIN = 0.7  # the side margins in inches
CLASSIC_TOP = 0.55 / 0.7  # the top and bottom margins as a share of the side ones (0.55 in at the first step)
CLASSIC_LINE = 1.17  # the line height, as a multiple of the size: tight, as the owner's resume sets it
C_NAME_SIZE = 22 / 10.5  # the name
C_NAME_LINE = 1.15
C_HEADING_SIZE = 11.5 / 10.5  # a section heading
C_HEADING_LINE = 1.1
C_RULE_WIDTH = 0.8  # points: the black rule under a heading
C_HEADER_GAP = 0.12  # between the name, the title line and the contact line
C_SECTION_GAP = 0.62  # above a section heading (left out at the top of a page)
C_RULE_DROP = 0.08  # from a heading's line to its rule
C_HEADING_AFTER = 0.3  # from a heading's rule to its first line
C_JOB_GAP = 0.42  # between jobs
C_ENTRY_GAP = 0.12  # between schools, and before the Certifications line and the skills rows
CLASSIC_INDENT = 18 / 10.5  # a bullet's hanging indent (0.25 in at the first step)
C_LABEL_COLUMN = 108 / 10.5  # the skills labels' column (1.5 in at the first step) ...
C_LABEL_GAP = 0.8  # ... or the widest label and this gap, whichever is wider
CLASSIC_BAR, CLASSIC_DOT = " | ", " \u2022 "  # after a company's name and in the title line; in the contact line
CERTIFICATIONS_LABEL = "Certifications:"

# The words printed for a link, as the owner's own resume prints them: the contact line's LinkedIn, GitHub (GitLab for
# an address there) and website (link_word), the word on the right of a certification's line since layout 3
# (credential_line), and the word at the end of it in a run made before (certification_runs)
LINKEDIN_WORD, GITHUB_WORD, GITLAB_WORD, WEBSITE_WORD = "LinkedIn", "GitHub", "GitLab", "Portfolio"
CREDENTIAL, VERIFY = "Credential", "Verify"

SPACES = re.compile(r"(\s+)")


def display_url(url: str) -> str:
    """linkedin.com/in/name instead of https://www.linkedin.com/in/name/: shorter, and still ATS-readable.

    PDF viewers (Chrome, Edge, Acrobat) would turn text that starts with http(s):// or www. into a link by themselves;
    the printed text needs no prefix for that, as the PDF and the Word copy link it to the full address (web_link).
    """
    value = url.strip()
    for prefix in ("https://", "http://"):
        if value.lower().startswith(prefix):
            value = value[len(prefix):]
    if value.lower().startswith("www."):
        value = value[4:]
    return value.rstrip("/")


# ---------------------------------------------------------------------- the contact line's links
_SCHEME = re.compile(r"[a-z][a-z0-9+.-]*:", re.IGNORECASE)  # 'https:', 'mailto:', 'javascript:', 'localhost:'
_WEB_SCHEME = re.compile(r"https?://", re.IGNORECASE)
_HOST = re.compile(r"(?:[\w-]+\.)+[\w-]+(?::\d{1,5})?")  # a host name with a dot, maybe a port; no user name
_UNSAFE = frozenset("\"'`<>\\{}|^")  # characters a link never holds, nor the text it is made of


def _linkable(value: str) -> bool:
    """True when a link may hold every character of the value: printable ASCII other than a space, quotes, angle
    brackets, a backslash and the like, or a letter, digit or mark of another script (percent-encoded in the link).
    Never a space or an invisible character of any kind."""
    return bool(value) and all(
        (char.isascii() and char.isprintable() and char != " " and char not in _UNSAFE)
        or (not char.isascii() and unicodedata.category(char)[0] in "LNM") for char in value)


def _ascii(target: str) -> str:
    """The address in 7-bit ASCII, as a PDF's link and a URI must be: any other character percent-encoded (UTF-8)."""
    return "".join(char if char.isascii() else quote(char, safe="") for char in target)


def email_link(email: str) -> str:
    """'mailto:' and the address, for an email the app reads as one (EMAIL_RE, the whole value); "" for anything
    else, which stays plain text."""
    value = email.strip()
    return "mailto:" + _ascii(value) if _linkable(value) and EMAIL_RE.fullmatch(value) else ""


def web_link(url: str) -> str:
    """The address a LinkedIn, GitHub or website value opens: the value as written, its scheme in small letters when it
    starts with http:// or https:// (a site may have no https), else with 'https://' before it. Never the shorter form
    printed (display_url): 'www.' and a last '/' stay, as a site may answer only on www. The address holds ASCII only
    (_ascii). "" for anything that is no web address a browser can open, which stays plain text: a value with a
    space, quotes or angle brackets, another scheme (javascript:, data:, file:, mailto:) or no host name with a dot,
    'www.' not counted ('N/A', 'www.localhost'). The Profile page's Links box saves only a value this links
    (app/main.py checked_link)."""
    value = url.strip()
    if not _linkable(value):
        return ""
    scheme = _WEB_SCHEME.match(value)
    if scheme:
        target = scheme.group(0).lower() + value[scheme.end():]
    elif _SCHEME.match(value) or value.startswith("/"):
        return ""
    else:
        target = "https://" + value
    try:
        host = urlsplit(target).netloc
    except ValueError:  # a broken IPv6 address: 'https://[::1'
        return ""
    bare = host[4:] if host[:4].lower() == "www." else host
    return _ascii(target) if _HOST.fullmatch(host) and _HOST.fullmatch(bare) else ""


def link_word(kind: str, link: str) -> str:
    """The word the contact line prints for the contact's LinkedIn, GitHub or website (`kind` 'linkedin', 'github' or
    'website') that opens `link` (web_link): the site it opens, 'LinkedIn' for a page on linkedin.com ('uk.linkedin.com'
    too), 'GitHub' or 'GitLab' for one on github.com or gitlab.com, and 'Portfolio' for the website on any other site
    (a GitHub Pages site, 'taylorquinn.github.io', is one). "" for LinkedIn or GitHub on another site, which their word
    would misname: it prints as its address."""
    host = (urlsplit(link).hostname or "").lower().removeprefix("www.")
    if host == "linkedin.com" or host.endswith(".linkedin.com"):
        return LINKEDIN_WORD
    site = {"github.com": GITHUB_WORD, "gitlab.com": GITLAB_WORD}.get(host, "")
    return site or (WEBSITE_WORD if kind == "website" else "")


class ContactItem(NamedTuple):
    """One item of the contact line: its text as printed, the address it opens ("" for none), and whether the text is
    a word that stands for that address (link_word): such a word is underlined."""
    text: str
    link: str = ""
    word: bool = False


def contact_items(contact: Contact, words: bool = True) -> list[ContactItem]:
    """The contact line's items in the usual resume order (contact_parts), each with the address it opens when its
    value is safe to link (email_link, web_link): the place and the phone never do. The email prints as written.
    LinkedIn, GitHub and the website print as a short word for their address ('LinkedIn', 'GitHub', 'Portfolio':
    link_word), as the owner's own resume does, or, with `words` False (a plain-text use: a word there could not be
    clicked), as their address without https:// and www. (display_url). A value that is no safe web address prints as
    that text, never as a word that opens nothing. Missing parts are left out."""
    items = [ContactItem(contact.location), ContactItem(contact.phone),
             ContactItem(contact.email, email_link(contact.email))]
    for kind in ("linkedin", "github", "website"):
        value = getattr(contact, kind)
        link = web_link(value)
        word = link_word(kind, link) if link and words else ""
        items.append(ContactItem(word, link, True) if word else ContactItem(display_url(value), link))
    return [item._replace(text=item.text.strip()) for item in items if item.text and item.text.strip()]


def contact_parts(contact: Contact, words: bool = True) -> list[str]:
    """The usual resume order, whatever order the base resume used: City, State, Phone, Email, LinkedIn, GitHub,
    Portfolio, as printed (contact_items), or with `words` False each web address as text. Missing parts are left
    out."""
    return [item.text for item in contact_items(contact, words)]


def contact_line(contact: Contact, words: bool = True) -> str:
    """The contact details on one line, joined by middle dots as in the design: as the files print them, or with
    `words` False each web address as text, for a plain-text use (a word there could not be clicked)."""
    return " · ".join(contact_parts(contact, words))


def person_name(name: str) -> str:
    """Normal capitals for a name written all in capitals (or all small): 'TAYLOR QUINN BROOKS' -> 'Taylor Quinn Brooks'.
    A name that already mixes them ('Ann McDonald') stays as it is."""
    return name.title() if name.isupper() or name.islower() else name


def fmt_dates(start: str, end: str) -> str:
    """'Feb 2025 – Present': the design's en dash between two dates (a job's, a school's, or a certification's earned
    and expiry dates); one date alone as it is."""
    if start and end:
        return f"{start} – {end}"
    return start or end or ""


def education_dates(edu: Education, layout: int = 0) -> str:
    """An education row's dates on the right. Since the two-page layout (`layout` 2): only the graduation date, as
    written ('May 2020', or '2020' when only the year is known), and nothing when there is none (a start date alone
    is no graduation date); a study still going on ('Present') keeps its range ('Aug 2024 – Present'). Before it (0
    and 1): the range, 'Aug 2016 – May 2020'."""
    end = edu.end.strip().lower().rstrip(".")
    if layout < 2 or (end and end in CURRENT):
        return fmt_dates(edu.start, edu.end)
    return edu.end


# ---------------------------------------------------------------------- measuring
@cache
def advance_widths(weight: str) -> tuple[dict[int, int], int]:
    """Each character's advance width in a weight, in thousandths of an em rounded as fpdf2 rounds them, and the width
    fpdf2 gives a character the font does not have (its .notdef glyph). Read once per process: measuring by table is
    many times faster than asking fpdf2, which also writes a font change into the page for every measurement."""
    font = TTFont(FONT_DIR / FONT_FILES[weight][2], lazy=True)
    scale = 1000 / font["head"].unitsPerEm
    metrics = font["hmtx"].metrics
    widths = {code: round(scale * metrics[glyph][0] + 0.001) for code, glyph in font.getBestCmap().items()}
    return widths, round(scale * metrics[".notdef"][0])


@cache
def _covered(family: tuple[str, ...] = tuple(WEIGHTS)) -> frozenset[int]:
    """The characters every weight of a font family has (Inter's four weights share one character map; EB Garamond's
    italic has fewer than its upright styles, so it is a family of its own here)."""
    return frozenset.intersection(*(frozenset(advance_widths(weight)[0]) for weight in family))


# a character some look-alikes of the own design lack, and the words they print it in
SPELLED = {"\u20b9": "Rs ", "\u2191": "up ", "\u2193": "down ", "\u2192": "->", "\u2190": "<-"}


class _Drawable(dict):
    """A str.translate table for the text a PDF draws, filled in as characters are met. Inter lacks a few characters
    that the font before it had: the ligatures in text copied out of a PDF (ﬁ ﬂ ﬀ ﬃ ﬄ) and invisible marks such as a
    soft hyphen or a zero-width joiner. fpdf2 leaves a character the font lacks out of the page, while measuring counts
    it, so 'Certiﬁed' would print as 'Certied' with a gap after it. Such a character becomes its compatibility form
    when the fonts have all of that (ﬁ -> fi, a full-width Ａ -> A), or else its parts (the few symbols such as ≮ that
    Inter has only in parts); an invisible one is left out; any other stays as it is, and fpdf2 leaves it out as before
    (as it did Chinese and emoji with the old font too). Only the first DRAWABLE_LIMIT of those are kept in the table:
    text made of many thousands of different such characters does not fill a worker's memory.
    An accent or other mark on its own (one drawable() could not compose with its letter, as no letter has both the dot
    below and the acute of 'ẹ́', or the variation selector after ™ that an emoji keyboard types) is left out too, with
    the fonts' glyph for it or not: fpdf2 places no marks, so it would print beside its letter, not on it.
    Each font family has its own table (DRAWABLE for Inter, CLASSIC_DRAWABLE for EB Garamond's upright styles and
    ITALIC_DRAWABLE for its italic): `family` names its weights. In EB Garamond a symbol it lacks (a star, a check
    mark) is left out too, so it is not measured as an empty gap; Inter's table keeps it, as before.
    A look-alike of the person's own design (layout 5) that lacks the rupee sign or an arrow (Caladea has no rupee sign,
    Roboto no arrows) prints it in words (SPELLED: 'Rs 2.4 Cr', 'up 12'), so a figure never loses its currency."""

    def __init__(self, family: tuple[str, ...] = tuple(WEIGHTS)):
        super().__init__()
        self.family = family

    def __missing__(self, code: int) -> int | str | None:
        covered, char = _covered(self.family), chr(code)
        form = unicodedata.normalize("NFKC", char)
        category = unicodedata.category(char)
        if category in ("Mn", "Me"):
            value: int | str | None = None
        elif code in covered:
            value = code
        elif all(ord(part) in covered for part in form):
            value = form
        elif all(ord(part) in covered for part in unicodedata.normalize("NFD", char)):
            value = unicodedata.normalize("NFD", char)
        elif char in SPELLED and self.family[0] in DESIGN_WEIGHTS and all(ord(part) in covered
                                                                             for part in SPELLED[char]):
            value = SPELLED[char]
        elif category == "Cf" or (category == "So" and self.family != tuple(WEIGHTS)):
            value = None
        else:
            value = code
            if len(self) >= DRAWABLE_LIMIT:
                return value
        self[code] = value
        return value


DRAWABLE = _Drawable()
# EB Garamond's italic lacks a few characters its upright styles have (the superscript digits, as in 'm\u00b2'): it
# has a table of its own, so its gaps do not change the upright text
CLASSIC_DRAWABLE = _Drawable(tuple(weight for weight in CLASSIC_WEIGHTS if weight != G_ITALIC))
ITALIC_DRAWABLE = _Drawable((G_ITALIC,))
DRAWABLE_LIMIT = 20_000  # far more than a resume in any script meets, and about 2 MB
# each look-alike style's own table (the own design, layout 5), made when first used
DESIGN_DRAWABLE: dict[str, _Drawable] = {}


def drawable(text: str, weight: str = REGULAR) -> str:
    """`text` as the PDF draws it in `weight`: each accent composed with its letter first (fpdf2 places no accents, so
    a decomposed e with an acute accent, an e and then U+0301 as some systems type it, would put the accent beside the
    letter), then translated by its family's table (DRAWABLE for Inter, CLASSIC_DRAWABLE for EB Garamond's upright
    styles, ITALIC_DRAWABLE for its italic), which leaves out an accent no letter has with it."""
    if weight in DESIGN_WEIGHTS:
        table = DESIGN_DRAWABLE.get(weight) or DESIGN_DRAWABLE.setdefault(weight, _Drawable((weight,)))
    else:
        table = ITALIC_DRAWABLE if weight == G_ITALIC else CLASSIC_DRAWABLE if weight in CLASSIC_WEIGHTS else DRAWABLE
    return unicodedata.normalize("NFC", text).translate(table)


def char_spacing(tracking: float, size: float) -> float:
    """Letter spacing in points, as the PDF holds it (fpdf2 writes it with two decimals)."""
    return round(tracking * size, 2)


def text_width(text: str, weight: str, size: float, tracking: float = 0.0) -> float:
    """The width of `text` in points as the PDF draws it (see _Drawable), the same as fpdf2's get_string_width of that.
    Letter spacing follows every character, the last one too, as in the PDF (and in CSS)."""
    widths, missing = advance_widths(weight)
    text = drawable(text, weight)
    return sum(widths.get(ord(ch), missing) for ch in text) * size * 0.001 + char_spacing(tracking, size) * len(text)


def drawn_letters(text: str, weight: str) -> list[int]:
    """The advance widths (thousandths of an em) of the letters fpdf2 puts on the page for `text` in a weight:
    drawable(text) less the characters the weight lacks. fpdf2 leaves such a character out of the page (no letter, no
    room and no letter spacing: see _Drawable), while text_width counts it at the .notdef width, as fpdf2's
    get_string_width does, so a line is placed as measured and the letters after it are drawn further left."""
    widths, _missing = advance_widths(weight)
    return [widths[ord(ch)] for ch in drawable(text, weight) if ord(ch) in widths]


def fit_size(text: str, weight: str, size: float, width: float, floor: float = 11.0, tracking: float = 0.0) -> float:
    """Shrink a one-line text (the name, the title line) half a point at a time until it fits `width`, never below
    `floor`."""
    while size > floor and text_width(text, weight, size, tracking) > width:
        size = max(floor, size - 0.5)
    return size


def headline_size(headline: str, body: float, width: float) -> float:
    """The title line's size: the design's 15/13.5 of the body size, less only as far as needed to keep it on one line
    (never below the body size). Pure, so the Word file uses the same size without laying out a PDF."""
    return fit_size(headline, MEDIUM, TITLE_SIZE * body, width, floor=body)


TITLE_BAR = " | "  # between the title and each specialty on the title line
# The most the title line shows: the owner's 4 short areas since prompt v52 (rules.clean_specialties keeps a model's to
# it; a run made before kept at most 3, so it is drawn as it was)
MAX_SPECIALTIES = 4


def title_line(headline: str, specialties: Sequence[str], body: float, width: float) -> tuple[list[Run], float]:
    """The title line under the name and its size (prompt v45): the title, then ' | ' and each specialty ('Senior Data
    Engineer | Data Platforms | Streaming Pipelines | Snowflake | Healthcare'), the words in Medium navy and the bars
    lighter (BAR), at most MAX_SPECIALTIES of them. The last specialty goes while the line would not fit on one line at
    the body size, so it never wraps; the size is then headline_size's for the whole line. Without specialties (a run
    saved before prompt v45) it is the title alone, at headline_size, exactly as before. Pure and linear, so the Word
    file and the cover letter use the same."""
    kept = [item.strip() for item in specialties if item.strip()][:MAX_SPECIALTIES]
    while kept and text_width(TITLE_BAR.join([headline, *kept]), MEDIUM, body) > width:
        kept.pop()
    runs = [Run(headline, weight=MEDIUM, color=ACCENT)]
    for item in kept:
        runs += [Run(TITLE_BAR, weight=MEDIUM, color=BAR), Run(item, weight=MEDIUM, color=ACCENT)]
    return runs, headline_size(TITLE_BAR.join([headline, *kept]), body, width)


@dataclass
class Run:
    """Text in one style. `bold` stays for callers that pass it (Run(text, True)); a `weight` wins over it, and `bold`
    then says whether the weight reads as bold (SemiBold and Bold do, in Inter and in EB Garamond: the Word file uses
    it). `color` is a hex colour ("" for the body text's), `tracking` the letter spacing in em. `link` is the address
    the text opens when clicked ("" for none): a link annotation over it in the PDF, a hyperlink in the Word file, in
    the run's own look.
    `underline` draws a thin line under the text in its own colour (a word that is a link: 'LinkedIn', 'Credential',
    'Verify'); it changes neither the line's height nor where it wraps."""
    text: str
    bold: bool = False
    weight: str = ""
    color: str = ""
    tracking: float = 0.0
    link: str = ""
    underline: bool = False

    def __post_init__(self) -> None:
        self.weight = self.weight or (BOLD if self.bold else REGULAR)
        self.bold = self.weight in (SEMIBOLD, BOLD, G_SEMIBOLD, G_BOLD, G_SMALL_CAPS) or (
            self.weight in DESIGN_WEIGHTS and "B" in self.weight.rsplit("-", 1)[1])
        self.color = self.color or TEXT


@dataclass
class Piece:
    """A measured word or space of a wrapped line, in its run's style, with its run's link and underline."""
    text: str
    weight: str
    width: float
    color: str = TEXT
    tracking: float = 0.0
    link: str = ""
    underline: bool = False


Line = list[Piece]


def forget_glyph_caches() -> None:
    """fpdf2 caches two methods of its SubsetMap with functools.cache, keyed by the map itself, so every document's four
    fonts (fontTools' parsed glyphs, about 10 MB) stay in memory for the life of the process, and the server draws
    many documents. The cache only saves a lookup: pick() gives the same number for a character again, so emptying
    it is safe at any time, also while another thread lays out a document."""
    for name in ("pick", "get_glyph"):
        clear = getattr(getattr(SubsetMap, name, None), "cache_clear", None)
        if clear is not None:
            clear()


def _link_notes(line: Line, x: float, y: float, size: float, height: float) -> list[tuple]:
    """A ("link", address, x, y, width, height) note over each stretch of a line drawn from (x, y) whose pieces carry
    the same link: as tall as the line, and from the left to the right edge of that text as the PDF draws it; and an
    ("underline", colour, left, right, middle) note under each stretch of underlined pieces of one colour: a thin line
    (RULE_WIDTH) in that colour from the left to the right edge of their text, its top UNDERLINE_DROP of the font size
    under the baseline (where fpdf2 puts a cell's: y + height / 2 + 0.3 x the font size), inside the line's height.
    finish() starts each text cell (the pieces of one style) where the one before ends as measured, and fpdf2 writes
    the cell's place and its font size with two decimals: in a cell the letters are drawn at that size (9.38 pt for a
    measured 9.375), so a little wider than measured, and a link made of the measured widths would end up to the left
    of its text. Inside a cell each piece takes the room of the letters drawn (drawn_letters): a character the font
    lacks (an emoji, a place in Japanese) is left out of the page, so the text after it is drawn further left than
    measured."""
    drawn_size = float(f"{size:.2f}")
    notes: list[list] = []
    lines: list[list] = []
    middle = y + height / 2 + 0.3 * size + UNDERLINE_DROP * size + RULE_WIDTH / 2  # an underline's
    cell = inside = 0.0  # where the current cell is drawn from, and how far into it the next piece is drawn
    start, style, previous, under = x, None, "", ""  # `under`: the colour of the underline going on, "" for none
    for piece in line:
        if (piece.weight, piece.color, piece.tracking) != style:  # a new cell, where the measured text before ends
            cell, inside, style = float(f"{start:.2f}"), 0.0, (piece.weight, piece.color, piece.tracking)
            previous = under = ""
        letters = drawn_letters(piece.text, piece.weight)  # as drawn: a character the font lacks takes no room
        width = sum(letters) * drawn_size * 0.001 + char_spacing(piece.tracking, size) * len(letters)
        left = cell + inside
        if piece.link and piece.link == previous:
            notes[-1][4] += width
        elif piece.link:
            notes.append(["link", piece.link, left, y, width, height])
        previous = piece.link
        if piece.underline and piece.color == under:
            lines[-1][3] = left + width
        elif piece.underline:
            lines.append(["underline", piece.color, left, left + width, middle])
        under = piece.color if piece.underline else ""
        inside += width
        start += piece.width
    return [tuple(note) for note in notes + lines]


def wrap_runs(runs: list[Run], width: float, size: float) -> list[Line]:
    """`runs` wrapped by words into lines of at most `width` points at `size` (a word wider than a line, a long
    URL, split by characters), as the sheet draws them (Sheet.wrap)."""
    tokens: list[tuple[str, Run, bool]] = []
    for run in runs:  # accents composed first, so a word split by characters never parts a letter from its accent
        for part in SPACES.split(unicodedata.normalize("NFC", run.text)):
            if part:
                tokens.append((" " if part.isspace() else part, run, part.isspace()))
    lines: list[Line] = []
    current: Line = []
    used = 0.0

    def flush() -> None:
        nonlocal current, used
        while current and current[-1].text == " ":
            current.pop()
        if current:
            lines.append(current)
        current, used = [], 0.0

    for text, run, is_space in tokens:
        w = text_width(text, run.weight, size, run.tracking)
        piece = Piece(text, run.weight, w, run.color, run.tracking, run.link, run.underline)
        if is_space:
            if current:  # no leading spaces on a line
                current.append(piece)
                used += w
            continue
        if used + w <= width + 1e-6:
            current.append(piece)
            used += w
            continue
        flush()
        if w <= width:
            current.append(piece)
            used = w
            continue
        # one unbreakable token wider than the line (a long URL): split it by characters
        chunk = ""
        for ch in text:
            if chunk and text_width(chunk + ch, run.weight, size, run.tracking) > width:
                lines.append([Piece(chunk, run.weight, text_width(chunk, run.weight, size, run.tracking),
                                    run.color, run.tracking, run.link, run.underline)])
                chunk = ch
            else:
                chunk += ch
        if chunk:
            used = text_width(chunk, run.weight, size, run.tracking)
            current = [Piece(chunk, run.weight, used, run.color, run.tracking, run.link, run.underline)]
    flush()
    return lines


def _blank_pdf(paper: str, margin: float, top: float) -> FPDF:
    """An fpdf2 document of this paper and these margins, without fonts or pages."""
    pdf = FPDF(orientation="P", unit="pt", format=paper)
    pdf.set_auto_page_break(False)  # pagination is handled here so a line is never split in two
    pdf.set_margins(margin, top, margin)
    pdf.c_margin = 0  # no inner padding: widths measured here are the widths drawn
    return pdf


class Sheet:
    """A PDF being laid out. `y` is the current top of the next line, in points from the page top. `margin` is the left
    and right margin (x = 0 is there), `top` the top and bottom one (the same as `margin` when not given). `spacing`
    scales the gaps between the body's parts (FitStyle.spacing): they are measured in `gap_unit`.

    Laying out loads no fonts and draws nothing: `pdf` only counts the pages (`pdf.page`), and each line, rule and new
    page is noted in order. finish() loads the fonts and draws the notes into the file, with the same fpdf2 calls in
    the same order as drawing at once, so the file is the same; a sheet that is only measured costs no font load.

    `classic` makes a sheet of the owner's own design (FitStyle.layout 4): its body text, labels and bullet markers
    are EB Garamond in black (`body_weight`, `label_weight`, `ink`), a bullet's marker starts at the left margin and
    its text at CLASSIC_INDENT, and finish() loads only the EB Garamond styles it uses. Any other sheet is Inter's, as
    before.

    `own` (FitStyle.layout 5, Item 20) makes a classic sheet in the person's own design instead: its body text, labels,
    colours, bullet symbol and hanging indent come from that design (SourceDesign), in its bundled look-alike fonts,
    and finish() loads only the styles its text uses."""

    def __init__(self, paper: str, margin: float, size: float, line: float, title: str, author: str,
                 lang: str = "en-US", top: float | None = None, spacing: float = 1.0, classic: bool = False,
                 own: SourceDesign | None = None):
        top = margin if top is None else top
        self.pdf = _blank_pdf(paper, margin, top)
        self.pdf.add_page()
        self.paper = paper
        self._file_info = (title, author, lang)  # finish() writes them into the file
        # what finish() draws, in order: ("page",), ("text", ...), ("rule", ...), and ("link", ...) over a text and
        # ("underline", ...) under it
        self._notes: list[tuple] = []
        self.margin = margin
        self.top = top
        self.size = size
        self.gap_unit = size * spacing  # exactly `size` at spacing 1: every gap as the design has it
        self.line = line
        self.width = self.pdf.w - 2 * margin
        self.bottom = self.pdf.h - top
        self.y = top
        self.classic = classic or own is not None
        self.own = own
        # the body text's weight and colour, a label's weight and a bullet marker's colour and symbol
        self.body_weight, self.label_weight = (G_REGULAR, G_BOLD) if classic else (REGULAR, SEMIBOLD)
        self.ink, self.label_ink, self.marker = (BLACK, BLACK, BLACK) if classic else (TEXT, INK, MARKER)
        self.mark = "\u2022"
        if own is not None:  # the person's own design: a bullet's text at its own indent, scaled with the size
            self.body_weight, self.label_weight = own_weight(own.family), own_weight(own.family, bold=True)
            self.ink = self.label_ink = self.marker = own.body_color
            if ord(own.bullet) in design_fonts.characters(own.family):
                self.mark = own.bullet  # else the dot: a look-alike without the symbol would print a gap
            self.text_x, self.bullet_x = own.bullet_indent * size / own.size, 0.0
        elif classic:  # a bullet's marker at the left margin, its text (and its wrapped lines) at the hanging indent
            self.text_x, self.bullet_x = CLASSIC_INDENT * size, 0.0
        else:
            self.text_x = TEXT_INDENT * size  # a bullet's text, in points from the left margin
            # its marker: a bullet and a space end at MARKER_END
            self.bullet_x = MARKER_END * size - text_width("\u2022 ", REGULAR, size)
        self._wraps: dict[tuple, list[Line]] = {}  # the keep rules measure a block before drawing it
        # the page each job of a resume starts on, in order (resume_sheet): the two-page plan and its trimming read
        # where the page break falls without making the file (app/pipeline/page_fit.py)
        self.job_pages: list[int] = []

    # ------------------------------------------------------------------ measuring and wrapping
    def measure(self, text: str, weight: str, size: float, tracking: float = 0.0) -> float:
        return text_width(text, weight, size, tracking)

    def headline_size(self, headline: str, body: float) -> float:
        """The title line's size on this sheet (see headline_size)."""
        return headline_size(headline, body, self.width)

    def wrap(self, runs: list[Run], width: float, size: float) -> list[Line]:
        key = (tuple((run.text, run.weight, run.color, run.tracking, run.link, run.underline) for run in runs),
               round(width, 3), size)
        if key not in self._wraps:
            self._wraps[key] = self._wrap(runs, width, size)
        return self._wraps[key]

    def _wrap(self, runs: list[Run], width: float, size: float) -> list[Line]:
        return wrap_runs(runs, width, size)

    def para_height(self, runs: list[Run], size: float | None = None, x: float = 0.0) -> float:
        size = size or self.size
        return len(self.wrap(runs, self.width - x, size)) * size * self.line

    def text_run(self, text: str) -> Run:
        """Body text on this sheet: Inter's regular body text, or EB Garamond in black on a classic sheet."""
        return Run(text, weight=self.body_weight, color=self.ink)

    def bullet_height(self, text: str, after: float = 0.0) -> float:
        lines = self.wrap([self.text_run(text)], self.width - self.text_x, self.size)
        return len(lines) * self.size * self.line + after

    def _row_lines(self, left: list[Run], right: str, rest: list[Run] | None,
                   size: float) -> tuple[list[Line], list[Line], float]:
        """A row's lines beside the dates, its lines under them (`rest`) and the dates' width."""
        right_w = text_width(right, REGULAR, DATE_SIZE * self.size) if right else 0.0
        beside = self.width - (right_w + DATE_GAP * self.size if right else 0.0)
        first = self.wrap(left, beside, size) or [[]]
        later = self.wrap(rest, self.width, size) if rest else []
        return first, later, right_w

    def row_height(self, left: list[Run], right: str, rest: list[Run] | None = None,
                   size: float | None = None) -> float:
        first, later, _width = self._row_lines(left, right, rest, size or self.size)
        return (len(first) + len(later)) * self.size * self.line

    def certification_line(self, cert: Certification, dates: str) -> tuple[list[Run], list[Run]]:
        """A certification's line on this sheet: what goes beside its dates, and what goes on the line under it (see
        split_certification_line)."""
        dates_w = text_width(dates, REGULAR, DATE_SIZE * self.size) + DATE_GAP * self.size if dates else 0.0
        return split_certification_line(cert, self.size, self.width - dates_w)

    def job_line(self, company: Company, title: str, dates: str) -> tuple[list[Run], list[Run]]:
        """A job line's two parts on this sheet: what goes beside the dates, and what goes on the line under it (see
        split_job_line)."""
        size = JOB_SIZE * self.size
        dates_w = text_width(dates, REGULAR, DATE_SIZE * self.size) + DATE_GAP * self.size if dates else 0.0
        return split_job_line(company, title, size, self.width - dates_w)

    # ------------------------------------------------------------------ drawing
    def _ensure(self, height: float) -> None:
        if self.y + height > self.bottom + 0.01:
            self._new_page()

    def _new_page(self) -> None:
        self.pdf.add_page()
        self._notes.append(("page",))
        self.y = self.top

    def keep(self, height: float) -> None:
        """Start a new page unless the next `height` points fit on this one (never more than a page body, so a
        block taller than a page cannot cause an empty page)."""
        self._ensure(min(height, self.bottom - self.top))

    def page_break(self) -> None:
        """Start a new page now, unless nothing is drawn on this one yet (a planned break: the job that starts page 2
        of a two-page resume, FitStyle.break_before_job)."""
        if self.y > self.top + 0.01:
            self._new_page()

    def _draw(self, line: Line, x: float, y: float, size: float, height: float) -> None:
        """Note a line to draw from (x, y) on the current page (finish() draws it), a link over each stretch of it
        whose pieces carry one and a line under each underlined stretch (_link_notes). The text is noted as it is
        without them: a link changes nothing drawn, and an underline nothing of the text."""
        merged: list[list] = []  # neighbours in the same style become one text string
        for piece in line:
            style = (piece.weight, piece.color, piece.tracking)
            if merged and merged[-1][1] == style:
                merged[-1][0] += piece.text
                merged[-1][2] += piece.width
            else:
                merged.append([piece.text, style, piece.width])
        self._notes.append(("text", merged, x, y, size, height))
        if any(piece.link or piece.underline for piece in line):
            self._notes.extend(_link_notes(line, x, y, size, height))

    def space(self, points: float) -> None:
        self.y += points

    def para(self, runs: list[Run], size: float | None = None, after: float = 0.0, x: float = 0.0, align: str = "L",
             line: float | None = None) -> None:
        """Wrapped text from `x`; `line` is its line height when not the sheet's (as a multiple of the size)."""
        size = size or self.size
        height = size * (line or self.line)
        width = self.width - x
        for wrapped in self.wrap(runs, width, size):
            self._ensure(height)
            total = sum(p.width for p in wrapped)
            left = self.margin + x + ((width - total) / 2 if align == "C" else 0.0)
            self._draw(wrapped, left, self.y, size, height)
            self.y += height
        self.y += after

    def bullet(self, text: str, after: float = 0.0) -> None:
        """A whole bullet on one page, its gray marker hanging left of the text (the gap after it is space, not content,
        so it is not reserved)."""
        height = self.size * self.line
        lines = self.wrap([self.text_run(text)], self.width - self.text_x, self.size)
        self.keep(len(lines) * height)
        for index, line in enumerate(lines):
            self._ensure(height)
            if index == 0:
                mark = self.mark
                marker = Piece(mark, self.body_weight, text_width(mark, self.body_weight, self.size), self.marker)
                self._draw([marker], self.margin + self.bullet_x, self.y, self.size, height)
            self._draw(line, self.margin + self.text_x, self.y, self.size, height)
            self.y += height
        self.y += after

    def row(self, left: list[Run], right: str, rest: list[Run] | None = None, size: float | None = None,
            link: str = "") -> None:
        """Text on the left at `size` (the body size when not given), its dates right-aligned on the first line in
        smaller gray type, on the same baseline; `rest` goes on the lines under it, from the left margin. With a `link`
        (the address it opens), the text on the right is a word for that link, underlined in its gray, as the contact
        line's words are: a certification's 'Credential' (credential_line). The left text wraps by words in the room
        left of it, as beside the dates.

        The gap before the dates is filled with real spaces. They are invisible, but without them PDF readers that
        group text by position (pdfminer, and ATS built like it) see the dates as a separate block and put them
        inside the first bullet."""
        size = size or self.size
        height = self.size * self.line
        first, later, right_w = self._row_lines(left, right, rest, size)
        date_size = DATE_SIZE * self.size
        # fpdf2 puts a cell's baseline at y + h/2 + 0.3 x the font size: a taller cell for the smaller dates puts them
        # on the left text's baseline
        date_height = height + 0.6 * (size - date_size)
        for index, line in enumerate(first + later):
            self._ensure(height)
            self._draw(line, self.margin, self.y, size, height)
            if index == 0 and right:
                used = sum(piece.width for piece in line)
                space_w = text_width(" ", REGULAR, date_size)
                count = int((self.width - right_w - used) // space_w)
                if count > 0:
                    filler = Piece(" " * count, REGULAR, count * space_w, MUTED)
                    self._draw([filler], self.margin + used, self.y, date_size, date_height)
                self._draw([Piece(right, REGULAR, right_w, MUTED, link=link, underline=bool(link))],
                           self.margin + self.width - right_w, self.y, date_size, date_height)
            self.y += height

    def values_lines(self, values: str, values_x: float) -> list[Line]:
        """A skills row's values wrapped in their own column from `values_x` (one empty line for none)."""
        return self.wrap([self.text_run(values)], self.width - values_x, self.size) or [[]]

    def label_row(self, label: str, values: str, values_x: float) -> None:
        """A skills row: the label ('Languages:') from the left margin, the values in their own column from
        `values_x`, wrapping inside it. Real spaces fill the gap on every line of the row: a reader that groups text by
        position (pdfminer, and ATS built like it) then keeps the label and its values on one line, and keeps a wrapped
        line with its row (a line starting at the values' column was read after the next row). The row stays on one
        page."""
        height = self.size * self.line
        lines = self.values_lines(values, values_x)
        self.keep(len(lines) * height)
        label_w = text_width(label, self.label_weight, self.size)
        body = self.body_weight
        space_w = text_width(" ", body, self.size)
        count, indent = int((values_x - label_w) // space_w), int(values_x // space_w)
        for index, line in enumerate(lines):
            self._ensure(height)
            if index == 0:
                pieces = [Piece(label, self.label_weight, label_w, self.label_ink)]
                if count > 0:
                    pieces.append(Piece(" " * count, body, count * space_w, self.ink))
                self._draw(pieces, self.margin, self.y, self.size, height)
            elif indent > 0:
                self._draw([Piece(" " * indent, body, indent * space_w, self.ink)], self.margin, self.y, self.size,
                           height)
            self._draw(line, self.margin + values_x, self.y, self.size, height)
            self.y += height

    def rule(self, before: float = 0.0, after: float = 0.0, width: float = RULE_WIDTH) -> None:
        """A full-width thin gray line, as under the cover letter's header."""
        self.y += before
        self._notes.append(("rule", width, self.margin, self.y + width / 2, self.margin + self.width, self.y + width / 2))
        self.y += width + after

    def heading(self, text: str, keep: float = 0.0) -> None:
        """A section heading: small spaced capitals in the accent colour, then a thin rule from the text to the right
        margin, level with the middle of the capitals. Kept on the page of its first entry (`keep` is that entry's
        height); the gap above it is left out at the top of a page."""
        size = HEADING_SIZE * self.size
        height = HEADING_LINE * size
        if self.y > self.top + 0.01:
            self.y += SECTION_GAP * self.gap_unit
        self.keep(height + HEADING_GAP * self.gap_unit + keep)  # a new page drops the gap added above
        text = text.upper()
        width = text_width(text, BOLD, size, HEADING_TRACKING)
        self._draw([Piece(text, BOLD, width, ACCENT, HEADING_TRACKING)], self.margin, self.y, size, height)
        start, end = self.margin + width + RULE_GAP * self.size, self.margin + self.width
        if start < end:
            middle = self.y + height / 2 + 0.3 * size - CAP_HEIGHT * size / 2  # the baseline, less half the capitals
            self._notes.append(("rule", RULE_WIDTH, start, middle, end, middle))
        self.y += height + HEADING_GAP * self.gap_unit

    def _fonts(self) -> list[tuple[str, str, str]]:
        """The fonts finish() loads: Inter's four weights for an Inter sheet (as before), and for a classic sheet (and
        one in the person's own design) only the styles its text uses, in FONT_FILES' order (fpdf2 parses each file it
        loads)."""
        if not self.classic:
            return list(WEIGHTS.values())
        used = {weight for note in self._notes if note[0] == "text" for _text, (weight, _c, _t), _w in note[1]}
        return [value for weight, value in FONT_FILES.items() if weight in used]

    def last_page_fill(self) -> float:
        """How full the last page is, 0..1: a second page holding a few lines is worth avoiding."""
        return max(0.0, min(1.0, (self.y - self.top) / (self.bottom - self.top)))

    def finish(self) -> tuple[bytes, int]:
        """The PDF file and its page count: the fonts are loaded and the noted lines, rules and pages drawn."""
        forget_glyph_caches()  # the documents drawn before this one are let go
        title, author, lang = self._file_info
        pdf = _blank_pdf(self.paper, self.margin, self.top)
        began = time.perf_counter()  # fpdf2 reads and parses the font files again for every file
        for family, style, file in self._fonts():
            pdf.add_font(family, style, str(FONT_DIR / file))
        FONTS.add(time.perf_counter() - began)  # counted for the job lines (app/timing.py)
        pdf.set_title(title)
        pdf.set_author(author)
        try:
            pdf.set_lang(lang)  # en-GB for an EU style CV and its letter
        except Exception:  # older fpdf2 without set_lang
            pass
        pdf.add_page()
        pdf.set_draw_color(RULE)  # the lines drawn are the thin rules, and the underlines in their text's colour
        pdf.set_line_width(RULE_WIDTH)
        for note in self._notes:
            if note[0] == "page":
                pdf.add_page()
            elif note[0] == "rule":
                _kind, width, x1, y1, x2, y2 = note
                pdf.set_draw_color(RULE)  # back from an underline's colour (written only when it changes)
                pdf.set_line_width(width)
                pdf.line(x1, y1, x2, y2)
            elif note[0] == "link":  # an annotation over text drawn just before (no border): nothing is drawn
                _kind, address, x, y, width, height = note
                pdf.link(x, y, width, height, address)
            elif note[0] == "line":  # a rule in its own colour and width (a classic sheet's heading rules)
                _kind, color, width, x1, y1, x2, y2 = note
                pdf.set_draw_color(color)
                pdf.set_line_width(width)
                pdf.line(x1, y1, x2, y2)
            elif note[0] == "underline":  # a thin line under text drawn just before, in its colour
                _kind, color, left, right, middle = note
                pdf.set_draw_color(color)
                pdf.set_line_width(RULE_WIDTH)
                pdf.line(left, middle, right, middle)
            else:
                _kind, merged, x, y, size, height = note
                for text, (weight, color, tracking), width in merged:
                    family, style, _file = FONT_FILES[weight]
                    pdf.set_font(family, style, size)
                    pdf.set_text_color(color)
                    pdf.set_char_spacing(char_spacing(tracking, size))
                    pdf.set_xy(x, y)
                    pdf.cell(w=width, h=height, text=drawable(text, weight), new_x=XPos.RIGHT, new_y=YPos.TOP)
                    x += width
                pdf.set_char_spacing(0)  # written into the page only when it was set
        return bytes(pdf.output()), pdf.page


# ---------------------------------------------------------------------- the header (resume and cover letter)
def _contact_rows(contact: Contact, size: float, width: float) -> list[list[ContactItem]]:
    """The contact items as printed (contact_items) line by line: a line breaks between two items (never inside an
    email or link) when the next one does not fit on it."""
    rows: list[list[ContactItem]] = []
    line = ""
    for item in contact_items(contact):
        joined = f"{line} · {item.text}"
        if rows and text_width(joined, REGULAR, size) <= width:
            rows[-1].append(item)
            line = joined
        else:
            rows.append([item])
            line = item.text
    return rows


def contact_lines(contact: Contact, size: float, width: float) -> list[str]:
    """The contact line as printed, split between items (never inside an email or link) when it is too wide for one
    line."""
    return [" · ".join(item.text for item in row) for row in _contact_rows(contact, size, width)]


def contact_runs(contact: Contact, size: float, width: float) -> list[list[Run]]:
    """The contact lines (contact_lines) as runs in the muted colour, as the PDF and the Word file draw them: an item
    with a link (the email, and LinkedIn, GitHub and the website: contact_items) is a run of its own that carries its
    address, underlined when it is a word ('LinkedIn'), and the text between two such items one run."""
    lines: list[list[Run]] = []
    for row in _contact_rows(contact, size, width):
        runs: list[Run] = []
        plain = ""
        for index, item in enumerate(row):
            plain += " · " if index else ""
            if not item.link:
                plain += item.text
                continue
            if plain:
                runs.append(Run(plain, color=MUTED))
            runs.append(Run(item.text, color=MUTED, link=item.link, underline=item.word))
            plain = ""
        if plain:
            runs.append(Run(plain, color=MUTED))
        lines.append(runs)
    return lines


def draw_header(sheet: Sheet, name: str, headline: str, contact: Contact, body: float,
                specialties: Sequence[str] = ()) -> None:
    """The name, the title line (title_line: the title and the `specialties` that fit on its one line) and the contact
    line, centred, in sizes taken from `body`. The resume draws it at its own size step; the cover letter at the
    resume's first step, so the two look like one set. The contact line's email is clickable, a link over its text that
    looks as it did, and so are LinkedIn, GitHub and the website, printed as underlined words (contact_runs)."""
    name_size = fit_size(name, BOLD, NAME_SIZE * body, sheet.width, tracking=NAME_TRACKING)
    sheet.para([Run(name, weight=BOLD, color=INK, tracking=NAME_TRACKING)], size=name_size, align="C",
               line=NAME_LINE)
    if headline:
        sheet.space(HEADER_GAP * body)
        runs, size = title_line(headline, specialties, body, sheet.width)
        sheet.para(runs, size=size, align="C", line=TITLE_LINE)
    lines = contact_runs(contact, CONTACT_SIZE * body, sheet.width)
    if lines:
        sheet.space(HEADER_GAP * body)
    for runs in lines:
        sheet.para(runs, size=CONTACT_SIZE * body, align="C", line=LINE)


# ---------------------------------------------------------------------- resume
def document_name(spelling: str | None) -> str:
    """What a run calls its resume, in the PDF's title and the file names: a CV in EU style (British usage), a
    resume otherwise (US style, and runs made before the style buttons)."""
    return "CV" if spelling == "eu" else "Resume"


def document_language(spelling: str | None) -> str:
    """The language a run's PDF and Word files declare: British English in EU style, American English otherwise."""
    return "en-GB" if spelling == "eu" else "en-US"


def render_resume_pdf(resume: Resume, style: FitStyle, document: str = "Resume") -> tuple[bytes, int]:
    """Return (pdf bytes, page count). `document` names it in the file's title: "Resume", or "CV" in EU style.
    Always lays the resume out (the server's warm-up relies on it): recent_resume_pdf serves a kept file."""
    return resume_sheet(resume, style, document).finish()


def resume_layout(resume: Resume, style: FitStyle) -> tuple[int, float]:
    """(page count, how full the last page is), without making the PDF file (no fonts are loaded)."""
    sheet = resume_sheet(resume, style)
    return sheet.pdf.page, sheet.last_page_fill()


def job_parts(company: Company) -> list[str]:
    """What follows a job title on its line, in order: the company, its place (when known), the work mode (when
    known)."""
    return [part for part in (company.name, company.location, company.mode) if part]


def job_runs(company: Company, title: str) -> list[Run]:
    """A job line as one line: the title first (SemiBold, dark), then ' · Company · Place · Mode' in gray."""
    return [Run(title, weight=SEMIBOLD, color=INK)] + _after_title(job_parts(company))


def _after_title(parts: list[str]) -> list[Run]:
    """The parts that follow a job title on its line, each after ' · ', in gray ([] for none)."""
    return [Run("".join(f" · {part}" for part in parts), color=SOFT)] if parts else []


def split_job_line(company: Company, title: str, size: float, width: float) -> tuple[list[Run], list[Run]]:
    """A job line in two when it is too wide: (what goes beside the dates, what goes on the line under it).

    The first part is the title and as many whole ' · ' parts after it as fit in `width` (the room left of the dates,
    at font size `size`); the rest goes under it, from the left margin and without its leading '· ', so a long line
    breaks between two parts (before the company, the place or the work mode), never inside one. A title too long on
    its own wraps by words where it is drawn. The second part is [] when one line holds everything. The PDF and the
    Word file both use it."""
    parts = job_parts(company)
    used, kept = text_width(title, SEMIBOLD, size), 0
    for part in parts:
        extra = text_width(f" · {part}", REGULAR, size)
        if used + extra > width + 1e-6:
            break
        used, kept = used + extra, kept + 1
    first = [Run(title, weight=SEMIBOLD, color=INK)] + _after_title(parts[:kept])
    rest = [Run(" · ".join(parts[kept:]), color=SOFT)] if kept < len(parts) else []
    return first, rest


# A field that is no subject, so 'in' would misread it: a school or a faculty anywhere in it ('School of Engineering',
# 'Graduate School of Business', 'The Wharton School'), or a field that starts with honors, a grade, a minor, a major
# or a concentration ('Magna Cum Laude', 'With High Honors', 'GPA: 3.8/4.0', 'Minor in Mathematics'). A subject that
# comes first stays one: 'Economics, Minor in Mathematics', 'Biology with Honors', 'History (Honors)'.
# The Profile page's degreeText has the same rules.
_NOT_SUBJECT = re.compile(r"\b(?:school|college|faculty|department|institute|division|academy)\b|"
                          r"^\s*\(?\s*(?:with\s+(?:an?\s+)?)?(?:(?:summa|magna)\s+)?(?:high(?:est)?\s+)?"
                          r"(?:honou?rs?|hons|c?gpa|minor|major|concentration|cum\s+laude|distinction|"
                          r"dean['’]?s\s+list|first[\s-]+class)\b", re.IGNORECASE)


def _words(text: str) -> str:
    """The text's words in small letters, one space apart and around: ' b s computer science '."""
    return f" {' '.join(re.sub(r'[^a-z0-9]+', ' ', text.lower()).split())} "


def degree_holds(degree: str, field: str) -> bool:
    """Whether the degree already names the field: 'B.S. Computer Science' holds 'Computer Science'."""
    return _words(field) in _words(degree)


def degree_text(edu: Education, layout: int = 0) -> str:
    """The degree as printed: in layout 1 'B.S. in Computer Science' (the degree as on the diploma, then its subject),
    'B.S., School of Engineering' when the field is not a subject, the degree alone when it already names the field,
    and 'Degree, Field' in layout 0 (runs saved before); the degree or the field alone when only one is known."""
    if not (edu.degree and edu.field):
        return edu.degree or edu.field
    if layout and re.search(r"\s(?:in|of)$", edu.degree, re.IGNORECASE):  # 'Bachelor of Science in' + 'Biology'
        return f"{edu.degree} {edu.field}"
    if layout and degree_holds(edu.degree, edu.field):  # 'B.S. Computer Science' + 'Computer Science'
        return edu.degree
    if layout and not _NOT_SUBJECT.search(edu.field):
        return f"{edu.degree} in {edu.field}"
    return f"{edu.degree}, {edu.field}"


def education_runs(edu: Education, layout: int = 0) -> list[Run]:
    """An education line: the degree (degree_text, SemiBold, dark) then ' · School' in gray (and ' · Town' in layout
    1), or the school alone. Layout 1 prints only the parts that are there, the first one SemiBold and dark: a row read
    without its school is 'B.S. in Computer Science · Austin, TX', as the Profile page's educationRow says."""
    main = degree_text(edu, layout)
    if layout:
        parts = [part for part in (main, edu.school, edu.location) if part] or [""]
        rest = "".join(f" · {part}" for part in parts[1:])
        return [Run(parts[0], weight=SEMIBOLD, color=INK)] + ([Run(rest, color=SOFT)] if rest else [])
    if main:
        return [Run(main, weight=SEMIBOLD, color=INK), Run(f" · {edu.school}", color=SOFT)]
    return [Run(edu.school, weight=SEMIBOLD, color=INK)]


# An issuer that joins LinkedIn (or LinkedIn Learning) and one other company with 'and' or '&', in either order: 'and'
# only as a word of its own (the letters inside a name, as in 'Highland', never split it), '&' with or without spaces
_WITH_LINKEDIN = re.compile(r"(?P<before>.+?)(?:\s+and\s+|\s*&\s*)linkedin(?:\s+learning)?|linkedin(?:\s+learning)?"
                            r"(?:\s+and\s+|\s*&\s*)(?P<after>.+)", re.IGNORECASE)
_LINKEDIN_LEARNING = re.compile(r"linkedin\s+learning", re.IGNORECASE)


def printed_issuer(issuer: str) -> str:
    """The issuer as a certification's line prints it since layout 3: only the company that issues it, as the owner's
    own resume shows it. 'LinkedIn Learning' prints as 'LinkedIn'; an issuer that joins LinkedIn and one other company
    ('Microsoft and LinkedIn', 'Microsoft & LinkedIn', 'Microsoft&LinkedIn', 'LinkedIn and Microsoft') prints as that
    other company ('Microsoft', the owner's choice), as written; every other issuer prints as written. Any letter case
    and extra spaces. Only what is printed changes: the text saved on the Profile page, and in the run, stays as it
    is."""
    plain = " ".join(issuer.split())
    if _LINKEDIN_LEARNING.fullmatch(plain):
        return LINKEDIN_WORD
    joined = _WITH_LINKEDIN.fullmatch(plain)
    if joined:
        return printed_issuer(joined.group("before") or joined.group("after"))
    return issuer.strip()


def credential_line(cert: Certification) -> tuple[list[Run], str, str]:
    """A certification's line since layout 3: (what goes on the left, the word on the right, the address it opens).
    The left is the name (SemiBold, dark), then a middle dot and the issuer as printed (printed_issuer) in gray, or the
    name alone without an issuer; it wraps by words in the room left of the word, as a job line wraps beside its
    dates. The right, where the dates were, is 'Credential' in the dates' size and gray, underlined, opening the
    certification's own link when it is a safe web address (web_link), else nothing ("", ""). No dates and no
    'Verify'. The PDF (Sheet.row), the Word file and the page fit (fit.py, page_fit.py, through Sheet.row_height) all
    use it."""
    issuer = printed_issuer(cert.issuer)
    left = [Run(cert.name, weight=SEMIBOLD, color=INK)] + ([Run(f" \u00b7 {issuer}", color=SOFT)] if issuer else [])
    link = web_link(cert.url)
    return left, CREDENTIAL if link else "", link


def certification_runs(cert: Certification) -> list[Run]:
    """A certification's line, like an education line: the name (SemiBold, dark), then ' · Issuer' in gray; and when
    it has a link that is a safe web address (web_link), ' · Verify', the word underlined in the dates' gray as the
    contact line's words are, opening the link: 'Name · Issuer · Verify'. Without one (every run saved before) the line
    is as it was. The PDF, the Word copy and the page fit (fit.py, page_fit.py) all measure these runs.
    This is the line of a run made before layout 3, its issuer as written: a new resume prints credential_line."""
    link = web_link(cert.url)
    after = (f" · {cert.issuer}" if cert.issuer else "") + (" · " if link else "")
    runs = [Run(cert.name, weight=SEMIBOLD, color=INK)] + ([Run(after, color=SOFT)] if after else [])
    return runs + ([Run(VERIFY, color=MUTED, link=link, underline=True)] if link else [])


def split_certification_line(cert: Certification, size: float, width: float) -> tuple[list[Run], list[Run]]:
    """A certification's line in two when its ' · Verify' does not fit on its last line: (what goes beside the dates,
    what goes on the line under it). The first part is certification_runs when ' · Verify' fits on the last line the
    name and the issuer take in `width` (the room left of the dates, at font size `size`; wrap_runs); else the name
    and the issuer as a line without a link has them (they wrap there as they always did), and the second part is
    'Verify' alone, without its ' · ', from the left margin, so 'Verify' never leaves a ' · ' at a line's end. The
    second part is [] for a line without a link (every run saved before), whose runs are as they were. The PDF, the
    Word file and the page fit all use it."""
    runs = certification_runs(cert)
    if not runs[-1].link:
        return runs, []
    head = certification_runs(cert.model_copy(update={"url": ""}))  # 'Name · Issuer', as without a link
    last = (wrap_runs(head, width, size) or [[]])[-1]
    if sum(piece.width for piece in last) + text_width(" · ", REGULAR, size) + text_width(VERIFY, REGULAR, size) \
            <= width + 1e-6:  # ' · Verify' fits on the last line: the line as it is
        return runs, []
    return head, runs[-1:]


def certification_dates(cert: Certification) -> str:
    """Its dates on the right, like a job's: 'Mar 2023 – Mar 2026' (earned – expires), 'Feb 2020' when it does not
    expire, 'Expires Mar 2026' when the date it was earned is not known. Only in a run made before layout 3: a new
    resume prints no dates, 'Credential' takes their place (credential_line)."""
    if cert.year and cert.expires:
        return fmt_dates(cert.year, cert.expires)
    return cert.year or (f"Expires {cert.expires}" if cert.expires else "")


def skills_column(groups: list[SkillGroup], size: float, width: float) -> float | None:
    """Where the skills values start, in points from the left margin: after the labels' column (the design's 112 px,
    or the widest label) and its gap. None when that column would take more than LABEL_COLUMN_LIMIT of the text width
    (`width`): the labels then go in line with their values, so a label never wraps. The Word file uses it too."""
    widest = max((text_width(f"{group.category}:", SEMIBOLD, size) for group in groups), default=0.0)
    column = max(LABEL_COLUMN * size, widest)
    if column > LABEL_COLUMN_LIMIT * width:
        return None
    return column + LABEL_GAP * size


def skills_label(group: SkillGroup) -> str:
    """A skills row's label as printed: the group's name and a colon ('Languages:')."""
    return f"{group.category}:"


def classic_skills_column(groups: list[SkillGroup], size: float, width: float, weight: str = G_BOLD) -> float | None:
    """Where the skills values start on a classic sheet (FitStyle.layout 4, and 5 with its own bold `weight`), in
    points from the left margin: after the labels' column (C_LABEL_COLUMN, 1.5 in at the first step) or the widest
    bold label and a gap, whichever is wider. None when that would take more than LABEL_COLUMN_LIMIT of the text width:
    the labels then go in line with their values. The Word file uses it too."""
    widest = max((text_width(skills_label(group), weight, size) for group in groups), default=0.0)
    column = max(C_LABEL_COLUMN * size, widest + C_LABEL_GAP * size)
    return None if column > LABEL_COLUMN_LIMIT * width else column


def values_column(sheet: Sheet, groups: list[SkillGroup]) -> float | None:
    """Where the skills values start on `sheet`: skills_column on an Inter sheet, classic_skills_column on a classic
    one."""
    if sheet.classic:
        return classic_skills_column(groups, sheet.size, sheet.width, sheet.label_weight)
    return skills_column(groups, sheet.size, sheet.width)


def _in_line_runs(sheet: Sheet, label: str, values: str) -> list[Run]:
    """A skills row in line: its label (the sheet's label weight: SemiBold and dark, or EB Garamond Bold), then a space
    and its values."""
    return [Run(label, weight=sheet.label_weight, color=sheet.label_ink), sheet.text_run(" " + values)]


def _row_lines(sheet: Sheet, label: str, values: str, values_x: float | None) -> int:
    """How many lines a skills row takes on `sheet`, as draw_skills draws it: its values in their column from
    `values_x` (Sheet.label_row), or, when `values_x` is None, the label and its values in line across the full width
    (Sheet.para, from the left margin)."""
    if values_x is None:
        return len(sheet.wrap(_in_line_runs(sheet, label, values), sheet.width, sheet.size))
    return len(sheet.values_lines(values, values_x))


def draw_skills(sheet: Sheet, groups: list[SkillGroup], in_line: bool = False) -> None:
    """Each skills group on its own row: its label in a column, the values beside it; in line, the label and then the
    values across the full width, when `in_line` (FitStyle.inline_skills) or when the labels are too wide for a column
    (values_column). skills_row_lines measures the rows the same way."""
    values_x = None if in_line else values_column(sheet, groups)
    row_gap = C_ENTRY_GAP if sheet.classic else SKILLS_ROW_GAP
    for index, group in enumerate(groups):
        if index:
            sheet.space(row_gap * sheet.gap_unit)
        label, values = skills_label(group), ", ".join(group.skills)
        if values_x is not None:
            sheet.label_row(label, values, values_x)
            continue
        runs = _in_line_runs(sheet, label, values)
        sheet.keep(sheet.para_height(runs))
        sheet.para(runs)


def _resume_page(style: FitStyle, title: str = "", author: str = "", lang: str = "en-US") -> Sheet:
    """An empty resume sheet at `style`: its paper, side margins (the top and bottom ones TOP_MARGIN of them), body
    size and gaps. Since layout 4 a classic sheet (the owner's own design): EB Garamond, its tighter lines and its own
    top and bottom margins (CLASSIC_TOP of the side ones). Layout 5: a sheet in the person's own design
    (FitStyle.design), with its line spacing and its top and bottom margins, less as much as the side ones are."""
    side = style.margin_in * 72
    if style.layout >= 5 and style.design is not None:  # the person's own design: its own line spacing and margins
        own = style.design
        top = max(0.4, own.top_in - (own.margin_in - style.margin_in)) * 72  # as much smaller as the sides
        return Sheet(style.paper, side, style.font_pt, own.line_spacing, title, author, lang, top=top,
                     spacing=style.spacing, own=own)
    if style.layout >= 4:
        return Sheet(style.paper, side, style.font_pt, CLASSIC_LINE, title, author, lang, top=CLASSIC_TOP * side,
                     spacing=style.spacing, classic=True)
    return Sheet(style.paper, side, style.font_pt, LINE, title, author, lang, top=TOP_MARGIN * side,
                 spacing=style.spacing)


def skills_row_lines(groups: list[SkillGroup], style: FitStyle) -> list[int]:
    """How many lines each skills row takes on a resume laid out at `style`, measured as draw_skills draws it: the label
    with its colon, the values in the labels' column (skills_column, from every row's label) or in line with the label
    (at the ladder's very last step, FitStyle.inline_skills, or when the labels are too wide for a column), at the
    style's size, margins and paper. No file is made."""
    sheet = _resume_page(style)
    values_x = None if style.inline_skills else values_column(sheet, groups)
    return [_row_lines(sheet, skills_label(group), ", ".join(group.skills), values_x) for group in groups]


def _most_on_one_line(sheet: Sheet, label: str, items: list[str], values_x: float | None) -> int:
    """How many of the row's first items fit on one line (see items_on_one_line)."""
    def fits(count: int) -> bool:
        return _row_lines(sheet, label, ", ".join(items[:count]), values_x) <= 1

    if len(items) <= 1 or fits(len(items)):
        return len(items)
    if not fits(1):
        return 1
    low, high = 1, 2  # fits(low); high is the next count to try
    while high < len(items) and fits(high):
        low, high = high, min(2 * high, len(items))
    while high - low > 1:  # fits(low) and not fits(high)
        middle = (low + high) // 2
        low, high = (middle, high) if fits(middle) else (low, middle)
    return low


def items_on_one_line(groups: list[SkillGroup], style: FitStyle) -> list[int]:
    """For each skills row, how many of its first items fit on one line at `style`, measured as skills_row_lines
    measures the rows (the column comes from every row's label): all of them when the row fits, else the most that
    do, and at least 1 for a row that has any: a row whose first item alone does not fit (a label or an item too long
    for one line) keeps it. More items never take fewer lines, so the most that fit is found by doubling and then
    halving: a row is wrapped whole once, then at most about two lines' worth of its items a few times, however long
    it is ('Python, Go, ...' x 500)."""
    sheet = _resume_page(style)
    values_x = None if style.inline_skills else values_column(sheet, groups)
    return [_most_on_one_line(sheet, skills_label(group), group.skills, values_x) for group in groups]


def resume_sheet(resume: Resume, style: FitStyle, document: str = "Resume") -> Sheet:
    """The resume laid out on pages: `pdf.page` pages, `last_page_fill()`, and the file from `finish()`. Since layout 4
    (every new resume) in the owner's own design (classic_sheet); layout 5 (Plan B with a design read from the upload)
    in the person's own design (own_sheet)."""
    p = resume.profile
    sheet = _resume_page(style, f"{p.name} - {document}", p.name, "en-GB" if document == "CV" else "en-US")
    if sheet.own is not None:
        return own_sheet(resume, style, sheet)
    if sheet.classic:
        return classic_sheet(resume, style, sheet)
    size, unit = sheet.size, sheet.gap_unit  # unit: the gaps between the body's parts

    draw_header(sheet, p.name, resume.headline, p.contact, size, resume.specialties)

    sheet.heading("SUMMARY")
    sheet.para([Run(resume.summary)])

    sheet.heading("SKILLS")
    draw_skills(sheet, resume.skills, style.inline_skills)

    # (line beside the dates, line under it, dates, bullets, height kept together): in layout 1 the whole job (its line
    # and every bullet: two pages never split a job), else its line and first bullet
    jobs = []
    for exp in resume.experience:
        company = p.companies[exp.company_index]
        dates = fmt_dates(company.start, company.end)
        left, rest = sheet.job_line(company, exp.job_title, dates)
        start = sheet.row_height(left, dates, rest, JOB_SIZE * size)
        kept = exp.bullets if style.layout else exp.bullets[:1]
        if kept:
            start += BULLETS_GAP * unit + sum(sheet.bullet_height(bullet) for bullet in kept)
            start += BULLET_GAP * unit * (len(kept) - 1)
        jobs.append((left, rest, dates, exp.bullets, start))
    sheet.heading("EXPERIENCE", keep=jobs[0][4] if jobs else 0.0)
    page_two = page_break_job(style, len(jobs))
    for index, (left, rest, dates, bullets, start) in enumerate(jobs):
        sheet.space(JOB_GAP * unit if index else 0.0)
        if index == page_two:
            sheet.page_break()  # the planned break: page 1 holds only the jobs before it
        sheet.keep(start)  # a job line never sits alone at the bottom of a page (layout 1: a job is never split)
        sheet.job_pages.append(sheet.pdf.page)
        sheet.row(left, dates, rest, JOB_SIZE * size)
        if bullets:
            sheet.space(BULLETS_GAP * unit)
        for number, bullet in enumerate(bullets):
            sheet.bullet(bullet, after=BULLET_GAP * unit if number < len(bullets) - 1 else 0.0)

    def education() -> None:
        entries = []
        for edu in p.education:
            left, dates = education_runs(edu, style.layout), education_dates(edu, style.layout)
            extra = [Run(edu.details)] if edu.details else []
            height = sheet.row_height(left, dates) + (sheet.para_height(extra) if extra else 0.0)
            entries.append((left, dates, extra, height))
        sheet.heading("EDUCATION", keep=entries[0][3])
        for index, (left, dates, extra, height) in enumerate(entries):
            sheet.space(ENTRY_GAP * unit if index else 0.0)
            sheet.keep(height)
            sheet.row(left, dates)
            if extra:
                sheet.para(extra)

    def certifications() -> None:  # only ones the person has
        # (left, right, line under it, the right's link): since layout 3 every one they saved and has not expired, in
        # the Profile page's order, the name and the issuer with an underlined 'Credential' on the right
        # (credential_line); before it the picks they have, best for the job first, with their dates ('Verify' may go
        # under)
        rows: list[tuple[list[Run], str, list[Run], str]] = []
        for cert in resume.certifications:
            if style.layout >= 3:
                left, word, link = credential_line(cert)
                rows.append((left, word, [], link))
            else:
                dates = certification_dates(cert)
                left, rest = sheet.certification_line(cert, dates)
                rows.append((left, dates, rest, ""))
        heights = [sheet.row_height(left, right, rest) for left, right, rest, _link in rows]
        sheet.heading("CERTIFICATIONS", keep=heights[0])
        for index, ((left, right, rest, link), height) in enumerate(zip(rows, heights)):
            sheet.space(ENTRY_GAP * unit if index else 0.0)
            sheet.keep(height)
            sheet.row(left, right, rest, link=link)

    # since the two-page layout Certifications come before Education; before it, after
    sections = [(resume.certifications, certifications), (p.education, education)]
    for entries, draw in sections if style.layout >= 2 else sections[::-1]:
        if entries:
            draw()
    return sheet


def page_break_job(style: FitStyle, jobs: int) -> int:
    """The place in the experience of the job that starts a new page (FitStyle.break_before_job: 2, the third job, for
    a two-page resume of 5 or more jobs since the two-page layout), or -1 for none (an older layout, a one-page
    resume, or a break past the last of the `jobs`). The PDF and the Word copy break there."""
    place = style.break_before_job if style.layout >= 2 else 0
    return place if 0 < place < jobs else -1


# ---------------------------------------------------------------------- the owner's own design (layout 4)
@dataclass(frozen=True)
class Look:
    """The weights and colours of a classic sheet's rows: the owner's design (CLASSIC_LOOK, black EB Garamond), or the
    person's own (own_look, layout 5)."""
    regular: str = G_REGULAR
    bold: str = G_BOLD
    italic: str = G_ITALIC
    ink: str = BLACK
    date_ink: str = BLACK


CLASSIC_LOOK = Look()


def own_look(design: SourceDesign) -> Look:
    """The rows' weights and colours in the person's own design: its body family's styles and its colours."""
    family = design.family
    return Look(own_weight(family), own_weight(family, bold=True), own_weight(family, italic=True), design.body_color,
                design.date_color)


def draw_name(sheet: Sheet, name: str, body: float) -> None:
    """The name, centred, in EB Garamond Bold small capitals (G_SMALL_CAPS: its small letters drawn as the font's own
    small capitals, so a reader of the PDF's text still sees 'Taylor Quinn'), C_NAME_SIZE of the body (22 pt at the
    first step), less half a point at a time while it does not fit on one line, never below 11 pt."""
    size = fit_size(name, G_SMALL_CAPS, C_NAME_SIZE * body, sheet.width)
    sheet.para([Run(name, weight=G_SMALL_CAPS, color=BLACK)], size=size, align="C", line=C_NAME_LINE)


def classic_title_line(headline: str, specialties: Sequence[str], body: float, width: float,
                       weight: str = G_REGULAR) -> tuple[str, float]:
    """The line under the name and its size: the title, then ' | ' and each specialty ('Senior Data Engineer | Data
    Platforms | Spark | AWS'), at most MAX_SPECIALTIES of them, in the body size. The last specialty goes while the
    line would not fit on one line (the one-line rule of title_line); a title too long on its own is made smaller, to
    no less than 80% of the body size, then wraps. Measured in `weight` (the person's own body font in layout 5)."""
    kept = [item.strip() for item in specialties if item.strip()][:MAX_SPECIALTIES]
    while kept and text_width(CLASSIC_BAR.join([headline, *kept]), weight, body) > width:
        kept.pop()
    line = CLASSIC_BAR.join([headline, *kept])
    return line, fit_size(line, weight, body, width, floor=0.8 * body)


def classic_contact_runs(contact: Contact, size: float, width: float, look: Look = CLASSIC_LOOK,
                         dot: str = CLASSIC_DOT) -> list[list[Run]]:
    """The contact line of the owner's design: the town, the phone and the email, then each link left on the profile
    (the Tailor page's ticks: main.chosen_links) as its word ('LinkedIn', underlined), joined by ' \\u2022 ', in black
    EB Garamond, each item with a link a run of its own (contact_items); a line breaks between two items when the next
    does not fit. In the person's own design (layout 5) in its `look`, the items joined by `dot` (' | ')."""
    lines: list[list[Run]] = []
    used = 0.0
    for item in contact_items(contact):
        run = Run(item.text, weight=look.regular, color=look.ink, link=item.link, underline=item.word)
        between = Run(dot, weight=look.regular, color=look.ink)
        item_w = text_width(item.text, look.regular, size)
        if lines and used + text_width(dot, look.regular, size) + item_w <= width:
            lines[-1] += [between, run]
            used += text_width(dot, look.regular, size) + item_w
        else:
            lines.append([run])
            used = item_w
    return lines


def classic_heading(sheet: Sheet, text: str, keep: float = 0.0) -> None:
    """A section heading of the owner's design: bold capitals, then a black rule (C_RULE_WIDTH) under it across the
    full text width, and a small gap. Kept on the page of its first entry (`keep` is that entry's height); the gap
    above it is left out at the top of a page."""
    size = C_HEADING_SIZE * sheet.size
    height = C_HEADING_LINE * size
    unit = sheet.gap_unit
    if sheet.y > sheet.top + 0.01:
        sheet.y += C_SECTION_GAP * unit
    below = C_RULE_DROP * sheet.size + C_RULE_WIDTH + C_HEADING_AFTER * unit
    sheet.keep(height + below + keep)  # a new page drops the gap added above
    text = text.upper()
    sheet._draw([Piece(text, G_BOLD, text_width(text, G_BOLD, size), BLACK)], sheet.margin, sheet.y, size, height)
    middle = sheet.y + height + C_RULE_DROP * sheet.size + C_RULE_WIDTH / 2
    sheet._notes.append(("line", BLACK, C_RULE_WIDTH, sheet.margin, middle, sheet.margin + sheet.width, middle))
    sheet.y += height + below


def _classic_row_lines(sheet: Sheet, left: list[Run], right: str, look: Look = CLASSIC_LOOK) -> tuple[list[Line],
                                                                                                    float]:
    """A row's lines beside its dates, and the dates' width (body size, regular)."""
    right_w = text_width(right, look.regular, sheet.size) if right else 0.0
    beside = sheet.width - (right_w + DATE_GAP * sheet.size if right else 0.0)
    return sheet.wrap(left, beside, sheet.size) or [[]], right_w


def classic_row_height(sheet: Sheet, left: list[Run], right: str, look: Look = CLASSIC_LOOK) -> float:
    return len(_classic_row_lines(sheet, left, right, look)[0]) * sheet.size * sheet.line


def classic_row(sheet: Sheet, left: list[Run], right: str, look: Look = CLASSIC_LOOK) -> None:
    """Text on the left, its dates right-aligned on the first line in the same size and black (in the person's own
    design, its `look`: its date colour), real spaces between them (as Sheet.row: a reader that groups text by position
    keeps the dates on their line)."""
    height = sheet.size * sheet.line
    lines, right_w = _classic_row_lines(sheet, left, right, look)
    for index, line in enumerate(lines):
        sheet._ensure(height)
        sheet._draw(line, sheet.margin, sheet.y, sheet.size, height)
        if index == 0 and right:
            used = sum(piece.width for piece in line)
            space_w = text_width(" ", look.regular, sheet.size)
            count = int((sheet.width - right_w - used) // space_w)
            if count > 0:
                sheet._draw([Piece(" " * count, look.regular, count * space_w, look.ink)], sheet.margin + used,
                            sheet.y, sheet.size, height)
            sheet._draw([Piece(right, look.regular, right_w, look.date_ink)], sheet.margin + sheet.width - right_w,
                        sheet.y, sheet.size, height)
        sheet.y += height


def company_runs(company: Company, look: Look = CLASSIC_LOOK) -> list[Run]:
    """A job's first line in the owner's design: the company's name in bold, then ' | ' and its company line
    (Company.about, exactly as written) in italic; the name alone when it has none. In the person's own design, in its
    `look`."""
    runs = [Run(company.name, weight=look.bold, color=look.ink)]
    if company.about.strip():
        runs += [Run(CLASSIC_BAR, weight=look.regular, color=look.ink), Run(company.about.strip(), weight=look.italic,
                                                                            color=look.ink)]
    return runs


def title_place_runs(company: Company, title: str, look: Look = CLASSIC_LOOK) -> list[Run]:
    """A job's second line in the owner's design: the title in bold, then ', ' and the town, then ' (' work mode ')'
    when known: 'Senior Data Engineer, Austin, Texas (Remote)', 'Senior Data Engineer (Remote)', or the title alone."""
    after = (f", {company.location.strip()}" if company.location.strip() else "") + (
        f" ({company.mode.strip()})" if company.mode.strip() else "")
    if not title.strip():
        after = after.removeprefix(", ").strip()
    runs = [Run(title.strip(), weight=look.bold, color=look.ink)] if title.strip() else []
    return runs + ([Run(after, weight=look.regular, color=look.ink)] if after else [])


def school_runs(edu: Education, layout: int, look: Look = CLASSIC_LOOK) -> list[Run]:
    """An education row in the owner's design: the school in bold, then ', ' and the degree (degree_text: 'B.S. in
    Computer Science'); the degree alone in bold without a school."""
    degree = degree_text(edu, layout)
    if not edu.school.strip():
        return [Run(degree, weight=look.bold, color=look.ink)]
    return [Run(edu.school.strip(), weight=look.bold, color=look.ink)] + (
        [Run(f", {degree}", weight=look.regular, color=look.ink)] if degree else [])


def certification_names(certifications: Sequence[Certification], label: bool = True,
                        look: Look = CLASSIC_LOOK) -> list[Run]:
    """The Certifications line of the owner's design: 'Certifications:' in bold (when `label`), then every printed
    certification's name joined by ', '. A name with a safe link (web_link) carries it: a link over the name, in black
    and not underlined, so it reads as plain text; a name without one is plain text. No issuers, dates or words for
    the links."""
    runs = [Run(CERTIFICATIONS_LABEL + " ", weight=look.bold, color=look.ink)] if label else []
    for index, cert in enumerate(certifications):
        if index:
            runs.append(Run(", ", weight=look.regular, color=look.ink))
        runs.append(Run(cert.name.strip(), weight=look.regular, color=look.ink, link=web_link(cert.url)))
    return runs


def education_heading(has_schools: bool, has_certifications: bool) -> str:
    """The heading over the schools and the certifications: both, or the one there is."""
    if has_schools and has_certifications:
        return "EDUCATION AND CERTIFICATIONS"
    return "EDUCATION" if has_schools else "CERTIFICATIONS"


def classic_sheet(resume: Resume, style: FitStyle, sheet: Sheet) -> Sheet:
    """The resume in the owner's own design (FitStyle.layout 4) on a classic sheet: the centred header (the name in
    small capitals, the title line, the contact line), then SUMMARY, PROFESSIONAL EXPERIENCE, EDUCATION AND
    CERTIFICATIONS and SKILLS. A whole job stays on one page, and a two-page run of 5 or more jobs starts page 2 at its
    third job (page_break_job), as in layout 3."""
    p, size, unit = resume.profile, sheet.size, sheet.gap_unit
    draw_name(sheet, person_name(p.name), size)
    if resume.headline:
        line, title_size = classic_title_line(resume.headline, resume.specialties, size, sheet.width)
        sheet.space(C_HEADER_GAP * size)
        sheet.para([Run(line, weight=G_REGULAR, color=BLACK)], size=title_size, align="C")
    contact = classic_contact_runs(p.contact, size, sheet.width)
    if contact:
        sheet.space(C_HEADER_GAP * size)
    for runs in contact:
        sheet.para(runs, align="C")

    if resume.summary.strip():
        classic_heading(sheet, "SUMMARY")
        sheet.para([sheet.text_run(resume.summary)])

    # (first line, second line, dates, bullets, the height of the whole job)
    jobs = []
    for exp in resume.experience:
        company = p.companies[exp.company_index]
        dates = fmt_dates(company.start, company.end)
        first, second = company_runs(company), title_place_runs(company, exp.job_title)
        height = classic_row_height(sheet, first, dates) + (sheet.para_height(second) if second else 0.0)
        height += sum(sheet.bullet_height(bullet) for bullet in exp.bullets)
        jobs.append((first, second, dates, exp.bullets, height))
    if jobs:
        classic_heading(sheet, "PROFESSIONAL EXPERIENCE", keep=jobs[0][4])
    page_two = page_break_job(style, len(jobs))
    for index, (first, second, dates, bullets, height) in enumerate(jobs):
        sheet.space(C_JOB_GAP * unit if index else 0.0)
        if index == page_two:
            sheet.page_break()  # the planned break: page 1 holds only the jobs before it
        sheet.keep(height)  # a whole job on one page
        sheet.job_pages.append(sheet.pdf.page)
        classic_row(sheet, first, dates)
        if second:
            sheet.para(second)
        for bullet in bullets:
            sheet.bullet(bullet)

    schools = [(school_runs(edu, style.layout), education_dates(edu, style.layout),
                [sheet.text_run(edu.details)] if edu.details else []) for edu in p.education]
    names = certification_names(resume.certifications, label=bool(schools)) if resume.certifications else []
    if schools or names:
        heights = [classic_row_height(sheet, left, dates) + (sheet.para_height(extra) if extra else 0.0)
                   for left, dates, extra in schools] + ([sheet.para_height(names)] if names else [])
        classic_heading(sheet, education_heading(bool(schools), bool(names)), keep=heights[0])
        for index, (left, dates, extra) in enumerate(schools):
            sheet.space(C_ENTRY_GAP * unit if index else 0.0)
            sheet.keep(heights[index])
            classic_row(sheet, left, dates)
            if extra:
                sheet.para(extra)
        if names:
            sheet.space(C_ENTRY_GAP * unit if schools else 0.0)
            sheet.keep(sheet.para_height(names))
            sheet.para(names)

    if resume.skills:
        classic_heading(sheet, "SKILLS", keep=sheet.size * sheet.line)
        draw_skills(sheet, resume.skills, style.inline_skills)
    return sheet


# ---------------------------------------------------------------------- the person's own design (layout 5)
USUAL_ORDER = ("summary", "experience", "education", "certifications", "skills")  # where a section goes by default
USUAL_WORDS = {"summary": "Summary", "experience": "Experience", "education": "Education",
               "certifications": "Certifications", "skills": "Skills"}
OWN_DOT = " | "  # between the contact line's items in the person's own design
OWN_NAME_LINE, OWN_HEADING_LINE = 1.15, 1.2  # the name's and a heading's line height, as multiples of their size
OWN_RULE_DROP = 0.15  # from a heading's line to its rule, as a share of the heading's size


def own_sections(design: SourceDesign) -> list[tuple[str, str]]:
    """(kind, heading words) of every section in the person's own design, in its order: the source's sections in the
    source's order with its own words, and each section it has not (one of USUAL_ORDER) in its usual place, after the
    one before it there, with its usual word. The words in capitals when the source's headings are. A source whose
    education heading names the certifications too ('Education & Certifications') prints both under it: there is then
    no certifications section of its own."""
    from ..parsing.heuristic import CERT_WORD

    order = [(section.kind, section.text) for section in design.sections]
    kinds = [kind for kind, _text in order]
    joined = any(kind == "education" and CERT_WORD.search(text) for kind, text in order)
    for position, kind in enumerate(USUAL_ORDER):
        if kind in kinds or (kind == "certifications" and joined):
            continue
        before = [kinds.index(k) for k in USUAL_ORDER[:position] if k in kinds]
        at = max(before) + 1 if before else 0
        order.insert(at, (kind, USUAL_WORDS[kind]))
        kinds.insert(at, kind)
    return [(kind, text.upper() if design.heading_caps else text) for kind, text in order]


def own_heading(sheet: Sheet, text: str, keep: float = 0.0) -> None:
    """A section heading in the person's own design: its words in the heading's font, size, weight and colour, then
    the heading's line under it when the source has one (its width and colour, across the text width), with the
    source's space above and under it (scaled with the size and the spacing). Kept on the page of its first entry
    (`keep` is that entry's height); the space above it is left out at the top of a page."""
    own = sheet.own
    assert own is not None
    scale = sheet.size / own.size
    size = own.heading_size * scale
    height = OWN_HEADING_LINE * size
    gap = scale * sheet.gap_unit / sheet.size  # the source's points, at this size and spacing
    if sheet.y > sheet.top + 0.01:
        sheet.y += own.heading_before * gap
    rule = OWN_RULE_DROP * size + own.rule_width if own.heading_rule else 0.0
    below = rule + own.heading_after * gap
    sheet.keep(height + below + keep)
    weight = own_weight(own.family_of("heading"), own.heading_bold)
    sheet._draw([Piece(text, weight, text_width(text, weight, size), own.heading_color)], sheet.margin, sheet.y,
                size, height)
    if own.heading_rule:
        middle = sheet.y + height + OWN_RULE_DROP * size + own.rule_width / 2
        sheet._notes.append(("line", own.rule_color, own.rule_width, sheet.margin, middle, sheet.margin + sheet.width,
                             middle))
    sheet.y += height + below


def own_sheet(resume: Resume, style: FitStyle, sheet: Sheet) -> Sheet:
    """The resume in the person's own design (FitStyle.layout 5, Plan B with Profile.design): the one-column order and
    job lines of the owner's design (classic_sheet: 'Company | company line' with its dates, 'Title, Town (Mode)', the
    bullets), in the source's fonts (their bundled look-alikes), sizes, colours, heading style, line, spacing, margins
    and bullet symbol, with the source's heading words in the source's order (own_sections). The name and heading sizes
    scale with the body size of the step (fit.own_ladder). A whole job stays on one page, and a two-page run of 5 or
    more jobs starts page 2 at its third job, as in layout 4."""
    own = sheet.own
    assert own is not None
    p, size, unit = resume.profile, sheet.size, sheet.gap_unit
    scale, look = size / own.size, own_look(own)
    align = "C" if own.name_centered else "L"
    name = person_name(p.name).upper() if own.name_caps else person_name(p.name)
    name_weight = own_weight(own.family_of("name"), own.name_bold)
    name_size = fit_size(name, name_weight, own.name_size * scale, sheet.width)
    sheet.para([Run(name, weight=name_weight, color=own.name_color)], size=name_size, align=align,
               line=OWN_NAME_LINE)
    if resume.headline:
        line, title_size = classic_title_line(resume.headline, resume.specialties, size, sheet.width, look.regular)
        sheet.space(C_HEADER_GAP * size)
        sheet.para([Run(line, weight=look.regular, color=look.ink)], size=title_size, align=align)
    contact = classic_contact_runs(p.contact, size, sheet.width, look, OWN_DOT)
    if contact:
        sheet.space(C_HEADER_GAP * size)
    for runs in contact:
        sheet.para(runs, align=align)

    def dated(left: list[Run], dates: str) -> tuple[list[Run], str]:  # the dates on the right, or after the text
        if own.dates_right or not dates:
            return left, dates
        return left + [Run(OWN_DOT + dates, weight=look.regular, color=look.date_ink)], ""

    jobs = []
    for exp in resume.experience:
        company = p.companies[exp.company_index]
        first, dates = dated(company_runs(company, look), fmt_dates(company.start, company.end))
        second = title_place_runs(company, exp.job_title, look)
        height = classic_row_height(sheet, first, dates, look) + (sheet.para_height(second) if second else 0.0)
        height += sum(sheet.bullet_height(bullet) for bullet in exp.bullets)
        jobs.append((first, second, dates, exp.bullets, height))

    def experience(words: str) -> None:
        if not jobs:
            return
        own_heading(sheet, words, keep=jobs[0][4])
        page_two = page_break_job(style, len(jobs))
        for index, (first, second, dates, bullets, height) in enumerate(jobs):
            sheet.space(C_JOB_GAP * unit if index else 0.0)
            if index == page_two:
                sheet.page_break()  # the planned break: page 1 holds only the jobs before it
            sheet.keep(height)  # a whole job on one page
            sheet.job_pages.append(sheet.pdf.page)
            classic_row(sheet, first, dates, look)
            if second:
                sheet.para(second)
            for bullet in bullets:
                sheet.bullet(bullet)

    kinds = [kind for kind, _words in own_sections(own)]
    schools = [(*dated(school_runs(edu, style.layout, look), education_dates(edu, style.layout)),
                [sheet.text_run(edu.details)] if edu.details else []) for edu in p.education]
    joined = "certifications" not in kinds  # the certifications under the education heading
    names = certification_names(resume.certifications, label=joined and bool(schools), look=look) \
        if resume.certifications else []

    def education(words: str) -> None:
        shown = names if joined else []
        if not schools and not shown:
            return
        heights = [classic_row_height(sheet, left, dates, look) + (sheet.para_height(extra) if extra else 0.0)
                   for left, dates, extra in schools] + ([sheet.para_height(shown)] if shown else [])
        own_heading(sheet, words, keep=heights[0])
        for index, (left, dates, extra) in enumerate(schools):
            sheet.space(C_ENTRY_GAP * unit if index else 0.0)
            sheet.keep(heights[index])
            classic_row(sheet, left, dates, look)
            if extra:
                sheet.para(extra)
        if shown:
            sheet.space(C_ENTRY_GAP * unit if schools else 0.0)
            sheet.keep(sheet.para_height(shown))
            sheet.para(shown)

    def certifications(words: str) -> None:
        if names:
            own_heading(sheet, words, keep=sheet.para_height(names))
            sheet.para(names)

    def summary(words: str) -> None:
        if resume.summary.strip():  # the heading kept with the first two lines: the source may put it after the jobs
            runs = [sheet.text_run(resume.summary)]
            own_heading(sheet, words, keep=min(sheet.para_height(runs), 2 * sheet.size * sheet.line))
            sheet.para(runs)

    def skills(words: str) -> None:
        if resume.skills:
            own_heading(sheet, words, keep=sheet.size * sheet.line)
            draw_skills(sheet, resume.skills, style.inline_skills)

    draw = {"summary": summary, "experience": experience, "education": education, "certifications": certifications,
            "skills": skills}
    for kind, words in own_sections(own):
        draw[kind](words)
    return sheet


# ---------------------------------------------------------------------- recent resume PDFs
RECENT_PDFS = 8  # files kept in memory: a run's preview and downloads come soon after it
_recent_pdfs: OrderedDict[str, bytes] = OrderedDict()  # least recently used first
_recent_lock = threading.Lock()  # a job's worker thread and the PDF requests' threads use it at once


def _pdf_key(resume: Resume, style: FitStyle, document: str) -> str:
    """What the file is made of: the resume's text and facts, the layout style and the document word. An edit, a
    ticked certification or another style is another key, so a kept file never stands in for a changed resume."""
    parts = (resume.model_dump_json(), style.model_dump_json(), document)
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def remember_resume_pdf(resume: Resume, style: FitStyle, document: str, pdf: bytes) -> None:
    """Keep a resume PDF just made, such as a job's fitted file. `pdf` must be the file of exactly this resume, style
    and document (what render_resume_pdf would make of them, or for a run saved before the restyle what
    fit.saved_resume_pdf makes of its saved style). The least recently used file goes when more than RECENT_PDFS are
    kept."""
    key, pdf = _pdf_key(resume, style, document), bytes(pdf)
    with _recent_lock:
        _recent_pdfs[key] = pdf
        _recent_pdfs.move_to_end(key)
        while len(_recent_pdfs) > RECENT_PDFS:
            _recent_pdfs.popitem(last=False)


def recent_resume_pdf(resume: Resume, style: FitStyle, document: str) -> bytes | None:
    """The kept PDF of this resume, style and document, or None when it is not kept (any more)."""
    key = _pdf_key(resume, style, document)
    with _recent_lock:
        pdf = _recent_pdfs.get(key)
        if pdf is not None:
            _recent_pdfs.move_to_end(key)  # read again: kept longer
        return pdf


def forget_resume_pdfs() -> None:
    """Drop every kept PDF, the cover letters' too (the admin deleted an account, or all data)."""
    with _recent_lock:
        _recent_pdfs.clear()
        _recent_covers.clear()


# ---------------------------------------------------------------------- cover letter
# (body size, line height, space after a paragraph in em): the first that keeps the letter on one page is used
COVER_STYLES = [(9.5, LINE, 0.8), (9.0, LINE, 0.8), (8.6, LINE, 0.8)]
COVER_MARGIN = 72.0  # 1 inch all round
SIGNATURE_ROOM = 18.0  # points under the closing for a handwritten signature on a printout


def render_cover_pdf(resume: Resume, letter: CoverLetter, paper: str = "Letter",
                     lang: str = "en-US") -> tuple[bytes, int]:
    """The letter under the same header as the resume (name, headline, contact line), so the two look like one set:
    a thin rule, then the letter from its greeting to the typed signature (no date, address or subject line). One
    column of real text in reading order, like the resume, so applicant systems read it too."""
    for size, line_height, gap in COVER_STYLES:  # each size laid out without fonts; only the one used is drawn
        sheet = _cover_sheet(resume, letter, paper, size, line_height, gap, lang)
        if sheet.pdf.page == 1:
            break
    return sheet.finish()


# ---------------------------------------------------------------------- cover letter PDFs kept for the download
# Made when first asked for (the preview), not during the job: a build running alongside the job's last steps made the
# job's answer about one build later, and the preview came no sooner (the GIL lets one of them run at a time)
_recent_covers: OrderedDict[str, bytes] = OrderedDict()  # as _recent_pdfs, with its lock


def _cover_key(resume: Resume, letter: CoverLetter, paper: str, lang: str) -> str:
    """What the letter's file is made of (all _cover_sheet reads): the resume header's name, title line (the headline
    and its specialties) and contact line, the letter, the paper and the language."""
    p = resume.profile
    parts = [p.name, resume.headline, list(resume.specialties), p.contact.model_dump_json(), letter.model_dump_json(),
             paper, lang]
    return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()


def cover_pdf(resume: Resume, letter: CoverLetter, paper: str = "Letter", lang: str = "en-US") -> bytes:
    """The letter's PDF (the file render_cover_pdf makes): the kept one, else made now and kept, for the download that
    usually follows the preview. The least recently used goes when more than RECENT_PDFS are kept."""
    key = _cover_key(resume, letter, paper, lang)
    with _recent_lock:
        pdf = _recent_covers.get(key)
        if pdf is not None:
            _recent_covers.move_to_end(key)  # read again: kept longer
            return pdf
    pdf = render_cover_pdf(resume, letter, paper, lang)[0]
    with _recent_lock:
        _recent_covers[key] = pdf
        _recent_covers.move_to_end(key)
        while len(_recent_covers) > RECENT_PDFS:
            _recent_covers.popitem(last=False)
    return pdf


def _cover_sheet(resume: Resume, letter: CoverLetter, paper: str, size: float, line_height: float,
                 gap: float, lang: str = "en-US") -> Sheet:
    p = resume.profile
    sheet = Sheet(paper, COVER_MARGIN, size, line_height, f"{p.name} - Cover Letter", p.name, lang)
    draw_header(sheet, p.name, resume.headline, p.contact, DESIGN_SIZE,  # the resume's header at its first step
                resume.specialties)
    sheet.rule(before=size, after=2 * size)

    after = gap * size
    sheet.para([Run(letter.greeting)], after=after)
    for paragraph in letter.paragraphs:
        sheet.para([Run(paragraph)], after=after)
    sheet.para([Run(letter.closing)], after=after + SIGNATURE_ROOM)
    sheet.para([Run(person_name(p.name))])
    return sheet
