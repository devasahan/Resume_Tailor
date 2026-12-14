"""Uploaded base resume (PDF / DOCX / TXT) -> text -> Profile.

A model does the extraction when one is chosen (the resume text IS sent to that provider). If none is
chosen, or the model fails or the daily cost cap is reached, the rule-based parser runs instead. An
upload is saved as read; the Profile page lists it with warnings, and a bad read is fixed by deleting
it and uploading again (or choosing another reader in Settings). Certificate files uploaded for the
Certifications box are read the same way, by app/parsing/certificates.py with the helpers here.

A word that stands for the web address it links to ('LinkedIn', 'Portfolio', a certification's 'Verify', as the app's
own files and the owner's resume print them) is read as that address (linked_page, linked_text): the text names no
address, so the readers find it there. A linked word of a sentence ('on GitHub, now used by 12 teams') stays a word.
A certificate upload reads every web link of its files (certificate_link_text, linked_page's certificate mode): more
words stand for their link there ('Link', 'View', 'Show credential'), and other linked text (a certification's name)
keeps its words, with its address at the end of its line, as the Certifications box reads a link (never a company's
home page or LinkedIn page: credential_address).
"""
from __future__ import annotations

import io
import re
import zipfile
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice
from typing import Any
from urllib.parse import urlsplit

import pdfplumber
from docx import Document
from docx.oxml.ns import qn
from docx.text.hyperlink import Hyperlink
from docx.text.paragraph import Paragraph

from ..llm.base import CostCapError
from ..llm.router import Router
from ..llm.schema import strict_json_schema
from ..pipeline.generate import GenerationFailed, Outcome, generate_validated
from ..pipeline.validate import same_certification
from ..prompts import parse_system, parse_user
from ..render.pdf import web_link
from ..schemas import BULLET_MARK, Company, Profile, TailorResult
from ..storage.db import Database
from .heuristic import (
    MAX_JOINED_LINK,
    _is_header,
    _joined_links,
    certification_url,
    parse_resume_text,
    take_link,
)

MAX_BYTES = 5 * 1024 * 1024
MAX_CHARS = 24_000
MAX_PDF_PAGES = 10
MAX_UNZIPPED_BYTES = 50 * 1024 * 1024  # a DOCX is a zip: refuse ones that expand into something huge
# The upload waits for the reader in the same request: a busy reader model (Google's 503, a plain 429, Anthropic's
# 529) is asked again for at most about this long, busy answers and pauses together, then the rule-based reader is used
# (app/pipeline/generate.py BUSY_ROUND_PAUSES). That is shorter than the minute of 503 retries an upload once waited
# for; a 429 or 529 used to fail within seconds, and now gets these rounds too.
READ_BUSY_SECONDS = 45.0


_NUM_ID = qn("w:pPr") + "/" + qn("w:numPr") + "/" + qn("w:numId")


def _list_styles(doc) -> tuple[dict[str, tuple[bool, bool] | None], tuple[bool, bool]]:
    """Each style id's (list style, drawn with a mark), read in one pass over the styles: a list style's name starts
    with 'List' ('List Bullet', 'List Paragraph'); it is drawn with a mark when it or a style it is based on has
    numbering (numId 0 is none). None for a style of another type. And the same for the default paragraph style."""
    found: dict[str, tuple[bool, str | None, str | None, bool]] = {}
    default_id = None
    try:
        elements = doc.styles.element.findall(qn("w:style"))
    except Exception:  # noqa: BLE001  any styles part python-docx cannot read: the text is still read, unmarked
        elements = []
    for element in elements:
        style_id = element.get(qn("w:styleId"))
        if style_id is None or style_id in found:  # the first style with an id counts, as in python-docx
            continue
        name = element.find(qn("w:name"))
        num = element.find(_NUM_ID)
        base = element.find(qn("w:basedOn"))
        paragraph = element.get(qn("w:type")) == "paragraph"
        found[style_id] = (name is not None and (name.get(qn("w:val")) or "").startswith("List"),
                           None if num is None else num.get(qn("w:val")), None if base is None else base.get(qn("w:val")),
                           paragraph)
        if paragraph and element.get(qn("w:default")) in ("1", "true", "on"):
            default_id = style_id

    def drawn(style_id: str | None) -> bool:
        for _ in range(20):  # a chain of styles each based on the next
            entry = found.get(style_id) if style_id else None
            if entry is None:
                return False
            if entry[1] is not None:
                return entry[1] != "0"
            style_id = entry[2]
        return False

    by_id = {sid: (entry[0], drawn(sid)) if entry[3] else None for sid, entry in found.items()}
    return by_id, (by_id.get(default_id) or (False, False)) if default_id else (False, False)


# The words a resume prints in place of the web address they link to, and the site each must link to ("" for any):
# the app's own ('LinkedIn', 'GitHub', 'GitLab', 'Portfolio', and 'Verify' after a certification) and others resumes
# use
LINK_WORDS = {"linkedin": "linkedin.com", "github": "github.com", "gitlab": "gitlab.com", "portfolio": "",
              "website": "", "blog": "", "verify": "", "credential": "", "badge": ""}
_WEB = re.compile(r"https?://", re.IGNORECASE)


def word_link(text: str, address: str) -> str:
    """The web address a link's text stands for, when the text is one of LINK_WORDS ('LinkedIn', 'Portfolio',
    'Verify', in any case, maybe with a colon) and the address an http(s) one the files could link (pdf.web_link: no
    space, line break, quote or angle bracket), on that word's own site for 'LinkedIn', 'GitHub' and 'GitLab'; "" for
    any other link, whose text is read as it is."""
    word = text.strip().rstrip(":").strip().lower()
    if word not in LINK_WORDS or not _WEB.match(address or "") or not web_link(address):
        return ""
    try:
        host = (urlsplit(address).hostname or "").lower()
    except ValueError:  # a broken address: 'https://[::1'
        return ""
    site = LINK_WORDS[word]
    return address if not site or host == site or host.endswith("." + site) else ""


def _ends_item(text: str, before: bool) -> bool:
    """Whether a link word's line ends at its side (`text`: what comes before it on its line, or after it) as an
    item's does: the line ends there, or comes a gap (a tab, two spaces), a mark that is no letter or digit ('|', '·',
    ',', a bracket, an icon), an email, a web address or another link word ('taylor@example.com LinkedIn GitHub'). A
    word of a sentence ('rebuilt the team website in Next.js') has another word there."""
    line = text.rsplit("\n", 1)[-1] if before else text.split("\n", 1)[0]
    edge = line[::-1] if before else line
    if not edge.strip() or edge.startswith(("\t", "  ")) or not edge.lstrip()[0].isalnum():
        return True
    word = line.split()[-1 if before else 0]
    return "@" in word or "://" in word or word.lower().startswith("www.") or word.strip(":,").lower() in LINK_WORDS


def _item_word(before: str, after: str) -> bool:
    """Whether a link word stands for an item of its line (a contact line's 'LinkedIn', a certification's 'Verify'),
    not for a word of a sentence, which is read as written (_ends_item on both sides)."""
    return _ends_item(before, True) and _ends_item(after, False)


# ------------------------------------------------------------------ a certificate file's links
# The words a certificate file prints in place of the link to check a certification: LINK_WORDS' 'Verify', 'Credential'
# and 'Badge', and the 'Link', 'View', 'Show credential' (LinkedIn's) and others that lists print ('View badge', 'Verify
# credential', 'Badge URL', 'Verify here', 'Click here'). A certificate upload reads each as its address
# (certificate_word_link). Kept without spaces, as a PDF's letters read ('Showcredential').
CERTIFICATE_LINK_WORDS = frozenset({
    "verify", "credential", "badge", "link", "view", "here", "showcredential", "seecredential", "viewcredential",
    "credentialurl", "credentiallink", "certificate", "viewcertificate", "verifycertificate", "credly", "badgelink",
    "verification", "validate", "validation", "url", "viewbadge", "seebadge", "openbadge", "verifybadge",
    "verifycredential", "credlybadge", "viewoncredly", "badgeurl", "verificationlink", "verificationurl",
    "certificatelink", "certificateurl", "certificationlink", "certificationurl", "verifyhere", "clickhere",
    "clicktoverify", "clickheretoverify"})
MAX_FIELD_CHARS = 1_000  # characters of a Word field code read: a HYPERLINK's address (300 at most) and its tip fit
MAX_FIELD_DEPTH = 8  # Word fields inside fields followed: Word nests a few, a crafted file thousands
SIDE_CHARS = 128  # characters of a Word line read on each side of a link word (_item_word): the word or mark beside it


def _link_key(text: str) -> str:
    """A linked text as CERTIFICATE_LINK_WORDS and LINK_WORDS hold it: no spaces, small letters, no colon or arrow at
    its end ('Show credential ↗')."""
    return re.sub(r"\s+", "", text).rstrip(":↗→»›").lower()


def web_address(address: str) -> str:
    """A link's address as a certificate upload reads it: as the Certifications box keeps one (certification_url: a
    web address the files can open, never mailto:, javascript:, data: or file:), and no longer than a saved link can
    be (MAX_JOINED_LINK, 300 characters), so Save certifications keeps it; "" for any other."""
    address = (address or "").strip()
    return certification_url(address) if len(address) <= MAX_JOINED_LINK else ""


def credential_address(address: str) -> str:
    """web_address of the link behind a certificate file's clickable text that stands for no link word (a
    certification's name, an issuer), or "" for a page that is never a certification's own: a site's home page (no
    path, no query: 'https://aws.amazon.com/'), or a LinkedIn page other than a LinkedIn Learning certificate's (a
    company's, a school's or a person's page: LinkedIn's Licenses & certifications pasted into Word may link each
    entry's text to its issuer's company page)."""
    kept = web_address(address)
    try:
        parts = urlsplit(web_link(kept)) if kept else None
    except ValueError:  # a broken address: no link
        return ""
    if parts is None or not parts.path.strip("/") and not parts.query:
        return ""
    host = (parts.hostname or "").lower()
    if host == "linkedin.com" or host.endswith(".linkedin.com"):
        return kept if parts.path.lower().startswith("/learning/") else ""
    return kept


def certificate_word_link(text: str, address: str) -> str:
    """The address a certificate file's linked text stands for: a word of CERTIFICATE_LINK_WORDS ('Verify', 'Link',
    'Show credential', in any case, maybe with a colon) when web_address keeps the address, or a site's word of
    LINK_WORDS ('LinkedIn', 'Portfolio') as the resume reader reads it (word_link); "" for any other text."""
    key = _link_key(text)
    if key in CERTIFICATE_LINK_WORDS:
        return web_address(address)
    return word_link(text, address) if key in LINK_WORDS else ""


def site_word(text: str) -> bool:
    """True for a word of LINK_WORDS that names the person's own site ('LinkedIn', 'GitHub', 'Portfolio'): in a
    certificate file it reads as the resume reader reads it, and its link is never a certification's."""
    key = _link_key(text)
    return key in LINK_WORDS and key not in CERTIFICATE_LINK_WORDS


def cut_address(text: str) -> bool:
    """True for a link's text that is only a web address shown cut short ('https://www.credly.com/badges/0000…',
    'credly.com/badges/00...'), never a name before one."""
    bare = text.strip()
    link, rest = take_link(bare.rstrip(".…"))
    return bare.endswith(("…", "...")) and bool(link) and not rest.strip()


def shows_address(text: str, address: str) -> bool:
    """True when a link's text is a web address (take_link), or a part of its own address (one a narrow page wraps
    onto two lines): the text shows the link, so nothing is added for it. An address cut short ('https://www.credly.com
    /badges/0000…') shows none: its whole address is added."""
    bare = re.sub(r"\s+", "", text).lower()
    if bare.endswith(("…", "...")):
        return False
    return bool(take_link(text.strip())[0]) or (len(bare) >= 8 and bare in address.lower())


@dataclass
class LinkBudget:
    """How many more links of one Word file a certificate upload reads (certificates.MAX_WORD_LINKS in all): the
    rest are read as their text, so a crafted file of 60,000 links reads in about the time of its text."""
    left: int


_FIELD_PART = re.compile(r'"([^"]*)"|(\S+)')  # a field code's parts: a text in quotes, or a word ('\o' a switch)
# A HYPERLINK field code whose parts are all whole: a quote inside an address ('".../badges/"onmouseover"') is none
_HYPERLINK_CODE = re.compile(r'\s*(?i:hyperlink)(?:\s+(?:"[^"]*"|[^\s"]+))*\s*')
_W_R, _W_HYPERLINK, _W_FIELD, _W_INSTR = qn("w:r"), qn("w:hyperlink"), qn("w:fldSimple"), qn("w:instr")
_W_FIELD_CHAR, _W_FIELD_TYPE, _W_INSTRUCTION = qn("w:fldChar"), qn("w:fldCharType"), qn("w:instrText")
_W_RUN_CODE = f"{_W_R}/{_W_INSTRUCTION}"  # a paragraph's field code pieces, in its runs (lxml keeps the path compiled)
_RUN_TEXT = frozenset(qn(tag) for tag in ("w:br", "w:cr", "w:noBreakHyphen", "w:ptab", "w:t", "w:tab"))  # CT_R.text's
# What holds runs inside a paragraph: a content control (Word's certificate templates fill one in), a smart tag, custom
# XML, a tracked insertion
_W_CONTENT = frozenset(qn(tag) for tag in ("w:sdt", "w:sdtContent", "w:smartTag", "w:customXml", "w:ins"))


def field_link(instruction: str) -> str | None:
    """The address a Word field code links to (' HYPERLINK "https://..." \\o "tip" ', as Word keeps some links): ""
    for a HYPERLINK that only jumps to a place in the file (its \\l switch alone), whose code is longer than
    MAX_FIELD_CHARS, or whose parts are not whole (_HYPERLINK_CODE); None for any other field (a page number, a
    date). The \\l, \\o and \\t switches take the part after them."""
    parts = _FIELD_PART.findall(instruction[:MAX_FIELD_CHARS + 1])
    if not parts or parts[0][1].upper() != "HYPERLINK":
        return None
    if len(instruction) > MAX_FIELD_CHARS or not _HYPERLINK_CODE.fullmatch(instruction):
        return ""
    after_switch = False
    for quoted, bare in parts[1:]:
        if after_switch:
            after_switch = False
        elif bare.startswith("\\"):
            after_switch = bare.lower() in ("\\l", "\\o", "\\t")
        else:
            return quoted or bare
    return ""


def has_web_link(p) -> bool:
    """True when a Word paragraph (its element) holds a link: a hyperlink, or a HYPERLINK field code (field_link)."""
    if p.find(_W_HYPERLINK) is not None:
        return True
    if any(field_link(field.get(_W_INSTR) or "") is not None for field in p.iterchildren(_W_FIELD)):
        return True
    codes = "".join((node.text or "")[:MAX_FIELD_CHARS] for node in islice(p.iterfind(_W_RUN_CODE), 64))
    return bool(re.search(r"(?i)\bhyperlink\b", codes))


def _content(element, depth: int = 0) -> list:
    """A Word paragraph's children in order, the children of each that holds runs (_W_CONTENT: a content control, a
    tracked insertion) read in its place, MAX_FIELD_DEPTH deep (a crafted file nests them thousands deep)."""
    children: list = []
    for child in element.iterchildren():
        if child.tag in _W_CONTENT and depth < MAX_FIELD_DEPTH:
            children += _content(child, depth + 1)
        else:
            children.append(child)
    return children


def _link_pieces(paragraph: Paragraph, deep: bool = False) -> list[list[str]]:
    """A Word paragraph's text in pieces, each [its text, the address it links to ("" for none)], in order: its runs
    (as paragraph.text reads them), its hyperlinks, and the text of its HYPERLINK field codes: a w:fldSimple's, which
    paragraph.text leaves out, and the runs between a field's w:fldChar 'separate' and 'end' (its code is in the
    w:instrText runs before). Next pieces with the same address are one ('Show ' and 'credential' in two runs), their
    texts joined once at the end (a crafted paragraph of 80,000 texts took 26 seconds when each was added to the text
    before it). Fields are followed MAX_FIELD_DEPTH deep, and MAX_FIELD_CHARS of their code are read. A text box's
    line (`deep`) also gives the runs in its content controls and tracked insertions (_content) and the text of its
    other fields (a date), as every text of such a line was read before its links were."""
    pieces: list[tuple[list[str], str]] = []  # each piece's texts and its address
    fields: list[list] = []  # the open w:fldChar fields, innermost last: [its code, its address once read, else None]
    deeper = 0  # fields opened past MAX_FIELD_DEPTH: closed before the others

    def add(text: str, address: str) -> None:
        if pieces and pieces[-1][1] == address:
            pieces[-1][0].append(text)
        else:
            pieces.append(([text], address))

    for child in _content(paragraph._p) if deep else paragraph._p.iterchildren():
        if child.tag == _W_HYPERLINK:
            try:
                address = Hyperlink(child, paragraph).url
            except KeyError:  # a hyperlink whose address is missing from the file: its text as it is
                address = ""
            add(child.text, address)
        elif child.tag == _W_FIELD:
            address = field_link(child.get(_W_INSTR) or "")  # None for another field (a date, a page number)
            if address is not None or deep:
                add("".join(run.text for run in child.iterchildren(_W_R)), address or "")
        elif child.tag == _W_R:
            for node in child.iterchildren():
                if node.tag in _RUN_TEXT:
                    add(str(node), next((field[1] for field in reversed(fields) if field[1]), ""))
                elif node.tag == _W_INSTRUCTION:
                    if fields and not deeper and fields[-1][1] is None and len(fields[-1][0]) <= MAX_FIELD_CHARS:
                        fields[-1][0] += (node.text or "")[:MAX_FIELD_CHARS + 1]
                elif node.tag == _W_FIELD_CHAR:
                    kind = node.get(_W_FIELD_TYPE)
                    if kind == "begin" and not deeper and len(fields) < MAX_FIELD_DEPTH:
                        fields.append(["", None])
                    elif kind == "begin":
                        deeper += 1
                    elif kind == "separate" and fields and not deeper:
                        fields[-1][1] = field_link(fields[-1][0]) or ""
                    elif kind == "end" and deeper:
                        deeper -= 1
                    elif kind == "end" and fields:
                        fields.pop()
    return [["".join(texts), address] for texts, address in pieces]


def certificate_link_text(paragraph: Paragraph, budget: LinkBudget,
                          deep: bool = False) -> tuple[str, list[tuple[int, str]]]:
    """A certificate file's Word paragraph, read for every web link: (its text, as paragraph.text with the text of
    its HYPERLINK field codes kept and each word that stands for its link read as the address: certificate_word_link,
    when it is an item of its line, never a word of a sentence (_item_word); a label word alone on its line as
    'Verify: ' and the address, so a certificate's clickable 'Verify' is its link to check it as a printed 'Verify at:
    ...' is (certificates._check_link), and a list reads it as a link alone; and for each other linked text, in
    order, the place in that text where its words end and its address). An address counts only when web_address
    keeps it, for other linked text only when credential_address does (never an issuer's home page or LinkedIn
    page), and when the text is not the address itself (shows_address). A text that is only an address shown cut short
    ('https://www.credly.com/badges/0000…': cut_address) is read as its whole address as credential_address keeps it,
    else as nothing, never as the cut address. A site's word that is no item ('on
    GitHub') stays a word, as in a resume. Links past the file's budget are read as their text. A paragraph without a
    link: paragraph.text. A text box's line (`deep`) is read whole (_link_pieces)."""
    if not has_web_link(paragraph._p):
        return paragraph.text, []
    pieces = _link_pieces(paragraph, deep)
    whole = "".join(text for text, _address in pieces)
    parts: list[str] = []
    links: list[tuple[int, str]] = []
    at = size = 0  # where the piece starts in `whole`, and in the text read so far
    for text, address in pieces:
        shown = text
        if address and text.strip() and budget.left > 0:
            budget.left -= 1
            word = certificate_word_link(text, address)
            end = at + len(text)
            before, after = whole[max(0, at - SIDE_CHARS):at], whole[end:end + SIDE_CHARS]
            if word and _item_word(before, after):
                alone = not (before.rpartition("\n")[2].strip() or after.partition("\n")[0].strip())
                shown = f"Verify: {word}" if alone and _link_key(text) in CERTIFICATE_LINK_WORDS else word
            elif cut_address(text):  # the whole address in place of the cut one, or none: never the cut text
                shown = credential_address(address)
            elif not site_word(text):
                kept = credential_address(address)
                if kept and not shows_address(text, kept):
                    links.append((size + len(text.rstrip()), kept))
        parts.append(shown)
        at += len(text)
        size += len(shown)
    return "".join(parts), links


MAX_PAGE_LINKS = 200  # web links of one PDF page looked at: a resume's page has a few; a crafted one is read as text
MAX_WORD_HEIGHT = 72.0  # points: a link taller than this is over more than a word's line
MAX_WORD_LETTERS = 24  # letters under a link: more than any of LINK_WORDS has ('credential:' has 11)
MAX_LINK_LETTERS = 150  # letters under a certificate file's link over a certification's name: about the longest name
SIDE_LETTERS = 64  # letters read on each side of a link word (_beside): the word or mark next to it, an email too
LINE_LETTERS = 300  # letters read on each side of a certificate file's linked name: whether its line shows a link


def linked_page(page, certificate: bool = False):
    """A pdfplumber page whose words that stand for a web link (word_link: 'LinkedIn', 'Verify'; an item of its line,
    never a word of a sentence: _item_word) read as the address each opens: the letters under the link (by their
    middles) become one piece of text, the address, where the word was, so the words and gaps around it read as
    before. The page itself when it has none, or when its links cannot be read. Only a link of a word's height is
    looked at, only the letters in its band of the page and under it (found by their middles in order), none over
    more letters than a link word has (MAX_WORD_LETTERS), and only the letters next to a word to see what is beside it
    (_beside), so a page of many links and letters takes little longer to read than its text.

    A certificate file's page (`certificate`) reads every web link: the words of CERTIFICATE_LINK_WORDS ('Link',
    'View', 'Show credential') stand for their address too (certificate_word_link; one alone on its line as 'Verify: '
    and the address, as certificate_link_text writes it), and any other linked text of up to MAX_LINK_LETTERS letters
    (a certification's name) keeps its letters, its address added after the last letter of its line (_add_address),
    after the words are read."""
    try:
        links = [link for link in page.hyperlinks if _WEB.match(link.get("uri") or "")
                 and link["bottom"] - link["top"] <= MAX_WORD_HEIGHT][:MAX_PAGE_LINKS]
    except Exception:  # noqa: BLE001  an annotation pdfplumber cannot read: the text is read as it is
        return page
    if not links:
        return page
    bands: dict[int, list] = {}  # the page's letters by the point their middle is at, down the page
    for char in page.chars:
        if not char["text"].isspace():
            bands.setdefault(int((char["top"] + char["bottom"]) / 2), []).append(char)
    for band in bands.values():  # each band's letters left to right by their middles: a link finds its own at once
        band.sort(key=lambda char: char["x0"] + char["x1"])
    middles = {key: [(char["x0"] + char["x1"]) / 2 for char in band] for key, band in bands.items()}
    dropped: set[int] = set()
    named: list[list] = []  # a certificate file's links over other text: [address, letters, bottom], in order
    for link in links:
        spans = [(band, bisect_left(middles[band], link["x0"]), bisect_right(middles[band], link["x1"]))
                 for band in range(int(link["top"]), int(link["bottom"]) + 1) if band in bands]
        letters = sum(stop - start for _band, start, stop in spans)
        if letters > (MAX_LINK_LETTERS if certificate else MAX_WORD_LETTERS):
            continue  # over more letters than a link word has: they are read as they are
        under = [char for band, start, stop in spans for char in bands[band][start:stop]
                 if id(char) not in dropped and link["top"] <= (char["top"] + char["bottom"]) / 2 <= link["bottom"]]
        under.sort(key=lambda char: char["x0"])
        text = "".join(char["text"] for char in under)
        if not certificate:
            address = word_link(text, link["uri"]) if under else ""
        else:
            address = certificate_word_link(text, link["uri"]) if under and letters <= MAX_WORD_LETTERS else ""
        if address:
            before, after = _beside(bands, middles, under, dropped)
            if not _item_word(before, after):
                address = ""  # a word of a sentence ('the team website'): read as written
            elif certificate and not (before.strip() or after.strip()) and _link_key(text) in CERTIFICATE_LINK_WORDS:
                address = f"Verify: {address}"  # alone on its line: a certificate's link to check it, as in Word
        if address:
            under[0]["text"], under[0]["x1"] = address, max(char["x1"] for char in under)
            dropped |= {id(char) for char in under[1:]}
        elif certificate and under and not site_word(text):
            if (named and named[-1][0] == link["uri"] and link["top"] - named[-1][2] <= link["bottom"] - link["top"]
                    and len(named[-1][1]) + len(under) <= MAX_LINK_LETTERS):
                named[-1][1:] = [named[-1][1] + under, link["bottom"]]  # its next line: a name that wraps is one
            else:
                named.append([link["uri"], under, link["bottom"]])
    added: set[int] = set()  # the letters an address was added after: one for each line
    for uri, under, _bottom in named:
        _add_address(bands, middles, [char for char in under if id(char) not in dropped], dropped, added, uri)
    return page.filter(lambda obj: id(obj) not in dropped) if dropped else page


def _add_address(bands: dict[int, list], middles: dict[int, list], under: list, dropped: set[int], added: set[int],
                 uri: str) -> None:
    """A certificate file's linked text that stands for no link word (a certification's name, linked_page): its
    address (credential_address: never an issuer's home page or LinkedIn page) after the last letter of its line, as
    ' | ' and the address, unless the text is the address (shows_address), its line has one added already, or the text
    near it on its line shows a link (a word read as its address, or a link written there; LINE_LETTERS letters on
    each side, _beside). Its line's last letter is found among the last letters of the bands its own last letter
    spans."""
    address = credential_address(uri)
    if not under or not address or shows_address("".join(char["text"] for char in under), address):
        return
    last = max(under, key=lambda char: (int((char["top"] + char["bottom"]) / 2), char["x1"]))
    ends = [next((char for char in reversed(bands[band][-(MAX_WORD_LETTERS + 1):]) if id(char) not in dropped), None)
            for band in range(int(last["top"]), int(last["bottom"]) + 1) if band in bands]
    end = max((char for char in ends if char is not None), key=lambda char: char["x0"] + char["x1"], default=None)
    if end is None or id(end) in added:
        return
    before, after = _beside(bands, middles, under, dropped, LINE_LETTERS)
    if take_link(before)[0] or take_link(after)[0]:
        return  # the line shows its link
    end["text"] += f" | {address}"
    added.add(id(end))


def _beside(bands: dict[int, list], middles: dict[int, list], under: list, dropped: set[int],
            side: int = SIDE_LETTERS) -> tuple[str, str]:
    """(the text before a link word's letters on its line, the text after them), as _ends_item reads it: the letters
    of its band in order, a gap wider than half the font's size read as two spaces. Only the `side` letters nearest
    the word on each side are read (SIDE_LETTERS; found by their middles: `middles`, as linked_page sorts each band),
    so a crafted line of many letters is read at once."""
    top, bottom = min(char["top"] for char in under), max(char["bottom"] for char in under)
    taken = {id(char) for char in under} | dropped
    near: list = []
    for band in range(int(top), int(bottom) + 1):
        if band in bands:
            start, stop = bisect_left(middles[band], under[0]["x0"]), bisect_right(middles[band], under[-1]["x1"])
            near += bands[band][max(0, start - side):start] + bands[band][stop:stop + side]
    line = sorted((char for char in near if id(char) not in taken), key=lambda char: char["x0"])

    def text(chars: list, end: float) -> str:
        out, edge = "", None
        for char in chars:
            gap = char["x0"] - edge if edge is not None else 0.0
            out += ("  " if gap > char.get("size", 10) / 2 else " " if gap > char.get("size", 10) / 8 else "")
            out, edge = out + char["text"], char["x1"]
        if chars and end - chars[-1]["x1"] > chars[-1].get("size", 10) / 2:
            out += "  "
        return out

    left = [char for char in line if char["x1"] <= under[0]["x0"] + 0.5][-side:]
    right = [char for char in line if char["x0"] >= under[-1]["x1"] - 0.5][:side]
    before = text(left, under[0]["x0"])
    after = text(right, right[0]["x0"]) if right else ""
    if right and right[0]["x0"] - under[-1]["x1"] > right[0].get("size", 10) / 2:
        after = "  " + after
    return before, after


def linked_text(paragraph: Paragraph) -> str:
    """A Word paragraph's text (paragraph.text), with each hyperlink whose text is a word that stands for its web
    address (word_link: 'LinkedIn', 'Verify') read as that address when it is an item of its line, never a word of a
    sentence (_item_word)."""
    if not paragraph._p.xpath("./w:hyperlink"):
        return paragraph.text
    items = list(paragraph.iter_inner_content())
    texts = [item.text for item in items]
    parts = []
    for index, item in enumerate(items):
        address = ""
        if isinstance(item, Hyperlink):
            try:
                address = word_link(item.text, item.url)
            except KeyError:  # a hyperlink whose address is missing from the file: its text as it is
                address = ""
            if address and not _item_word("".join(texts[:index]), "".join(texts[index + 1:])):
                address = ""  # a word of a sentence ('the team website'): read as written
        parts.append(address or item.text)
    return "".join(parts)


def _paragraph_text(paragraph: Paragraph, styles: tuple[dict, tuple[bool, bool]]) -> str:
    """A Word paragraph's text, with '• ' before it when Word draws a bullet or number before it in a list style ('List
    Bullet', 'List Paragraph' with numbering), or in any style with numbering of its own (Google Docs and LibreOffice
    keep a list's paragraphs in the 'Normal' style): the text has no mark, and the reader knows a bullet by its mark. A
    list style without numbering (a bullet taken off) has none on the page, and a numbered section heading stays
    one."""
    pstyle = paragraph._p.find(qn("w:pPr") + "/" + qn("w:pStyle"))
    style_id = pstyle.get(qn("w:val")) if pstyle is not None else None
    listed = styles[0].get(style_id) if style_id else None
    if listed is None:  # no style, one not defined, or one of another type: the default paragraph style
        listed = styles[1]
    text = linked_text(paragraph)
    own = paragraph._p.find(_NUM_ID)
    own_drawn = own is not None and own.get(qn("w:val")) != "0"  # numbering of its own, whatever its style
    if not ((listed[0] or own_drawn) and text.strip()):
        return text
    drawn = own.get(qn("w:val")) != "0" if own is not None else listed[1]
    # a section heading Word numbers ("1. Experience"), the whole paragraph: not "Skills: Python, SQL"
    heading = len(text.split()) <= 3 and not re.search(r"[:,;]", text.strip(" :")) and _is_header(text) is not None
    return f"• {text}" if drawn and not heading else text


def file_kind(filename: str) -> str:
    """'pdf', 'docx' or 'txt' (also for '.md' and a name without one), from the file's name; "" for any other."""
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    return {"pdf": "pdf", "docx": "docx", "txt": "txt", "md": "txt", "": "txt"}.get(ext, "")


def pdf_text(data: bytes, *, page_text: Callable[[Any], str] | None = None, separator: str = "\n",
             certificate: bool = False) -> str:
    """The text of a PDF's first MAX_PDF_PAGES pages, each page's after `separator`; ValueError when it cannot be read.
    `page_text` reads one page (pdfplumber's text when it is None). A word that stands for its link is read as the
    address (linked_page); a certificate file's (`certificate`) every web link is read (linked_page's certificate
    mode)."""
    read = page_text or (lambda page: page.extract_text() or "")
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return separator.join(read(linked_page(page, certificate)) for page in pdf.pages[:MAX_PDF_PAGES])
    except Exception as exc:
        raise ValueError(f"Could not read the PDF: {exc}") from exc


def open_docx(data: bytes):
    """A DOCX file as python-docx reads it; ValueError when it cannot be read or expands into something huge (a DOCX
    is a zip)."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(info.file_size for info in archive.infolist()) > MAX_UNZIPPED_BYTES:
                raise ValueError("The DOCX expands to an unreasonable size.")
        return Document(io.BytesIO(data))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read the DOCX: {exc}") from exc


def extract_text(data: bytes, filename: str) -> str:
    if len(data) > MAX_BYTES:
        raise ValueError("File is larger than 5 MB.")
    kind = file_kind(filename)
    if kind == "pdf":
        text = pdf_text(data)
    elif kind == "docx":
        doc = open_docx(data)
        styles = _list_styles(doc)
        lines = [_paragraph_text(p, styles) for p in doc.paragraphs]
        for table in doc.tables:  # some resumes keep contact info or dates in tables
            for row in table.rows:
                lines.extend("\n".join(linked_text(p) for p in cell.paragraphs) for cell in row.cells)
        text = "\n".join(lines)
    elif kind == "txt":
        text = data.decode("utf-8", errors="replace")
    else:
        raise ValueError("Upload a PDF, DOCX or TXT file.")
    text = text.strip()
    if len(text) < 30:
        raise ValueError("No readable text found. Scanned PDFs (images) are not supported; export a text PDF or DOCX.")
    return text[:MAX_CHARS]


JOBS_BOX_CHECK = " Check the Jobs box."  # the end of the upload notes on job titles and bullets every user sees


def bullet_cut_notes(profile: Profile) -> list[str]:
    """An upload note for each job whose bullets did not all fit (schemas.MAX_JOB_BULLETS of MAX_BULLET_CHARS
    characters): 'Northwind Labs: kept 12 of 15 bullets; 1 bullet was shortened. Check the Jobs box.'"""
    notes = []
    for company in profile.companies:
        read, shortened = company._cuts
        parts = [f"kept {len(company.bullets)} of {read} bullets"] if read > len(company.bullets) else []
        if shortened:
            parts.append(f"{shortened} bullet{' was' if shortened == 1 else 's were'} shortened")
        if parts:
            notes.append(f"{company.name}: {'; '.join(parts)}.{JOBS_BOX_CHECK}")
    return notes


# Text as the model's job titles and bullets are checked against the resume's: marks off, quotes and dashes alike,
# no case and no white space (a bullet the file wraps, a word it breaks with a hyphen)
_SAME_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def _bare(text: str) -> str:
    lines = (BULLET_MARK.sub("", line.strip(), count=1) for line in text.translate(_SAME_CHARS).splitlines())
    return "".join("".join(lines).split()).casefold()


def _rules_job(rules: list[Company], profile: Profile, index: int) -> Company | None:
    """The rules reader's job for the model's job at `index`: the same employer (its name in any case and spacing),
    the same one of its jobs in order."""
    def name(company: Company) -> str:
        return " ".join(company.name.casefold().split())

    company = profile.companies[index]
    nth = sum(name(c) == name(company) for c in profile.companies[:index])
    same = [c for c in rules if name(c) == name(company)]
    return same[nth] if nth < len(same) else None


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def checked_links(profile: Profile, text: str) -> None:
    """The model reader's certification links, each kept only when it is one the box keeps (certification_url) and the
    resume text shows that same address (web_link: never a part of one) as the link of its certification's line
    (take_link) or alone on the line under it, a link a narrow page wrapped onto the next line read whole as the
    rules read it (_joined_links): never one a model made up, cut short or took from another certification. One link
    goes to one certification. Changes the profile in place."""
    lines = _joined_links(text.splitlines())
    used: set[str] = set()
    for cert in profile.certifications:
        url, name = certification_url(cert.url), _letters(cert.name)
        shown: set[str] = set()
        for index, line in enumerate(lines if url and name else []):
            if name in _letters(line):
                shown.add(web_link(take_link(line)[0]))
                link, rest = take_link(lines[index + 1]) if index + 1 < len(lines) else ("", "")
                if link and not rest.strip():  # a link alone on the line under it
                    shown.add(web_link(link))
        address = web_link(url) if url else ""
        cert.url = url if address and address in shown and address not in used else ""
        if cert.url:
            used.add(address)


def rules_links(profile: Profile, text: str) -> bool:
    """The model reader's certifications without a link (its prompt never asks for one; one the text does not show
    is gone by then: checked_links), each given the link the rules read for the same certification (same_certification)
    in the resume text, each link once, as the certificate reader does. Changes the profile in place; True when it
    added one, which checked_links then checks again."""
    if all(cert.url for cert in profile.certifications):
        return False
    used = {web_link(cert.url) for cert in profile.certifications if cert.url}
    rules = [cert for cert in parse_resume_text(text).certifications if cert.url]
    added = False
    for cert in [cert for cert in profile.certifications if not cert.url]:
        same = next((rule for rule in rules if web_link(rule.url) not in used
                     and same_certification(rule.name, cert.name)), None)
        if same is not None:
            cert.url, added = same.url, True
            used.add(web_link(same.url))
    return added


def checked_jobs(profile: Profile, text: str) -> list[str]:
    """The model reader's job titles and bullets, each as written in the resume text (marks off, _bare): a job whose
    title or any bullet the text does not hold (a model tidied, merged or made one up) takes the rules reader's
    title and bullets for that employer instead, or none. Changes the profile in place and returns the employers
    changed."""
    whole = _bare(text)
    rules: list[Company] | None = None
    changed = []
    for index, company in enumerate(profile.companies):
        title_ok = _bare(company.job_title) in whole
        bullets_ok = all(_bare(bullet) in whole for bullet in company.bullets)
        if title_ok and bullets_ok:
            continue
        if rules is None:
            rules = parse_resume_text(text).companies
        match = _rules_job(rules, profile, index)
        if not title_ok:
            company.job_title = match.job_title if match else ""
        if not bullets_ok:
            company.bullets = list(match.bullets) if match else []
            company._cuts = match._cuts if match else (0, 0)
        changed.append(company.name)
    return list(dict.fromkeys(changed))


def profile_warnings(profile: Profile) -> list[str]:
    warnings: list[str] = []
    if not profile.name.strip():
        warnings.append("Name not found.")
    if not profile.contact.email:
        warnings.append("Email not found.")
    if not profile.contact.phone:
        warnings.append("Phone not found.")
    if not profile.companies:
        warnings.append("No employers found. Add each company with its dates.")
    for company in profile.companies:
        if not company.start or not company.end:
            warnings.append(f"{company.name}: start or end date is missing.")
        if not company.mode:
            warnings.append(f"{company.name}: work mode (Remote / Onsite / Hybrid) is blank, so it won't be shown.")
    if not profile.education:
        warnings.append("No education found.")
    elif any(not edu.location for edu in profile.education):
        warnings.append("Education: add each school's town (for example St. Louis, MO) and the degree exactly as on "
                        "your diploma in the Education box.")
    return warnings


async def read_resume(
    router: Router, db: Database, text: str, model_id: str | None, *, user_id: int | None = None
) -> tuple[Profile, str, list[str]]:
    """Return (profile, method, notes). `method` is 'model:<id>' or 'rules'; notes say why a model was not used."""
    method = "rules"
    notes: list[str] = []
    profile: Profile | None = None
    if model_id:
        outcome: Outcome = Outcome()
        try:
            await generate_validated(
                router, [model_id], system=parse_system(), user=parse_user(text),
                schema=strict_json_schema(Profile), schema_name="profile",
                parse=lambda data: Profile.model_validate(data), context={"resume_text": text}, outcome=outcome,
                busy_give_up=READ_BUSY_SECONDS,
            )
            profile, method = outcome.value, f"model:{model_id}"  # type: ignore[assignment]
            for company in profile.companies:  # type: ignore[union-attr]
                company.projects = ""  # only the person types these (the title and bullets stay)
                bullets = [" ".join(BULLET_MARK.sub("", b.strip(), count=1).split()) for b in company.bullets]
                company.bullets = [bullet for bullet in bullets if bullet]  # the mark is taken off once, here
            checked_links(profile, text)  # type: ignore[arg-type]
            if rules_links(profile, text):  # type: ignore[arg-type]  # the links the model left out
                checked_links(profile, text)  # type: ignore[arg-type]
            wrong = checked_jobs(profile, text)  # type: ignore[arg-type]
            if wrong:
                notes.append("The model's job titles or bullets were not in the resume text for: " + ", ".join(wrong)
                             + ". Used the rule-based parser's for those jobs.")
        except GenerationFailed as exc:
            outcome = exc.outcome
            notes.append(f"The model could not parse the resume ({str(exc)[:160]}). Used the rule-based parser instead.")
        except CostCapError as exc:
            notes.append(f"{str(exc)[:200]} Used the rule-based parser instead.")
        record_cost(db, model_id, outcome, user_id)
    if profile is None:
        profile = parse_resume_text(text)
    return profile, method, notes


async def parse_resume(
    router: Router, db: Database, text: str, model_id: str | None, *, user_id: int | None = None
) -> tuple[Profile, str, list[str]]:
    """Return (profile, method, warnings): read_resume's notes plus profile_warnings."""
    profile, method, notes = await read_resume(router, db, text, model_id, user_id=user_id)
    return profile, method, notes + profile_warnings(profile)


def record_cost(db: Database, model_id: str, outcome: Outcome, user_id: int | None = None, task: str = "parse") -> None:
    """A row with what a model call outside a tailoring run cost, so the daily cost cap counts it."""
    if not outcome.input_tokens and not outcome.output_tokens:
        return
    record = TailorResult(
        requested_model=model_id, served_model=outcome.served_model, status="ok" if outcome.value else "error",
        input_tokens=outcome.input_tokens, output_tokens=outcome.output_tokens,
        cost_usd=round(outcome.cost_usd, 6), attempts=outcome.attempts, fallback_chain=outcome.chain,
    )
    db.save_run(record, None, "", task=task, user_id=user_id)
