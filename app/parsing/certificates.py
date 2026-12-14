"""Certificate files (PDF, Word or TXT) -> the certifications they show, for the Profile page's Certifications box.

The person uploads their certificates (one certification or one course in each, as AWS, Microsoft, Coursera and most
other issuers give them), a list (one per line, or a table) or a whole resume (only its Certifications section is
read). What is read is added to the box text, one per line, as the box writes a saved one ('AWS Certified Developer –
Associate | Amazon Web Services | Mar 2024 - Mar 2027', and its link at the end), and saved only when they click Save
certifications. A certification's link is the one its line ends with or the line under it gives, as the box reads
them, the one a certificate prints to check it, or the one behind a clickable name or word ('Verify', 'Link', 'Show
credential') in a Word file or a PDF, never a company's home page or LinkedIn page: certificate_text writes that
address at the end of the line, so every reader sees it. A certification the box holds without a link gets the link a
file gives, at the end of its own line. The reader is the one Settings > Base-resume reader picks for resumes: a model
(the file's text IS sent to that provider), or the built-in rules here (free, nothing is sent), which also read a file
when the model fails or the daily cost cap is reached. The files are read in memory and never kept. A file that is
only a picture (a scan, a photo) has no text to read: the person types that one.
"""
from __future__ import annotations

import asyncio
import io
import logging
import re
import unicodedata
import zipfile
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import accumulate, islice
from pathlib import Path
from urllib.parse import urlsplit

from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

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
from ..render.pdf import web_link
from ..schemas import EMAIL_RE, CertificateFile, Certification
from ..storage.db import Database
from .heuristic import (
    _ACRONYM,
    _CREDENTIAL_LINE,
    _EXPIRES_RE,
    _HEADER_CELLS,
    _ISSUED_LINE,
    _LEAD_NUMBER,
    _LIST_MARK,
    _MONTH_NAME,
    _ROW_NUMBER,
    _TRAILING_DATES,
    CERT_DATE_RE,
    CERT_WORD,
    PHONE_RE,
    _capitalized,
    _parse_certifications,
    _split_sections,
    _table_header,
    certification_url,
    read_certification_list,
    take_link,
)
from .resume_parser import (
    MAX_BYTES,
    MAX_CHARS,
    READ_BUSY_SECONDS,
    LinkBudget,
    certificate_link_text,
    credential_address,
    file_kind,
    has_web_link,
    open_docx,
    pdf_text,
    record_cost,
    web_address,
)

log = logging.getLogger(__name__)

MAX_CERTIFICATE_FILES = 10  # read in one upload; each file after these gets a note
MAX_NAME_CHARS = 150  # a longer "name" is a sentence or a paragraph, never a certification's
MAX_ISSUER_CHARS = 100
MAX_BOX_CHARS = 20_000  # as the box (app/main.py CertificationList): what the box holds is read up to this
MAX_BOX_LINES = 200  # ... and its lines up to this (Save takes 100 certifications)
MAX_LIST_LINES = 250  # of one list or section, read: 100 certifications with LinkedIn's lines under some of them
MAX_TABLE_CROSSINGS = 1_000  # of a PDF page's ruled lines, looked through for a table (a page-long list's: under 400)
MAX_WORD_UNZIPPED = 10 * 1024 * 1024  # a Word certificate, list or resume unzips to far less (a crafted one to 50 MB)
MAX_WORD_ELEMENTS = 200_000  # XML elements in a Word file's body: 10 pages hold 43,000 (247,000 with a run per letter)
MAX_WORD_LINES = 5_000  # of a Word file, read (paragraphs, text box lines, table rows): far more than MAX_CHARS fills
MAX_WORD_COLUMNS = 63  # cells of a Word table row, read: as many as Word allows
MAX_WORD_LINKS = 1_000  # links of a Word file read (a list of 100 certifications has 200 at most); a crafted 60,000
MAX_LINK_CELL = 400  # characters of a table's cell that may be its row's link: 'Credential URL: ' and a 300-long link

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
    PDF's first 10 pages, 5 MB, the unzip guard), but any text at all will do: a certificate is short. A Word file that
    holds far more than a certificate, a list or a resume needs (more than MAX_WORD_UNZIPPED unzipped, or more than
    MAX_WORD_ELEMENTS parts) is refused before it is read. A PDF keeps its own spaces (a letter-spaced heading's words
    stay apart) and its pages apart (_PAGE); a Word file gives its lines in order and the lines of its text boxes once.
    A table, in a Word file or ruled in a PDF, gives each of its rows as one line (_table_lines). Every web link of
    the file is read: a word that stands for its link ('Verify', 'Link', 'Show credential') is its address, and other
    linked text (a certification's name) keeps its words, its address at the end of its line ('Name | Issuer | 2024 |
    https://...'), or of its table's row (resume_parser.certificate_link_text, linked_page). A file is read as
    what it holds when its name says otherwise: a PDF whatever its name ('certificate', 'Download'), a Word file named
    as text or with no extension ('list.txt'). A file named as text that holds no text (a picture renamed
    'badge.txt') gets the type note, never its bytes as lines. ValueError with the file's note when it cannot be read;
    NoText when it has no letters."""
    if len(data) > MAX_BYTES:
        raise ValueError(SIZE_NOTE)
    kind = file_kind(filename)
    if data.startswith(b"%PDF-"):  # a PDF, whatever its name says ('certificate', 'Download')
        kind = "pdf"
    elif kind == "txt" and data.startswith(b"PK\x03\x04"):  # a zip, as a Word file is ('list.txt', 'list')
        kind = "docx"
    if not kind:
        raise ValueError(TYPE_NOTE)
    try:
        if kind == "pdf":
            text = pdf_text(data, page_text=_page_text, separator=_PAGE, certificate=True)
        elif kind == "docx":
            with zipfile.ZipFile(io.BytesIO(data)) as archive:  # checked before python-docx reads it all
                if sum(info.file_size for info in archive.infolist()) > MAX_WORD_UNZIPPED:
                    raise ValueError("The DOCX expands to more than a certificate needs.")
            doc = open_docx(data)
            if doc.element.body.xpath("count(.//*)") > MAX_WORD_ELEMENTS:  # lxml counts them quickly
                raise ValueError("The DOCX holds more than a certificate needs.")
            text = _docx_text(doc)
        elif data[:2] in (b"\xff\xfe", b"\xfe\xff"):  # a TXT file in UTF-16 (Windows Notepad's "Unicode")
            text = data.decode("utf-16", errors="replace")
        else:  # UTF-8, maybe with the byte order mark Windows editors put first
            text = data.decode("utf-8-sig", errors="replace")
    except Exception as exc:  # a file the libraries cannot open, whatever they raise
        raise ValueError(BROKEN_NOTE) from exc
    if kind == "txt":  # text never holds a NUL (zeros after it may pad the file); a picture or a program does
        text = text.rstrip("\x00")
        if "\x00" in text:
            raise ValueError(TYPE_NOTE)
    if not re.search(r"[^\W\d_]", text):
        raise NoText(PICTURE_NOTE)
    return text.strip()[:MAX_CHARS]


def _docx_text(doc) -> str:
    """A Word file's lines, read only until there is more than the MAX_CHARS characters kept: a crafted file can hold
    600,000 lines, and reading them all took 16 seconds. Its first MAX_WORD_LINKS links are read (LinkBudget)."""
    lines: list[str] = []
    size = 0
    for line in _docx_lines(doc, LinkBudget(MAX_WORD_LINKS)):
        lines.append(line)
        size += len(line) + 1
        if size > 2 * MAX_CHARS or len(lines) >= MAX_WORD_LINES:
            break
    return "\n".join(lines)


def _docx_lines(doc, budget: LinkBudget) -> Iterator[str]:
    left = 2 * MAX_CHARS  # characters of table cells read, in all the tables: more than is kept
    for block in _blocks(doc):
        if isinstance(block, Table):
            rows = []
            for cells in islice(_table_rows(block, budget), MAX_LIST_LINES):
                rows.append([])
                for cell in cells:  # a crafted cell can hold megabytes, and _table_lines reads each cell whole
                    rows[-1].append(cell[:max(left, 0)])
                    left -= len(rows[-1][-1])
                if left <= 0:
                    break
            yield from _table_lines(rows)
        else:
            yield _linked_line(block, budget)  # each web link read: a word that stands for it as the address
            yield from _text_box_lines(block, budget)


_W_P, _W_TABLE = qn("w:p"), qn("w:tbl")


def _blocks(doc) -> Iterator[Paragraph | Table]:
    """A Word file's paragraphs and tables in order, as doc.iter_inner_content() gives them, one at a time: python-docx
    lists them all before giving the first (a crafted file's 190,000 empty lines took half a second), and _docx_text
    stops reading at MAX_WORD_LINES."""
    body = doc._body
    for element in body._element.iterchildren(_W_P, _W_TABLE):
        yield Paragraph(element, body) if element.tag == _W_P else Table(element, body)


def _linked_line(paragraph: Paragraph, budget: LinkBudget, deep: bool = False) -> str:
    """A Word paragraph of a certificate file, each web link read (resume_parser.certificate_link_text): a word that
    stands for its link ('Verify', 'Link') as its address, and the address of other linked text (a certification's
    name) at the end of its line (_lined). A text box's line (`deep`) is read whole."""
    return _lined(*certificate_link_text(paragraph, budget, deep))


def _lined(text: str, links: list[tuple[int, str]]) -> str:
    """The text with each linked text's address at the end of the line where its words end, after ' | ', as the box
    writes a link: the first one of each line, and none on a line that shows a link the box keeps (take_link), which
    stays its link."""
    if not links:
        return text
    lines = text.split("\n")
    starts = list(accumulate((len(line) + 1 for line in lines[:-1]), initial=0))
    done: set[int] = set()
    for end, address in links:
        index = bisect_right(starts, max(end - 1, 0)) - 1
        if index not in done and not certification_url(take_link(lines[index])[0]):
            lines[index] = f"{lines[index].rstrip()} | {address}"
        done.add(index)
    return "\n".join(lines)


def _table_rows(table: Table, budget: LinkBudget | None = None) -> Iterator[list[str]]:
    """Each row of a Word table as the text of its cells, as python-docx's row.cells and cell.text give them: a cell
    merged across columns comes once, and a cell merged down from the row above gives that cell's text ('Amazon Web
    Services' on each row it spans). Read here in one pass, because row.cells looks for the cell above again for each
    merged cell (a crafted 38 KB file took 90 seconds) and gives a cell once for each column it spans (a crafted span
    of 20 million columns took 300 MB). Each web link is read (_linked): a word that stands for its link is its
    address in its cell, and the address of other linked text (a clickable name) is one more cell at the end of its
    row, which _table_lines reads as the row's link, unless a cell of the row shows one; a cell merged down gives it
    to its first row only."""
    budget = budget or LinkBudget(MAX_WORD_LINKS)
    above: dict = {}  # the row above: the column where each of its cells starts -> the cell whose text it shows
    texts: dict = {}  # each cell's text and its linked text's addresses, read once however many rows it spans
    for tr in table._tbl.tr_lst:
        here: dict = {}
        cells, seen, column, links = [], set(), tr.grid_before, []
        for tc in tr.tc_lst[:MAX_WORD_COLUMNS]:
            if tc.vMerge == "continue":  # merged down: the cell above it holds the text
                if column not in above:
                    raise ValueError("A merged table cell has no cell above it.")
                shown = above[column]
            else:
                shown = tc
            here.setdefault(column, shown)
            if shown not in seen:
                seen.add(shown)
                if shown not in texts:
                    read = [_linked(p, table, budget) for p in shown.p_lst[:MAX_WORD_LINES]]
                    texts[shown] = ("\n".join(text for text, _links in read),
                                    [address for _text, found in read for _end, address in found])
                cells.append(texts[shown][0])
                if shown is tc:
                    links += texts[shown][1]
            column += tc.grid_span
        above = here
        if links and not any(len(cell) <= MAX_LINK_CELL and _cell_link(cell)[0] for cell in cells):
            cells.append(links[0])
        yield cells


def _linked(p, parent, budget: LinkBudget) -> tuple[str, list[tuple[int, str]]]:
    """A paragraph in a table's cell (`p`, the paragraph's element, in `parent`, the table): its text as python-docx
    gives it, each word that stands for its link read as the address, and the addresses of its other linked text
    (resume_parser.certificate_link_text), as in the file's paragraphs."""
    return certificate_link_text(Paragraph(p, parent), budget)


def _text_box_lines(paragraph: Paragraph, budget: LinkBudget) -> Iterator[str]:
    """The lines in a Word paragraph's text boxes (a certificate made in Word often puts its text in them). Word writes
    each box twice, the second copy for old readers (inside mc:Fallback): that copy is left out. A line with a web
    link reads it as the file's paragraphs do (_linked_line), with all its text, as a line without one is read (its
    content controls, its date fields)."""
    for box in paragraph._p.iter(qn("w:txbxContent")):
        if any(parent.tag == _MC_FALLBACK for parent in box.iterancestors()):
            continue
        for line in box.iter(qn("w:p")):
            if has_web_link(line):
                yield _linked_line(Paragraph(line, paragraph), budget, deep=True)
            else:
                yield "".join(node.text or "" for node in line.iter(qn("w:t")))


def _page_text(page) -> str:
    """A PDF page's text, with the PDF's own spaces, so the words of a letter-spaced heading stay apart ('C E R T I F I
    C A T E   O F': three spaces between the words, one between the letters). A ruled table (lines around its cells,
    as a Word table saved as PDF has) gives one line for each of its rows (_table_lines), where the page's text would
    part two cells by a single space and put the second line of a cell on a line of its own; the text around it keeps
    its place."""
    try:
        tables = _ruled_tables(page)
        if tables:
            return _with_tables(page, tables)
    except Exception:  # the tables are extra: a page whose drawing pdfplumber cannot measure is read as text
        log.warning("The tables of a certificate PDF's page could not be read", exc_info=True)
    return page.extract_text(keep_blank_chars=True) or ""


def _ruled_tables(page) -> list:
    """The page's ruled tables of 2 rows or more and 2 columns or more. A page whose lines cross more often than
    MAX_TABLE_CROSSINGS is not looked through: pdfplumber's search slows down with the square of the crossings (a
    crafted page of 200 x 150 lines took it 19 s)."""
    across = {round(edge["top"] / 3) for edge in page.edges if edge["orientation"] == "h" and edge["width"] >= 3}
    down = {round(edge["x0"] / 3) for edge in page.edges if edge["orientation"] == "v" and edge["height"] >= 3}
    if min(len(across), len(down)) < 3 or len(across) * len(down) > MAX_TABLE_CROSSINGS:
        return []
    return [table for table in page.find_tables()
            if len(table.rows) >= 2 and max(len(row.cells) for row in table.rows) >= 2]


def _with_tables(page, tables: list) -> str:
    """The page's lines from top to bottom: each table's rows (_table_lines) where they are, and the text that is in
    no table above, below and beside them."""
    boxes = [table.bbox for table in tables]

    def outside(obj: dict) -> bool:  # a character by its middle, as pdfplumber puts one in a table's cell
        x, y = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
        return obj["object_type"] != "char" or not any(
            left <= x <= right and top <= y <= bottom for left, top, right, bottom in boxes)

    placed = [(line["top"], line["text"])
              for line in page.filter(outside).extract_text_lines(keep_blank_chars=True, return_chars=False)]
    for table in tables:
        placed += zip((row.bbox[1] for row in table.rows), _table_lines(table.extract()))
    return "\n".join(text for _top, text in sorted(placed, key=lambda item: item[0]) if text)


# The words of a table's header cells ('Certification Name', 'Issuing Organization', 'Date Issued', 'Expires on',
# 'Credential ID', 'S.No.', 'Credential URL'), by what the column holds: the first kind whose words a cell has is its
# column's ("" for a column the box does not keep: a number, a code)
_COLUMN_KINDS = (
    ("url", frozenset({"url", "link", "links"})),
    ("", frozenset({"id", "no", "number", "num", "code", "verification", "validation", "serial"})),
    ("expires", frozenset({"expire", "expires", "expired", "expiry", "expiration", "expiring", "exp", "until",
                           "through", "thru", "till", "validity", "renewal"})),
    ("issuer", frozenset({"issuer", "issuing", "by", "organization", "organisation", "body", "authority", "provider",
                          "vendor", "institution", "institute", "awarding"})),
    ("year", frozenset({"date", "dates", "year", "issued", "issue", "earned", "obtained", "achieved", "acquired",
                        "attained", "completed", "completion", "awarded", "granted", "passed", "received", "on",
                        "from"})),
    ("name", frozenset({"certification", "certifications", "certificate", "certificates", "credential",
                        "credentials", "license", "licenses", "licence", "licences", "course", "courses",
                        "qualification", "qualifications", "program", "programme", "training", "name", "title"})))
_COLUMN_WORDS = frozenset({"of", "the", "and", "s", "sr", "sl", "exam", "valid", "certifying", "accrediting", "status",
                           "type", "level", "score", "grade", "hours", "credits", "duration", "due", "notes", "remarks",
                           "mm", "dd", "yy", "yyyy"}).union(
    *(words for _kind, words in _COLUMN_KINDS))
# A cell that is no value of a row: empty, a dash, 'N/A', 'None', 'No expiration', 'Present'
_NO_VALUE = re.compile(r"[\W_]*|n/?a|none|never|present|current|active|lifetime|permanent|no\s+expir\w*(?:\s+date)?|"
                       r"does\s+not\s+expire", re.IGNORECASE)
# A cell of one word in capitals and digits: an exam's code ('SAA-C03', 'AZ-104'), never an issuer unless a known one
_CODE_CELL = re.compile(r"[A-Z0-9][A-Z0-9-]*")
_RANGE_WORD = re.compile(r"\b(?:to|through|thru|until|till)\b", re.IGNORECASE)


def _columns(cells: list[str]) -> dict[str, int] | None:
    """The column of a table that holds each of the name, the issuer, the date earned and the date it expires, when
    the table's first row is a header row: each cell names a column, none holds a date, and one names the
    certification ('Certification Name | Issuing Organization | Date Issued | Credential ID' -> name 0, issuer 1,
    year 2). None for any other row."""
    columns: dict[str, int] = {}
    for index, cell in enumerate(cells):
        words = set(re.findall(r"[a-z]+", cell.lower()))
        if len(words) > 5 or not words <= _COLUMN_WORDS or _DATE.search(cell):
            return None
        kind = next((kind for kind, known in _COLUMN_KINDS if words & known), "")
        if kind:
            columns.setdefault(kind, index)
    return columns if "name" in columns else None


def _cell_of_dates(cell: str) -> bool:
    """True for a table's cell of dates alone: 'Mar 15, 2024', '2024-03-15', 'Mar 2024 – Mar 2027' (never a code with a
    year in it: 'TSU-2024-0315-7781')."""
    plain = _dated(cell)
    return bool(_DATE.search(plain)) and not _RANGE_WORD.sub("", _DATE.sub("", plain)).strip(" ,;.|·-–—/")


def _table_lines(rows: list[list[str | None]]) -> list[str]:
    """A table's rows as lines in the box's own format ('AWS Certified Developer – Associate | Amazon Web Services |
    Mar 2024 - Mar 2027'), one for each row ("" for its header row and an empty one). A header row says which column
    is which (_columns). Without one, a row's first words are its name, its next ones its issuer (never an exam's
    code: 'SAA-C03'), its first date the date earned and a second one the date it expires. The first link a cell gives
    is the row's link, with a header or without (_cell_link: the cell, maybe after its label, or the end of its words,
    where a PDF's clickable name puts its address). A number ('1.'), 'N/A' and 'No expiration' are no value. Rows
    past MAX_LIST_LINES are not read (a list is read up to there)."""
    cells = [["" if _NO_VALUE.fullmatch(text) else text for text in (" ".join((cell or "").split()) for cell in row)]
             for row in rows[:MAX_LIST_LINES]]
    columns = _columns(cells[0]) if cells else None
    lines = [""] if columns else []
    for row in cells[1:] if columns else cells:
        url = ""
        for index, cell in enumerate(row):
            link, rest = _cell_link(cell)
            if link:
                url = url or link
                row[index] = "" if _NO_VALUE.fullmatch(rest) else rest
        if columns:
            pick = {kind: row[index] for kind, index in columns.items() if index < len(row)}
            name, issuer, year, expires = (pick.get(kind, "") for kind in ("name", "issuer", "year", "expires"))
        else:
            kept = [cell for cell in row if cell and not _ROW_NUMBER.fullmatch(cell)]
            dates = [cell for cell in kept if _cell_of_dates(cell)]
            words = [cell for cell in kept if cell not in dates]
            name = words[0] if words else ""
            issuer = next((cell for cell in words[1:] if _known(cell) or not _CODE_CELL.fullmatch(cell)), "")
            year, expires = (dates + ["", ""])[:2]
        cert = Certification(name=name, issuer=issuer, year=year, expires=expires, url=url)
        lines.append(box_line(cert) if name else "")
    return lines


def _cell_link(cell: str) -> tuple[str, str]:
    """(the link a table's cell gives, as the box keeps it (certification_url): the whole cell, maybe after its label
    ('Verify: https://...'), or at the end of the cell's words (a PDF table's clickable name: linked_page adds its
    address after the last letter of its row); "" for none, and the cell without it)."""
    link, rest = take_link(cell)
    url = certification_url(link)
    return (url, " ".join(rest.split())) if url else ("", cell)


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
# A text that starts with a month and its year ('on Mar 2024 at 10:15AM UTC • 2 hours 30 min', ': Mar 2024 at 10:15'):
# on a certificate, a date's line, never its name
_DATE_FIRST = re.compile(rf"[\s:,.;–—-]*(?:on\s+)?(?:{_MONTH_NAME}\s+|(?:0?[1-9]|1[0-2])/){_YEAR}(?![\w/])",
                         re.IGNORECASE)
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
# ones come first: 'Expiration Date' is no 'Date', nor is the 'Date' that ends another expiry label ('Exp. Date',
# 'Expire Date', 'Renewal Due Date'): the date it expires is never read as the date it was earned.
_EXPIRY = (r"exp\.?\s*date|(?:expire[sd]?|expiring)\s+date|expires?(?:\s+on)?|expiry(?:\s+date)?|"
           r"expiration(?:\s+date)?|exp\.|date\s+of\s+expir(?:y|ation)|"
           r"valid\s+(?:until|through|thru|till|to)(?:\s+date)?|good\s+(?:until|through|thru)(?:\s+date)?|"
           r"renewal\s+(?:date|due(?:\s+date)?)|recertification\s+(?:date|due(?:\s+date)?)")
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
    dates themselves), in order; an ID's label may stand between them ('Issue Date   Credential ID   Expiration
    Date'). [] for any other line."""
    rest = _LABEL.sub("", line).strip(" :|·-–—\t")
    if rest and (len(rest.split()) > 2 or not _ID.search(rest)):
        return []
    return ["expires" if found.group("expires") else "issued" for found in _LABEL.finditer(line)]


def _only_dates(line: str) -> bool:
    return not _DATE.sub("", line).strip(" ,;|·-–—\t")


def _dates_alone(line: str) -> list[list[str]]:
    """The dates of a line of dates alone, none with a label, maybe with an ID between them ('Mar 2024   CT-99812
    Mar 2027'); [] for any other line. A year inside the ID is no date ('TSU-2024-0315-7781')."""
    bare = _CODE.sub(" ", line)
    dates = _line_dates(bare) if _only_dates(bare) else []
    return [] if any(kind for _date, kind in dates) else dates


def _labels_for(lines: list[str], index: int) -> list[str]:
    """The kinds of the labels of the dates alone on line `index`: those on the line over them, as most certificates
    print them, or those on the line under them (dates printed over their labels, as over a signature line) when no
    date comes under those labels. Labels between two lines of dates are the ones under them when the dates start
    their block ('Mar 2024' / 'Issue Date' / 'Mar 2027' / 'Expiration Date')."""
    over = _label_kinds(lines[index - 1]) if index else []
    under = _label_kinds(lines[index + 1]) if index + 1 < len(lines) else []
    if not under or index + 2 < len(lines) and _DATE.search(_CODE.sub(" ", lines[index + 2])):
        return over
    first = index > 1 and bool(_dates_alone(lines[index - 2])) and not (index > 2 and _label_kinds(lines[index - 3]))
    return under if first or not over else over


def _certificate_dates(lines: list[str]) -> tuple[str, str]:
    """(the date it was earned, the date it expires) of one certificate, by their labels: on the date's own line, or on
    the line over or under a line of dates alone (_labels_for). With no label for the date it was earned, the one
    month-and-year date in the text is that date (a course certificate dates itself at the top); a year alone without
    a label is none (© 2024)."""
    issued = expires = ""
    unlabeled: list[str] = []
    for index, line in enumerate(lines):
        dates = _line_dates(line)
        alone = _dates_alone(line) if dates and not any(kind for _date, kind in dates) else []
        if alone:
            dates = alone
            for date, kind in zip(dates, _labels_for(lines, index)):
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
# A web address for sure: with http(s):// or www., or a host and a path ('coursera.org/verify/ABCDE12345',
# 'ude.my/UC-...', 'aka.ms/...'; never 'Node.js/Express'). A host is tried only from its first letter, so a long run of
# letters and dashes ('A-A-A-...') is read once, not again from each letter
_URL = re.compile(r"https?://|www\.|(?<![\w-])[\w-]+\.(?!js\b)[a-z]{2,6}/[\w-]")
# ... or a host alone that ends in a small-letter domain ('coursera.org'); never '.NET'. A name never holds one, but an
# issuer named so stays ('Scrum.org', 'freeCodeCamp.org', as Save certifications keeps it): _tidy checks it with _URL
_LINK = re.compile(rf"{_URL.pattern}|(?<![\w-])[\w-]+\.(?:com|org|net|io|edu|gov|dev|ai|co|us|uk|info|biz)\b")
# A credential's number or code, or a line about checking one: 'Validation Number: ...', 'Credential ID ...', 'Cisco ID
# No. ...', 'Certificate url: ...', 'Reference Number: ...', 'Verify at:'. 'url' and 'link' only as a label, before a
# colon or at the end ('High-Speed Serial Link Design' is a name)
_ID = re.compile(
    r"\b(?:validation|verification|credential|certificate|certification|certificant|license|licence|member(?:ship)?|"
    r"candidate|registration|record|serial|badge|confirmation|reference)\s*"
    r"(?:number|no\b\.?|#|id\b|code|(?:url|link)s?\b(?=\s*(?::|$)))|\b(?:id|no)\s*[.:#]|"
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
# A heading's words: a line of only these is a heading ('CERTIFICATE OF COMPLETION', 'My certifications', a
# transcript's 'Active certifications')
_HEADING_WORDS = frozenset({
    "certificate", "certificates", "certification", "certifications", "certified", "certify", "of", "the", "in",
    "and", "for", "a", "an", "this", "is", "to", "completion", "achievement", "accomplishment", "excellence",
    "participation", "attainment", "recognition", "appreciation", "merit", "award", "awards", "my", "list", "license",
    "licenses", "licence", "licences", "credential", "credentials", "professional", "honors", "honours", "course",
    "program", "programme", "training", "digital", "badge", "badges", "official", "active", "current", "expired",
    "earned", "transcript"})
# The words before an issuer's name on its own line under a credential's name ('Issued by Microsoft', as a Credly badge
# page writes it; 'Offered by Contoso Academy'): such a line is never a name
_ISSUED_BY = re.compile(r"(?:issued|offered|awarded|provided|granted|presented|certified|authori[sz]ed)\s+by\b:?\s*",
                        re.IGNORECASE)


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _is_person(text: str, names: list[str]) -> bool:
    """True when the text holds one of the person's names: each word of it ('Taylor J. Quinn' holds 'Taylor Quinn')."""
    words = set(re.findall(r"[^\W\d_]+", text.lower()))
    return any(parts and all(part in words for part in parts)
               for parts in (re.findall(r"[^\W\d_]{2,}", name.lower()) for name in names))


def _name_ok(text: str, names: list[str]) -> bool:
    """True when a text can be a certification's name: never the person's name, a credential's number, a web address,
    a date or its label, a sentence of the certificate, a signer's line, a heading (a transcript's title: 'Microsoft
    Learn transcript'), or an issuer's name, alone or after 'Issued by'."""
    if not 2 <= len(text) <= MAX_NAME_CHARS or len(re.findall(r"[^\W\d_]", _DATE.sub("", text))) < 2:
        return False
    if _LINK.search(text) or _ID.search(text) or _CODE.search(text) or _SENTENCE.search(text) \
            or _ISSUED_BY.match(text):
        return False
    if _SIGNER.search(text) and not re.search(r"\bcertified\b", text, re.IGNORECASE):
        return False
    if _LABEL_VALUE.search(text) or not _LABEL.sub("", _DATE.sub("", text)).strip(" :|·,;-–—\t"):
        return False
    words = re.findall(r"[^\W\d_]+", text.lower())
    if all(word in _HEADING_WORDS for word in words) or words[-1] in ("transcript", "transcripts") \
            or _known_alone(text):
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
# A course's certificate ('CERTIFICATE OF COMPLETION', 'has completed the course'): it names the vendors it teaches
_COURSE = re.compile(r"certificate\s+of\s+completion|\bcourses?\b", re.IGNORECASE)
# The maker of a course site's program ('eight courses, developed by Google', on a Coursera certificate): a vendor in
# its first words counts ('IBM Skills Network'), a person never does ('developed by Jordan Rivera')
_MADE_BY = re.compile(r"\b(?i:developed\s+by)\s+(?P<org>(?:the[ \t]+)?[A-Z][\w-]*(?:[ \t]+[A-Z][\w-]*){0,3})")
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


def _site(text: str) -> str:
    """The course site a text names first ('LinkedIn Learning'); "" when it names none."""
    found = [(match.start(), issuer) for issuer, pattern in _ISSUERS
             if issuer in _PLATFORMS and (match := pattern.search(text))]
    return min(found)[1] if found else ""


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
    from; the name may hold it ('Contoso Academy' for 'Contoso Academy Certified Analyst'). Such a line is short: one
    longer than an issuer's name (MAX_ISSUER_CHARS) is none, and is not searched (a pattern is slow on a long line)."""
    return (len(line) <= MAX_ISSUER_CHARS and 1 <= len(line.split()) <= 6 and "," not in line
            and not re.search(r"\d", line) and bool(_ORG_WORDS.search(line)) and _capitalized(line)
            and not _SENTENCE.search(line) and not _LINK.search(line) and not _is_person(line, names)
            and _letters(name) not in _letters(line))


def _issuer(lines: list[str], name: str, names: list[str]) -> str:
    """The issuer a certificate names: after 'authorized by' / 'issued by' ('Tailspin University'), else one the
    credential's name names ('AWS Certified ...': Amazon Web Services), else the first one its text names ('Scrum
    Alliance', 'Project Management Institute'), else a line that names an organization ('Tailspin University'), else
    the course site it was offered through ('Coursera'). "" when it names none.

    A course is never the certification of a vendor it teaches ('Ultimate AWS Certified Solutions Architect' on Udemy,
    'Top skills covered: Google Cloud Platform' on LinkedIn Learning). So after 'by X', a course's certificate gets a
    line that names an organization, else the vendor that developed it ('developed by Google'), else its course site,
    else a vendor named outside the course's name ('AWS Training and Certification' under 'AWS Cloud Practitioner
    Essentials'), else nothing."""
    text = "\n".join(lines)
    by = _BY_ISSUER.search(text)
    if by:
        org = re.sub(r"(?:\s+(?:of|and|the|for|&))+$", "", by.group("org")).strip(" .,")
        if 2 <= len(org) <= MAX_ISSUER_CHARS and not _is_person(org, names):
            return _known(org) if _known_alone(org) else org
    site = _site(text)
    if site or _COURSE.search(text):
        org = next((line for line in lines if _org_line(line, name, names)), "")
        made = _MADE_BY.search(text)
        maker = _known(made.group("org")) if made else ""
        if org or maker or site:
            return org or maker or site
        # the course's name is left out, as words of their own, also when it goes on on the next line
        flat, words = " ".join(text.split()).lower(), " ".join(name.split()).lower()
        return _known(re.sub(rf"(?<!\w){re.escape(words)}(?!\w)", " ", flat))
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
    r"is\s+hereby|(?:is|be)\s+recognized\s+as|has\s+demonstrated|presented\s+to|awarded\s+to|"
    r"granted\s+to|bestows\s+upon|"
    r"in\s+recognition\s+of|for\s+(?:successfully\s+)?completing|the\s+(?:title|designation)\s+of|certificate\s+of\s+"
    r"(?:completion|achievement|accomplishment|excellence|participation|attainment|recognition|competence|"
    r"proficiency))\b", re.IGNORECASE)
# The words just before a certificate's credential or course name; the last of them on a line counts ('has successfully
# completed the requirements to be recognized as a' Microsoft Certified: ...). 'Passing grade in' and 'passing score on'
# are one lead-in each, so the name never starts with 'grade in' (edX: 'received a passing grade in' TU101x: ...)
_LEAD_IN = re.compile(
    r"\b(?:completed|completing|completion\s+of|achieved|achieving|earned|earning|passed|"
    r"passing\s+(?:grade|score|mark)s?\s+(?:in|on|for)|passing|attained|"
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
                    "examination", "assessment", "badge", "training", "requirements"})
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
# LinkedIn Learning's line under a course's name ('Course completed on Mar 2024 at 10:15AM UTC • 2 hours 30 min'), and
# its line over that name ('Congratulations, Taylor Quinn')
_COURSE_DONE = re.compile(r"(?:course|learning\s+path)\s+completed\b", re.IGNORECASE)
_CONGRATULATIONS = re.compile(r"congratulations\s*,\s*\S", re.IGNORECASE)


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


def _line_name_ok(text: str, names: list[str]) -> bool:
    """_name_ok for a certificate's line, which is also never one that starts with a date ('Mar 2024 at 10:15AM UTC').
    A list's line may ('Mar 2024 AWS Certified ...' is read as written, for the person to fix)."""
    return _name_ok(text, names) and not _DATE_FIRST.match(text)


def _course_above(lines: list[str], index: int, names: list[str]) -> str:
    """The course's name over LinkedIn Learning's 'Course completed on ...' line (`index`): the line over it, or the
    two lines under 'Congratulations, Taylor Quinn' when a long name goes on to a second line. "" when it is no name."""
    if index >= 3 and _CONGRATULATIONS.match(lines[index - 3]) and _line_name_ok(_name_part(lines[index - 2]), names):
        whole = _name_part(f"{lines[index - 2]} {lines[index - 1]}")
        if _line_name_ok(whole, names):
            return whole
    above = _name_part(lines[index - 1]) if index and not _CONGRATULATIONS.match(lines[index - 1]) else ""
    return above if _line_name_ok(above, names) else ""


# The words a credential's name ends with, its level or its role ('... Solutions Architect – Associate', '... Developer
# I'): a line of them alone is the end of a long name that went on to the next line, never a credential of its own
_LEVEL_WORDS = frozenset({"associate", "professional", "expert", "specialty", "specialist", "foundational",
                          "fundamentals", "practitioner", "administrator", "architect", "developer", "engineer",
                          "analyst", "i", "ii", "iii", "iv"})


def _words(text: str) -> list[str]:
    """A line's words in small letters, without dashes and an exam code in brackets at its end ('– Associate
    (SAA-C03)' -> ['associate'])."""
    return re.findall(r"\w+", re.sub(r"\([^()]*\)\s*$", "", text).lower())


def _level_line(line: str) -> bool:
    """True for a line of a credential's level words alone: 'Associate', '– Associate', 'Architect Expert'."""
    words = _words(line)
    return 1 <= len(words) <= 3 and all(word in _LEVEL_WORDS for word in words)


def _name_end(line: str, name: str, names: list[str]) -> bool:
    """True when a line is the end of the name above it, which went on to the next line in a big font: its level
    words alone ('Associate' under 'AWS Certified Solutions Architect'), or, under a name that does not end with one
    or ends with the level its track follows ('Oracle Certified Professional' over 'Java SE 17 Developer'), a few
    words in capitals that end with one ('Solutions Architect Expert' under 'Microsoft Certified: Azure'; 'Learning
    Engineer' under 'Google Cloud Certified Professional Machine'). Never words the name already has (a badge's
    'Associate' under '... Associate'), a name of its own ('Certified ...', an issuer's, 'Professional Data Engineer',
    a list's next one under 'Certified Kubernetes Administrator'), or a label's or a signer's line ('Level:
    Foundational', 'Jordan Rivera, Lead Architect')."""
    words, above = _words(line), _words(name)
    if not 1 <= len(words) <= 5 or words[-1] not in _LEVEL_WORDS or set(words) <= set(above):
        return False
    if _level_line(line):
        return True
    plain = " ".join(word for word in line.split() if re.search(r"\w", word))
    track = above[-2:] in (["certified", "professional"], ["certified", "associate"])  # Google Cloud's, Oracle's
    return (bool(above) and (above[-1] not in _LEVEL_WORDS or track) and words[0] not in _LEVEL_WORDS
            and _capitalized(plain) and not re.search(r"[,:]", line) and not CERT_WORD.search(line)
            and not _known(line) and _name_ok(_name_part(line), names))


def _joined(lines: list[str], index: int, names: list[str], start: str | None = None) -> tuple[str, int]:
    """The name on line `index` (`start`: its part after a lead-in) and the index of its last line: the next line joins
    it when the name goes on there ('AWS Certified Solutions Architect –' over 'Associate'; 'Google Cloud Certified'
    over 'Professional Cloud Architect'), and so do the lines that end a long name (_name_end: 'Microsoft Certified:
    Azure' over 'Solutions Architect Expert')."""
    text, end = lines[index] if start is None else start, index
    if end + 1 < len(lines) and _OPEN_END.search(text) and _name_ok(_name_part(lines[end + 1]), names):
        text, end = f"{text} {lines[end + 1]}", end + 1
    while end + 1 < len(lines) and len(text) < MAX_NAME_CHARS and _name_end(lines[end + 1], text, names):
        text, end = f"{text} {lines[end + 1]}", end + 1
    return _name_part(text), end


def _credential_lines(lines: list[str], names: list[str], most: int = 2) -> list[str]:
    """Up to `most` lines that read as a credential's name ('Salesforce Certified Platform Developer I'), each with the
    lines it goes on to (_joined), in order. A line of level words alone ('Associate') is none."""
    found: list[str] = []
    index = 0
    while index < len(lines) and len(found) < most:
        name = _name_part(lines[index])
        if _name_ok(name, names) and _CREDENTIAL_LINE.search(name) and not _level_line(lines[index]):
            whole, index = _joined(lines, index, names)
            if not any(same_certification(whole, other) for other in found):
                found.append(whole)
        index += 1
    return found


def _certificate_name(lines: list[str], names: list[str]) -> str:
    """A certificate's credential or course name: the words after its sentence's last lead-in ('... is hereby
    designated a' Certified ScrumMaster), on that line or one of the next two; LinkedIn Learning's course name over its
    'Course completed on ...' line; else its first line that reads as a credential's name. A lead-in with a date after
    it is a date's label ('Awarded on Mar 2024 in Denver'): no name is on that line or after it. "" when no line is
    sure."""
    for index, line in enumerate(lines):
        leads = list(_LEAD_IN.finditer(line))
        if not leads:
            continue
        raw = line[leads[-1].end():]
        rest = _name_part(raw)
        dated = _DATE_FIRST.match(raw)
        if index and _COURSE_DONE.match(line) and (dated or not rest):  # LinkedIn Learning: the name is over it
            above = _course_above(lines, index, names)
            if above:
                return above
        if dated:  # a date's label, not a sentence's ('Awarded on Mar 2024 in Denver'): no name on or after it
            continue
        if _name_ok(rest, names):  # on the lead-in's own line, maybe going on on the next ('has earned the AWS ... –')
            return _joined(lines, index, names, raw)[0]
        # on one of the next two lines; a line that names a credential before one that may be a person's name (the
        # person's line under 'has awarded', when the resume spells the name another way)
        nearby = [at for at in range(index + 1, min(index + 3, len(lines)))
                  if _line_name_ok(_name_part(lines[at]), names)]
        if nearby:
            chosen = nearby[0]
            if len(nearby) > 1 and _person_like(_name_part(lines[chosen])) \
                    and _CREDENTIAL_LINE.search(_name_part(lines[nearby[1]])):
                chosen = nearby[1]
            return _joined(lines, chosen, names)[0]
    credentials = _credential_lines(lines, names, most=1)
    return credentials[0] if credentials else ""


# A certificate's words before the link to check it: 'Verify at:', 'Validate at:', 'Verification link:', 'Certificate
# url:', 'Credential URL', 'Badge link:'
_CHECK_LABEL = re.compile(r"\b(?:verify|validate|verification|validation|(?:certificate|certification|credential|badge)"
                          r"\s+(?:url|link))\b", re.IGNORECASE)


def _check_link(lines: list[str]) -> str:
    """The link a certificate prints to check it online, after its label ('Verify at: coursera.org/verify/...'), as
    the box keeps one (certification_url), when it names this one certificate: a number or a code in its path, never a
    general page where an employer would type the certificate's number ('Validate at: aws.amazon.com/verification');
    "" when it prints none."""
    for line in lines:
        label = _CHECK_LABEL.search(line)
        if label:
            url = certification_url(take_link(line[label.end():])[0])
            if url and re.search(r"\d", urlsplit(web_link(url)).path):
                return url
    return ""


def _one_credential(link: str) -> bool:
    """True when a link names one credential: its path or its query has a digit (a number or a code, as a badge's or a
    certificate's own page has: 'https://www.credly.com/badges/00000000-...'), never a general page (an issuer's or a
    course's: 'https://www.credly.com/organizations/the-linux-foundation')."""
    address = web_link(link) if link else ""
    parts = urlsplit(address) if address else None
    return parts is not None and bool(re.search(r"\d", parts.path + parts.query))


def _certificate(lines: list[str], names: list[str]) -> list[Certification]:
    """One certificate's certification: its credential's or course's name, the issuer it names, its dates by their
    labels and the link it prints to check it (_check_link), else the link at the end of its name's line (a clickable
    name: _name_link). Its lines are read without a link at their end (_unlinked), as without one. [] when no name is
    sure."""
    plain = [_unlinked(line) for line in lines]
    name = _certificate_name(plain, names)
    if not name:
        return []
    issued, expires = _certificate_dates(plain)
    return [Certification(name=name, issuer=_issuer(plain, name, names), year=issued, expires=expires,
                          url=_check_link(lines) or _name_link(lines, name))]


def _name_link(lines: list[str], name: str) -> str:
    """The link (as the box keeps it) that a certificate's line ends with when that line holds its name, or ends the
    name (a long name that goes on to it): a clickable name's address, which certificate_text adds at the end of its
    line, when it names one credential as _check_link asks of a printed link (_one_credential), never the course's or
    the issuer's general page; "" for none."""
    want = _letters(name)
    for line in lines:
        link, rest = take_link(line)
        have = _letters(rest)
        url = certification_url(link) if have and (want in have or want.endswith(have)) else ""
        if url and _one_credential(url):
            return url
    return ""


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
    if "\t" in line:
        return False
    line = " ".join(line.split())  # a wide gap is one space here ('Certified:   Mar 2024')
    found = _LABEL.search(line)
    if not found or len(line[:found.start()].split()) > 2:
        return False
    return bool(re.search(r"date|valid", found.group(0), re.IGNORECASE) or _COLON_DATE.match(line, found.end()))


def _certificate_like(lines: list[str]) -> bool:
    return any(_SENTENCE_MARK.search(line) or _labelled(line) for line in lines)


# ------------------------------------------------------------------ lists and sections
# A line that starts with a word of LinkedIn's dates line ('Issued Mar 2024 · Expires Mar 2027') and goes on with a name
# ('Earned Value Professional (EVP) | Fabrikam | Mar 2024'): the list reader would take it for that dates line and give
# its dates to the row above, and Save cannot keep that name, so it is left out. 'Issued by Contoso' and 'Issued on Mar
# 2024' are none.
_NAME_AFTER_ISSUED = re.compile(rf"(?:issued|earned|obtained)\s+(?!(?:on|by|{_MONTH_NAME})(?![a-z]))[^\W\d_]",
                                re.IGNORECASE)


def _as_dates_line(line: str) -> str:
    """A certificate's label line in a list ('Issue Date: Mar 2024   Expiration Date: Mar 2027') as LinkedIn writes the
    dates under a certification ('Issued Mar 2024 · Expires Mar 2027'), which the list reader gives to the one above."""
    dates = _line_dates(line)
    if not dates or _LABEL.sub("", _DATE.sub("", line)).strip(" :|·,;-–—\t") or not all(kind for _d, kind in dates):
        return line
    return " · ".join(f"{'Issued' if kind == 'issued' else 'Expires'} {date}" for date, kind in dates)


def _dates_cell(cell: str) -> bool:
    """True for a cell that holds only a row's dates, as the list reader reads them at the end of a row: 'Mar 2024 –
    Mar 2027', '2023', 'Mar 2024 - Present', 'Expires Mar 2027', 'Issued Mar 2024'."""
    return bool(_TRAILING_DATES.fullmatch(f" {cell}") or _EXPIRES_RE.fullmatch(cell)
                or CERT_DATE_RE.fullmatch(f" {cell}"))


_LAST_LINK = re.compile(r"\s[|·]\s+(\S+)\s*$")  # ' | https://...' at the end of a line


def _tab_stop_row(line: str, header: bool = False) -> str:
    """A row whose dates sit on a tab stop after the rest ('Name · Issuer<TAB>Mar 2024 – Mar 2027', as the app's own
    Word resume and many others write it; '•<TAB>Name, Issuer<TAB>2022' pasted from Word), with a gap of three spaces
    before its dates instead, as the list reader reads one (_tab_cells). A link after the row's last cell (' |
    https://...', where certificate_text puts a clickable name's address) is read apart: it ends the row so read
    ('Name · Issuer   Mar 2024 – Mar 2027 | https://...'), or is one more cell of a row of cells, as it is under a
    header row (`header`: then the row is read by its cells, as it is)."""
    if "\t" not in line:
        return line
    end = _LAST_LINK.search(line)
    link = end.group(1) if end and certification_url(end.group(1)) else ""
    row = line[:end.start()] if link else line
    if not header:
        row = _tab_cells(row)
    if not link:
        return row
    return f"{row}\t{link}" if "\t" in row else f"{row} | {link}"


def _tab_cells(line: str) -> str:
    """_tab_stop_row of a row without its link. A row of more cells keeps them, its range of dates in two cells
    ('Name<TAB>Issuer<TAB>Mar 2024<TAB>Mar 2027'), as a table's row is read. Any other line as it is: a table's row
    ('Name<TAB>Issuer', 'Name<TAB>SAA-C03') is read by its cells, so its second cell is never added to the name."""
    if "\t" not in line:
        return line
    cells = [cell.strip() for cell in line.split("\t")]
    filled = [cell for cell in cells if _LIST_MARK.sub("", cell).strip() and not _ROW_NUMBER.fullmatch(cell)]
    if len(filled) == 2 and _dates_cell(filled[1]) and not _dates_cell(filled[0]):
        return f"{filled[0]}   {filled[1]}"
    dates = _TRAILING_DATES.fullmatch(f" {filled[-1]}") if len(filled) > 2 else None
    if dates and dates.group(2):
        return "\t".join([*filled[:-1], dates.group(1), dates.group(2)])
    return line


def _with_issuer(joined: list[str], issuer: str) -> bool:
    """Gives the issuer named after 'Issued by' ('Microsoft', 'Microsoft on Mar 2024': a Credly badge page's line under
    the badge's name) to the row above it in `joined`, maybe over that row's dates ('Issued Mar 2024'), and writes that
    row as the box writes one ('Microsoft Certified: Azure Fundamentals | Microsoft'). False when no row above can
    take it: none, or one that has its own issuer."""
    at = len(joined) - 1
    if at > 0 and _DATE.search(_unlinked(joined[at])) and not _parse_certifications([joined[at]]):
        at -= 1  # over the row's dates
    above = _parse_certifications([joined[at]]) if at >= 0 and issuer else []
    if not above or above[0].issuer:
        return False
    # 'Microsoft on Mar 2024' -> 'Microsoft, Mar 2024', whose date the list reader takes
    issuer = re.sub(rf"\s+on\s+(?={_BOX_DATE}(?![\w/]))", ", ", issuer, flags=re.IGNORECASE)
    joined[at] = box_line(Certification(name=above[0].name, issuer=issuer, year=above[0].year,
                                        expires=above[0].expires, url=above[0].url))
    return True


def _link_alone(line: str) -> str | None:
    """The link of a list's line that is only a link, maybe after its label ('https://...', 'Verify: https://...',
    'Credential URL: credly.com/...'), as the box keeps it (certification_url: "" for one it does not keep); None for
    any other line."""
    link, rest = take_link(_LIST_MARK.sub("", line))
    return None if not link or rest.strip() else certification_url(link)


def _unlinked(line: str) -> str:
    """A line without the link the box keeps from it (take_link: at its end, maybe before its dates), when it has other
    words: the line as the readers look at it apart from its link (is it a name, an issuer, a row with dates?)."""
    link, rest = take_link(line)
    return rest if rest.strip() and certification_url(link) else line


def _number_line(text: str) -> bool:
    """True for a line that only gives a credential's number or link ('Certification number: 7E4F2A-1B9C3D',
    'Certificate ID: LF-abc123', 'https://www.credly.com/badges/...', 'ude.my/UC-1a2b3c4d', '9QX7B2KLD1E4'); never a
    name with its number after it ('Nursing License #RN-123456'), a course's name ('Validate Your Business Idea'), an
    issuer named like a web site ('Scrum.org') or a name that starts with 'Node.js/'."""
    text = text.strip()
    return bool(_ID.match(text) and re.search(r"[\d:#/]", text)
                or re.match(r"(?i:https?://|www\.)|[\w-]+\.(?!js\b)[a-z]{2,6}/", text) or _CODE.fullmatch(text))


def _row_link(part: str) -> bool:
    """True for the last part of a list's row when it starts with a link the box keeps (certification_url), maybe
    with the row's dates after it ('https://www.credly.com/badges/...   Mar 2024'), or is that link after its label
    ('Verify: https://...', 'Credential URL: https://...'; take_link)."""
    link, rest = take_link(part)
    return bool(certification_url(link)) and (part.strip().startswith(link) or not rest.strip())


def _dates_line(line: str) -> bool:
    """True for LinkedIn's dates line under a name ('Issued Mar 2024 · Expires Mar 2027', 'Expires Mar 2027'), as
    _as_dates_line writes a certificate's label line in a list."""
    return bool(re.match(r"(?:issued|earned|obtained|expires?)\b", line, re.IGNORECASE) and _DATE.search(line))


def _listed(lines: list[str], names: list[str] = ()) -> list[Certification]:
    """A list's certifications, as the box reads pasted ones: one per line with LinkedIn's lines under them
    (_parse_certifications, as a resume's section is read), or a table's rows (read_certification_list). An issuer's
    name alone under a name is that one's issuer ('The Linux Foundation' under 'Certified Kubernetes Administrator'),
    which the list reader would take for a certification of its own, also when it is clickable (the link of its line
    is the certification's only when the name gives none and it names one credential: a card's one link over its name
    and issuer), and so is one after 'Issued by' (_with_issuer), which the list reader would drop as LinkedIn's dates
    line. A name that starts as LinkedIn's dates line does is left out (_NAME_AFTER_ISSUED). A credential's number is
    left out, as the list reader leaves out LinkedIn's 'Credential ID' line: between a name and its dates
    ('Certification number: 7E4F2A-1B9C3D' over 'Earned on: Mar 2024', as Microsoft Learn's transcript lists them) it
    would take the dates. A link alone on a line, maybe after its label ('https://...', 'Verify: https://...',
    'Credential URL: ...'; _link_alone), is the link of the certification above it, also under the lines LinkedIn puts
    under a name, which keep their dates (_parsed), and so is a link at the end of LinkedIn's dates line (a card's one
    link over its name, issuer and dates: _dates_then_link); a second link for one certification, a link with no
    certification above, and the links of a list that writes each link over its certification (whose each one is
    cannot be told) are left out. The lines above a line are looked at without their own links (_unlinked), so a link
    changes nothing else. A tab before a row's dates only puts them on the right (_tab_stop_row), unless a header row
    names the table's columns."""
    lines = [_as_dates_line(line) for line in lines[:MAX_LIST_LINES]]
    header = any(_table_header(line.split("\t")) for line in lines if "\t" in line)
    lines = [_tab_stop_row(line, header) for line in lines]
    if any("\t" in line for line in lines):
        return read_certification_list("\n".join(lines))
    lines = [part for line in lines for part in _dates_then_link(line)]
    lines = [_LEAD_NUMBER.sub("", line) for line in lines if line.lower().rstrip(":") not in _HEADER_CELLS]
    alones = [_link_alone(line) for line in lines]
    # a list that writes a link alone over each certification, from its first on ('link, name, link, name'; maybe under
    # a heading or the person's name: _heading): whose each link is cannot be told, so none is given to the
    # certification above it (the next one's badge)
    first = next((index for index, (line, alone) in enumerate(zip(lines, alones))
                  if not (_heading(line, names) if alone is None else _profile_link(alone))), len(lines))
    shape = re.sub(r"C+", "C", "".join("C" if alone is None else "L" for alone in alones[first:]))
    over = bool(re.fullmatch(r"(?:LC){2,}", shape))
    joined: list[str] = []
    under: dict[int, list[str]] = {}  # the links alone on the lines under joined[index]
    read: list[Certification] = []
    for line, alone in zip(lines, alones):
        parts = re.split(r"\s[|·]\s", line)
        if alone is None and any(_number_line(part) for part in parts):  # its dates stay ('Certificate ID: 1234567 ·
            # Issued Mar 2024'), and so does a link that ends a row after its other fields (and maybe before its
            # dates), which the list reader keeps as the row's link ('Name | Issuer | 2024 | https://...'). The parts
            # kept are joined as the line joins them: a date between ' · ' parts is no date ('Name | 2024 | Issuer')
            line = (" | " if " | " in line else " · ").join(
                part for index, part in enumerate(parts)
                if not _number_line(part) or index and index == len(parts) - 1 and _row_link(part))
            if not line:
                continue
            alone = _link_alone(line)
        if alone is not None:  # a link alone: the link of the certification above ("" for one the box refuses)
            if alone and joined and not over:
                under.setdefault(len(joined) - 1, []).append(alone)
            continue
        bare = _LIST_MARK.sub("", line)
        by = _ISSUED_BY.match(bare)
        if by and _with_issuer(joined, bare[by.end():]):
            continue
        if _NAME_AFTER_ISSUED.match(bare):
            continue
        last = _unlinked(joined[-1]) if joined else ""
        issuer = _unlinked(line)  # an issuer's line without its own link (a clickable issuer's page)
        if (joined and _known_alone(issuer) and not _known_alone(last) and not _DATE.search(last)
                and not re.search(r"\s[|·]\s|,", last)):  # not under a row that has its issuer or dates
            # the row keeps its name's own link, else the issuer line's when it names one credential (a PDF card's one
            # link over its name and issuer ends that line), never the issuer's own page
            link = take_link(joined[-1])[0] if last != joined[-1] else ""
            if not link and issuer != line and _one_credential(take_link(line)[0]):
                link = take_link(line)[0]
            joined[-1] = f"{last} | {issuer}" + (f" | {link}" if link else "")
        else:
            if (len(joined) >= 2 and _ISSUED_LINE.match(line) and _DATE.search(line)
                    and _dates_line(_unlinked(joined[-2])) and not re.search(r"\s[|·]\s|,", last)
                    and not _DATE.search(last) and not _CREDENTIAL_LINE.search(last) and not _known_alone(last)):
                # a name under the dates of the one above ('PMP' under 'Issued Mar 2024'), never that one's issuer as
                # the list reader guesses for LinkedIn's 'name / issuer / Issued ...': the lines above it are read apart
                read += _parsed(joined[:-1], under)
                under = {0: under[len(joined) - 1]} if len(joined) - 1 in under else {}
                del joined[:-1]
            joined.append(line)
    return read + _parsed(joined, under)


def _dates_then_link(line: str) -> list[str]:
    """[LinkedIn's dates line, its link alone] for a dates line that ends with a link the box keeps ('Issued Jan 2025 ·
    Expires Jan 2027 | https://...'), so the link is the certification's above it, after its dates; [the line] for any
    other, also a row that only starts as that line does ('Earned Value Professional (EVP) | ... | https://...',
    'Issued Mar 2024 | Name | Issuer | https://...'): its link is never the row above's."""
    link, rest = take_link(line)
    return [rest, link] if rest.strip() and _linkedins_dates_line(rest) and certification_url(link) else [line]


# What LinkedIn's dates line holds besides its dates and their labels: 'No Expiration Date', 'Does not expire',
# 'Expires: Never', 'to', '(Active)', 'Valid for 3 years', 'Lifetime', 'by'/'via' an issuer, and its credential's ID
# after them ('Credential ID LF-abc123', 'ID LF-abc123', 'Show credential')
_DATES_WORDS = re.compile(r"\b(?:no|not|never|does|expire[sd]?|expiration|obtained|to|active|inactive|n/a|present|"
                          r"lifetime|valid|for|years?|months?|verified|by|via|show|see|\d+)\b"
                          r"|\b(?:credential|id)\b.*", re.IGNORECASE)


def _linkedins_dates_line(line: str) -> bool:
    """True for LinkedIn's dates line alone (_dates_line): its dates and their labels, with only _DATES_WORDS and marks
    between them ('Issued Jan 2025 · No Expiration Date', 'Issued Jan 2025 • Expires Jan 2027'), never a row that
    starts as one ('Earned Value Professional (EVP) | ...')."""
    left = _DATES_WORDS.sub(" ", _LABEL.sub(" ", _DATE.sub(" ", line)))
    for _issuer, pattern in _ISSUERS:  # 'Issued Jan 2025 · The Linux Foundation'
        left = pattern.sub(" ", left)
    return _dates_line(line) and not re.search(r"[^\W_]", left)


def _parsed(lines: list[str], under: dict[int, list[str]]) -> list[Certification]:
    """_parse_certifications of a list's lines, with each link that was alone under a line put back under it, after
    the LinkedIn dates lines that follow that line ('Issued ... · Expires ...'): a link under a name, or under the
    issuer line that then joins that name, goes to that certification, whose dates stay its own."""
    out: list[str] = []
    waiting: list[str] = []
    for index, line in enumerate(lines):
        if waiting and not _dates_line(line):
            out += waiting
            waiting = []
        out.append(line)
        waiting += under.get(index, [])
    return _parse_certifications(out + waiting)


def _credential_like(cert: Certification) -> bool:
    """True when a list's line reads as a certification: credential words or letters ('Certified', 'Associate', 'CKA',
    'Security+'), an issuer's name ('CompTIA ...'), or its dates. A note ('Buy milk') is none."""
    return bool(_CREDENTIAL_LINE.search(cert.name) or _ACRONYM.search(cert.name) or re.search(r"\w\+", cert.name)
                or _known(cert.name) or cert.year or cert.expires)


def _list_of(lines: list[str], names: list[str] = ()) -> list[Certification]:
    return [cert for cert in _listed(lines, names) if _credential_like(cert)]


# A list's heading: what it lists ('My certifications', 'Badges', 'Training & Certification', 'Achievements'), with
# no other words than these plain ones (never a certification's: 'Google Career Certificates – Data Analytics')
_LIST_HEADING = re.compile(r"\b(?:certifications?|certificates?|badges?|licen[cs]es?|credentials?|achievements?|"
                           r"qualifications?|training|courses?|awards?)\b", re.IGNORECASE)
_LIST_FILLER = re.compile(r"\b(?:my|our|the|list|of|and|as|professional|current|active|recent|selected|key)\b",
                          re.IGNORECASE)


_PROFILE_PATH = re.compile(r"/(?:users?|profiles?|u|in|people)/[^/]+/?$", re.IGNORECASE)  # a person's own page


def _profile_link(link: str) -> bool:
    """True for a link alone over a list that is no certification's: the person's own page ('https://www.credly.com/
    users/taylor-quinn', a LinkedIn page), a site's home page, or a link the box refuses ("")."""
    return not credential_address(link) or bool(_PROFILE_PATH.search(urlsplit(web_link(link)).path))


def _heading(line: str, names: list[str]) -> bool:
    """True for a line over a list: what it lists (_LIST_HEADING, maybe with plain words and a year), the person's
    name (`names`), maybe before other words ('Taylor Quinn, PMP', 'Taylor Quinn | Certifications'), or their contact
    line (an email or a phone); never a certification's own line."""
    bare = _LIST_MARK.sub("", line).strip()
    if _EMAIL.search(bare) or PHONE_RE.search(bare):
        return True
    first = re.split(r"\s[|·–—-]\s|,", bare)[0]
    if any(_letters(first) == _letters(name) for name in names if _letters(name)):
        return True
    rest = _LIST_FILLER.sub(" ", _LIST_HEADING.sub(" ", _DATE.sub(" ", bare)))
    return bool(_LIST_HEADING.search(bare)) and not re.search(r"[^\W\d_]", rest)


# ------------------------------------------------------------------ one file's text, by the rules
# An email address, as EMAIL_RE finds one, but tried only where a run of its first characters starts: EMAIL_RE alone
# starts again at each letter of a long run with no '@' ('a-a-a-...'), seconds on one 24,000-character line
_EMAIL = re.compile(r"(?<![\w.+-])" + EMAIL_RE.pattern)


def _plain(text: str) -> str:
    """The text with no ® or ™, and its characters in their plain form: one PDF gives 'ﬁ' as one character
    ('Certiﬁed'), another 'Ｃｅｒｔ' in wide letters."""
    return unicodedata.normalize("NFKC", re.sub("[®™©℠]", "", text))


def _clean(line: str) -> str:
    """A line in plain characters (_plain), its letter-spaced words in plain words ('C E R T I F I E D   S C R U M' ->
    'CERTIFIED SCRUM': three spaces or more between its words, one between their letters), and single spaces, but a
    wide gap stays one: three spaces ('Certified Kubernetes Administrator (CKA)   2023', the app's own PDF resume puts
    real spaces before a row's dates), as the list reader reads a row's dates after a gap. Tabs stay: they part a
    table's cells."""
    line = _plain(line)
    chunks = re.split(r" {2,}", line)
    spaced = [len(tokens) >= 2 and all(len(token) == 1 for token in tokens)
              for tokens in (chunk.split(" ") for chunk in chunks)]
    if any(spaced):
        line = " ".join(chunk.replace(" ", "") if letters else chunk for chunk, letters in zip(chunks, spaced))
    return re.sub(r"[^\S\t\n]+", lambda gap: "   " if len(gap.group()) > 2 else " ", line).strip()


def _field(text: str) -> str:
    """A name or an issuer as the box holds it: one line in plain characters (_plain), no '|' or '·' (they part the
    box's fields)."""
    text = re.sub(r" ?[|·] ?", " - ", " ".join(_plain(text).split()))
    return text.strip(" \"'“”‘’.,;:-–—")


def _tidy(cert: Certification, names: list[str]) -> Certification | None:
    """A row as the box will hold it, or None when its name cannot be a certification's (_name_ok). Its dates are
    written as the box writes them, an issuer that is no organization's name is left out, a link is kept only when it
    is one the box keeps (certification_url), and the row is the one Save certifications reads back from its line
    (box_line): a name with a comma and nothing after it is read as a name and an issuer ('Oracle Certified
    Professional, Java SE 11 Developer'), as a pasted one is. None, too, when Save would leave its line out: a name that
    starts as LinkedIn's dates line does ('Earned Value Professional (EVP)') or has no Latin letters. An issuer named
    like a web address stays ('Scrum.org'), as Save keeps it; a link or an email in its place is left out."""
    name = _field(_LEAD_NUMBER.sub("", _LIST_MARK.sub("", cert.name.strip())))
    if not _name_ok(name, names):
        return None
    issuer = _field(cert.issuer)
    if by := _ISSUED_BY.match(issuer):  # 'Name, issued by Microsoft, 2024' in a list
        issuer = issuer[by.end():]
    if len(issuer) > MAX_ISSUER_CHARS or _URL.search(issuer) or EMAIL_RE.search(issuer) or _ID.search(issuer) \
            or _CODE.search(issuer) or _SENTENCE.search(issuer) or _is_person(issuer, names) \
            or not re.search(r"[^\W\d_]", issuer):
        issuer = ""
    row = Certification(name=name, issuer=issuer, year=box_date(cert.year), expires=box_date(cert.expires),
                        url=web_address(cert.url))
    back = read_certification_list(box_line(row))
    if not back:  # Save would leave the line out ('Earned Value Professional (EVP)', a name without Latin letters)
        return None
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

    def first(self, name: str) -> int | None:
        """The index of the first certification met that is `name` (in the order they were added); None for none."""
        if _CERT_ABBREVIATION.fullmatch(name.strip()):
            maybe: list[int] | range = range(len(self.names))
        else:
            maybe = sorted({index for key in self._keys(name) for index in self.spellings.get(key, ())}
                           | set(self.alone))
        return next((index for index in maybe if same_certification(name, self.names[index])), None)

    def has(self, name: str) -> bool:
        return self.first(name) is not None

    def add(self, name: str) -> None:
        index = len(self.names)
        self.names.append(name)
        for key in self._keys(name):
            self.spellings.setdefault(key, []).append(index)
        if _CERT_ABBREVIATION.fullmatch(name.strip()):
            self.alone.append(index)


def _tidied(rows: list[Certification], names: list[str]) -> list[Certification]:
    """The rows as the box will hold them (_tidy), each certification once. Two rows may have one link, as the box and
    Save certifications keep it (the person's own Credly page at the end of each line)."""
    kept: list[Certification] = []
    seen = _Seen()
    for row in rows:
        tidy = _tidy(row, names)
        if tidy is not None and not seen.has(tidy.name):
            kept.append(tidy)
            seen.add(tidy.name)
    return kept


# LinkedIn's skills line under a certification: 'Skills: Kubernetes · Cloud Computing', its skills parted by ' · ',
# never by commas as a resume's own 'Skills: Python, SQL' line is
_SKILLS_LINE = re.compile(r"skills\s*:\s*[^\s,][^,]*", re.IGNORECASE)
_ID_LINE = re.compile(r"(?:credential\s+id|show\s+credential)\b", re.IGNORECASE)  # LinkedIn's lines under a name
# A resume's group of skills after its 'Skills:' line ('Languages: English · Spanish', 'Tools: Docker, Terraform')
_SKILL_GROUP = re.compile(r"(?:languages?|tools?|frameworks?|librar(?:y|ies)|databases?|cloud|platforms?|technologies|"
                          r"tech\s+stack|programming|devops|testing|methodolog(?:y|ies)|interests|hobbies|"
                          r"soft\s+skills|other)\s*:", re.IGNORECASE)


def _without_skills(lines: list[str]) -> list[str]:
    """The lines without LinkedIn's skills line under a certification (_SKILLS_LINE, right under its dates, its
    'Credential ID', its 'Show credential' or its link alone): read as a Skills heading, it would end the Licenses &
    certifications section and drop the certifications after it, and a long one would be a row of its own. A resume's
    own 'Skills:' line, with its groups of skills under it ('Languages: ...', _SKILL_GROUP), stays: it ends the
    resume's Certifications section."""
    return [line for index, (above, line) in enumerate(zip(["", *lines], lines))
            if not (_SKILLS_LINE.fullmatch(line) and not _skill_group(lines[index + 1:index + 5]) and (
                _dates_line(above) or _ID_LINE.match(above) or _link_alone(above) is not None))]


def _skill_group(after: list[str]) -> bool:
    """True when a resume's group of skills follows a 'Skills:' line ('Languages: English · Spanish'), never the next
    certification of LinkedIn's list whose name starts so ('Databases: Relational Databases and SQL', with its issuer
    and its 'Issued ...' line under it)."""
    return bool(after and _SKILL_GROUP.match(after[0])) and not any(
        _dates_line(line) or _ID_LINE.match(line) or _link_alone(line) is not None for line in after[1:])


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
    name, a credential's number, a web address or a sentence of the certificate is ever a certification, and neither
    is LinkedIn's skills line under one (_without_skills; a resume's own 'Skills:' line ends its section)."""
    pages = [_without_skills(page) for page in _lines(text)]
    lines = [line for page in pages for line in page]
    if not lines:
        return []
    plain_pages = [[_unlinked(line) for line in page] for page in pages]  # what kind of text: told without links
    plain = [line for page in plain_pages for line in page]
    names = _people(plain, person)
    _head, sections = _split_sections(lines)
    resume = bool(sections["experience"]) or bool(sections["education"] and (_EMAIL.search(text)
                                                                              or PHONE_RE.search(text)))
    certificate = _certificate_like(plain)
    if resume or (sections["certifications"] and not certificate):
        rows = _listed(sections["certifications"], names)
    elif certificate:
        groups = [(page, bare) for page, bare in zip(pages, plain_pages) if _certificate_like(bare)]
        rows = []
        for group, bare in groups if len(groups) > 1 else [(lines, plain)]:
            if not any(_SENTENCE_MARK.search(line) for line in bare) and len(_credential_lines(bare, names)) > 1:
                rows += _list_of(group, names)  # dates under several names: a list ('Issue Date: ...' under each)
            else:
                rows += _certificate(group, names)
    else:
        rows = _list_of(lines, names)
    return _tidied(rows, names)


# ------------------------------------------------------------------ the model's answer
def _shown(rows: list[Certification], text: str, person: str) -> list[Certification]:
    """The model's rows that the file shows. The model is asked to copy each value as written: a name the file does not
    show is left out (or its bracket, when only that is not shown: '(SAA-C03)'), and so are an issuer and dates it
    does not show, and a link the box does not keep (certification_url) or the file does not show as that same address
    (web_link, never a part of one): for a list, as the link of the row's own line or alone on the line under it; for
    one certificate, a link it prints alone on a line (maybe after its label) or after a label to check it, or one that
    names one credential (_one_credential), never the address of another clickable text, which certificate_text adds
    at the end of that text's line (a footer's 'Visit our site'). One link goes to one row only. An issuer's own name
    counts as shown when the file names it so ('AWS': Amazon Web Services)."""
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
    links: set[str] = set()
    shown_links = [web_link(take_link(line)[0]) for line in lines]  # each line's link as it opens ("" for none)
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
        url = certification_url(row.url)
        address = web_link(url) if url else ""
        own: set[str] = set()
        if len(rows) > 1:  # a list: the link of the row's own line, or a link alone on the line under it
            for index, line in enumerate(lines):
                if _letters(name) in _letters(line):
                    own.add(shown_links[index])
                    if index + 1 < len(lines) and not take_link(lines[index + 1])[1].strip():
                        own.add(shown_links[index + 1])
        else:  # one certificate: a link it prints, or one that names one credential
            own = {link for line, link in zip(lines, shown_links)
                   if link and (_link_alone(line) or _CHECK_LABEL.search(line) or _one_credential(link))}
        if not address or address not in own - {""} or address in links:
            url = ""
        if url:
            links.add(address)
        kept.append(Certification(name=name, issuer=issuer, year=dates[0], expires=dates[1], url=url))
    return _tidied(kept, names)


def _with_links(rows: list[Certification], rules: list[Certification]) -> None:
    """The model's rows (changed in place), each without a link given the link the rules read for the same
    certification in the same file (same_certification; the one row of a certificate when both read one), each link
    once: the model is asked to leave links out, and the box shows the link a file prints."""
    used = {web_link(row.url) for row in rows if row.url}
    for row in rows:
        if row.url:
            continue
        same = [rule for rule in rules if rule.url and web_link(rule.url) not in used
                and (same_certification(rule.name, row.name) or len(rows) == len(rules) == 1)]
        if same:
            row.url = same[0].url
            used.add(web_link(row.url))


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
                     user_id: int | None, person: str, reading: asyncio.Lock) -> FileRead:
    read = FileRead(name)
    if data is None:
        read.problem = MANY_NOTE
        return read
    try:
        async with reading:  # one file's text at a time, as a resume upload reads one: a crafted file can take 200 MB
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
            if any(not row.url for row in read.rows):  # the model is asked to leave links out: the rules add them
                _with_links(read.rows, await asyncio.to_thread(read_certificate_text, text, person))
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
                       user_id: int | None, person: str, reading: asyncio.Lock) -> FileRead:
    """One file's reading: a file that breaks it gets a note, and the others are still read."""
    try:
        return await _read_file(router, db, name, data, model_id, user_id=user_id, person=person, reading=reading)
    except Exception:  # one bad file never stops the others
        log.exception("A certificate file could not be read")
        return FileRead(name, problem=BROKEN_NOTE)


def box_line(cert: Certification) -> str:
    """A certification as the box writes a saved one (profile.html asText): 'Name | Issuer | Mar 2024 - Mar 2027',
    'Name | Issuer | Mar 2024', 'Name | Expires Mar 2027', and its link last ('Name | Issuer | Mar 2024 |
    https://www.credly.com/badges/...'). Save certifications reads it back as the same row."""
    dates = f"{cert.year} - {cert.expires}" if cert.year and cert.expires else cert.year or (
        f"Expires {cert.expires}" if cert.expires else "")
    return " | ".join(part for part in (cert.name, cert.issuer, dates, cert.url) if part)


def _count(number: int, word: str) -> str:
    return f"{number} {word}{'' if number == 1 else 's'}"


def _summary(found: int, added: int, files: int, linked: int = 0) -> str:
    """The status line under the box: 'Read 3 certifications from 3 files. Check them, then click Save
    certifications.', and the links added to lines already in the box: 'Read 2 certifications from 1 file. Added 2
    links to lines already in the box. Check them, then click Save certifications.'"""
    if not found:
        return "No certification was read. The notes below say why."
    read = f"Read {_count(found, 'certification')} from {_count(files, 'file')}."
    if not added and not linked:
        return f"{read} {'It is' if found == 1 else 'They are'} already in the box."
    already = found - added - linked
    more = f" {already} {'was' if already == 1 else 'were'} already in the box." if already else ""
    links = (f" Added {_count(linked, 'link')} to {'a line' if linked == 1 else 'lines'} already in the box."
             if linked else "")
    return f"{read}{more}{links} Check them, then click Save certifications."


def _lone_lines(box_lines: list[str]) -> tuple[_Seen, list[str]]:
    """The box's lines that each read alone as one certification without a link, as typed (a table's row is none),
    and their certifications' names, found as _Seen finds one: the line of a certification the box holds without its
    link, to add the link a file gives at its end. A line with a link Save refuses is none: that link is fixed or
    removed first, as Save's note says (with another after it, Save would keep the refused one as the issuer)."""
    names, lines = _Seen(), []
    for line in box_lines:
        refused: list[str] = []
        read = [] if "\t" in line else read_certification_list(line, refused)
        if len(read) == 1 and not read[0].url and not refused:
            names.add(read[0].name)
            lines.append(line)
    return names, lines


@keeps_settings
async def read_certificate_files(router: Router, db: Database, files: list[tuple[str, bytes | None]], box_text: str,
                                 model_id: str | None, *, user_id: int | None = None, person: str = "",
                                 admin: bool = False) -> dict:
    """Read uploaded certificate files together (one model call for each, all at once; the files' texts are taken out
    one at a time, as a resume upload reads one), for the Certifications box: `files` are (name, content), None for one
    not read (past MAX_CERTIFICATE_FILES); `model_id` is the Base-resume reader's model (None: the rules). Returns the
    lines to add to the box (one already in `box_text`, or in an earlier file, is not added again), their rows, the
    links for lines the box holds without one ({the line as typed, the link the file gives}: the page adds each at the
    end of its line, so uploading the same file again adds the links an earlier upload left out), a note for each file
    that gave none (plain words; the admin also reads why the rules read one instead of the model), the status line,
    and the reader ('' for a user: no model is named to them). Nothing is saved."""
    reading = asyncio.Lock()
    reads = await asyncio.gather(*(_read_safely(router, db, name, data, model_id, user_id=user_id, person=person,
                                                reading=reading) for name, data in files))
    box_lines = box_text[:MAX_BOX_CHARS].replace("\r", "").splitlines()[:MAX_BOX_LINES]
    in_box = await asyncio.to_thread(read_certification_list, "\n".join(box_lines))
    existing = _Seen(in_box)
    seen = _Seen()
    found: list[Certification] = []
    added: list[Certification] = []
    notes: list[str] = []
    filled: dict[str, str] = {}  # a box line without a link -> the link a file gives its certification
    lone: tuple[_Seen, list[str]] | None = None  # the box lines without a link (_lone_lines), once one is needed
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
            held = existing.first(cert.name)
            if held is None:
                added.append(cert)
                new += 1
            elif cert.url and not in_box[held].url:  # in the box without its link (also none on the line under it)
                if lone is None:
                    lone = await asyncio.to_thread(_lone_lines, box_lines)
                at = lone[0].first(cert.name)  # that certification's own line, never another's of its abbreviation
                if at is not None and lone[1][at] not in filled and _letters(lone[0].names[at]) == _letters(
                        in_box[held].name):
                    filled[lone[1][at]] = cert.url
                    new += 1
        if not new:
            notes.append(f"{read.name}: {ALREADY_NOTE}")
    return {
        "lines": [box_line(cert) for cert in added],
        "links": [{"line": line, "url": url} for line, url in filled.items()],
        "certifications": [cert.model_dump() for cert in added],
        "found": len(found),
        "notes": notes,
        "summary": _summary(len(found), len(added), with_rows, len(filled)),
        "method": (f"model:{model_id}" if model_id else "rules") if admin else "",
    }
