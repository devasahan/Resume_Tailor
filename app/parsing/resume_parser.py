"""Uploaded base resume (PDF / DOCX / TXT) -> text -> Profile.

A model does the extraction when one is chosen (the resume text IS sent to that provider). If none is
chosen, or the model fails or the daily cost cap is reached, the rule-based parser runs instead. An
upload is saved as read; the Profile page lists it with warnings, and a bad read is fixed by deleting
it and uploading again (or choosing another reader in Settings). Certificate files uploaded for the
Certifications box are read the same way, by app/parsing/certificates.py with the helpers here.

A word that stands for the web address it links to ('LinkedIn', 'Portfolio', a certification's 'Verify', as the app's
own files and the owner's resume print them) is read as that address (linked_page, linked_text): the text names no
address, so the readers find it there. A linked word of a sentence ('on GitHub, now used by 12 teams') stays a word.
"""
from __future__ import annotations

import io
import re
import zipfile
from bisect import bisect_left, bisect_right
from collections.abc import Callable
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


MAX_PAGE_LINKS = 200  # web links of one PDF page looked at: a resume's page has a few; a crafted one is read as text
MAX_WORD_HEIGHT = 72.0  # points: a link taller than this is over more than a word's line
MAX_WORD_LETTERS = 24  # letters under a link: more than any of LINK_WORDS has ('credential:' has 11)
SIDE_LETTERS = 64  # letters read on each side of a link word (_beside): the word or mark next to it, an email too


def linked_page(page):
    """A pdfplumber page whose words that stand for a web link (word_link: 'LinkedIn', 'Verify'; an item of its line,
    never a word of a sentence: _item_word) read as the address each opens: the letters under the link (by their
    middles) become one piece of text, the address, where the word was, so the words and gaps around it read as
    before. The page itself when it has none, or when its links cannot be read. Only a link of a word's height is
    looked at, only the letters in its band of the page and under it (found by their middles in order), none over
    more letters than a link word has (MAX_WORD_LETTERS), and only the letters next to a word to see what is beside it
    (_beside), so a page of many links and letters takes little longer to read than its text."""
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
    for link in links:
        spans = [(band, bisect_left(middles[band], link["x0"]), bisect_right(middles[band], link["x1"]))
                 for band in range(int(link["top"]), int(link["bottom"]) + 1) if band in bands]
        if sum(stop - start for _band, start, stop in spans) > MAX_WORD_LETTERS:
            continue  # over more letters than a link word has: they are read as they are
        under = [char for band, start, stop in spans for char in bands[band][start:stop]
                 if id(char) not in dropped and link["top"] <= (char["top"] + char["bottom"]) / 2 <= link["bottom"]]
        under.sort(key=lambda char: char["x0"])
        address = word_link("".join(char["text"] for char in under), link["uri"]) if under else ""
        if address and not _item_word(*_beside(bands, middles, under, dropped)):
            address = ""  # a word of a sentence ('the team website'): read as written
        if address:
            under[0]["text"], under[0]["x1"] = address, max(char["x1"] for char in under)
            dropped |= {id(char) for char in under[1:]}
    return page.filter(lambda obj: id(obj) not in dropped) if dropped else page


def _beside(bands: dict[int, list], middles: dict[int, list], under: list, dropped: set[int]) -> tuple[str, str]:
    """(the text before a link word's letters on its line, the text after them), as _ends_item reads it: the letters
    of its band in order, a gap wider than half the font's size read as two spaces. Only the SIDE_LETTERS letters
    nearest the word on each side are read (found by their middles: `middles`, as linked_page sorts each band), so a
    crafted line of many letters is read at once."""
    top, bottom = min(char["top"] for char in under), max(char["bottom"] for char in under)
    taken = {id(char) for char in under} | dropped
    near: list = []
    for band in range(int(top), int(bottom) + 1):
        if band in bands:
            start, stop = bisect_left(middles[band], under[0]["x0"]), bisect_right(middles[band], under[-1]["x1"])
            near += bands[band][max(0, start - SIDE_LETTERS):start] + bands[band][stop:stop + SIDE_LETTERS]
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

    left = [char for char in line if char["x1"] <= under[0]["x0"] + 0.5][-SIDE_LETTERS:]
    right = [char for char in line if char["x0"] >= under[-1]["x1"] - 0.5][:SIDE_LETTERS]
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


def pdf_text(data: bytes, *, page_text: Callable[[Any], str] | None = None, separator: str = "\n") -> str:
    """The text of a PDF's first MAX_PDF_PAGES pages, each page's after `separator`; ValueError when it cannot be read.
    `page_text` reads one page (pdfplumber's text when it is None). A word that stands for its link is read as the
    address (linked_page)."""
    read = page_text or (lambda page: page.extract_text() or "")
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return separator.join(read(linked_page(page)) for page in pdf.pages[:MAX_PDF_PAGES])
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
