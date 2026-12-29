"""Read the look of an uploaded resume (Item 20): its fonts, sizes, margins, line spacing, heading style, bullet symbol,
colours, and its section headings' words and order, as a SourceDesign saved on the profile (Profile.design). A Plan B
run prints in it (FitStyle.layout 5, app/render/pdf.py own_sheet).

The uploaded file is not kept, so its look is read once, at upload (app/main.py api_upload_resume), from its bytes:
- a PDF with pdfplumber: the body size is the size most letters have, the name the largest text at the top, the
  headings the lines the rules reader takes for section headings (parsing/heuristic.py section_heading), a heading's
  line a thin line or box just under it, the margins the text's outer edges, the line spacing the usual distance
  between two body lines;
- a Word file with python-docx: each run's own font, size, bold, capitals and colour, else its paragraph style's
  (and the styles that style is based on), else the document's defaults (and the theme's fonts); a heading's bottom
  border; the section's margins; the line spacing; the alignment; and the bullet of its numbering (lvlText).
A text file, or a file whose look cannot be read, gives None: the run then prints the app's own design. Reading never
fails an upload: any error is logged and gives None. The values are kept within safe bounds by SourceDesign.
"""
from __future__ import annotations

import io
import logging
import re
import statistics
from collections import Counter
from itertools import pairwise

from docx.oxml.ns import qn

from ..render.design_fonts import clean_font_name, font_style, look_alike, word_line
from ..schemas import LIST_MARK, DesignSection, SourceDesign
from .heuristic import DATE_RANGE_RE, POINT_RE, section_heading
from .resume_parser import MAX_PDF_PAGES, file_kind, open_docx

log = logging.getLogger("app.design")

# A heading the rules reader does not take for one, but a design reader may: 'Professional Summary', 'Key Skills'
_SUMMARY = re.compile(r"^(?:professional\s+|career\s+|executive\s+|personal\s+)?(?:summary|profile|objective|about"
                      r"(?:\s+me)?)$", re.IGNORECASE)
_SKILLS = re.compile(r"^(?:technical\s+|key\s+|core\s+|professional\s+)?(?:skills|competencies|expertise)"
                     r"(?:\s*(?:&|and)\s*\w+)?$", re.IGNORECASE)
_KINDS = {"experience": "experience", "education": "education", "education_and_certifications": "education",
          "certifications": "certifications", "certifications_and_more": "certifications"}
# Word's bullets in its symbol fonts (Symbol, Wingdings), as the characters they draw. A Word file keeps such a mark
# as a private character (U+F0A7), or as the plain character under it (U+00A7, a section sign) with the symbol font
# named on its level; a PDF made by Word keeps the private character
_SYMBOL_BULLETS = {"\uf0b7": "\u2022", "\uf0a7": "\u25aa", "\uf06e": "\u25a0", "\uf0d8": "\u27a2", "\uf076": "\u2756",
                   "\uf0fc": "\u2713", "\uf0a8": "\u25a1", "\uf0e0": "\u27a4", "\uf0d7": "\u25b8"}
_SYMBOL_FONTS = ("symbol", "wingdings")
# Characters a bullet line starts with
BULLET_MARKS = frozenset("\u2022\u00b7\u25aa\u25ab\u25e6\u2023\u25cf\u25cb\u25a0\u25a1\u25c6\u25c7\u2666\u2756"
                         "\u27a2\u27a4\u25ba\u25b8\u2713\u2714-\u2013\u2014*>") | frozenset(_SYMBOL_BULLETS)
MAX_PARAGRAPHS = 400  # Word paragraphs looked at: a resume has far fewer


def section_kind(text: str) -> str | None:
    """What a heading line holds (schemas.SECTION_KINDS), or None for a line that is no heading of one of them. A
    heading set with wide letter spacing ('E X P E R I E N C E') is read without its spaces."""
    words = " ".join(text.split()).strip(" :")
    if " " in words and all(len(token) == 1 for token in words.split()):
        words = words.replace(" ", "")
    if not words or len(words) > 40:
        return None
    if _SUMMARY.match(words):
        return "summary"
    if _SKILLS.match(words):
        return "skills"
    found = section_heading(words)
    if found in _KINDS:
        return _KINDS[found]
    return None


def _sections(headings: list[str]) -> list[DesignSection]:
    """The headings in order, each kind once (its first heading)."""
    seen: dict[str, str] = {}
    for text in headings:
        kind = section_kind(text)
        if kind and kind not in seen:
            seen[kind] = " ".join(text.split()).strip(" :")
    return [DesignSection(kind=kind, text=text) for kind, text in seen.items()]  # type: ignore[arg-type]


def read_design(data: bytes, filename: str) -> SourceDesign | None:
    """The uploaded file's design, or None (a text file, or a look that cannot be read). Never raises."""
    try:
        kind = file_kind(filename)
        if kind == "docx":
            return _read_docx(data)
        if kind == "pdf":
            return _read_pdf(data)
    except Exception:  # an odd file never fails the upload: the run prints the app's own design
        log.warning("Could not read the design of %s", filename, exc_info=True)
    return None


# ---------------------------------------------------------------------- PDF
def _hex(color, space=None) -> str | None:
    """A pdfplumber colour (gray, RGB or CMYK, 0..1) as '#RRGGBB'; black for none. `space` is its colour space as
    pdfplumber names it (a letter's 'ncs'), when known: a spot colour ('Separation', 'DeviceN') is read as a gray as
    dark as its tint; any other space ('Indexed', 'Lab', 'Pattern'), or a value that is no number, gives None (not
    known: the caller takes the body's colour, or black)."""
    if color is None:
        return "#000000"
    values = list(color) if isinstance(color, list | tuple) else [color]
    if not values or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in values):
        return None
    values = [float(v) for v in values]
    name = str(space or "")
    if name in ("Separation", "DeviceN"):
        values = [1.0 - values[0]] if len(values) == 1 else []
    elif name and name not in ("DeviceGray", "DeviceRGB", "DeviceCMYK") and "ICC" not in name:
        return None
    if len(values) == 1:
        values *= 3
    elif len(values) == 4:
        c, m, y, k = values
        values = [(1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k)]
    elif len(values) != 3:
        return None
    return "#" + "".join(f"{round(min(1.0, max(0.0, v)) * 255):02X}" for v in values)


def _half(size: float) -> float:
    return round(size * 2) / 2


def _most(values) -> object:
    """The most common value, None left out; None for none."""
    counted = Counter(value for value in values if value is not None)
    return counted.most_common(1)[0][0] if counted else None


def _line_size(line: dict) -> float:
    return _most(_half(c["size"]) for c in line["chars"] if not c["text"].isspace()) or 0.0


def _read_pdf(data: bytes) -> SourceDesign | None:
    import pdfplumber

    with pdfplumber.open(io.BytesIO(data)) as document:
        pages = []
        for page in document.pages[:MAX_PDF_PAGES]:
            lines = [line for line in page.extract_text_lines(return_chars=True, strip=True) if line["text"].strip()]
            pages.append((page, lines, list(page.lines) + [r for r in page.rects if r["height"] <= 3]))
        if not pages or not pages[0][1]:
            return None
        letters = [c for _page, lines, _rules in pages for line in lines for c in line["chars"]
                   if not c["text"].isspace()]
        size = _most(_half(c["size"]) for c in letters)
        body_letters = [c for c in letters if _half(c["size"]) == size]
        font_name = _most(c["fontname"] for c in body_letters)
        body_color = _most(_hex(c.get("non_stroking_color"), c.get("ncs")) for c in body_letters) or "#000000"
        first, lines, _rules = pages[0]
        width, height = first.width, first.height
        left = min(line["x0"] for _p, page_lines, _r in pages for line in page_lines)
        right = max(line["x1"] for _p, page_lines, _r in pages for line in page_lines)
        top = min(line["top"] for line in lines)

        top_lines = [line for line in lines if line["top"] < 0.3 * height]
        name = max(top_lines or lines[:1], key=_line_size)
        name_chars = [c for c in name["chars"] if not c["text"].isspace()]
        name_font = _most(c["fontname"] for c in name_chars)
        middle = (name["x0"] + name["x1"]) / 2

        headings = [(index, page_lines, rule_list, line) for _p, page_lines, rule_list in pages
                    for index, line in enumerate(page_lines) if section_kind(line["text"])]
        values: dict = {}
        if headings:
            _index, _page_lines, _rules, heading = headings[0]
            chars = [c for c in heading["chars"] if not c["text"].isspace()]
            heading_font = _most(c["fontname"] for c in chars)
            values.update(heading_font=clean_font_name(heading_font), heading_size=_line_size(heading),
                          heading_bold=font_style(heading_font)[0],
                          heading_caps=all(h[3]["text"].isupper() for h in headings),
                          heading_color=_most(_hex(c.get("non_stroking_color"), c.get("ncs")) for c in chars)
                          or body_color)
            under = _rule_under(headings)
            if under:
                values.update(heading_rule=True, rule_width=under[0], rule_color=under[1])
            values.update(_heading_gaps(headings, size, under is not None))

        spacing = _line_spacing(pages, size)
        bullet = _bullet(pages, left)
        dated = [line for _p, page_lines, _r in pages for line in page_lines
                 if line["x1"] >= right - 2 and (DATE_RANGE_RE.search(line["text"]) or
                                                 POINT_RE.search(line["text"][-12:]))]
        date_color = _most(_hex(line["chars"][-1].get("non_stroking_color"), line["chars"][-1].get("ncs"))
                           for line in dated)
        name_color = _most(_hex(c.get("non_stroking_color"), c.get("ncs")) for c in name_chars)
        return SourceDesign(
            source="pdf", font=clean_font_name(font_name), family=look_alike(font_name), size=size,
            name_font=clean_font_name(name_font), name_size=_line_size(name), name_bold=font_style(name_font)[0],
            name_caps=name["text"].isupper(), name_centered=abs(middle - width / 2) < 0.05 * width
            and name["x0"] > left + 10, name_color=name_color or body_color,
            body_color=body_color, date_color=date_color or body_color, margin_in=left / 72, top_in=top / 72,
            line_spacing=spacing or 1.2, bullet=bullet[0] if bullet else "\u2022",
            bullet_indent=bullet[1] if bullet else 14.0, dates_right=bool(dated),
            sections=_sections([h[3]["text"] for h in headings]), **values)


def _rule_under(headings: list) -> tuple[float, str] | None:
    """(width, colour) of the lines under the headings, when most headings have one just under them."""
    found = []
    for _index, _lines, rules, heading in headings:
        reach = heading["bottom"] + 1.2 * (heading["bottom"] - heading["top"]) + 4
        for rule in rules:
            if heading["bottom"] - 2 <= rule["top"] <= reach and rule["x1"] - rule["x0"] >= 4 * (
                    heading["x1"] - heading["x0"]) / 3:
                if rule.get("object_type") == "rect":
                    found.append((rule["height"] or 0.75, _hex(rule.get("non_stroking_color"))))
                else:
                    found.append((rule.get("linewidth") or 0.75, _hex(rule.get("stroking_color"))))
                break
    if len(found) * 2 < len(headings) or not found:
        return None
    return (round(statistics.median(width for width, _color in found), 2),
            _most(color for _w, color in found) or "#000000")


def _heading_gaps(headings: list, size: float, ruled: bool) -> dict:
    """The space above a heading (from the line before it) and under it (to the line after it), in points, as the
    file shows them: the median over the headings, less the room the lines themselves take."""
    before, after = [], []
    for index, lines, _rules, heading in headings:
        if index > 0:
            before.append(heading["top"] - lines[index - 1]["bottom"] - 0.2 * size)
        if index + 1 < len(lines):
            after.append(lines[index + 1]["top"] - heading["bottom"] - (2.0 if ruled else 0.0) - 0.2 * size)
    gaps = {}
    if before:
        gaps["heading_before"] = max(0.0, statistics.median(before))
    if after:
        gaps["heading_after"] = max(0.0, statistics.median(after))
    return gaps


def _line_spacing(pages: list, size: float) -> float | None:
    """The usual distance from one body line to the next, as a multiple of the body size."""
    gaps = []
    for _page, lines, _rules in pages:
        body = [line for line in lines if _line_size(line) == size]
        for above, below in pairwise(body):
            gap = below["top"] - above["top"]
            if 0.9 * size <= gap <= 2.0 * size:
                gaps.append(gap)
    return round(statistics.median(gaps) / size, 3) if gaps else None


def _bullet(pages: list, left: float) -> tuple[str, float] | None:
    """The most common bullet mark at the start of a line and where its text starts (points from the left margin)."""
    found = []
    for _page, lines, _rules in pages:
        for line in lines:
            chars = [c for c in line["chars"] if not c["text"].isspace()]
            if len(chars) > 2 and chars[0]["text"] in BULLET_MARKS and chars[1]["x0"] - chars[0]["x1"] > 1:
                mark = chars[0]["text"]
                found.append((_SYMBOL_BULLETS.get(mark, mark), round(chars[1]["x0"] - left)))
    if not found:
        return None
    mark = _most(mark for mark, _x in found)
    return mark, float(_most(x for m, x in found if m == mark))


# ---------------------------------------------------------------------- Word
class _Word:
    """A Word file's styles and numbering, to find what a run or a paragraph shows when it does not say itself."""

    def __init__(self, document):
        self.document = document
        styles = document.styles.element
        self.run_defaults = styles.find(f"{qn('w:docDefaults')}/{qn('w:rPrDefault')}/{qn('w:rPr')}")
        self.paragraph_defaults = styles.find(f"{qn('w:docDefaults')}/{qn('w:pPrDefault')}/{qn('w:pPr')}")
        self.theme = self._theme_fonts()

    def _theme_fonts(self) -> dict[str, str]:
        """The theme's body ('minor') and heading ('major') fonts: Calibri and Calibri Light in Word 2013-2019."""
        fonts: dict[str, str] = {}
        try:
            from lxml import etree

            for part in self.document.part.package.parts:
                if str(part.partname).startswith("/word/theme/"):
                    root = etree.fromstring(part.blob)
                    space = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
                    for kind in ("minor", "major"):
                        latin = root.find(f".//a:{kind}Font/a:latin", space)
                        if latin is not None:
                            fonts[kind] = latin.get("typeface", "")
                    break
        except Exception:  # no theme: the defaults' own fonts
            log.debug("No theme fonts", exc_info=True)
        return fonts

    def _chain(self, paragraph):
        """The paragraph's style and the styles it is based on, nearest first."""
        style = paragraph.style
        seen = 0
        while style is not None and seen < 20:
            yield style
            style, seen = style.base_style, seen + 1

    def _font_of(self, rpr) -> str | None:
        """The font a run's properties name: the theme's font when they name one (Word then ignores the ascii and
        hAnsi names, which may be stale), else the ascii or hAnsi name."""
        fonts = None if rpr is None else rpr.find(qn("w:rFonts"))
        if fonts is None:
            return None
        theme = fonts.get(qn("w:asciiTheme")) or fonts.get(qn("w:hAnsiTheme")) or ""
        themed = self.theme.get("major" if theme.startswith("major") else "minor") if theme else None
        return themed or fonts.get(qn("w:ascii")) or fonts.get(qn("w:hAnsi")) or None

    def run_value(self, run, paragraph, read):
        """`read(rPr)` on the run, then its character style, then the paragraph's styles, then the defaults: the first
        that says."""
        places = [run._r.rPr]
        if run.style is not None and run.style.element.rPr is not None:
            places.append(run.style.element.rPr)
        places += [style.element.rPr for style in self._chain(paragraph)]
        places.append(self.run_defaults)
        for rpr in places:
            if rpr is not None:
                value = read(rpr)
                if value is not None:
                    return value
        return None

    def font(self, run, paragraph) -> str:
        return self.run_value(run, paragraph, self._font_of) or self.theme.get("minor") or "Calibri"

    def size(self, run, paragraph) -> float:
        def read(rpr):
            found = rpr.find(qn("w:sz"))
            return int(found.get(qn("w:val"))) / 2 if found is not None and found.get(qn("w:val")) else None

        return self.run_value(run, paragraph, read) or 10.0

    def flag(self, run, paragraph, tag: str) -> bool:
        def read(rpr):
            found = rpr.find(qn(tag))
            if found is None:
                return None
            return found.get(qn("w:val"), "true") not in ("0", "false", "off")

        return bool(self.run_value(run, paragraph, read))

    def color(self, run, paragraph) -> str:
        def read(rpr):
            found = rpr.find(qn("w:color"))
            value = None if found is None else found.get(qn("w:val"))
            return None if not value or value == "auto" else "#" + value

        return self.run_value(run, paragraph, read) or "#000000"

    def paragraph_value(self, paragraph, read):
        """`read(pPr)` on the paragraph, then its styles, then the defaults."""
        places = [paragraph._p.pPr] + [style.element.pPr for style in self._chain(paragraph)]
        places.append(self.paragraph_defaults)
        for ppr in places:
            if ppr is not None:
                value = read(ppr)
                if value is not None:
                    return value
        return None

    def bottom_border(self, paragraph) -> tuple[float, str] | None:
        def read(ppr):
            bottom = ppr.find(f"{qn('w:pBdr')}/{qn('w:bottom')}")
            if bottom is None or bottom.get(qn("w:val"), "none") in ("none", "nil"):
                return None
            color = bottom.get(qn("w:color"), "auto")
            return int(bottom.get(qn("w:sz"), "4")) / 8, "#000000" if color == "auto" else "#" + color

        return self.paragraph_value(paragraph, read)

    def spacing(self, paragraph, key: str) -> float | None:
        """The space before or after (`key` 'w:before' or 'w:after') in points."""
        def read(ppr):
            found = ppr.find(qn("w:spacing"))
            value = None if found is None else found.get(qn(key))
            return int(value) / 20 if value is not None else None

        return self.paragraph_value(paragraph, read)

    def line(self, paragraph, size: float, family: str) -> float:
        """The line height as a multiple of the size: Word's 'single' is the font's own line (word_line)."""
        def read(ppr):
            found = ppr.find(qn("w:spacing"))
            value = None if found is None else found.get(qn("w:line"))
            return None if value is None else (int(value), found.get(qn("w:lineRule"), "auto"))

        found = self.paragraph_value(paragraph, read)
        if found is None:
            return word_line(family)
        value, rule = found
        if rule == "auto":
            return value / 240 * word_line(family)
        return value / 20 / size  # an exact or least height, in twentieths of a point

    def centred(self, paragraph) -> bool:
        def read(ppr):
            found = ppr.find(qn("w:jc"))
            return None if found is None else found.get(qn("w:val"))

        return self.paragraph_value(paragraph, read) == "center"

    def numbering(self, paragraph) -> tuple[str, float | None] | None:
        """The bullet its numbering prints, and where its text starts (points), for a list paragraph."""
        def read(ppr):
            found = ppr.find(qn("w:numPr"))
            if found is None:
                return None
            num = found.find(qn("w:numId"))
            level = found.find(qn("w:ilvl"))
            return (num.get(qn("w:val")) if num is not None else None,
                    level.get(qn("w:val")) if level is not None else "0")

        found = self.paragraph_value(paragraph, read)
        if not found or not found[0] or found[0] == "0":
            return None
        try:
            numbering = self.document.part.numbering_part.element
        except Exception:  # noqa: BLE001  a file without a numbering part: no bullet of its own
            return None
        num = next((n for n in numbering.findall(qn("w:num")) if n.get(qn("w:numId")) == found[0]), None)
        abstract_id = None if num is None else num.find(qn("w:abstractNumId"))
        if abstract_id is None:
            return None
        abstract = next((a for a in numbering.findall(qn("w:abstractNum"))
                         if a.get(qn("w:abstractNumId")) == abstract_id.get(qn("w:val"))), None)
        level = None if abstract is None else next(
            (lvl for lvl in abstract.findall(qn("w:lvl")) if lvl.get(qn("w:ilvl")) == found[1]), None)
        if level is None:
            return None
        kind = level.find(qn("w:numFmt"))
        if kind is not None and kind.get(qn("w:val")) != "bullet":
            return None
        text = level.find(qn("w:lvlText"))
        mark = (text.get(qn("w:val")) or "") if text is not None else ""
        fonts = level.find(f"{qn('w:rPr')}/{qn('w:rFonts')}")
        symbol = "" if fonts is None else fonts.get(qn("w:ascii")) or fonts.get(qn("w:hAnsi")) or ""
        if len(mark) == 1 and ord(mark) < 0x100 and symbol.lower() in _SYMBOL_FONTS:
            mark = chr(0xF000 + ord(mark))  # the symbol font's character: '\u00a7' in Wingdings is its square
        mark = _SYMBOL_BULLETS.get(mark, mark)
        if mark == "o":  # Courier New's small letter o: a hollow circle
            mark = "\u25e6"
        indent = level.find(f"{qn('w:pPr')}/{qn('w:ind')}")
        left = indent.get(qn("w:left")) or indent.get(qn("w:start")) if indent is not None else None
        return mark, int(left) / 20 if left else None


def _read_docx(data: bytes) -> SourceDesign | None:
    document = open_docx(data)
    word = _Word(document)
    paragraphs = [p for p in document.paragraphs[:MAX_PARAGRAPHS] if p.text.strip()]
    if not paragraphs:
        return None

    def runs_of(paragraph):
        return [run for run in paragraph.runs if run.text.strip()]

    def first_run(paragraph):
        found = runs_of(paragraph)
        return found[0] if found else None

    sized = [(word.size(first_run(p), p), index) for index, p in enumerate(paragraphs[:3]) if first_run(p)]
    name_index = max(sized, key=lambda pair: (pair[0], -pair[1]))[1] if sized else 0
    name = paragraphs[name_index]
    headings = [p for p in paragraphs if section_kind(p.text) and p is not name]
    others = [p for p in paragraphs if p is not name and p not in headings]
    letters: Counter = Counter()
    colors: Counter = Counter()
    for paragraph in others:
        for run in runs_of(paragraph):
            letters[(word.font(run, paragraph), word.size(run, paragraph))] += len(run.text)
            colors[word.color(run, paragraph)] += len(run.text)
    if not letters:
        return None
    (font, size), _count = letters.most_common(1)[0]
    family = look_alike(font)
    body = max(others, key=lambda p: len(p.text)) if others else name
    values: dict = {}
    if headings:
        heading = headings[0]
        run = first_run(heading)
        values.update(heading_font=word.font(run, heading), heading_size=word.size(run, heading),
                      heading_bold=word.flag(run, heading, "w:b"),
                      heading_caps=all(h.text.isupper() or word.flag(first_run(h), h, "w:caps") for h in headings),
                      heading_color=word.color(run, heading))
        ruled = [word.bottom_border(h) for h in headings]
        if sum(1 for rule in ruled if rule) * 2 >= len(headings):
            width, color = next(rule for rule in ruled if rule)
            values.update(heading_rule=True, rule_width=width, rule_color=color)
        before = [word.spacing(h, "w:before") for h in headings]
        after = [word.spacing(h, "w:after") for h in headings]
        values.update(heading_before=statistics.median(v or 0.0 for v in before),
                      heading_after=statistics.median(v or 0.0 for v in after))
    bullets, typed = [], []
    for paragraph in others:
        found = word.numbering(paragraph)
        if found and found[0]:
            bullets.append(found)
        elif LIST_MARK.match(paragraph.text.strip()) and paragraph.text.strip()[0] in BULLET_MARKS:
            typed.append(paragraph.text.strip()[0])
    mark = _most(m for m, _indent in bullets) or _most(typed)
    indent = _most(i for m, i in bullets if m == mark and i) if bullets else None
    dated = [p for p in others if "\t" in p.text and (DATE_RANGE_RE.search(p.text.rsplit("\t", 1)[-1])
                                                       or POINT_RE.search(p.text.rsplit("\t", 1)[-1]))]
    date_color = None
    if dated:
        last = runs_of(dated[0])[-1]
        date_color = word.color(last, dated[0])
    section = document.sections[0]
    name_run = first_run(name)
    body_color = colors.most_common(1)[0][0]
    return SourceDesign(
        source="docx", font=font, family=family, size=size,
        name_font=word.font(name_run, name) if name_run else "",
        name_size=word.size(name_run, name) if name_run else 20,
        name_bold=bool(name_run) and word.flag(name_run, name, "w:b"),
        name_caps=name.text.isupper() or (bool(name_run) and word.flag(name_run, name, "w:caps")),
        name_centered=word.centred(name), name_color=word.color(name_run, name) if name_run else "#000000",
        body_color=body_color, date_color=date_color or body_color,
        margin_in=(section.left_margin.inches if section.left_margin is not None else 1.0),
        top_in=(section.top_margin.inches if section.top_margin is not None else 1.0),
        line_spacing=word.line(body, size, family), bullet=mark or "\u2022", bullet_indent=indent or 18.0,
        dates_right=bool(dated), sections=_sections([h.text for h in headings]), **values)
