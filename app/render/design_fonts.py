"""The bundled look-alike of each font a resume may be set in (Plan B's own design, FitStyle.layout 5).

A PDF can draw only the fonts the app bundles (app/render/fonts): the fonts inside an uploaded PDF are cut-down copies
that cannot draw new words, and a Word file only names its fonts. So each font is drawn in a free font with the same
letter widths, or one close to it: Calibri in Carlito, Cambria in Caladea, Arial, Helvetica and Aptos in Arimo, Times
in Tinos, Georgia in Gelasio, any Garamond in EB Garamond, and Inter, Lato, Roboto and Open Sans in themselves. The
fonts of a LaTeX resume (Computer Modern 'CMR10', 'NimbusRomNo9L', 'TeXGyreTermes', Libertine) are drawn in Tinos, and
its sans fonts ('NimbusSanL', 'TeXGyreHeros') in Arimo. Any other font is drawn in Tinos when its name reads as a serif
font, else in Arimo. The Word file names the real font, except a LaTeX font, which Word does not have: it names Times
New Roman or Arial instead (word_font).

Each bundled family has four styles (Regular, Bold, Italic, Bold Italic). EB Garamond and Inter were bundled before for
the other designs: EB Garamond has no Bold Italic and Inter no italic, so those styles fall back to the nearest one
(app/render/pdf.py own_weight).
"""
from __future__ import annotations

import re
from functools import cache
from pathlib import Path

from fontTools.ttLib import TTFont

FONT_DIR = Path(__file__).parent / "fonts"
STYLES = ("Regular", "Bold", "Italic", "BoldItalic")
# The families bundled for the own design, by the name people know them by: the file stem of each style
BUNDLED = {
    "Carlito": "Carlito", "Caladea": "Caladea", "Arimo": "Arimo", "Tinos": "Tinos", "Gelasio": "Gelasio",
    "Lato": "Lato", "Roboto": "Roboto", "Open Sans": "OpenSans",
}
GARAMOND, INTER = "EB Garamond", "Inter"  # bundled for the other designs, with their own styles
FAMILIES = (*BUNDLED, GARAMOND, INTER)

# A source font name (in small letters, without spaces) and its look-alike, the first that the name starts with
_LOOK_ALIKES = (
    ("calibri", "Carlito"), ("carlito", "Carlito"), ("cambria", "Caladea"), ("caladea", "Caladea"),
    ("arial", "Arimo"), ("helvetica", "Arimo"), ("aptos", "Arimo"), ("arimo", "Arimo"), ("liberationsans", "Arimo"),
    ("times", "Tinos"), ("tinos", "Tinos"), ("liberationserif", "Tinos"), ("georgia", "Gelasio"),
    ("gelasio", "Gelasio"), ("inter", "Inter"), ("lato", "Lato"), ("roboto", "Roboto"), ("opensans", "Open Sans"),
)
# Words in a font's name that say it is a serif font ('Book Antiqua', 'Palatino Linotype', 'Source Serif Pro')
_SERIF = re.compile(r"serif|roman|book|antiqua|palatino|baskerville|bodoni|caslon|century|charter|cochin|constantia|"
                    r"didot|garamond|goudy|merriweather|minion|playfair|lora|crimson|cambo|georgia|sabon|bembo|"
                    r"perpetua|rockwell|times|cambria|bell\s*mt|elephant|calisto", re.IGNORECASE)
_SANS = re.compile(r"sans|grotesk|gothic", re.IGNORECASE)
_SUBSET = re.compile(r"^[A-Z]{6}\+")  # 'ABCDEF+Calibri': the six letters a PDF puts before a cut-down font's name
# a style named after the family: 'Calibri-Bold', 'Calibri,Bold', 'ArialMT', 'Arial-BoldItalicMT', 'ArimoBold'
_STYLE_WORDS = r"(?:semi|demi|extra|ultra)?(?:bold|black|heavy|light|thin|medium)|italic|oblique|regular|normal"
_SUFFIX = re.compile(rf"(?:[-,_ ]+(?:{_STYLE_WORDS}|mt|ps|psmt)+|(?:{_STYLE_WORDS}|psmt|mt|ps))+$", re.IGNORECASE)
# 'CMBX12', 'SFBX1200': LaTeX's bold fonts say so only in their 'bx'
_BOLD = re.compile(r"bold|black|heavy|semibold|demibold|^(?:cm|sf)bx|bx\d", re.IGNORECASE)
# LaTeX's fonts (a name in small letters, without spaces): Computer Modern and its 'cm-super' copies, Latin Modern,
# the Times, Palatino, Bookman and Schoolbook copies, Libertine, Utopia, STIX; and the sans ones
_TEX_SERIF = re.compile(r"cm(?:r|bx|ti|sl|csc|b|u)\d|sf(?:rm|bx|ti|sl|cc)\d|lmroman|nimbusrom|"
                        r"texgyre(?:termes|pagella|bonum|schola)|linlibertine|libertinus|utopia|stix")
_TEX_SANS = re.compile(r"nimbussan|texgyreheros|lmsans|cmss\d|sfss\d")
_ITALIC = re.compile(r"italic|oblique", re.IGNORECASE)


def clean_font_name(name: str) -> str:
    """The font's family name as people know it: without a cut-down font's 'ABCDEF+' and without its style ('-Bold',
    ',Bold', 'MT', 'PS'), the words of a name written together split ('TimesNewRomanPSMT' -> 'Times New Roman',
    'OpenSans-Bold' -> 'Open Sans'). "" for no name."""
    base = _SUBSET.sub("", (name or "").strip())
    for _ in range(3):  # 'Arial-BoldItalicMT': the style's words one after another
        shorter = _SUFFIX.sub("", base).strip(" -,_")
        if not shorter or shorter == base:
            break
        base = shorter
    if " " not in base:  # 'TimesNewRoman', 'EBGaramond': split before each capital that starts a word
        base = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", base)
    return " ".join(base.replace("-", " ").replace("_", " ").split())


def font_style(name: str) -> tuple[bool, bool]:
    """(bold, italic) as a font's own name says ('Calibri-Bold', 'ArimoBoldItalic')."""
    style = _SUBSET.sub("", name or "")
    return bool(_BOLD.search(style)), bool(_ITALIC.search(style))


def look_alike(name: str) -> str:
    """The bundled family that draws a font of this name (a source name as a PDF or a Word file writes it): see the
    module's docstring. Arimo for no name."""
    clean = clean_font_name(name)
    key = clean.lower().replace(" ", "")
    if "garamond" in key:
        return GARAMOND
    if _TEX_SANS.match(key):
        return "Arimo"
    if _TEX_SERIF.match(key):
        return "Tinos"
    for start, family in _LOOK_ALIKES:
        if key.startswith(start):
            return family
    return "Tinos" if _SERIF.search(clean) and not _SANS.search(clean) else "Arimo"


def word_font(name: str) -> str:
    """The font the Word file names for a source font: the font itself, or for a LaTeX font, which Word does not
    have, the common font its look-alike copies (Times New Roman for Tinos, Arial for Arimo)."""
    key = clean_font_name(name).lower().replace(" ", "")
    if _TEX_SANS.match(key):
        return "Arial"
    if _TEX_SERIF.match(key):
        return "Times New Roman"
    return name


def style_file(family: str, bold: bool, italic: bool) -> str:
    """The file name of a style of one of the BUNDLED families ('Carlito-BoldItalic.ttf')."""
    style = ("Bold" if bold else "") + ("Italic" if italic else "")
    return f"{BUNDLED[family]}-{style or 'Regular'}.ttf"


# Word's single line of the real fonts the look-alikes copy, as a share of the size. The look-alikes have the same
# letter widths but not always the same line: Arimo's is 1.43 and Arial's 1.15, Gelasio's 1.66 and Georgia's 1.14
REAL_SINGLE = {"Carlito": 1.221, "Arimo": 1.149, "Tinos": 1.149, "Caladea": 1.172, "Gelasio": 1.136}


@cache
def word_line(family: str) -> float:
    """Word's single line spacing for a font, as a share of its size: the real font's for a look-alike (REAL_SINGLE:
    Calibri's 1.22 for Carlito, Arial's 1.15 for Arimo), else the bundled font's own: its Windows ascent and descent
    and its line gap, read from its Regular file."""
    if family in REAL_SINGLE:
        return REAL_SINGLE[family]
    files = {GARAMOND: "EBGaramond-Regular.ttf", INTER: "Inter-Regular.ttf"}
    path = FONT_DIR / (files.get(family) or style_file(family, False, False))
    font = TTFont(path, lazy=True)
    os2 = font["OS/2"]
    return (os2.usWinAscent + os2.usWinDescent + font["hhea"].lineGap) / font["head"].unitsPerEm


@cache
def characters(family: str) -> frozenset[int]:
    """The characters a bundled family's Regular style has."""
    files = {GARAMOND: "EBGaramond-Regular.ttf", INTER: "Inter-Regular.ttf"}
    path = FONT_DIR / (files.get(family) or style_file(family, False, False))
    return frozenset(TTFont(path, lazy=True).getBestCmap())
