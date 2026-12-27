"""Make the bundled EB Garamond TrueType files from the EB Garamond variable fonts of the Google Fonts repository.

Run once by hand, never by the app:

    python app/render/fonts/make_ebgaramond_ttf.py --source <folder> --out app/render/fonts

The source folder holds 'EBGaramond[wght].ttf' and 'EBGaramond-Italic[wght].ttf' from
https://github.com/google/fonts/tree/main/ofl/ebgaramond (one font file with every weight from 400 to 800).

Why: fpdf2 embeds one static font per style, so each weight the PDFs use is cut out of the variable font as a static
font (fontTools.varLib.instancer): Regular (400), SemiBold (600) and Bold (700) from the upright file, and Italic (400)
from the italic one. The outlines are TrueType already, so nothing else changes. The script checks that every file has
the source's character map, then prints each file's SHA-256 (README.txt lists them).

The name on a resume is set in small capitals. EB Garamond draws them (its 'smcp' feature), but fpdf2 applies such a
feature only with a shaping library the app does not use. So one more file, EBGaramond-BoldSC.ttf, is the Bold file
whose character map points each small letter that has a small capital at that glyph ('a' draws 'a.sc'): text set in it
reads as typed ('Taylor Quinn') and shows its small letters as small capitals. Its names say 'EB Garamond SC'.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

# (file made, source file, weight): the styles the PDFs use
STYLES = (
    ("EBGaramond-Regular.ttf", "EBGaramond[wght].ttf", 400),
    ("EBGaramond-Italic.ttf", "EBGaramond-Italic[wght].ttf", 400),
    ("EBGaramond-SemiBold.ttf", "EBGaramond[wght].ttf", 600),
    ("EBGaramond-Bold.ttf", "EBGaramond[wght].ttf", 700),
)


def small_capitals(font: TTFont) -> None:
    """Point every character whose glyph the 'smcp' feature replaces at its small capital, and rename the font 'EB
    Garamond SC', in place."""
    gsub = font["GSUB"].table
    mapping: dict[str, str] = {}
    for record in gsub.FeatureList.FeatureRecord:
        if record.FeatureTag == "smcp":
            for index in record.Feature.LookupListIndex:
                for table in gsub.LookupList.Lookup[index].SubTable:
                    mapping.update(getattr(table, "mapping", {}))
    assert mapping, "no small capitals in the font"
    for table in font["cmap"].tables:
        if table.isUnicode():
            table.cmap = {code: mapping.get(glyph, glyph) for code, glyph in table.cmap.items()}
    for record in font["name"].names:
        text = record.toUnicode()
        if record.nameID in (1, 3, 4, 16, 18):
            record.string = text.replace("EB Garamond", "EB Garamond SC")
        elif record.nameID == 6:
            record.string = text.replace("EBGaramond", "EBGaramondSC")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="folder with the two EB Garamond variable fonts")
    parser.add_argument("--out", type=Path, required=True, help="folder for EBGaramond-<Style>.ttf")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for made_name, source_name, weight in STYLES:
        source, made = args.source / source_name, args.out / made_name
        font = TTFont(source, recalcTimestamp=False)
        static = instancer.instantiateVariableFont(font, {"wght": weight}, updateFontNames=True)
        static.save(made)  # the source's own timestamp: the same input makes the same file
        assert TTFont(made).getBestCmap() == TTFont(source).getBestCmap(), f"{made.name}: the character map changed"
        assert "fvar" not in TTFont(made), f"{made.name}: still a variable font"
        print(f"{hashlib.sha256(made.read_bytes()).hexdigest()}  {made.name}")
    bold, made = TTFont(args.out / "EBGaramond-Bold.ttf", recalcTimestamp=False), args.out / "EBGaramond-BoldSC.ttf"
    small_capitals(bold)
    bold.save(made)
    assert TTFont(made).getBestCmap()[ord("a")] == "a.sc", f"{made.name}: no small capitals"
    print(f"{hashlib.sha256(made.read_bytes()).hexdigest()}  {made.name}")


if __name__ == "__main__":
    main()
