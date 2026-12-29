"""Make the bundled look-alike fonts for a resume in the person's own design (FitStyle.layout 5) from the Google Fonts
repository.

Run once by hand, never by the app:

    python app/render/fonts/make_design_fonts_ttf.py --source <folder> --out app/render/fonts

The source folder holds, from https://github.com/google/fonts (folders ofl/carlito, ofl/caladea, ofl/arimo, ofl/tinos,
ofl/gelasio, ofl/lato, ofl/roboto and ofl/opensans), the files named in STATIC and VARIABLE below.

Why: a PDF can draw only the fonts the app bundles (an uploaded PDF holds only cut-down copies of its fonts, which
cannot draw new words). So each font a resume is set in is drawn in a free font with the same letter widths
(app/render/design_fonts.py). Four styles of each: Regular, Bold, Italic and Bold Italic.
- Carlito, Caladea, Tinos and Lato come as static TrueType files: they are copied as they are, byte for byte (Carlito
  and Lato have a Reserved Font Name, so they are never changed).
- Arimo, Gelasio, Roboto and Open Sans come as variable fonts: each style is cut out as a static font with fontTools
  (varLib.instancer: weight 400 or 700, width 100), as make_ebgaramond_ttf.py does. The outlines are TrueType already.
The script checks that every file keeps its source's character map, then prints each file's SHA-256 (README.txt lists
them).
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

FAMILIES_STATIC = ("Carlito", "Caladea", "Tinos", "Lato")
STYLES = ("Regular", "Bold", "Italic", "BoldItalic")
# (file made, source file, weight): the variable fonts' styles
VARIABLE = tuple(
    (f"{family}-{style}.ttf", f"{source}{'-Italic' if 'Italic' in style else ''}[{axes}].ttf",
     700 if "Bold" in style else 400)
    for family, source, axes in (("Arimo", "Arimo", "wght"), ("Gelasio", "Gelasio", "wght"),
                                 ("Roboto", "Roboto", "wdth,wght"), ("OpenSans", "OpenSans", "wdth,wght"))
    for style in STYLES
)
STATIC = tuple(f"{family}-{style}.ttf" for family in FAMILIES_STATIC for style in STYLES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="folder with the Google Fonts files")
    parser.add_argument("--out", type=Path, required=True, help="folder for <Family>-<Style>.ttf")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in STATIC:
        made = args.out / name
        shutil.copyfile(args.source / name, made)
        assert "fvar" not in TTFont(made), f"{name}: a variable font"
        print(f"{hashlib.sha256(made.read_bytes()).hexdigest()}  {name}")
    for made_name, source_name, weight in VARIABLE:
        source, made = args.source / source_name, args.out / made_name
        font = TTFont(source, recalcTimestamp=False)
        axes = {"wght": weight, **({"wdth": 100} if "wdth" in source_name else {})}
        static = instancer.instantiateVariableFont(font, axes, updateFontNames=True)
        static.save(made)  # the source's own timestamp: the same input makes the same file
        assert TTFont(made).getBestCmap() == TTFont(source).getBestCmap(), f"{made.name}: the character map changed"
        assert "fvar" not in TTFont(made), f"{made.name}: still a variable font"
        print(f"{hashlib.sha256(made.read_bytes()).hexdigest()}  {made.name}")


if __name__ == "__main__":
    main()
