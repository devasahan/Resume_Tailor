Inter 4.000 (Regular, Medium, SemiBold and Bold) is bundled so the PDFs look the same on every computer.

Source: the Inter 4.000 OpenType files of the Debian package fonts-inter 4.0+ds-1
(/usr/share/fonts/opentype/inter), made by the Inter Project Authors: https://github.com/rsms/inter

Why the files are converted: those OpenType files have CFF (PostScript) outlines, and fpdf2 2.9 embeds such a font
as /CIDFontType2 with /FontFile2, which the PDF specification keeps for TrueType outlines: some readers then show
nothing or the wrong letters. make_inter_ttf.py (in this folder) converts each file to TrueType (glyf) outlines with
fontTools: cubic curves become quadratic ones at most 1 font unit (of 2048 per em) away, and the glyphs, character
map, advance widths, kerning and names stay as they are. The script checks the character map and every advance width
against the source file. To make the files again:

    python app/render/fonts/make_inter_ttf.py --source /usr/share/fonts/opentype/inter --out app/render/fonts

License: SIL Open Font License 1.1, with no Reserved Font Name: see OFL-Inter.txt (Inter's copyright line and the full
license text). The converted files are a Modified Version under the OFL and stay under it.

SHA-256 of the bundled files:
7eb9642f3a0f91fe405c8bce8c6854d8d7b201581ccdb7c47e75b0b47eab7cae  Inter-Regular.ttf
17e82f885edf35f91ba5a99cad04953e826e703c379b90a3a09cc63978bb966e  Inter-Medium.ttf
90092e1e133cdf50d7195a5d2eeed43c9c7e2b25e945dd0fa60e130d1e10b0f5  Inter-SemiBold.ttf
4c7027ada6103b74f884ba64fe2fec38fa74b3219e5e20066e2bb75ee654a8b1  Inter-Bold.ttf

EB Garamond (Regular, Italic, SemiBold and Bold, and Bold with small capitals) is bundled for the new design of every
resume (FitStyle.layout 4), so its PDFs look the same on every computer.

Source: the EB Garamond variable fonts 'EBGaramond[wght].ttf' and 'EBGaramond-Italic[wght].ttf' of the Google Fonts
repository (https://github.com/google/fonts/tree/main/ofl/ebgaramond), made by the EB Garamond Project Authors:
https://github.com/octaviopardo/EBGaramond12. SHA-256 of the two source files:
ef9512f92f6d579e5dc75af59a5a4b1b8b47d2eda89e00b954d44520e5369027  EBGaramond[wght].ttf
bba2c4499c93c9612b90b9825d32b07da52fce2fe57562a1eb6b833553f93c4e  EBGaramond-Italic[wght].ttf

Why the files are made: fpdf2 embeds one static font per style, so make_ebgaramond_ttf.py (in this folder) cuts each
style the PDFs use out of the variable fonts with fontTools (varLib.instancer): Regular (400), SemiBold (600) and Bold
(700) from the upright file and Italic (400) from the italic one. The name is set in small capitals: EB Garamond has
them (its 'smcp' feature), but fpdf2 applies such a feature only with a shaping library the app does not use, so
EBGaramond-BoldSC.ttf is the Bold file whose character map points each small letter at its small capital. Its text
still reads as typed ('Taylor Quinn'). To make the files again:

    python app/render/fonts/make_ebgaramond_ttf.py --source <folder with the two files> --out app/render/fonts

License: SIL Open Font License 1.1, with no Reserved Font Name: see OFL-EBGaramond.txt (EB Garamond's copyright line
and the full license text). The files made are a Modified Version under the OFL and stay under it.

SHA-256 of the bundled files:
688eca607ca30ddbe32798e75c2fbdc650ceb488306cd7edaf3805d510c9c8f8  EBGaramond-Regular.ttf
13ff46d60cc587a35620f47761fd1308c5df097bd5dc92c4b3b0a37d385ac882  EBGaramond-Italic.ttf
bdee3ba5fde85f740f27bac20c4af5750e00e284539087ceb17470fcfa9e911e  EBGaramond-SemiBold.ttf
fc23385b0ea5bc97a6dd509d2a4442140cc0619af7787d202a90b6b3d3892ead  EBGaramond-Bold.ttf
dfb121f655af2e08abc6d8d1af5576cc01df72a2db99b20ce132dd24be2a51c0  EBGaramond-BoldSC.ttf
