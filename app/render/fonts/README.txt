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

Look-alike fonts for a resume in the person's own design (FitStyle.layout 5, Plan B, Item 20): Carlito, Caladea,
Arimo, Tinos, Gelasio, Lato, Roboto and Open Sans, each in Regular, Bold, Italic and Bold Italic. A PDF can draw only
the fonts the app bundles, so a resume set in Calibri is drawn in Carlito, which has the same letter widths, and so on
(app/render/design_fonts.py). The Word file names the real font (Calibri), so Word shows the original.

Source: the Google Fonts repository (https://github.com/google/fonts), folders ofl/carlito, ofl/caladea, ofl/arimo,
ofl/tinos, ofl/gelasio, ofl/lato, ofl/roboto and ofl/opensans. Carlito, Caladea, Tinos and Lato are static TrueType
files there and are bundled as they are, byte for byte. Arimo, Gelasio, Roboto and Open Sans are variable fonts there:
make_design_fonts_ttf.py (in this folder) cuts each style out of them with fontTools (varLib.instancer: weight 400 or
700, width 100) and checks that the character map stays the same. To make the files again:

    python app/render/fonts/make_design_fonts_ttf.py --source <folder with the Google Fonts files> --out app/render/fonts

License: SIL Open Font License 1.1 for every one: see OFL-Carlito.txt, OFL-Caladea.txt, OFL-Arimo.txt, OFL-Tinos.txt,
OFL-Gelasio.txt, OFL-Lato.txt, OFL-Roboto.txt and OFL-OpenSans.txt (each font's copyright line and the full license
text). Carlito and Lato have a Reserved Font Name, so they are bundled unchanged. The files cut from variable fonts are
a Modified Version under the OFL and stay under it.

SHA-256 of the bundled files:
f6418f708baede9789daef5d458c0f53d2a888af9820e8062934e504fedc6595  Carlito-Regular.ttf
bb5d20f79b82599ec72983597437373a80f2d2085fa91fc144fd74e876a594db  Carlito-Bold.ttf
0b019225e58d702bfedcbd35c21696769f8ee115cb6343f84c2f240312450d1c  Carlito-Italic.ttf
b32928186c119599e03ca6a1ffc680fdcb7fac95772f4b95d989cf6cd3861517  Carlito-BoldItalic.ttf
f1e899278b7b4491aba5b6a8253c4b04c050cc59b21865be5c37559a775153cd  Caladea-Regular.ttf
ae3cb2dcbc925809dd29d2a44e9802211cab66be541bacbfc9c08c74b27c3742  Caladea-Bold.ttf
4359a8e24f748b6447b1ff6d7a174febe70961d29f8bb8634b56dacd740a3deb  Caladea-Italic.ttf
ccabaa7b7e2fdf253d2b1a5fa699dd8a3df8d835a9eb285ad82631a677eb76c0  Caladea-BoldItalic.ttf
60a0e8ef0c04dd5dd69ffe91025fa2ae5836cbd35600a82ba031977557e2cb61  Tinos-Regular.ttf
393269dbab8899f938db19783eca5eac92eb431f7ae0ab45b8349ca895f1a06b  Tinos-Bold.ttf
5942266ed398b155d7dc23e36833e7ec6be988f2439bdbeb8ef1bede808eaa91  Tinos-Italic.ttf
a5de79f0fe863ea0954757acb3d47b3ccd0a930ce3dd5b97230cd3866790a06e  Tinos-BoldItalic.ttf
d636e4683231f931eda222d588e944d082bfd3bdba02f928bee461c0f185b251  Lato-Regular.ttf
8a0aace75d33794eece4b28187bfc1df0bbd2888b5d8a56e01788c8d65d16be1  Lato-Bold.ttf
e399c44efe1387100531d26c7e4800c5d12251b890d6654a3098c7c679cb1786  Lato-Italic.ttf
62c1b7f0d2e74b45960154c3520efc337b553db0961bfdc950d5618334596cc8  Lato-BoldItalic.ttf
b35e6b7e217258f4c27eace103f3987c6fdb0cb1af08c3d43b68984e27f23fcd  Arimo-Regular.ttf
6ee331e4367aaa9799e64bbdc79ab4710c2e060b2136f3033125b78060f7d42b  Arimo-Bold.ttf
14d99de34490db7f339281e06d83f7f6003039fb37d74df25b5ae459325afbf3  Arimo-Italic.ttf
64c53909850d95dd2e7c52f08c06a421579e13dbe9bb5e7c5ee9c93870cbc57f  Arimo-BoldItalic.ttf
fb77e349dbbc9b376c160f2751a01cda00e3f7ce545cf94f3fa997f7f41ea2e8  Gelasio-Regular.ttf
0667e9d981e2f8e735ed3d2192a39f3d31c0054c27fe5eb10fd4c5e16f401b64  Gelasio-Bold.ttf
506fda0d255e194f1648dd55078ccd7cc772dd9d7820dcf197ffb51f5b72845c  Gelasio-Italic.ttf
2f9ce63c66e9221a74f99263ae6a382590bbbdb812e56f64bcd69497d5e9735d  Gelasio-BoldItalic.ttf
c76bbfa0c89791a8f3c6c25c5676ff3cc4a65833e521898127396c9c1ffe850a  Roboto-Regular.ttf
052f37954cc7f3ba979cca370959ea07a891b254c823e3a2defd87e41c07bd6a  Roboto-Bold.ttf
2eff49c97ff5b665cfeebe0acae0ba651edbeb1fecf0c18ae2041a02176e1eab  Roboto-Italic.ttf
892f652a04aab83389af690591d869b7d2bd2b9b68097687a769feb115438c64  Roboto-BoldItalic.ttf
0e1dc009fc3abdc3d5889128aa559a976bd83334d3f5139f48ebfeb8cfafa61b  OpenSans-Regular.ttf
8be9c5ddedd8c85631b6f4ce872fbeba7de9e419202766daefadcffa1fa04d99  OpenSans-Bold.ttf
3adc0597072b0095492f309e6478646737ed65f730a7c23d172c974d2135615f  OpenSans-Italic.ttf
8c517490553b84708d00f9416fad70d4907a0ccbc5fd7b5575a73f1548424c7d  OpenSans-BoldItalic.ttf
