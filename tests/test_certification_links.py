"""A link for each certification: the person puts it at the end of the certification's line on the Profile page
('..., The Linux Foundation, 2024, https://www.credly.com/badges/...'), and a new resume prints an underlined
'Credential' on the right of that certification's line that opens it (tests/test_all_certifications.py); a run made
before layout 3 prints an underlined 'Verify' at the end of its line (before_style, the tests of that look here). Only
a safe web address is saved and linked; the prompts never see a link; a tick on a run made before never drops or
changes one; and runs saved before print as they did. Taylor Quinn, every company and every link here are invented."""
import asyncio
import io
import json
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

import pdfplumber
import pytest
from docx import Document
from docx.oxml.ns import qn
from pypdf import PdfReader

from app import main
from app.llm.base import LLMClient, LLMResult, Usage
from app.llm.fake_client import FakeClient
from app.llm.schema import strict_json_schema
from app.parsing.certificates import box_line, read_certificate_text
from app.parsing.heuristic import parse_resume_text, read_certification_list
from app.parsing.resume_parser import extract_text, read_resume
from app.pipeline import fit, page_fit, validate
from app.pipeline.tailor import run_tailor
from app.prompts import describe_certifications, revise_user, tailor_user
from app.render.docx import resume_docx
from app.render.pdf import (
    INK,
    MUTED,
    REGULAR,
    RULE_WIDTH,
    SEMIBOLD,
    SOFT,
    _resume_page,
    certification_runs,
    render_resume_pdf,
    resume_layout,
    resume_sheet,
)
from app.schemas import (
    CertificateFile,
    Certification,
    CertificationChoice,
    CertificationPick,
    Profile,
    TailorResult,
)

from .conftest import SAMPLE_JD, SAMPLE_RESUME_TEXT
from .test_api import save_profile, tailor
from .test_certificate_upload import DEMO, Answer, answer, certificate_pdf, taylor
from .test_certifications import made_before
from .test_plan_b import PLAN_A_USER, SAMPLE_ANALYSIS, SAMPLE_JOBS, sha
from .test_plan_b import SAMPLE_JD as PLAN_JD
from .test_two_pages import TODAY, career
from .test_validate import make_output

BADGE = "https://www.credly.com/badges/00000000-0000-4000-8000-00000000000"  # + a digit: one badge each
CKAD = Certification(name="Certified Kubernetes Application Developer (CKAD)", issuer="The Linux Foundation",
                     year="2024", url=BADGE + "1")
AWS = Certification(name="AWS Certified Solutions Architect – Associate", issuer="Amazon Web Services",
                    year="Mar 2025", expires="Mar 2028", url=BADGE + "2")
CSM = Certification(name="Certified ScrumMaster (CSM)", issuer="Scrum Alliance", year="Feb 2020")  # no link
CKAD_LINE = f"{CKAD.name}, The Linux Foundation, 2024, {CKAD.url}"  # the owner's own way of writing one
AWS_LINE = f"{AWS.name} | Amazon Web Services | Mar 2025 - Mar 2028 | {AWS.url}"  # as the box shows a saved one
CSM_LINE = f"{CSM.name} | Scrum Alliance | Feb 2020"
UNSAFE = ["javascript:alert(1)", f"{BADGE}9 copy", 'https://www.credly.com/badges/"onmouseover', "https://localhost/x",
          "data:text/html,<b>x</b>"]
PAGE = Path(__file__).parents[1] / "app/web/templates/profile.html"


def fields(cert: Certification) -> tuple[str, str, str, str, str]:
    return cert.name, cert.issuer, cert.year, cert.expires, cert.url


def before_style(paper: str = "Letter"):
    """The design's own sizes in the layout of a run made before layout 3 (the two-page layout, FitStyle.layout 2):
    its certification lines end with an underlined 'Verify', their dates on the right."""
    return fit.styles(paper, 2)[0]


def stored(client, resume_id: int) -> list[dict]:
    entry = next(r for r in client.get("/api/resumes").json()["resumes"] if r["id"] == resume_id)
    return entry["profile"]["certifications"]


# ------------------------------------------------------------------ the data
def test_a_certification_has_a_link_and_older_ones_load_without_one():
    assert Certification(name="CKAD").url == "" and Certification.model_validate({"name": "PMP", "url": None}).url == ""
    old = Profile.model_validate_json(json.dumps({"name": "Taylor Quinn", "certifications": [
        {"name": CSM.name, "issuer": "Scrum Alliance", "year": "Feb 2020", "expires": ""}]}))
    assert old.certifications == [CSM]
    assert CertificationChoice(name="PMP").url == ""
    for schema in (strict_json_schema(Profile), strict_json_schema(CertificateFile)):  # both AI readers ask for it
        item = schema["properties"]["certifications"]["items"]
        assert "url" in item["required"]
        assert item["properties"]["url"]["description"] == (
            'the link to check it online, exactly as written; "" when none')


# ------------------------------------------------------------------ the Profile page's box
@pytest.mark.parametrize("line,expected", [
    (CKAD_LINE, fields(CKAD)),
    (AWS_LINE, fields(AWS)),
    (CSM_LINE, fields(CSM)),  # no link: as before
    (f"{CKAD.name} | The Linux Foundation | 2024 | www.credly.com/badges/1a2b3c4d",
     (*fields(CKAD)[:4], "www.credly.com/badges/1a2b3c4d")),
    (f"{CKAD.name}, The Linux Foundation, 2024, credly.com/badges/1a2b3c4d.",  # a full stop after it is no part of it
     (*fields(CKAD)[:4], "credly.com/badges/1a2b3c4d")),
    (f"{CKAD.name} | {CKAD.url}", (CKAD.name, "", "", "", CKAD.url)),
    # a name with commas keeps them between ' | ' separators, as the box writes a saved one
    (f"Oracle Certified Professional, Java SE 17 Developer | Oracle | 2023 | {BADGE}5",
     ("Oracle Certified Professional, Java SE 17 Developer", "Oracle", "2023", "", f"{BADGE}5")),
    ("Oracle Certified Professional, Java SE 17 Developer | Oracle | 2023",
     ("Oracle Certified Professional, Java SE 17 Developer", "Oracle", "2023", "", "")),
    # an issuer written like a web address is still the issuer ('Scrum.org'), never a link
    ("Professional Scrum Master I (PSM I) | Scrum.org | Mar 2024", (
        "Professional Scrum Master I (PSM I)", "Scrum.org", "Mar 2024", "", "")),
])
def test_a_link_at_the_end_of_a_line_is_its_certifications_link(line, expected):
    refused: list[str] = []
    (cert,) = read_certification_list(line, refused)
    assert fields(cert) == expected and refused == []


@pytest.mark.parametrize("link", UNSAFE)
def test_a_link_that_cannot_be_opened_is_never_saved_and_never_takes_another_field(link):
    """Another scheme, a space, a quote or no host name a browser opens: no link, and no issuer or name made of it."""
    for line in (f"{CKAD.name}, The Linux Foundation, 2024, {link}", f"{CKAD.name} | {link}"):
        refused: list[str] = []
        (cert,) = read_certification_list(line, refused)
        assert cert.url == "" and refused == [link], line
        assert cert.name == CKAD.name and cert.issuer in ("The Linux Foundation", ""), line
        assert link not in cert.issuer + cert.name and cert.year in ("2024", "")


def test_a_link_on_the_line_under_a_certification_and_in_a_table_is_its_link():
    under = f"{CKAD.name}, The Linux Foundation, 2024\n{CKAD.url}\n{CSM_LINE}"
    assert [fields(cert) for cert in read_certification_list(under)] == [fields(CKAD), fields(CSM)]
    table = (f"Certification\tIssuer\tYear\tLink\n{CKAD.name}\tThe Linux Foundation\t2024\t{CKAD.url}\n"
             f"{CSM.name}\tScrum Alliance\tFeb 2020\t")
    assert [fields(cert) for cert in read_certification_list(table)] == [fields(CKAD), fields(CSM)]
    loose = f"{CKAD.name}\t2024\t{CKAD.url}"  # no header row
    assert [cert.url for cert in read_certification_list(loose)] == [CKAD.url]


def test_the_same_certification_twice_keeps_the_one_link():
    text = f"{CKAD.name}, The Linux Foundation, 2024\nCKAD | {CKAD.url}"
    assert [fields(cert) for cert in read_certification_list(text)] == [fields(CKAD)]


def test_the_box_shows_a_saved_link_back_at_the_end_of_its_line():
    """box_line writes a saved certification as the page shows it (asText), and the box reads that line back as the
    same certification: loading and saving again keeps every link."""
    for cert in (CKAD, AWS, CSM, Certification(name="PMP", url=BADGE + "4")):
        assert read_certification_list(box_line(cert)) == [cert]
    assert box_line(AWS) == AWS_LINE
    assert box_line(CKAD) == f"{CKAD.name} | The Linux Foundation | 2024 | {CKAD.url}"


ASTEXT_HARNESS = r"""
const fs = require('fs');
const page = fs.readFileSync(process.argv[2], 'utf8');
const dates = page.slice(page.indexOf('function certDates(c)'), page.indexOf('// The certifications this person has'));
const line = page.match(/const asText = list => .*;/)[0];
const asText = new Function(dates + '\n' + line + '\nreturn asText;')();
console.log(JSON.stringify(asText(JSON.parse(fs.readFileSync(process.argv[3], 'utf8')))));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="runs the Profile page's own script with Node.js")
def test_the_profile_page_shows_the_links_as_box_line_writes_them(tmp_path):
    certs = [CKAD, AWS, CSM]
    (tmp_path / "certs.json").write_text(json.dumps([cert.model_dump() for cert in certs]), encoding="utf-8")
    (tmp_path / "astext.js").write_text(ASTEXT_HARNESS, encoding="utf-8")
    run = subprocess.run(["node", str(tmp_path / "astext.js"), str(PAGE), str(tmp_path / "certs.json")],
                         capture_output=True, text=True, timeout=60, check=False)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == "\n".join(box_line(cert) for cert in certs)


def test_the_boxs_help_text_says_how_to_add_a_link_in_plain_words():
    page = re.sub(r"'\s*\+\s*'", "", PAGE.read_text(encoding="utf-8"))  # its strings joined as the page shows them
    assert page.count("name | issuer | date earned - date it expires | link") == 2  # the help text and the example
    assert ("To add the link where an employer can check one (for example your Credly badge), put its web address at "
            "the end of its line. Your resume then shows an underlined Credential that opens it.") in page
    assert ("Certified Kubernetes Application Developer (CKAD) | The Linux Foundation | 2024 | "
            "https://www.credly.com/badges/...") in page


def test_the_box_saves_the_links_and_saving_again_keeps_them(client):
    resume_id = save_profile(client)["id"]
    url = f"/api/resumes/{resume_id}/certifications"
    saved = client.put(url, json={"text": f"{CKAD_LINE}\n{AWS_LINE}\n{CSM_LINE}"})
    assert saved.status_code == 200, saved.text
    certs = saved.json()["resume"]["profile"]["certifications"]
    assert [tuple(cert.values()) for cert in certs] == [fields(CKAD), fields(AWS), fields(CSM)]
    assert stored(client, resume_id) == certs
    shown = "\n".join(box_line(Certification(**cert)) for cert in certs)  # what the box shows after loading
    again = client.put(url, json={"text": shown, "loaded": certs})
    assert again.status_code == 200 and again.json()["resume"]["profile"]["certifications"] == certs


@pytest.mark.parametrize("link", UNSAFE)
def test_a_link_that_cannot_be_opened_is_refused_in_plain_words(client, link):
    resume_id = save_profile(client)["id"]
    url = f"/api/resumes/{resume_id}/certifications"
    response = client.put(url, json={"text": f"{CSM_LINE}\n{CKAD.name}, The Linux Foundation, 2024, {link}"})
    assert response.status_code == 422 and response.json()["detail"] == main.CERT_LINK_RULE.format(link=link)
    assert stored(client, resume_id) == []  # nothing is saved


def test_a_link_too_long_is_refused(client):
    resume_id = save_profile(client)["id"]
    link = BADGE + "1/" + "x" * 300
    response = client.put(f"/api/resumes/{resume_id}/certifications", json={"text": f"{CKAD.name} | {link}"})
    assert response.status_code == 422
    assert response.json()["detail"] == main.CERT_LINK_LONG.format(count=len(link), most=main.MAX_LINK_CHARS)


# ------------------------------------------------------------------ the printed line
def test_the_line_ends_with_an_underlined_verify_only_for_a_safe_link():
    def runs(cert):
        return [(run.text, run.weight, run.color, run.link, run.underline) for run in certification_runs(cert)]

    assert runs(AWS) == [(AWS.name, SEMIBOLD, INK, "", False), (" · Amazon Web Services · ", REGULAR, SOFT, "", False),
                         ("Verify", REGULAR, MUTED, AWS.url, True)]
    assert runs(AWS.model_copy(update={"issuer": ""})) == [(AWS.name, SEMIBOLD, INK, "", False),
                                                           (" · ", REGULAR, SOFT, "", False),
                                                           ("Verify", REGULAR, MUTED, AWS.url, True)]
    assert runs(AWS.model_copy(update={"url": "www.credly.com/badges/1a2b3c4d"}))[-1][3] == (
        "https://www.credly.com/badges/1a2b3c4d")  # the address a browser opens (web_link)
    before = [(AWS.name, SEMIBOLD, INK, "", False), (" · Amazon Web Services", REGULAR, SOFT, "", False)]
    assert runs(AWS.model_copy(update={"url": ""})) == before  # no link: as before
    for link in UNSAFE:  # a link that cannot be opened adds nothing (a saved run's or a reader's)
        assert runs(AWS.model_copy(update={"url": link})) == before, link


def linked_resume(profile, certifications=(CKAD, AWS, CSM)):
    person = profile.model_copy(deep=True, update={"name": "Taylor Quinn", "certifications": list(certifications)})
    resume = validate.build_resume(person, make_output())
    resume.certifications = list(person.certifications)
    return resume


def verify_links(pdf: bytes) -> list[tuple[str, str, float, float, float]]:
    """(the text under each link, its address, its left, right and bottom edge) for every link on page 1 below the
    header, in points from the page's top left. A letter is under a link when its middle is."""
    found = []
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        page = document.pages[0]
        for link in page.hyperlinks:
            if link["top"] < 120:  # the contact line's
                continue
            under = "".join(char["text"] for char in page.chars
                            if link["x0"] < (char["x0"] + char["x1"]) / 2 < link["x1"]
                            and link["top"] < (char["top"] + char["bottom"]) / 2 < link["bottom"])
            found.append((under, link["uri"], link["x0"], link["x1"], link["bottom"]))
    return found


def test_the_pdf_prints_verify_with_its_link_underlined_and_the_dates_on_the_right(profile):
    resume = linked_resume(profile)
    style = before_style("Letter")
    pdf = render_resume_pdf(resume, style)[0]
    links = verify_links(pdf)
    assert [(text, uri) for text, uri, *_rest in links] == [("Verify", CKAD.url), ("Verify", AWS.url)]
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        page = document.pages[0]
        lines = page.extract_text().splitlines()
        assert f"{CKAD.name} · The Linux Foundation · Verify 2024" in lines
        assert f"{AWS.name} · Amazon Web Services · Verify Mar 2025 – Mar 2028" in lines
        assert f"{CSM.name} · Scrum Alliance Feb 2020" in lines
        gray = [line for line in page.lines if all(
            abs(value - int(MUTED[i:i + 2], 16) / 255) < 0.002 for value, i in zip(line["stroking_color"], (1, 3, 5)))]
        under_verify = [line for line in gray if line["top"] > 120]
        assert len(under_verify) == 2
        for line, (_text, _uri, x0, x1, bottom) in zip(under_verify, links):
            assert line["x0"] == pytest.approx(x0, abs=0.02) and line["x1"] == pytest.approx(x1, abs=0.02)
            assert line["linewidth"] == pytest.approx(RULE_WIDTH) and line["top"] < bottom  # inside its line
        sheet = _resume_page(style)
        dates = [word for word in page.extract_words() if word["text"] == "2028"]
        assert dates and dates[0]["x1"] == pytest.approx(sheet.margin + sheet.width, abs=0.05)  # on the right


def test_the_word_copy_prints_verify_as_an_underlined_hyperlink(profile):
    doc = Document(io.BytesIO(resume_docx(linked_resume(profile), before_style("Letter"))))
    rows = {p.text: p for p in doc.paragraphs if "·" in p.text}
    aws = rows[f"{AWS.name} · Amazon Web Services · Verify\tMar 2025 – Mar 2028"]
    assert f"{CSM.name} · Scrum Alliance\tFeb 2020" in rows
    (link,) = aws.hyperlinks
    assert (link.text, link.address) == ("Verify", AWS.url)
    (run,) = link.runs
    assert run._r.find(f"{qn('w:rPr')}/{qn('w:u')}").get(qn("w:val")) == "single"
    assert str(run.font.color.rgb) == MUTED[1:]


# ------------------------------------------------------------------ page fit and the page plans
LONG = Certification(name="Contoso Certified Machine Learning Engineer – Professional", issuer="Contoso Academy",
                     year="Mar 2025", expires="Mar 2028", url=BADGE + "7")  # one line alone; two with 'Verify'


@pytest.mark.parametrize("paper", ["Letter", "A4"])
def test_a_line_that_wraps_with_verify_is_measured_and_planned_for(profile, paper):
    style = before_style(paper)
    sheet = _resume_page(style)
    line = sheet.size * sheet.line
    plain = LONG.model_copy(update={"url": ""})
    assert sheet.row_height(certification_runs(plain), "Mar 2025 – Mar 2028") == pytest.approx(line)
    assert sheet.row_height(certification_runs(LONG), "Mar 2025 – Mar 2028") == pytest.approx(2 * line)
    with_links = resume_sheet(linked_resume(profile, [LONG, CKAD]), style)
    without = resume_sheet(linked_resume(profile, [plain, CKAD]), style)
    assert with_links.y == pytest.approx(without.y + line)  # one more line, measured where the page is fitted
    # the plans copy the person's certifications with their links, so they measure the same lines
    person = profile.model_copy(update={"certifications": [LONG]})
    assert page_fit._plan_resume(person, [2, 1, 1]).certifications == [LONG]
    assert fit._plan_resume(person, [2, 1, 1]).certifications == [LONG]
    planned = page_fit._plan_resume(person, [2, 1, 1])
    assert resume_layout(planned, style) != resume_layout(page_fit._plan_resume(
        profile.model_copy(update={"certifications": [plain]}), [2, 1, 1]), style)


BESIDE = LONG.model_copy(update={"name": LONG.name + " Data Platform Track"})  # two lines beside 'Credential'


def test_the_page_plan_leaves_room_for_the_lines_a_link_wraps(layout_three):
    """Three certifications whose lines wrap beside 'Credential' (one line each without a link) take three more lines:
    the one-page plan of a career of 3 jobs that fills its page gives one bullet fewer ([4, 2, 2], not [5, 2, 2])."""
    links = [BESIDE.model_copy(update={"url": BADGE + str(n)}) for n in (1, 2, 3)]
    person = career(3).model_copy(update={"certifications": links})
    plain = person.model_copy(update={"certifications": [c.model_copy(update={"url": ""}) for c in links]})
    with_links, without = page_fit.plan_pages(person, "Letter", TODAY), page_fit.plan_pages(plain, "Letter", TODAY)
    assert with_links[0] == without[0] == 1 and sum(with_links[1]) < sum(without[1])


# ------------------------------------------------------------------ the prompts never see a link
def test_describe_certifications_is_byte_identical_with_links():
    linked = [CKAD, AWS, CSM]
    plain = [cert.model_copy(update={"url": ""}) for cert in linked]
    assert describe_certifications(linked, date(2026, 12, 1)) == describe_certifications(plain, date(2026, 12, 1))
    assert "credly" not in describe_certifications(linked, date(2026, 12, 1))
    user = tailor_user(PLAN_JD, SAMPLE_JOBS, "hints", "facts", bullets=[4, 2], today=date(2026, 12, 1),
                       certifications=[Certification(name="PMP", url=BADGE + "3")], pages=2)
    assert sha(user) == PLAN_A_USER  # tests/test_plan_b.py: Plan A's prompt as it was
    revise = {kind: revise_user(PLAN_JD, SAMPLE_JOBS, "hints", "facts", bullets=[4, 2], today=date(2026, 12, 1),
                                analysis=SAMPLE_ANALYSIS, plan=[], draft="D", problems="P", certifications=certs)
              for kind, certs in (("linked", linked), ("plain", plain))}
    assert revise["linked"] == revise["plain"]


class Recording(LLMClient):
    def __init__(self, inner):
        self.inner, self.sent = inner, []

    async def generate_structured(self, **kwargs) -> LLMResult:
        self.sent.append((kwargs["schema_name"], kwargs["system"], kwargs["user"], json.dumps(kwargs["schema"])))
        return await self.inner.generate_structured(**kwargs)


def test_a_run_for_a_profile_with_links_sends_the_model_exactly_what_it_did_without(router, db, registry, profile):
    """Every prompt of a run (the draft, the fix round, the letter) is the same with links as without, and holds
    none."""
    sent = {}
    plain = [cert.model_copy(update={"url": ""}) for cert in (CKAD, AWS, CSM)]
    for kind, certs in (("linked", [CKAD, AWS, CSM]), ("plain", plain)):
        recording = Recording(FakeClient(registry.get(DEMO)))
        router.overrides[DEMO] = recording
        person = profile.model_copy(deep=True, update={"certifications": certs})
        result = asyncio.run(run_tailor(router, db, profile=person, profile_id=None, jd=SAMPLE_JD, model_id=DEMO,
                                        cover_letter=True, save=False))
        assert result.status == "ok", result.error
        sent[kind] = recording.sent
    assert sent["linked"] == sent["plain"] and len(sent["linked"]) >= 2
    assert not any("credly" in system + user for _kind, system, user, _schema in sent["linked"])


# ------------------------------------------------------------------ a run, and the Tailor page's ticks
LINKED_RESUME = SAMPLE_RESUME_TEXT + (
    f"\nCERTIFICATIONS\nAWS Certified Solutions Architect – Professional, Amazon Web Services, 2023, {BADGE}6\n"
    "Certified ScrumMaster (CSM), Scrum Alliance, 2020\n")
PRO = "AWS Certified Solutions Architect – Professional"


def ticks(client, run_id, have):
    response = client.put(f"/api/runs/{run_id}/certifications", json={"have": have})
    assert response.status_code == 200, response.text
    return response.json()


def test_a_run_carries_the_link_and_a_tick_never_drops_or_changes_it(client):
    """A new run prints each certification with its link (a link over its name in the new design); on a run made
    before, with its "I have it" ticks, a tick never drops or changes a saved link."""
    resume_id = save_profile(client, text=LINKED_RESUME)["id"]
    assert [(c["name"], c["url"]) for c in stored(client, resume_id)] == [(PRO, BADGE + "6"), (CSM.name, "")]
    new = tailor(client, profile_id=resume_id).json()
    assert [(c["name"], c["url"]) for c in new["resume"]["certifications"]] == [(PRO, BADGE + "6"), (CSM.name, "")]
    pdf = client.get(f"/api/runs/{new['run_id']}/resume.pdf").content
    linked = [(text, uri) for text, uri, *_edges in verify_links(pdf)]
    assert linked == [(PRO.replace(" ", ""), BADGE + "6")] or linked == [(PRO, BADGE + "6")]
    run = made_before(client, tailor(client, profile_id=resume_id).json()["run_id"])
    assert [(r["name"], r["have"], r["url"]) for r in run["certifications"]][:2] == [
        (PRO, True, BADGE + "6"), (CSM.name, True, "")]
    assert [(c["name"], c["url"]) for c in run["resume"]["certifications"]] == [(PRO, BADGE + "6"), (CSM.name, "")]
    pdf = client.get(f"/api/runs/{run['run_id']}/resume.pdf").content
    assert BADGE + "6" in [str(a.get_object()["/A"]["/URI"]) for page in PdfReader(io.BytesIO(pdf)).pages
                           for a in page.get("/Annots", [])]

    def saved_links():
        return {c["name"]: c["url"] for c in stored(client, resume_id)}

    ticks(client, run["run_id"], [True, True, True, False])  # a suggestion ticked "I have it": added, no link
    assert saved_links() == {PRO: BADGE + "6", CSM.name: "", run["certifications"][2]["name"]: ""}
    ticks(client, run["run_id"], [True, True, False, False])
    assert saved_links() == {PRO: BADGE + "6", CSM.name: ""}  # the saved link never changes
    off = ticks(client, run["run_id"], [False, True, False, False])  # "I do not have it": it goes, as before
    assert PRO not in saved_links() and [c["name"] for c in off["resume"]["certifications"]] == [CSM.name]
    back = ticks(client, run["run_id"], [True, True, False, False])  # ticked again: back with its link
    assert saved_links() == {CSM.name: "", PRO: BADGE + "6"}
    assert [(c["name"], c["url"]) for c in back["resume"]["certifications"]] == [(PRO, BADGE + "6"), (CSM.name, "")]


def test_change_certifications_keeps_a_saved_link():
    person = Profile(name="Taylor Quinn", certifications=[AWS, CSM])
    validate.change_certifications(person, [AWS.model_copy(update={"url": ""}), Certification(name="CKAD")], [])
    assert [fields(cert) for cert in person.certifications] == [fields(AWS), fields(CSM), ("CKAD", "", "", "", "")]
    validate.change_certifications(person, [AWS.model_copy(update={"url": BADGE + "8"})], [])  # never replaced
    assert person.certifications[0] == AWS


def test_the_printed_certifications_are_the_persons_own_with_their_links(profile):
    person = profile.model_copy(update={"certifications": [AWS, CSM]})
    printed, rows = validate.resolve_certifications(person, [
        CertificationPick(name=AWS.name, candidate_index=0), CertificationPick(name="Certified ScrumMaster")])
    assert printed == [AWS, CSM] and [row.url for row in rows] == [AWS.url, ""]
    assert validate.printed_certifications(rows, 3) == [AWS, CSM]


def test_a_run_saved_before_prints_its_certifications_as_before(profile):
    """A run saved before the links has none: its rows print as they did, with no 'Verify', and its checks pass."""
    resume = linked_resume(profile, [CSM, AWS.model_copy(update={"url": ""})])
    saved = json.loads(TailorResult(requested_model="m", resume=resume, pages=1, fits=True).model_dump_json())
    for cert in saved["resume"]["certifications"] + saved["resume"]["profile"]["certifications"]:
        del cert["url"]
    loaded = TailorResult.model_validate(saved).resume
    assert loaded == resume
    validate.assert_certifications_held(loaded)
    assert [run.text for cert in loaded.certifications for run in certification_runs(cert)] == [
        CSM.name, " · Scrum Alliance", AWS.name, " · Amazon Web Services"]


# ------------------------------------------------------------------ the readers
def test_the_rules_resume_reader_reads_a_certifications_link():
    profile = parse_resume_text(LINKED_RESUME)
    assert [(c.name, c.issuer, c.year, c.url) for c in profile.certifications] == [
        (PRO, "Amazon Web Services", "2023", BADGE + "6"), (CSM.name, "Scrum Alliance", "2020", "")]


@pytest.mark.parametrize("kind", ["pdf", "docx"])
def test_an_upload_of_the_apps_own_file_reads_verify_as_its_link(profile, kind):
    resume = linked_resume(profile)
    style = before_style("Letter")
    data = render_resume_pdf(resume, style)[0] if kind == "pdf" else resume_docx(resume, style)
    read = parse_resume_text(extract_text(data, f"resume.{kind}")).certifications
    assert [fields(cert) for cert in read] == [fields(CKAD), fields(AWS), fields(CSM)]


class ProfileAnswer(LLMClient):
    """The Base-resume reader's model: answers with the rules' profile, its certifications' links replaced."""

    def __init__(self, urls: list[str]):
        self.urls = urls

    async def generate_structured(self, **kwargs) -> LLMResult:
        data = parse_resume_text(kwargs["context"]["resume_text"]).model_dump()
        for cert, url in zip(data["certifications"], self.urls):
            cert["url"] = url
        return LLMResult(data=data, usage=Usage(100, 50), served_model="reader")


@pytest.mark.parametrize("given,kept", [
    (BADGE + "6", BADGE + "6"),  # shown in the resume: kept
    (BADGE.removeprefix("https://") + "6", BADGE.removeprefix("https://") + "6"),  # written without https://
    # not in the resume (a model's own) or no link the box keeps: never kept, and the link the resume shows on its line
    # takes its place, as the rules read it
    (BADGE + "9", BADGE + "6"), ("javascript:alert(1)", BADGE + "6"),
    ("https://www.credly.com/badges/a b", BADGE + "6"),
])
def test_the_ai_resume_reader_keeps_only_a_link_the_resume_shows(router, db, given, kept):
    router.overrides[DEMO] = ProfileAnswer([given, BADGE + "6"])
    profile, method, _notes = asyncio.run(read_resume(router, db, LINKED_RESUME, DEMO))
    assert method == f"model:{DEMO}"
    assert [c.url for c in profile.certifications] == [kept, ""]  # the second is CSM: the resume shows no link for it


def test_the_certificate_reader_adds_a_lists_links_to_the_box(client):
    resume_id = taylor(client)
    text = f"{CKAD_LINE}\n{AWS_LINE}\n{CSM_LINE}\nPMP | Project Management Institute | 2021 | javascript:alert(1)\n"
    data = answer(client, resume_id, [("list.txt", text.encode())])
    assert data["lines"] == [box_line(CKAD), AWS_LINE, CSM_LINE, "PMP | Project Management Institute | 2021"]
    saved = client.put(f"/api/resumes/{resume_id}/certifications", json={"text": "\n".join(data["lines"])})
    assert [c["url"] for c in saved.json()["resume"]["profile"]["certifications"]] == [CKAD.url, AWS.url, "", ""]


def test_a_certificate_gives_the_link_it_prints_to_check_it(client):
    pdf = certificate_pdf("This is to certify that", "Taylor Quinn", "has successfully completed",
                          "Certified Kubernetes Application Developer (CKAD)", "Issued: Mar 15, 2024",
                          f"Verify at: {CKAD.url}", "The Linux Foundation", heading="CERTIFICATE")
    assert answer(client, taylor(client), [("ckad.pdf", pdf)])["lines"] == [
        f"{CKAD.name} | The Linux Foundation | Mar 2024 | {CKAD.url}"]
    text = ("Certificate of Completion\nTaylor Quinn\nhas successfully completed\nMachine Learning Foundations\n"
            "Issued Mar 15, 2024\nVerify at: coursera.org/verify/ABCDE12345")
    (cert,) = read_certificate_text(text, "Taylor Quinn")
    assert cert.url == "coursera.org/verify/ABCDE12345"


@pytest.fixture
def model_reader(client):
    client.app.state.db.set_settings({"parser_model": DEMO})
    return client


def test_the_ai_certificate_reader_keeps_only_a_link_the_file_shows(model_reader):
    client = model_reader
    text = f"{CKAD_LINE}\n{CSM_LINE}\n"
    Answer(client, rows=[{**CKAD.model_dump()}, {**CSM.model_dump(), "url": BADGE + "9"},
                         {"name": "PMP", "issuer": "", "year": "", "expires": "", "url": "javascript:alert(1)"}])
    data = answer(client, taylor(client), [("list.txt", (text + "PMP\n").encode())])
    assert data["lines"] == [box_line(CKAD), CSM_LINE, "PMP"]  # an invented or unsafe link is left out
