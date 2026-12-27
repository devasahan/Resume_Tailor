"""The Profile page's Contact box, for every account: the phone, the email and the town, typed, changed or cleared.
Every new resume and cover letter prints them at the top (PDF and Word); resumes made before keep theirs. A resume
uploaded again keeps what was typed when its file leaves a field out. Every person, number and company is invented."""
import io
import shutil

import pytest
from docx import Document

from app import main
from app.schemas import Company, Contact, Profile

from .test_api import save_profile
from .test_api import tailor as tailor_request
from .test_link_choice import DOM, PROFILE_PAGE, contact_text, entry_of, node_run

PHONE, EMAIL, TOWN = "(555) 010-2030", "taylor@example.com", "Austin, TX"
BODY = "EXPERIENCE\nNorthwind Labs | Remote\nMar 2022 - Present\n\nEDUCATION\nState University\n"
NO_PHONE = f"Taylor Quinn\n{TOWN} | {EMAIL}\n\n{BODY}"
WITH_PHONE = f"Taylor Quinn\n{TOWN} | {EMAIL} | {PHONE}\n\n{BODY}"
FIELDS = ("phone", "email", "location")


def upload(client, text: str = NO_PHONE, name: str = "taylor.docx") -> dict:
    return save_profile(client, name=name, text=text)


def contact_of(contact) -> tuple[str, str, str]:
    contact = contact if isinstance(contact, dict) else contact.model_dump()
    return tuple(contact[key] for key in FIELDS)


def stored(client, resume_id: int) -> tuple[str, str, str]:
    entry = next(r for r in client.get("/api/resumes").json()["resumes"] if r["id"] == resume_id)
    return contact_of(entry["profile"]["contact"])


def contact_body(entry: dict, **typed) -> dict:
    """The Save contact body: the three boxes as the page shows them, these ones typed, and the three as loaded."""
    contact = entry["profile"]["contact"]
    loaded = {key: contact.get(key, "") for key in FIELDS}
    return {**loaded, **typed, "loaded": loaded}


def put(client, entry: dict, **typed):
    return client.put(f"/api/resumes/{entry['id']}/contact", json=contact_body(entry, **typed))


# ------------------------------------------------------------------ saving
def test_the_contact_box_saves_and_clears_each_field_trimmed(client):
    entry = upload(client)
    assert contact_of(entry["profile"]["contact"]) == ("", EMAIL, TOWN)  # what the upload read
    response = put(client, entry, phone=f"  {PHONE} ", email=" taylor.quinn@example.com", location="Round  Rock, TX ")
    assert response.status_code == 200, response.text
    saved = response.json()["resume"]
    assert contact_of(saved["profile"]["contact"]) == (PHONE, "taylor.quinn@example.com", "Round Rock, TX")
    assert stored(client, entry["id"]) == (PHONE, "taylor.quinn@example.com", "Round Rock, TX")
    assert saved["profile"]["name"] == "Taylor Quinn" and saved["profile"]["companies"][0]["name"] == "Northwind Labs"
    for key in FIELDS:  # each cleared on its own
        before = stored(client, entry["id"])
        latest = next(r for r in client.get("/api/resumes").json()["resumes"] if r["id"] == entry["id"])
        cleared = put(client, latest, **{key: ""})
        assert cleared.status_code == 200, cleared.text
        assert stored(client, entry["id"]) == tuple("" if k == key else v for k, v in zip(FIELDS, before))


@pytest.mark.parametrize("phone", ["+1 (555) 010-2030", "555.010.2030", "555-010-2030 ext. 12",
                                   "(555) 010-2030 x12", "+44 20 7946 0958", "5550102030"])
def test_phones_written_the_usual_ways_are_saved(client, phone):
    entry = upload(client)
    response = put(client, entry, phone=phone)
    assert response.status_code == 200, response.text
    assert response.json()["resume"]["profile"]["contact"]["phone"] == phone


PHONE_RULE = "The phone box needs a phone number, like (555) 123-4567."
EMAIL_RULE = "The email box needs an email address, like name@example.com."


@pytest.mark.parametrize("key,value,message", [
    ("phone", "call me", PHONE_RULE),
    ("phone", "555-010", PHONE_RULE),  # 6 digits
    ("phone", "555 x123456", PHONE_RULE),  # the extension's digits are not counted
    ("phone", "555 010 2030 or 555 010 2031", PHONE_RULE),
    ("phone", "<b>5550102030</b>", PHONE_RULE),
    ("phone", "555\u200b0102030", PHONE_RULE),
    ("phone", "555-010-2030+", PHONE_RULE),
    ("phone", "".join(chr(0x0660 + int(d)) for d in "5550102030"), PHONE_RULE),  # Arabic-Indic digits
    ("phone", "5" * 41, "The phone box has 41 characters: a phone number can have up to 40."),
    ("email", "taylor", EMAIL_RULE),
    ("email", "taylor@example", EMAIL_RULE),
    ("email", "taylor@@example.com", EMAIL_RULE),
    ("email", "taylor quinn@example.com", EMAIL_RULE),
    ("email", '"><script>alert(1)</script>@example.com', EMAIL_RULE),
    ("email", "mailto:taylor@example.com", EMAIL_RULE),
    ("email", "taylor@example.com, morgan@example.com", EMAIL_RULE),
    ("email", "taylor\u200b@example.com", EMAIL_RULE),
    ("email", "t" * 250 + "@example.com", "The email box has 262 characters: an email can have up to 254."),
    ("location", "A" * 81, "The town box has 81 characters: a town can have up to 80."),
    ("location", "Austin,\u200b TX", "The town box has a hidden character. Type it again without it."),
])
def test_a_bad_value_is_refused_in_plain_words_and_nothing_is_saved(client, key, value, message):
    entry = upload(client, text=WITH_PHONE)
    response = put(client, entry, **{key: value})
    assert response.status_code == 422 and response.json()["detail"] == message
    assert stored(client, entry["id"]) == (PHONE, EMAIL, TOWN)


def test_angle_brackets_in_the_town_are_kept_as_plain_text(client):
    entry = upload(client)
    town = "<img src=x onerror=alert(1)>, TX"
    response = put(client, entry, location=town)
    assert response.status_code == 200 and stored(client, entry["id"])[2] == town
    page = client.get("/profile").text
    assert "innerHTML" not in page  # the page shows it with textContent only


def test_every_account_has_the_box_for_its_own_resumes_only(client, user_client):
    mine = upload(user_client)
    saved = put(user_client, mine, phone=PHONE)  # not only the admin
    assert saved.status_code == 200, saved.text
    assert stored(user_client, mine["id"]) == (PHONE, EMAIL, TOWN)
    latest = saved.json()["resume"]
    assert put(client, latest, phone="(555) 010-9999").status_code == 404  # another account's resume
    assert client.put("/api/resumes/99999/contact", json=contact_body(latest)).status_code == 404
    assert stored(user_client, mine["id"]) == (PHONE, EMAIL, TOWN)
    other_site = user_client.put(f"/api/resumes/{mine['id']}/contact", json=contact_body(latest, phone=""),
                                 headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"})
    assert other_site.status_code == 403
    assert stored(user_client, mine["id"]) == (PHONE, EMAIL, TOWN)


def test_a_stale_tab_is_refused(client):
    entry = upload(client)
    first, second = contact_body(entry, phone=PHONE), contact_body(entry, location="Dallas, TX")
    url = f"/api/resumes/{entry['id']}/contact"
    assert client.put(url, json=first).status_code == 200
    stale = client.put(url, json=second)  # opened before the first save
    assert stale.status_code == 409 and stale.json()["detail"] == (
        "The contact details of this resume were changed in another tab. Reload this page and save again.")
    assert stored(client, entry["id"]) == (PHONE, EMAIL, TOWN)


def test_the_phone_not_found_note_goes_once_a_phone_is_saved(client, user_client):
    for account in (client, user_client):
        entry = upload(account)
        assert "Phone not found." in entry["warnings"]
        response = put(account, entry, phone=PHONE)
        assert "Phone not found." not in response.json()["resume"]["warnings"]
        cleared = put(account, response.json()["resume"], phone="")
        assert "Phone not found." in cleared.json()["resume"]["warnings"]


# ------------------------------------------------------------------ printing
def word_contact(data: bytes) -> str:
    return next(p.text for p in Document(io.BytesIO(data)).paragraphs if EMAIL in p.text)


def test_new_resumes_print_the_saved_phone_and_saved_runs_keep_theirs(client):
    entry = upload(client)
    before = tailor_request(client, profile_id=entry["id"], cover_letter=True, company_name="Fabrikam")
    assert before.status_code == 200, before.text
    old_run = before.json()["run_id"]
    old_pdf = client.get(f"/api/runs/{old_run}/resume.pdf").content
    assert contact_text(old_pdf) == f"{TOWN} \u2022 {EMAIL}"  # the new design joins them with bullets
    assert put(client, entry, phone=PHONE).status_code == 200
    after = tailor_request(client, profile_id=entry["id"], cover_letter=True, company_name="Fabrikam")
    assert after.status_code == 200, after.text
    run = after.json()["run_id"]
    dot = " \u2022 "  # the resume's contact line in the new design; the cover letter keeps its middle dots
    assert contact_text(client.get(f"/api/runs/{run}/resume.pdf").content) == f"{TOWN}{dot}{PHONE}{dot}{EMAIL}"
    assert word_contact(client.get(f"/api/runs/{run}/resume.docx").content) == f"{TOWN}{dot}{PHONE}{dot}{EMAIL}"
    assert word_contact(client.get(f"/api/runs/{run}/cover.docx").content) == f"{TOWN} \u00b7 {PHONE} \u00b7 {EMAIL}"
    # the run made before the save prints what it did
    assert client.get(f"/api/runs/{old_run}/resume.pdf").content == old_pdf
    assert word_contact(client.get(f"/api/runs/{old_run}/resume.docx").content) == f"{TOWN}{dot}{EMAIL}"


# ------------------------------------------------------------------ a resume uploaded again
def person(name: str = "Taylor Quinn", **contact: str) -> Profile:
    return Profile(name=name, contact=Contact(**contact),
                   companies=[Company(name="Northwind Labs", start="Mar 2022", end="Present")])


def test_a_new_upload_keeps_the_typed_contact_it_leaves_out_and_what_the_file_says_wins():
    earlier = [person(phone=PHONE, email=EMAIL, location=TOWN)]
    new = person(name="TAYLOR  QUINN", email="tq@example.com")  # the same person; the file has another email
    assert main.carry_contact(new, earlier) == ["Phone", "Town"]
    assert contact_of(new.contact) == (PHONE, "tq@example.com", TOWN)


def test_a_cleared_field_stays_cleared_and_another_persons_resume_gets_none():
    newest = person(email=EMAIL)  # the phone and the town were cleared in the Contact box
    oldest = person(phone=PHONE, email=EMAIL, location=TOWN)
    new = person()
    assert main.carry_contact(new, [newest, oldest]) == ["Email"]
    assert contact_of(new.contact) == ("", EMAIL, "")
    other = person(name="Morgan Lee")
    assert main.carry_contact(other, [newest, oldest]) == [] and contact_of(other.contact) == ("", "", "")


@pytest.mark.parametrize("account", ["admin", "user"])
def test_an_upload_without_a_phone_keeps_the_typed_one_and_says_so(client, user_client, account):
    browser = client if account == "admin" else user_client
    entry = upload(browser)
    assert put(browser, entry, phone=PHONE).status_code == 200
    again = upload(browser, name="again.docx")
    assert again["id"] != entry["id"]
    assert contact_of(again["profile"]["contact"]) == (PHONE, EMAIL, TOWN)
    assert "Contact details kept from your earlier upload: Phone." in again["warnings"]
    assert "Phone not found." not in again["warnings"]
    other = upload(browser, text=NO_PHONE.replace("Taylor Quinn", "Morgan Lee"), name="morgan.docx")
    assert contact_of(other["profile"]["contact"]) == ("", EMAIL, TOWN)


# ------------------------------------------------------------------ the page, run with Node.js
CONTACT_HARNESS = DOM + r"""
// The page's notice() with its list, so the card's 'Check:' items can be read
const fullNotice = (kind, words, items) => el('div', { class: `notice ${kind}` }, words,
  items && items.length ? el('ul', {}, items.map(i => el('li', { text: i }))) : null);
async function show(c) {
  const page = fs.readFileSync(process.argv[2], 'utf8');
  const code = page.slice(page.indexOf('<script>') + '<script>'.length, page.lastIndexOf('</script>'));
  const { $, $$ } = documentOf();
  const calls = [];
  const api = async (path, options = {}) => {
    calls.push([options.method || 'GET', path, options.body === undefined ? null : options.body]);
    if (path === '/api/resumes' && !options.method) return { resumes: c.resumes };
    if (path === '/api/settings') return { resolved: { parser: 'reader-a' } };
    if (path === '/api/models') return { models: [{ id: 'reader-a', label: 'Reader A', demo: true }] };
    const answer = (c.answers || {})[path];
    if (answer && answer.error) throw new Error(answer.error);
    if (answer) return answer;
    throw new Error(`No stand-in for ${path}`);
  };
  const profile = new Function('$', '$$', 'el', 'api', 'notice', 'ME', 'window', 'document', 'confirm', 'alert',
    'FormData', code + '\nreturn { load };')($, $$, el, api, fullNotice, { id: '1', admin: c.admin },
    { addEventListener() {} }, { addEventListener() {} }, () => false, () => {}, class {});
  await settle();
  const seen = () => {
    const box = $$('.contact-list')[0];
    const card = $$('.card')[0];
    const line = kids(card).find(n => n.classList.contains('small'));
    const checks = $$('.notice', card).filter(n => n.classList.contains('warn'));
    return {
      contact: { text: line.textContent, hidden: line.hidden },
      checks: checks.map(n => $$('li', n).map(text)),
      boxes: kids($$('.resume-boxes')[0]).map(n => n.classList.names.values().next().value),
      box: box ? { summary: text($('summary', box)), open: box.open,
        inputs: $$('input', box).map(input => [input.value, input.attributes.type, input.attributes.maxlength]),
        labels: $$('label', box).map(label => text(label)), status: text(kids($('.row', box)).slice(-1)[0]) } : null,
    };
  };
  const out = { start: { ...seen(), calls: calls.map(([method, path]) => `${method} ${path}`) } };
  for (const step of c.steps || []) {
    const box = $$('.contact-list')[0];
    if (step.type) Object.entries(step.type).forEach(([i, value]) => { $$('input', box)[Number(i)].value = value; });
    if (step.open) box.open = true;
    calls.length = 0;
    if (step.save) await fire($$('button', box).find(b => b.textContent === 'Save contact'), 'click');
    if (step.load) await profile.load();
    out[step.name] = { ...seen(), calls: JSON.parse(JSON.stringify(calls)) };
  }
  return out;
}
(async () => {
  const cases = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
  const out = {};
  for (const [name, c] of Object.entries(cases)) out[name] = await show(c);
  console.log(JSON.stringify(out));
})().catch(err => { console.error(err); process.exit(1); });
"""

READ = {"email": EMAIL, "phone": "", "linkedin": "", "github": "", "website": "", "location": TOWN}


def card(contact: dict, warnings: list[str]) -> dict:
    return {**entry_of(7, contact), "warnings": warnings}


@pytest.mark.skipif(shutil.which("node") is None, reason="runs the Profile page's own script with Node.js")
def test_the_profile_page_has_the_contact_box_first_for_every_account(tmp_path):
    answer = {"resume": card({**READ, "phone": PHONE}, [])}
    typed = {"0": f"  {PHONE} ", "1": EMAIL, "2": TOWN}
    cases = {
        "user": {"admin": False, "resumes": [card(READ, ["Phone not found."])],
                 "answers": {"/api/resumes/7/contact": answer},
                 "steps": [{"name": "saved", "type": typed, "save": True}]},
        "admin": {"admin": True, "resumes": [card(READ, ["Phone not found."])]},
        "too long": {"admin": False, "resumes": [card(READ, [])], "steps": [
            {"name": "refused", "type": {"0": "5" * 41}, "save": True}]},
        "refused": {"admin": False, "resumes": [card(READ, [])], "answers": {
            "/api/resumes/7/contact": {"error": "The phone box needs a phone number, like (555) 123-4567."}},
                    "steps": [{"name": "refused", "type": {"0": "call me"}, "save": True}]},
        "redrawn": {"admin": False, "resumes": [card(READ, [])],
                    "steps": [{"name": "again", "type": {"0": PHONE}, "open": True, "load": True}]},
    }
    seen = node_run(tmp_path, CONTACT_HARNESS, PROFILE_PAGE, cases)

    start = seen["user"]["start"]
    assert start["boxes"][0] == "contact-list"  # first among the boxes, for every account
    assert seen["admin"]["start"]["boxes"][:2] == ["contact-list", "link-list"]
    assert start["contact"] == {"text": f"{EMAIL} | {TOWN}", "hidden": False}
    assert start["checks"] == [["Phone not found."]]
    assert start["box"]["summary"] == "Contact (2 of 3)" and start["box"]["labels"] == ["Phone", "Email", "Town"]
    assert [value for value, _type, _most in start["box"]["inputs"]] == ["", EMAIL, TOWN]
    assert all(most is None for _value, _type, most in start["box"]["inputs"])  # a paste is never cut unseen
    # Save sends the three trimmed and as loaded; the card's contact line and its checks then show what was saved
    saved = seen["user"]["saved"]
    assert saved["calls"] == [["PUT", "/api/resumes/7/contact", {
        "phone": PHONE, "email": EMAIL, "location": TOWN,
        "loaded": {"phone": "", "email": EMAIL, "location": TOWN}}]]
    assert saved["contact"]["text"] == f"{EMAIL} | {PHONE} | {TOWN}"
    assert saved["checks"] == [] and saved["box"]["summary"] == "Contact (3 of 3)"
    assert saved["box"]["status"] == "Saved. New resumes and cover letters print these."
    refused = seen["too long"]["refused"]
    assert refused["calls"] == [] and refused["box"]["status"] == (
        "The phone box has 41 characters: a phone number can have up to 40.")
    assert seen["refused"]["refused"]["box"]["status"] == "The phone box needs a phone number, like (555) 123-4567."
    assert seen["refused"]["refused"]["contact"]["text"] == f"{EMAIL} | {TOWN}"
    # typed but not saved: kept when the cards are drawn again
    again = seen["redrawn"]["again"]
    assert again["calls"] == [["GET", "/api/resumes", None]] and again["box"]["open"]
    assert [value for value, _type, _most in again["box"]["inputs"]] == [PHONE, EMAIL, TOWN]


def test_the_page_checks_the_lengths_the_server_does(client):
    page = client.get("/profile").text
    assert (main.MAX_PHONE_CHARS, main.MAX_EMAIL_CHARS, main.MAX_TOWN_CHARS) == (40, 254, 80)
    assert f"const CONTACT_LIMITS = {{ phone: {main.MAX_PHONE_CHARS}, email: {main.MAX_EMAIL_CHARS}, " \
           f"location: {main.MAX_TOWN_CHARS} }};" in page
