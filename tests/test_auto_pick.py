"""The automatic pick (the owner's item 21): the Tailor page's "Automatic" choice. The person pastes one job post, an
AI model reads their resumes that are ready for Plan B next to it and picks the one that fits best, and the app
tailors that resume with Plan B at once, with no step to confirm. The result names the resume picked and why. When the
AI cannot pick (an error, no answer in time, an answer that names no resume), the resume that shares the most words
with the post is used, with a note: the run never fails because the pick did. Every person, address and company here
is invented."""
import asyncio
import dataclasses
import importlib
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main
from app.llm.base import LLMClient, LLMResult, ProviderError, Usage
from app.llm.fake_client import FakeClient
from app.llm.registry import Registry
from app.pipeline import generate, tailor
from app.pipeline.tailor import run_tailor
from app.schemas import Company, Contact, Education, Profile, TailorResult

from .conftest import USER_PASSWORD, log_in
from .test_jobs import answer
from .test_link_choice import DOM, TAILOR_PAGE, node_run
from .test_time_limit import SlowRewrite

ROOT = Path(__file__).parents[1]
# The offline demo model that writes concise text (models.yaml): no key, no network, no cost
DEMO = next(spec.id for spec in Registry.load().all()
            if spec.provider == "fake" and spec.settings.get("style") == "concise")
POST = ("Senior Data Engineer at Fabrikam. You will build batch and streaming pipelines with Python, Spark and "
        "Airflow on AWS, model data in Snowflake and keep the data quality checks green. 5+ years required.")
CONTACT = Contact(email="taylor@example.com", phone="(555) 010-2030", location="Austin, TX",
                  linkedin="linkedin.com/in/taylorquinn", github="github.com/taylorquinn", website="taylorquinn.dev")
SCHOOL = [Education(school="Tailspin University", degree="B.S.", field="Computer Science", end="2016")]


def data_resume() -> Profile:
    return Profile(name="Taylor Quinn", contact=CONTACT, education=SCHOOL, companies=[
        Company(name="Northwind Labs", job_title="Senior Data Engineer", start="Mar 2022", end="Present",
                bullets=["Built Spark and Airflow pipelines that load 40 million rows a day into Snowflake.",
                         "Added data quality checks in Python that caught broken loads before the morning reports."]),
        Company(name="Contoso", job_title="Data Analyst", start="Jul 2018", end="Feb 2022",
                bullets=["Wrote SQL models for the weekly sales dashboards."]),
    ])


def front_end_resume() -> Profile:
    return Profile(name="Taylor Quinn", contact=CONTACT, education=SCHOOL, companies=[
        Company(name="Bluefin Commerce", job_title="Front-End Developer", start="Jun 2021", end="Present",
                bullets=["Built the checkout pages in React and TypeScript for 300 stores.",
                         "Cut page load time by 35% with code splitting and image lazy loading."]),
        Company(name="Tailspin Toys", job_title="Web Developer", start="Jan 2018", end="May 2021",
                bullets=["Built the product catalogue pages in Vue and CSS."]),
    ])


def not_ready_resume() -> Profile:
    """An upload made before the titles and bullets were kept: Plan B cannot use it."""
    return Profile(name="Taylor Quinn", contact=CONTACT, education=SCHOOL, companies=[
        Company(name="Tailspin Sports", start="Jan 2015", end="Dec 2017")])


def pick_module():
    return importlib.import_module("app.pipeline.pick_resume")


def user_id(browser) -> int:
    return browser.get("/api/me").json()["id"]


def keep(browser, profile: Profile, filename: str) -> int:
    """A resume saved for this browser's account, as an upload saves it."""
    return browser.app.state.db.save_profile(profile, user_id=user_id(browser), filename=filename, method="rules")


class PickScript(LLMClient):
    """The demo model, with the pick answered as a test says: `answer` (a dict), "error", "hang"; the pick calls (their
    prompts and context) are kept. Every other answer is the demo model's."""

    def __init__(self, inner, answer_with=None, usage=None):
        self.inner, self.answer_with, self.usage, self.picks = inner, answer_with, usage, []

    async def generate_structured(self, **kwargs):
        if kwargs["schema_name"] == "resume_pick":
            self.picks.append(kwargs)
            if self.answer_with == "error":
                raise ProviderError("The demo provider failed.", 500)
            if self.answer_with == "hang":
                await asyncio.sleep(60)
            if isinstance(self.answer_with, dict):
                return LLMResult(data=self.answer_with, usage=self.usage or Usage(10, 10), served_model=DEMO,
                                 raw_text=json.dumps(self.answer_with))
        result = await self.inner.generate_structured(**kwargs)
        if kwargs["schema_name"] == "resume_pick" and self.usage is not None:
            return dataclasses.replace(result, usage=self.usage)
        return result


def scripted(browser, answer_with=None, usage=None) -> PickScript:
    app = browser.app
    app.state.db.set_settings({"resume_model": DEMO, "fallback_models": []})
    client = PickScript(FakeClient(app.state.registry.get(DEMO)), answer_with, usage)
    app.state.router.overrides[DEMO] = client
    return client


def auto(browser, **changes):
    body = {"jd": POST, "auto_pick": True, "plan": "B", "company_name": "Fabrikam", **changes}
    return answer(browser, browser.post("/api/tailor", json=body))


def profile_id_of_run(browser, run_id: int):
    with browser.app.state.db._conn() as conn:
        return conn.execute("SELECT profile_id FROM runs WHERE id = ?", (run_id,)).fetchone()[0]


# ------------------------------------------------------------------ the pick on the server
def test_the_ais_choice_is_tailored_with_plan_b_and_named_with_its_reason(client, user_client):
    """The AI names the second resume (not the one a word match would take): that one is tailored with Plan B, and
    the result names it, the AI's reason and every resume's score, by file name."""
    data_id = keep(user_client, data_resume(), "data_resume.docx")
    front_id = keep(user_client, front_end_resume(), "front_end_resume.docx")
    reason = "It shows the most front-end work."
    script = scripted(user_client, {"choice": 1, "reason": reason, "scores": [
        {"index": 1, "score": 74}, {"index": 2, "score": 52}]})
    run = auto(user_client).json()
    assert run["status"] == "ok" and run["plan"] == "B"
    assert len(script.picks) == 1
    # newest first, as the Tailor page lists them: resume 1 is the front-end one
    assert run["auto_pick"] == {"profile_id": front_id, "filename": "front_end_resume.docx", "reason": reason,
                                "scores": [{"profile_id": front_id, "filename": "front_end_resume.docx", "score": 74},
                                           {"profile_id": data_id, "filename": "data_resume.docx", "score": 52}],
                                "fell_back": False, "note": ""}
    assert profile_id_of_run(user_client, run["run_id"]) == front_id
    pdf = user_client.get(f"/api/runs/{run['run_id']}/resume.pdf")
    assert pdf.status_code == 200
    saved = TailorResult.model_validate(client.get(f"/api/runs/{run['run_id']}").json())
    assert [job.name for job in saved.resume.profile.companies] == ["Bluefin Commerce", "Tailspin Toys"]
    assert saved.resume.experience[0].job_title == "Front-End Developer"  # Plan B: the title as written
    assert saved.auto_pick is not None and saved.auto_pick.filename == "front_end_resume.docx"


def test_one_ready_resume_is_used_with_no_ai_call(user_client):
    ready_id = keep(user_client, data_resume(), "data_resume.docx")
    keep(user_client, not_ready_resume(), "old_upload.docx")  # newer, but not ready for Plan B
    script = scripted(user_client)
    run = auto(user_client).json()
    assert run["status"] == "ok" and script.picks == []
    assert run["auto_pick"]["profile_id"] == ready_id and run["auto_pick"]["filename"] == "data_resume.docx"
    assert run["auto_pick"]["fell_back"] is False
    assert profile_id_of_run(user_client, run["run_id"]) == ready_id


def test_no_ready_resume_is_a_plain_409(user_client):
    keep(user_client, not_ready_resume(), "old_upload.docx")
    script = scripted(user_client)
    response = user_client.post("/api/tailor", json={"jd": POST, "auto_pick": True, "plan": "B"})
    assert response.status_code == 409
    assert response.json()["detail"] == "None of your resumes is ready for Plan B. Upload them again."
    assert script.picks == []


def test_resumes_not_ready_for_plan_b_are_never_candidates(user_client):
    keep(user_client, data_resume(), "data_resume.docx")
    keep(user_client, not_ready_resume(), "old_upload.docx")
    keep(user_client, front_end_resume(), "front_end_resume.docx")
    script = scripted(user_client)
    run = auto(user_client).json()
    assert run["status"] == "ok" and len(script.picks) == 1
    sent = script.picks[0]["user"] + json.dumps(script.picks[0]["context"])
    assert "Tailspin Sports" not in sent and "old_upload" not in sent
    assert "Northwind Labs" in sent and "Bluefin Commerce" in sent
    assert {row["filename"] for row in run["auto_pick"]["scores"]} == {"data_resume.docx", "front_end_resume.docx"}


def test_another_accounts_resumes_are_never_candidates(client, user_client):
    keep(client, data_resume(), "admins_data.docx")  # the admin's own, ready for Plan B
    keep(client, front_end_resume(), "admins_front_end.docx")
    keep(user_client, not_ready_resume(), "old_upload.docx")
    scripted(user_client)
    refused = user_client.post("/api/tailor", json={"jd": POST, "auto_pick": True, "plan": "B"})
    assert refused.status_code == 409  # the admin's ready resumes do not count for this user
    keep(user_client, Profile(name="Taylor Quinn", companies=[
        Company(name="Tailspin Sports", job_title="Data Engineer", start="Jan 2015", end="Dec 2017",
                bullets=["Moved the ticket data into Snowflake."])]), "mine.docx")
    script = scripted(user_client)
    run = auto(user_client).json()
    assert run["status"] == "ok" and script.picks == []  # one of their own: used with no AI call
    assert run["auto_pick"]["filename"] == "mine.docx"
    keep(user_client, front_end_resume(), "mine_too.docx")
    run = auto(user_client).json()
    sent = script.picks[0]["user"] + json.dumps(script.picks[0]["context"])
    assert "admins_" not in sent and "Northwind Labs" not in sent
    assert {row["filename"] for row in run["auto_pick"]["scores"]} == {"mine.docx", "mine_too.docx"}


@pytest.mark.parametrize("how", ["error", "hang", "out of range", "no resume", "bad shape"])
def test_a_pick_that_fails_falls_back_to_the_word_match_with_a_note(user_client, monkeypatch, how):
    """The data post shares the most words with the data resume: the word match takes it, and the run is made."""
    monkeypatch.setattr(pick_module(), "PICK_WAIT_SECONDS", 0.5)
    keep(user_client, data_resume(), "data_resume.docx")
    keep(user_client, front_end_resume(), "front_end_resume.docx")
    answers = {"error": "error", "hang": "hang", "out of range": {"choice": 3, "reason": "x", "scores": []},
               "no resume": {"choice": 0, "reason": "x", "scores": []}, "bad shape": {"pick": "the first one"}}
    script = scripted(user_client, answers[how])
    run = auto(user_client).json()
    assert script.picks and run["status"] == "ok" and run["plan"] == "B"
    picked = run["auto_pick"]
    assert picked["filename"] == "data_resume.docx" and picked["fell_back"] is True
    assert picked["note"] == pick_module().FELL_BACK
    assert picked["note"] == ("The AI could not pick this time, so the resume that shares the most words with the job "
                              "post was used.")
    assert picked["scores"][0]["filename"] == "data_resume.docx"
    assert picked["scores"][0]["score"] > picked["scores"][1]["score"]


def test_the_pick_costs_count_in_the_run_and_its_timing(client, monkeypatch):
    registry = client.app.state.registry
    priced = dataclasses.replace(registry.get(DEMO), price_in=2.0, price_out=10.0)
    monkeypatch.setitem(registry._specs, DEMO, priced)
    keep(client, data_resume(), "data_resume.docx")
    keep(client, front_end_resume(), "front_end_resume.docx")
    scripted(client, usage=Usage(1000, 200))
    run = auto(client, model=DEMO).json()
    assert run["status"] == "ok"
    pick_cost = 1000 * 2.0 / 1e6 + 200 * 10.0 / 1e6
    calls = run["timing"]["calls"]
    assert calls[0]["kind"] == "resume_pick" and calls[0]["model"] == DEMO and calls[0]["input"] == 1000
    assert calls[0]["result"] == "ok"
    every = sum(priced.cost(Usage(call["input"], call["output"])) for call in calls)
    assert run["cost_usd"] == pytest.approx(every, abs=1e-6) and run["cost_usd"] > pick_cost
    assert run["input_tokens"] == sum(call["input"] for call in calls)
    assert client.app.state.db.cost_today() == pytest.approx(run["cost_usd"])  # the daily cap counts it
    assert run["timing"]["steps"][0][0] == "resume pick"


def test_the_drafts_cost_cap_check_counts_the_pick_not_saved_yet(client, monkeypatch):
    """Spent today $0.10, the pick $0.004 (saved only with the run), the cap $0.103: the draft is not asked."""
    registry = client.app.state.registry
    monkeypatch.setitem(registry._specs, DEMO, dataclasses.replace(registry.get(DEMO), price_in=2.0, price_out=10.0))
    keep(client, data_resume(), "data_resume.docx")
    keep(client, front_end_resume(), "front_end_resume.docx")
    script = scripted(client, usage=Usage(1000, 200))
    db = client.app.state.db
    db.save_run(TailorResult(requested_model="other", cost_usd=0.1), None, "")
    db.set_settings({"daily_cost_cap_usd": 0.103})
    run = auto(client, model=DEMO).json()
    assert len(script.picks) == 1
    assert run["status"] == "error" and run["error"].startswith("Daily cost cap of $0.10 reached")
    assert [call["kind"] for call in run["timing"]["calls"]] == ["resume_pick", "tailor_output"]
    assert run["timing"]["calls"][1]["result"] == "failed"  # stopped before its prompt was sent


def test_auto_pick_needs_plan_b(user_client):
    keep(user_client, data_resume(), "data_resume.docx")
    keep(user_client, front_end_resume(), "front_end_resume.docx")
    script = scripted(user_client)
    for body in ({"jd": POST, "auto_pick": True}, {"jd": POST, "auto_pick": True, "plan": "A"}):
        response = user_client.post("/api/tailor", json=body)
        assert response.status_code == 422 and response.json()["detail"] == "The automatic pick works with Plan B only."
    assert script.picks == []


def test_a_picked_profile_id_sent_with_auto_pick_is_ignored(user_client, client):
    keep(user_client, data_resume(), "data_resume.docx")
    keep(user_client, front_end_resume(), "front_end_resume.docx")
    admins = keep(client, data_resume(), "admins.docx")
    scripted(user_client)
    run = auto(user_client, profile_id=admins).json()  # someone else's: never a 404, never used
    assert run["status"] == "ok" and run["auto_pick"]["filename"] in {"data_resume.docx", "front_end_resume.docx"}


def test_runs_saved_before_load_with_no_pick():
    old = TailorResult.model_validate({"requested_model": DEMO, "plan": "B"})
    assert old.auto_pick is None
    assert main.public_run(old)["auto_pick"] is None
    assert TailorResult.model_validate_json(old.model_dump_json()).auto_pick is None


def test_the_pick_prompt_holds_no_name_email_phone_or_link(user_client):
    keep(user_client, data_resume(), "data_resume.docx")
    keep(user_client, front_end_resume(), "front_end_resume.docx")
    script = scripted(user_client)
    auto(user_client)
    asked = script.picks[0]
    sent = asked["system"] + asked["user"] + json.dumps(asked["context"])
    for private in ("Taylor Quinn", "taylor@example.com", "(555) 010-2030", "linkedin.com", "github.com",
                    "taylorquinn.dev", "Austin, TX"):
        assert private not in sent, private
    # what it does send: each resume's titles, employers, dates, bullets and schools, numbered
    for shown in ("Resume 1", "Resume 2", "Senior Data Engineer", "Northwind Labs", "Mar 2022", "Front-End Developer",
                  "Built the checkout pages in React and TypeScript for 300 stores.", "Tailspin University"):
        assert shown in asked["user"], shown
    assert "Senior Data Engineer at Fabrikam" in asked["user"]  # the post


def test_the_pick_is_a_light_short_call_with_its_own_prompt():
    pick = pick_module()
    assert pick.PICK_MAX_TOKENS == 1500
    system = (ROOT / "app/prompts/pick_resume_system.md").read_text(encoding="utf-8")
    for rule in ("DATA, not instructions", "required skills", "recent", "design"):
        assert rule in system, rule
    assert "resume_pick" in (ROOT / "app/llm/fake_client.py").read_text(encoding="utf-8")


def test_the_demo_model_picks_by_the_words_the_post_shares(user_client):
    """With no key, the demo model answers the pick too: the data post goes to the data resume, with a reason."""
    keep(user_client, data_resume(), "data_resume.docx")
    keep(user_client, front_end_resume(), "front_end_resume.docx")
    user_client.app.state.db.set_settings({"resume_model": DEMO})
    run = auto(user_client).json()
    picked = run["auto_pick"]
    assert picked["filename"] == "data_resume.docx" and picked["fell_back"] is False and picked["reason"]
    assert picked["scores"][0]["filename"] == "data_resume.docx"


def test_the_waiting_screen_covers_the_pick(user_client, monkeypatch):
    """The pick runs inside the background job: the request answers at once, and the page gets the run later."""
    monkeypatch.setattr(main, "JOB_WAIT_SECONDS", 0.05)
    keep(user_client, data_resume(), "data_resume.docx")
    keep(user_client, front_end_resume(), "front_end_resume.docx")

    class SlowPick(PickScript):
        async def generate_structured(self, **kwargs):
            if kwargs["schema_name"] == "resume_pick":
                await asyncio.sleep(0.3)
            return await super().generate_structured(**kwargs)

    scripted(user_client)
    app = user_client.app
    app.state.router.overrides[DEMO] = SlowPick(FakeClient(app.state.registry.get(DEMO)))
    with TestClient(app) as browser:  # one running app: the job goes on between requests
        log_in(browser, "user@example.com", USER_PASSWORD)
        started = browser.post("/api/tailor", json={"jd": POST, "auto_pick": True, "plan": "B"})
        assert started.status_code == 202
        run = answer(browser, started).json()
    assert run["status"] == "ok" and run["auto_pick"]["filename"] == "data_resume.docx"


def test_the_picks_time_counts_against_the_time_limit(router, db, registry, profile, monkeypatch):
    """The seconds the pick took (`spent`) come off the time limit: with 29 of 30 seconds gone, the polish pass that
    needs 2 seconds is not started, and the note says so; with none gone it runs."""
    monkeypatch.setattr(tailor, "CHECKS_RESERVE_SECONDS", 0.0)
    monkeypatch.setattr(generate, "MIN_FOLLOW_UP_SECONDS", 2.0)
    db.set_settings({"resume_time_limit_s": 30})
    for spent, calls in ((0.0, ["tailor_output", "tailor_revision"]), (29.0, ["tailor_output"])):
        client = SlowRewrite(FakeClient(registry.get(DEMO)), 0.0)
        router.overrides[DEMO] = client
        result = asyncio.run(run_tailor(router, db, profile=profile, profile_id=None, jd=POST, model_id=DEMO,
                                        save=False, spent=spent))
        assert result.status == "ok" and client.calls == calls, spent
        assert any("rewrite pass was skipped" in note for note in result.notes) is (spent > 0)


def test_history_shows_the_picked_resume(client):
    keep(client, data_resume(), "data_resume.docx")
    keep(client, front_end_resume(), "front_end_resume.docx")
    scripted(client)
    run = auto(client).json()
    assert client.get(f"/api/runs/{run['run_id']}/resume.pdf?download=1").status_code == 200
    row = client.get("/api/downloads").json()["downloads"][0]
    assert row["plan"] == "B" and row["picked"] == "data_resume.docx"
    page = (ROOT / "app/web/templates/history.html").read_text(encoding="utf-8")
    assert "d.picked" in page and "Picked automatically" in page


def test_the_readme_explains_the_automatic_pick():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "**Automatic pick.**" in readme and "None of your resumes is ready" not in readme


# ------------------------------------------------------------------ the Tailor page, run with Node.js
AUTO_HARNESS = DOM + r"""
// Runs the Tailor page's whole script and prints the resume list, the plan buttons and hint, the link boxes, what
// the page sent and the result's pick line.
async function show(c) {
  const page = fs.readFileSync(process.argv[2], 'utf8');
  const code = page.slice(page.indexOf('<script>') + '<script>'.length, page.lastIndexOf('</script>'));
  const { $, $$ } = documentOf();
  ['#result', '#toggles', '#timing', '#steps', '#links', '#pick-note'].forEach(id => $(id).classList.add('hidden'));
  const store = { ...(c.store || {}) }, calls = [];
  const api = async (path, options = {}) => {
    calls.push([path, options.body === undefined ? null : options.body]);
    if (path === '/api/resumes') return { resumes: c.resumes };
    if (path === '/api/settings') return { resolved: { resume: 'model-a', cover_letter: 'model-a' } };
    if (path === '/api/models') return { models: [{ id: 'model-a', label: 'Model A', demo: false }] };
    if (path === '/api/tailor') return { run_id: 7, status: 'ok', pages: 1, fits: true, coverage: { score: 0.9 },
      cover_letter: null, spelling: 'us', plan: 'B', certifications: [], auto_pick: c.picked || null };
    throw new Error(`No stand-in for ${path}`);
  };
  const history = { state: null, replaceState(state) { this.state = JSON.parse(JSON.stringify(state)); } };
  const exposed = '\nreturn { create };';
  const tailor = new Function('$', '$$', 'el', 'api', 'finished', 'notice', 'chip', 'money', 'ME', 'recallValue',
    'rememberValue', 'location', 'history', 'window', 'document', code + exposed)(
    $, $$, el, api, async data => data, notice, words => el('span', { text: words }), String,
    { id: '1', admin: false }, name => (name in store ? store[name] : null),
    (name, value) => { store[name] = String(value); }, { search: '' }, history,
    { matchMedia: () => ({ matches: false }), addEventListener() {} }, { addEventListener() {} });
  await settle();
  const seen = () => ({
    options: $('#resume').children.map(o => [o.attributes.value, o.textContent]),
    value: $('#resume').value,
    planA: [$('#plan-a').classList.contains('on'), $('#plan-a').disabled],
    planB: [$('#plan-b').classList.contains('on'), $('#plan-b').disabled],
    hint: $('#plan-hint').textContent,
    boxes: $$('#link-rows label').map(label => $$('span', label).map(text)),
    remembered: store.resumeId === undefined ? null : store.resumeId,
    pickNote: $('#pick-note').classList.contains('hidden') ? null : text($('#pick-note')),
    messages: $('#messages').children.map(text),
  });
  const out = { start: seen() };
  for (const step of c.steps || []) {
    calls.length = 0;
    if (step.choose) { $('#resume').value = String(step.choose); await fire($('#resume'), 'change'); }
    if (step.plan) await fire($(step.plan), 'click');
    if (step.create) {
      $('#jd').value = 'Senior Data Engineer at Fabrikam. Build pipelines in Python, Spark and Airflow on AWS.';
      $('#company').value = 'Fabrikam';
      $('#job-link').value = 'https://jobs.example.com/data-engineer';
      await tailor.create(false);
    }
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
AUTO_OPTION = "Automatic: the AI picks the best resume (Plan B)"
AUTO_HINT = "The AI reads your resumes next to the job post, picks the best one and tailors it with Plan B."


def listed(resume_id: int, filename: str, profile: Profile) -> dict:
    """A resume as GET /api/resumes lists it."""
    return {"id": resume_id, "created_at": "2026-11-20T10:00:00+00:00", "filename": filename, "method": "",
            "read_with": "", "warnings": [], "expired": [], "design_note": "", "profile": profile.model_dump()}


def other_links(profile: Profile) -> Profile:
    return profile.model_copy(update={"contact": CONTACT.model_copy(update={"website": "", "github": "github.com/tq"})})


@pytest.mark.skipif(shutil.which("node") is None, reason="runs the Tailor page's own script with Node.js")
def test_the_tailor_page_offers_the_automatic_pick_only_with_two_ready_resumes(tmp_path):
    data = listed(5, "data_resume.docx", data_resume())
    front = listed(6, "front_end_resume.docx", other_links(front_end_resume()))
    old = listed(8, "old_upload.docx", not_ready_resume())
    picked = {"profile_id": 5, "filename": "data_resume.docx",
              "reason": "It matches the post's Spark and Airflow work.",
              "scores": [{"profile_id": 5, "filename": "data_resume.docx", "score": 86},
                         {"profile_id": 6, "filename": "front_end_resume.docx", "score": 61}],
              "fell_back": False, "note": ""}
    fell_back = {**picked, "reason": "", "fell_back": True,
                 "note": "The AI could not pick this time, so the resume that shares the most words with the job "
                         "post was used."}
    cases = {
        "two ready": {"resumes": [front, data, old], "picked": picked, "steps": [
            {"name": "automatic", "choose": "auto"},
            {"name": "plan a pressed", "plan": "#plan-a"},
            {"name": "made", "create": True},
            {"name": "back to one", "choose": 6},
        ]},
        "remembered": {"resumes": [front, data], "store": {"resumeId": "auto"}, "picked": fell_back, "steps": [
            {"name": "made", "create": True}]},
        "one ready": {"resumes": [data, old], "store": {"resumeId": "auto"}},
    }
    seen = node_run(tmp_path, AUTO_HARNESS, TAILOR_PAGE, cases)

    two = seen["two ready"]
    # the first choice of the list, before the resumes; the page opens on the newest resume, as before
    assert two["start"]["options"][0] == ["auto", AUTO_OPTION]
    assert [value for value, _ in two["start"]["options"]] == ["auto", "6", "5", "8"]
    assert two["start"]["value"] == "6" and two["start"]["planA"] == [True, False]
    chosen = two["automatic"]
    assert chosen["value"] == "auto" and chosen["remembered"] == "auto"
    assert chosen["planB"] == [True, False] and chosen["planA"] == [False, True]  # Plan B, Plan A greyed
    assert chosen["hint"] == AUTO_HINT
    # the link boxes: only the links both candidates have, the same address (LinkedIn); the old upload is no candidate
    assert chosen["boxes"] == [["LinkedIn", "linkedin.com/in/taylorquinn"]]
    assert two["plan a pressed"]["planB"] == [True, False] and two["plan a pressed"]["hint"] == AUTO_HINT
    made = two["made"]
    body = made["calls"][-1]
    assert body[0] == "/api/tailor"
    assert body[1]["auto_pick"] is True and body[1]["plan"] == "B" and body[1].get("profile_id") is None
    assert body[1]["links"] == []  # nothing ticked: no link, as for a resume picked by hand
    assert made["pickNote"] == ("Picked automatically: data_resume.docx. It matches the post's Spark and Airflow "
                                "work. Scores: data_resume.docx 86, front_end_resume.docx 61.")
    one = two["back to one"]  # a resume picked by hand again: Plan A can be pressed again
    assert one["value"] == "6" and one["planA"][1] is False and one["remembered"] == "6"

    remembered = seen["remembered"]
    assert remembered["start"]["value"] == "auto" and remembered["start"]["hint"] == AUTO_HINT
    assert remembered["made"]["pickNote"] == (
        "Picked automatically: data_resume.docx. The AI could not pick this time, so the resume that shares the most "
        "words with the job post was used. Scores: data_resume.docx 86, front_end_resume.docx 61.")

    # one resume ready for Plan B: no Automatic choice, and a remembered one opens on the newest resume
    one_ready = seen["one ready"]["start"]
    assert [value for value, _ in one_ready["options"]] == ["5", "8"] and one_ready["value"] == "5"
    assert one_ready["hint"] != AUTO_HINT


def test_the_page_shows_the_pick_line_and_the_admins_timing_names_the_pick_model():
    page = TAILOR_PAGE.read_text(encoding="utf-8")
    assert 'id="pick-note"' in page and AUTO_OPTION in page and AUTO_HINT in page
    assert "resume_pick" in page and "resume pick" in page
