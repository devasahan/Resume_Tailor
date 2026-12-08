"""The scan of a pasted job post (company, work mode, salary) answers at once from plain rules; only a field the rules
could not find is asked of the AI afterwards, once, with the cheapest reader model and little thinking. With Settings >
Base-resume reader "Rules only" no model is ever asked. Every post, person and company here is invented."""
import asyncio
import shutil
import time

import pytest

from app.llm.base import LLMClient, LLMResult, ProviderError, Usage
from app.llm.registry import ModelSpec
from app.parsing.job_post import read_job_facts
from app.pipeline import job_facts
from app.schemas import TailorResult

from .test_link_choice import DOM, TAILOR_PAGE, node_run

DUTIES = ("You will build and run the services behind our products, review code, mentor engineers and work with "
          "product managers on the roadmap. We value clear writing, steady delivery and kind reviews.\n")

# (post, company, work mode, work mode detail, salary): what the rules read
POSTS = [
    ("Senior Backend Engineer at Northwind Labs\nLocation: Remote (US only)\n\n" + DUTIES
     + "Salary: $140,000 - $180,000 per year.",
     "Northwind Labs", "Remote", "US only", "$140,000 - $180,000 per year"),
    ("Company: Contoso\nRole: Data Engineer\n" + DUTIES
     + "This is a hybrid role with 3 days a week in our Seattle office. Pay: $120k–$150k per year.",
     "Contoso", "Hybrid", "3 days a week in our Seattle office", "$120k–$150k per year"),
    ("About Fabrikam\nFabrikam builds scheduling tools for clinics.\n\n" + DUTIES
     + "On-site in Denver, Colorado. £55,000 - £65,000 per annum.",
     "Fabrikam", "On-site", "", "£55,000 - £65,000 per annum"),
    ("Bluefin Commerce is hiring a Senior Frontend Engineer!\n" + DUTIES + "Fully remote. €70k - €85k a year.",
     "Bluefin Commerce", "Remote", "", "€70k - €85k a year"),
    ("Join Tailspin Toys as a Platform Engineer.\n" + DUTIES
     + "Hybrid: two days per week in the office. $55 - $70 an hour.",
     "Tailspin Toys", "Hybrid", "two days per week in the office", "$55 - $70 an hour"),
    ("Senior Data Analyst\n" + DUTIES
     + "You will partner with remote teams across time zones. We raised a $50M Series B last year.",
     "", "Not stated", "", ""),
    ("At Contoso, we build payroll software for small shops.\n" + DUTIES + "This position is remote. $45/hr.",
     "Contoso", "Remote", "", "$45/hr"),
    ("Northwind Labs is looking for a Machine Learning Engineer to join our search team.\n" + DUTIES
     + "Hybrid (3 days in office, Tuesday to Thursday). Compensation: $165K - $195K/year plus equity.",
     "Northwind Labs", "Hybrid", "3 days in office", "$165K - $195K/year"),
    ("Employer: Fabrikam Health\nPosition: Site Reliability Engineer\n" + DUTIES
     + "This is an on-site role at our Leeds office. Salary: £48k–£58k per year.",
     "Fabrikam Health", "On-site", "", "£48k–£58k per year"),
    ("We are Tailspin Toys, a games studio in Montreal.\n" + DUTIES
     + "We work in the office every day. Salary: $90,000 - $105,000 a year.",
     "Tailspin Toys", "On-site", "", "$90,000 - $105,000 a year"),
    ("Senior QA Engineer\nWhy you'll love it here: the Contoso Pharma team ships every week.\n" + DUTIES
     + "We are a remote-first company. USD 95,000 - 115,000 per year. Apply: careers@contosopharma.com",
     "Contoso Pharma", "Remote", "", "USD 95,000 - 115,000 per year"),
    ("Company name: Northwind Traders\nWork model: Hybrid, 2-3 days a week on site.\n" + DUTIES
     + "Base salary range: $130,000 to $155,000 annually.",
     "Northwind Traders", "Hybrid", "2-3 days a week on site", "$130,000 to $155,000 annually"),
    ("Fabrikam is seeking a Payroll Specialist.\n" + DUTIES
     + "This role is 100% in office in Austin, TX. Pay: $28 - $34 per hour.",
     "Fabrikam", "On-site", "", "$28 - $34 per hour"),
    ("About Bluefin Commerce:\nWe sell garden tools online.\n" + DUTIES
     + "Remote within the EU. Salary: €60.000 – €72.000 per year.",
     "Bluefin Commerce", "Remote", "", "€60.000 – €72.000 per year"),
    ("Senior Game Designer at Tailspin Toys (Montreal)\n" + DUTIES
     + "Hybrid, three days per week in our Montreal studio. $110k-$125k + bonus.",
     "Tailspin Toys", "Hybrid", "three days per week in our Montreal studio", "$110k-$125k"),
    ("Contoso Ltd. is hiring!\nSenior Accountant\n" + DUTIES
     + "Remote: No. This role is based in our Dublin office five days a week. €75,000 per year.",
     "Contoso Ltd", "On-site", "", "€75,000 per year"),
    ("Company: Northwind Labs\nSenior Support Engineer\n" + DUTIES + "Salary: $90,000",
     "Northwind Labs", "Not stated", "", "$90,000"),
    ("Fabrikam is hiring warehouse leads.\n" + DUTIES + "On-site. $22.50/hour.",
     "Fabrikam", "On-site", "", "$22.50/hour"),
    ("Join us at Bluefin Commerce, the online shop for garden tools.\n" + DUTIES
     + "Hybrid (2 days/week in office). £40k-£50k.",
     "Bluefin Commerce", "Hybrid", "2 days/week in office", "£40k-£50k"),
    ("About the role\nWe build wooden toys for schools.\n" + DUTIES + "Remote OK. Up to £60,000 a year.",
     "", "Remote", "", "£60,000 a year"),
    ("Senior Python Engineer at Contoso\nWe use Python at Scale for retail data.\n" + DUTIES
     + "Experience at AWS is a plus. Work from home.",
     "Contoso", "Remote", "", ""),
    ("Customer Success Lead\n" + DUTIES
     + "You will support remote customers by phone. This role is in-office in Austin. Pay: $60,000 - $70,000 yearly.",
     "", "On-site", "", "$60,000 - $70,000 yearly"),
    ("Tailspin Toys\nCareers\n\nSenior Mobile Engineer\n" + DUTIES
     + "Write to jobs@tailspintoys.com with questions. Hybrid working. €4,000 - €5,000 per month.",
     "Tailspin Toys", "Hybrid", "", "€4,000 - €5,000 per month"),
    ("Company: an award-winning toy maker\nAbout Tailspin Toys\n" + DUTIES  # a label with no name: the next rule
     + "Not a remote role: you work from our Leeds studio. Signing bonus: $5,000.",
     "Tailspin Toys", "On-site", "", ""),
    ("Senior Data Engineer at Fabrikam. You will build our billing pipelines.\n" + DUTIES  # a name ends at its dot
     + "Hybrid, 2 days per week at our Lisbon office. Salary: €65,000 - €80,000 per year.",
     "Fabrikam", "Hybrid", "2 days per week at our Lisbon office", "€65,000 - €80,000 per year"),
]


def read(post: str) -> tuple:
    found = read_job_facts(post)
    return found.company, found.work_mode, found.work_mode_detail, found.salary


@pytest.mark.parametrize("post", POSTS, ids=[f"post{i}" for i in range(len(POSTS))])
def test_the_rules_read_company_work_mode_and_salary(post):
    assert read(post[0]) == post[1:]


def best_of_three(text: str) -> float:
    took = []
    for _ in range(3):
        started = time.perf_counter()
        read_job_facts(text)
        took.append(time.perf_counter() - started)
    return min(took)


def test_each_post_is_read_in_under_50_ms():
    assert len(POSTS) >= 20
    slowest = max(best_of_three(post[0]) for post in POSTS)
    assert slowest < 0.05, f"{slowest * 1000:.1f} ms"


# 20,000 characters (the most a post may have) made to trip patterns that would retry at every position: each is
# read in under 50 ms, which only a reading that grows with the length (not its square) manages
CRAFTED = {
    "digits": "1" * 20000, "dollars": "$1" * 10000, "commas": "1," * 10000, "dots": "1." * 10000,
    "ranges": "$1 - " * 4000, "euros after": "1 € - " * 3333, "at names": "at Aa " * 3333,
    "capitals": "Aa " * 6666, "about": "About " * 3333, "hiring": "Aa is " * 3333, "hosts": "@a." * 6666,
    "hybrid days": "hybrid 3 days a week " * 952, "company line": "Company: " + "A" * 19991,
    "spaces": " " * 20000, "newlines": "\n" * 20000, "dashes": "-" * 20000, "k amounts": "$1k" * 6666,
    "per": "$1 per " * 2857, "remote": "remote " * 2857, "we are": "We are " * 2857,
    "addresses and names": "@abcd.com Abcx " * 1333,
}


@pytest.mark.parametrize("name", list(CRAFTED))
def test_a_crafted_long_post_is_read_in_linear_time(name):
    text = CRAFTED[name]
    assert 19000 <= len(text) <= 20000
    took = best_of_three(text)
    assert took < 0.05, f"{name}: {took * 1000:.1f} ms"


def test_the_demo_model_reads_with_the_same_rules():
    from app.llm import fake_client

    post = POSTS[1][0]
    assert fake_client.job_facts(post) == read_job_facts(post).model_dump()
    assert fake_client.guess_company("Senior Python Engineer at Python\n" + DUTIES) == ""  # a keyword is no company


# ------------------------------------------------------------------ the route
def facts(client, jd, fill=False):
    return client.post("/api/job-facts", json={"jd": jd, "fill": fill} if fill else {"jd": jd})


class Stub(LLMClient):
    """A model that answers with `answer` (or raises it, or waits `delay` seconds first), counting its calls."""

    def __init__(self, answer, delay=0.0):
        self.answer, self.delay, self.calls, self.max_tokens = answer, delay, 0, []

    async def generate_structured(self, **kwargs):
        self.calls += 1
        self.max_tokens.append(kwargs["max_tokens"])
        await asyncio.sleep(self.delay)
        if isinstance(self.answer, Exception):
            raise self.answer
        return LLMResult(data=self.answer, usage=Usage(900, 60), served_model="stub")


AI = {"company": "Bluefin Commerce", "work_mode": "On-site", "work_mode_detail": "", "salary": "$1 - $2 per hour"}
NAMED = POSTS[1][0]  # every field found by the rules
NO_COMPANY = "Senior Product Designer - Bluefin Commerce\n" + DUTIES + "Hybrid, 2 days a week in office. $95k - $110k."


def stub(client, answer=AI, delay=0.0) -> Stub:
    """The model a fill asks: the cheapest reader model (Automatic: in tests, the demo's; the tests' app starts with
    "Rules only")."""
    assert client.put("/api/settings", json={"parser_model": None}).status_code == 200
    made = Stub(answer, delay)
    client.app.state.router.overrides["demo-concise"] = made
    return made


def jobs_rows(client):
    return [run for run in client.app.state.db.list_runs() if run["task"] == "job_facts"]


def test_the_rules_answer_at_once_and_say_what_is_missing(client):
    model = stub(client)
    started = time.perf_counter()
    answer = facts(client, NO_COMPANY).json()
    assert time.perf_counter() - started < 1
    assert answer == {"company": "", "work_mode": "Hybrid", "work_mode_detail": "2 days a week in office",
                      "salary": "$95k - $110k", "from_rules": ["work_mode", "salary"], "from_ai": [],
                      "missing": ["company"], "fill": True, "note": ""}
    found = facts(client, NAMED).json()
    assert found["company"] == "Contoso" and found["missing"] == [] and found["fill"] is False
    assert found["from_rules"] == ["company", "work_mode", "salary"]
    assert model.calls == 0 and jobs_rows(client) == []  # the rules cost nothing


def test_the_fill_asks_only_for_what_the_rules_missed(client):
    model = stub(client)
    filled = facts(client, NO_COMPANY, fill=True).json()
    # the company comes from the AI; what the rules found stays, whatever the AI says about it
    assert filled == {"company": "Bluefin Commerce", "work_mode": "Hybrid",
                      "work_mode_detail": "2 days a week in office", "salary": "$95k - $110k",
                      "from_rules": ["work_mode", "salary"], "from_ai": ["company"], "missing": [], "fill": False, "note": ""}
    assert model.calls == 1 and model.max_tokens[0] <= job_facts.FILL_MAX_TOKENS
    rows = jobs_rows(client)  # counted in Spent today and the daily cost cap, as before
    assert len(rows) == 1 and rows[0]["input_tokens"] == 900 and rows[0]["output_tokens"] == 60
    # the same post again: from memory, no second call
    assert facts(client, "  " + NO_COMPANY + "\n", fill=True).json() == filled and model.calls == 1
    # a post the rules read whole: nothing is asked
    assert facts(client, NAMED, fill=True).json()["from_ai"] == [] and model.calls == 1


def test_an_ai_that_finds_nothing_more_leaves_the_field_missing(client):
    stub(client, {"company": "", "work_mode": "Not stated", "work_mode_detail": "", "salary": ""})
    answer = facts(client, NO_COMPANY, fill=True).json()
    assert answer["company"] == "" and answer["missing"] == ["company"] and answer["from_ai"] == []


def test_rules_only_never_asks_a_model(client):
    model = stub(client)
    client.put("/api/settings", json={"parser_model": "rules"})
    first = facts(client, NO_COMPANY).json()
    assert first["fill"] is False and first["missing"] == ["company"]
    asked = facts(client, NO_COMPANY, fill=True).json()
    assert asked["company"] == "" and asked["note"] == "" and model.calls == 0 and jobs_rows(client) == []


@pytest.mark.parametrize("answer, delay, note", [
    (ProviderError("HTTP 503 from the provider", 503, busy=True), 0.0, "could not look"),
    ({"company": 7}, 0.0, "could not look"),  # an unusable answer: not asked again
    (AI, 5.0, "took too long"),
])
def test_a_failing_or_slow_model_gives_the_rules_answer_and_a_short_note(client, monkeypatch, answer, delay, note):
    monkeypatch.setattr(job_facts, "FILL_TIMEOUT_SECONDS", 0.2)
    model = stub(client, answer, delay)
    started = time.perf_counter()
    response = facts(client, NO_COMPANY, fill=True)
    assert time.perf_counter() - started < 3
    assert response.status_code == 200 and model.calls == 1  # one attempt, no busy rounds
    body = response.json()
    assert body["work_mode"] == "Hybrid" and body["salary"] == "$95k - $110k" and body["company"] == ""
    assert note in body["note"].lower() and len(body["note"]) < 120
    model.answer, model.delay = AI, 0.0
    assert facts(client, NO_COMPANY, fill=True).json()["company"] == "Bluefin Commerce"  # a failure is not kept


def test_the_daily_limit_stops_the_fill_but_not_the_rules(client, user_client):
    model = stub(client)
    client.put("/api/settings", json={"daily_cost_cap_usd": 0.0001})
    client.app.state.db.save_run(TailorResult(requested_model="m", cost_usd=1), None, "")
    assert facts(user_client, NO_COMPANY).json()["salary"] == "$95k - $110k"
    refused = facts(user_client, NO_COMPANY, fill=True).json()
    assert refused["note"] == "Today's limit for this site has been reached. Try again tomorrow."
    assert refused["work_mode"] == "Hybrid" and model.calls == 0
    assert "Settings" in facts(client, NO_COMPANY, fill=True).json()["note"]  # the admin sees how to raise it


def test_the_fill_uses_the_cheapest_reader_model_not_the_resume_model(client):
    router = client.app.state.router
    client.put("/api/settings", json={"parser_model": None, "resume_model": "demo-detailed"})
    assert job_facts.fill_model(router) == "demo-concise"  # Automatic: the reader's own order, cheapest first
    client.put("/api/settings", json={"parser_model": "demo-detailed"})
    assert job_facts.fill_model(router) == "demo-detailed"  # the reader chosen in Settings
    client.put("/api/settings", json={"parser_model": "rules"})
    assert job_facts.fill_model(router) is None


def spec(provider, **settings) -> ModelSpec:
    return ModelSpec(id="m", label="M", provider=provider, model="m", settings=settings)


def test_the_fill_thinks_little():
    light = job_facts.light_spec
    assert light(spec("anthropic", effort="high")).settings["effort"] == "low"
    assert light(spec("openai_compat", reasoning_effort="medium")).settings["reasoning_effort"] == "low"
    assert light(spec("openai_compat", reasoning_effort="minimal")).settings["reasoning_effort"] == "minimal"
    assert "reasoning_effort" not in light(spec("openai_compat")).settings  # never one the provider may refuse
    assert light(spec("anthropic", max_output_tokens=16000)).max_output_tokens == job_facts.FILL_MAX_TOKENS
    assert spec("anthropic", effort="high").settings["effort"] == "high"  # the model's own setting is unchanged


# ------------------------------------------------------------------ the Tailor page
SCAN_HARNESS = DOM + r"""
// Runs the Tailor page's whole script with a stand-in server: the rules' answer comes at once, the fill when the case
// lets it (`fills` holds each fill's answer and delay in ms; a delay of -1 never answers). Then each step pastes or
// types, and the out shows the fact lines, the Company box and its note, and the calls.
async function paste(box, value, inputType = 'insertFromPaste') {
  box.value = value;
  for (const handler of box.handlers.input || []) await handler({ type: 'input', inputType, target: box });
}
async function show(c) {
  const page = fs.readFileSync(process.argv[2], 'utf8');
  let code = page.slice(page.indexOf('<script>') + '<script>'.length, page.lastIndexOf('</script>'));
  if (!code.includes('FACTS_MAX_WAIT_MS = 4000')) throw new Error('the page waits another time for the company');
  code = code.replace('FACTS_MAX_WAIT_MS = 4000', 'FACTS_MAX_WAIT_MS = 300');  // the same wait, shorter here
  const { $, $$ } = documentOf();
  const calls = [];
  let fills = 0;
  const api = async (path, options = {}) => {
    if (path === '/api/resumes') return { resumes: [{ id: 5, created_at: '', filename: 'a.docx', warnings: [],
      expired: [], profile: { name: 'Taylor Quinn', contact: {}, companies: [], certifications: [],
        education: [] } }] };
    if (path === '/api/settings') return { resolved: {} };
    if (path === '/api/models') return { models: [] };
    const body = options.body || {};
    calls.push([path, body.fill ? 'fill' : 'rules', (body.jd || '').slice(0, 12)]);
    if (path === '/api/tailor') return { run_id: 7, status: 'ok', pages: 1, fits: true, coverage: { score: 0.9 },
      cover_letter: null, spelling: 'us', certifications: [] };
    if (path !== '/api/job-facts') throw new Error(`No stand-in for ${path}`);
    const post = c.posts[options.body.jd.slice(0, 12)];
    if (!options.body.fill) return post.rules;
    const [answer, delay] = post.fills[fills++] || post.fills[post.fills.length - 1];
    if (delay < 0) return new Promise(() => {});
    await new Promise(resolve => setTimeout(resolve, delay));
    return answer;
  };
  const exposed = '\nreturn { create };';
  const tailor = new Function('$', '$$', 'el', 'api', 'finished', 'notice', 'chip', 'money', 'ME', 'recallValue',
    'rememberValue', 'location', 'history', 'window', 'document', code + exposed)(
    $, $$, el, api, async data => data, notice, words => el('span', { text: words }), String,
    { id: '1', admin: false }, () => null, () => {}, { search: '' }, { replaceState() {} },
    { matchMedia: () => ({ matches: false }), addEventListener() {} }, { addEventListener() {} });
  await settle();
  const seen = () => ({ facts: $('#jd-facts').children.map(text), company: $('#company').value,
    note: $('#company-note').textContent, messages: $('#messages').children.map(text),
    calls: JSON.parse(JSON.stringify(calls)) });
  const out = {};
  for (const step of c.steps) {
    calls.length = 0;
    if (step.paste) await paste($('#jd'), c.texts[step.paste]);
    if (step.type) await paste($('#company'), step.type, 'insertText');
    if (step.wait !== undefined) await new Promise(resolve => setTimeout(resolve, step.wait));
    if (step.create) {
      $('#job-link').value = 'https://jobs.example.com/1';
      const began = Date.now();
      await tailor.create(false);
      out[step.name + ' waited'] = Date.now() - began;
    }
    out[step.name] = seen();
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


def answer(company, missing=(), fill=None, note=""):
    return {"company": company, "work_mode": "Hybrid", "work_mode_detail": "2 days a week in office",
            "salary": "$95k - $110k", "from_rules": [], "from_ai": [], "missing": list(missing),
            "fill": bool(missing) if fill is None else fill, "note": note}


TEXTS = {"named": "Company: Contoso\n" + DUTIES * 3, "unnamed": "Untitled pos\n" + DUTIES * 3,
         "other": "Another post\n" + DUTIES * 3}
POST_ANSWERS = {
    "named": {"rules": answer("Contoso"), "fills": []},
    "unnamed": {"rules": answer("", ["company"]), "fills": [[answer("Bluefin Commerce"), 150]]},
    "other": {"rules": answer("Tailspin Toys"), "fills": []},
}


def posts(**fills):
    out = {TEXTS[name][:12]: dict(POST_ANSWERS[name]) for name in TEXTS}
    for name, value in fills.items():
        out[TEXTS[name][:12]]["fills"] = value
    return out


@pytest.mark.skipif(shutil.which("node") is None, reason="runs the Tailor page's own script with Node.js")
def test_the_tailor_page_shows_the_rules_at_once_and_fills_gaps_later(tmp_path):
    cases = {
        "named": {"texts": TEXTS, "posts": posts(), "steps": [{"name": "pasted", "paste": "named", "wait": 30}]},
        "filled": {"texts": TEXTS, "posts": posts(), "steps": [
            {"name": "pasted", "paste": "unnamed", "wait": 30}, {"name": "later", "wait": 250}]},
        "typed meanwhile": {"texts": TEXTS, "posts": posts(), "steps": [
            {"name": "pasted", "paste": "unnamed", "wait": 30}, {"name": "typed", "type": "Fabrikam", "wait": 250}]},
        "newer post": {"texts": TEXTS, "posts": posts(), "steps": [
            {"name": "pasted", "paste": "unnamed", "wait": 30}, {"name": "other", "paste": "other", "wait": 250}]},
        "failed": {"texts": TEXTS, "posts": posts(unnamed=[[answer("", ["company"], False,
                                                                  "The AI could not look this time."), 10]]),
                   "steps": [{"name": "pasted", "paste": "unnamed", "wait": 100}]},
        "create waits for the fill": {"texts": TEXTS, "posts": posts(), "steps": [
            {"name": "made", "paste": "unnamed", "create": True}]},
        "create waits at most": {"texts": TEXTS, "posts": posts(unnamed=[[None, -1]]), "steps": [
            {"name": "made", "paste": "unnamed", "create": True}]},
    }
    seen = node_run(tmp_path, SCAN_HARNESS, TAILOR_PAGE, cases)
    facts_named = ["Company: Contoso", "Work mode: Hybrid (2 days a week in office)", "Salary: $95k - $110k"]

    # a post that names its company: shown right after the paste, one quick call, nothing more
    named = seen["named"]["pasted"]
    assert named["facts"] == facts_named and named["company"] == "Contoso"
    assert named["calls"] == [["/api/job-facts", "rules", TEXTS["named"][:12]]]
    # one that does not: the rules' lines at once, the company looked for, then filled when the AI answers
    pasted = seen["filled"]["pasted"]
    assert pasted["facts"][1:] == facts_named[1:] and pasted["facts"][0] == "Company: Looking for the company name…"
    assert pasted["company"] == "" and pasted["note"] == "Looking for the company name…"
    assert pasted["calls"] == [["/api/job-facts", "rules", "Untitled pos"], ["/api/job-facts", "fill", "Untitled pos"]]
    later = seen["filled"]["later"]
    assert later["facts"][0] == "Company: Bluefin Commerce" and later["company"] == "Bluefin Commerce"
    assert later["note"] == ""
    # what the person typed meanwhile is never overwritten
    assert seen["typed meanwhile"]["typed"]["company"] == "Fabrikam"
    # a fill for an older post never lands on a newer one
    other = seen["newer post"]["other"]
    assert other["company"] == "Tailspin Toys" and other["facts"][0] == "Company: Tailspin Toys"
    # the AI failed: the rules' answer stays, with a short note, and the person copies the name in
    failed = seen["failed"]["pasted"]
    assert failed["facts"][0] == "Company: Not named in the job post" and failed["facts"][1:3] == facts_named[1:]
    assert failed["facts"][3] == "The AI could not look this time." and failed["company"] == ""
    assert failed["note"].startswith("This job post does not name the company")
    # Create waits for a fill on its way, and uses its name
    made = seen["create waits for the fill"]["made"]
    assert made["calls"][-1][0] == "/api/tailor" and made["messages"] == []
    # but no longer than FACTS_MAX_WAIT_MS (4 s on the page, shortened here): then it asks for the name
    stuck = seen["create waits at most"]
    assert stuck["made"]["messages"] == [(
        "Copy the company name from the job post into the Company box, exactly as the company writes it, then press "
        "the button again.")]
    assert 250 <= stuck["made waited"] < 1500 and all(call[0] != "/api/tailor" for call in stuck["made"]["calls"])


def test_the_page_waits_at_most_4_seconds_for_the_company(client):
    page = client.get("/tailor").text
    assert "FACTS_MAX_WAIT_MS = 4000" in page and "fill: true" in page
    assert "Looking for the company name" in page
