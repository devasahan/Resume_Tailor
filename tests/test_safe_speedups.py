"""Speed-ups that cannot change any text: the page checks a job again sooner, the model's connection is opened during
setup, Anthropic caches the system prompt, the resume's own checks run while the letter is written, a finished job is
answered from memory, the letter's cost-cap check reads today's spend once, and a cached bullet plan and the
millisecond page fit run without a worker thread."""
import asyncio
import re
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.testclient import TestClient

from app import main
from app.llm.base import LLMClient, Usage
from app.llm.fake_client import FakeClient
from app.llm.openai_compat_client import OpenAICompatClient
from app.llm.registry import ModelSpec
from app.main import create_app
from app.pipeline import generate, tailor, validate
from app.pipeline.tailor import run_checks, run_tailor
from app.storage.db import Database

from . import test_anthropic_wire as wire
from .conftest import (
    ADMIN_EMAIL,
    ADMIN_PASSWORD,
    SAMPLE_JD,
    USER_PASSWORD,
    add_user,
    log_in,
)
from .test_anthropic_wire import call, make_client
from .test_api import save_profile
from .test_letter_in_job import Paced, tailored

APP_JS = Path(__file__).resolve().parent.parent / "app" / "web" / "static" / "app.js"
SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}
server = wire.server  # the mock Messages API (a fixture)


# ------------------------------------------------------------------ A: the page checks a finished job sooner
def test_the_page_checks_again_soon_after_an_answer_and_slower_after_a_failure():
    """The server holds each check open while the job runs, so a short pause after a check it held only saves the wait
    after the job ends; a check answered at once (the job is in another server process) or a failed one (a proxy
    error page) still waits half a second before the next try."""
    js = APP_JS.read_text()
    assert "setTimeout(resolve, lastError ? 500 : pause)" in js
    assert "let pause = 50;" in js and "pause = Date.now() - asked >= 1000 ? 50 : 500;" in js
    assert "setTimeout(resolve, 500))" not in js


# ------------------------------------------------------------------ B: the connection opened during setup
@pytest.fixture
def api_server(monkeypatch):
    monkeypatch.setenv("WARM_TEST_KEY", "warm-test-key")
    seen: list[dict] = []
    app = FastAPI()

    @app.head("/v1")
    async def head(request: Request):
        seen.append({"method": "HEAD", "port": request.client.port, "auth": request.headers.get("authorization")})
        return Response(status_code=404)

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        seen.append({"method": "POST", "port": request.client.port, "body": await request.json(),
                     "auth": request.headers.get("authorization")})
        return JSONResponse({"model": "m-1", "usage": {"prompt_tokens": 20, "completion_tokens": 9},
                             "choices": [{"message": {"content": '{"a": 7}'}, "finish_reason": "stop"}]})

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield {"url": f"http://127.0.0.1:{port}/v1", "seen": seen}
    srv.should_exit = True
    thread.join(timeout=5)


def compat_client(server: dict) -> OpenAICompatClient:
    spec = ModelSpec(id="m", label="M", provider="openai_compat", model="m-1", base_url=server["url"],
                     key_env="WARM_TEST_KEY", price_in=1, price_out=2, settings={"json_mode": "json_schema"})
    return OpenAICompatClient(spec)


def test_warming_opens_the_connection_the_call_then_uses(api_server):
    client = compat_client(api_server)

    async def warmed_call():
        await client.warm()
        return await client.generate_structured(system="sys", user="usr", schema=SCHEMA, schema_name="t",
                                                max_tokens=50)

    assert asyncio.run(warmed_call()).data == {"a": 7}
    head, post = api_server["seen"]
    assert head["method"] == "HEAD" and head["auth"] is None  # no key, no model, nothing billed
    assert post["method"] == "POST" and post["port"] == head["port"]  # the same connection
    cold = compat_client(api_server)
    asyncio.run(cold.generate_structured(system="sys", user="usr", schema=SCHEMA, schema_name="t", max_tokens=50))
    assert api_server["seen"][-1]["body"] == post["body"]  # the request itself is the same


def test_a_failed_warm_up_is_ignored():
    spec = ModelSpec(id="m", label="M", provider="openai_compat", model="m-1", base_url="http://127.0.0.1:9/v1",
                     key_env="WARM_TEST_KEY")
    asyncio.run(OpenAICompatClient(spec).warm())  # nothing listens there: no error


class Warmed(LLMClient):
    """The demo model, noting when its connection was warmed and when it was asked."""

    def __init__(self, inner):
        self.inner, self.events = inner, []

    async def warm(self):
        self.events.append("warm")

    async def generate_structured(self, **kwargs):
        self.events.append(kwargs["schema_name"])
        return await self.inner.generate_structured(**kwargs)


def test_a_run_warms_its_model_before_the_draft(router, db, registry, profile):
    client = Warmed(FakeClient(registry.get("demo-concise")))
    router.overrides["demo-concise"] = client
    result = tailored(router, db, profile)
    assert result.status == "ok" and client.events[0] == "warm" and client.events[1] == "tailor_output"
    assert client.events.count("warm") == 1


# ------------------------------------------------------------------ C: Anthropic caches the system prompt
def test_the_system_prompt_is_sent_for_caching(server):
    call(make_client(server, effort="low", refusal_fallback=False))
    body = server["seen"][0]["body"]
    assert body["system"] == [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]
    assert body["messages"] == [{"role": "user", "content": "usr"}]


def test_cached_tokens_count_in_and_cost_what_they_cost():
    spec = ModelSpec(id="c", label="C", provider="anthropic", model="c-1", key_env="X", price_in=10, price_out=50)
    usage = Usage(input_tokens=1000 + 3000 + 6000, output_tokens=100, cache_write_tokens=3000, cache_read_tokens=6000)
    expected = (1000 * 10 + 3000 * 10 * 1.25 + 6000 * 10 * 0.1 + 100 * 50) / 1e6
    assert spec.cost(usage) == pytest.approx(expected)
    assert spec.cost(Usage(1000, 100)) == pytest.approx((1000 * 10 + 100 * 50) / 1e6)  # other providers as before


def test_the_wire_answer_reports_every_prompt_token(server, monkeypatch):
    message_json = wire.message_json

    def cached(text='{"a": 1}', stop="end_turn", model="m"):
        answer = message_json(text, stop, model)
        answer["usage"] = {"input_tokens": 12, "output_tokens": 34, "cache_creation_input_tokens": 300,
                           "cache_read_input_tokens": 600}
        return answer

    monkeypatch.setattr(wire, "message_json", cached)
    result = call(make_client(server))
    usage = result.usage
    assert (usage.input_tokens, usage.cache_write_tokens, usage.cache_read_tokens) == (912, 300, 600)
    assert usage.output_tokens == 34


def test_the_anthropic_client_sends_the_system_block_on_the_fallback_path_too(server):
    call(make_client(server, refusal_fallback=True))
    assert server["seen"][0]["body"]["system"][0]["cache_control"] == {"type": "ephemeral"}


# ------------------------------------------------------------------ D: the resume's checks while the letter is written
def test_the_resume_checks_run_while_the_letter_is_written(router, db, registry, profile, monkeypatch):
    db.set_settings({"resume_time_limit_s": 0})
    client = Paced(FakeClient(registry.get("demo-concise")), {"cover_letter": 0.5})
    router.overrides["demo-concise"] = client
    times = []
    real = validate.claim_flags

    def timed(*args, **kwargs):
        times.append(time.perf_counter())
        return real(*args, **kwargs)

    monkeypatch.setattr(validate, "claim_flags", timed)
    result = tailored(router, db, profile, cover_letter=True)
    assert result.status == "ok" and result.cover_letter is not None
    [letter] = client.of("cover_letter")
    assert times and times[0] < letter["end"]  # the resume's own checks ran before the letter came back
    again = result.model_copy(deep=True)
    run_checks(again, SAMPLE_JD)  # all at once, after the letter: the same warnings and flags, in the same order
    assert again.ats_warnings == result.ats_warnings and again.flags == result.flags
    assert again.coverage == result.coverage


def test_the_checks_are_the_same_with_and_without_a_letter_failure(router, db, registry, profile):
    class NoLetter(LLMClient):
        def __init__(self, inner):
            self.inner = inner

        async def generate_structured(self, **kwargs):
            if kwargs["schema_name"] == "cover_letter":
                raise RuntimeError("the letter's service is down")  # not an LLMError: an unexpected failure
            return await self.inner.generate_structured(**kwargs)

    router.overrides["demo-concise"] = NoLetter(FakeClient(registry.get("demo-concise")))
    result = tailored(router, db, profile, cover_letter=True)
    assert result.status == "ok" and result.cover_letter is None
    again = result.model_copy(deep=True)
    run_checks(again, SAMPLE_JD)
    assert again.ats_warnings == result.ats_warnings and again.flags == result.flags


# ------------------------------------------------------------------ E: a finished job answered from memory
@pytest.fixture
def held(tmp_path, monkeypatch):
    """The admin's browser on a running app whose jobs answer 'running' at once and whose checks wait for them."""
    monkeypatch.setattr(main, "JOB_WAIT_SECONDS", 0)
    monkeypatch.setattr(main, "JOB_POLL_WAIT_SECONDS", 20)
    db = Database(tmp_path / "held.db")
    db.set_settings({"parser_model": "rules"})
    with TestClient(create_app(db=db)) as admin:
        yield log_in(admin, ADMIN_EMAIL, ADMIN_PASSWORD), db


def slow(admin, registry):
    """The demo model, its draft taking half a second: the job is still running when the page checks on it."""
    admin.app.state.router.overrides["demo-concise"] = Paced(FakeClient(registry.get("demo-concise")),
                                                             {"tailor_output": 0.5})


def test_a_check_that_sees_its_job_end_answers_without_reading_the_run_again(held, registry, monkeypatch):
    admin, db = held
    save_profile(admin)
    slow(admin, registry)
    started = admin.post("/api/tailor", json={"jd": SAMPLE_JD, "model": "demo-concise"})
    assert started.status_code == 202
    reads = []
    real = db.get_run_owned

    def counted(run_id):
        reads.append(run_id)
        return real(run_id)

    monkeypatch.setattr(db, "get_run_owned", counted)
    done = admin.get(f"/api/jobs/{started.json()['job']}")
    assert done.status_code == 200 and reads == []
    monkeypatch.setattr(db, "get_run_owned", real)
    saved = admin.get(f"/api/runs/{done.json()['run_id']}")
    assert saved.json() == done.json()  # the same answer as the saved run
    again = admin.get(f"/api/jobs/{started.json()['job']}")  # a later check: no job in memory, read as before
    assert again.status_code == 200 and again.json() == done.json()


def test_a_check_on_another_persons_job_is_still_not_found(held, registry):
    admin, _db = held
    save_profile(admin)
    add_user(admin)
    slow(admin, registry)
    started = admin.post("/api/tailor", json={"jd": SAMPLE_JD, "model": "demo-concise"})
    with TestClient(admin.app) as other:
        log_in(other, "user@example.com", USER_PASSWORD)
        assert other.get(f"/api/jobs/{started.json()['job']}").status_code == 404
    assert admin.get(f"/api/jobs/{started.json()['job']}").status_code == 200


# ------------------------------------------------------------------ G: no worker thread for millisecond steps
def test_a_cached_plan_and_the_page_fit_run_without_a_thread(router, db, registry, profile, monkeypatch):
    tailored(router, db, profile)  # the plan is now cached
    threaded = []
    real = asyncio.to_thread

    async def to_thread(function, *args, **kwargs):
        threaded.append(getattr(function, "__name__", str(function)))
        return await real(function, *args, **kwargs)

    monkeypatch.setattr(tailor.asyncio, "to_thread", to_thread)
    result = tailored(router, db, profile)
    assert result.status == "ok"
    assert threaded == ["make_pdf"]  # only the PDF, which takes far longer, still has its thread
    assert [name for name, _ in result.timing.steps][:5] == ["setup", "models", "thread wait", "bullet plan",
                                                             "prompts"]


def test_an_uncached_plan_keeps_its_thread(router, db, registry, profile, monkeypatch):
    threaded = []
    real = asyncio.to_thread

    async def to_thread(function, *args, **kwargs):
        threaded.append(getattr(function, "__name__", str(function)))
        return await real(function, *args, **kwargs)

    monkeypatch.setattr(tailor.asyncio, "to_thread", to_thread)
    other = profile.model_copy(update={"name": "Taylor Quinn " + str(time.time_ns())})
    result = asyncio.run(run_tailor(router, db, profile=other, profile_id=None, jd=SAMPLE_JD,
                                    model_id="demo-concise", save=False))
    assert result.status == "ok" and threaded[0] == "plan_bullets" and "make_pdf" in threaded


def test_the_poll_pause_is_the_only_change_in_how_the_page_waits():
    js = APP_JS.read_text()
    loop = re.search(r"async function finished\(data, onWait\) \{.*?\n\}", js, re.DOTALL).group(0)
    assert "failures >= 5" in loop and "10 * 60 * 1000" in loop


# ------------------------------------------------------------- the rewrite's deadline counts from the draft request
def test_the_rewrite_deadline_counts_from_the_draft_request(router, db, registry, profile, monkeypatch):
    """Time spent before the draft is sent (here a slow bullet plan) never decides whether the rewrite runs, so time
    saved there never changes which text a run makes: with 6.5 s left after the draft request and a rewrite needing
    6 s, it runs even after a 1 s setup."""
    monkeypatch.setattr(generate, "MIN_FOLLOW_UP_SECONDS", 6.0)
    monkeypatch.setattr(tailor, "CHECKS_RESERVE_SECONDS", 0.0)
    real = tailor.plan_pages

    def slow_plan(*args, **kwargs):
        time.sleep(1.0)
        return real(*args, **kwargs)

    monkeypatch.setattr(tailor, "plan_pages", slow_plan)
    db.set_settings({"resume_time_limit_s": 6.5})
    client = Paced(FakeClient(registry.get("demo-detailed")))  # its drafts always get the rewrite pass
    router.overrides["demo-detailed"] = client
    result = tailored(router, db, profile, model="demo-detailed")
    assert result.status == "ok" and [call["kind"] for call in client.calls] == ["tailor_output", "tailor_revision"]
    assert not any("rewrite pass was" in note for note in result.notes)
