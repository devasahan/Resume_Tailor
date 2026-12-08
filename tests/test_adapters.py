import asyncio
import json
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from app.llm.anthropic_client import FALLBACK_BETA, AnthropicClient
from app.llm.base import InvalidOutputError, ProviderError, RefusedError, TruncatedError
from app.llm.openai_compat_client import OpenAICompatClient
from app.llm.registry import ModelSpec

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}


def run(coro):
    return asyncio.run(coro)


def spec(provider="openai_compat", **settings):
    return ModelSpec(
        id="x", label="X Model", provider=provider, model="m1", base_url="https://api.example.com/v1",
        key_env="TEST_KEY", price_in=1.0, price_out=2.0, settings=settings,
    )


def ok_payload(content='{"a": 1}', finish="stop", model="m1-served"):
    return {
        "model": model,
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    }


def client_with(handler, **settings):
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    c = OpenAICompatClient(spec(**settings), transport=httpx.MockTransport(handler), sleep=fake_sleep)
    c.sleeps = sleeps
    return c


def call(client):
    return run(client.generate_structured(system="sys", user="usr", schema=SCHEMA, schema_name="thing", max_tokens=500))


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "secret-123")


# ------------------------------------------------------------------ OpenAI-compatible adapter
def test_openai_compat_request_shape_and_parsing():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=ok_payload())

    result = call(client_with(handler, json_mode="json_schema", reasoning_effort="low"))
    request = seen[0]
    body = json.loads(request.content)
    assert request.url == "https://api.example.com/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer secret-123"
    assert body["model"] == "m1" and body["max_tokens"] == 500 and body["reasoning_effort"] == "low"
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert result.data == {"a": 1}
    assert (result.usage.input_tokens, result.usage.output_tokens) == (11, 7)
    assert result.served_model == "m1-served"


def test_degrades_when_provider_rejects_features_and_remembers():
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "reasoning_effort" in body or body.get("response_format", {}).get("type") == "json_schema":
            return httpx.Response(400, json={"error": "unsupported"})
        return httpx.Response(200, json=ok_payload())

    client = client_with(handler, json_mode="json_schema", reasoning_effort="low")
    call(client)
    assert len(bodies) == 4  # schema+effort -> object+effort -> schema -> json_object works
    assert bodies[-1]["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in bodies[-1]["messages"][0]["content"]  # schema moved into the prompt
    bodies.clear()
    call(client)
    assert len(bodies) == 1  # the working variant is remembered


def test_fenced_json_is_accepted():
    client = client_with(lambda r: httpx.Response(200, json=ok_payload('```json\n{"a": 5}\n```')), json_mode="json_object")
    assert call(client).data == {"a": 5}


def test_truncated_refused_and_garbage_outputs():
    with pytest.raises(TruncatedError):
        call(client_with(lambda r: httpx.Response(200, json=ok_payload(finish="length"))))
    with pytest.raises(RefusedError):
        call(client_with(lambda r: httpx.Response(200, json=ok_payload(finish="content_filter"))))
    with pytest.raises(InvalidOutputError):
        call(client_with(lambda r: httpx.Response(200, json=ok_payload("sorry, no json"))))
    with pytest.raises(InvalidOutputError):
        call(client_with(lambda r: httpx.Response(200, json={"unexpected": True})))


def test_transient_errors_are_retried_then_succeed():
    attempts = []

    def handler(request):
        attempts.append(1)
        return httpx.Response(429, text="slow down") if len(attempts) == 1 else httpx.Response(200, json=ok_payload())

    client = client_with(handler, json_mode="json_object")
    assert call(client).data == {"a": 1}
    assert client.sleeps == [1.5]


def test_auth_error_is_not_retried_and_keeps_status():
    attempts = []

    def handler(request):
        attempts.append(1)
        return httpx.Response(401, text="bad key")

    with pytest.raises(ProviderError) as info:
        call(client_with(handler, json_mode="json_object"))
    assert info.value.status == 401 and len(attempts) == 1


HIGH_DEMAND = {"error": {"code": 503, "status": "UNAVAILABLE", "message": (
    "This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.")}}


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_a_busy_server_hands_over_at_once(status):
    """Google's 503 "high demand" (and the other server errors) is not asked again inside the call: the error says
    busy, so the next model in the chain is asked at once, and the chain takes turns (app/pipeline/generate.py)."""
    attempts = []

    def handler(request):
        attempts.append(1)
        return httpx.Response(status, json=HIGH_DEMAND)

    client = client_with(handler, json_mode="json_object")
    with pytest.raises(ProviderError) as info:
        call(client)
    assert info.value.busy and info.value.status == status and not info.value.quota
    assert len(attempts) == 1 and client.sleeps == []
    assert str(info.value).startswith(f"X Model: HTTP {status}: This model is currently experiencing high demand.")


def test_a_rate_limit_is_retried_shortly_then_busy_and_other_failures_are_not_busy():
    client = client_with(lambda r: httpx.Response(429, text="slow down"), json_mode="json_object")
    with pytest.raises(ProviderError) as info:
        call(client)
    assert info.value.busy and info.value.status == 429 and client.sleeps == [1.5, 4.0]

    def unreachable(request):
        raise httpx.ConnectError("no route", request=request)

    client = client_with(unreachable, json_mode="json_object")
    with pytest.raises(ProviderError, match="network error") as info:
        call(client)
    assert client.sleeps == [1.5, 4.0] and not info.value.busy  # no route: the next model, never asked again

    quota = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                       "message": "You exceeded your current quota, please check your plan and billing details."}}
    client = client_with(lambda r: httpx.Response(429, json=quota), json_mode="json_object")
    with pytest.raises(ProviderError) as info:
        call(client)
    assert info.value.quota and not info.value.busy and client.sleeps == []  # it rests instead (generate.py)

    with pytest.raises(ProviderError) as info:
        call(client_with(lambda r: httpx.Response(401, text="bad key"), json_mode="json_object"))
    assert info.value.status == 401 and not info.value.busy


@pytest.mark.parametrize("body", [
    {"error": {"message": "Your account is not active, please check your billing details on our website.",
               "type": "billing_not_active", "code": "billing_not_active"}},  # OpenAI
    {"error": {"message": "Your account is suspended, please check your plan and billing details",
               "type": "exceeded_current_quota_error"}},  # Moonshot (Kimi)
    {"error": {"code": "1113", "message": "Insufficient balance or no resource package. Please recharge."}},  # Z.ai
    {"code": "Some resource has been exhausted",
     "error": "Your team has either used all available credits or reached its monthly spending limit. To continue "
              "making API requests, please purchase more credits or raise your spending limit."},  # xAI
])
def test_an_account_without_credit_is_a_used_up_quota_not_busy(body):
    """These 429s are no short rate limit: asking again for a minute and a half cannot help, and "overloaded, try
    again in a few minutes" would hide that the account needs money."""
    client = client_with(lambda r: httpx.Response(429, json=body), json_mode="json_object")
    with pytest.raises(ProviderError) as info:
        call(client)
    assert info.value.quota and not info.value.busy and client.sleeps == []
    assert "the API key's quota is used up" in str(info.value)


# ------------------------------------------------------------------ Anthropic adapter
def anthropic_client(responses, calls, **settings):
    queue = list(responses)

    class Messages:
        def __init__(self, kind):
            self.kind = kind

        async def create(self, **kwargs):
            calls.append((self.kind, kwargs))
            item = queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    fake = SimpleNamespace(messages=Messages("plain"), beta=SimpleNamespace(messages=Messages("beta")))
    return AnthropicClient(spec("anthropic", **settings), client=fake)


def message(text='{"a": 2}', stop="end_turn"):
    return SimpleNamespace(
        stop_reason=stop, stop_details=None, model="claude-sonnet-5-5",
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=100, output_tokens=40),
    )


def test_anthropic_request_uses_structured_output_and_fallback():
    calls = []
    client = anthropic_client([message()], calls, effort="low", refusal_fallback=True)
    result = call(client)
    kind, kwargs = calls[0]
    assert kind == "beta" and kwargs["betas"] == [FALLBACK_BETA] and kwargs["fallbacks"] == "default"
    assert kwargs["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}
    assert kwargs["thinking"] == {"type": "adaptive"}
    assert kwargs["max_tokens"] == 500  # the system prompt, cached for the rewrite pass and the next run
    assert kwargs["system"] == [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]
    assert "temperature" not in kwargs and "tool_choice" not in kwargs  # both rejected by Sonnet 5.5
    assert kwargs["messages"] == [{"role": "user", "content": "usr"}]  # no assistant prefill
    assert result.data == {"a": 2} and result.usage.input_tokens == 100 and result.served_model == "claude-sonnet-5-5"


def test_anthropic_plain_endpoint_when_fallback_off():
    calls = []
    call(anthropic_client([message()], calls, refusal_fallback=False))
    assert calls[0][0] == "plain" and "fallbacks" not in calls[0][1]


def test_anthropic_retries_without_fallback_if_api_rejects_it():
    class Rejected(anthropic.BadRequestError):
        def __init__(self):
            Exception.__init__(self, "fallbacks is not supported")

    calls = []
    result = call(anthropic_client([Rejected(), message()], calls, refusal_fallback=True))
    assert [c[0] for c in calls] == ["beta", "plain"] and result.data == {"a": 2}


@pytest.mark.parametrize("status,busy", [(529, True), (503, True), (500, True), (429, True), (400, False),
                                         (401, False), (404, False)])
def test_anthropic_overloaded_is_busy(status, busy):
    """After the SDK's own 2 retries, "overloaded" (529), other server errors and rate limits hand over to the next
    model; a refused request or key does not come back in a later round."""
    error = anthropic.APIStatusError("Overloaded", response=httpx.Response(
        status, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")), body=None)
    with pytest.raises(ProviderError) as info:
        call(anthropic_client([error], [], refusal_fallback=False))
    assert info.value.status == status and info.value.busy is busy


def test_anthropic_refusal_truncation_and_bad_json():
    with pytest.raises(RefusedError):
        call(anthropic_client([message(stop="refusal")], []))
    with pytest.raises(TruncatedError):
        call(anthropic_client([message(stop="max_tokens")], []))
    with pytest.raises(InvalidOutputError):
        call(anthropic_client([message(text="not json")], []))


def test_token_limit_field_name_is_configurable():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=ok_payload())

    call(client_with(handler, json_mode="json_object", max_tokens_param="max_completion_tokens"))
    assert seen[0]["max_completion_tokens"] == 500 and "max_tokens" not in seen[0]



# ------------------------------------------------------------------ Gemini through the OpenAI-compatible endpoint
def test_thinking_tokens_left_out_of_completion_tokens_are_still_counted():
    payload = ok_payload()
    payload["usage"] = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 400}  # 250 thinking tokens
    result = call(client_with(lambda r: httpx.Response(200, json=payload), json_mode="json_object"))
    assert (result.usage.input_tokens, result.usage.output_tokens) == (100, 300)
    payload["usage"] = {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None}
    result = call(client_with(lambda r: httpx.Response(200, json=payload), json_mode="json_object"))
    assert (result.usage.input_tokens, result.usage.output_tokens) == (0, 0)


def test_a_gemini_style_key_error_is_reported_at_once():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(400, json=[{"error": {"code": 400, "status": "INVALID_ARGUMENT",
                                                    "message": "API key not valid. Please pass a valid API key."}}])

    with pytest.raises(ProviderError) as info:
        call(client_with(handler, json_mode="json_schema", reasoning_effort="low"))
    assert len(bodies) == 1  # not walked down the whole ladder
    assert "The API key was rejected" in str(info.value) and info.value.status == 400


def test_a_refused_schema_keeps_the_reasoning_setting():
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if body.get("response_format", {}).get("type") == "json_schema":
            return httpx.Response(400, json={"error": "response_format json_schema unsupported"})
        return httpx.Response(200, json=ok_payload())

    call(client_with(handler, json_mode="json_schema", reasoning_effort="low"))
    assert len(bodies) == 2 and bodies[1]["response_format"] == {"type": "json_object"}
    assert bodies[1]["reasoning_effort"] == "low"


def test_a_failed_call_does_not_downgrade_later_calls():
    state = {"fail": True}
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        if state["fail"]:
            return httpx.Response(400, json={"error": "something odd"})
        return httpx.Response(200, json=ok_payload())

    client = client_with(handler, json_mode="json_schema", reasoning_effort="low")
    with pytest.raises(ProviderError):
        call(client)
    state["fail"] = False
    bodies.clear()
    call(client)
    assert bodies[0]["response_format"]["type"] == "json_schema" and bodies[0]["reasoning_effort"] == "low"
