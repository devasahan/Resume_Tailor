"""Claude via the official Anthropic SDK (never an OpenAI-compatible shim)."""
from __future__ import annotations

import json

import anthropic

from .. import config

from .base import (
    InvalidOutputError,
    LLMClient,
    LLMResult,
    ProviderError,
    RefusedError,
    TruncatedError,
    Usage,
)
from .registry import ModelSpec
from .schema import extract_json

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Overloaded (529), other server-side failures and rate limits (429), after the SDK's own 2 retries (about a second
# for a 529; a 429 waits as long as Anthropic's retry-after header asks): busy, so the next model in the chain is asked
# then (app/pipeline/generate.py BUSY_ROUND_PAUSES)
BUSY = {429, 500, 502, 503, 504, 529}


def cached_usage(usage) -> Usage:
    """The call's tokens: Anthropic's input_tokens leaves out the prompt tokens written to or read from the prompt
    cache, so they are added back (every prompt token counts in) and kept apart for their own prices
    (ModelSpec.cost); and of the output tokens, those spent thinking."""
    written = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
    read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
    # how many of the output tokens were thinking, when the API reports it (usage.output_tokens_details); an answer
    # without that breakdown keeps 0, as for a provider that does not say (output_tokens counts thinking either way)
    details = getattr(usage, "output_tokens_details", None)
    thinking = int(getattr(details, "thinking_tokens", 0) or 0)
    return Usage(usage.input_tokens + written + read, usage.output_tokens, thinking, cache_write_tokens=written,
                 cache_read_tokens=read)


class AnthropicClient(LLMClient):
    def __init__(self, spec: ModelSpec, client: anthropic.AsyncAnthropic | None = None):
        self.spec = spec
        self._client = client or anthropic.AsyncAnthropic(
            api_key=spec.api_key() or None, max_retries=2, timeout=240.0
        )

    def _params(self, system: str, user: str, schema: dict, max_tokens: int) -> dict:
        return {
            "model": self.spec.model,
            "max_tokens": max_tokens,
            # Cached for 5 minutes (prompt caching): a run's rewrite pass, and the next run with the same Settings,
            # send the same system prompt, so Anthropic reads it from its cache, sooner and at a tenth of the price
            # (the first send costs 1.25 times). What the model is asked and answers stays the same.
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": user}],
            # Sonnet 5.5: thinking cannot be disabled and budget_tokens is rejected, so depth is
            # controlled only through effort. Forced tool_choice is rejected too, hence the schema
            # goes through output_config.format instead of a forced tool call.
            "thinking": {"type": "adaptive"},
            "output_config": {
                "effort": self.spec.settings.get("effort", "medium"),
                "format": {"type": "json_schema", "schema": schema},
            },
        }

    async def _create(self, params: dict, use_fallback: bool):
        if use_fallback:
            # Safety-declined requests are re-run server-side on Anthropic's default fallback model.
            return await self._client.beta.messages.create(
                betas=[FALLBACK_BETA], fallbacks="default", **params
            )
        return await self._client.messages.create(**params)

    async def generate_structured(
        self,
        *,
        system: str,
        user: str,
        schema: dict,
        schema_name: str,
        max_tokens: int,
        context: dict | None = None,
    ) -> LLMResult:
        params = self._params(system, user, schema, max_tokens)
        use_fallback = bool(self.spec.settings.get("refusal_fallback"))
        try:
            try:
                resp = await self._create(params, use_fallback)
            except anthropic.BadRequestError:
                # The optional fallback feature may be what the API objected to (unsupported on this
                # account or platform). A rejected request is never billed, so retry without it: if the
                # request itself is wrong, the plain call raises the real error.
                if not use_fallback:
                    raise
                resp = await self._create(params, False)
        except anthropic.APIStatusError as exc:
            hint = ""
            if exc.status_code in (401, 403):
                hint = (f" -> The API key was rejected. In use: {config.key_hint(self.spec.key_env) or 'none'}. "
                        "Put a valid key in .env and restart.")
            raise ProviderError(f"Anthropic API error {exc.status_code}: {exc.message}{hint}", exc.status_code,
                                busy=exc.status_code in BUSY) from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError(f"Anthropic connection error: {exc}") from exc

        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            category = getattr(details, "category", None)
            raise RefusedError(f"Claude declined the request{f' ({category})' if category else ''}")
        if resp.stop_reason == "max_tokens":
            raise TruncatedError("Claude hit the max_tokens limit before finishing the JSON (raise max_output_tokens in models.yaml)")

        text = next((b.text for b in resp.content if b.type == "text"), "")
        try:
            data = extract_json(text)
        except json.JSONDecodeError as exc:
            raise InvalidOutputError(f"Claude returned text that is not valid JSON: {exc}") from exc
        return LLMResult(
            data=data,
            usage=cached_usage(resp.usage),
            served_model=resp.model,
            raw_text=text,
        )
