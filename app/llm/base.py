"""Common types for every model adapter."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class LLMError(Exception):
    """Base class. Anything raised by an adapter derives from this."""


class ProviderError(LLMError):
    """HTTP / transport / auth / rate-limit failure. `quota`: the API key's quota is used up (no retry helps until it
    resets); `retry_after`: seconds until it lets a request through, when the provider says; `busy`: the provider is
    overloaded or limits requests for now (Google's 503 "high demand", a 500/502/504, a plain 429, Anthropic's 529
    "overloaded"), so the next model in the chain is asked at once and this one again a little later
    (app/pipeline/generate.py BUSY_ROUND_PAUSES)."""

    def __init__(self, message: str, status: int | None = None, *, quota: bool = False,
                 retry_after: float | None = None, busy: bool = False):
        super().__init__(message)
        self.status = status
        self.quota = quota
        self.retry_after = retry_after
        self.busy = busy


class RefusedError(LLMError):
    """The provider declined the request (safety stop)."""


class TruncatedError(LLMError):
    """Output hit the token limit before the JSON finished."""


class InvalidOutputError(LLMError):
    """The model answered, but not with usable JSON / the expected structure."""


class CostCapError(LLMError):
    """Today's spend reached the daily cap in Settings."""


@dataclass
class Usage:
    input_tokens: int = 0  # every prompt token, cached ones included
    output_tokens: int = 0  # billed output, thinking included
    thinking_tokens: int = 0  # of which thinking, when the provider says (0 when it does not)
    cache_write_tokens: int = 0  # of the prompt tokens, written to the provider's prompt cache (billed at 1.25 times)
    cache_read_tokens: int = 0  # of the prompt tokens, read from it (billed at a tenth)


@dataclass
class LLMResult:
    data: dict
    usage: Usage = field(default_factory=Usage)
    served_model: str = ""  # the model name the API says answered, not just the one we asked for
    raw_text: str = ""


class LLMClient(ABC):
    @abstractmethod
    async def generate_structured(
        self,
        *,
        system: str,
        user: str,
        schema: dict,
        schema_name: str,
        max_tokens: int,
        context: dict | None = None,  # only the offline demo provider reads this
    ) -> LLMResult:
        """Return one JSON object that follows `schema`."""

    async def warm(self) -> None:
        """Open the connection the next call will use, without asking the model anything (a run calls it during its
        setup, so the draft's request does not wait for the connection). Never raises; most clients have nothing to
        do."""
