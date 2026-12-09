"""Provider-agnostic `LLMClient` protocol, message/tool schemas, and safe error hierarchy."""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from app.observability.scrub import scrub_secrets


class LLMToolCall(BaseModel):
    """Normalized tool call emitted by an LLM provider."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMMessage(BaseModel):
    """Single chat turn message normalized across OpenAI, Gemini, and Anthropic."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class LLMToolSpec(BaseModel):
    """JSON-Schema tool specification passed to an LLM provider."""

    name: str
    description: str
    parameters: dict[str, Any]


class LLMUsage(BaseModel):
    """Normalized token accounting returned by an LLM provider."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class LLMResponse(BaseModel):
    """Unified chat completion response across all BYOK providers."""

    content: str | None = None
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    model: str
    usage: LLMUsage = Field(default_factory=LLMUsage)
    finish_reason: str | None = None


class LLMError(Exception):
    """Base exception for LLM provider failures; scrubs secrets from error text."""

    error_code: str = "llm_error"

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        error_code: str | None = None,
        extra_secrets: tuple[str, ...] = (),
    ) -> None:
        safe_message = scrub_secrets(message, extra_secrets)
        super().__init__(safe_message)
        self.provider = provider
        self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code


class LLMAuthError(LLMError):
    """Raised on invalid or unauthorized API keys (`401`/`403`); never retried."""

    error_code: str = "invalid_api_key"


class LLMRateLimitError(LLMError):
    """Raised on provider rate limiting (`429`); eligible for transient retry."""

    error_code: str = "rate_limited"


class LLMInvalidRequestError(LLMError):
    """Raised on malformed request payloads or unsupported options (`400`/`422`)."""

    error_code: str = "invalid_request"


class LLMProviderError(LLMError):
    """Raised on upstream `5xx`, network timeouts, or unparseable provider responses."""

    error_code: str = "provider_error"


class LLMClient(Protocol):
    """Per-request BYOK chat completion interface."""

    provider: str
    model: str

    async def chat(
        self,
        messages: list[LLMMessage],
        tools: list[LLMToolSpec] | None = None,
        response_schema: type[BaseModel] | None = None,
        **opts: Any,
    ) -> LLMResponse:
        """Execute one chat completion turn and return a normalized `LLMResponse`."""
        ...
