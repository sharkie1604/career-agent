"""Provider-agnostic `LLMClient` protocol, message/tool schemas, and safe error hierarchy."""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from app.observability.scrub import scrub_secrets

_STRIPPED_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "$schema",
        "$defs",
        "definitions",
        "$id",
        "title",
        "default",
        "examples",
        "readOnly",
        "writeOnly",
    }
)


def _resolve_json_ref(ref_str: str, defs: dict[str, Any]) -> dict[str, Any] | None:
    for prefix in ("#/$defs/", "#/definitions/"):
        if ref_str.startswith(prefix):
            target = defs.get(ref_str[len(prefix) :])
            return target if isinstance(target, dict) else None
    return None


def _is_null_schema(node: Any) -> bool:
    return isinstance(node, dict) and node.get("type") == "null" and len(node) == 1


def _normalize_schema_node(
    node: Any,
    defs: dict[str, Any],
    seen_refs: frozenset[str],
    *,
    strip_additional_properties: bool,
) -> Any:
    if isinstance(node, list):
        return [
            _normalize_schema_node(
                item,
                defs,
                seen_refs,
                strip_additional_properties=strip_additional_properties,
            )
            for item in node
        ]
    if not isinstance(node, dict):
        return node

    current = dict(node)

    ref_val = current.get("$ref")
    if isinstance(ref_val, str) and ref_val not in seen_refs:
        target = _resolve_json_ref(ref_val, defs)
        if target is not None:
            current.pop("$ref", None)
            merged = {**target, **current}
            return _normalize_schema_node(
                merged,
                defs,
                seen_refs | {ref_val},
                strip_additional_properties=strip_additional_properties,
            )

    for union_key in ("anyOf", "oneOf"):
        branches = current.get(union_key)
        if isinstance(branches, list):
            non_null = [b for b in branches if not _is_null_schema(b)]
            if len(non_null) == 1 and isinstance(non_null[0], dict):
                outer_rest = {
                    k: v
                    for k, v in current.items()
                    if k != union_key and k not in _STRIPPED_SCHEMA_KEYS
                }
                branch_cleaned = _normalize_schema_node(
                    non_null[0],
                    defs,
                    seen_refs,
                    strip_additional_properties=strip_additional_properties,
                )
                if isinstance(branch_cleaned, dict):
                    current = {**branch_cleaned, **outer_rest}
            elif len(non_null) < len(branches) and non_null:
                current[union_key] = [
                    _normalize_schema_node(
                        b,
                        defs,
                        seen_refs,
                        strip_additional_properties=strip_additional_properties,
                    )
                    for b in non_null
                ]

    out: dict[str, Any] = {}
    raw_props = current.get("properties")
    prop_keys: set[str] | None = (
        set(raw_props.keys()) if isinstance(raw_props, dict) else None
    )

    for key, val in current.items():
        if key in _STRIPPED_SCHEMA_KEYS:
            continue
        if strip_additional_properties and key == "additionalProperties":
            continue
        if key == "properties" and isinstance(val, dict):
            out["properties"] = {
                prop_name: _normalize_schema_node(
                    prop_schema,
                    defs,
                    seen_refs,
                    strip_additional_properties=strip_additional_properties,
                )
                for prop_name, prop_schema in val.items()
            }
        elif key == "required" and isinstance(val, list):
            filtered = [
                req
                for req in val
                if isinstance(req, str) and (prop_keys is None or req in prop_keys)
            ]
            if filtered:
                out["required"] = filtered
        elif isinstance(val, (dict, list)):
            out[key] = _normalize_schema_node(
                val,
                defs,
                seen_refs,
                strip_additional_properties=strip_additional_properties,
            )
        else:
            out[key] = val

    return out


def normalize_tool_schema(
    schema: dict[str, Any],
    *,
    strip_additional_properties: bool = False,
) -> dict[str, Any]:
    """Normalize Pydantic v2 JSON Schema for strict multi-provider tool calling.

    Inlines `$defs`/`$ref` references, flattens nullable `anyOf`/`oneOf` unions
    (keeping optional keys out of `required`), and strips unsupported metadata
    keys (`title`, `default`, `$schema`) while keeping core JSON Schema fields.
    """
    defs_raw = schema.get("$defs") or schema.get("definitions") or {}
    defs = defs_raw if isinstance(defs_raw, dict) else {}
    cleaned = _normalize_schema_node(
        schema,
        defs,
        frozenset(),
        strip_additional_properties=strip_additional_properties,
    )
    return cleaned if isinstance(cleaned, dict) else {"type": "object", "properties": {}}


class LLMToolCall(BaseModel):
    """Normalized tool call emitted by an LLM provider."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    thought_signature: str | None = Field(default=None, repr=False)


class LLMMessage(BaseModel):
    """Single chat turn message normalized across OpenAI, Gemini, and Anthropic."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    provider_parts: list[dict[str, Any]] | None = Field(default=None, repr=False)
    reasoning_details: list[dict[str, Any]] | None = Field(default=None, repr=False)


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
    provider_parts: list[dict[str, Any]] | None = Field(default=None, repr=False)
    reasoning_details: list[dict[str, Any]] | None = Field(default=None, repr=False)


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

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        error_code: str | None = None,
        extra_secrets: tuple[str, ...] = (),
        failed_generation: str | None = None,
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=status_code,
            error_code=error_code,
            extra_secrets=extra_secrets,
        )
        self.failed_generation = (
            scrub_secrets(failed_generation, extra_secrets)
            if failed_generation is not None
            else None
        )


class LLMProviderError(LLMError):
    """Raised on upstream `5xx`, network timeouts, or unparseable provider responses."""

    error_code: str = "provider_error"


class LLMCircuitOpenError(LLMError):
    """Raised when a provider circuit breaker is OPEN after repeated upstream failures."""

    error_code: str = "circuit_open"

    def __init__(self, *, provider: str, retry_after_seconds: int) -> None:
        self.retry_after_seconds = max(1, int(retry_after_seconds))
        super().__init__(
            f"{provider} is temporarily unavailable due to repeated upstream failures. "
            f"Please retry in {self.retry_after_seconds}s or switch providers in API Settings.",
            provider=provider,
            status_code=503,
            error_code="circuit_open",
        )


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
