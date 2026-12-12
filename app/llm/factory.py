"""Factory for instantiating per-request BYOK `LLMClient` provider adapters."""

from __future__ import annotations

import httpx

from app.config import get_settings
from app.llm.base import LLMAuthError, LLMClient, LLMInvalidRequestError
from app.llm.providers import AnthropicClient, GeminiClient, OpenAICompatibleClient
from app.llm.resilience import CircuitBreakerRegistry

DEFAULT_MODELS_BY_PROVIDER: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
    "groq": "openai/gpt-oss-120b",
    "anthropic": "claude-haiku-5-5",
    "openrouter": "openai/gpt-4o-mini",
}

SUPPORTED_PROVIDERS: frozenset[str] = frozenset(
    (*DEFAULT_MODELS_BY_PROVIDER.keys(), "ollama")
)


def _is_local_ollama_url(url: str) -> bool:
    lowered = url.strip().lower()
    return (
        ":11434" in lowered
        or lowered.startswith("http://localhost")
        or lowered.startswith("http://127.0.0.1")
        or lowered.startswith("http://0.0.0.0")
    )


def create_llm_client(
    provider: str,
    api_key: str | None,
    model: str | None = None,
    base_url: str | None = None,
    *,
    allow_server_fallback: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
    max_attempts: int = 3,
    retry_wait_initial: float = 0.5,
    circuit_breaker: CircuitBreakerRegistry | None = None,
) -> LLMClient:
    """Instantiate a stateless `LLMClient` for the requested provider and credentials."""
    norm_provider = (provider or "").strip().lower()
    if norm_provider not in SUPPORTED_PROVIDERS:
        raise LLMInvalidRequestError(
            f"Unsupported LLM provider {provider!r}; "
            f"choose one of {sorted(SUPPORTED_PROVIDERS)}",
            provider=norm_provider or "unknown",
        )

    settings = get_settings()
    resolved_model = (model or "").strip() or (
        settings.llm_model
        if norm_provider == "ollama"
        else DEFAULT_MODELS_BY_PROVIDER[norm_provider]
    )

    resolved_base_url = (base_url or "").strip() or None
    if (
        norm_provider != "ollama"
        and resolved_base_url is not None
        and _is_local_ollama_url(resolved_base_url)
    ):
        resolved_base_url = None

    resolved_key = (api_key or "").strip()
    if not resolved_key:
        if norm_provider == "ollama":
            resolved_key = "ollama"
        elif allow_server_fallback and settings.llm_api_key:
            resolved_key = settings.llm_api_key.strip()
        else:
            raise LLMAuthError(
                f"Missing API key for provider {norm_provider!r}",
                provider=norm_provider,
            )

    if norm_provider == "gemini":
        return GeminiClient(
            api_key=resolved_key,
            model=resolved_model,
            base_url=resolved_base_url,
            transport=transport,
            max_attempts=max_attempts,
            retry_wait_initial=retry_wait_initial,
            circuit_breaker=circuit_breaker,
        )
    if norm_provider == "anthropic":
        return AnthropicClient(
            api_key=resolved_key,
            model=resolved_model,
            base_url=resolved_base_url,
            transport=transport,
            max_attempts=max_attempts,
            retry_wait_initial=retry_wait_initial,
            circuit_breaker=circuit_breaker,
        )
    return OpenAICompatibleClient(
        provider=norm_provider,
        api_key=resolved_key,
        model=resolved_model,
        base_url=resolved_base_url,
        transport=transport,
        max_attempts=max_attempts,
        retry_wait_initial=retry_wait_initial,
        circuit_breaker=circuit_breaker,
    )
