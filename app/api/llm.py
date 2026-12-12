"""BYOK LLM FastAPI dependencies and key validation endpoint (`POST /llm/validate-key`)."""

from __future__ import annotations

import time
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.llm.base import (
    LLMAuthError,
    LLMCircuitOpenError,
    LLMClient,
    LLMError,
    LLMInvalidRequestError,
    LLMMessage,
    LLMProviderError,
    LLMRateLimitError,
)
from app.llm.factory import create_llm_client
from app.observability.scrub import get_byok_api_key, scrub_secrets

router = APIRouter(tags=["llm"])


class ValidateKeyResponse(BaseModel):
    """Structured response returned by `POST /llm/validate-key`."""

    valid: bool
    provider: str
    model: str
    latency_ms: int | None = None
    error_code: str | None = None
    detail: str | None = None


def get_llm_transport() -> httpx.AsyncBaseTransport | None:
    """Dependency hook returning an optional HTTPX transport (overridden in tests)."""
    return None


def get_byok_llm_client(
    x_llm_provider: Annotated[str, Header(alias="X-LLM-Provider")] = "openai",
    x_llm_model: Annotated[str | None, Header(alias="X-LLM-Model")] = None,
    x_llm_api_key: Annotated[str | None, Header(alias="X-LLM-API-Key")] = None,
    x_llm_base_url: Annotated[str | None, Header(alias="X-LLM-Base-Url")] = None,
    transport: httpx.AsyncBaseTransport | None = Depends(get_llm_transport),  # noqa: B008
) -> LLMClient:
    """Build a stateless per-request `LLMClient` from BYOK headers."""
    # Prefer the ContextVar populated by BYOKKeyScrubbingMiddleware (which strips
    # X-LLM-API-Key from scope headers before downstream code or loggers see it).
    api_key = get_byok_api_key() or x_llm_api_key
    norm_provider = (x_llm_provider or "").strip().lower()
    # Never forward custom base URLs onto cloud providers so credentials stay
    # locked to each provider's canonical HTTPS endpoint.
    safe_base_url = x_llm_base_url if norm_provider == "ollama" else None

    try:
        return create_llm_client(
            provider=x_llm_provider,
            api_key=api_key,
            model=x_llm_model,
            base_url=safe_base_url,
            transport=transport,
        )
    except LLMAuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=scrub_secrets(str(exc)),
        ) from exc
    except LLMInvalidRequestError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=scrub_secrets(str(exc)),
        ) from exc


@router.post(
    "/llm/validate-key",
    response_model=ValidateKeyResponse,
    responses={
        400: {"model": ValidateKeyResponse},
        401: {"model": ValidateKeyResponse},
        429: {"model": ValidateKeyResponse},
        502: {"model": ValidateKeyResponse},
        503: {"model": ValidateKeyResponse},
    },
)
async def validate_llm_key(
    llm_client: LLMClient = Depends(get_byok_llm_client),  # noqa: B008
) -> ValidateKeyResponse | JSONResponse:
    """Validate a BYOK API key with a minimal 1-turn ping without persisting credentials."""
    t0 = time.perf_counter()
    try:
        await llm_client.chat(
            [LLMMessage(role="user", content="Reply with ok")],
            max_tokens=64,
        )
    except LLMAuthError as exc:
        return _error_response(status.HTTP_401_UNAUTHORIZED, llm_client, exc)
    except LLMInvalidRequestError as exc:
        return _error_response(status.HTTP_400_BAD_REQUEST, llm_client, exc)
    except LLMRateLimitError as exc:
        return _error_response(status.HTTP_429_TOO_MANY_REQUESTS, llm_client, exc)
    except LLMCircuitOpenError as exc:
        return _error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            llm_client,
            exc,
            headers={"Retry-After": str(exc.retry_after_seconds)},
        )
    except LLMProviderError as exc:
        return _error_response(status.HTTP_502_BAD_GATEWAY, llm_client, exc)

    latency_ms = int(round((time.perf_counter() - t0) * 1000.0))
    return ValidateKeyResponse(
        valid=True,
        provider=llm_client.provider,
        model=llm_client.model,
        latency_ms=latency_ms,
    )


def _error_response(
    status_code: int,
    llm_client: LLMClient,
    exc: LLMError,
    *,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    payload = ValidateKeyResponse(
        valid=False,
        provider=llm_client.provider,
        model=llm_client.model,
        error_code=exc.error_code,
        detail=scrub_secrets(str(exc)),
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump(), headers=headers)
