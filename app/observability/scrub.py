"""Secret redaction utilities, logging filter, and BYOK key-scrubbing ASGI middleware."""

from __future__ import annotations

import logging
import re
import traceback
from collections.abc import Iterable, Sequence
from contextvars import ContextVar, Token
from typing import Any

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

REDACTED = "[REDACTED]"

# Per-request storage for the user's BYOK key and any extra registered secrets.
_byok_api_key: ContextVar[str | None] = ContextVar("byok_api_key", default=None)
_request_secrets: ContextVar[tuple[str, ...]] = ContextVar("byok_request_secrets", default=())

_COMMON_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}"),
    re.compile(r"sk-proj-[A-Za-z0-9_-]{8,}"),
    re.compile(r"sk-or-v1-[A-Za-z0-9_-]{8,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"AIza[A-Za-z0-9_-]{16,}"),
    re.compile(r"gsk_[A-Za-z0-9_-]{12,}"),
)
_BEARER_PATTERN = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{12,}", re.IGNORECASE)


def get_byok_api_key() -> str | None:
    """Return the per-request BYOK API key stored in ContextVar (if any)."""
    return _byok_api_key.get()


def get_request_secrets() -> tuple[str, ...]:
    """Return secrets registered for the active request context."""
    return _request_secrets.get()


def set_request_secrets(secrets: Iterable[str]) -> Token[tuple[str, ...]]:
    """Register additional secret strings for redaction during the current context."""
    cleaned = tuple(
        dict.fromkeys(s.strip() for s in secrets if s and len(s.strip()) >= 4)
    )
    existing = _request_secrets.get()
    merged = tuple(dict.fromkeys((*existing, *cleaned)))
    return _request_secrets.set(merged)


def reset_request_secrets(token: Token[tuple[str, ...]]) -> None:
    """Restore the previous request secrets ContextVar."""
    _request_secrets.reset(token)


def scrub_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact registered per-request secrets and common API key patterns from `text`."""
    if not text:
        return text

    result = text
    candidates = [
        s.strip()
        for s in (*get_request_secrets(), *extra_secrets)
        if s and len(s.strip()) >= 4
    ]
    for secret in sorted(set(candidates), key=len, reverse=True):
        if secret in result:
            result = result.replace(secret, REDACTED)

    for pattern in _COMMON_SECRET_PATTERNS:
        result = pattern.sub(REDACTED, result)
    result = _BEARER_PATTERN.sub(rf"\1{REDACTED}", result)
    return result


def scrub_value(value: Any, extra_secrets: Iterable[str] = ()) -> Any:
    """Recursively redact secrets from strings, sequences, and mappings."""
    if isinstance(value, str):
        return scrub_secrets(value, extra_secrets)
    if isinstance(value, tuple):
        return tuple(scrub_value(item, extra_secrets) for item in value)
    if isinstance(value, list):
        return [scrub_value(item, extra_secrets) for item in value]
    if isinstance(value, dict):
        return {k: scrub_value(v, extra_secrets) for k, v in value.items()}
    return value


_scrub_obj = scrub_value


class SecretScrubbingFilter(logging.Filter):
    """Logging filter that redacts API keys from log messages, args, extras, and tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = scrub_secrets(record.msg)
        elif isinstance(record.msg, (dict, list, tuple)):
            record.msg = scrub_value(record.msg)
        if record.args:
            record.args = scrub_value(record.args)
        for key, val in list(record.__dict__.items()):
            if key in {"msg", "args", "exc_info", "exc_text"} or key.startswith("_"):
                continue
            if isinstance(val, (str, dict, list, tuple)):
                record.__dict__[key] = scrub_value(val)
        if record.exc_text:
            record.exc_text = scrub_secrets(record.exc_text)
        elif record.exc_info:
            formatted = "".join(traceback.format_exception(*record.exc_info)).rstrip("\n")
            record.exc_text = scrub_secrets(formatted)
        return True


def install_secret_scrubbing_filters(
    logger_names: Sequence[str] = (
        "",
        "uvicorn",
        "uvicorn.error",
        "uvicorn.access",
        "httpx",
        "httpcore",
        "starlette",
        "fastapi",
        "app",
    ),
) -> SecretScrubbingFilter:
    """Idempotently attach `SecretScrubbingFilter` to loggers and all their handlers."""
    shared_filter = SecretScrubbingFilter()
    for name in logger_names:
        target = logging.getLogger(name)
        if not any(isinstance(f, SecretScrubbingFilter) for f in target.filters):
            target.addFilter(shared_filter)
        for handler in target.handlers:
            if not any(isinstance(f, SecretScrubbingFilter) for f in handler.filters):
                handler.addFilter(shared_filter)
    return shared_filter


class BYOKKeyScrubbingMiddleware:
    """ASGI middleware that isolates `X-LLM-API-Key` into ContextVar and strips it from headers."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers", []))
        filtered_headers: list[tuple[bytes, bytes]] = []
        extracted_key: str | None = None

        for header_name, header_val in raw_headers:
            if header_name.lower() == b"x-llm-api-key":
                decoded = header_val.decode("latin-1").strip()
                if decoded:
                    extracted_key = decoded
                continue
            filtered_headers.append((header_name, header_val))

        clean_scope = dict(scope)
        clean_scope["headers"] = filtered_headers

        key_token = _byok_api_key.set(extracted_key)
        secrets_token = (
            set_request_secrets([extracted_key]) if extracted_key is not None else None
        )
        try:
            await self.app(clean_scope, receive, send)
        except Exception as exc:
            logging.getLogger("app.observability.scrub").exception(
                "Unhandled request error: %s",
                scrub_secrets(str(exc)),
            )
            if scope["type"] == "http":
                resp = JSONResponse(
                    status_code=500,
                    content={"detail": "Internal server error"},
                )
                await resp(clean_scope, receive, send)
            else:
                raise
        finally:
            if secrets_token is not None:
                reset_request_secrets(secrets_token)
            _byok_api_key.reset(key_token)
