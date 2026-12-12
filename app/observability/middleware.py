"""Pure-ASGI reliability & observability middlewares (`RequestId`, body limit, rate limit)."""

from __future__ import annotations

import re
import time
from typing import Any

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.deps import TokenError, decode_access_token
from app.config import get_settings
from app.observability.logging import (
    log_http_request,
    reset_client_ip,
    reset_request_id,
    sanitize_request_id,
    set_client_ip,
    set_request_id,
)
from app.observability.rate_limit import RateLimitRule, SlidingWindowRateLimiter

_CONVERSATION_MESSAGE_PATH_RE = re.compile(r"^/conversations/[^/]+/messages/?$")
_VALIDATE_KEY_PATH_RE = re.compile(r"^/llm/validate-key/?$")


def extract_client_ip(scope: Scope) -> str:
    """Resolve client IP preferring first `X-Forwarded-For` hop when present."""
    raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or [])
    for header_name, header_val in raw_headers:
        if header_name.lower() == b"x-forwarded-for":
            forwarded = header_val.decode("latin-1").split(",")[0].strip()
            if forwarded:
                return forwarded
    client = scope.get("client")
    if isinstance(client, tuple | list) and client and client[0]:
        return str(client[0])
    return "unknown"


def _extract_user_bucket_key(scope: Scope, client_ip: str) -> str:
    """Resolve `user:{id}` from valid bearer JWT or fall back cleanly to IP."""
    for header_name, header_val in scope.get("headers", []):
        if header_name.lower() == b"authorization":
            raw = header_val.decode("latin-1").strip()
            if raw.lower().startswith("bearer "):
                token = raw[7:].strip()
                if token:
                    try:
                        user_id = decode_access_token(token)
                        return f"user:{user_id}"
                    except TokenError:
                        break
            break
    return f"anon_ip:{client_ip}"


def _set_header_bytes(
    raw_headers: list[tuple[bytes, bytes]],
    name: bytes,
    value: bytes,
) -> list[tuple[bytes, bytes]]:
    lower_name = name.lower()
    filtered = [(k, v) for k, v in raw_headers if k.lower() != lower_name]
    filtered.append((name, value))
    return filtered


class RequestIdMiddleware:
    """Bind sanitized `X-Request-ID` into ContextVars, attach response header, log requests."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        raw_req_id: str | None = None
        for header_name, header_val in scope.get("headers", []):
            if header_name.lower() == b"x-request-id":
                raw_req_id = header_val.decode("latin-1")
                break

        request_id = sanitize_request_id(raw_req_id)
        client_ip = extract_client_ip(scope)

        req_token = set_request_id(request_id)
        ip_token = set_client_ip(client_ip)
        t0 = time.perf_counter()
        status_code = 500

        async def _send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 200))
                headers = _set_header_bytes(
                    list(message.get("headers", [])),
                    b"x-request-id",
                    request_id.encode("latin-1"),
                )
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, _send_wrapper)
        finally:
            if scope["type"] == "http":
                latency_ms = (time.perf_counter() - t0) * 1000.0
                log_http_request(
                    method=str(scope.get("method") or "GET"),
                    path=str(scope.get("path") or "/"),
                    status_code=status_code,
                    latency_ms=latency_ms,
                    client_ip=client_ip,
                )
            reset_client_ip(ip_token)
            reset_request_id(req_token)


class _PayloadTooLargeError(Exception):
    """Internal control-flow exception raised when streamed request body exceeds limit."""


class MaxBodySizeMiddleware:
    """Reject HTTP requests whose declared or streamed body exceeds `MAX_REQUEST_BODY_BYTES`."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        max_bytes = get_settings().max_request_body_bytes
        for header_name, header_val in scope.get("headers", []):
            if header_name.lower() == b"content-length":
                try:
                    content_length = int(header_val.decode("latin-1").strip())
                except ValueError:
                    content_length = 0
                if content_length > max_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={
                            "detail": (
                                f"Request body exceeds maximum allowed size of {max_bytes} bytes."
                            ),
                            "error_code": "payload_too_large",
                        },
                    )
                    await resp(scope, receive, send)
                    return
                break

        bytes_seen = 0
        response_started = False

        async def _limited_receive() -> Message:
            nonlocal bytes_seen
            message = await receive()
            if message["type"] == "http.request":
                body = message.get("body") or b""
                bytes_seen += len(body)
                if bytes_seen > max_bytes:
                    raise _PayloadTooLargeError()
            return message

        async def _send_wrapper(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, _limited_receive, _send_wrapper)
        except _PayloadTooLargeError:
            if not response_started:
                resp = JSONResponse(
                    status_code=413,
                    content={
                        "detail": (
                            f"Request body exceeds maximum allowed size of {max_bytes} bytes."
                        ),
                        "error_code": "payload_too_large",
                    },
                )
                await resp(scope, receive, send)


class RateLimitMiddleware:
    """Enforce per-IP and per-user LLM/chat sliding-window rate limits."""

    def __init__(self, app: ASGIApp, *, limiter: SlidingWindowRateLimiter) -> None:
        self.app = app
        self.limiter = limiter

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        settings = get_settings()
        if not settings.rate_limit_enabled:
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method") or "GET").upper()
        path = str(scope.get("path") or "/")

        if method == "OPTIONS" or (method == "GET" and path == "/health"):
            await self.app(scope, receive, send)
            return

        client_ip = extract_client_ip(scope)
        rules: list[RateLimitRule] = [
            RateLimitRule(
                name="ip_per_minute",
                bucket_key=f"ip_min:{client_ip}",
                limit=settings.rate_limit_ip_per_minute,
                window_seconds=60.0,
            )
        ]

        is_chat_or_llm = method == "POST" and (
            _CONVERSATION_MESSAGE_PATH_RE.match(path) is not None
            or _VALIDATE_KEY_PATH_RE.match(path) is not None
        )
        if is_chat_or_llm:
            user_key = _extract_user_bucket_key(scope, client_ip)
            rules.append(
                RateLimitRule(
                    name="user_chat_per_minute",
                    bucket_key=f"chat_min:{user_key}",
                    limit=settings.rate_limit_user_chat_per_minute,
                    window_seconds=60.0,
                )
            )
            rules.append(
                RateLimitRule(
                    name="user_chat_per_day",
                    bucket_key=f"chat_day:{user_key}",
                    limit=settings.rate_limit_user_chat_per_day,
                    window_seconds=86_400.0,
                )
            )

        decision = await self.limiter.check_and_record_many(rules)
        if not decision.allowed:
            headers = {
                "Retry-After": str(decision.retry_after_seconds),
                "X-RateLimit-Limit": str(decision.limit),
                "X-RateLimit-Remaining": "0",
            }
            payload: dict[str, Any] = {
                "detail": (
                    f"Rate limit exceeded ({decision.exceeded_rule}). "
                    f"Retry after {decision.retry_after_seconds} seconds."
                ),
                "error_code": "rate_limited",
                "retry_after": decision.retry_after_seconds,
            }
            resp = JSONResponse(status_code=429, content=payload, headers=headers)
            await resp(scope, receive, send)
            return

        async def _send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start" and decision.limit > 0:
                headers = list(message.get("headers", []))
                headers = _set_header_bytes(
                    headers,
                    b"x-ratelimit-limit",
                    str(decision.limit).encode("latin-1"),
                )
                headers = _set_header_bytes(
                    headers,
                    b"x-ratelimit-remaining",
                    str(decision.remaining).encode("latin-1"),
                )
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, _send_wrapper)
