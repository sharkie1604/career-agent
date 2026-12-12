"""Unit tests for Phase 12 Task 12.1 reliability, observability, and security controls."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Generator
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.chat import send_conversation_message
from app.api.deps import create_access_token, get_current_user
from app.api.llm import get_llm_transport
from app.config import Settings, get_settings
from app.llm.base import (
    LLMAuthError,
    LLMCircuitOpenError,
    LLMInvalidRequestError,
    LLMMessage,
    LLMProviderError,
    LLMRateLimitError,
)
from app.llm.factory import create_llm_client
from app.llm.resilience import CircuitBreakerRegistry, execute_llm_with_resilience
from app.main import create_app
from app.models.user import UserRecord
from app.observability.logging import (
    JSONLogFormatter,
    estimate_llm_cost_usd,
    get_request_id,
    log_agent_turn,
    log_llm_call,
    log_tool_call,
    sanitize_request_id,
)
from app.observability.middleware import (
    MaxBodySizeMiddleware,
    RateLimitMiddleware,
    RequestIdMiddleware,
)
from app.observability.rate_limit import RateLimitRule, SlidingWindowRateLimiter
from app.observability.scrub import REDACTED, SecretScrubbingFilter


class _MutableClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


@pytest.fixture(autouse=True)
def _reset_settings_cache() -> Generator[None, None, None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_cors_config_rejects_wildcard_and_exposes_observability_headers() -> None:
    """Verify explicit CORS config validation rejects `*` and exposes required headers."""
    with pytest.raises(ValidationError, match="Wildcard"):
        Settings(cors_allowed_origins=["*"])

    parsed = Settings(cors_allowed_origins="http://localhost:5173,https://career.example.com")  # type: ignore[arg-type]
    assert parsed.cors_allowed_origins == [
        "http://localhost:5173",
        "https://career.example.com",
    ]

    app = create_app()
    client = TestClient(app)
    preflight = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "Authorization,X-LLM-API-Key,X-Request-ID",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://localhost:5173"
    exposed = (preflight.headers.get("access-control-expose-headers") or "").lower()
    # Preflight mirrors expose headers on actual responses; check actual GET response headers too.
    resp = client.get("/health", headers={"Origin": "http://localhost:5173"})
    actual_exposed = resp.headers.get("access-control-expose-headers", "").lower()
    combined_exposed = f"{exposed},{actual_exposed}"
    for h in ("x-request-id", "retry-after", "x-ratelimit-limit", "x-ratelimit-remaining"):
        assert h in combined_exposed


async def test_sliding_window_rate_limiter_per_ip_per_user_and_health_exemption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per-IP, per-user burst/daily 429s with Retry-After, and `/health` exemption."""
    clock = _MutableClock(1000.0)
    limiter = SlidingWindowRateLimiter(clock=clock)

    # Pure limiter check: 2 req / 60s allows 2, denies 3rd cleanly, recovers after 60s.
    r1 = await limiter.check_and_record("ip:1.2.3.4", limit=2, window_seconds=60.0)
    r2 = await limiter.check_and_record("ip:1.2.3.4", limit=2, window_seconds=60.0)
    r3 = await limiter.check_and_record("ip:1.2.3.4", limit=2, window_seconds=60.0)
    assert r1.allowed and r1.remaining == 1
    assert r2.allowed and r2.remaining == 0
    assert not r3.allowed and r3.retry_after_seconds == 60

    clock.advance(60.1)
    r4 = await limiter.check_and_record("ip:1.2.3.4", limit=2, window_seconds=60.0)
    assert r4.allowed and r4.remaining == 1

    # Atomic multi-rule check must not consume rule 2 when rule 1 denies.
    deny_res = await limiter.check_and_record_many(
        [
            RateLimitRule("tight", "k_tight", limit=0, window_seconds=60.0),
            RateLimitRule("second", "k_second", limit=1, window_seconds=60.0),
        ]
    )
    assert not deny_res.allowed
    still_available = await limiter.check_and_record("k_second", limit=1, window_seconds=60.0)
    assert still_available.allowed

    # HTTP integration with RateLimitMiddleware + /health exemption + per-user limits.
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RATE_LIMIT_IP_PER_MINUTE", "3")
    monkeypatch.setenv("RATE_LIMIT_USER_CHAT_PER_MINUTE", "2")
    monkeypatch.setenv("RATE_LIMIT_USER_CHAT_PER_DAY", "5")
    get_settings.cache_clear()

    test_app = FastAPI()
    shared_limiter = SlidingWindowRateLimiter(clock=clock)

    @test_app.get("/health")
    def _health() -> dict[str, str]:
        return {"status": "ok"}

    @test_app.get("/items")
    def _items() -> dict[str, str]:
        return {"ok": "yes"}

    @test_app.post("/llm/validate-key")
    def _validate() -> dict[str, bool]:
        return {"valid": True}

    @test_app.post("/conversations/{conv_id}/messages")
    def _chat(conv_id: str) -> dict[str, str]:
        return {"conv_id": conv_id}

    test_app.add_middleware(RateLimitMiddleware, limiter=shared_limiter)
    test_app.add_middleware(RequestIdMiddleware)
    client = TestClient(test_app)

    user_a = uuid4()
    user_b = uuid4()
    token_a = create_access_token(user_a)
    token_b = create_access_token(user_b)

    # User A makes 2 chat turns -> allowed; 3rd exceeds user_chat_per_minute=2 before IP limit!
    for idx in range(2):
        res = client.post(
            f"/conversations/{uuid4()}/messages",
            headers={
                "Authorization": f"Bearer {token_a}",
                "X-Forwarded-For": f"10.0.0.{idx + 1}",
            },
        )
        assert res.status_code == 200
        assert res.headers.get("X-Request-ID")

    burst_denied = client.post(
        f"/conversations/{uuid4()}/messages",
        headers={"Authorization": f"Bearer {token_a}", "X-Forwarded-For": "10.0.0.9"},
    )
    assert burst_denied.status_code == 429
    assert int(burst_denied.headers["Retry-After"]) >= 1
    assert burst_denied.headers["X-RateLimit-Limit"] == "2"
    assert burst_denied.headers["X-RateLimit-Remaining"] == "0"
    assert burst_denied.headers.get("X-Request-ID")
    assert burst_denied.json()["error_code"] == "rate_limited"

    # Different user (User B) is unaffected by User A's per-user limit.
    ok_b = client.post(
        f"/conversations/{uuid4()}/messages",
        headers={"Authorization": f"Bearer {token_b}", "X-Forwarded-For": "10.0.0.10"},
    )
    assert ok_b.status_code == 200

    # Per-IP limit blocks 4th general API request from same IP, but `/health` remains exempt!
    for _ in range(3):
        assert client.get("/items", headers={"X-Forwarded-For": "192.168.1.50"}).status_code == 200
    ip_denied = client.get("/items", headers={"X-Forwarded-For": "192.168.1.50"})
    assert ip_denied.status_code == 429
    assert "Retry-After" in ip_denied.headers

    for _ in range(5):
        health_ok = client.get("/health", headers={"X-Forwarded-For": "192.168.1.50"})
        assert health_ok.status_code == 200

    # Advance across minute windows so 5 daily requests pass without tripping 2/min burst.
    clock.advance(61.0)
    for idx in range(2):
        res = client.post(
            f"/conversations/{uuid4()}/messages",
            headers={"Authorization": f"Bearer {token_a}", "X-Forwarded-For": f"10.0.1.{idx}"},
        )
        assert res.status_code == 200
    clock.advance(61.0)
    res_fifth = client.post(
        f"/conversations/{uuid4()}/messages",
        headers={"Authorization": f"Bearer {token_a}", "X-Forwarded-For": "10.0.2.1"},
    )
    assert res_fifth.status_code == 200

    day_denied = client.post(
        f"/conversations/{uuid4()}/messages",
        headers={"Authorization": f"Bearer {token_a}", "X-Forwarded-For": "10.0.2.99"},
    )
    assert day_denied.status_code == 429
    assert day_denied.headers["X-RateLimit-Limit"] == "5"
    assert "user_chat_per_day" in day_denied.json()["detail"]


async def test_max_body_size_middleware_rejects_oversized_declared_and_streamed_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HTTP 413 Payload Too Large on both declared Content-Length and streamed chunks."""
    monkeypatch.setenv("MAX_REQUEST_BODY_BYTES", "1024")
    get_settings.cache_clear()

    small_app = FastAPI()

    @small_app.post("/echo")
    async def _echo(request: Request) -> dict[str, int]:
        body = await request.body()
        return {"size": len(body)}

    small_app.add_middleware(MaxBodySizeMiddleware)
    small_app.add_middleware(RequestIdMiddleware)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=small_app),
        base_url="http://test.local",
    ) as client:
        ok_res = await client.post("/echo", content=b"x" * 512)
        assert ok_res.status_code == 200
        assert ok_res.json()["size"] == 512

        too_big = await client.post("/echo", content=b"x" * 2048)
        assert too_big.status_code == 413
        assert too_big.json()["error_code"] == "payload_too_large"
        assert too_big.headers.get("X-Request-ID")

        # Streamed chunked upload without Content-Length header must also fail at 413 cleanly.
        async def _chunk_gen():
            yield b"a" * 600
            yield b"b" * 600

        stream_too_big = await client.post("/echo", content=_chunk_gen())
        assert stream_too_big.status_code == 413
        assert stream_too_big.json()["error_code"] == "payload_too_large"


async def test_tenacity_retries_and_circuit_breaker_byok_isolation() -> None:
    """Verify retries on 429/503/timeout, no retry on 400/401, and breaker isolation."""
    clock = _MutableClock(100.0)
    breaker = CircuitBreakerRegistry(
        failure_threshold=5,
        recovery_timeout_seconds=30.0,
        clock=clock,
    )

    # 1. Permanent errors (400, 401) fail immediately (1 attempt) and NEVER open circuit breaker.
    perm_attempts = 0

    def perm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal perm_attempts
        perm_attempts += 1
        code = 401 if "auth" in str(request.content) else 400
        return httpx.Response(code, json={"error": {"message": "bad request or key"}})

    bad_client = create_llm_client(
        "openai",
        api_key="sk-bad-user-key-123456",
        transport=httpx.MockTransport(perm_handler),
        max_attempts=3,
        retry_wait_initial=0.0,
        circuit_breaker=breaker,
    )
    for idx in range(7):
        with pytest.raises((LLMAuthError, LLMInvalidRequestError)):
            await bad_client.chat(
                [LLMMessage(role="user", content="auth" if idx % 2 == 0 else "bad")]
            )
    assert perm_attempts == 7  # Zero retries for 401/400!
    assert breaker.get_state("openai") == "closed"

    # Personal 429 quota retries up to max_attempts, still MUST NOT open shared circuit breaker.
    quota_attempts = 0

    def quota_handler(request: httpx.Request) -> httpx.Response:
        nonlocal quota_attempts
        quota_attempts += 1
        return httpx.Response(429, json={"error": {"message": "quota exceeded"}})

    quota_client = create_llm_client(
        "openai",
        api_key="sk-quota-user-123456",
        transport=httpx.MockTransport(quota_handler),
        max_attempts=2,
        retry_wait_initial=0.0,
        circuit_breaker=breaker,
    )
    for _ in range(6):
        with pytest.raises(LLMRateLimitError):
            await quota_client.chat([LLMMessage(role="user", content="hi")])
    assert quota_attempts == 12
    assert breaker.get_state("openai") == "closed"

    # 2. Five consecutive 503/timeout failures trip OPEN; 6th fails fast cleanly.
    outage_attempts = 0

    def outage_handler(request: httpx.Request) -> httpx.Response:
        nonlocal outage_attempts
        outage_attempts += 1
        if outage_attempts % 2 == 1:
            raise httpx.ReadTimeout("upstream timeout")
        return httpx.Response(503, json={"error": {"message": "service unavailable"}})

    outage_client = create_llm_client(
        "gemini",
        api_key="AIzaOutageTest1234567890",
        transport=httpx.MockTransport(outage_handler),
        max_attempts=2,
        retry_wait_initial=0.0,
        circuit_breaker=breaker,
    )
    for _ in range(5):
        with pytest.raises(LLMProviderError):
            await outage_client.chat([LLMMessage(role="user", content="hi")])
    assert breaker.get_state("gemini") == "open"
    assert breaker.get_state("openai") == "closed"  # Independent per provider!

    calls_before_open = outage_attempts
    with pytest.raises(LLMCircuitOpenError) as open_exc:
        await outage_client.chat([LLMMessage(role="user", content="fast fail")])
    assert outage_attempts == calls_before_open  # Failed fast without HTTP call!
    assert open_exc.value.retry_after_seconds == 30

    # 3. After cooldown (30s), breaker enters HALF_OPEN -> failed probe re-opens -> recovery closes.
    clock.advance(31.0)
    assert breaker.get_state("gemini") == "half_open"
    with pytest.raises(LLMProviderError):
        await outage_client.chat([LLMMessage(role="user", content="failed probe")])
    assert breaker.get_state("gemini") == "open"

    clock.advance(31.0)
    probe_res = await execute_llm_with_resilience(
        provider="gemini",
        api_key="AIzaOutageTest1234567890",
        fn=lambda: _async_return("recovered"),
        circuit_breaker=breaker,
    )
    assert probe_res == "recovered"
    assert breaker.get_state("gemini") == "closed"


async def _async_return(val: str) -> str:
    return val


async def test_chat_sse_translates_circuit_open_to_friendly_error_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SSE endpoint converts `LLMCircuitOpenError` into a friendly `event: error` frame."""

    class _CircuitOpenClient:
        provider = "groq"
        model = "openai/gpt-oss-120b"

        async def chat(self, *args: Any, **kwargs: Any) -> Any:
            raise LLMCircuitOpenError(provider="groq", retry_after_seconds=18)

    class _FakeConn:
        def execute(self, *args: Any, **kwargs: Any) -> Any:
            class _Row:
                def fetchone(self) -> tuple[int]:
                    return (1,)

            return _Row()

    class _FakeDB:
        def connection(self) -> _FakeConn:
            return _FakeConn()

        def rollback(self) -> None:
            pass

        def commit(self) -> None:
            pass

    monkeypatch.setattr("app.api.chat._assert_conversation_owned", lambda *a, **kw: None)

    class _FakeOrch:
        def __init__(self, **kwargs: Any) -> None:
            self.llm_client = kwargs["llm_client"]

        async def run_turn(self, msg: str):
            await self.llm_client.chat([])
            yield  # pragma: no cover

    monkeypatch.setattr("app.api.chat.AgentOrchestrator", _FakeOrch)

    from app.api.chat import ChatTurnRequest

    now_ts = datetime.now(UTC)
    response = await send_conversation_message(
        conversation_id=UUID("11111111-1111-1111-1111-111111111111"),
        payload=ChatTurnRequest(message="Find Python roles"),
        current_user=UserRecord(
            id=uuid4(),
            is_anonymous=True,
            created_at=now_ts,
            last_active_at=now_ts,
        ),
        llm_client=_CircuitOpenClient(),
        embedder=object(),  # type: ignore[arg-type]
        db=_FakeDB(),  # type: ignore[arg-type]
    )
    assert isinstance(response, StreamingResponse)
    chunks: list[str] = []
    async for chunk in response.body_iterator:
        chunks.append(chunk if isinstance(chunk, str) else bytes(chunk).decode("utf-8"))
    body = "".join(chunks)
    assert "event: error" in body
    assert '"error_code": "circuit_open"' in body
    assert '"retry_after": 18' in body
    assert "API Settings" in body


def test_json_logging_request_id_telemetry_and_scrubbing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify valid JSON logs with `request_id`, telemetry events, and zero BYOK key leaks."""
    assert sanitize_request_id("req_abc-123.xyz") == "req_abc-123.xyz"
    assert sanitize_request_id("bad\r\ninjection") != "bad\r\ninjection"
    assert estimate_llm_cost_usd("qwen2.5-coder:7b", 1000, 500) == 0.0
    assert estimate_llm_cost_usd("gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.75)

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setLevel(logging.INFO)
    handler.setFormatter(JSONLogFormatter())
    handler.addFilter(SecretScrubbingFilter())

    root_logger = logging.getLogger()
    app = create_app()
    root_logger.addHandler(handler)

    byok_secret = "sk-proj-super-secret-byok-trace-987654"
    app.dependency_overrides[get_llm_transport] = lambda: httpx.MockTransport(
        lambda req: httpx.Response(
            401,
            json={"error": {"message": f"Invalid secret key {byok_secret}"}},
        )
    )

    @app.get("/_test-obs-context")
    def _obs_route(request: Request) -> dict[str, str | None]:
        req_id = get_request_id()
        log_llm_call(
            provider="openai",
            model="gpt-4o-mini",
            input_tokens=100,
            output_tokens=20,
            estimated_cost_usd=0.000027,
            latency_ms=42.5,
            status="ok",
        )
        log_tool_call(tool_name="search_jobs", latency_ms=14, ok=True)
        log_agent_turn(
            provider="openai",
            model="gpt-4o-mini",
            prompt_version="v1",
            input_tokens=100,
            output_tokens=20,
            estimated_cost_usd=0.000027,
            latency_ms=65.0,
            tool_calls_count=1,
            status="ok",
        )
        # Verify SecretScrubbingFilter + JSONLogFormatter redact extras and message secrets.
        logging.getLogger("app.test").error(
            "Diagnostic holding key %s",
            byok_secret,
            extra={"bad_extra": f"header={byok_secret}"},
        )
        return {"request_id": req_id}

    @app.get("/_test-obs-crash")
    def _obs_crash() -> None:
        raise RuntimeError(f"Unhandled crash with {byok_secret}")

    now_ts = datetime.now(UTC)
    app.dependency_overrides[get_current_user] = lambda: UserRecord(
        id=uuid4(),
        is_anonymous=True,
        created_at=now_ts,
        last_active_at=now_ts,
    )

    try:
        client = TestClient(app, raise_server_exceptions=False)
        ok_resp = client.get(
            "/_test-obs-context",
            headers={"X-Request-ID": "trace-12.34", "X-LLM-API-Key": byok_secret},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.headers["X-Request-ID"] == "trace-12.34"
        assert ok_resp.json()["request_id"] == "trace-12.34"

        val_resp = client.post(
            "/llm/validate-key",
            headers={
                "X-LLM-Provider": "openai",
                "X-LLM-API-Key": byok_secret,
                "X-Request-ID": "val-req-99",
            },
        )
        assert val_resp.status_code == 401
        assert byok_secret not in val_resp.text
        assert val_resp.headers["X-Request-ID"] == "val-req-99"

        crash_resp = client.get(
            "/_test-obs-crash",
            headers={"X-LLM-API-Key": byok_secret, "X-Request-ID": "crash-req-1"},
        )
        assert crash_resp.status_code == 500
        assert byok_secret not in crash_resp.text
        assert crash_resp.headers["X-Request-ID"] == "crash-req-1"
    finally:
        root_logger.removeHandler(handler)

    raw_output = stream.getvalue()
    assert byok_secret not in raw_output

    lines = [line for line in raw_output.splitlines() if line.strip()]
    assert lines
    parsed_logs = [json.loads(line) for line in lines]

    events_seen = {entry.get("event") for entry in parsed_logs}
    assert {"http_request", "llm_call", "tool_call", "agent_turn"}.issubset(events_seen)

    for entry in parsed_logs:
        assert "timestamp" in entry
        assert "level" in entry
        assert "logger" in entry
        assert "request_id" in entry
        assert "message" in entry

    diag_logs = [e for e in parsed_logs if e.get("logger") == "app.test"]
    assert diag_logs
    assert REDACTED in diag_logs[0]["message"]
    assert REDACTED in diag_logs[0]["bad_extra"]
    assert any(
        e.get("event") == "http_request" and e.get("request_id") == "trace-12.34"
        for e in parsed_logs
    )
