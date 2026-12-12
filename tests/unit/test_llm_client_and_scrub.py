"""Unit tests for BYOK `LLMClient` adapters, retry policy, scrubbing, and `/llm/validate-key`."""

import json
import logging
from typing import Any

import httpx
import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.api.llm import get_llm_transport
from app.llm.base import (
    LLMAuthError,
    LLMInvalidRequestError,
    LLMMessage,
    LLMToolCall,
    LLMToolSpec,
)
from app.llm.factory import DEFAULT_MODELS_BY_PROVIDER, create_llm_client
from app.llm.providers import AnthropicClient, GeminiClient, OpenAICompatibleClient
from app.main import create_app
from app.observability.scrub import (
    REDACTED,
    SecretScrubbingFilter,
    get_byok_api_key,
    reset_request_secrets,
    scrub_secrets,
    set_request_secrets,
)


class _DummyOutput(BaseModel):
    answer: str


def test_factory_routing_defaults_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `create_llm_client` selects expected adapter/model and rejects bad inputs."""
    for provider, default_model in DEFAULT_MODELS_BY_PROVIDER.items():
        client = create_llm_client(provider, api_key="test-secret-key-1234")
        assert client.provider == provider
        assert client.model == default_model

    ollama = create_llm_client("ollama", api_key=None)
    assert isinstance(ollama, OpenAICompatibleClient)
    assert ollama.provider == "ollama"

    assert isinstance(create_llm_client("gemini", api_key="AIzaDummyKey1234567890"), GeminiClient)
    assert isinstance(
        create_llm_client("anthropic", api_key="sk-ant-dummy-12345678"),
        AnthropicClient,
    )

    with pytest.raises(LLMInvalidRequestError, match="Unsupported LLM provider"):
        create_llm_client("unknown_llm", api_key="sk-123456789012")

    monkeypatch.setenv("LLM_API_KEY", "")
    with pytest.raises(LLMAuthError, match="Missing API key"):
        create_llm_client("openai", api_key=None)


async def test_openai_compatible_tool_calling_and_schema() -> None:
    """Verify OpenAICompatibleClient separates `tools` from `response_format`."""
    captured: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((str(request.url), json.loads(request.content.decode("utf-8"))))
        if "groq.com" in str(request.url):
            assert request.headers["Authorization"] == "Bearer gsk_test_secret_123456"
            return httpx.Response(
                200,
                json={
                    "model": "openai/gpt-oss-120b",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "search_jobs",
                                            "arguments": '{"query": "python backend"}',
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
                },
            )
        assert request.headers["Authorization"] == "Bearer sk-openai-test-123456"
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"answer": "ok"}',
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            },
        )

    groq_client = create_llm_client(
        "groq",
        api_key="gsk_test_secret_123456",
        transport=httpx.MockTransport(handler),
        retry_wait_initial=0.0,
    )
    tool = LLMToolSpec(
        name="search_jobs",
        description="Search active jobs",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}},
    )
    resp = await groq_client.chat(
        [
            LLMMessage(role="system", content="Be concise."),
            LLMMessage(role="user", content="Find python jobs"),
        ],
        tools=[tool],
        response_schema=_DummyOutput,
        temperature=0.0,
    )

    assert len(captured) == 1
    assert captured[0][0] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured[0][1]["tools"][0]["function"]["name"] == "search_jobs"
    # Never combine `tools` and `response_format` on the same request.
    assert "response_format" not in captured[0][1]
    assert resp.tool_calls == [
        LLMToolCall(id="call_1", name="search_jobs", arguments={"query": "python backend"})
    ]
    assert resp.usage.total_tokens == 32

    openai_client = create_llm_client(
        "openai",
        api_key="sk-openai-test-123456",
        transport=httpx.MockTransport(handler),
        retry_wait_initial=0.0,
    )
    schema_resp = await openai_client.chat(
        [LLMMessage(role="user", content="Say ok")],
        tools=None,
        response_schema=_DummyOutput,
        max_tokens=64,
    )
    assert captured[1][1]["response_format"]["type"] == "json_schema"
    assert captured[1][1]["max_completion_tokens"] == 64
    assert "max_tokens" not in captured[1][1]
    assert schema_resp.content == '{"answer": "ok"}'


async def test_gemini_client_payload_and_function_call_parsing() -> None:
    """Verify GeminiClient formats systemInstruction/tools and parses functionCall parts."""
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        assert request.headers["x-goog-api-key"] == "AIzaFakeGeminiKey1234567890"
        assert "key=" not in str(request.url)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Searching now."},
                                {
                                    "functionCall": {
                                        "name": "search_jobs",
                                        "args": {"query": "ml intern"},
                                    }
                                },
                            ],
                        },
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 15,
                    "candidatesTokenCount": 9,
                    "totalTokenCount": 24,
                },
            },
        )

    client = create_llm_client(
        "gemini",
        api_key="AIzaFakeGeminiKey1234567890",
        transport=httpx.MockTransport(handler),
        retry_wait_initial=0.0,
    )
    resp = await client.chat(
        [
            LLMMessage(role="system", content="System guidance"),
            LLMMessage(role="user", content="Find ML internships"),
        ],
        tools=[
            LLMToolSpec(
                name="search_jobs",
                description="Search jobs",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}},
            )
        ],
        max_tokens=128,
    )

    assert captured[0]["systemInstruction"]["parts"][0]["text"] == "System guidance"
    assert captured[0]["tools"][0]["functionDeclarations"][0]["name"] == "search_jobs"
    assert resp.content == "Searching now."
    assert resp.tool_calls[0].name == "search_jobs"
    assert resp.tool_calls[0].arguments == {"query": "ml intern"}
    assert resp.usage.input_tokens == 15


async def test_anthropic_client_payload_and_tool_use_parsing() -> None:
    """Verify AnthropicClient maps system/tool_result blocks and parses tool_use blocks."""
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        assert request.headers["x-api-key"] == "sk-ant-test-secret-123456"
        assert request.headers["anthropic-version"] == "2023-06-01"
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "model": "claude-3-5-haiku-latest",
                "stop_reason": "tool_use",
                "content": [
                    {"type": "text", "text": "Let me look that up."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "get_job_details",
                        "input": {"job_id": "abc"},
                    },
                ],
                "usage": {"input_tokens": 18, "output_tokens": 11},
            },
        )

    client = create_llm_client(
        "anthropic",
        api_key="sk-ant-test-secret-123456",
        transport=httpx.MockTransport(handler),
        retry_wait_initial=0.0,
    )
    resp = await client.chat(
        [
            LLMMessage(role="system", content="Stay grounded."),
            LLMMessage(role="user", content="Check job abc"),
            LLMMessage(
                role="assistant",
                content=None,
                tool_calls=[LLMToolCall(id="toolu_prev", name="search_jobs", arguments={"q": "x"})],
            ),
            LLMMessage(role="tool", tool_call_id="toolu_prev", content='{"jobs": []}'),
        ],
        tools=[
            LLMToolSpec(
                name="get_job_details",
                description="Fetch job details",
                parameters={"type": "object", "properties": {"job_id": {"type": "string"}}},
            )
        ],
    )

    assert captured[0]["system"] == "Stay grounded."
    assert captured[0]["messages"][-1] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_prev", "content": '{"jobs": []}'}
        ],
    }
    assert resp.tool_calls == [
        LLMToolCall(id="toolu_1", name="get_job_details", arguments={"job_id": "abc"})
    ]
    assert resp.usage.total_tokens == 29


async def test_auth_error_never_retries_while_rate_limit_retries_and_scrubs_key() -> None:
    """Verify 401 fails in 1 attempt with scrubbed error, while 429 retries and recovers."""
    secret = "sk-super-secret-byok-99999"
    auth_attempts = 0

    def auth_fail_handler(request: httpx.Request) -> httpx.Response:
        nonlocal auth_attempts
        auth_attempts += 1
        return httpx.Response(
            401,
            json={"error": {"message": f"Incorrect API key provided: {secret}"}},
        )

    auth_client = create_llm_client(
        "openai",
        api_key=secret,
        transport=httpx.MockTransport(auth_fail_handler),
        retry_wait_initial=0.0,
    )
    with pytest.raises(LLMAuthError) as exc_info:
        await auth_client.chat([LLMMessage(role="user", content="hi")])

    assert auth_attempts == 1
    assert secret not in str(exc_info.value)
    assert REDACTED in str(exc_info.value)

    rate_attempts = 0

    def rate_then_ok_handler(request: httpx.Request) -> httpx.Response:
        nonlocal rate_attempts
        rate_attempts += 1
        if rate_attempts == 1:
            return httpx.Response(429, json={"error": {"message": "Too many requests"}})
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            },
        )

    rate_client = create_llm_client(
        "openai",
        api_key=secret,
        transport=httpx.MockTransport(rate_then_ok_handler),
        retry_wait_initial=0.0,
    )
    resp = await rate_client.chat([LLMMessage(role="user", content="hi")])
    assert rate_attempts == 2
    assert resp.content == "ok"


def test_secret_scrubbing_filter_and_middleware_strip_and_redact(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify SecretScrubbingFilter and BYOKKeyScrubbingMiddleware never leak X-LLM-API-Key."""
    secret = "sk-proj-custom-byok-secret-xyz123"
    token = set_request_secrets([secret])
    try:
        assert scrub_secrets(f"Failed with {secret} and AIzaFakeGoogleKey1234567890123") == (
            f"Failed with {REDACTED} and {REDACTED}"
        )

        test_logger = logging.getLogger("test.scrub.logger")
        test_logger.addFilter(SecretScrubbingFilter())
        with caplog.at_level(logging.ERROR, logger="test.scrub.logger"):
            try:
                raise RuntimeError(f"Upstream boom for key {secret}")
            except RuntimeError:
                test_logger.exception("Request failed using %s", secret)

        assert secret not in caplog.text
        assert REDACTED in caplog.text
    finally:
        reset_request_secrets(token)

    # Verify middleware strips X-LLM-API-Key from scope headers, exposes ContextVar,
    # and scrubs unhandled exceptions without echoing the key.
    app = create_app()
    seen_header_present: list[bool] = []
    seen_ctx_key: list[str | None] = []

    @app.get("/_test-byok-inspect")
    def inspect_route(request: Request, boom: bool = False) -> dict[str, str]:
        seen_header_present.append("x-llm-api-key" in request.headers)
        seen_ctx_key.append(get_byok_api_key())
        if boom:
            raise RuntimeError(f"Crashed holding {secret}")
        return {"ok": "yes"}

    client = TestClient(app, raise_server_exceptions=False)
    ok_resp = client.get("/_test-byok-inspect", headers={"X-LLM-API-Key": secret})
    assert ok_resp.status_code == 200
    assert seen_header_present == [False]
    assert seen_ctx_key == [secret]
    assert get_byok_api_key() is None

    caplog.clear()
    with caplog.at_level(logging.ERROR):
        err_resp = client.get("/_test-byok-inspect?boom=true", headers={"X-LLM-API-Key": secret})
    assert err_resp.status_code == 500
    assert secret not in err_resp.text
    assert secret not in caplog.text


def test_validate_key_endpoint_valid_invalid_and_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify `POST /llm/validate-key` returns 200 for valid keys and 401 without leaks."""
    valid_secret = "sk-valid-byok-test-1234567890"
    bad_secret = "sk-invalid-byok-test-0987654321"

    def mock_handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        if valid_secret in auth:
            return httpx.Response(
                200,
                json={
                    "model": "gpt-4o-mini",
                    "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
                },
            )
        return httpx.Response(
            401,
            json={"error": {"message": f"Invalid key {bad_secret}"}},
        )

    app = create_app()
    app.dependency_overrides[get_llm_transport] = lambda: httpx.MockTransport(mock_handler)
    client = TestClient(app)

    missing_resp = client.post("/llm/validate-key", headers={"X-LLM-Provider": "openai"})
    assert missing_resp.status_code == 401

    ok_resp = client.post(
        "/llm/validate-key",
        headers={"X-LLM-Provider": "openai", "X-LLM-API-Key": valid_secret},
    )
    assert ok_resp.status_code == 200
    ok_body = ok_resp.json()
    assert ok_body["valid"] is True
    assert ok_body["provider"] == "openai"
    assert ok_body["model"] == "gpt-4o-mini"
    assert isinstance(ok_body["latency_ms"], int)

    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        bad_resp = client.post(
            "/llm/validate-key",
            headers={"X-LLM-Provider": "openai", "X-LLM-API-Key": bad_secret},
        )
    assert bad_resp.status_code == 401
    bad_body = bad_resp.json()
    assert bad_body["valid"] is False
    assert bad_body["error_code"] == "invalid_api_key"
    assert bad_secret not in bad_resp.text
    assert bad_secret not in caplog.text
