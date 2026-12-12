"""Contract unit tests covering multi-step tool calling across all six BYOK LLM providers."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from app.agent.orchestrator import AgentOrchestrator
from app.agent.schemas import GetJobDetailsArgs, SearchJobsArgs
from app.agent.tools import ToolExecutionContext, ToolExecutionOutcome, ToolRegistry
from app.api.llm import get_llm_transport
from app.llm.base import (
    LLMInvalidRequestError,
    LLMMessage,
    LLMResponse,
    LLMToolCall,
    LLMToolSpec,
    normalize_tool_schema,
)
from app.llm.factory import create_llm_client
from app.main import create_app
from app.observability.scrub import REDACTED


class _NestedAddress(BaseModel):
    city: str
    remote_ok: bool | None = None


class _NestedToolModel(BaseModel):
    """Tool schema with `$defs`, `$ref`, and `anyOf` nullables."""

    query: str = Field(..., description="Primary query")
    address: _NestedAddress | None = Field(default=None, description="Optional location filter")


class _StrictDummyResponse(BaseModel):
    answer: str


class _UnusedEmbedder:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 768 for _ in texts]


class _FixedSearchRegistry(ToolRegistry):
    def __init__(self, job_id: UUID) -> None:
        super().__init__()
        self._job_id = job_id

    async def execute(
        self,
        tool_name: str,
        raw_arguments: dict[str, Any] | str,
        ctx: ToolExecutionContext,
    ) -> ToolExecutionOutcome:
        del raw_arguments, ctx
        return ToolExecutionOutcome(
            tool_name=tool_name,
            payload={
                "jobs": [
                    {
                        "ref": "J1",
                        "job_id": str(self._job_id),
                        "title": "Backend Engineer (Python)",
                        "company_name": "ObsidianTech",
                        "location_raw": "Bengaluru, India",
                        "remote_type": "remote",
                        "skills": ["Python", "PostgreSQL"],
                        "matched_skills": ["Python"],
                        "final_score": 0.91,
                        "apply_url": "https://example.com/apply",
                    }
                ],
                "count": 1,
            },
            latency_ms=3,
            error=None,
            referenced_job_ids={self._job_id},
        )


class _TestOrchestrator(AgentOrchestrator):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.persisted: dict[str, Any] | None = None

    def _assemble_context(self, user_message: str) -> tuple[list[LLMMessage], str | None]:
        return [
            LLMMessage(role="system", content=self._system_prompt),
            LLMMessage(role="user", content=user_message),
        ], None

    def _fetch_saved_job_ids(self) -> set[UUID]:
        return set()

    def _fetch_last_search_args(self) -> dict[str, Any] | None:
        return None

    def _persist_turn(self, **kwargs: Any) -> UUID:
        self.persisted = kwargs
        return uuid4()


def _schema_contains_key(node: Any, forbidden: str) -> bool:
    if isinstance(node, dict):
        if forbidden in node:
            return True
        return any(_schema_contains_key(v, forbidden) for v in node.values())
    if isinstance(node, list):
        return any(_schema_contains_key(item, forbidden) for item in node)
    return False


def test_normalize_tool_schema_flattens_pydantic_and_inlines_refs() -> None:
    """Verify `$defs`/`$ref` inlining, `anyOf` null flattening, and required preservation."""
    search_schema = normalize_tool_schema(SearchJobsArgs.model_json_schema())
    assert search_schema["type"] == "object"
    assert search_schema["required"] == ["query"]
    assert not _schema_contains_key(search_schema, "title")
    assert not _schema_contains_key(search_schema, "default")
    assert not _schema_contains_key(search_schema, "anyOf")
    assert search_schema["properties"]["location"]["type"] == "string"
    assert search_schema["properties"]["remote_type"]["enum"] == ["remote", "hybrid", "onsite"]
    assert search_schema["properties"]["posted_within_days"]["type"] == "integer"

    nested_schema = normalize_tool_schema(
        _NestedToolModel.model_json_schema(),
        strip_additional_properties=True,
    )
    assert "$defs" not in nested_schema
    assert not _schema_contains_key(nested_schema, "$ref")
    assert not _schema_contains_key(nested_schema, "anyOf")
    assert nested_schema["required"] == ["query"]
    addr = nested_schema["properties"]["address"]
    assert addr["type"] == "object"
    assert addr["description"] == "Optional location filter"
    assert addr["properties"]["city"]["type"] == "string"
    assert addr["properties"]["remote_ok"]["type"] == "boolean"


async def test_gemini_thought_signature_provider_parts_parallel_responses_and_schema() -> None:
    """Verify Gemini preserves `thoughtSignature`/`provider_parts` and groups parallel tools."""
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        if len(captured) == 1:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"thought": True, "text": "Internal Gemini reasoning."},
                                    {
                                        "functionCall": {
                                            "id": "fc_call_1",
                                            "name": "search_jobs",
                                            "args": {"query": "python backend"},
                                        },
                                        "thoughtSignature": "SIG_GEM_4_OPAQUE",
                                    },
                                    {
                                        "functionCall": {
                                            "id": "fc_call_2",
                                            "name": "get_job_details",
                                            "args": {
                                                "job_id": "11111111-1111-1111-1111-111111111111"
                                            },
                                        },
                                    },
                                ],
                            },
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [{"text": '{"message": "Done", "jobs": []}'}],
                        },
                    }
                ]
            },
        )

    client = create_llm_client(
        "gemini",
        api_key="AIzaFakeGeminiContract123456",
        model="gemini-4-hydrogen",
        transport=httpx.MockTransport(handler),
        retry_wait_initial=0.0,
    )
    tool_specs = [
        LLMToolSpec(
            name="search_jobs",
            description="Search jobs",
            parameters=SearchJobsArgs.model_json_schema(),
        ),
        LLMToolSpec(
            name="get_job_details",
            description="Inspect job details",
            parameters=GetJobDetailsArgs.model_json_schema(),
        ),
    ]

    step1 = await client.chat(
        [LLMMessage(role="user", content="Find Python jobs and inspect one")],
        tools=tool_specs,
        response_schema=_StrictDummyResponse,
    )
    assert step1.content is None  # `"thought": True` text must not leak into content.
    assert step1.tool_calls[0].thought_signature == "SIG_GEM_4_OPAQUE"
    assert step1.provider_parts is not None and len(step1.provider_parts) == 3

    # Step 1 request must strip unsupported schema fields and omit responseMimeType when tools set.
    fn_decls = captured[0]["tools"][0]["functionDeclarations"]
    assert not _schema_contains_key(fn_decls, "additionalProperties")
    assert not _schema_contains_key(fn_decls, "anyOf")
    assert not _schema_contains_key(fn_decls, "minimum")
    assert fn_decls[1]["parameters"]["properties"]["job_id"].get("format") is None
    assert "responseMimeType" not in (captured[0].get("generationConfig") or {})

    # Send tool outputs in reverse order to confirm Gemini groups + aligns them to functionCalls.
    step2 = await client.chat(
        [
            LLMMessage(role="user", content="Find Python jobs and inspect one"),
            LLMMessage(
                role="assistant",
                content=step1.content,
                tool_calls=step1.tool_calls,
                provider_parts=step1.provider_parts,
            ),
            LLMMessage(role="tool", tool_call_id="fc_call_2", content='{"title": "Job 2"}'),
            LLMMessage(role="tool", tool_call_id="fc_call_1", content='{"jobs": []}'),
        ],
        tools=tool_specs,
    )
    assert step2.content == '{"message": "Done", "jobs": []}'

    step2_contents = captured[1]["contents"]
    assert step2_contents[1]["role"] == "model"
    assert step2_contents[1]["parts"] == step1.provider_parts
    assert step2_contents[2]["role"] == "user"
    assert len(step2_contents[2]["parts"]) == 2
    assert step2_contents[2]["parts"][0]["functionResponse"]["name"] == "search_jobs"
    assert step2_contents[2]["parts"][0]["functionResponse"]["id"] == "fc_call_1"
    assert step2_contents[2]["parts"][1]["functionResponse"]["name"] == "get_job_details"
    assert step2_contents[2]["parts"][1]["functionResponse"]["id"] == "fc_call_2"

    # Also test fallback serialization without provider_parts when thought_signature is attached.
    await client.chat(
        [
            LLMMessage(role="user", content="Retry"),
            LLMMessage(
                role="assistant",
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="search_jobs",
                        arguments={"query": "go"},
                        thought_signature="SIG_FALLBACK_99",
                    )
                ],
            ),
            LLMMessage(role="tool", tool_call_id="c1", name="search_jobs", content="{}"),
        ]
    )
    assert captured[2]["contents"][1]["parts"][0]["thoughtSignature"] == "SIG_FALLBACK_99"
    assert "id" not in captured[2]["contents"][2]["parts"][0]["functionResponse"]


async def test_groq_schema_normalization_no_response_format_and_tool_use_failed_recovery() -> None:
    """Verify Groq omits `response_format` with tools, flattens `anyOf`, and recovers 400s."""
    requests_seen: list[dict[str, Any]] = []

    # Case 1: Groq 400 tool_use_failed with XML <function=...> tag in failed_generation
    def xml_recover_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests_seen.append(body)
        bad_gen = '<function=search_jobs>{"query": "python backend"}</function>'
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "Tool call validation failed",
                    "code": "tool_use_failed",
                    "failed_generation": bad_gen,
                }
            },
        )

    client1 = create_llm_client(
        "groq",
        api_key="gsk_test_contract_123456",
        model="openai/gpt-oss-120b",
        transport=httpx.MockTransport(xml_recover_handler),
        retry_wait_initial=0.0,
    )
    tools = [
        LLMToolSpec(
            name="search_jobs",
            description="Search jobs",
            parameters=SearchJobsArgs.model_json_schema(),
        )
    ]
    recovered = await client1.chat(
        [LLMMessage(role="user", content="Find python jobs")],
        tools=tools,
        response_schema=_StrictDummyResponse,
    )
    assert len(requests_seen) == 1
    assert "response_format" not in requests_seen[0]
    assert not _schema_contains_key(requests_seen[0]["tools"], "anyOf")
    assert recovered.tool_calls == [
        LLMToolCall(
            id="groq_recovered_1",
            name="search_jobs",
            arguments={"query": "python backend"},
        )
    ]

    # Case 2: Unparseable failed_generation triggers one clean retry and succeeds on 200
    retry_requests: list[dict[str, Any]] = []

    def retry_then_ok_handler(request: httpx.Request) -> httpx.Response:
        retry_requests.append(json.loads(request.content.decode("utf-8")))
        if len(retry_requests) == 1:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Failed to call a function",
                        "code": "tool_use_failed",
                        "failed_generation": "garbled non-json output",
                    }
                },
            )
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
                                    "id": "call_ok",
                                    "type": "function",
                                    "function": {
                                        "name": "search_jobs",
                                        "arguments": '{"query": "backend"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
            },
        )

    client2 = create_llm_client(
        "groq",
        api_key="gsk_test_contract_123456",
        model="qwen/qwen3.8-27b",
        transport=httpx.MockTransport(retry_then_ok_handler),
        retry_wait_initial=0.0,
    )
    ok_resp = await client2.chat(
        [LLMMessage(role="user", content="Find backend jobs")],
        tools=tools,
    )
    assert len(retry_requests) == 2
    assert ok_resp.tool_calls[0].id == "call_ok"

    # Case 3: Persistent Groq 400 tool_use_failed after search_jobs hits -> fallback cards
    secret = "gsk_super_secret_leaked_key_999"

    def step2_400_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        has_tool_result = any(m.get("role") == "tool" for m in body["messages"])
        if not has_tool_result:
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
                                        "id": "tc_search",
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
                },
            )
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": f"tool_use_failed with key {secret}",
                    "code": "tool_use_failed",
                    "failed_generation": f"not valid xml or json holding {secret}",
                }
            },
        )

    client3 = create_llm_client(
        "groq",
        api_key=secret,
        model="openai/gpt-oss-120b",
        transport=httpx.MockTransport(step2_400_handler),
        retry_wait_initial=0.0,
    )
    real_job_id = uuid4()
    orch = _TestOrchestrator(
        llm_client=client3,
        tool_registry=_FixedSearchRegistry(real_job_id),
        conn=None,  # type: ignore[arg-type]
        user_id=uuid4(),
        conversation_id=uuid4(),
        embedder=_UnusedEmbedder(),
    )
    events = [ev async for ev in orch.run_turn("Python backend engineer in Bengaluru")]
    assert events[-1].event == "final"
    assert len(events[-1].data["jobs"]) == 1
    assert events[-1].data["jobs"][0]["job_id"] == str(real_job_id)

    # Also ensure direct raised LLMInvalidRequestError scrubs secret from failed_generation
    with pytest.raises(LLMInvalidRequestError) as exc_info:
        await client3.chat(
            [
                LLMMessage(role="user", content="hi"),
                LLMMessage(role="tool", tool_call_id="t1", name="search_jobs", content="{}"),
            ]
        )
    assert secret not in str(exc_info.value)
    assert REDACTED in str(exc_info.value)
    assert exc_info.value.failed_generation is not None
    assert secret not in exc_info.value.failed_generation
    assert REDACTED in exc_info.value.failed_generation


async def test_openai_max_completion_tokens_and_reasoning_temperature_suppression() -> None:
    """Verify OpenAI uses `max_completion_tokens` and omits temperature on o3/o4/gpt-5 models."""
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    for model_id in ("o4-mini", "gpt-5-mini", "o3"):
        client = create_llm_client(
            "openai",
            api_key="sk-proj-test-openai-123456",
            model=model_id,
            transport=httpx.MockTransport(handler),
            retry_wait_initial=0.0,
        )
        await client.chat(
            [LLMMessage(role="user", content="Test")],
            tools=[
                LLMToolSpec(
                    name="search_jobs",
                    description="Search jobs",
                    parameters=SearchJobsArgs.model_json_schema(),
                )
            ],
            response_schema=_StrictDummyResponse,
            max_tokens=512,
            temperature=0.2,
            top_p=0.9,
        )

    assert len(seen_payloads) == 3
    for payload in seen_payloads:
        assert payload["max_completion_tokens"] == 512
        assert "max_tokens" not in payload
        assert "temperature" not in payload
        assert "top_p" not in payload
        assert "response_format" not in payload

    standard = create_llm_client(
        "openai",
        api_key="sk-proj-test-openai-123456",
        model="gpt-4o-mini",
        transport=httpx.MockTransport(handler),
        retry_wait_initial=0.0,
    )
    await standard.chat(
        [LLMMessage(role="user", content="Hi")],
        max_tokens=128,
        temperature=0.0,
    )
    assert seen_payloads[-1]["max_completion_tokens"] == 128
    assert seen_payloads[-1]["temperature"] == 0.0
    assert "max_tokens" not in seen_payloads[-1]


async def test_anthropic_system_alternation_parallel_tool_results_and_thinking_signature() -> None:
    """Verify Anthropic extracts top-level `system`, alternates roles, and preserves `signature`."""
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        if len(captured) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "msg_step1",
                    "model": "claude-haiku-5-5",
                    "stop_reason": "tool_use",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "Plan tool invocations cleanly.",
                            "signature": "sig_claude_opaque_xyz",
                        },
                        {"type": "redacted_thinking", "data": "opaque_redacted_bytes"},
                        {
                            "type": "tool_use",
                            "id": "toolu_a",
                            "name": "search_jobs",
                            "input": {"query": "backend"},
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_b",
                            "name": "get_job_details",
                            "input": {"job_id": "22222222-2222-2222-2222-222222222222"},
                        },
                    ],
                    "usage": {"input_tokens": 25, "output_tokens": 19},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_step2",
                "model": "claude-haiku-5-5",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": '{"message": "Final", "jobs": []}'}],
                "usage": {"input_tokens": 40, "output_tokens": 12},
            },
        )

    client = create_llm_client(
        "anthropic",
        api_key="sk-ant-contract-123456",
        transport=httpx.MockTransport(handler),
        retry_wait_initial=0.0,
    )
    tools = [
        LLMToolSpec(
            name="search_jobs",
            description="Search jobs",
            parameters=SearchJobsArgs.model_json_schema(),
        )
    ]

    step1 = await client.chat(
        [
            LLMMessage(role="system", content="Ground strictly."),
            LLMMessage(role="user", content="Find backend roles"),
        ],
        tools=tools,
        response_schema=_StrictDummyResponse,
    )
    assert step1.content is None  # Thinking block text does not leak into assistant content.
    assert step1.provider_parts is not None and len(step1.provider_parts) == 4
    assert captured[0]["system"] == "Ground strictly."
    assert all(m["role"] != "system" for m in captured[0]["messages"])
    # Never inject JSON-only instruction into system prompt while tools are active.
    assert "Respond strictly with valid JSON" not in captured[0]["system"]
    assert not _schema_contains_key(captured[0]["tools"][0]["input_schema"], "anyOf")

    # Replay step 1 assistant turn + parallel tool outputs + trailing user prompt.
    step2 = await client.chat(
        [
            LLMMessage(role="system", content="Ground strictly."),
            LLMMessage(role="user", content="Find backend roles"),
            LLMMessage(
                role="assistant",
                content=step1.content,
                tool_calls=step1.tool_calls,
                provider_parts=step1.provider_parts,
            ),
            LLMMessage(role="tool", tool_call_id="toolu_b", content='{"title": "B"}'),
            LLMMessage(role="tool", tool_call_id="toolu_a", content='{"jobs": []}'),
            LLMMessage(role="user", content="Provide FinalAnswer JSON."),
        ],
        tools=None,
    )
    assert step2.content == '{"message": "Final", "jobs": []}'

    msgs_step2 = captured[1]["messages"]
    assert [m["role"] for m in msgs_step2] == ["user", "assistant", "user"]
    assert msgs_step2[1]["content"] == step1.provider_parts
    user_blocks = msgs_step2[2]["content"]
    assert [b["type"] for b in user_blocks] == ["tool_result", "tool_result", "text"]
    assert [b["tool_use_id"] for b in user_blocks[:2]] == ["toolu_a", "toolu_b"]


async def test_openrouter_reasoning_details_roundtrip_and_no_response_format() -> None:
    """Verify OpenRouter echoes `reasoning_details` verbatim across tool turns."""
    captured: list[dict[str, Any]] = []
    opaque_reasoning = [
        {"type": "reasoning.encrypted", "data": "enc_gemini_or_claude_state_123"}
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        assert request.url == httpx.URL("https://openrouter.ai/api/v1/chat/completions")
        if len(captured) == 1:
            return httpx.Response(
                200,
                json={
                    "model": "google/gemini-2.5-flash",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "reasoning_details": opaque_reasoning,
                                "tool_calls": [
                                    {
                                        "id": "or_tc_1",
                                        "type": "function",
                                        "function": {
                                            "name": "search_jobs",
                                            "arguments": '{"query": "react"}',
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "google/gemini-2.5-flash",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"message": "ok", "jobs": []}',
                        },
                    }
                ],
            },
        )

    client = create_llm_client(
        "openrouter",
        api_key="sk-or-v1-contract-123456",
        model="google/gemini-2.5-flash",
        transport=httpx.MockTransport(handler),
        retry_wait_initial=0.0,
    )
    step1 = await client.chat(
        [LLMMessage(role="user", content="Find React roles")],
        tools=[
            LLMToolSpec(
                name="search_jobs",
                description="Search jobs",
                parameters=SearchJobsArgs.model_json_schema(),
            )
        ],
        response_schema=_StrictDummyResponse,
        max_tokens=500,
    )
    assert step1.reasoning_details == opaque_reasoning
    assert "response_format" not in captured[0]
    assert captured[0]["max_tokens"] == 500

    await client.chat(
        [
            LLMMessage(role="user", content="Find React roles"),
            LLMMessage(
                role="assistant",
                content=step1.content,
                tool_calls=step1.tool_calls,
                reasoning_details=step1.reasoning_details,
            ),
            LLMMessage(
                role="tool",
                tool_call_id="or_tc_1",
                name="search_jobs",
                content='{"jobs": []}',
            ),
        ]
    )
    replayed_assistant = captured[1]["messages"][1]
    assert replayed_assistant["reasoning_details"] == opaque_reasoning
    assert isinstance(replayed_assistant["tool_calls"][0]["function"]["arguments"], str)


def test_ollama_and_byok_routing_never_leak_stale_base_url() -> None:
    """Verify Ollama keyless local routing and zero stale `base_url` leakage across providers."""
    seen_urls: list[tuple[str, str]] = []

    def routing_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append((str(request.url), request.headers.get("Authorization", "")))
        url_str = str(request.url)
        if "generativelanguage.googleapis.com" in url_str:
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]},
            )
        if "api.anthropic.com" in url_str:
            return httpx.Response(
                200,
                json={"model": "claude-haiku-5-5", "content": [{"type": "text", "text": "ok"}]},
            )
        return httpx.Response(
            200,
            json={
                "model": "ok",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
            },
        )

    transport = httpx.MockTransport(routing_handler)
    # Passing a stale Ollama URL to cloud providers must still isolate each canonical endpoint.
    stale_ollama = "http://localhost:11434/v1"
    for prov, key in (
        ("ollama", None),
        ("groq", "gsk_route_12345"),
        ("openai", "sk-route-123456"),
        ("openrouter", "sk-or-v1-route-12345"),
        ("gemini", "AIzaRouteTest1234567890"),
        ("anthropic", "sk-ant-route-123456"),
    ):
        client = create_llm_client(
            prov,
            api_key=key,
            base_url=stale_ollama,
            transport=transport,
            retry_wait_initial=0.0,
        )
        asyncio.run(client.chat([LLMMessage(role="user", content="Reply ok")], max_tokens=64))

    assert seen_urls[0][0] == "http://localhost:11434/v1/chat/completions"
    assert seen_urls[1][0] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen_urls[2][0] == "https://api.openai.com/v1/chat/completions"
    assert seen_urls[3][0] == "https://openrouter.ai/api/v1/chat/completions"
    assert seen_urls[4][0].startswith("https://generativelanguage.googleapis.com/v1beta/models/")
    assert seen_urls[5][0] == "https://api.anthropic.com/v1/messages"

    # Also test FastAPI `/llm/validate-key` ignores X-LLM-Base-Url for non-ollama providers.
    seen_urls.clear()
    app = create_app()
    app.dependency_overrides[get_llm_transport] = lambda: transport
    test_client = TestClient(app)

    res = test_client.post(
        "/llm/validate-key",
        headers={
            "X-LLM-Provider": "groq",
            "X-LLM-Model": "openai/gpt-oss-120b",
            "X-LLM-API-Key": "gsk_route_header_98765",
            "X-LLM-Base-Url": "http://localhost:11434/v1",
        },
    )
    assert res.status_code == 200
    assert seen_urls[-1][0] == "https://api.groq.com/openai/v1/chat/completions"


async def test_orchestrator_preserves_provider_parts_and_reasoning_details() -> None:
    """Verify AgentOrchestrator preserves opaque step metadata across the in-memory loop."""
    opaque_parts: list[dict[str, Any]] = [
        {"thought": True, "text": "Reasoning..."},
        {
            "functionCall": {"name": "search_jobs", "args": {"query": "python"}},
            "thoughtSignature": "SIG_1",
        },
    ]
    opaque_reasoning: list[dict[str, Any]] = [{"type": "reasoning.encrypted", "data": "ENC_OR_1"}]
    job_id = uuid4()

    class _CapturingClient:
        provider = "gemini"
        model = "gemini-4-hydrogen"

        def __init__(self) -> None:
            self.recorded_messages: list[list[LLMMessage]] = []

        async def chat(
            self,
            messages: list[LLMMessage],
            tools: list[LLMToolSpec] | None = None,
            response_schema: type[BaseModel] | None = None,
            **opts: Any,
        ) -> LLMResponse:
            del tools, response_schema, opts
            self.recorded_messages.append(list(messages))
            if len(self.recorded_messages) == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        LLMToolCall(
                            id="gc_0",
                            name="search_jobs",
                            arguments={"query": "python"},
                            thought_signature="SIG_1",
                        )
                    ],
                    model="gemini-4-hydrogen",
                    provider_parts=opaque_parts,
                    reasoning_details=opaque_reasoning,
                )
            return LLMResponse(
                content=json.dumps(
                    {
                        "message": "Found one role.",
                        "jobs": [
                            {
                                "job_id": str(job_id),
                                "why_match": "Python backend match",
                                "match_score": 91,
                            }
                        ],
                    }
                ),
                model="gemini-4-hydrogen",
            )

    llm = _CapturingClient()
    orch = _TestOrchestrator(
        llm_client=llm,
        tool_registry=_FixedSearchRegistry(job_id),
        conn=None,  # type: ignore[arg-type]
        user_id=uuid4(),
        conversation_id=uuid4(),
        embedder=_UnusedEmbedder(),
    )
    events = [ev async for ev in orch.run_turn("Find Python backend roles")]
    assert events[-1].event == "final"
    assert len(llm.recorded_messages) == 2

    step2_assistant = llm.recorded_messages[1][2]
    assert step2_assistant.role == "assistant"
    assert step2_assistant.provider_parts == opaque_parts
    assert step2_assistant.reasoning_details == opaque_reasoning
    assert step2_assistant.tool_calls[0].thought_signature == "SIG_1"
