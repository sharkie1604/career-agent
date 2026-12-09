"""Unit tests for Phase 9.3 orchestrator parsing, grounding guards, and bounded loop."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel

from app.agent.orchestrator import (
    AgentOrchestrator,
    SSEEvent,
    _compact_history_summary,
    load_system_prompt,
    parse_final_answer,
    validate_and_ground_final_answer,
)
from app.agent.tools import ToolExecutionContext, ToolExecutionOutcome, ToolRegistry
from app.llm.base import LLMMessage, LLMResponse, LLMToolCall, LLMToolSpec, LLMUsage


class _DummyEmbedder:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 768 for _ in texts]


class _ScriptedLLMClient:
    """In-memory `LLMClient` playing back scripted responses and recording calls."""

    provider = "openai"
    model = "gpt-4o-mini"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[list[LLMMessage], list[LLMToolSpec] | None]] = []

    async def chat(
        self,
        messages: list[LLMMessage],
        tools: list[LLMToolSpec] | None = None,
        response_schema: type[BaseModel] | None = None,
        **opts: Any,
    ) -> LLMResponse:
        del response_schema, opts
        self.calls.append((list(messages), tools))
        assert self._responses, "Scripted LLM ran out of responses"
        return self._responses.pop(0)


class _FakeToolRegistry(ToolRegistry):
    """Stub tool registry surfacing deterministic job IDs without DB access."""

    def __init__(self, surfaced_job_id: UUID) -> None:
        super().__init__()
        self._surfaced_job_id = surfaced_job_id

    async def execute(
        self,
        tool_name: str,
        raw_arguments: dict[str, Any] | str,
        ctx: ToolExecutionContext,
    ) -> ToolExecutionOutcome:
        del raw_arguments, ctx
        return ToolExecutionOutcome(
            tool_name=tool_name,
            payload={"jobs": [{"job_id": str(self._surfaced_job_id), "title": "Python Dev"}]},
            latency_ms=4,
            error=None,
            referenced_job_ids={self._surfaced_job_id},
        )


class _InMemoryOrchestrator(AgentOrchestrator):
    """Unit-test orchestrator subclass replacing SQLite/Postgres persistence calls."""

    def __init__(self, *, saved_ids: set[UUID] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._saved_ids = saved_ids or set()
        self.persisted_payload: dict[str, Any] | None = None

    def _assemble_context(self, user_message: str) -> tuple[list[LLMMessage], str | None]:
        return [
            LLMMessage(role="system", content=self._system_prompt),
            LLMMessage(role="user", content=user_message),
        ], None

    def _fetch_saved_job_ids(self) -> set[UUID]:
        return set(self._saved_ids)

    def _persist_turn(self, **kwargs: Any) -> UUID:
        self.persisted_payload = kwargs
        return uuid4()


def _collect(orch: AgentOrchestrator, prompt: str) -> list[SSEEvent]:
    async def _run() -> list[SSEEvent]:
        return [ev async for ev in orch.run_turn(prompt)]

    return asyncio.run(_run())


def test_load_prompt_and_parse_final_answer() -> None:
    """Verify v1 prompt loads and FinalAnswer parser supports raw and fenced JSON."""
    prompt_text = load_system_prompt("v1")
    assert "CareerAgent" in prompt_text
    assert "<UNTRUSTED_JOB_POSTING>" in prompt_text

    jid = uuid4()
    raw = json.dumps(
        {
            "message": "Found one strong match.",
            "jobs": [{"job_id": str(jid), "why_match": "Python + SQL", "match_score": 91}],
            "follow_up_question": None,
            "memory_updates": [],
        }
    )
    fenced = f"```json\n{raw}\n```"
    assert parse_final_answer(raw).jobs[0].job_id == jid
    assert parse_final_answer(fenced).jobs[0].match_score == 91

    ok, partial, err = validate_and_ground_final_answer(fenced, {jid})
    assert ok is not None and err is None and partial is not None

    bad, partial_bad, err_bad = validate_and_ground_final_answer(fenced, set())
    assert bad is None
    assert partial_bad is not None
    assert err_bad is not None and str(jid) in err_bad


def test_grounding_retry_and_fallback_behavior() -> None:
    """Verify retries on malformed/hallucinated outputs and safe stripping after max retries."""
    real_id = uuid4()
    fake_id = uuid4()
    saved_id = uuid4()

    # Case 1: invalid JSON -> hallucinated ID -> valid grounded JSON mentioning saved_id
    llm_recover = _ScriptedLLMClient(
        [
            LLMResponse(content="not valid json at all", model="gpt-4o-mini"),
            LLMResponse(
                content=json.dumps(
                    {
                        "message": "Try this role.",
                        "jobs": [
                            {"job_id": str(fake_id), "why_match": "Fake", "match_score": 80},
                        ],
                    }
                ),
                model="gpt-4o-mini",
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "message": "Here is your saved match.",
                        "jobs": [
                            {"job_id": str(saved_id), "why_match": "Saved role", "match_score": 85},
                        ],
                    }
                ),
                model="gpt-4o-mini",
            ),
        ]
    )
    orch1 = _InMemoryOrchestrator(
        saved_ids={saved_id},
        llm_client=llm_recover,
        tool_registry=_FakeToolRegistry(real_id),
        conn=None,  # type: ignore[arg-type]
        user_id=uuid4(),
        conversation_id=uuid4(),
        embedder=_DummyEmbedder(),
    )
    events1 = _collect(orch1, "Show my saved match")
    assert [e.event for e in events1] == ["status", "status", "status", "final"]
    assert len(llm_recover.calls) == 3
    assert events1[-1].data["jobs"][0]["job_id"] == str(saved_id)

    # Case 2: persistently hallucinated job_id across initial + 2 retries gets stripped safely
    hallucinated_payload = json.dumps(
        {
            "message": "Attempted answer.",
            "jobs": [
                {"job_id": str(fake_id), "why_match": "Hallucinated", "match_score": 90},
            ],
        }
    )
    llm_stubborn = _ScriptedLLMClient(
        [LLMResponse(content=hallucinated_payload, model="gpt-4o-mini") for _ in range(3)]
    )
    orch2 = _InMemoryOrchestrator(
        llm_client=llm_stubborn,
        tool_registry=_FakeToolRegistry(real_id),
        conn=None,  # type: ignore[arg-type]
        user_id=uuid4(),
        conversation_id=uuid4(),
        embedder=_DummyEmbedder(),
    )
    events2 = _collect(orch2, "Find jobs")
    assert events2[-1].event == "final"
    assert events2[-1].data["jobs"] == []
    assert events2[-1].data["message"] == "Attempted answer."


def test_bounded_tool_loop_caps_at_six_iterations_and_compacts_history() -> None:
    """Verify tool loop stops at max_iterations=6 and triggers final tools=None synthesis."""
    surfaced = uuid4()
    tool_resp = LLMResponse(
        content=None,
        tool_calls=[LLMToolCall(id="tc_1", name="search_jobs", arguments={"query": "python"})],
        model="gpt-4o-mini",
        usage=LLMUsage(input_tokens=10, output_tokens=5, total_tokens=15),
    )
    final_resp = LLMResponse(
        content=json.dumps(
            {
                "message": "Synthesized after cap.",
                "jobs": [{"job_id": str(surfaced), "why_match": "Match", "match_score": 82}],
            }
        ),
        model="gpt-4o-mini",
        usage=LLMUsage(input_tokens=12, output_tokens=8, total_tokens=20),
    )
    llm = _ScriptedLLMClient([tool_resp] * 6 + [final_resp])
    orch = _InMemoryOrchestrator(
        llm_client=llm,
        tool_registry=_FakeToolRegistry(surfaced),
        conn=None,  # type: ignore[arg-type]
        user_id=uuid4(),
        conversation_id=uuid4(),
        embedder=_DummyEmbedder(),
    )
    events = _collect(orch, "Search python")
    assert len(llm.calls) == 7
    assert llm.calls[5][1] is not None
    assert llm.calls[6][1] is None  # final synthesis call has tools=None
    assert events[-1].event == "final"
    assert events[-1].data["jobs"][0]["job_id"] == str(surfaced)

    summary = _compact_history_summary(
        "Earlier preference: India",
        [("user", "Remote only"), ("assistant", "Noted, searching remote Python jobs.")],
    )
    assert "Earlier preference: India" in summary
    assert "Remote only" in summary
