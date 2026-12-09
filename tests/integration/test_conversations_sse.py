"""Integration tests for Phase 9.3 conversation SSE streaming, grounding, and feedback."""

from __future__ import annotations

import json
import math
from collections.abc import Generator
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Connection, text
from sqlalchemy.orm import Session

from app.api.deps import get_embedder
from app.api.llm import get_llm_transport
from app.config import get_settings
from app.db.session import get_db, get_engine
from app.main import create_app


class _MockChatEmbedder:
    """Deterministic 768-dim embedder for conversational search integration tests."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for item in texts:
            lower = item.lower()
            vec = [0.0] * 768
            if "python" in lower or "fastapi" in lower or "backend" in lower:
                vec[0] = 0.92
                vec[1] = 0.38
            else:
                vec[0] = 0.4
                vec[2] = 0.91
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


@pytest.fixture
def db_conn() -> Generator[Connection, None, None]:
    """Provide a transactional connection rolled back after each test."""
    engine = get_engine()
    with engine.connect() as conn:
        trans = conn.begin()
        try:
            yield conn
        finally:
            trans.rollback()


def _insert_embedded_job(conn: Connection, embedder: _MockChatEmbedder) -> UUID:
    ext_id = f"chat-sse-{uuid4()}"
    row = conn.execute(
        text(
            """
            INSERT INTO jobs (
                source, external_id, company_name, title, description_text,
                location_raw, city, country, remote_type, employment_type,
                seniority, skills, apply_url, status, content_hash
            )
            VALUES (
                'test_chat_sse', :external_id, 'StreamScale', 'Backend Python Engineer',
                'Build FastAPI and PostgreSQL microservices.',
                'Bengaluru, India', 'Bengaluru', 'India', 'remote', 'full_time',
                'mid', ARRAY['Python', 'FastAPI', 'PostgreSQL'],
                'https://example.com/apply', 'active', :content_hash
            )
            RETURNING id
            """
        ),
        {"external_id": ext_id, "content_hash": f"hash-{ext_id}"},
    ).fetchone()
    assert row is not None
    job_id = UUID(str(row[0]))

    vec = embedder.embed_texts(["python fastapi backend"])[0]
    vec_literal = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
    conn.execute(
        text(
            """
            INSERT INTO job_embeddings (job_id, model, embedded_hash, embedding)
            VALUES (
                CAST(:job_id AS uuid),
                :model,
                :embedded_hash,
                CAST(:embedding AS vector)
            )
            """
        ),
        {
            "job_id": str(job_id),
            "model": get_settings().embedding_model,
            "embedded_hash": f"hash-{ext_id}",
            "embedding": vec_literal,
        },
    )
    return job_id


def _parse_sse_frames(body: str) -> list[tuple[str, dict[str, Any]]]:
    frames: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_line = line.split(":", 1)[1].strip()
        if event_name and data_line:
            frames.append((event_name, json.loads(data_line)))
    return frames


@pytest.mark.integration
def test_conversations_sse_tool_loop_grounding_and_ownership(db_conn: Connection) -> None:
    """Verify SSE streaming, tool grounding, BYOK non-persistence, ownership, and feedback."""
    embedder = _MockChatEmbedder()
    real_job_id = _insert_embedded_job(db_conn, embedder)
    hallucinated_id = uuid4()
    byok_secret = "sk-secret-byok-integration-987654"

    call_count = 0

    def _openai_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        assert request.headers["Authorization"] == f"Bearer {byok_secret}"
        body = json.loads(request.content.decode("utf-8"))

        # Turn 1: issue search_jobs tool call
        if call_count == 1:
            return httpx.Response(
                200,
                json={
                    "model": "gpt-4o-mini",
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
                                            "arguments": json.dumps(
                                                {"query": "python backend fastapi", "limit": 5}
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
                },
            )

        # Verify tool output was fed back on call 2, then return a hallucinated job_id once!
        if call_count == 2:
            assert any(m["role"] == "tool" for m in body["messages"])
            return httpx.Response(
                200,
                json={
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "message": "Found a role.",
                                        "jobs": [
                                            {
                                                "job_id": str(hallucinated_id),
                                                "why_match": "Fake",
                                                "match_score": 80,
                                            }
                                        ],
                                    }
                                ),
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 60, "completion_tokens": 25, "total_tokens": 85},
                },
            )

        # Call 3 (grounding retry): self-correct to real tool-returned job_id
        assert any(
            str(hallucinated_id) in (m.get("content") or "")
            for m in body["messages"]
            if m["role"] == "user"
        )
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "message": "Here is a Python Backend match at StreamScale.",
                                    "jobs": [
                                        {
                                            "job_id": str(real_job_id),
                                            "why_match": "Matches Python, FastAPI, PostgreSQL.",
                                            "gaps": None,
                                            "match_score": 92,
                                        }
                                    ],
                                    "follow_up_question": "Would you like full details?",
                                    "memory_updates": [],
                                }
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 80, "completion_tokens": 40, "total_tokens": 120},
            },
        )

    app = create_app()

    def _override_db() -> Generator[Session, None, None]:
        session = Session(bind=db_conn)
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_llm_transport] = lambda: httpx.MockTransport(_openai_handler)
    client = TestClient(app)

    u1_tok = client.post("/auth/anonymous").json()["access_token"]
    u2_tok = client.post("/auth/anonymous").json()["access_token"]
    user1_headers = {"Authorization": f"Bearer {u1_tok}"}
    user2_headers = {"Authorization": f"Bearer {u2_tok}"}

    conv_resp = client.post("/conversations", headers=user1_headers)
    assert conv_resp.status_code == 201
    conv_id = conv_resp.json()["id"]

    # Send conversational turn via SSE
    turn_resp = client.post(
        f"/conversations/{conv_id}/messages",
        headers={
            **user1_headers,
            "X-LLM-Provider": "openai",
            "X-LLM-API-Key": byok_secret,
        },
        json={"message": "Find remote python backend jobs"},
    )
    assert turn_resp.status_code == 200
    assert turn_resp.headers["content-type"].startswith("text/event-stream")

    frames = _parse_sse_frames(turn_resp.text)
    event_names = [name for name, _ in frames]
    assert event_names == ["status", "status", "status", "final"]
    assert frames[0][1]["stage"] == "thinking"
    assert frames[1][1]["stage"] == "searching"
    assert frames[2][1]["stage"] == "verifying"

    final_data = frames[-1][1]
    assert final_data["conversation_id"] == conv_id
    assert len(final_data["jobs"]) == 1
    assert final_data["jobs"][0]["job_id"] == str(real_job_id)
    assistant_msg_id = final_data["message_id"]

    # Verify DB persistence & zero BYOK leakage
    list_convs = client.get("/conversations", headers=user1_headers)
    assert list_convs.status_code == 200
    assert list_convs.json()["conversations"][0]["title"] == "Find remote python backend jobs"

    history_resp = client.get(f"/conversations/{conv_id}/messages", headers=user1_headers)
    assert history_resp.status_code == 200
    msgs = history_resp.json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["prompt_version"] == "v1"
    assert msgs[1]["model"] == "gpt-4o-mini"

    tc_rows = db_conn.execute(
        text(
            "SELECT tool_name, arguments::text, result::text FROM tool_calls "
            "WHERE message_id = CAST(:mid AS uuid)"
        ),
        {"mid": assistant_msg_id},
    ).fetchall()
    assert len(tc_rows) == 1
    assert tc_rows[0][0] == "search_jobs"

    for row_text in (msgs[0]["content"], msgs[1]["content"], tc_rows[0][1], tc_rows[0][2]):
        assert byok_secret not in (row_text or "")

    sq_count = db_conn.execute(
        text(
            "SELECT COUNT(*) FROM search_queries WHERE conversation_id = CAST(:cid AS uuid)"
        ),
        {"cid": conv_id},
    ).scalar_one()
    assert int(sq_count) == 1

    # Feedback upsert & cross-user ownership checks (404 for user2)
    fb_resp = client.post(
        f"/messages/{assistant_msg_id}/feedback",
        headers=user1_headers,
        json={"rating": 1, "comment": "Great match"},
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json()["rating"] == 1

    assert (
        client.get(f"/conversations/{conv_id}/messages", headers=user2_headers).status_code == 404
    )
    assert (
        client.post(
            f"/conversations/{conv_id}/messages",
            headers={**user2_headers, "X-LLM-Provider": "openai", "X-LLM-API-Key": byok_secret},
            json={"message": "Sneaky turn"},
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/messages/{assistant_msg_id}/feedback",
            headers=user2_headers,
            json={"rating": -1},
        ).status_code
        == 404
    )
