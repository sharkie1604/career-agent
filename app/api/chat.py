"""Conversational agent endpoints (`/conversations`, SSE turns, `/messages/{id}/feedback`)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Body, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import Connection, text
from sqlalchemy.orm import Session

from app.agent.orchestrator import AgentOrchestrator, SSEEvent
from app.agent.tools import ToolRegistry
from app.api.deps import get_current_user, get_embedder
from app.api.llm import get_byok_llm_client
from app.db.session import get_db
from app.ingestion.embed import Embedder
from app.llm.base import LLMCircuitOpenError, LLMClient, LLMError
from app.models.user import MessageFeedbackRecord, MessageRole, UserRecord
from app.observability.scrub import scrub_secrets

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

_shared_tool_registry = ToolRegistry()


class ConversationCreateRequest(BaseModel):
    """Optional request body for `POST /conversations`."""

    title: str | None = Field(default=None, max_length=160)


class ConversationSummary(BaseModel):
    """Conversation metadata returned by conversation create/list endpoints."""

    id: UUID
    title: str | None = None
    summary: str | None = None
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    """Response payload for `GET /conversations`."""

    conversations: list[ConversationSummary]


class MessageItem(BaseModel):
    """Single message returned by `GET /conversations/{conversation_id}/messages`."""

    id: UUID
    conversation_id: UUID
    role: MessageRole
    content: str | None = None
    structured: dict[str, Any] | None = None
    model: str | None = None
    prompt_version: str | None = None
    created_at: datetime


class MessageListResponse(BaseModel):
    """Response payload for `GET /conversations/{conversation_id}/messages`."""

    conversation_id: UUID
    messages: list[MessageItem]


class ChatTurnRequest(BaseModel):
    """User prompt submitted to `POST /conversations/{conversation_id}/messages`."""

    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class MessageFeedbackRequest(BaseModel):
    """Thumbs up/down feedback payload for `POST /messages/{message_id}/feedback`."""

    rating: Literal[-1, 1]
    comment: str | None = Field(default=None, max_length=2000)


def _assert_conversation_owned(
    conn: Connection,
    *,
    conversation_id: UUID,
    user_id: UUID,
) -> None:
    row = conn.execute(
        text(
            """
            SELECT 1
            FROM conversations
            WHERE id = CAST(:conv_id AS uuid)
              AND user_id = CAST(:user_id AS uuid)
            """
        ),
        {"conv_id": str(conversation_id), "user_id": str(user_id)},
    ).fetchone()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )


@router.post(
    "/conversations",
    response_model=ConversationSummary,
    status_code=status.HTTP_201_CREATED,
)
def create_conversation(
    payload: Annotated[
        ConversationCreateRequest | None,
        Body(),
    ] = None,
    current_user: UserRecord = Depends(get_current_user),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
) -> ConversationSummary:
    """Create a new conversation owned by the authenticated user."""
    title = payload.title.strip() if payload and payload.title else None
    conn = db.connection()
    row = conn.execute(
        text(
            """
            INSERT INTO conversations (user_id, title)
            VALUES (CAST(:user_id AS uuid), :title)
            RETURNING id, title, summary, created_at, updated_at
            """
        ),
        {"user_id": str(current_user.id), "title": title or None},
    ).fetchone()
    assert row is not None
    db.commit()
    return ConversationSummary(
        id=UUID(str(row.id)),
        title=row.title,
        summary=row.summary,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


@router.get("/conversations", response_model=ConversationListResponse)
def list_conversations(
    current_user: UserRecord = Depends(get_current_user),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
) -> ConversationListResponse:
    """List conversations belonging to the authenticated user ordered by `updated_at DESC`."""
    conn = db.connection()
    rows = conn.execute(
        text(
            """
            SELECT id, title, summary, created_at, updated_at
            FROM conversations
            WHERE user_id = CAST(:user_id AS uuid)
            ORDER BY updated_at DESC, created_at DESC
            """
        ),
        {"user_id": str(current_user.id)},
    ).fetchall()
    return ConversationListResponse(
        conversations=[
            ConversationSummary(
                id=UUID(str(r.id)),
                title=r.title,
                summary=r.summary,
                created_at=r.created_at,
                updated_at=r.updated_at,
            )
            for r in rows
        ]
    )


@router.get(
    "/conversations/{conversation_id}/messages",
    response_model=MessageListResponse,
)
def get_conversation_messages(
    conversation_id: UUID,
    current_user: UserRecord = Depends(get_current_user),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
) -> MessageListResponse:
    """Fetch chronological message history for an owned conversation."""
    conn = db.connection()
    _assert_conversation_owned(conn, conversation_id=conversation_id, user_id=current_user.id)

    rows = conn.execute(
        text(
            """
            SELECT id, conversation_id, role, content, structured,
                   model, prompt_version, created_at
            FROM messages
            WHERE conversation_id = CAST(:conv_id AS uuid)
            ORDER BY
                created_at ASC,
                CASE role WHEN 'system' THEN 0 WHEN 'user' THEN 1 WHEN 'tool' THEN 2 ELSE 3 END,
                id ASC
            """
        ),
        {"conv_id": str(conversation_id)},
    ).fetchall()

    return MessageListResponse(
        conversation_id=conversation_id,
        messages=[
            MessageItem(
                id=UUID(str(r.id)),
                conversation_id=UUID(str(r.conversation_id)),
                role=r.role,
                content=r.content,
                structured=r.structured,
                model=r.model,
                prompt_version=r.prompt_version,
                created_at=r.created_at,
            )
            for r in rows
        ],
    )


@router.post("/conversations/{conversation_id}/messages")
async def send_conversation_message(
    conversation_id: UUID,
    payload: ChatTurnRequest,
    current_user: UserRecord = Depends(get_current_user),  # noqa: B008
    llm_client: LLMClient = Depends(get_byok_llm_client),  # noqa: B008
    embedder: Embedder = Depends(get_embedder),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
) -> StreamingResponse:
    """Run one grounded agent turn and stream structured SSE events (`status`, `final`)."""
    conn = db.connection()
    _assert_conversation_owned(conn, conversation_id=conversation_id, user_id=current_user.id)

    orchestrator = AgentOrchestrator(
        llm_client=llm_client,
        tool_registry=_shared_tool_registry,
        conn=conn,
        user_id=current_user.id,
        conversation_id=conversation_id,
        embedder=embedder,
        prompt_version="v1",
    )

    async def _event_stream() -> AsyncIterator[str]:
        try:
            async for event in orchestrator.run_turn(payload.message):
                yield event.to_sse_frame()
            db.commit()
        except LLMCircuitOpenError as exc:
            db.rollback()
            err_event = SSEEvent(
                event="error",
                data={
                    "error_code": exc.error_code,
                    "provider": exc.provider,
                    "retry_after": exc.retry_after_seconds,
                    "detail": scrub_secrets(str(exc)),
                },
            )
            yield err_event.to_sse_frame()
        except LLMError as exc:
            db.rollback()
            err_event = SSEEvent(
                event="error",
                data={
                    "error_code": exc.error_code,
                    "provider": exc.provider,
                    "detail": scrub_secrets(str(exc)),
                },
            )
            yield err_event.to_sse_frame()
        except Exception:
            db.rollback()
            logger.exception("Unhandled error during conversation SSE turn")
            err_event = SSEEvent(
                event="error",
                data={
                    "error_code": "internal_error",
                    "detail": "An unexpected error occurred while generating a response.",
                },
            )
            yield err_event.to_sse_frame()

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/messages/{message_id}/feedback", response_model=MessageFeedbackRecord)
def submit_message_feedback(
    message_id: UUID,
    payload: MessageFeedbackRequest,
    current_user: UserRecord = Depends(get_current_user),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
) -> MessageFeedbackRecord:
    """Upsert thumbs-up/down feedback for an assistant message owned by `current_user`."""
    conn = db.connection()
    owned = conn.execute(
        text(
            """
            SELECT 1
            FROM messages m
            JOIN conversations c ON c.id = m.conversation_id
            WHERE m.id = CAST(:message_id AS uuid)
              AND c.user_id = CAST(:user_id AS uuid)
            """
        ),
        {"message_id": str(message_id), "user_id": str(current_user.id)},
    ).fetchone()
    if owned is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found",
        )

    row = conn.execute(
        text(
            """
            INSERT INTO message_feedback (message_id, rating, comment)
            VALUES (CAST(:message_id AS uuid), :rating, :comment)
            ON CONFLICT (message_id) DO UPDATE SET
                rating = EXCLUDED.rating,
                comment = EXCLUDED.comment,
                created_at = now()
            RETURNING message_id, rating, comment, created_at
            """
        ),
        {
            "message_id": str(message_id),
            "rating": payload.rating,
            "comment": payload.comment,
        },
    ).fetchone()
    assert row is not None
    db.commit()
    return MessageFeedbackRecord(
        message_id=UUID(str(row.message_id)),
        rating=row.rating,
        comment=row.comment,
        created_at=row.created_at,
    )
