"""Pydantic domain schemas mirroring user, profile, chat, tool call, and feedback tables."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

RemotePreference = Literal["remote_only", "hybrid_ok", "onsite_ok", "any"]
MessageRole = Literal["user", "assistant", "tool", "system"]
InteractionEvent = Literal[
    "shown",
    "clicked",
    "saved",
    "dismissed",
    "applied",
    "thumb_up",
    "thumb_down",
]
FeedbackRating = Literal[-1, 1]


class UserRecord(BaseModel):
    """Domain schema for a row in `users`."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: str | None = None
    display_name: str | None = None
    is_anonymous: bool = True
    created_at: datetime
    last_active_at: datetime


class ProfileRecord(BaseModel):
    """Domain schema for a row in `profiles` (1:1 with `users`)."""

    model_config = ConfigDict(from_attributes=True)

    user_id: UUID
    headline: str | None = None
    summary: str | None = None
    skills: list[str] = Field(default_factory=list)
    years_experience: float | None = None
    education: list[dict[str, Any]] = Field(default_factory=list)
    experience: list[dict[str, Any]] = Field(default_factory=list)
    target_roles: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)
    remote_preference: RemotePreference | None = None
    employment_types: list[str] = Field(default_factory=list)
    seniority: str | None = None
    resume_text: str | None = None
    profile_embedding: list[float] | None = None
    version: int = Field(default=1, ge=1)
    updated_at: datetime


class ConversationRecord(BaseModel):
    """Domain schema for a row in `conversations`."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID
    title: str | None = None
    summary: str | None = None
    created_at: datetime
    updated_at: datetime


class MessageRecord(BaseModel):
    """Domain schema for a row in `messages`."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    conversation_id: UUID
    role: MessageRole
    content: str | None = None
    structured: dict[str, Any] | None = None
    model: str | None = None
    prompt_version: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int | None = None
    created_at: datetime


class ToolCallRecord(BaseModel):
    """Domain schema for a row in `tool_calls`."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    message_id: UUID
    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any] | list[Any] | None = None
    error: str | None = None
    latency_ms: int | None = None
    created_at: datetime


class JobInteractionRecord(BaseModel):
    """Domain schema for a row in `job_interactions`."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: UUID
    job_id: UUID
    search_query_id: UUID | None = None
    event: InteractionEvent
    rank_position: int | None = None
    created_at: datetime


class MessageFeedbackRecord(BaseModel):
    """Domain schema for a row in `message_feedback`."""

    model_config = ConfigDict(from_attributes=True)

    message_id: UUID
    rating: FeedbackRating
    comment: str | None = None
    created_at: datetime
