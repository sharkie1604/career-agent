"""Typed Pydantic domain schemas for CareerAgent."""

from app.models.user import (
    ConversationRecord,
    FeedbackRating,
    InteractionEvent,
    JobInteractionRecord,
    MessageFeedbackRecord,
    MessageRecord,
    MessageRole,
    ProfileRecord,
    RemotePreference,
    ToolCallRecord,
    UserRecord,
)

__all__ = [
    "ConversationRecord",
    "FeedbackRating",
    "InteractionEvent",
    "JobInteractionRecord",
    "MessageFeedbackRecord",
    "MessageRecord",
    "MessageRole",
    "ProfileRecord",
    "RemotePreference",
    "ToolCallRecord",
    "UserRecord",
]
