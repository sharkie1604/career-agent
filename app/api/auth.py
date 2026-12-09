"""Authentication and account lifecycle endpoints (`/auth/anonymous`, `/me`)."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api.deps import create_access_token, get_current_user
from app.db.session import get_db
from app.models.user import UserRecord

router = APIRouter(tags=["auth"])


class AnonymousAuthResponse(BaseModel):
    """Token payload returned upon creating an anonymous session user."""

    user_id: UUID
    access_token: str
    token_type: str = "bearer"
    is_anonymous: bool = True


@router.post(
    "/auth/anonymous",
    response_model=AnonymousAuthResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_anonymous_user(
    db: Session = Depends(get_db),  # noqa: B008
) -> AnonymousAuthResponse:
    """Create a new anonymous user + default empty profile and issue a bearer JWT."""
    conn = db.connection()
    user_row = conn.execute(
        text(
            """
            INSERT INTO users (is_anonymous)
            VALUES (TRUE)
            RETURNING id, is_anonymous
            """
        )
    ).fetchone()
    assert user_row is not None
    user_id = UUID(str(user_row.id))

    conn.execute(
        text(
            """
            INSERT INTO profiles (user_id)
            VALUES (CAST(:user_id AS uuid))
            """
        ),
        {"user_id": str(user_id)},
    )
    db.commit()

    token = create_access_token(user_id)
    return AnonymousAuthResponse(
        user_id=user_id,
        access_token=token,
        token_type="bearer",
        is_anonymous=bool(user_row.is_anonymous),
    )


@router.get("/me", response_model=UserRecord)
def get_me(
    current_user: UserRecord = Depends(get_current_user),  # noqa: B008
) -> UserRecord:
    """Return metadata for the currently authenticated user."""
    return current_user


@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
def delete_me(
    current_user: UserRecord = Depends(get_current_user),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
) -> Response:
    """Erase the authenticated user and cascade-delete all private data."""
    conn = db.connection()
    conn.execute(
        text("DELETE FROM users WHERE id = CAST(:user_id AS uuid)"),
        {"user_id": str(current_user.id)},
    )
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
