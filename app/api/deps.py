"""JWT authentication, FastAPI dependencies, and shared app-state helpers."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
from datetime import UTC, datetime
from uuid import UUID

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.session import get_db
from app.ingestion.embed import Embedder, FastEmbedder
from app.models.user import UserRecord
from app.retrieval.scoring import get_user_ranking_context

__all__ = [
    "TokenError",
    "create_access_token",
    "decode_access_token",
    "get_current_user",
    "get_embedder",
    "get_user_ranking_context",
]

_bearer_scheme = HTTPBearer(auto_error=False)


class TokenError(ValueError):
    """Raised when a bearer JWT is malformed, tampered with, or expired."""


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    if not segment:
        raise TokenError("Empty JWT segment")
    padding = "=" * (-len(segment) % 4)
    try:
        return base64.urlsafe_b64decode((segment + padding).encode("ascii"))
    except (ValueError, binascii.Error) as exc:
        raise TokenError("Invalid base64url encoding in JWT") from exc


def create_access_token(
    user_id: UUID,
    *,
    secret: str | None = None,
    algorithm: str | None = None,
    expires_in_seconds: int | None = None,
    now: datetime | None = None,
) -> str:
    """Create an HS256-signed JWT encoding `sub` (`user_id`), `iat`, and `exp`."""
    settings = get_settings()
    signing_secret = secret if secret is not None else settings.jwt_secret
    signing_alg = algorithm if algorithm is not None else settings.jwt_algorithm
    ttl = expires_in_seconds if expires_in_seconds is not None else settings.jwt_expire_seconds

    if signing_alg != "HS256":
        raise ValueError(f"Unsupported JWT algorithm: {signing_alg}")
    if ttl <= 0:
        raise ValueError("Token expiration TTL must be positive")

    issued_at = now or datetime.now(UTC)
    iat_ts = int(issued_at.timestamp())
    payload = {
        "sub": str(user_id),
        "iat": iat_ts,
        "exp": iat_ts + ttl,
    }
    header = {"alg": "HS256", "typ": "JWT"}

    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    signature = hmac.new(signing_secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(signature)}"


def decode_access_token(
    token: str,
    *,
    secret: str | None = None,
    algorithm: str | None = None,
    now: datetime | None = None,
) -> UUID:
    """Verify an HS256 JWT signature and expiration, returning the `sub` UUID."""
    settings = get_settings()
    signing_secret = secret if secret is not None else settings.jwt_secret
    expected_alg = algorithm if algorithm is not None else settings.jwt_algorithm

    if expected_alg != "HS256":
        raise TokenError(f"Unsupported JWT algorithm: {expected_alg}")

    parts = token.split(".")
    if len(parts) != 3:
        raise TokenError("JWT must have exactly three dot-separated segments")

    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TokenError("Malformed JSON inside JWT") from exc

    if not isinstance(header, dict) or header.get("alg") != expected_alg:
        raise TokenError("JWT algorithm header mismatch")
    if not isinstance(payload, dict):
        raise TokenError("JWT payload must be a JSON object")

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(signing_secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    provided_sig = _b64url_decode(sig_b64)
    if not hmac.compare_digest(provided_sig, expected_sig):
        raise TokenError("Invalid JWT signature")

    exp = payload.get("exp")
    if not isinstance(exp, int | float):
        raise TokenError("Missing or invalid exp claim")
    now_ts = (now or datetime.now(UTC)).timestamp()
    if now_ts >= float(exp):
        raise TokenError("JWT has expired")

    sub = payload.get("sub")
    if not isinstance(sub, str):
        raise TokenError("Missing sub claim")
    try:
        return UUID(sub)
    except ValueError as exc:
        raise TokenError("Invalid UUID in sub claim") from exc


def get_embedder(request: Request) -> Embedder:
    """Return the app-cached `Embedder` instance, initializing it once on first use."""
    embedder: Embedder | None = getattr(request.app.state, "embedder", None)
    if embedder is None:
        embedder = FastEmbedder()
        request.app.state.embedder = embedder
    return embedder


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
) -> UserRecord:
    """Authenticate bearer JWT, touch `last_active_at`, and return the `UserRecord`."""
    auth_headers = {"WWW-Authenticate": "Bearer"}
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer authentication token",
            headers=auth_headers,
        )

    try:
        user_id = decode_access_token(credentials.credentials)
    except TokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers=auth_headers,
        ) from exc

    conn = db.connection()
    row = conn.execute(
        text(
            """
            UPDATE users
            SET last_active_at = now()
            WHERE id = CAST(:user_id AS uuid)
            RETURNING id, email, display_name, is_anonymous, created_at, last_active_at
            """
        ),
        {"user_id": str(user_id)},
    ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found",
            headers=auth_headers,
        )

    db.commit()
    return UserRecord.model_validate(row)
