"""Unit tests for stateless HS256 JWT creation, verification, tamper checks, and expiry."""

import base64
import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from app.api.deps import TokenError, create_access_token, decode_access_token


def test_create_and_decode_access_token_roundtrip() -> None:
    """Verify valid JWT encodes sub/iat/exp and decodes back to the exact UUID."""
    uid = uuid4()
    now = datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)
    token = create_access_token(uid, secret="unit-secret", expires_in_seconds=3600, now=now)

    decoded = decode_access_token(
        token,
        secret="unit-secret",
        now=now + timedelta(minutes=30),
    )
    assert decoded == uid


def test_decode_rejects_tampered_payload_signature_or_alg_none() -> None:
    """Verify tampered tokens, wrong secrets, and `alg=none` downgrades raise TokenError."""
    uid = uuid4()
    now = datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)
    token = create_access_token(uid, secret="unit-secret", expires_in_seconds=3600, now=now)
    header_b64, payload_b64, sig_b64 = token.split(".")

    # 1. Wrong secret
    with pytest.raises(TokenError, match="Invalid JWT signature"):
        decode_access_token(token, secret="wrong-secret", now=now)

    # 2. Tampered payload (swapped sub UUID)
    other_payload = base64.urlsafe_b64encode(
        json.dumps({"sub": str(uuid4()), "iat": 1, "exp": 9999999999}).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    with pytest.raises(TokenError, match="Invalid JWT signature"):
        decode_access_token(
            f"{header_b64}.{other_payload}.{sig_b64}",
            secret="unit-secret",
            now=now,
        )

    # 3. `alg=none` downgrade attempt
    none_header = (
        base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT"}').rstrip(b"=").decode("ascii")
    )
    with pytest.raises(TokenError, match="algorithm header mismatch"):
        decode_access_token(f"{none_header}.{payload_b64}.", secret="unit-secret", now=now)

    # 4. Malformed token
    with pytest.raises(TokenError, match="three"):
        decode_access_token("not.a.valid.jwt.token", secret="unit-secret", now=now)


def test_decode_rejects_expired_token() -> None:
    """Verify tokens at or past `exp` raise TokenError."""
    uid = uuid4()
    now = datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)
    token = create_access_token(uid, secret="unit-secret", expires_in_seconds=60, now=now)

    with pytest.raises(TokenError, match="expired"):
        decode_access_token(token, secret="unit-secret", now=now + timedelta(seconds=60))

    with pytest.raises(TokenError, match="expired"):
        decode_access_token(token, secret="unit-secret", now=now + timedelta(seconds=120))
