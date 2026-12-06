"""Unit tests for environment-driven application configuration."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings

_ENV_VARS = (
    "ENV",
    "LOG_LEVEL",
    "POSTGRES_DB",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_PORT",
    "DATABASE_URL",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIM",
    "JWT_SECRET",
    "LLM_API_KEY",
    "ADZUNA_APP_ID",
    "ADZUNA_APP_KEY",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate tests from local `.env` files and host environment variables."""
    monkeypatch.chdir(tmp_path)
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_settings_loads_defaults() -> None:
    """Verify Settings loads local defaults without requiring secrets."""
    settings = Settings()

    assert settings.env == "development"
    assert settings.log_level == "INFO"
    assert settings.postgres_db == "careeragent"
    assert settings.postgres_user == "careeragent"
    assert settings.postgres_port == 5432
    assert settings.embedding_model == "BAAI/bge-base-en-v1.5"
    assert settings.embedding_dim == 768
    assert settings.llm_api_key is None
    assert settings.adzuna_app_id is None
    assert settings.adzuna_app_key is None


def test_settings_overrides_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify environment variables cleanly override default settings."""
    monkeypatch.setenv("ENV", "production")
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    monkeypatch.setenv("POSTGRES_PORT", "5433")
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@db.internal:5433/prod")
    monkeypatch.setenv("EMBEDDING_DIM", "1024")
    monkeypatch.setenv("JWT_SECRET", "super-secret-value")
    monkeypatch.setenv("LLM_API_KEY", "sk-eval-only")

    settings = Settings()

    assert settings.env == "production"
    assert settings.log_level == "WARNING"
    assert settings.postgres_port == 5433
    assert settings.database_url == "postgresql+psycopg://u:p@db.internal:5433/prod"
    assert settings.embedding_dim == 1024
    assert settings.jwt_secret == "super-secret-value"
    assert settings.llm_api_key == "sk-eval-only"


def test_settings_repr_hides_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify sensitive fields are excluded from repr() to avoid log leakage."""
    monkeypatch.setenv("JWT_SECRET", "do-not-log-jwt")
    monkeypatch.setenv("LLM_API_KEY", "do-not-log-llm")
    monkeypatch.setenv("POSTGRES_PASSWORD", "do-not-log-pg")

    settings = Settings()
    rendered = repr(settings)

    assert "do-not-log-jwt" not in rendered
    assert "do-not-log-llm" not in rendered
    assert "do-not-log-pg" not in rendered


def test_settings_rejects_invalid_embedding_dim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify invalid numeric constraints fail fast at startup."""
    monkeypatch.setenv("EMBEDDING_DIM", "0")

    with pytest.raises(ValidationError):
        Settings()
