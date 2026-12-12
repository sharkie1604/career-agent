"""Application configuration loaded and validated via pydantic-settings."""

from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and `.env`.

    Uses `pydantic-settings` so all configuration is environment-driven with
    sensible local-development defaults and strict type validation at startup.
    Sensitive fields set `repr=False` to prevent accidental exposure in logs.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Environment & logging
    env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"

    # Rate limiting, request limits, CORS & health freshness
    rate_limit_enabled: bool = True
    rate_limit_ip_per_minute: int = Field(default=120, ge=1)
    rate_limit_user_chat_per_minute: int = Field(default=20, ge=1)
    rate_limit_user_chat_per_day: int = Field(default=200, ge=1)
    max_request_body_bytes: int = Field(default=1_048_576, ge=1024)
    health_index_stale_hours: int = Field(default=24, ge=1)
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )

    @field_validator("cors_allowed_origins", mode="before")
    @classmethod
    def _parse_and_validate_origins(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            origins = [item.strip() for item in value.split(",") if item.strip()]
        elif isinstance(value, list):
            origins = [str(item).strip() for item in value if str(item).strip()]
        else:
            raise ValueError("cors_allowed_origins must be a list of origin URLs")
        if "*" in origins:
            raise ValueError("Wildcard '*' cannot be used with allow_credentials=True")
        return origins

    # PostgreSQL 16 + pgvector
    postgres_db: str = "careeragent"
    postgres_user: str = "careeragent"
    postgres_password: str = Field(default="careeragent", repr=False)
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    database_url: str = Field(
        default="postgresql+psycopg://careeragent:careeragent@localhost:5432/careeragent",
        repr=False,
    )

    # Embeddings & offline reranking
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_dim: int = Field(default=768, gt=0)
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Auth
    jwt_secret: str = Field(default="change-me-local-dev-secret", repr=False)
    jwt_algorithm: str = "HS256"
    jwt_expire_seconds: int = Field(default=60 * 60 * 24 * 30, gt=0)

    # Optional server-side LLM key (evals / fallback / capped demo only; chat uses BYOK)
    llm_api_key: str | None = Field(default=None, repr=False)
    llm_base_url: str = "https://api.openai.com/v1/chat/completions"
    llm_model: str = "gpt-4o-mini"

    # Dedicated LLM-as-Judge config (defaults to LLM_* if unset)
    judge_llm_provider: str | None = None
    judge_llm_model: str | None = None
    judge_llm_api_key: str | None = Field(default=None, repr=False)
    judge_llm_base_url: str | None = None

    # Optional job board ingestion credentials
    adzuna_app_id: str | None = None
    adzuna_app_key: str | None = Field(default=None, repr=False)


@lru_cache
def get_settings() -> Settings:
    """Return a cached `Settings` instance for application-wide use."""
    return Settings()
