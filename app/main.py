"""FastAPI application entrypoint, middleware stack, and index-freshness health probe."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.debug import router as debug_router
from app.api.jobs import router as jobs_router
from app.api.llm import router as llm_router
from app.api.profile import router as profile_router
from app.config import get_settings
from app.db.session import probe_health_status
from app.observability.logging import configure_logging
from app.observability.middleware import (
    MaxBodySizeMiddleware,
    RateLimitMiddleware,
    RequestIdMiddleware,
)
from app.observability.rate_limit import SlidingWindowRateLimiter
from app.observability.scrub import BYOKKeyScrubbingMiddleware


class HealthResponse(BaseModel):
    """Structured health check response covering DB connectivity and index freshness."""

    status: Literal["ok", "degraded", "unhealthy"]
    db: Literal["connected", "unreachable"]
    env: str
    index_stale: bool = False
    last_successful_ingestion_at: datetime | None = None
    index_age_hours: float | None = None
    active_jobs: int = 0
    embedded_jobs: int = 0


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    settings = get_settings()
    configure_logging(settings.log_level)

    application = FastAPI(
        title="CareerAgent",
        version="0.1.0",
        description="Conversational job-search agent with hybrid retrieval and BYOK LLM support.",
    )
    rate_limiter = SlidingWindowRateLimiter()
    application.state.embedder = None
    application.state.rate_limiter = rate_limiter

    # Middleware execution flows outermost -> innermost (reverse of add_middleware order):
    # CORS -> RequestId -> BYOKKeyScrubbing -> MaxBodySize -> RateLimit -> FastAPI routes.
    application.add_middleware(RateLimitMiddleware, limiter=rate_limiter)
    application.add_middleware(MaxBodySizeMiddleware)
    application.add_middleware(BYOKKeyScrubbingMiddleware)
    application.add_middleware(RequestIdMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-LLM-API-Key",
            "X-LLM-Provider",
            "X-LLM-Model",
            "X-LLM-Base-Url",
            "X-Request-ID",
        ],
        expose_headers=[
            "X-Request-ID",
            "Retry-After",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
        ],
    )

    application.include_router(auth_router)
    application.include_router(profile_router)
    application.include_router(jobs_router)
    application.include_router(llm_router)
    application.include_router(chat_router)

    if settings.env != "production":
        application.include_router(debug_router)

    @application.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse}},
        tags=["system"],
    )
    def health() -> HealthResponse | JSONResponse:
        """Verify PostgreSQL connectivity and latest job-index ingestion freshness."""
        current_settings = get_settings()
        probe = probe_health_status(stale_hours=current_settings.health_index_stale_hours)
        if not probe.db_connected:
            payload = HealthResponse(
                status="unhealthy",
                db="unreachable",
                env=current_settings.env,
                index_stale=True,
                last_successful_ingestion_at=None,
                index_age_hours=None,
                active_jobs=0,
                embedded_jobs=0,
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(mode="json"),
            )

        return HealthResponse(
            status="degraded" if probe.index_stale else "ok",
            db="connected",
            env=current_settings.env,
            index_stale=probe.index_stale,
            last_successful_ingestion_at=probe.last_successful_ingestion_at,
            index_age_hours=probe.index_age_hours,
            active_jobs=probe.active_jobs,
            embedded_jobs=probe.embedded_jobs,
        )

    return application


app = create_app()
