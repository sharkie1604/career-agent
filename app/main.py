"""FastAPI application entrypoint and health probe."""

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
from app.db.session import check_db_connection
from app.observability.scrub import (
    BYOKKeyScrubbingMiddleware,
    install_secret_scrubbing_filters,
)


class HealthResponse(BaseModel):
    """Structured health check response for liveness and database readiness."""

    status: Literal["ok", "degraded"]
    db: Literal["connected", "unreachable"]
    env: str


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    settings = get_settings()
    install_secret_scrubbing_filters()

    application = FastAPI(
        title="CareerAgent",
        version="0.1.0",
        description="Conversational job-search agent with hybrid retrieval and BYOK LLM support.",
    )
    application.state.embedder = None
    application.add_middleware(BYOKKeyScrubbingMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-LLM-API-Key",
            "X-LLM-Provider",
            "X-LLM-Model",
            "X-LLM-Base-Url",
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
        """Verify live PostgreSQL connectivity via `SELECT 1`."""
        is_connected = check_db_connection()
        if is_connected:
            return HealthResponse(
                status="ok",
                db="connected",
                env=settings.env,
            )

        payload = HealthResponse(
            status="degraded",
            db="unreachable",
            env=settings.env,
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )

    return application


app = create_app()
