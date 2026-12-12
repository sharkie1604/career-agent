"""Structured JSON logging, request-ID propagation, and LLM cost/latency telemetry."""

from __future__ import annotations

import json
import logging
import re
import sys
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import structlog

from app.observability.scrub import (
    SecretScrubbingFilter,
    install_secret_scrubbing_filters,
    scrub_secrets,
    scrub_value,
)

_request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
_client_ip_var: ContextVar[str | None] = ContextVar("client_ip", default=None)

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

_STANDARD_LOG_ATTRS: frozenset[str] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
        "color_message",
    }
)

# Approximate USD rates per 1M tokens (input_usd_per_1m, output_usd_per_1m).
# Used for local observability telemetry only; unknown/local models estimate $0.00.
_MODEL_PRICE_PER_1M: tuple[tuple[str, tuple[float, float]], ...] = (
    ("gpt-4o-mini", (0.15, 0.60)),
    ("gpt-4o", (2.50, 10.00)),
    ("gpt-5-mini", (0.25, 2.00)),
    ("o4-mini", (1.10, 4.40)),
    ("o3", (2.00, 8.00)),
    ("gemini-2.5-flash", (0.15, 0.60)),
    ("gemini-4-hydrogen", (0.30, 1.20)),
    ("gemini-4-carbon", (1.25, 5.00)),
    ("claude-haiku-5-5", (0.10, 0.50)),
    ("claude-sonnet-5-5", (2.00, 10.00)),
    ("claude-opus-5-5", (4.00, 20.00)),
    ("openai/gpt-oss-120b", (0.15, 0.60)),
    ("openai/gpt-oss-20b", (0.08, 0.30)),
    ("qwen/qwen3.8-27b", (0.15, 0.40)),
)

telemetry_logger = logging.getLogger("app.observability.telemetry")


def get_request_id() -> str | None:
    """Return the active request's sanitized `X-Request-ID` from ContextVar."""
    return _request_id_var.get()


def set_request_id(request_id: str | None) -> Token[str | None]:
    """Bind `request_id` to the current async execution context."""
    return _request_id_var.set(request_id)


def reset_request_id(token: Token[str | None]) -> None:
    """Restore the previous `request_id` ContextVar value."""
    _request_id_var.reset(token)


def get_client_ip() -> str | None:
    """Return the active request's client IP from ContextVar."""
    return _client_ip_var.get()


def set_client_ip(client_ip: str | None) -> Token[str | None]:
    """Bind `client_ip` to the current async execution context."""
    return _client_ip_var.set(client_ip)


def reset_client_ip(token: Token[str | None]) -> None:
    """Restore the previous `client_ip` ContextVar value."""
    _client_ip_var.reset(token)


def sanitize_request_id(raw_value: str | None) -> str:
    """Validate an incoming `X-Request-ID` header or mint a fresh UUID4."""
    if raw_value is not None:
        candidate = raw_value.strip()
        if _SAFE_REQUEST_ID_RE.match(candidate):
            return candidate
    return str(uuid4())


def estimate_llm_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute approximate LLM token cost in USD for observability telemetry."""
    norm = (model or "").strip().lower()
    if not norm or norm.endswith(":free") or ":" in norm:
        # Local Ollama tags (e.g. `qwen2.5-coder:7b`) and OpenRouter `:free` tiers cost $0.
        return 0.0
    for prefix, (in_rate, out_rate) in _MODEL_PRICE_PER_1M:
        if prefix in norm:
            cost = (max(0, input_tokens) * in_rate + max(0, output_tokens) * out_rate) / 1_000_000.0
            return round(cost, 8)
    return 0.0


class JSONLogFormatter(logging.Formatter):
    """Single-line JSON log formatter enforcing `request_id` and secret scrubbing."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=UTC).isoformat()

        extra_fields: dict[str, Any] = {}
        for key, val in record.__dict__.items():
            if key in _STANDARD_LOG_ATTRS or key.startswith("_"):
                continue
            extra_fields[key] = val

        msg_text: str
        if isinstance(record.msg, dict):
            msg_dict = dict(record.msg)
            msg_text = str(msg_dict.pop("event", msg_dict.pop("message", "")))
            for k, v in msg_dict.items():
                extra_fields.setdefault(k, v)
        else:
            msg_text = record.getMessage()

        req_id = extra_fields.pop("request_id", None) or get_request_id()

        payload: dict[str, Any] = {
            "timestamp": ts,
            "level": record.levelname,
            "logger": extra_fields.pop("logger", None) or record.name,
            "request_id": req_id,
            "message": scrub_secrets(msg_text),
        }

        for key, val in extra_fields.items():
            if key == "level" and val:
                continue
            payload[key] = scrub_value(val)

        if record.exc_text:
            payload["exception"] = scrub_secrets(record.exc_text)
        elif record.exc_info:
            payload["exception"] = scrub_secrets(self.formatException(record.exc_info))

        return json.dumps(payload, default=str, ensure_ascii=False)


class _JSONStreamHandler(logging.StreamHandler[Any]):
    """Typed StreamHandler marker for CareerAgent's configured JSON log sink."""


def configure_logging(log_level: str = "INFO") -> None:
    """Configure root JSON stdlib logging, `structlog`, and BYOK secret-scrubbing filters."""
    resolved_level = getattr(logging, (log_level or "INFO").strip().upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(resolved_level)

    json_formatter = JSONLogFormatter()
    scrub_filter = SecretScrubbingFilter()

    preserved_handlers: list[logging.Handler] = []
    existing_json_handler: _JSONStreamHandler | None = None
    for handler in root.handlers:
        if isinstance(handler, _JSONStreamHandler):
            existing_json_handler = handler
            existing_json_handler.setStream(sys.stdout)
            preserved_handlers.append(handler)
            continue
        # Preserve pytest LogCaptureHandler or external/test StreamHandlers (e.g. StringIO).
        if type(handler).__name__ == "LogCaptureHandler":
            preserved_handlers.append(handler)
        elif isinstance(handler, logging.StreamHandler) and getattr(
            handler, "stream", None
        ) in {sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__}:
            continue
        else:
            preserved_handlers.append(handler)

    if existing_json_handler is None:
        stream_handler = _JSONStreamHandler(sys.stdout)
        stream_handler.setFormatter(json_formatter)
        stream_handler.addFilter(scrub_filter)
        preserved_handlers.append(stream_handler)
    else:
        existing_json_handler.setFormatter(json_formatter)

    root.handlers = preserved_handlers

    # Re-enable application loggers in case third-party `fileConfig` calls ran earlier.
    for logger_name, logger_obj in list(logging.root.manager.loggerDict.items()):
        if (logger_name == "app" or logger_name.startswith("app.")) and isinstance(
            logger_obj, logging.Logger
        ):
            logger_obj.disabled = False

    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.stdlib.render_to_log_kwargs,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    install_secret_scrubbing_filters(
        (
            "",
            "uvicorn",
            "uvicorn.error",
            "uvicorn.access",
            "httpx",
            "httpcore",
            "starlette",
            "fastapi",
            "app",
        )
    )


def log_http_request(
    *,
    method: str,
    path: str,
    status_code: int,
    latency_ms: float,
    client_ip: str | None,
) -> None:
    """Emit structured telemetry for a completed HTTP request."""
    telemetry_logger.info(
        "http_request",
        extra={
            "event": "http_request",
            "method": method,
            "path": path,
            "status_code": status_code,
            "latency_ms": round(latency_ms, 2),
            "client_ip": client_ip,
        },
    )


def log_llm_call(
    *,
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    estimated_cost_usd: float,
    latency_ms: float,
    status: str,
    prompt_version: str | None = None,
    error_code: str | None = None,
) -> None:
    """Emit structured telemetry for a single upstream LLM call."""
    extra: dict[str, Any] = {
        "event": "llm_call",
        "provider": provider,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": estimated_cost_usd,
        "latency_ms": round(latency_ms, 2),
        "status": status,
    }
    if prompt_version is not None:
        extra["prompt_version"] = prompt_version
    if error_code is not None:
        extra["error_code"] = error_code
    telemetry_logger.info("llm_call", extra=extra)


def log_agent_turn(
    *,
    provider: str,
    model: str,
    prompt_version: str,
    input_tokens: int,
    output_tokens: int,
    estimated_cost_usd: float,
    latency_ms: float,
    tool_calls_count: int,
    status: str,
) -> None:
    """Emit structured telemetry for a completed agent conversation turn."""
    telemetry_logger.info(
        "agent_turn",
        extra={
            "event": "agent_turn",
            "provider": provider,
            "model": model,
            "prompt_version": prompt_version,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "estimated_cost_usd": estimated_cost_usd,
            "latency_ms": round(latency_ms, 2),
            "tool_calls_count": tool_calls_count,
            "status": status,
        },
    )


def log_tool_call(
    *,
    tool_name: str,
    latency_ms: int,
    ok: bool,
    error: str | None = None,
) -> None:
    """Emit structured telemetry for a single agent tool invocation."""
    extra: dict[str, Any] = {
        "event": "tool_call",
        "tool_name": tool_name,
        "latency_ms": latency_ms,
        "ok": ok,
    }
    if error is not None:
        extra["error"] = error
    telemetry_logger.info("tool_call", extra=extra)
