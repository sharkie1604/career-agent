"""Tenacity jitter retries and async-safe per-provider circuit breaker for BYOK LLM calls."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.llm.base import (
    LLMCircuitOpenError,
    LLMError,
    LLMProviderError,
    LLMRateLimitError,
)

CircuitState = Literal["closed", "open", "half_open"]


def is_retryable_llm_exception(exc: BaseException) -> bool:
    """Return True only for transient transport errors, 429 rate limits, and 5xx outages."""
    if isinstance(exc, httpx.TimeoutException | httpx.NetworkError | httpx.TransportError):
        return True
    if isinstance(exc, LLMRateLimitError):
        return True
    if isinstance(exc, LLMProviderError):
        return exc.status_code is None or exc.status_code >= 500
    return False


def is_circuit_failure(exc: BaseException) -> bool:
    """Return True only for upstream outage failures, never user BYOK 401/403/400/404/429."""
    if isinstance(exc, httpx.TimeoutException | httpx.NetworkError | httpx.TransportError):
        return True
    if isinstance(exc, LLMProviderError):
        return exc.status_code is None or exc.status_code >= 500
    return False


@dataclass(slots=True)
class _ProviderCircuit:
    state: CircuitState = "closed"
    consecutive_failures: int = 0
    opened_at: float | None = None
    half_open_probe_in_flight: bool = False


class CircuitBreakerRegistry:
    """Per-provider circuit breaker isolating upstream outages from BYOK user mistakes."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout_seconds: float = 30.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._failure_threshold = max(1, failure_threshold)
        self._recovery_timeout_seconds = max(0.0, recovery_timeout_seconds)
        self._clock = clock or time.monotonic
        self._circuits: dict[str, _ProviderCircuit] = {}
        self._lock = threading.Lock()

    def _get_or_create(self, provider: str) -> _ProviderCircuit:
        norm = (provider or "unknown").strip().lower()
        circuit = self._circuits.get(norm)
        if circuit is None:
            circuit = _ProviderCircuit()
            self._circuits[norm] = circuit
        return circuit

    def get_state(self, provider: str) -> CircuitState:
        """Inspect the current state (`closed`, `open`, `half_open`) for `provider`."""
        with self._lock:
            circuit = self._get_or_create(provider)
            if circuit.state == "open" and circuit.opened_at is not None:
                if (self._clock() - circuit.opened_at) >= self._recovery_timeout_seconds:
                    return "half_open"
            return circuit.state

    def reset(self, provider: str | None = None) -> None:
        """Reset one provider circuit (or all circuits) cleanly back to `closed`."""
        with self._lock:
            if provider is None:
                self._circuits.clear()
            else:
                self._circuits.pop((provider or "").strip().lower(), None)

    async def before_call(self, provider: str) -> None:
        """Gate an outbound provider call, failing fast if `OPEN` or probe busy."""
        with self._lock:
            circuit = self._get_or_create(provider)
            now = self._clock()

            if circuit.state == "closed":
                return

            if circuit.state == "open":
                elapsed = now - (circuit.opened_at or now)
                if elapsed >= self._recovery_timeout_seconds:
                    circuit.state = "half_open"
                    circuit.half_open_probe_in_flight = True
                    return
                retry_after = max(1, math.ceil(self._recovery_timeout_seconds - elapsed))
                raise LLMCircuitOpenError(provider=provider, retry_after_seconds=retry_after)

            # HALF_OPEN: allow one probe at a time to test upstream recovery safely.
            if circuit.half_open_probe_in_flight:
                raise LLMCircuitOpenError(provider=provider, retry_after_seconds=1)
            circuit.half_open_probe_in_flight = True

    async def record_success(self, provider: str) -> None:
        """Record a healthy provider response, closing any open/half-open circuit."""
        with self._lock:
            circuit = self._get_or_create(provider)
            circuit.state = "closed"
            circuit.consecutive_failures = 0
            circuit.opened_at = None
            circuit.half_open_probe_in_flight = False

    async def record_failure(self, provider: str, exc: BaseException) -> None:
        """Record a failed call; only upstream outage/5xx errors can trip or re-open."""
        with self._lock:
            circuit = self._get_or_create(provider)
            now = self._clock()

            if not is_circuit_failure(exc):
                # User mistakes (401/403/400/404) or personal BYOK quota (429) must
                # never trip the shared circuit breaker; just release any probe slot.
                if circuit.state == "half_open":
                    circuit.half_open_probe_in_flight = False
                return

            circuit.consecutive_failures += 1
            if circuit.state == "half_open":
                circuit.state = "open"
                circuit.opened_at = now
                circuit.half_open_probe_in_flight = False
                return

            if circuit.consecutive_failures >= self._failure_threshold:
                circuit.state = "open"
                circuit.opened_at = now
                circuit.half_open_probe_in_flight = False


_shared_circuit_breaker_registry = CircuitBreakerRegistry()


def get_circuit_breaker_registry() -> CircuitBreakerRegistry:
    """Return the process-wide shared BYOK provider `CircuitBreakerRegistry`."""
    return _shared_circuit_breaker_registry


async def execute_llm_with_resilience[T](
    *,
    provider: str,
    api_key: str,
    fn: Callable[[], Awaitable[T]],
    max_attempts: int = 3,
    retry_wait_initial: float = 0.5,
    circuit_breaker: CircuitBreakerRegistry | None = None,
) -> T:
    """Execute an async provider request protected by circuit breaker + jitter retries."""
    breaker = circuit_breaker or _shared_circuit_breaker_registry
    await breaker.before_call(provider)

    wait_strategy = (
        wait_exponential_jitter(multiplier=0.0, max=0.0, jitter=0.0)
        if retry_wait_initial <= 0.0
        else wait_exponential_jitter(multiplier=retry_wait_initial, max=8.0, jitter=0.5)
    )

    try:
        async for attempt in AsyncRetrying(
            retry=retry_if_exception(is_retryable_llm_exception),
            stop=stop_after_attempt(max(1, max_attempts)),
            wait=wait_strategy,
            reraise=True,
        ):
            with attempt:
                result = await fn()
    except (httpx.TransportError, httpx.TimeoutException) as exc:
        provider_exc = LLMProviderError(
            f"{provider} network error: {type(exc).__name__}",
            provider=provider,
            extra_secrets=(api_key,) if api_key else (),
        )
        await breaker.record_failure(provider, provider_exc)
        raise provider_exc from exc
    except LLMError as exc:
        await breaker.record_failure(provider, exc)
        raise

    await breaker.record_success(provider)
    return result
