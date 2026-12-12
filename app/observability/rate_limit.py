"""Async-safe in-memory sliding-window rate limiter for V1 per-IP and per-user limits."""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RateLimitRule:
    """Single sliding-window limit rule evaluated atomically inside a batch check."""

    name: str
    bucket_key: str
    limit: int
    window_seconds: float


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    """Result returned by `SlidingWindowRateLimiter` evaluations."""

    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int
    exceeded_rule: str | None = None


class SlidingWindowRateLimiter:
    """In-memory sliding-window request rate limiter guarded by an async lock."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] | None = None,
        max_buckets: int = 10_000,
    ) -> None:
        self._clock = clock or time.monotonic
        self._max_buckets = max(100, max_buckets)
        self._buckets: dict[str, deque[float]] = {}
        self._lock = asyncio.Lock()

    def _prune_bucket(self, key: str, now: float, window_seconds: float) -> deque[float]:
        dq = self._buckets.get(key)
        if dq is None:
            dq = deque()
            self._buckets[key] = dq
            return dq
        cutoff = now - window_seconds
        while dq and dq[0] <= cutoff:
            dq.popleft()
        return dq

    def _evict_if_oversized(self) -> None:
        if len(self._buckets) <= self._max_buckets:
            return
        empty_keys = [k for k, dq in self._buckets.items() if not dq]
        for k in empty_keys:
            self._buckets.pop(k, None)
        while len(self._buckets) > self._max_buckets:
            oldest_key = min(
                self._buckets,
                key=lambda k: self._buckets[k][0] if self._buckets[k] else -1.0,
            )
            self._buckets.pop(oldest_key, None)

    async def check_and_record(
        self,
        bucket_key: str,
        *,
        limit: int,
        window_seconds: float,
        rule_name: str = "default",
    ) -> RateLimitDecision:
        """Check and consume 1 request slot against a single sliding-window rule."""
        return await self.check_and_record_many(
            [
                RateLimitRule(
                    name=rule_name,
                    bucket_key=bucket_key,
                    limit=limit,
                    window_seconds=window_seconds,
                )
            ]
        )

    async def check_and_record_many(
        self,
        rules: Sequence[RateLimitRule],
    ) -> RateLimitDecision:
        """Atomically evaluate multiple rules; records timestamps only if ALL pass."""
        if not rules:
            return RateLimitDecision(allowed=True, limit=0, remaining=0, retry_after_seconds=0)

        async with self._lock:
            now = self._clock()
            pruned: list[tuple[RateLimitRule, deque[float]]] = []

            for rule in rules:
                dq = self._prune_bucket(rule.bucket_key, now, rule.window_seconds)
                pruned.append((rule, dq))
                if len(dq) >= rule.limit:
                    oldest = dq[0] if dq else now
                    retry_after = max(1, math.ceil((oldest + rule.window_seconds) - now))
                    return RateLimitDecision(
                        allowed=False,
                        limit=rule.limit,
                        remaining=0,
                        retry_after_seconds=retry_after,
                        exceeded_rule=rule.name,
                    )

            best_limit = rules[0].limit
            min_remaining: int | None = None
            for rule, dq in pruned:
                dq.append(now)
                rem = max(0, rule.limit - len(dq))
                if min_remaining is None or rem < min_remaining:
                    min_remaining = rem
                    best_limit = rule.limit

            self._evict_if_oversized()
            return RateLimitDecision(
                allowed=True,
                limit=best_limit,
                remaining=min_remaining if min_remaining is not None else 0,
                retry_after_seconds=0,
            )
