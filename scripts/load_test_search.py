"""Async concurrent load test harness for CareerAgent's `GET /search` pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.main import create_app  # noqa: E402
from evals.metrics import percentile  # noqa: E402

_DEFAULT_QUERIES: tuple[dict[str, Any], ...] = (
    {"q": "Backend Python engineer FastAPI PostgreSQL", "location": "Bengaluru"},
    {"q": "Remote full stack developer React Node.js TypeScript", "remote_type": "remote"},
    {"q": "Software engineering intern Python backend India", "seniority": "intern"},
    {"q": "Data engineer Spark Airflow SQL Python"},
    {"q": "k8s sre platform infrastructure AWS Terraform"},
    {"q": "Machine learning engineer PyTorch NLP LLM"},
    {"q": "Frontend engineer Next.js CSS accessibility", "remote_type": "remote"},
    {"q": "Go distributed systems microservices backend"},
    {"q": "Junior Java Spring Boot engineer Bengaluru", "seniority": "junior"},
    {"q": "DevOps Docker CI CD observability Prometheus"},
)


@dataclass(slots=True)
class LoadTestResult:
    """Aggregated HTTP status and latency metrics from a `/search` load run."""

    mode: str
    base_url: str
    requests_sent: int
    concurrency: int
    warmup_latency_ms: float | None
    duration_seconds: float
    throughput_rps: float
    status_2xx: int
    status_429: int
    status_5xx: int
    status_other: int
    errors: int
    min_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float


def _load_sample_queries() -> list[dict[str, Any]]:
    golden_path = _ROOT / "evals" / "golden_queries.jsonl"
    if not golden_path.is_file():
        return [dict(q) for q in _DEFAULT_QUERIES]

    queries: list[dict[str, Any]] = []
    for line in golden_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        text_q = str(row.get("query") or row.get("query_text") or "").strip()
        if text_q:
            queries.append({"q": text_q})
        if len(queries) >= 25:
            break

    return queries or [dict(q) for q in _DEFAULT_QUERIES]


async def _detect_live_server(base_url: str) -> bool:
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=2.0) as client:
            resp = await client.get("/health")
            if resp.status_code not in {200, 503}:
                return False
            data = resp.json()
            return isinstance(data, dict) and "db" in data
    except (httpx.HTTPError, ValueError):
        return False


async def run_load_test(
    *,
    base_url: str,
    total_requests: int,
    concurrency: int,
    in_process: bool = False,
    strict_live: bool = False,
    warmup: bool = True,
) -> LoadTestResult:
    """Execute concurrent `GET /search` calls and aggregate status + percentile latencies."""
    queries = _load_sample_queries()

    use_asgi = in_process
    mode = "in-process ASGI + live Postgres"
    if not in_process:
        live_up = await _detect_live_server(base_url)
        if live_up:
            mode = "live HTTP server"
        elif strict_live:
            raise RuntimeError(f"Live server unreachable at {base_url}")
        else:
            use_asgi = True
            mode = "in-process ASGI + live Postgres (auto-fallback)"

    transport: httpx.AsyncBaseTransport | None = None
    effective_base_url = base_url
    if use_asgi:
        app = create_app()
        transport = httpx.ASGITransport(app=app)
        effective_base_url = "http://asgi.local"

    limits = httpx.Limits(
        max_connections=max(20, concurrency * 2),
        max_keepalive_connections=max(10, concurrency),
    )

    async with httpx.AsyncClient(
        base_url=effective_base_url,
        transport=transport,
        timeout=httpx.Timeout(30.0, connect=5.0),
        limits=limits,
    ) as client:
        warmup_latency_ms: float | None = None
        if warmup:
            wt0 = time.perf_counter()
            w_params = {**queries[0], "limit": 10, "use_scoring": "true"}
            await client.get("/search", params=w_params)
            warmup_latency_ms = round((time.perf_counter() - wt0) * 1000.0, 2)

        sem = asyncio.Semaphore(max(1, concurrency))
        latencies_ms: list[float] = []
        status_2xx = 0
        status_429 = 0
        status_5xx = 0
        status_other = 0
        errors = 0

        async def _worker(req_idx: int) -> None:
            nonlocal status_2xx, status_429, status_5xx, status_other, errors
            params = {**queries[req_idx % len(queries)], "limit": 10, "use_scoring": "true"}
            async with sem:
                rt0 = time.perf_counter()
                try:
                    resp = await client.get("/search", params=params)
                    elapsed_ms = (time.perf_counter() - rt0) * 1000.0
                    latencies_ms.append(elapsed_ms)
                    if 200 <= resp.status_code < 300:
                        status_2xx += 1
                    elif resp.status_code == 429:
                        status_429 += 1
                    elif resp.status_code >= 500:
                        status_5xx += 1
                    else:
                        status_other += 1
                except httpx.HTTPError:
                    elapsed_ms = (time.perf_counter() - rt0) * 1000.0
                    latencies_ms.append(elapsed_ms)
                    errors += 1

        t_start = time.perf_counter()
        await asyncio.gather(*(_worker(idx) for idx in range(total_requests)))
        total_duration = max(1e-6, time.perf_counter() - t_start)

    return LoadTestResult(
        mode=mode,
        base_url=base_url if not use_asgi else "in-process://app",
        requests_sent=total_requests,
        concurrency=concurrency,
        warmup_latency_ms=warmup_latency_ms,
        duration_seconds=round(total_duration, 3),
        throughput_rps=round(total_requests / total_duration, 2),
        status_2xx=status_2xx,
        status_429=status_429,
        status_5xx=status_5xx,
        status_other=status_other,
        errors=errors,
        min_ms=round(min(latencies_ms) if latencies_ms else 0.0, 2),
        p50_ms=round(percentile(latencies_ms, 50.0), 2),
        p95_ms=round(percentile(latencies_ms, 95.0), 2),
        p99_ms=round(percentile(latencies_ms, 99.0), 2),
        max_ms=round(max(latencies_ms) if latencies_ms else 0.0, 2),
    )


def render_markdown_report(result: LoadTestResult) -> str:
    """Format measured `LoadTestResult` statistics as a markdown report."""
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    warmup_note = (
        f"{result.warmup_latency_ms:.2f} ms (1 pre-burst embedder warmup query)"
        if result.warmup_latency_ms is not None
        else "disabled"
    )
    return "\n".join(
        [
            "# `/search` Endpoint Load Test Report",
            "",
            f"- **Measured at:** {timestamp}",
            f"- **Execution mode:** {result.mode}",
            f"- **Target:** `{result.base_url}/search`",
            f"- **Total requests:** {result.requests_sent} (concurrency={result.concurrency})",
            f"- **Warmup query:** {warmup_note}",
            "",
            "## Status & Throughput Summary",
            "",
            "| Metric | Measured Value |",
            "| :--- | ---: |",
            f"| Total Duration | {result.duration_seconds:.3f} s |",
            f"| Throughput | {result.throughput_rps:.2f} req/s |",
            f"| HTTP 2xx | {result.status_2xx} |",
            f"| HTTP 429 | {result.status_429} |",
            f"| HTTP 5xx | {result.status_5xx} |",
            f"| Other HTTP / Transport Errors | {result.status_other + result.errors} |",
            "",
            "## Latency Distribution (ms)",
            "",
            "| Percentile | Latency (ms) |",
            "| :--- | ---: |",
            f"| min | {result.min_ms:.2f} |",
            f"| p50 | {result.p50_ms:.2f} |",
            f"| p95 | {result.p95_ms:.2f} |",
            f"| p99 | {result.p99_ms:.2f} |",
            f"| max | {result.max_ms:.2f} |",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running the `/search` load test and optionally saving a report."""
    parser = argparse.ArgumentParser(description="Load test CareerAgent GET /search.")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run directly against in-process ASGI app + configured Postgres.",
    )
    parser.add_argument(
        "--strict-live",
        action="store_true",
        help="Fail instead of falling back to in-process ASGI when --base-url is unreachable.",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip single pre-measurement warmup call.",
    )
    parser.add_argument(
        "--output",
        default="evals/reports/load_test_search.md",
        help="Path to write markdown report (empty string disables file write).",
    )
    args = parser.parse_args(argv)

    result = asyncio.run(
        run_load_test(
            base_url=args.base_url,
            total_requests=max(1, args.requests),
            concurrency=max(1, args.concurrency),
            in_process=args.in_process,
            strict_live=args.strict_live,
            warmup=not args.no_warmup,
        )
    )
    report = render_markdown_report(result)
    print(report)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"Saved report to {out_path}")

    return 1 if (result.status_5xx > 0 or result.errors > 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
