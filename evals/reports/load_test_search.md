# `/search` Endpoint Load Test Report

- **Measured at:** 2026-12-12 14:18:49 UTC
- **Execution mode:** in-process ASGI + live Postgres (auto-fallback)
- **Target:** `in-process://app/search`
- **Total requests:** 50 (concurrency=10)
- **Warmup query:** 1644.94 ms (1 pre-burst embedder warmup query)

## Status & Throughput Summary

| Metric | Measured Value |
| :--- | ---: |
| Total Duration | 3.970 s |
| Throughput | 12.59 req/s |
| HTTP 2xx | 50 |
| HTTP 429 | 0 |
| HTTP 5xx | 0 |
| Other HTTP / Transport Errors | 0 |

## Latency Distribution (ms)

| Percentile | Latency (ms) |
| :--- | ---: |
| min | 128.13 |
| p50 | 408.19 |
| p95 | 2468.74 |
| p99 | 2482.70 |
| max | 2483.43 |
