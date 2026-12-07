"""Background worker entrypoint for CareerAgent (to be expanded with APScheduler in Phase 13)."""

from __future__ import annotations

import argparse
import sys

import structlog

from app.ingestion.embed import run_embedding_worker

logger = structlog.get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Run a single background embedding worker pass."""
    parser = argparse.ArgumentParser(description="CareerAgent background worker entrypoint.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for embedding worker pass (default: 64).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of jobs to embed in this pass.",
    )
    args = parser.parse_args(argv)

    logger.info("worker_pass_starting", batch_size=args.batch_size, limit=args.limit)
    summary = run_embedding_worker(batch_size=args.batch_size, limit=args.limit)
    logger.info(
        "worker_pass_completed",
        model=summary.model,
        batches_processed=summary.batches_processed,
        embedded_count=summary.embedded_count,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
