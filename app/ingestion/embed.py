"""Server-side embedding service and incremental batch embedding worker."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import structlog
from sqlalchemy import Connection, Engine, text

from app.config import get_settings
from app.db.session import get_engine

if TYPE_CHECKING:
    from fastembed import TextEmbedding

logger = structlog.get_logger(__name__)

MAX_DESCRIPTION_CHARS = 1500

SELECT_CANDIDATES_SQL = text(
    """
    SELECT
        j.id::text AS id,
        j.title,
        j.company_name,
        j.location_raw,
        j.remote_type,
        j.employment_type,
        j.seniority,
        j.skills,
        j.description_text,
        j.content_hash
    FROM jobs j
    LEFT JOIN job_embeddings je ON je.job_id = j.id
    WHERE j.status = 'active'
      AND (CAST(:source AS text) IS NULL OR j.source = :source)
      AND (
          je.job_id IS NULL
          OR je.embedded_hash IS DISTINCT FROM j.content_hash
          OR je.model != :model
      )
    ORDER BY j.last_seen_at DESC
    LIMIT :batch_size
    """
)

UPSERT_EMBEDDING_SQL = text(
    """
    INSERT INTO job_embeddings (job_id, model, embedded_hash, embedding)
    VALUES (CAST(:job_id AS uuid), :model, :embedded_hash, CAST(:embedding AS vector))
    ON CONFLICT (job_id) DO UPDATE SET
        model         = EXCLUDED.model,
        embedded_hash = EXCLUDED.embedded_hash,
        embedding     = EXCLUDED.embedding,
        created_at    = now()
    """
)


class Embedder(Protocol):
    """Protocol for text embedding backends (real ONNX or deterministic test doubles)."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into fixed-dimension float vectors."""
        ...


def validate_and_normalize_vector(vector: Sequence[float], expected_dim: int) -> list[float]:
    """Validate vector dimensionality and return an L2-normalized float list."""
    if len(vector) != expected_dim:
        raise ValueError(
            f"Embedding dimension mismatch: expected {expected_dim}, got {len(vector)}"
        )
    norm = math.sqrt(sum(float(x) * float(x) for x in vector))
    if norm <= 0.0:
        raise ValueError("Cannot L2-normalize a zero-norm embedding vector")
    return [float(x) / norm for x in vector]


def format_vector_literal(vector: Sequence[float]) -> str:
    """Serialize a float vector into pgvector text literal format (`[x1,x2,...]`)."""
    return "[" + ",".join(str(float(x)) for x in vector) + "]"


def format_job_embedding_text(
    *,
    title: str,
    company_name: str,
    location_raw: str | None,
    remote_type: str,
    employment_type: str,
    seniority: str,
    skills: Sequence[str] | None,
    description_text: str,
    max_description_chars: int = MAX_DESCRIPTION_CHARS,
) -> str:
    """Format a job posting into the canonical embedding text template (Spec 5.5)."""
    location_display = (location_raw or "").strip() or "Unspecified"
    cleaned_skills = [s.strip() for s in (skills or []) if s and s.strip()]
    skills_display = ", ".join(cleaned_skills) if cleaned_skills else "None"
    cleaned_description = " ".join((description_text or "").split())[:max_description_chars]

    return (
        f"Title: {title.strip()}\n"
        f"Company: {company_name.strip()}\n"
        f"Location: {location_display} ({remote_type})\n"
        f"Type: {employment_type} | Level: {seniority}\n"
        f"Skills: {skills_display}\n"
        f"Description: {cleaned_description}"
    )


class FastEmbedder:
    """Production CPU embedder backed by `fastembed` (ONNX Runtime)."""

    def __init__(
        self,
        model_name: str | None = None,
        expected_dim: int | None = None,
        batch_size: int = 64,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.expected_dim = expected_dim or settings.embedding_dim
        self.batch_size = batch_size
        self._model: TextEmbedding | None = None

    def _get_model(self) -> TextEmbedding:
        """Lazy-load the ONNX `TextEmbedding` model on first inference call."""
        if self._model is None:
            from fastembed import TextEmbedding

            logger.info("loading_embedding_model", model=self.model_name)
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed texts, validate dimensionality, and L2-normalize every vector."""
        if not texts:
            return []
        model = self._get_model()
        raw_vectors = list(model.embed(texts, batch_size=self.batch_size))
        if len(raw_vectors) != len(texts):
            raise ValueError(
                f"Expected {len(texts)} embeddings from {self.model_name}, got {len(raw_vectors)}"
            )
        return [
            validate_and_normalize_vector(vec.tolist(), self.expected_dim)
            for vec in raw_vectors
        ]


@dataclass(slots=True)
class EmbedSummary:
    """Summary metrics from a batch embedding worker pass."""

    model: str
    batches_processed: int = 0
    embedded_count: int = 0


def _row_to_text(row: Any) -> str:
    return format_job_embedding_text(
        title=str(row.title),
        company_name=str(row.company_name),
        location_raw=row.location_raw,
        remote_type=str(row.remote_type),
        employment_type=str(row.employment_type),
        seniority=str(row.seniority),
        skills=row.skills,
        description_text=str(row.description_text),
    )


def embed_batch_on_connection(
    conn: Connection,
    *,
    embedder: Embedder,
    model_name: str,
    expected_dim: int,
    batch_size: int = 64,
    source: str | None = None,
) -> int:
    """Select up to `batch_size` unembedded/stale active jobs and upsert their vectors."""
    rows = conn.execute(
        SELECT_CANDIDATES_SQL,
        {
            "source": source,
            "model": model_name,
            "batch_size": batch_size,
        },
    ).fetchall()

    if not rows:
        return 0

    texts = [_row_to_text(row) for row in rows]
    vectors = embedder.embed_texts(texts)
    if len(vectors) != len(rows):
        raise ValueError(
            f"Embedder returned {len(vectors)} vectors for {len(rows)} candidate jobs"
        )

    upsert_params = []
    for row, vec in zip(rows, vectors, strict=True):
        normalized = validate_and_normalize_vector(vec, expected_dim)
        upsert_params.append(
            {
                "job_id": str(row.id),
                "model": model_name,
                "embedded_hash": str(row.content_hash or ""),
                "embedding": format_vector_literal(normalized),
            }
        )

    conn.execute(UPSERT_EMBEDDING_SQL, upsert_params)
    return len(upsert_params)


def run_embedding_worker(
    *,
    engine: Engine | None = None,
    embedder: Embedder | None = None,
    batch_size: int = 64,
    limit: int | None = None,
    model_name: str | None = None,
    expected_dim: int | None = None,
    source: str | None = None,
) -> EmbedSummary:
    """Run incremental batch embedding until all active jobs are embedded or `limit` is hit."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")

    settings = get_settings()
    target_model = model_name or settings.embedding_model
    target_dim = expected_dim or settings.embedding_dim
    target_engine = engine or get_engine()
    target_embedder: Embedder = embedder or FastEmbedder(
        model_name=target_model,
        expected_dim=target_dim,
        batch_size=batch_size,
    )

    summary = EmbedSummary(model=target_model)
    if limit == 0:
        return summary

    while True:
        effective_batch = batch_size
        if limit is not None:
            remaining = limit - summary.embedded_count
            if remaining <= 0:
                break
            effective_batch = min(batch_size, remaining)

        with target_engine.begin() as conn:
            processed = embed_batch_on_connection(
                conn,
                embedder=target_embedder,
                model_name=target_model,
                expected_dim=target_dim,
                batch_size=effective_batch,
                source=source,
            )

        if processed == 0:
            break

        summary.batches_processed += 1
        summary.embedded_count += processed
        logger.info(
            "embedding_batch_committed",
            model=summary.model,
            batch_number=summary.batches_processed,
            batch_embedded=processed,
            total_embedded=summary.embedded_count,
        )

    logger.info(
        "embedding_worker_finished",
        model=summary.model,
        batches_processed=summary.batches_processed,
        embedded_count=summary.embedded_count,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running the batch job embedding worker."""
    parser = argparse.ArgumentParser(description="Run CareerAgent job embedding batch worker.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Number of jobs to embed per database transaction batch (default: 64).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum total number of jobs to embed in this run.",
    )
    args = parser.parse_args(argv)

    run_embedding_worker(batch_size=args.batch_size, limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
