"""create search logs and eval tables

Revision ID: 24fd554148ef
Revises: 4088c7e8fff2
Create Date: 2026-12-08 14:05:22.638996

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "24fd554148ef"
down_revision: str | Sequence[str] | None = "4088c7e8fff2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create search_queries, eval_queries, eval_relevance, and eval_runs tables."""
    # 1. Production / debug search query audit & latency log.
    # user_id stays a plain nullable UUID until Phase 8 introduces `users`.
    op.execute(
        """
        CREATE TABLE search_queries (
            id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            user_id          UUID,
            conversation_id  UUID,
            raw_query        TEXT NOT NULL,
            parsed_filters   JSONB,
            retrieval_config JSONB,
            results          JSONB,
            latency_ms       INTEGER,
            created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )
    op.execute(
        "CREATE INDEX search_queries_created_idx ON search_queries (created_at DESC);"
    )

    # 2. Curated golden evaluation queries with dev / held_out split separation.
    op.execute(
        """
        CREATE TABLE eval_queries (
            id         BIGSERIAL PRIMARY KEY,
            query      TEXT NOT NULL,
            category   TEXT NOT NULL,
            split      TEXT NOT NULL DEFAULT 'dev'
                CHECK (split IN ('dev', 'held_out')),
            profile    JSONB,
            filters    JSONB,
            notes      TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )
    op.execute(
        "CREATE INDEX eval_queries_split_category_idx ON eval_queries (split, category);"
    )

    # 3. Graded relevance judgments supporting multi-labeler agreement (human vs. llm).
    op.execute(
        """
        CREATE TABLE eval_relevance (
            query_id BIGINT NOT NULL REFERENCES eval_queries(id) ON DELETE CASCADE,
            job_id   UUID NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
            grade    SMALLINT NOT NULL CHECK (grade BETWEEN 0 AND 3),
            labeler  TEXT NOT NULL DEFAULT 'human',
            PRIMARY KEY (query_id, job_id, labeler)
        );
        """
    )

    # 4. Offline retrieval & reranking evaluation experiment runs.
    op.execute(
        """
        CREATE TABLE eval_runs (
            id         BIGSERIAL PRIMARY KEY,
            name       TEXT NOT NULL,
            git_sha    TEXT,
            config     JSONB NOT NULL,
            metrics    JSONB NOT NULL,
            per_query  JSONB,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )
    op.execute("CREATE INDEX eval_runs_created_idx ON eval_runs (created_at DESC);")


def downgrade() -> None:
    """Drop evaluation and search logging tables in reverse dependency order."""
    op.execute("DROP TABLE IF EXISTS eval_runs;")
    op.execute("DROP TABLE IF EXISTS eval_relevance;")
    op.execute("DROP TABLE IF EXISTS eval_queries;")
    op.execute("DROP TABLE IF EXISTS search_queries;")
