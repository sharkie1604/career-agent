"""create core job tables

Revision ID: 4088c7e8fff2
Revises:
Create Date: 2026-12-07 11:20:15.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "4088c7e8fff2"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create extensions, core job tables, FTS trigger, and hybrid search indexes."""
    # Required PostgreSQL extensions for dense vector search and trigram fuzzy matching.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm;")

    # 1. Tracked employer / job-board sources.
    op.execute(
        """
        CREATE TABLE companies (
            id          BIGSERIAL PRIMARY KEY,
            source      TEXT NOT NULL,
            board_token TEXT NOT NULL,
            name        TEXT NOT NULL,
            website     TEXT,
            active      BOOLEAN NOT NULL DEFAULT TRUE,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (source, board_token)
        );
        """
    )

    # 2. Canonical normalized job postings.
    op.execute(
        """
        CREATE TABLE jobs (
            id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            source          TEXT NOT NULL,
            external_id     TEXT NOT NULL,
            company_id      BIGINT REFERENCES companies(id),
            company_name    TEXT NOT NULL,
            title           TEXT NOT NULL,
            description_text TEXT NOT NULL,
            location_raw    TEXT,
            city            TEXT,
            country         TEXT,
            remote_type     TEXT NOT NULL DEFAULT 'unknown'
                CHECK (remote_type IN ('onsite', 'hybrid', 'remote', 'unknown')),
            employment_type TEXT NOT NULL DEFAULT 'unknown'
                CHECK (
                    employment_type IN (
                        'full_time', 'part_time', 'contract', 'internship', 'unknown'
                    )
                ),
            seniority       TEXT NOT NULL DEFAULT 'unknown'
                CHECK (seniority IN ('intern', 'junior', 'mid', 'senior', 'lead', 'unknown')),
            department      TEXT,
            skills          TEXT[] NOT NULL DEFAULT '{}',
            salary_min      INTEGER,
            salary_max      INTEGER,
            salary_currency TEXT,
            apply_url       TEXT,
            posted_at       TIMESTAMPTZ,
            first_seen_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
            last_seen_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
            status          TEXT NOT NULL DEFAULT 'active'
                CHECK (status IN ('active', 'expired')),
            expired_at      TIMESTAMPTZ,
            content_hash    TEXT,
            search_tsv      TSVECTOR,
            raw             JSONB,
            UNIQUE (source, external_id)
        );
        """
    )

    # 3. Weighted full-text search trigger keeping jobs.search_tsv synchronized.
    op.execute(
        """
        CREATE OR REPLACE FUNCTION jobs_tsv_update() RETURNS trigger AS $$
        BEGIN
            NEW.search_tsv :=
                setweight(to_tsvector('english', COALESCE(NEW.title, '')), 'A') ||
                setweight(to_tsvector('english', COALESCE(NEW.company_name, '')), 'B') ||
                setweight(
                    to_tsvector('english', array_to_string(COALESCE(NEW.skills, '{}'), ' ')),
                    'B'
                ) ||
                setweight(to_tsvector('english', COALESCE(NEW.location_raw, '')), 'C') ||
                setweight(to_tsvector('english', COALESCE(NEW.description_text, '')), 'D');
            RETURN NEW;
        END
        $$ LANGUAGE plpgsql;
        """
    )

    op.execute(
        """
        CREATE TRIGGER jobs_tsv_trg
        BEFORE INSERT OR UPDATE ON jobs
        FOR EACH ROW
        EXECUTE FUNCTION jobs_tsv_update();
        """
    )

    # 4. Hybrid search & filtering indexes on jobs.
    op.execute("CREATE INDEX jobs_tsv_idx ON jobs USING GIN (search_tsv);")
    op.execute("CREATE INDEX jobs_skills_idx ON jobs USING GIN (skills);")
    op.execute("CREATE INDEX jobs_title_trgm_idx ON jobs USING GIN (title gin_trgm_ops);")
    op.execute(
        """
        CREATE INDEX jobs_active_posted_ix
        ON jobs (posted_at DESC)
        WHERE status = 'active';
        """
    )
    op.execute(
        """
        CREATE INDEX jobs_filters_idx
        ON jobs (remote_type, employment_type, seniority)
        WHERE status = 'active';
        """
    )
    op.execute("CREATE INDEX jobs_company_idx ON jobs (company_id);")

    # 5. Dense vector embeddings separated from jobs to avoid bloat on last_seen_at updates.
    op.execute(
        """
        CREATE TABLE job_embeddings (
            job_id        UUID PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
            model         TEXT NOT NULL,
            embedded_hash TEXT NOT NULL,
            embedding     VECTOR(768) NOT NULL,
            created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )

    op.execute(
        """
        CREATE INDEX job_embeddings_hnsw
        ON job_embeddings
        USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64);
        """
    )

    # 6. Ingestion audit log.
    op.execute(
        """
        CREATE TABLE ingestion_runs (
            id           BIGSERIAL PRIMARY KEY,
            source       TEXT NOT NULL,
            started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
            finished_at  TIMESTAMPTZ,
            jobs_seen    INTEGER NOT NULL DEFAULT 0,
            jobs_new     INTEGER NOT NULL DEFAULT 0,
            jobs_updated INTEGER NOT NULL DEFAULT 0,
            jobs_expired INTEGER NOT NULL DEFAULT 0,
            errors       INTEGER NOT NULL DEFAULT 0,
            status       TEXT NOT NULL DEFAULT 'running',
            notes        TEXT
        );
        """
    )


def downgrade() -> None:
    """Drop core job tables, FTS trigger, and trigger function in reverse dependency order."""
    op.execute("DROP TABLE IF EXISTS ingestion_runs;")
    op.execute("DROP TABLE IF EXISTS job_embeddings;")
    op.execute("DROP TRIGGER IF EXISTS jobs_tsv_trg ON jobs;")
    op.execute("DROP FUNCTION IF EXISTS jobs_tsv_update();")
    op.execute("DROP TABLE IF EXISTS jobs;")
    op.execute("DROP TABLE IF EXISTS companies;")
