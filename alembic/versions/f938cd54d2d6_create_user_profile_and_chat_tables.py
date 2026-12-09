"""create user profile and chat tables

Revision ID: f938cd54d2d6
Revises: 24fd554148ef
Create Date: 2026-12-09 14:14:12.841923

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "f938cd54d2d6"
down_revision: str | Sequence[str] | None = "24fd554148ef"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create users, profiles, conversations, messages, tool_calls, interactions, and feedback."""
    # 1. Users (anonymous session or authenticated account).
    op.execute(
        """
        CREATE TABLE users (
            id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            email          TEXT UNIQUE,
            display_name   TEXT,
            is_anonymous   BOOLEAN NOT NULL DEFAULT TRUE,
            created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
            last_active_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )

    # 2. User profiles (1:1 with users, sharing server-side 768-dim embedding space).
    op.execute(
        """
        CREATE TABLE profiles (
            user_id             UUID PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
            headline            TEXT,
            summary             TEXT,
            skills              TEXT[] NOT NULL DEFAULT '{}',
            years_experience    NUMERIC(4,1),
            education           JSONB NOT NULL DEFAULT '[]',
            experience          JSONB NOT NULL DEFAULT '[]',
            target_roles        TEXT[] NOT NULL DEFAULT '{}',
            preferred_locations TEXT[] NOT NULL DEFAULT '{}',
            remote_preference   TEXT
                CHECK (remote_preference IN ('remote_only', 'hybrid_ok', 'onsite_ok', 'any')),
            employment_types    TEXT[] NOT NULL DEFAULT '{}',
            seniority           TEXT,
            resume_text         TEXT,
            profile_embedding   VECTOR(768),
            version             INTEGER NOT NULL DEFAULT 1,
            updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )

    # 3. Chat conversations belonging to a user.
    op.execute(
        """
        CREATE TABLE conversations (
            id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            user_id    UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            title      TEXT,
            summary    TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )
    op.execute(
        "CREATE INDEX conversations_user_idx ON conversations (user_id, updated_at DESC);"
    )

    # 4. Individual conversation turns with model, prompt version, and token telemetry.
    op.execute(
        """
        CREATE TABLE messages (
            id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role            TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool', 'system')),
            content         TEXT,
            structured      JSONB,
            model           TEXT,
            prompt_version  TEXT,
            input_tokens    INTEGER,
            output_tokens   INTEGER,
            latency_ms      INTEGER,
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )
    op.execute("CREATE INDEX messages_conv_idx ON messages (conversation_id, created_at);")

    # 5. Normalized tool call audit log per assistant/tool message.
    op.execute(
        """
        CREATE TABLE tool_calls (
            id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            message_id UUID NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
            tool_name  TEXT NOT NULL,
            arguments  JSONB NOT NULL,
            result     JSONB,
            error      TEXT,
            latency_ms INTEGER,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )
    op.execute("CREATE INDEX tool_calls_message_idx ON tool_calls (message_id, created_at);")

    # 6. User job interactions capturing position bias (`rank_position`) and attribution.
    op.execute(
        """
        CREATE TABLE job_interactions (
            id              BIGSERIAL PRIMARY KEY,
            user_id         UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            job_id          UUID NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
            search_query_id UUID REFERENCES search_queries(id) ON DELETE SET NULL,
            event           TEXT NOT NULL CHECK (
                event IN (
                    'shown', 'clicked', 'saved', 'dismissed',
                    'applied', 'thumb_up', 'thumb_down'
                )
            ),
            rank_position   INTEGER,
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )
    op.execute(
        "CREATE INDEX job_interactions_user_idx ON job_interactions (user_id, created_at DESC);"
    )
    op.execute(
        """
        CREATE INDEX job_interactions_user_job_event_idx
        ON job_interactions (user_id, job_id, event);
        """
    )

    # 7. Per-message user feedback ratings (-1 or +1).
    op.execute(
        """
        CREATE TABLE message_feedback (
            message_id UUID PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
            rating     SMALLINT NOT NULL CHECK (rating IN (-1, 1)),
            comment    TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )

    # 8. Attach deferred FKs on search_queries while preserving aggregate analytics on user delete.
    op.execute(
        """
        ALTER TABLE search_queries
            ADD CONSTRAINT search_queries_user_id_fkey
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL;
        """
    )
    op.execute(
        """
        ALTER TABLE search_queries
            ADD CONSTRAINT search_queries_conversation_id_fkey
            FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE SET NULL;
        """
    )


def downgrade() -> None:
    """Remove search_queries FKs and drop user/profile/chat tables in reverse order."""
    op.execute(
        "ALTER TABLE search_queries DROP CONSTRAINT IF EXISTS search_queries_conversation_id_fkey;"
    )
    op.execute(
        "ALTER TABLE search_queries DROP CONSTRAINT IF EXISTS search_queries_user_id_fkey;"
    )
    op.execute("DROP TABLE IF EXISTS message_feedback;")
    op.execute("DROP TABLE IF EXISTS job_interactions;")
    op.execute("DROP TABLE IF EXISTS tool_calls;")
    op.execute("DROP TABLE IF EXISTS messages;")
    op.execute("DROP TABLE IF EXISTS conversations;")
    op.execute("DROP TABLE IF EXISTS profiles;")
    op.execute("DROP TABLE IF EXISTS users;")
