"""Integration tests for Task 8.1 user, profile, chat, tool_calls, and feedback schema."""

from collections.abc import Generator

import pytest
from sqlalchemy import Connection, text
from sqlalchemy.exc import IntegrityError

from app.db.session import get_engine
from app.ingestion.embed import format_vector_literal
from app.models.user import (
    ConversationRecord,
    JobInteractionRecord,
    MessageFeedbackRecord,
    MessageRecord,
    ProfileRecord,
    ToolCallRecord,
    UserRecord,
)


@pytest.fixture
def db_conn() -> Generator[Connection, None, None]:
    """Provide a database connection wrapped in a transaction that always rolls back."""
    engine = get_engine()
    with engine.connect() as conn:
        trans = conn.begin()
        try:
            yield conn
        finally:
            trans.rollback()


@pytest.mark.integration
def test_user_chat_tables_and_check_constraints_exist(db_conn: Connection) -> None:
    """Verify all 7 tables exist and enforce CHECK constraints on enum-like columns."""
    expected_tables = {
        "users",
        "profiles",
        "conversations",
        "messages",
        "tool_calls",
        "job_interactions",
        "message_feedback",
    }
    tables = {
        str(r[0])
        for r in db_conn.execute(
            text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        ).fetchall()
    }
    assert expected_tables <= tables

    user_id = db_conn.execute(
        text(
            "INSERT INTO users (email, display_name) "
            "VALUES ('chk@example.com', 'Chk') RETURNING id"
        )
    ).scalar_one()

    # Invalid remote_preference on profiles
    with pytest.raises(IntegrityError):
        with db_conn.begin_nested():
            db_conn.execute(
                text(
                    "INSERT INTO profiles (user_id, remote_preference) "
                    "VALUES (CAST(:uid AS uuid), 'full_remote')"
                ),
                {"uid": str(user_id)},
            )

    conv_id = db_conn.execute(
        text(
            "INSERT INTO conversations (user_id, title) "
            "VALUES (CAST(:uid AS uuid), 'Search') RETURNING id"
        ),
        {"uid": str(user_id)},
    ).scalar_one()

    # Invalid role on messages
    with pytest.raises(IntegrityError):
        with db_conn.begin_nested():
            db_conn.execute(
                text(
                    "INSERT INTO messages (conversation_id, role, content) "
                    "VALUES (CAST(:cid AS uuid), 'moderator', 'hi')"
                ),
                {"cid": str(conv_id)},
            )

    msg_id = db_conn.execute(
        text(
            "INSERT INTO messages (conversation_id, role, content) "
            "VALUES (CAST(:cid AS uuid), 'assistant', 'Found roles') RETURNING id"
        ),
        {"cid": str(conv_id)},
    ).scalar_one()

    # Invalid rating on message_feedback
    with pytest.raises(IntegrityError):
        with db_conn.begin_nested():
            db_conn.execute(
                text(
                    "INSERT INTO message_feedback (message_id, rating) "
                    "VALUES (CAST(:mid AS uuid), 5)"
                ),
                {"mid": str(msg_id)},
            )

    job_id = db_conn.execute(
        text(
            "INSERT INTO jobs (source, external_id, company_name, title, description_text) "
            "VALUES ('test_u8_src', 'u8-chk-1', 'TestCo', 'Engineer', 'Build APIs') RETURNING id"
        )
    ).scalar_one()

    # Invalid event on job_interactions
    with pytest.raises(IntegrityError):
        with db_conn.begin_nested():
            db_conn.execute(
                text(
                    "INSERT INTO job_interactions (user_id, job_id, event) "
                    "VALUES (CAST(:uid AS uuid), CAST(:jid AS uuid), 'bookmarked')"
                ),
                {"uid": str(user_id), "jid": str(job_id)},
            )


@pytest.mark.integration
def test_profile_embedding_cosine_distance_against_job_embeddings(db_conn: Connection) -> None:
    """Verify `profiles.profile_embedding` accepts 768-dim VECTOR and computes `<=>` distance."""
    user_id = db_conn.execute(
        text("INSERT INTO users (is_anonymous) VALUES (TRUE) RETURNING id")
    ).scalar_one()

    prof_vec = format_vector_literal([1.0, 0.0] + [0.0] * 766)
    db_conn.execute(
        text(
            """
            INSERT INTO profiles (
                user_id, headline, skills, remote_preference, profile_embedding
            )
            VALUES (
                CAST(:uid AS uuid),
                'Backend Python Engineer',
                ARRAY['Python', 'PostgreSQL'],
                'hybrid_ok',
                CAST(:vec AS vector)
            )
            """
        ),
        {"uid": str(user_id), "vec": prof_vec},
    )

    job_id = db_conn.execute(
        text(
            """
            INSERT INTO jobs (source, external_id, company_name, title, description_text)
            VALUES ('test_u8_src', 'u8-vec-1', 'VecCo', 'Backend Eng', 'Postgres + Python')
            RETURNING id
            """
        )
    ).scalar_one()
    job_vec = format_vector_literal([0.8, 0.6] + [0.0] * 766)
    db_conn.execute(
        text(
            """
            INSERT INTO job_embeddings (job_id, model, embedded_hash, embedding)
            VALUES (CAST(:jid AS uuid), 'BAAI/bge-base-en-v1.5', 'h1', CAST(:vec AS vector))
            """
        ),
        {"jid": str(job_id), "vec": job_vec},
    )

    cosine_sim = db_conn.execute(
        text(
            """
            SELECT 1.0 - (p.profile_embedding <=> je.embedding) AS cos_sim
            FROM profiles p
            CROSS JOIN job_embeddings je
            WHERE p.user_id = CAST(:uid AS uuid)
              AND je.job_id = CAST(:jid AS uuid)
            """
        ),
        {"uid": str(user_id), "jid": str(job_id)},
    ).scalar_one()
    assert cosine_sim == pytest.approx(0.8, abs=1e-5)


@pytest.mark.integration
def test_delete_user_cascades_private_data_and_nulls_search_queries(db_conn: Connection) -> None:
    """Verify `DELETE FROM users` cascades to user/chat tables and SET NULLs search_queries."""
    user_row = db_conn.execute(
        text(
            """
            INSERT INTO users (email, display_name, is_anonymous)
            VALUES ('erase@example.com', 'Erase Me', FALSE)
            RETURNING id, email, display_name, is_anonymous, created_at, last_active_at
            """
        )
    ).fetchone()
    assert user_row is not None
    user_model = UserRecord.model_validate(user_row)
    uid = str(user_model.id)

    prof_row = db_conn.execute(
        text(
            """
            INSERT INTO profiles (user_id, headline, skills, remote_preference)
            VALUES (CAST(:uid AS uuid), 'SWE', ARRAY['Python'], 'remote_only')
            RETURNING user_id, headline, summary, skills, years_experience,
                      education, experience, target_roles, preferred_locations,
                      remote_preference, employment_types, seniority, resume_text,
                      version, updated_at
            """
        ),
        {"uid": uid},
    ).fetchone()
    assert prof_row is not None
    ProfileRecord.model_validate(prof_row)

    conv_row = db_conn.execute(
        text(
            """
            INSERT INTO conversations (user_id, title)
            VALUES (CAST(:uid AS uuid), 'Remote Python Search')
            RETURNING id, user_id, title, summary, created_at, updated_at
            """
        ),
        {"uid": uid},
    ).fetchone()
    assert conv_row is not None
    conv_model = ConversationRecord.model_validate(conv_row)
    cid = str(conv_model.id)

    msg_row = db_conn.execute(
        text(
            """
            INSERT INTO messages (
                conversation_id, role, content, structured, model,
                prompt_version, input_tokens, output_tokens, latency_ms
            )
            VALUES (
                CAST(:cid AS uuid), 'assistant', 'Here are 2 roles.',
                '{"cards": 2}'::jsonb, 'gpt-4o-mini', 'v1', 120, 45, 350
            )
            RETURNING id, conversation_id, role, content, structured, model,
                      prompt_version, input_tokens, output_tokens, latency_ms, created_at
            """
        ),
        {"cid": cid},
    ).fetchone()
    assert msg_row is not None
    msg_model = MessageRecord.model_validate(msg_row)
    mid = str(msg_model.id)

    tc_row = db_conn.execute(
        text(
            """
            INSERT INTO tool_calls (message_id, tool_name, arguments, result, latency_ms)
            VALUES (
                CAST(:mid AS uuid), 'search_jobs',
                '{"query": "python"}'::jsonb, '{"count": 2}'::jsonb, 88
            )
            RETURNING id, message_id, tool_name, arguments, result, error, latency_ms, created_at
            """
        ),
        {"mid": mid},
    ).fetchone()
    assert tc_row is not None
    ToolCallRecord.model_validate(tc_row)

    fb_row = db_conn.execute(
        text(
            """
            INSERT INTO message_feedback (message_id, rating, comment)
            VALUES (CAST(:mid AS uuid), 1, 'Great matches')
            RETURNING message_id, rating, comment, created_at
            """
        ),
        {"mid": mid},
    ).fetchone()
    assert fb_row is not None
    MessageFeedbackRecord.model_validate(fb_row)

    sq_id = db_conn.execute(
        text(
            """
            INSERT INTO search_queries (user_id, conversation_id, raw_query, latency_ms)
            VALUES (CAST(:uid AS uuid), CAST(:cid AS uuid), 'python backend', 90)
            RETURNING id
            """
        ),
        {"uid": uid, "cid": cid},
    ).scalar_one()

    job_id = db_conn.execute(
        text(
            "INSERT INTO jobs (source, external_id, company_name, title, description_text) "
            "VALUES ('test_u8_src', 'u8-del-1', 'DelCo', 'Python Eng', 'APIs') RETURNING id"
        )
    ).scalar_one()

    inter_row = db_conn.execute(
        text(
            """
            INSERT INTO job_interactions (user_id, job_id, search_query_id, event, rank_position)
            VALUES (CAST(:uid AS uuid), CAST(:jid AS uuid), CAST(:sqid AS uuid), 'saved', 1)
            RETURNING id, user_id, job_id, search_query_id, event, rank_position, created_at
            """
        ),
        {"uid": uid, "jid": str(job_id), "sqid": str(sq_id)},
    ).fetchone()
    assert inter_row is not None
    JobInteractionRecord.model_validate(inter_row)

    # Delete user (right-to-erasure)
    db_conn.execute(text("DELETE FROM users WHERE id = CAST(:uid AS uuid)"), {"uid": uid})

    # All user-owned rows must be gone via CASCADE
    for table, col in (
        ("profiles", "user_id"),
        ("conversations", "user_id"),
        ("messages", "id"),
        ("tool_calls", "message_id"),
        ("message_feedback", "message_id"),
        ("job_interactions", "user_id"),
    ):
        target_val = uid if col == "user_id" else mid
        cnt = db_conn.execute(
            text(f"SELECT count(*) FROM {table} WHERE {col} = CAST(:val AS uuid)"),
            {"val": target_val},
        ).scalar_one()
        assert cnt == 0, f"Expected 0 rows in {table} after user delete"

    # search_queries row remains intact with user_id & conversation_id nulled
    sq_after = db_conn.execute(
        text(
            "SELECT raw_query, user_id, conversation_id "
            "FROM search_queries WHERE id = CAST(:sqid AS uuid)"
        ),
        {"sqid": str(sq_id)},
    ).fetchone()
    assert sq_after is not None
    assert sq_after.raw_query == "python backend"
    assert sq_after.user_id is None
    assert sq_after.conversation_id is None
