"""Integration tests for Phase 8.2 auth, profile, job detail, and interaction endpoints."""

from collections.abc import Generator
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Connection, text
from sqlalchemy.orm import Session

from app.api.deps import get_embedder
from app.db.session import get_db, get_engine
from app.main import create_app
from app.retrieval.scoring import get_user_ranking_context


class _ProfileMockEmbedder:
    """Deterministic 768-dim embedder double for profile update integration tests."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for item in texts:
            vec = [0.0] * 768
            vec[0] = 1.0
            vec[1] = float((len(item) % 29) + 1) * 0.01
            vectors.append(vec)
        return vectors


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


@pytest.fixture
def client(db_conn: Connection) -> TestClient:
    """FastAPI TestClient backed by the rolled-back test transaction and mock embedder."""
    app = create_app()

    def _override_db() -> Generator[Session, None, None]:
        session = Session(bind=db_conn)
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_embedder] = lambda: _ProfileMockEmbedder()
    return TestClient(app)


def _insert_job(conn: Connection, *, external_id: str, title: str, status: str = "active") -> UUID:
    row = conn.execute(
        text(
            """
            INSERT INTO jobs (
                source, external_id, company_name, title, description_text,
                location_raw, city, country, remote_type, employment_type,
                seniority, skills, apply_url, status
            )
            VALUES (
                'test_api_u8', :external_id, 'ApiTestCo', :title,
                'Build distributed Python APIs.', 'Bengaluru, India', 'Bengaluru', 'India',
                'hybrid', 'full_time', 'mid', ARRAY['Python', 'PostgreSQL'],
                'https://example.com/apply', :status
            )
            RETURNING id
            """
        ),
        {"external_id": external_id, "title": title, "status": status},
    ).fetchone()
    assert row is not None
    return UUID(str(row[0]))


@pytest.mark.integration
def test_auth_anonymous_me_and_delete_cascade(client: TestClient, db_conn: Connection) -> None:
    """Verify anonymous auth -> /me -> 401 checks -> DELETE /me cascade and 401 afterward."""
    assert client.get("/me").status_code == 401
    assert client.get("/me", headers={"Authorization": "Bearer bad.jwt.token"}).status_code == 401

    auth_resp = client.post("/auth/anonymous")
    assert auth_resp.status_code == 201
    auth_body = auth_resp.json()
    assert auth_body["token_type"] == "bearer"
    assert auth_body["is_anonymous"] is True
    user_id = auth_body["user_id"]
    headers = {"Authorization": f"Bearer {auth_body['access_token']}"}

    me_resp = client.get("/me", headers=headers)
    assert me_resp.status_code == 200
    assert me_resp.json()["id"] == user_id
    assert me_resp.json()["is_anonymous"] is True

    # Log a job interaction before deleting user to test cascade.
    job_id = _insert_job(db_conn, external_id="u8-del-job", title="Backend Engineer")
    inter_resp = client.post(
        f"/jobs/{job_id}/interactions",
        headers=headers,
        json={"event": "saved", "rank_position": 1},
    )
    assert inter_resp.status_code == 201

    del_resp = client.delete("/me", headers=headers)
    assert del_resp.status_code == 204

    assert (
        db_conn.execute(
            text("SELECT count(*) FROM profiles WHERE user_id = CAST(:uid AS uuid)"),
            {"uid": user_id},
        ).scalar_one()
        == 0
    )
    assert (
        db_conn.execute(
            text("SELECT count(*) FROM job_interactions WHERE user_id = CAST(:uid AS uuid)"),
            {"uid": user_id},
        ).scalar_one()
        == 0
    )
    assert client.get("/me", headers=headers).status_code == 401


@pytest.mark.integration
def test_profile_get_put_recomputes_and_clears_embedding(
    client: TestClient,
    db_conn: Connection,
) -> None:
    """Verify `PUT /profile` bumps version, computes 768-dim embedding, and clears when empty."""
    auth_body = client.post("/auth/anonymous").json()
    user_id = auth_body["user_id"]
    headers = {"Authorization": f"Bearer {auth_body['access_token']}"}

    initial = client.get("/profile", headers=headers)
    assert initial.status_code == 200
    assert initial.json()["version"] == 1
    assert initial.json()["has_profile_embedding"] is False

    updated = client.put(
        "/profile",
        headers=headers,
        json={
            "headline": "Backend Python & Search Engineer",
            "skills": ["Python", "FastAPI", "PostgreSQL"],
            "target_roles": ["Backend Engineer"],
            "preferred_locations": ["Bengaluru"],
            "remote_preference": "hybrid_ok",
            "seniority": "junior",
        },
    )
    assert updated.status_code == 200
    body = updated.json()
    assert body["version"] == 2
    assert body["has_profile_embedding"] is True
    assert body["skills"] == ["Python", "FastAPI", "PostgreSQL"]

    dim = db_conn.execute(
        text(
            "SELECT vector_dims(profile_embedding) FROM profiles WHERE user_id = CAST(:uid AS uuid)"
        ),
        {"uid": user_id},
    ).scalar_one()
    assert dim == 768

    # Clearing all meaningful fields must set profile_embedding = NULL.
    cleared = client.put(
        "/profile",
        headers=headers,
        json={
            "headline": None,
            "summary": None,
            "skills": [],
            "target_roles": [],
            "preferred_locations": [],
            "remote_preference": None,
            "employment_types": [],
            "seniority": None,
            "resume_text": None,
        },
    )
    assert cleared.status_code == 200
    assert cleared.json()["version"] == 3
    assert cleared.json()["has_profile_embedding"] is False


@pytest.mark.integration
def test_jobs_saved_detail_interactions_and_ranking_context(
    client: TestClient,
    db_conn: Connection,
) -> None:
    """Verify `/jobs/saved` route precedence, interactions, 404s, and `get_user_ranking_context`."""
    auth_body = client.post("/auth/anonymous").json()
    user_id = UUID(auth_body["user_id"])
    headers = {"Authorization": f"Bearer {auth_body['access_token']}"}

    client.put(
        "/profile",
        headers=headers,
        json={
            "skills": ["Python", "PostgreSQL"],
            "preferred_locations": ["Bengaluru"],
            "remote_preference": "remote_only",
            "seniority": "mid",
        },
    )

    job_saved = _insert_job(db_conn, external_id="u8-saved-1", title="Saved Backend Role")
    job_dismissed = _insert_job(db_conn, external_id="u8-dism-1", title="Dismissed Role")

    # Save both jobs, then dismiss the second -> only job_saved should remain in GET /jobs/saved.
    assert (
        client.post(
            f"/jobs/{job_saved}/interactions",
            headers=headers,
            json={"event": "saved", "rank_position": 1},
        ).status_code
        == 201
    )
    assert (
        client.post(
            f"/jobs/{job_dismissed}/interactions",
            headers=headers,
            json={"event": "saved", "rank_position": 2},
        ).status_code
        == 201
    )
    assert (
        client.post(
            f"/jobs/{job_dismissed}/interactions",
            headers=headers,
            json={"event": "dismissed", "rank_position": 2},
        ).status_code
        == 201
    )

    saved_resp = client.get("/jobs/saved", headers=headers)
    assert saved_resp.status_code == 200
    saved_ids = [item["id"] for item in saved_resp.json()["items"]]
    assert saved_ids == [str(job_saved)]

    detail_resp = client.get(f"/jobs/{job_saved}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["title"] == "Saved Backend Role"

    assert client.get(f"/jobs/{uuid4()}").status_code == 404
    assert (
        client.post(
            f"/jobs/{uuid4()}/interactions",
            headers=headers,
            json={"event": "clicked"},
        ).status_code
        == 404
    )

    ctx = get_user_ranking_context(db_conn, user_id)
    assert ctx.profile_embedding is not None
    assert len(ctx.profile_embedding) == 768
    assert ctx.profile_skills == ["Python", "PostgreSQL"]
    assert ctx.preferred_locations == ["Bengaluru"]
    assert ctx.remote_preference == "remote"
    assert ctx.target_seniority == "mid"
    assert job_dismissed in ctx.dismissed_job_ids
    assert job_saved not in ctx.dismissed_job_ids
