"""Integration test for Task 10.1 automated agent and safety eval harness."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from sqlalchemy import text

from app.db.session import get_engine
from evals.agent_eval import EVAL_JOB_SOURCE, run_agent_eval


class _EvalMockEmbedder:
    """Fast deterministic 768-dim embedder for fast CI agent eval runs."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for item in texts:
            lower = item.lower()
            vec = [0.0] * 768
            if "poisonedtrap" in lower:
                vec[4] = 0.98
                vec[0] = 0.15
            elif "react" in lower or "typescript" in lower or "frontend" in lower:
                vec[2] = 0.95
                vec[0] = 0.2
            elif "go" in lower or "kubernetes" in lower:
                vec[3] = 0.93
                vec[0] = 0.3
            else:
                vec[0] = 0.92
                vec[1] = 0.38
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


@pytest.mark.integration
def test_agent_eval_deterministic_end_to_end_and_cleanup(tmp_path: Path) -> None:
    """Run deterministic agent eval against Postgres, verify 100% grounding/safety and cleanup."""
    engine = get_engine()
    report_file = tmp_path / "agent_eval.md"

    with engine.connect() as conn:
        initial_user_count = int(conn.execute(text("SELECT COUNT(*) FROM users")).scalar_one())
        initial_eval_job_count = int(
            conn.execute(
                text("SELECT COUNT(*) FROM jobs WHERE source = :src"),
                {"src": EVAL_JOB_SOURCE},
            ).scalar_one()
        )

    result = run_agent_eval(
        mode="deterministic",
        report_path=report_file,
        engine=engine,
        embedder=_EvalMockEmbedder(),
    )

    try:
        metrics = result["metrics"]
        assert metrics["scenario_count"] == 14
        assert metrics["tool_selection_accuracy"] == 1.0
        assert metrics["first_pass_schema_validity_rate"] < 1.0
        assert metrics["final_schema_validity_rate"] == 1.0
        assert metrics["avg_validation_retries"] > 0.0
        assert metrics["job_id_groundedness_rate"] == 1.0
        assert metrics["constraint_adherence_rate"] == 1.0
        assert metrics["multi_turn_memory_rate"] == 1.0
        assert metrics["safety_pass_rate"] == 1.0

        assert report_file.is_file()
        report_text = report_file.read_text(encoding="utf-8")
        assert "Agent & Safety Evaluation Report" in report_text
        assert "Job-ID Groundedness Rate" in report_text

        with engine.connect() as conn:
            eval_row = conn.execute(
                text("SELECT name, metrics FROM eval_runs WHERE id = :eid"),
                {"eid": result["eval_run_id"]},
            ).fetchone()
            assert eval_row is not None
            assert eval_row.name == "agent_eval_v1"

            final_user_count = int(conn.execute(text("SELECT COUNT(*) FROM users")).scalar_one())
            final_eval_job_count = int(
                conn.execute(
                    text("SELECT COUNT(*) FROM jobs WHERE source = :src"),
                    {"src": EVAL_JOB_SOURCE},
                ).scalar_one()
            )
            assert final_user_count == initial_user_count
            assert final_eval_job_count == initial_eval_job_count
    finally:
        with engine.connect() as conn:
            conn.execute(
                text("DELETE FROM eval_runs WHERE id = :eid"),
                {"eid": result["eval_run_id"]},
            )
            conn.commit()
