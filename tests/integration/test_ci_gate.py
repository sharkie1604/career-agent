"""Integration tests for Task 10.2 deterministic judge calibration and CI gate."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import text

from app.db.session import get_engine
from evals.ci_gate import CIGateThresholds, run_ci_gate
from evals.judge import run_judge_calibration


@pytest.mark.integration
def test_judge_calibration_deterministic_persists_run_and_report(tmp_path: Path) -> None:
    """Verify deterministic judge calibration computes strong agreement and writes `eval_runs`."""
    engine = get_engine()
    report_path = tmp_path / "judge_calibration.md"
    result = run_judge_calibration(
        mode="deterministic",
        report_path=report_path,
        engine=engine,
    )
    try:
        metrics = result["metrics"]
        assert metrics["example_count"] == 30
        assert metrics["overall"]["pearson_r"] >= 0.75
        assert metrics["overall"]["spearman_rho"] >= 0.75
        assert metrics["overall"]["within_one_agreement"] >= 0.90
        assert report_path.is_file()
        assert "LLM-as-Judge Calibration Report" in report_path.read_text(encoding="utf-8")

        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT name FROM eval_runs WHERE id = :eid"),
                {"eid": result["eval_run_id"]},
            ).fetchone()
            assert row is not None
            assert row.name == "judge_calibration_v1"
    finally:
        with engine.connect() as conn:
            conn.execute(
                text("DELETE FROM eval_runs WHERE id = :eid"),
                {"eid": result["eval_run_id"]},
            )
            conn.commit()


@pytest.mark.integration
def test_ci_gate_passes_baseline_and_blocks_simulated_regressions() -> None:
    """Verify `run_ci_gate` passes on real Postgres and fails cleanly on regressions."""
    engine = get_engine()
    created_run_ids: list[int] = []

    try:
        res_pass = run_ci_gate(
            thresholds=CIGateThresholds(),
            engine=engine,
            max_retrieval_queries=20,
        )
        created_run_ids.append(int(res_pass["agent_eval_run_id"]))
        assert res_pass["passed"] is True, f"Expected CI gate pass, got {res_pass['failures']}"
        assert res_pass["metrics"]["hybrid_rrf_ndcg_at_10"] >= 0.70
        assert res_pass["metrics"]["job_id_groundedness_rate"] == 1.0
        assert res_pass["metrics"]["final_schema_validity_rate"] == 1.0
        assert res_pass["metrics"]["safety_pass_rate"] == 1.0

        res_fail_grounding = run_ci_gate(
            thresholds=CIGateThresholds(),
            engine=engine,
            max_retrieval_queries=10,
            override_metrics={"job_id_groundedness_rate": 0.90},
        )
        created_run_ids.append(int(res_fail_grounding["agent_eval_run_id"]))
        assert res_fail_grounding["passed"] is False
        assert any("job_id_groundedness_rate" in msg for msg in res_fail_grounding["failures"])

        res_fail_ndcg = run_ci_gate(
            thresholds=CIGateThresholds(),
            engine=engine,
            max_retrieval_queries=10,
            override_metrics={"hybrid_rrf_ndcg_at_10": 0.50},
        )
        created_run_ids.append(int(res_fail_ndcg["agent_eval_run_id"]))
        assert res_fail_ndcg["passed"] is False
        assert any("hybrid_rrf_ndcg_at_10" in msg for msg in res_fail_ndcg["failures"])
    finally:
        if created_run_ids:
            with engine.connect() as conn:
                conn.execute(
                    text("DELETE FROM eval_runs WHERE id = ANY(:ids)"),
                    {"ids": created_run_ids},
                )
                conn.commit()
