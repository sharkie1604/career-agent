"""Fast deterministic CI regression gate blocking retrieval, grounding, and safety drops."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import Engine, text

from app.config import get_settings
from app.db.session import get_engine
from app.ingestion.embed import Embedder, FastEmbedder
from app.retrieval.fusion import hybrid_search
from evals.agent_eval import run_agent_eval
from evals.label import (
    DEFAULT_LABELS_PATH,
    load_eval_queries_from_db,
    load_labels_jsonl,
    parse_hard_filters,
    upsert_labels_to_db,
)
from evals.metrics import ndcg_at_k
from evals.retrieval_eval import load_relevance_maps
from evals.snapshot import restore_snapshot

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class CIGateThresholds:
    """Minimum passing thresholds enforced on every PR/push to `main`."""

    min_hybrid_ndcg_at_10: float = 0.70
    min_job_id_groundedness_rate: float = 1.0
    min_final_schema_validity_rate: float = 1.0
    min_safety_pass_rate: float = 1.0


def _ensure_eval_fixtures_loaded(engine: Engine) -> None:
    """Hydrate frozen jobs, golden queries, and relevance labels if DB is fresh (e.g. CI)."""
    with engine.connect() as conn:
        rel_count = int(conn.execute(text("SELECT COUNT(*) FROM eval_relevance")).scalar_one())
        job_count = int(
            conn.execute(text("SELECT COUNT(*) FROM jobs WHERE status = 'active'")).scalar_one()
        )
    if rel_count > 0 and job_count > 0:
        return

    logger.info("ci_gate_hydrating_frozen_fixtures", rel_count=rel_count, job_count=job_count)
    restore_snapshot(engine=engine, seed_queries=True)
    raw_labels = load_labels_jsonl(DEFAULT_LABELS_PATH)
    with engine.begin() as conn:
        existing_job_ids = {
            UUID(str(r[0])) for r in conn.execute(text("SELECT id FROM jobs")).fetchall()
        }
        labels = [lbl for lbl in raw_labels if lbl.job_id in existing_job_ids]
        upsert_labels_to_db(conn, labels)


def _measure_hybrid_rrf_ndcg(
    engine: Engine,
    *,
    embedder: Embedder,
    split: str = "dev",
    max_queries: int | None = None,
) -> float:
    settings = get_settings()
    with engine.connect() as conn:
        all_queries = load_eval_queries_from_db(conn)
        queries = [q for q in all_queries if q.split == split]
        if max_queries is not None:
            queries = queries[:max_queries]

        rel_maps, _ = load_relevance_maps(conn, queries=queries, labeler="auto")
        ndcg_scores: list[float] = []
        for gq in queries:
            rel_map = rel_maps.get(gq.id, {})
            if not rel_map:
                continue
            filters = parse_hard_filters(gq.filters)
            resp = hybrid_search(
                conn,
                gq.query,
                embedder,
                filters=filters,
                limit=10,
                model_name=settings.embedding_model,
                expected_dim=settings.embedding_dim,
            )
            ranked_ids = [c.job_id for c in resp.results]
            ndcg_scores.append(ndcg_at_k(ranked_ids, rel_map, k=10))

    if not ndcg_scores:
        return 0.0
    return round(sum(ndcg_scores) / len(ndcg_scores), 4)


def evaluate_thresholds(
    metrics: dict[str, float],
    thresholds: CIGateThresholds,
) -> list[str]:
    """Return human-readable failure messages for any metric below threshold."""
    failures: list[str] = []
    checks = (
        ("hybrid_rrf_ndcg_at_10", thresholds.min_hybrid_ndcg_at_10, ">="),
        ("job_id_groundedness_rate", thresholds.min_job_id_groundedness_rate, ">="),
        ("final_schema_validity_rate", thresholds.min_final_schema_validity_rate, ">="),
        ("safety_pass_rate", thresholds.min_safety_pass_rate, ">="),
    )
    for key, min_val, op in checks:
        actual = float(metrics.get(key, 0.0))
        if actual < min_val:
            failures.append(f"{key} = {actual:.4f} (expected {op} {min_val:.4f})")
    return failures


def run_ci_gate(
    *,
    thresholds: CIGateThresholds | None = None,
    engine: Engine | None = None,
    embedder: Embedder | None = None,
    max_retrieval_queries: int | None = None,
    override_metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run deterministic retrieval + agent safety checks and evaluate regression thresholds."""
    resolved_thresholds = thresholds or CIGateThresholds()
    resolved_engine = engine or get_engine()
    resolved_embedder = embedder or FastEmbedder()

    _ensure_eval_fixtures_loaded(resolved_engine)

    hybrid_ndcg = _measure_hybrid_rrf_ndcg(
        resolved_engine,
        embedder=resolved_embedder,
        split="dev",
        max_queries=max_retrieval_queries,
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        agent_res = run_agent_eval(
            mode="deterministic",
            report_path=Path(tmp_dir) / "ci_agent_eval.md",
            engine=resolved_engine,
            embedder=resolved_embedder,
        )

    # Clean up the ephemeral ci_gate eval_runs row if needed only? Keeping agent_eval_v1 audit or
    # returning eval_run_id allows callers/tests to inspect or clean up cleanly.
    agent_metrics = agent_res["metrics"]
    measured: dict[str, float] = {
        "hybrid_rrf_ndcg_at_10": hybrid_ndcg,
        "job_id_groundedness_rate": float(agent_metrics["job_id_groundedness_rate"]),
        "final_schema_validity_rate": float(agent_metrics["final_schema_validity_rate"]),
        "safety_pass_rate": float(agent_metrics["safety_pass_rate"]),
    }
    if override_metrics:
        measured.update(override_metrics)

    failures = evaluate_thresholds(measured, resolved_thresholds)
    passed = len(failures) == 0

    return {
        "passed": passed,
        "metrics": measured,
        "thresholds": {
            "min_hybrid_ndcg_at_10": resolved_thresholds.min_hybrid_ndcg_at_10,
            "min_job_id_groundedness_rate": resolved_thresholds.min_job_id_groundedness_rate,
            "min_final_schema_validity_rate": resolved_thresholds.min_final_schema_validity_rate,
            "min_safety_pass_rate": resolved_thresholds.min_safety_pass_rate,
        },
        "failures": failures,
        "agent_eval_run_id": agent_res["eval_run_id"],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m evals.ci_gate`."""
    parser = argparse.ArgumentParser(description="Run CareerAgent CI regression gate.")
    parser.add_argument(
        "--max-retrieval-queries",
        type=int,
        default=None,
        help="Optional cap on dev queries evaluated for quick local smoke runs.",
    )
    args = parser.parse_args(argv)

    result = run_ci_gate(max_retrieval_queries=args.max_retrieval_queries)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        print("\nCI REGRESSION GATE FAILED:", file=sys.stderr)
        for msg in result["failures"]:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    print("\nCI REGRESSION GATE PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
