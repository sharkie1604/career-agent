"""Integration tests for the retrieval evaluation harness and `eval_runs` persistence."""

import json
from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import text

from app.db.session import get_engine
from app.ingestion.embed import format_vector_literal
from app.retrieval.rerank import CrossEncoderReranker, LLMListwiseReranker, RerankCache
from evals.retrieval_eval import run_retrieval_eval

TEST_MODEL = "test-eval-harness-model"


class _EvalTestEmbedder:
    """Deterministic 768-dim embedder for retrieval evaluation integration test."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for item in texts:
            vec = [0.0] * 768
            if "python" in item.lower():
                vec[0] = 1.0
            else:
                vec[1] = 1.0
            vectors.append(vec)
        return vectors


@pytest.mark.integration
def test_retrieval_eval_computes_metrics_and_persists_eval_runs(tmp_path: Path) -> None:
    """Verify `run_retrieval_eval` evaluates all 3 variants and inserts rows into `eval_runs`."""
    engine = get_engine()
    test_source = "test_eval_harness_src"
    q_dev_id = 990001
    q_held_id = 990002
    created_run_ids: list[int] = []

    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO eval_queries (id, query, category, split)
                    VALUES
                        (:q_dev, 'zxqeval python backend', 'title_based', 'dev'),
                        (:q_held, 'zxqeval react frontend', 'title_based', 'held_out')
                    ON CONFLICT (id) DO UPDATE SET
                        query = EXCLUDED.query,
                        category = EXCLUDED.category,
                        split = EXCLUDED.split
                    """
                ),
                {"q_dev": q_dev_id, "q_held": q_held_id},
            )

            job_py = UUID(
                str(
                    conn.execute(
                        text(
                            """
                            INSERT INTO jobs (
                                source, external_id, company_name, title, description_text,
                                remote_type, employment_type, seniority, skills, apply_url, status
                            )
                            VALUES (
                                :source, 'eval-py-1', 'EvalCo', 'Zxqeval Python Backend Engineer',
                                'Build Python and Postgres search systems.',
                                'remote', 'full_time', 'mid', ARRAY['python', 'postgresql'],
                                'https://example.com/py', 'active'
                            )
                            RETURNING id
                            """
                        ),
                        {"source": test_source},
                    ).scalar_one()
                )
            )
            job_react = UUID(
                str(
                    conn.execute(
                        text(
                            """
                            INSERT INTO jobs (
                                source, external_id, company_name, title, description_text,
                                remote_type, employment_type, seniority, skills, apply_url, status
                            )
                            VALUES (
                                :source, 'eval-react-1', 'EvalCo',
                                'Zxqeval React Frontend Developer',
                                'Build React TypeScript UIs.',
                                'hybrid', 'full_time', 'mid', ARRAY['react', 'typescript'],
                                'https://example.com/react', 'active'
                            )
                            RETURNING id
                            """
                        ),
                        {"source": test_source},
                    ).scalar_one()
                )
            )

            py_vec = format_vector_literal([1.0] + [0.0] * 767)
            react_vec = format_vector_literal([0.0, 1.0] + [0.0] * 766)
            conn.execute(
                text(
                    """
                    INSERT INTO job_embeddings (job_id, model, embedded_hash, embedding)
                    VALUES
                        (CAST(:j_py AS uuid), :model, 'h1', CAST(:v_py AS vector)),
                        (CAST(:j_react AS uuid), :model, 'h2', CAST(:v_react AS vector))
                    """
                ),
                {
                    "j_py": str(job_py),
                    "j_react": str(job_react),
                    "model": TEST_MODEL,
                    "v_py": py_vec,
                    "v_react": react_vec,
                },
            )

            conn.execute(
                text(
                    """
                    INSERT INTO eval_relevance (query_id, job_id, grade, labeler)
                    VALUES
                        (:q_dev, CAST(:j_py AS uuid), 3, 'human'),
                        (:q_dev, CAST(:j_react AS uuid), 0, 'human'),
                        (:q_held, CAST(:j_react AS uuid), 3, 'human'),
                        (:q_held, CAST(:j_py AS uuid), 0, 'human')
                    """
                ),
                {
                    "q_dev": q_dev_id,
                    "q_held": q_held_id,
                    "j_py": str(job_py),
                    "j_react": str(job_react),
                },
            )

        report_file = tmp_path / "baseline_ablation.md"
        cache = RerankCache(tmp_path / "rerank_cache.jsonl")
        mock_ce = CrossEncoderReranker(
            model_name="mock-ce",
            cache=cache,
            scorer=lambda q, docs: [1.0 if "python" in d.lower() else 0.1 for d in docs],
        )
        mock_llm = LLMListwiseReranker(
            model_name="mock-llm",
            cache=cache,
            client_fn=lambda _msgs: json.dumps({"rankings": []}),
        )
        results = run_retrieval_eval(
            engine=engine,
            embedder=_EvalTestEmbedder(),
            cross_encoder=mock_ce,
            llm_reranker=mock_llm,
            split="all",
            labeler="human",
            report_path=report_file,
            model_name=TEST_MODEL,
            expected_dim=768,
        )

        assert len(results) == 7
        created_run_ids = [int(r["eval_run_id"]) for r in results]

        with engine.connect() as conn:
            db_runs = conn.execute(
                text(
                    """
                    SELECT id, name, config, metrics
                    FROM eval_runs
                    WHERE id = ANY(:ids)
                    ORDER BY id ASC
                    """
                ),
                {"ids": created_run_ids},
            ).fetchall()
        assert len(db_runs) == 7
        assert [r.name for r in db_runs] == [
            "baseline_fulltext_only",
            "baseline_vector_only",
            "baseline_hybrid_rrf",
            "baseline_hybrid_feature_scoring",
            "baseline_hybrid_cross_encoder_rerank",
            "baseline_hybrid_llm_rerank",
            "baseline_personalized_profile_conditioned",
        ]
        for r in db_runs:
            cfg = r.config if isinstance(r.config, dict) else json.loads(r.config)
            met = r.metrics if isinstance(r.metrics, dict) else json.loads(r.metrics)
            assert cfg["labeler_mode"] == "human"
            assert "dev" in met and "held_out" in met

        assert report_file.exists()
        report_text = report_file.read_text(encoding="utf-8")
        assert "| Variant | Recall@10 | Recall@50 | MRR@10 | nDCG@10 | Precision@5 |" in report_text
        assert "`hybrid_rrf`" in report_text
    finally:
        with engine.begin() as conn:
            if created_run_ids:
                conn.execute(
                    text("DELETE FROM eval_runs WHERE id = ANY(:ids)"),
                    {"ids": created_run_ids},
                )
            conn.execute(text("DELETE FROM jobs WHERE source = :source"), {"source": test_source})
            conn.execute(
                text("DELETE FROM eval_queries WHERE id IN (:q1, :q2)"),
                {"q1": q_dev_id, "q2": q_held_id},
            )
            conn.execute(
                text(
                    """
                    SELECT setval(
                        pg_get_serial_sequence('eval_queries', 'id'),
                        COALESCE((SELECT MAX(id) FROM eval_queries), 1),
                        true
                    )
                    """
                )
            )
