"""Offline retrieval evaluation harness, `eval_runs` logger, and ablation report writer."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import structlog
from sqlalchemy import Connection, Engine, text

from app.config import get_settings
from app.db.session import get_engine
from app.ingestion.embed import Embedder, FastEmbedder
from app.retrieval.fulltext import search_fulltext
from app.retrieval.fusion import hybrid_search
from app.retrieval.rerank import CrossEncoderReranker, LLMListwiseReranker
from app.retrieval.scoring import RankingContext, personalized_search
from app.retrieval.vector import search_vector_by_text
from evals.label import load_eval_queries_from_db, parse_hard_filters
from evals.metrics import (
    mrr_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
)
from evals.schemas import GOLDEN_CATEGORIES, GoldenQuery

logger = structlog.get_logger(__name__)

DEFAULT_REPORT_PATH = Path("evals/reports/baseline_ablation.md")
VARIANTS: tuple[str, ...] = (
    "fulltext_only",
    "vector_only",
    "hybrid_rrf",
    "hybrid_feature_scoring",
    "hybrid_cross_encoder_rerank",
    "hybrid_llm_rerank",
    "personalized_profile_conditioned",
)
LABELER_PRIORITY: tuple[str, ...] = ("human", "llm", "heuristic")

FETCH_EVAL_RELEVANCE_SQL = text(
    """
    SELECT query_id, job_id::text AS job_id, grade, labeler
    FROM eval_relevance
    """
)

INSERT_EVAL_RUN_SQL = text(
    """
    INSERT INTO eval_runs (name, git_sha, config, metrics, per_query)
    VALUES (
        :name,
        :git_sha,
        CAST(:config_json AS jsonb),
        CAST(:metrics_json AS jsonb),
        CAST(:per_query_json AS jsonb)
    )
    RETURNING id
    """
)


def _get_git_sha() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return proc.stdout.strip() or None
    except Exception:
        return None


def load_relevance_maps(
    conn: Connection,
    *,
    queries: list[GoldenQuery],
    labeler: Literal["auto", "human", "llm", "heuristic"] = "auto",
) -> tuple[dict[int, dict[UUID, int]], dict[str, int]]:
    """Load `eval_relevance` grades per query and track which labelers were selected."""
    rows = conn.execute(FETCH_EVAL_RELEVANCE_SQL).fetchall()
    by_query_labeler: dict[int, dict[str, dict[UUID, int]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in rows:
        by_query_labeler[int(row.query_id)][str(row.labeler)][UUID(str(row.job_id))] = int(
            row.grade
        )

    resolved: dict[int, dict[UUID, int]] = {}
    labeler_counts: dict[str, int] = defaultdict(int)

    for gq in queries:
        per_labeler = by_query_labeler.get(gq.id, {})
        if labeler != "auto":
            rel_map = dict(per_labeler.get(labeler, {}))
            resolved[gq.id] = rel_map
            if rel_map:
                labeler_counts[labeler] += 1
            continue

        chosen: str | None = None
        for cand_labeler in LABELER_PRIORITY:
            if per_labeler.get(cand_labeler):
                chosen = cand_labeler
                break
        if chosen is not None:
            resolved[gq.id] = dict(per_labeler[chosen])
            labeler_counts[chosen] += 1
        else:
            resolved[gq.id] = {}

    return resolved, dict(labeler_counts)


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, float]:
    """Compute mean IR metrics and p50/p95 latency across a slice of query records."""
    if not records:
        return {
            "count": 0.0,
            "recall_10": 0.0,
            "recall_50": 0.0,
            "mrr_10": 0.0,
            "ndcg_10": 0.0,
            "precision_5": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
        }

    n = float(len(records))
    latencies = [float(r["latency_ms"]) for r in records]
    return {
        "count": n,
        "recall_10": round(sum(float(r["recall_10"]) for r in records) / n, 4),
        "recall_50": round(sum(float(r["recall_50"]) for r in records) / n, 4),
        "mrr_10": round(sum(float(r["mrr_10"]) for r in records) / n, 4),
        "ndcg_10": round(sum(float(r["ndcg_10"]) for r in records) / n, 4),
        "precision_5": round(sum(float(r["precision_5"]) for r in records) / n, 4),
        "p50_ms": round(percentile(latencies, 50.0), 2),
        "p95_ms": round(percentile(latencies, 95.0), 2),
    }


def format_profile_embedding_text(profile: dict[str, Any]) -> str:
    """Format a simulated user profile into canonical text for `profile_embedding`."""
    roles = ", ".join(str(r) for r in profile.get("target_roles", []) if r)
    skills = ", ".join(str(s) for s in profile.get("skills", []) if s)
    seniority = str(profile.get("seniority") or "unspecified")
    locs = ", ".join(str(loc) for loc in profile.get("preferred_locations", []) if loc)
    remote = str(profile.get("remote_preference") or "any")
    return (
        f"Target roles: {roles or 'Software Engineer'}\n"
        f"Skills: {skills or 'None'}\n"
        f"Seniority: {seniority}\n"
        f"Preferred locations: {locs or 'Any'} ({remote})"
    )


def build_ranking_context_from_profile(
    profile: dict[str, Any] | None,
    *,
    embedder: Embedder,
    profile_vec_cache: dict[str, list[float]],
) -> RankingContext:
    """Construct `RankingContext` with cached `profile_embedding` from a query profile."""
    if not profile:
        return RankingContext()

    profile_text = format_profile_embedding_text(profile)
    profile_vec = profile_vec_cache.get(profile_text)
    if profile_vec is None:
        profile_vec = embedder.embed_texts([profile_text])[0]
        profile_vec_cache[profile_text] = profile_vec

    return RankingContext(
        profile_embedding=profile_vec,
        profile_skills=[str(s) for s in profile.get("skills", []) if s],
        preferred_locations=[str(loc) for loc in profile.get("preferred_locations", []) if loc],
        remote_preference=(
            str(profile["remote_preference"]) if profile.get("remote_preference") else None
        ),
        target_seniority=str(profile["seniority"]) if profile.get("seniority") else None,
    )


def _run_variant_for_query(
    conn: Connection,
    *,
    variant: str,
    gq: GoldenQuery,
    embedder: Embedder,
    profile_vec_cache: dict[str, list[float]],
    cross_encoder: CrossEncoderReranker | None = None,
    llm_reranker: LLMListwiseReranker | None = None,
    rerank_top_k: int = 25,
    limit: int = 50,
    rrf_k: int = 60,
    model_name: str | None = None,
    expected_dim: int | None = None,
) -> tuple[list[UUID], float]:
    """Execute one retrieval variant for a single query and measure latency in ms."""
    filters = parse_hard_filters(gq.filters)
    t0 = time.perf_counter()

    if variant == "fulltext_only":
        hits = search_fulltext(conn, gq.query, filters=filters, limit=limit)
        ranked_ids = [h.job_id for h in hits]
    elif variant == "vector_only":
        hits = search_vector_by_text(
            conn,
            gq.query,
            embedder,
            filters=filters,
            limit=limit,
            model_name=model_name,
            expected_dim=expected_dim,
        )
        ranked_ids = [h.job_id for h in hits]
    elif variant == "hybrid_rrf":
        resp = hybrid_search(
            conn,
            gq.query,
            embedder,
            filters=filters,
            limit=limit,
            stage_limit=100,
            rrf_k=rrf_k,
            model_name=model_name,
            expected_dim=expected_dim,
        )
        ranked_ids = [h.job_id for h in resp.results]
    elif variant == "hybrid_feature_scoring":
        scored_resp = personalized_search(
            conn,
            gq.query,
            embedder,
            filters=filters,
            context=RankingContext(),
            limit=limit,
            pool_limit=100,
            stage_limit=100,
            rrf_k=rrf_k,
            model_name=model_name,
            expected_dim=expected_dim,
            log_search=False,
        )
        ranked_ids = [h.job_id for h in scored_resp.results]
    elif variant == "hybrid_cross_encoder_rerank":
        if cross_encoder is None:
            raise ValueError("cross_encoder is required for hybrid_cross_encoder_rerank")
        scored_resp = personalized_search(
            conn,
            gq.query,
            embedder,
            filters=filters,
            context=RankingContext(),
            limit=limit,
            pool_limit=100,
            stage_limit=100,
            rrf_k=rrf_k,
            model_name=model_name,
            expected_dim=expected_dim,
            log_search=False,
        )
        reranked = cross_encoder.rerank(
            gq.query,
            scored_resp.results,
            top_k=rerank_top_k,
        )
        ranked_ids = [h.job_id for h in reranked]
    elif variant == "hybrid_llm_rerank":
        if llm_reranker is None:
            raise ValueError("llm_reranker is required for hybrid_llm_rerank")
        scored_resp = personalized_search(
            conn,
            gq.query,
            embedder,
            filters=filters,
            context=RankingContext(),
            limit=limit,
            pool_limit=100,
            stage_limit=100,
            rrf_k=rrf_k,
            model_name=model_name,
            expected_dim=expected_dim,
            log_search=False,
        )
        reranked = llm_reranker.rerank(
            gq.query,
            scored_resp.results,
            top_k=rerank_top_k,
        )
        ranked_ids = [h.job_id for h in reranked]
    elif variant == "personalized_profile_conditioned":
        ctx = build_ranking_context_from_profile(
            gq.profile,
            embedder=embedder,
            profile_vec_cache=profile_vec_cache,
        )
        scored_resp = personalized_search(
            conn,
            gq.query,
            embedder,
            filters=filters,
            context=ctx,
            limit=limit,
            pool_limit=100,
            stage_limit=100,
            rrf_k=rrf_k,
            model_name=model_name,
            expected_dim=expected_dim,
            log_search=False,
        )
        ranked_ids = [h.job_id for h in scored_resp.results]
    else:
        raise ValueError(f"Unsupported retrieval variant: {variant}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ranked_ids, elapsed_ms


def evaluate_variant(
    conn: Connection,
    *,
    variant: str,
    queries: list[GoldenQuery],
    relevance_by_query: dict[int, dict[UUID, int]],
    embedder: Embedder,
    cross_encoder: CrossEncoderReranker | None = None,
    llm_reranker: LLMListwiseReranker | None = None,
    rerank_top_k: int = 25,
    rrf_k: int = 60,
    limit: int = 50,
    model_name: str | None = None,
    expected_dim: int | None = None,
) -> dict[str, Any]:
    """Evaluate a single retrieval variant over `queries` and aggregate metrics."""
    per_query: list[dict[str, Any]] = []
    profile_vec_cache: dict[str, list[float]] = {}

    for gq in queries:
        ranked_ids, latency_ms = _run_variant_for_query(
            conn,
            variant=variant,
            gq=gq,
            embedder=embedder,
            profile_vec_cache=profile_vec_cache,
            cross_encoder=cross_encoder,
            llm_reranker=llm_reranker,
            rerank_top_k=rerank_top_k,
            limit=limit,
            rrf_k=rrf_k,
            model_name=model_name,
            expected_dim=expected_dim,
        )
        rel_map = relevance_by_query.get(gq.id, {})
        per_query.append(
            {
                "query_id": gq.id,
                "query": gq.query,
                "category": gq.category,
                "split": gq.split,
                "result_count": len(ranked_ids),
                "recall_10": round(recall_at_k(ranked_ids, rel_map, 10), 4),
                "recall_50": round(recall_at_k(ranked_ids, rel_map, 50), 4),
                "mrr_10": round(mrr_at_k(ranked_ids, rel_map, 10), 4),
                "ndcg_10": round(ndcg_at_k(ranked_ids, rel_map, 10), 4),
                "precision_5": round(precision_at_k(ranked_ids, rel_map, 5), 4),
                "latency_ms": round(latency_ms, 2),
            }
        )

    dev_records = [r for r in per_query if r["split"] == "dev"]
    held_out_records = [r for r in per_query if r["split"] == "held_out"]

    by_category: dict[str, dict[str, float]] = {}
    for cat in GOLDEN_CATEGORIES:
        cat_records = [r for r in per_query if r["category"] == cat]
        if cat_records:
            by_category[cat] = _aggregate_records(cat_records)

    metrics = {
        "overall": _aggregate_records(per_query),
        "dev": _aggregate_records(dev_records),
        "held_out": _aggregate_records(held_out_records),
        "by_category": by_category,
    }
    return {"variant": variant, "metrics": metrics, "per_query": per_query}


def _format_ablation_table(results: list[dict[str, Any]], split_key: str) -> list[str]:
    lines = [
        (
            "| Variant | Recall@10 | Recall@50 | MRR@10 | nDCG@10 | "
            "Precision@5 | p50 (ms) | p95 (ms) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in results:
        m = item["metrics"][split_key]
        lines.append(
            f"| `{item['variant']}` | "
            f"{m['recall_10']:.4f} | "
            f"{m['recall_50']:.4f} | "
            f"{m['mrr_10']:.4f} | "
            f"{m['ndcg_10']:.4f} | "
            f"{m['precision_5']:.4f} | "
            f"{m['p50_ms']:.2f} | "
            f"{m['p95_ms']:.2f} |"
        )
    return lines


def render_ablation_markdown(
    results: list[dict[str, Any]],
    *,
    git_sha: str | None,
    split_arg: str,
    labeler_arg: str,
    labeler_counts: dict[str, int],
    dev_count: int,
    held_out_count: int,
    skipped_notes: list[str] | None = None,
) -> str:
    """Render the Markdown baseline ablation report matching Spec Section 10.3."""
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# CareerAgent Baseline Retrieval Ablation Report",
        "",
        f"- **Generated:** {ts}",
        f"- **Git SHA:** `{git_sha or 'unknown'}`",
        f"- **Split Scope:** `{split_arg}` (`dev`: {dev_count}, `held_out`: {held_out_count})",
        f"- **Labeler Mode:** `{labeler_arg}` (resolved counts: `{json.dumps(labeler_counts)}`)",
        "",
    ]
    if skipped_notes:
        lines.append("## Skipped Variants")
        lines.append("")
        for note in skipped_notes:
            lines.append(f"- {note}")
        lines.append("")

    if dev_count > 0:
        lines.extend(
            [
                "## Dev Split Ablation",
                "",
                *_format_ablation_table(results, "dev"),
                "",
            ]
        )

    if held_out_count > 0:
        lines.extend(
            [
                "## Held-Out Split Ablation",
                "",
                *_format_ablation_table(results, "held_out"),
                "",
            ]
        )

    lines.extend(
        [
            "## Profile-Conditioned Subset Ablation",
            "",
            (
                "| Variant | Queries | Recall@10 | Recall@50 | MRR@10 | nDCG@10 | "
                "Precision@5 | p50 (ms) | p95 (ms) |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    by_variant = {r["variant"]: r["metrics"]["by_category"] for r in results}
    for item in results:
        if item["variant"] not in {
            "hybrid_rrf",
            "hybrid_feature_scoring",
            "personalized_profile_conditioned",
        }:
            continue
        prof_m = by_variant.get(item["variant"], {}).get("profile_conditioned")
        if not prof_m:
            continue
        lines.append(
            f"| `{item['variant']}` | {int(prof_m['count'])} | "
            f"{prof_m['recall_10']:.4f} | "
            f"{prof_m['recall_50']:.4f} | "
            f"{prof_m['mrr_10']:.4f} | "
            f"{prof_m['ndcg_10']:.4f} | "
            f"{prof_m['precision_5']:.4f} | "
            f"{prof_m['p50_ms']:.2f} | "
            f"{prof_m['p95_ms']:.2f} |"
        )
    lines.append("")

    lines.extend(
        [
            "## Overall Per-Category Breakdown (nDCG@10)",
            "",
            (
                "| Category | Queries | Full-Text | Vector | Hybrid RRF | "
                "Hybrid + Scoring | Cross-Encoder | Personalized |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for cat in GOLDEN_CATEGORIES:
        ft_cat = by_variant.get("fulltext_only", {}).get(cat)
        vec_cat = by_variant.get("vector_only", {}).get(cat)
        hyb_cat = by_variant.get("hybrid_rrf", {}).get(cat)
        feat_cat = by_variant.get("hybrid_feature_scoring", {}).get(cat)
        ce_cat = by_variant.get("hybrid_cross_encoder_rerank", {}).get(cat)
        pers_cat = by_variant.get("personalized_profile_conditioned", {}).get(cat)
        ref = pers_cat or ce_cat or feat_cat or hyb_cat or ft_cat or vec_cat
        if not ref:
            continue
        lines.append(
            f"| `{cat}` | {int(ref['count'])} | "
            f"{(ft_cat or {}).get('ndcg_10', 0.0):.4f} | "
            f"{(vec_cat or {}).get('ndcg_10', 0.0):.4f} | "
            f"{(hyb_cat or {}).get('ndcg_10', 0.0):.4f} | "
            f"{(feat_cat or {}).get('ndcg_10', 0.0):.4f} | "
            f"{(ce_cat or {}).get('ndcg_10', 0.0):.4f} | "
            f"{(pers_cat or {}).get('ndcg_10', 0.0):.4f} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_retrieval_eval(
    *,
    engine: Engine | None = None,
    embedder: Embedder | None = None,
    cross_encoder: CrossEncoderReranker | None = None,
    llm_reranker: LLMListwiseReranker | None = None,
    split: Literal["dev", "held_out", "all"] = "all",
    labeler: Literal["auto", "human", "llm", "heuristic"] = "auto",
    report_path: Path | None = DEFAULT_REPORT_PATH,
    rrf_k: int = 60,
    rerank_top_k: int = 25,
    limit: int = 50,
    model_name: str | None = None,
    expected_dim: int | None = None,
) -> list[dict[str, Any]]:
    """Run all baseline & offline rerank evaluations, log to `eval_runs`, and write report."""
    settings = get_settings()
    target_model = model_name or settings.embedding_model
    target_dim = expected_dim or settings.embedding_dim
    target_engine = engine or get_engine()
    target_embedder: Embedder = embedder or FastEmbedder(
        model_name=target_model,
        expected_dim=target_dim,
    )
    target_ce = cross_encoder or CrossEncoderReranker(top_k=rerank_top_k)

    # Warm up models once outside per-query latency measurement so p50/p95
    # capture steady-state inference rather than cold ONNX model loading.
    target_embedder.embed_texts(["warmup query"])
    target_ce._score_pairs("warmup query", ["warmup job posting"])

    llm_available = llm_reranker is not None or bool(
        settings.llm_api_key and settings.llm_api_key.strip()
    )
    target_llm: LLMListwiseReranker | None = (
        llm_reranker
        if llm_reranker is not None
        else (LLMListwiseReranker(top_k=rerank_top_k) if llm_available else None)
    )

    git_sha = _get_git_sha()
    eval_results: list[dict[str, Any]] = []
    skipped_notes: list[str] = []

    with target_engine.begin() as conn:
        all_queries = load_eval_queries_from_db(conn)
        queries = (
            all_queries
            if split == "all"
            else [q for q in all_queries if q.split == split]
        )
        if not queries:
            raise ValueError(f"No eval_queries found for split={split!r}")

        relevance_by_query, labeler_counts = load_relevance_maps(
            conn,
            queries=queries,
            labeler=labeler,
        )

        for variant in VARIANTS:
            if variant == "hybrid_llm_rerank" and target_llm is None:
                note = (
                    "`hybrid_llm_rerank`: skipped because `LLM_API_KEY` is not configured "
                    "in `.env` (set `LLM_API_KEY` and re-run `make eval` to measure LLM "
                    "listwise reranking)."
                )
                skipped_notes.append(note)
                logger.info("eval_variant_skipped", variant=variant, reason="LLM_API_KEY unset")
                continue

            res = evaluate_variant(
                conn,
                variant=variant,
                queries=queries,
                relevance_by_query=relevance_by_query,
                embedder=target_embedder,
                cross_encoder=target_ce,
                llm_reranker=target_llm,
                rerank_top_k=rerank_top_k,
                rrf_k=rrf_k,
                limit=limit,
                model_name=target_model,
                expected_dim=target_dim,
            )
            config: dict[str, Any] = {
                "variant": variant,
                "split": split,
                "labeler_mode": labeler,
                "labeler_counts": labeler_counts,
                "rrf_k": rrf_k,
                "limit": limit,
                "embedding_model": target_model,
                "embedding_dim": target_dim,
            }
            if variant == "hybrid_cross_encoder_rerank":
                config["rerank_model"] = target_ce.model_name
                config["rerank_top_k"] = rerank_top_k
            elif variant == "hybrid_llm_rerank" and target_llm is not None:
                config["llm_model"] = target_llm.model_name
                config["rerank_top_k"] = rerank_top_k

            run_id = conn.execute(
                INSERT_EVAL_RUN_SQL,
                {
                    "name": f"baseline_{variant}",
                    "git_sha": git_sha,
                    "config_json": json.dumps(config),
                    "metrics_json": json.dumps(res["metrics"]),
                    "per_query_json": json.dumps(res["per_query"]),
                },
            ).scalar_one()
            res["eval_run_id"] = int(run_id)
            eval_results.append(res)
            logger.info(
                "eval_run_recorded",
                run_id=int(run_id),
                variant=variant,
                dev_ndcg_10=res["metrics"]["dev"]["ndcg_10"],
                held_out_ndcg_10=res["metrics"]["held_out"]["ndcg_10"],
                p50_ms=res["metrics"]["overall"]["p50_ms"],
                p95_ms=res["metrics"]["overall"]["p95_ms"],
            )

    dev_count = sum(1 for q in queries if q.split == "dev")
    held_out_count = sum(1 for q in queries if q.split == "held_out")

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        markdown = render_ablation_markdown(
            eval_results,
            git_sha=git_sha,
            split_arg=split,
            labeler_arg=labeler,
            labeler_counts=labeler_counts,
            dev_count=dev_count,
            held_out_count=held_out_count,
            skipped_notes=skipped_notes,
        )
        report_path.write_text(markdown, encoding="utf-8")
        logger.info("ablation_report_written", path=str(report_path))

    return eval_results


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running retrieval baseline evaluation."""
    parser = argparse.ArgumentParser(description="Run CareerAgent retrieval evaluation suite.")
    parser.add_argument(
        "--split",
        choices=["dev", "held_out", "all"],
        default="all",
        help="Query split to evaluate (default: all).",
    )
    parser.add_argument(
        "--labeler",
        choices=["auto", "human", "llm", "heuristic"],
        default="auto",
        help="Relevance labeler source (default: auto).",
    )
    args = parser.parse_args(argv)

    run_retrieval_eval(split=args.split, labeler=args.labeler)
    return 0


if __name__ == "__main__":
    sys.exit(main())
