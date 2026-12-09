# CareerAgent Baseline Retrieval Ablation Report

- **Generated:** 2026-12-09 06:40:08 UTC
- **Git SHA:** `3730f42`
- **Split Scope:** `all` (`dev`: 69, `held_out`: 19)
- **Labeler Mode:** `auto` (resolved counts: `{"heuristic": 88}`)

## Skipped Variants

- `hybrid_llm_rerank`: skipped because `LLM_API_KEY` is not configured in `.env` (set `LLM_API_KEY` and re-run `make eval` to measure LLM listwise reranking).

## Dev Split Ablation

| Variant | Recall@10 | Recall@50 | MRR@10 | nDCG@10 | Precision@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fulltext_only` | 0.1617 | 0.4345 | 0.6522 | 0.5758 | 0.6145 | 15.05 | 396.05 |
| `vector_only` | 0.3191 | 0.7139 | 0.8347 | 0.7404 | 0.7188 | 73.02 | 100.48 |
| `hybrid_rrf` | 0.3504 | 0.9317 | 0.8849 | 0.8128 | 0.7942 | 97.81 | 340.21 |
| `hybrid_feature_scoring` | 0.2959 | 0.5602 | 0.8625 | 0.7525 | 0.7681 | 101.35 | 314.06 |
| `hybrid_cross_encoder_rerank` | 0.3032 | 0.5602 | 0.9384 | 0.7624 | 0.7449 | 843.22 | 1133.01 |
| `personalized_profile_conditioned` | 0.2958 | 0.5618 | 0.8625 | 0.7627 | 0.7652 | 102.72 | 324.13 |

## Held-Out Split Ablation

| Variant | Recall@10 | Recall@50 | MRR@10 | nDCG@10 | Precision@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fulltext_only` | 0.1959 | 0.3536 | 0.5789 | 0.4360 | 0.4737 | 6.79 | 209.47 |
| `vector_only` | 0.2406 | 0.6665 | 0.7807 | 0.7213 | 0.6737 | 73.46 | 93.94 |
| `hybrid_rrf` | 0.3160 | 0.9056 | 0.8333 | 0.7466 | 0.7053 | 90.94 | 350.34 |
| `hybrid_feature_scoring` | 0.3253 | 0.5613 | 0.8728 | 0.7695 | 0.6947 | 98.67 | 349.75 |
| `hybrid_cross_encoder_rerank` | 0.3162 | 0.5613 | 0.8202 | 0.7355 | 0.7158 | 892.83 | 1819.36 |
| `personalized_profile_conditioned` | 0.3277 | 0.5625 | 0.8728 | 0.7900 | 0.6947 | 98.29 | 382.13 |

## Profile-Conditioned Subset Ablation

| Variant | Queries | Recall@10 | Recall@50 | MRR@10 | nDCG@10 | Precision@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_rrf` | 10 | 0.2151 | 0.9186 | 1.0000 | 0.7711 | 1.0000 | 163.57 | 401.40 |
| `hybrid_feature_scoring` | 10 | 0.2006 | 0.4920 | 1.0000 | 0.6838 | 0.9400 | 150.33 | 371.84 |
| `personalized_profile_conditioned` | 10 | 0.2045 | 0.5051 | 1.0000 | 0.7934 | 0.9200 | 302.38 | 594.15 |

## Overall Per-Category Breakdown (nDCG@10)

| Category | Queries | Full-Text | Vector | Hybrid RRF | Hybrid + Scoring | Cross-Encoder | Personalized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `title_based` | 10 | 0.9522 | 0.9576 | 0.9527 | 0.9362 | 0.9267 | 0.9362 |
| `skills_based` | 10 | 0.8627 | 0.4921 | 0.8287 | 0.7962 | 0.8673 | 0.7962 |
| `vague` | 9 | 0.7647 | 0.6556 | 0.8369 | 0.7905 | 0.7193 | 0.7905 |
| `constraint_heavy` | 10 | 0.0220 | 0.8896 | 0.8145 | 0.6613 | 0.7131 | 0.6613 |
| `location_based` | 10 | 0.5619 | 0.7196 | 0.7864 | 0.7636 | 0.7798 | 0.7636 |
| `seniority_based` | 10 | 0.7316 | 0.7113 | 0.8066 | 0.7892 | 0.7428 | 0.7892 |
| `negation` | 9 | 0.2592 | 0.8182 | 0.7966 | 0.7892 | 0.8276 | 0.7892 |
| `misspelled_abbreviated` | 10 | 0.0473 | 0.5975 | 0.5970 | 0.6020 | 0.5827 | 0.6020 |
| `profile_conditioned` | 10 | 0.7025 | 0.7853 | 0.7711 | 0.6838 | 0.6534 | 0.7934 |
