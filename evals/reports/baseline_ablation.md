# CareerAgent Baseline Retrieval Ablation Report

- **Generated:** 2026-12-09 04:38:03 UTC
- **Git SHA:** `6b5061d`
- **Split Scope:** `all` (`dev`: 69, `held_out`: 19)
- **Labeler Mode:** `auto` (resolved counts: `{"heuristic": 88}`)

## Dev Split Ablation

| Variant | Recall@10 | Recall@50 | MRR@10 | nDCG@10 | Precision@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fulltext_only` | 0.1617 | 0.4345 | 0.6522 | 0.5758 | 0.6145 | 10.23 | 228.36 |
| `vector_only` | 0.3191 | 0.7139 | 0.8347 | 0.7404 | 0.7188 | 66.70 | 74.36 |
| `hybrid_rrf` | 0.3504 | 0.9317 | 0.8849 | 0.8128 | 0.7942 | 86.63 | 249.42 |
| `hybrid_feature_scoring` | 0.2959 | 0.5602 | 0.8625 | 0.7522 | 0.7681 | 91.23 | 246.65 |
| `personalized_profile_conditioned` | 0.2958 | 0.5618 | 0.8625 | 0.7625 | 0.7652 | 88.11 | 303.88 |

## Held-Out Split Ablation

| Variant | Recall@10 | Recall@50 | MRR@10 | nDCG@10 | Precision@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fulltext_only` | 0.1959 | 0.3536 | 0.5789 | 0.4360 | 0.4737 | 5.34 | 161.06 |
| `vector_only` | 0.2406 | 0.6665 | 0.7807 | 0.7213 | 0.6737 | 67.11 | 80.38 |
| `hybrid_rrf` | 0.3160 | 0.9056 | 0.8333 | 0.7466 | 0.7053 | 82.58 | 288.60 |
| `hybrid_feature_scoring` | 0.3253 | 0.5613 | 0.8728 | 0.7695 | 0.6947 | 87.87 | 276.72 |
| `personalized_profile_conditioned` | 0.3277 | 0.5625 | 0.8728 | 0.7900 | 0.6947 | 88.59 | 369.67 |

## Profile-Conditioned Subset Ablation

| Variant | Queries | Recall@10 | Recall@50 | MRR@10 | nDCG@10 | Precision@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_rrf` | 10 | 0.2151 | 0.9186 | 1.0000 | 0.7711 | 1.0000 | 123.41 | 307.13 |
| `hybrid_feature_scoring` | 10 | 0.2006 | 0.4920 | 1.0000 | 0.6836 | 0.9400 | 135.54 | 316.87 |
| `personalized_profile_conditioned` | 10 | 0.2045 | 0.5051 | 1.0000 | 0.7934 | 0.9200 | 290.35 | 452.85 |

## Overall Per-Category Breakdown (nDCG@10)

| Category | Queries | Full-Text | Vector | Hybrid RRF | Hybrid + Scoring | Personalized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `title_based` | 10 | 0.9522 | 0.9576 | 0.9527 | 0.9345 | 0.9345 |
| `skills_based` | 10 | 0.8627 | 0.4921 | 0.8287 | 0.7962 | 0.7962 |
| `vague` | 9 | 0.7647 | 0.6556 | 0.8369 | 0.7905 | 0.7905 |
| `constraint_heavy` | 10 | 0.0220 | 0.8896 | 0.8145 | 0.6613 | 0.6613 |
| `location_based` | 10 | 0.5619 | 0.7196 | 0.7864 | 0.7636 | 0.7636 |
| `seniority_based` | 10 | 0.7316 | 0.7113 | 0.8066 | 0.7892 | 0.7892 |
| `negation` | 9 | 0.2592 | 0.8182 | 0.7966 | 0.7892 | 0.7892 |
| `misspelled_abbreviated` | 10 | 0.0473 | 0.5975 | 0.5970 | 0.6020 | 0.6020 |
| `profile_conditioned` | 10 | 0.7025 | 0.7853 | 0.7711 | 0.6836 | 0.7934 |
