# CareerAgent Baseline Retrieval Ablation Report

- **Generated:** 2026-12-08 15:12:35 UTC
- **Git SHA:** `7248480`
- **Split Scope:** `all` (`dev`: 69, `held_out`: 19)
- **Labeler Mode:** `auto` (resolved counts: `{"heuristic": 88}`)

## Dev Split Ablation

| Variant | Recall@10 | Recall@50 | MRR@10 | nDCG@10 | Precision@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fulltext_only` | 0.1617 | 0.4345 | 0.6522 | 0.5758 | 0.6145 | 13.37 | 285.93 |
| `vector_only` | 0.3191 | 0.7139 | 0.8347 | 0.7404 | 0.7188 | 75.03 | 86.94 |
| `hybrid_rrf` | 0.3504 | 0.9317 | 0.8849 | 0.8128 | 0.7942 | 100.21 | 367.71 |

## Held-Out Split Ablation

| Variant | Recall@10 | Recall@50 | MRR@10 | nDCG@10 | Precision@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fulltext_only` | 0.1959 | 0.3536 | 0.5789 | 0.4360 | 0.4737 | 5.48 | 121.37 |
| `vector_only` | 0.2406 | 0.6665 | 0.7807 | 0.7213 | 0.6737 | 74.29 | 108.14 |
| `hybrid_rrf` | 0.3160 | 0.9056 | 0.8333 | 0.7466 | 0.7053 | 93.01 | 364.93 |

## Overall Per-Category Breakdown (nDCG@10 / Recall@10)

| Category | Queries | Full-Text nDCG@10 | Vector nDCG@10 | Hybrid RRF nDCG@10 | Hybrid Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `title_based` | 10 | 0.9522 | 0.9576 | 0.9527 | 0.2074 |
| `skills_based` | 10 | 0.8627 | 0.4921 | 0.8287 | 0.4574 |
| `vague` | 9 | 0.7647 | 0.6556 | 0.8369 | 0.2176 |
| `constraint_heavy` | 10 | 0.0220 | 0.8896 | 0.8145 | 0.7120 |
| `location_based` | 10 | 0.5619 | 0.7196 | 0.7864 | 0.3420 |
| `seniority_based` | 10 | 0.7316 | 0.7113 | 0.8066 | 0.2264 |
| `negation` | 9 | 0.2592 | 0.8182 | 0.7966 | 0.3792 |
| `misspelled_abbreviated` | 10 | 0.0473 | 0.5975 | 0.5970 | 0.3211 |
| `profile_conditioned` | 10 | 0.7025 | 0.7853 | 0.7711 | 0.2151 |
