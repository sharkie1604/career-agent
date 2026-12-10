# CareerAgent — LLM-as-Judge Calibration Report

- **Generated (UTC):** 2026-12-10T20:54:00.430629+00:00
- **Mode:** `deterministic`
- **Judge Model:** `deterministic-judge-v1`
- **Git SHA:** `3802141`
- **Calibration Examples:** `30`

## Per-Dimension Calibration Metrics

| Dimension | Human Mean | Judge Mean | Pearson r | Spearman rho | MAE | Within-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `relevance` | 3.37 | 3.73 | 0.7847 | 0.7528 | 0.500 | 0.9000 |
| `helpfulness` | 2.63 | 2.93 | 0.7459 | 0.7445 | 0.500 | 0.9000 |
| `groundedness` | 4.07 | 4.33 | 0.8740 | 0.7442 | 0.267 | 0.9667 |
| `conciseness` | 3.87 | 4.17 | 0.8705 | 0.7113 | 0.433 | 0.9000 |
| `clarifying_behavior` | 3.37 | 4.17 | 0.7714 | 0.6058 | 0.800 | 0.8000 |

## Overall Agreement

- **Overall Average Pearson r:** `0.7888`
- **Overall Average Spearman rho:** `0.7917`
- **Overall MAE:** `0.433`
- **Overall Within-1 Agreement:** `0.9000`
